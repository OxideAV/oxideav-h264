//! Round-30 — H.264 **CABAC encode path** for IDR + P slices.
//!
//! Self-contained CABAC entry points layered on top of the round-1..29
//! CAVLC encoder primitives (motion estimation, intra prediction,
//! transform, quantisation, deblock). The CAVLC bitstream emitter is
//! replaced by the CABAC arithmetic encoder + per-syntax helpers in
//! [`crate::encoder::cabac_engine`] / [`crate::encoder::cabac_syntax`].
//!
//! Scope (per H.264 §9.3 + Tables 9-12..9-26):
//!
//! * **PPS**: `entropy_coding_mode_flag = 1`. `weighted_pred_flag = 0`,
//!   `weighted_bipred_idc = 0`, `deblocking_filter_control_present = 1`.
//! * **Profile**: Main (77) — Baseline (66) forbids CABAC per §A.2.1.
//! * **Slice header**: writes `cabac_init_idc = 0` for P slices
//!   (sufficient for the round-30 acceptance fixture; idcs 1..2 give
//!   different ctxIdx init seeds but the engine works the same way).
//! * **Slice data**: §7.3.4 CABAC alignment to byte boundary, then per
//!   §7.3.5 macroblock_layer:
//!   - I-slice: every MB is `I_16x16` with all four §8.3.3 luma modes
//!     trialled by SAD on predictor + chroma DC/V/H/Plane.
//!   - P-slice: per-MB pick between `P_Skip` and `P_L0_16x16` with
//!     integer-pel ME ±16. Residual is full luma 16 4x4 + chroma DC + AC.
//! * **End-of-slice**: `end_of_slice_flag` via `EncodeTerminate(1)`.
//!
//! Out of scope for round-30: B slices, I_NxN under CABAC, half-pel /
//! quarter-pel ME, intra fallback in P (the existing CAVLC path's
//! round-29 RDO is decoupled from this entry point), 4:2:2 / 4:4:4.

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![allow(clippy::enum_variant_names)]
#![allow(clippy::unnecessary_cast)]

use crate::cabac_ctx::{BlockType, CabacContexts, MvdComponent, NeighbourCtx, SliceKind};
use crate::cavlc::CoeffTokenContext;
use crate::encoder::bitstream::BitWriter;
use crate::encoder::cabac_engine::CabacEncoder;
use crate::encoder::cabac_syntax::{
    encode_coded_block_pattern, encode_end_of_slice_flag, encode_intra_chroma_pred_mode,
    encode_mb_qp_delta, encode_mb_skip_flag, encode_mb_type_b, encode_mb_type_i, encode_mb_type_p,
    encode_mvd_lx, encode_prev_intra_pred_mode_flag, encode_rem_intra_pred_mode,
    encode_residual_block_cabac, encode_sub_mb_type_b, encode_sub_mb_type_p,
    encode_transform_size_8x8_flag,
};
use crate::encoder::cavlc::encode_residual_block_cavlc;
use crate::encoder::deblock::{
    MbDeblockInfo, chroma_nz_mask_from_blocks, luma_nz_mask_from_blocks,
};
use crate::encoder::intra_pred::{
    I16x16Mode, IntraChromaMode, predict_16x16, predict_chroma_8x8, sad_8x8,
};
use crate::encoder::macroblock::{BPartPred, BSubMbCell, b_8x16_mb_type_raw, b_16x8_mb_type_raw};
use crate::encoder::me::{search_quarter_pel_8x8, search_quarter_pel_16x16};
use crate::encoder::nal::build_nal_unit;
use crate::encoder::rdo::{cost_combined, lambda_ssd};
use crate::encoder::slice::{
    BSliceHeaderConfig, CabacSliceParams, FieldPicSignal, IdrSliceHeaderConfig, PSliceHeaderConfig,
    write_b_slice_header, write_idr_i_slice_header, write_p_slice_header,
};
use crate::encoder::transform::{
    deinterleave_8x8_to_4x4, forward_core_4x4, forward_core_8x8, forward_hadamard_2x2,
    forward_hadamard_4x4, quantize_4x4_ac_w, quantize_8x8_w, quantize_chroma_dc_w,
    quantize_luma_dc_w, zigzag_scan_4x4, zigzag_scan_4x4_ac, zigzag_scan_8x8,
};
use crate::encoder::{
    EncodedB, EncodedFrameRef, EncodedIdr, EncodedP, Encoder, FrameRefPartitionMv, PartitionShape,
    YuvFrame, best_partition_mode_b, build_b_explicit_4x4_cell_chroma,
    build_b_explicit_8x8_cell_luma, build_b_partition_pred_chroma_8x16,
    build_b_partition_pred_chroma_16x8, build_b_partition_pred_luma_8x16,
    build_b_partition_pred_luma_16x8, build_inter_pred_chroma_4x4, build_inter_pred_luma_8x8,
    partition_sad_b_8x16, partition_sad_b_16x8, pick_best_b8x8_cell,
};
use crate::mv_deriv::{
    Mv, MvpredInputs, MvpredShape, NeighbourMv, derive_b_spatial_direct_with_d,
    derive_mvpred_with_d, derive_p_skip_mv_with_d,
};

// `build_inter_pred_luma` and `build_inter_pred_chroma` are private to the
// `crate::encoder` module's `mod.rs`; we replicate them locally here.
use crate::encoder::{
    InterLumaForward, IntraGrid, forward_inter_luma_8x8, gather_8x8_from_recon,
    inter_luma_transform_cost, intra8x8_mode_available, predicted_intra8x8_mode,
};
use crate::intra_pred::{Intra8x8Mode, filter_samples_8x8, predict_8x8};
use crate::nal::NalUnitType;
use crate::transform::{
    inverse_hadamard_chroma_dc_420, inverse_hadamard_luma_dc_16x16,
    inverse_transform_4x4_dc_preserved, inverse_transform_8x8, qp_bd_offset,
    qp_y_to_qp_c_with_bd_offset,
};

/// §6.4.3 / Figure 6-10 — luma 4x4 block scan (block index → (bx, by)).
const LUMA_4X4_BLK: [(usize, usize); 16] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (3, 0),
    (2, 1),
    (3, 1),
    (0, 2),
    (1, 2),
    (0, 3),
    (1, 3),
    (2, 2),
    (3, 2),
    (2, 3),
    (3, 3),
];

// ---------------------------------------------------------------------------
// CABAC neighbour state for the encoder side.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CabacEncMbInfo {
    available: bool,
    is_intra: bool,
    is_skip: bool,
    is_i_pcm: bool,
    is_i_nxn: bool,
    /// §9.3.3.1.1.3 — true when this MB's mb_type ∈ {B_Skip, B_Direct_16x16}.
    /// Used by the B-slice mb_type ctxIdxOffset=27 bin-0 condTerm.
    is_b_skip_or_direct: bool,
    cbp_luma: u8,
    cbp_chroma: u8,
    intra_chroma_pred_mode: u8,
    /// Per-luma-4x4-block coded_block_flag.
    cbf_luma_4x4: [bool; 16],
    cbf_luma_dc: bool,
    cbf_luma_ac: [bool; 16],
    cbf_cb_dc: bool,
    cbf_cr_dc: bool,
    /// Chroma AC CBF per 4x4 block — 4 blocks at 4:2:0, 8 at 4:2:2
    /// (2x4 raster layout).
    cbf_cb_ac: [bool; 8],
    cbf_cr_ac: [bool; 8],
    /// 4:4:4 chroma AC CBF tracking — 16 4x4 blocks per plane (§7.3.5.3).
    cbf_cb_ac_444: [bool; 16],
    cbf_cr_ac_444: [bool; 16],
    /// Per-4x4 |mvd_x| / |mvd_y| (round-30 P MBs use one MV per MB).
    abs_mvd_l0_x: [u32; 16],
    abs_mvd_l0_y: [u32; 16],
    /// L1 mvd magnitudes — only populated on B-slice MBs.
    abs_mvd_l1_x: [u32; 16],
    abs_mvd_l1_y: [u32; 16],
    /// Round-32 — per-8x8 MV / refIdx tracking for §8.4.1.3 mvp
    /// derivation in P + B CABAC paths. Round-30/31 forced MVs to (0, 0)
    /// so this was unused; the round-32 real-ME wiring populates one
    /// 16x16 MV (replicated across all 4 8x8 partitions) per MB. The
    /// per-8x8 layout matches `MvGridSlot::mv_l0_8x8` so future per-
    /// partition encoding (16x8 / 8x16 / 8x8) can plug into the same
    /// structure. `ref_idx_l0_8x8 < 0` means "this list unused"
    /// (intra MB or B mb_type that doesn't use L0).
    ref_idx_l0_8x8: [i32; 4],
    mv_l0_8x8: [Mv; 4],
    ref_idx_l1_8x8: [i32; 4],
    mv_l1_8x8: [Mv; 4],
    /// §9.3.3.1.1.10 — this MB's `transform_size_8x8_flag`, feeding the
    /// next MB's ctxIdxOffset-399 condTerm derivation.
    transform_size_8x8: bool,
}

impl Default for CabacEncMbInfo {
    fn default() -> Self {
        Self {
            available: false,
            is_intra: false,
            is_skip: false,
            is_i_pcm: false,
            is_i_nxn: false,
            is_b_skip_or_direct: false,
            cbp_luma: 0,
            cbp_chroma: 0,
            intra_chroma_pred_mode: 0,
            cbf_luma_4x4: [false; 16],
            cbf_luma_dc: false,
            cbf_luma_ac: [false; 16],
            cbf_cb_dc: false,
            cbf_cr_dc: false,
            cbf_cb_ac: [false; 8],
            cbf_cr_ac: [false; 8],
            cbf_cb_ac_444: [false; 16],
            cbf_cr_ac_444: [false; 16],
            abs_mvd_l0_x: [0; 16],
            abs_mvd_l0_y: [0; 16],
            abs_mvd_l1_x: [0; 16],
            abs_mvd_l1_y: [0; 16],
            ref_idx_l0_8x8: [-1; 4],
            mv_l0_8x8: [Mv::ZERO; 4],
            ref_idx_l1_8x8: [-1; 4],
            mv_l1_8x8: [Mv::ZERO; 4],
            transform_size_8x8: false,
        }
    }
}

impl CabacEncMbInfo {
    /// Build a [`NeighbourMv`] for this MB, looking at its 8x8 partition
    /// `part`. Returns [`NeighbourMv::UNAVAILABLE`] when the MB hasn't
    /// been encoded yet, or [`NeighbourMv::intra_but_mb_available`] for
    /// intra MBs (so the §8.4.1.3.2 step 2a folding fires).
    fn neighbour_mv_for(&self, part: usize, list: u8) -> NeighbourMv {
        if !self.available {
            return NeighbourMv::UNAVAILABLE;
        }
        if self.is_intra {
            return NeighbourMv::intra_but_mb_available();
        }
        let (ref_idx, mv) = if list == 0 {
            (self.ref_idx_l0_8x8[part], self.mv_l0_8x8[part])
        } else {
            (self.ref_idx_l1_8x8[part], self.mv_l1_8x8[part])
        };
        NeighbourMv {
            available: ref_idx >= 0,
            mb_available: true,
            partition_available: true,
            ref_idx,
            mv,
        }
    }
}

struct CabacEncGrid {
    width_mbs: usize,
    mbs: Vec<CabacEncMbInfo>,
}

impl CabacEncGrid {
    fn new(width_mbs: usize, height_mbs: usize) -> Self {
        Self {
            width_mbs,
            mbs: vec![CabacEncMbInfo::default(); width_mbs * height_mbs],
        }
    }
    fn at(&self, x: usize, y: usize) -> &CabacEncMbInfo {
        &self.mbs[y * self.width_mbs + x]
    }
    fn at_mut(&mut self, x: usize, y: usize) -> &mut CabacEncMbInfo {
        &mut self.mbs[y * self.width_mbs + x]
    }
    fn left(&self, x: usize, y: usize) -> Option<&CabacEncMbInfo> {
        if x == 0 {
            None
        } else {
            Some(self.at(x - 1, y))
        }
    }
    fn above(&self, x: usize, y: usize) -> Option<&CabacEncMbInfo> {
        if y == 0 {
            None
        } else {
            Some(self.at(x, y - 1))
        }
    }
}

// ---------------------------------------------------------------------------
// Round-32 — §8.4.1.3 MV-predictor derivation reading from the CABAC
// encoder grid.
//
// Mirrors the CAVLC path's `neighbour_mvs_16x16` + `mvp_for_16x16` /
// `p_skip_mv` helpers but operates on `CabacEncGrid`, which carries
// per-8x8 MVs / refIdxs in [`CabacEncMbInfo::mv_l0_8x8`] / `..._l1_8x8`.
//
// Per §6.4.11.7 the four neighbours of a 16x16 partition's top-left
// 4x4 block are (A=left, B=above, C=above-right, D=above-left). Each
// neighbour's representative 8x8 partition is the one spatially adjacent
// to the current MB's top-left 4x4 (block 0):
//   * A → left MB's 8x8 #1 (top-right)
//   * B → above MB's 8x8 #2 (bottom-left)
//   * C → above-right MB's 8x8 #2 (bottom-left)
//   * D → above-left MB's 8x8 #3 (bottom-right)
// ---------------------------------------------------------------------------

fn cabac_neighbour_mvs_16x16(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    list: u8,
) -> (NeighbourMv, NeighbourMv, NeighbourMv, NeighbourMv) {
    let make = |x: i32, y: i32, part: usize| -> NeighbourMv {
        if x < 0 || y < 0 || (x as usize) >= grid.width_mbs {
            return NeighbourMv::UNAVAILABLE;
        }
        let h = grid.mbs.len() / grid.width_mbs;
        if (y as usize) >= h {
            return NeighbourMv::UNAVAILABLE;
        }
        grid.at(x as usize, y as usize).neighbour_mv_for(part, list)
    };
    let mb_xi = mb_x as i32;
    let mb_yi = mb_y as i32;
    let a = make(mb_xi - 1, mb_yi, 1);
    let b = make(mb_xi, mb_yi - 1, 2);
    let c = make(mb_xi + 1, mb_yi - 1, 2);
    let d = make(mb_xi - 1, mb_yi - 1, 3);
    (a, b, c, d)
}

/// §8.4.1.3 — derive mvpLX for a 16x16 partition reading neighbours
/// from the CABAC encoder grid. `list ∈ {0, 1}`. `ref_idx` is the
/// current MB's refIdxLX (always 0 in our single-ref-per-list setup).
fn cabac_mvp_for_16x16(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    list: u8,
    ref_idx: i32,
) -> Mv {
    let (a, b, c, d) = cabac_neighbour_mvs_16x16(grid, mb_x, mb_y, list);
    let inputs = MvpredInputs::from_abc(a, b, c, ref_idx, MvpredShape::Default);
    derive_mvpred_with_d(&inputs, d)
}

/// §8.4.1.2 — derive (refIdxL0, mvL0) for a P_Skip MB at (mb_x, mb_y)
/// using the CABAC encoder grid. Single-ref P-slice → refIdxL0 = 0.
fn cabac_p_skip_mv(grid: &CabacEncGrid, mb_x: usize, mb_y: usize) -> (i32, Mv) {
    let (a, b, c, d) = cabac_neighbour_mvs_16x16(grid, mb_x, mb_y, 0);
    derive_p_skip_mv_with_d(a, b, c, d)
}

/// §8.4.1.2.2 — encoder-side spatial-direct derivation reading from the
/// CABAC encoder grid. Mirrors `b_spatial_direct_derive` in
/// `encoder::mod` but on the CABAC grid layout. Returns a
/// [`CabacBDirect`] with per-8x8 MVs + refIdxs for both lists. The
/// caller checks `is_uniform()` to gate `B_Direct_16x16` / `B_Skip`
/// emission.
///
/// `direct_8x8_inference_flag = 1` is hard-wired in our SPS so the
/// granularity is per-8x8 (4 partitions per MB).
fn cabac_b_spatial_direct_derive(
    grid: &CabacEncGrid,
    l1_partition_mvs: &[FrameRefPartitionMv],
    width_mbs: usize,
    mb_x: usize,
    mb_y: usize,
) -> CabacBDirect {
    // §8.4.1.2.2 step 2-3 — MB-level (A, B, C, D) for both lists.
    let (a_l0, b_l0, c_l0, d_l0) = cabac_neighbour_mvs_16x16(grid, mb_x, mb_y, 0);
    let (a_l1, b_l1, c_l1, d_l1) = cabac_neighbour_mvs_16x16(grid, mb_x, mb_y, 1);

    // §8.4.1.2.2 step 4-5 derivation via the shared helper.
    let (ref_idx_l0_helper, mv_l0_mb, ref_idx_l1_helper, mv_l1_mb) =
        derive_b_spatial_direct_with_d(a_l0, a_l1, b_l0, b_l1, c_l0, c_l1, d_l0, d_l1);

    // Repeat step 4 locally to detect the `directZero` fallback (the
    // helper folds it into the output). Same logic as the CAVLC path.
    let c_l0_eff = if !c_l0.partition_available && d_l0.partition_available {
        d_l0
    } else {
        c_l0
    };
    let c_l1_eff = if !c_l1.partition_available && d_l1.partition_available {
        d_l1
    } else {
        c_l1
    };
    let min_pos = |x: i32, y: i32| -> i32 { if x >= 0 && y >= 0 { x.min(y) } else { x.max(y) } };
    let r0_minp = min_pos(a_l0.ref_idx, min_pos(b_l0.ref_idx, c_l0_eff.ref_idx));
    let r1_minp = min_pos(a_l1.ref_idx, min_pos(b_l1.ref_idx, c_l1_eff.ref_idx));
    let direct_zero = r0_minp < 0 && r1_minp < 0;

    let ref_idx_l0_final: i32 = if direct_zero {
        0
    } else if r0_minp < 0 {
        -1
    } else {
        ref_idx_l0_helper
    };
    let ref_idx_l1_final: i32 = if direct_zero {
        0
    } else if r1_minp < 0 {
        -1
    } else {
        ref_idx_l1_helper
    };

    // §8.4.1.2.2 step 6/7 — per 8x8 partition MV with colZeroFlag override.
    let mut mv_l0_per_8x8 = [Mv::ZERO; 4];
    let mut mv_l1_per_8x8 = [Mv::ZERO; 4];
    for part in 0..4usize {
        let cz = cabac_col_zero_flag(l1_partition_mvs, width_mbs, mb_x, mb_y, part);
        let l0_force_zero = direct_zero || ref_idx_l0_final < 0 || (ref_idx_l0_final == 0 && cz);
        let l1_force_zero = direct_zero || ref_idx_l1_final < 0 || (ref_idx_l1_final == 0 && cz);
        mv_l0_per_8x8[part] = if l0_force_zero { Mv::ZERO } else { mv_l0_mb };
        mv_l1_per_8x8[part] = if l1_force_zero { Mv::ZERO } else { mv_l1_mb };
    }

    CabacBDirect {
        ref_idx_l0: ref_idx_l0_final,
        ref_idx_l1: ref_idx_l1_final,
        mv_l0_per_8x8,
        mv_l1_per_8x8,
        direct_zero,
    }
}

/// §8.4.1.2.2 step 7 — colZeroFlag check on the L1 anchor's colocated
/// 8x8 partition. Returns true iff the colocated block is short-term-
/// coded with `refIdxCol == 0` and `|mvCol| <= 1` in both components.
fn cabac_col_zero_flag(
    l1_partition_mvs: &[FrameRefPartitionMv],
    width_mbs: usize,
    mb_x: usize,
    mb_y: usize,
    part_8x8: usize,
) -> bool {
    let idx = (mb_y * width_mbs + mb_x) * 4 + part_8x8;
    let Some(slot) = l1_partition_mvs.get(idx) else {
        return false;
    };
    if slot.is_intra {
        return false;
    }
    if slot.ref_idx_l0 != 0 {
        return false;
    }
    slot.mv_l0.0.abs() <= 1 && slot.mv_l0.1.abs() <= 1
}

/// Round-32 — §8.4.1.2.2 spatial direct derivation output (CABAC side).
/// Same shape as the CAVLC `BDirectDerivation` but local to the CABAC
/// path so we don't have to expose the CAVLC type publicly.
#[derive(Debug, Clone, Copy)]
struct CabacBDirect {
    ref_idx_l0: i32,
    ref_idx_l1: i32,
    mv_l0_per_8x8: [Mv; 4],
    mv_l1_per_8x8: [Mv; 4],
    #[allow(dead_code)]
    direct_zero: bool,
}

impl CabacBDirect {
    /// True iff every 8x8 partition shares the same MV across both
    /// lists. Round-32 only emits `B_Direct_16x16` / `B_Skip` when this
    /// holds (the per-8x8 / mixed paths are deferred — they need the
    /// `B_8x8` syntax + sub_mb_type encoder which doesn't exist for
    /// CABAC yet).
    fn is_uniform(&self) -> bool {
        let l0_uniform = self
            .mv_l0_per_8x8
            .iter()
            .all(|m| *m == self.mv_l0_per_8x8[0]);
        let l1_uniform = self
            .mv_l1_per_8x8
            .iter()
            .all(|m| *m == self.mv_l1_per_8x8[0]);
        l0_uniform && l1_uniform
    }

    fn mv_l0(&self) -> Mv {
        self.mv_l0_per_8x8[0]
    }
    fn mv_l1(&self) -> Mv {
        self.mv_l1_per_8x8[0]
    }
}

// ---------------------------------------------------------------------------
// Round-475 — §8.4.1.3 partition-shape MV-predictor derivation reading
// from the CABAC encoder grid. Mirrors the CAVLC-side
// `mvp_for_b_16x8_partition` / `mvp_for_b_8x16_partition` but operates
// on `CabacEncGrid` and is per-list aware (B-slices need separate L0
// and L1 MVPs).
//
// `inflight_*` arrays describe partitions of the CURRENT MB that have
// already been decoded. For a 16x8 MB the second (bottom) partition
// reads from the first (top) partition's MVs through these arrays;
// likewise for 8x16's right reading from left.
// ---------------------------------------------------------------------------

/// Decide the (mb_x', mb_y', 4x4-x, 4x4-y) coordinate of a §6.4.11 4x4
/// neighbour, allowing -1 / >=4 indices that wrap to neighbour MBs. The
/// CABAC-grid analogue of the CAVLC `neighbour_8x8_partition_mv` mapping
/// step. Returns `None` for unavailable / off-grid neighbours and an
/// inflight partition index when the neighbour is in the same MB.
fn cabac_neighbour_partition_mv(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    bx_4x4: i32,
    by_4x4: i32,
    list: u8,
    inflight_avail: [bool; 4],
    mv_inflight: [Mv; 4],
    ref_inflight: [i32; 4],
) -> NeighbourMv {
    let h = grid.mbs.len() / grid.width_mbs;
    let (nmb_x, nmb_y, lx, ly) = if bx_4x4 < 0 && (0..4).contains(&by_4x4) {
        // Left MB.
        if mb_x == 0 {
            return NeighbourMv::UNAVAILABLE;
        }
        (mb_x - 1, mb_y, 3, by_4x4)
    } else if (0..4).contains(&bx_4x4) && by_4x4 < 0 {
        // Above MB.
        if mb_y == 0 {
            return NeighbourMv::UNAVAILABLE;
        }
        (mb_x, mb_y - 1, bx_4x4, 3)
    } else if bx_4x4 < 0 && by_4x4 < 0 {
        // Above-left MB (D).
        if mb_x == 0 || mb_y == 0 {
            return NeighbourMv::UNAVAILABLE;
        }
        (mb_x - 1, mb_y - 1, 3, 3)
    } else if (0..4).contains(&bx_4x4) && (0..4).contains(&by_4x4) {
        // Same MB — use inflight.
        let part = 2 * (by_4x4 as usize / 2) + (bx_4x4 as usize / 2);
        if inflight_avail[part] {
            return NeighbourMv {
                available: ref_inflight[part] >= 0,
                mb_available: true,
                partition_available: true,
                ref_idx: ref_inflight[part],
                mv: mv_inflight[part],
            };
        } else {
            return NeighbourMv::partition_not_yet_decoded_same_mb();
        }
    } else if (4..).contains(&bx_4x4) && by_4x4 < 0 {
        // Above-right MB.
        if mb_y == 0 || mb_x + 1 >= grid.width_mbs {
            return NeighbourMv::UNAVAILABLE;
        }
        (mb_x + 1, mb_y - 1, bx_4x4 - 4, 3)
    } else {
        return NeighbourMv::UNAVAILABLE;
    };
    if nmb_y >= h {
        return NeighbourMv::UNAVAILABLE;
    }
    let s = grid.at(nmb_x, nmb_y);
    if !s.available {
        return NeighbourMv::UNAVAILABLE;
    }
    if s.is_intra {
        return NeighbourMv::intra_but_mb_available();
    }
    let part = 2 * (ly as usize / 2) + (lx as usize / 2);
    let (ref_idx, mv) = if list == 0 {
        (s.ref_idx_l0_8x8[part], s.mv_l0_8x8[part])
    } else {
        (s.ref_idx_l1_8x8[part], s.mv_l1_8x8[part])
    };
    NeighbourMv {
        available: ref_idx >= 0,
        mb_available: true,
        partition_available: true,
        ref_idx,
        mv,
    }
}

/// §8.4.1.3 — derive mvpLX for one 16x8 partition (top or bottom) of a
/// B MB at `(mb_x, mb_y)` using the CABAC encoder grid. Mirror of the
/// CAVLC-side `mvp_for_b_16x8_partition`.
#[allow(clippy::too_many_arguments)]
fn cabac_mvp_for_b_16x8_partition(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    is_top: bool,
    ref_idx: i32,
    list: u8,
    inflight_avail: [bool; 4],
    mv_inflight: [Mv; 4],
    ref_inflight: [i32; 4],
) -> Mv {
    let by = if is_top { 0i32 } else { 2 };
    let a = cabac_neighbour_partition_mv(
        grid,
        mb_x,
        mb_y,
        -1,
        by,
        list,
        inflight_avail,
        mv_inflight,
        ref_inflight,
    );
    let b = cabac_neighbour_partition_mv(
        grid,
        mb_x,
        mb_y,
        0,
        by - 1,
        list,
        inflight_avail,
        mv_inflight,
        ref_inflight,
    );
    let c = cabac_neighbour_partition_mv(
        grid,
        mb_x,
        mb_y,
        4,
        by - 1,
        list,
        inflight_avail,
        mv_inflight,
        ref_inflight,
    );
    let d = cabac_neighbour_partition_mv(
        grid,
        mb_x,
        mb_y,
        -1,
        by - 1,
        list,
        inflight_avail,
        mv_inflight,
        ref_inflight,
    );
    let shape = if is_top {
        MvpredShape::Partition16x8Top
    } else {
        MvpredShape::Partition16x8Bottom
    };
    let inputs = MvpredInputs::from_abc(a, b, c, ref_idx, shape);
    derive_mvpred_with_d(&inputs, d)
}

/// §8.4.1.3 — derive mvpLX for one 8x16 partition (left or right) of a
/// B MB at `(mb_x, mb_y)` using the CABAC encoder grid.
#[allow(clippy::too_many_arguments)]
fn cabac_mvp_for_b_8x16_partition(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    is_left: bool,
    ref_idx: i32,
    list: u8,
    inflight_avail: [bool; 4],
    mv_inflight: [Mv; 4],
    ref_inflight: [i32; 4],
) -> Mv {
    let bx = if is_left { 0i32 } else { 2 };
    let a = cabac_neighbour_partition_mv(
        grid,
        mb_x,
        mb_y,
        bx - 1,
        0,
        list,
        inflight_avail,
        mv_inflight,
        ref_inflight,
    );
    let b = cabac_neighbour_partition_mv(
        grid,
        mb_x,
        mb_y,
        bx,
        -1,
        list,
        inflight_avail,
        mv_inflight,
        ref_inflight,
    );
    let c = cabac_neighbour_partition_mv(
        grid,
        mb_x,
        mb_y,
        bx + 2,
        -1,
        list,
        inflight_avail,
        mv_inflight,
        ref_inflight,
    );
    let d = cabac_neighbour_partition_mv(
        grid,
        mb_x,
        mb_y,
        bx - 1,
        -1,
        list,
        inflight_avail,
        mv_inflight,
        ref_inflight,
    );
    let shape = if is_left {
        MvpredShape::Partition8x16Left
    } else {
        MvpredShape::Partition8x16Right
    };
    let inputs = MvpredInputs::from_abc(a, b, c, ref_idx, shape);
    derive_mvpred_with_d(&inputs, d)
}

/// §8.4.1.3 — derive mvpLX for one 8x8 sub-MB partition (cell idx ∈
/// {0, 1, 2, 3} in raster Z-order TL/TR/BL/BR) of a B `B_8x8` MB at
/// `(mb_x, mb_y)` using the CABAC encoder grid. Round-475 mixed-cell
/// path. Mirrors the CAVLC-side `mvp_for_p_8x8_partition` (extended for
/// per-list operation in B-slices).
///
/// `cell_decoded[c]` carries whether cell `c` has been processed
/// (decoder analogue: whether `process_partition` has been called on it
/// yet). `mv_inflight[c]` and `ref_inflight[c]` carry that cell's
/// per-list MV and refIdx (`-1` if the list is not used by that cell —
/// e.g. a Direct cell with refIdxL0 < 0, or an explicit L1-only cell on
/// the L0 lookup). When `cell_decoded[c]` is false the MVP function
/// returns the [`NeighbourMv::partition_not_yet_decoded_same_mb`]
/// sentinel; when true but `ref_inflight[c] < 0` it returns
/// `intra_but_mb_available` (matching the decoder's grid behaviour for a
/// processed cell whose other-list-only entry leaves the queried list
/// at the default `(0, 0), -1`).
#[allow(clippy::too_many_arguments)]
fn cabac_mvp_for_b_8x8_partition(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    sub_idx: usize,
    ref_idx: i32,
    list: u8,
    cell_decoded: [bool; 4],
    mv_inflight: [Mv; 4],
    ref_inflight: [i32; 4],
) -> Mv {
    // Top-left 4x4 of this 8x8 partition, in 4x4-block units.
    let sub_x = (sub_idx % 2) as i32;
    let sub_y = (sub_idx / 2) as i32;
    let bx = sub_x * 2;
    let by = sub_y * 2;
    // Partition width = 8 = 2 4x4 blocks → C is at (bx + 2, by - 1).
    let a = cabac_neighbour_partition_mv_b8x8(
        grid,
        mb_x,
        mb_y,
        bx - 1,
        by,
        list,
        cell_decoded,
        mv_inflight,
        ref_inflight,
    );
    let b = cabac_neighbour_partition_mv_b8x8(
        grid,
        mb_x,
        mb_y,
        bx,
        by - 1,
        list,
        cell_decoded,
        mv_inflight,
        ref_inflight,
    );
    let c = cabac_neighbour_partition_mv_b8x8(
        grid,
        mb_x,
        mb_y,
        bx + 2,
        by - 1,
        list,
        cell_decoded,
        mv_inflight,
        ref_inflight,
    );
    let d = cabac_neighbour_partition_mv_b8x8(
        grid,
        mb_x,
        mb_y,
        bx - 1,
        by - 1,
        list,
        cell_decoded,
        mv_inflight,
        ref_inflight,
    );
    let inputs = MvpredInputs::from_abc(a, b, c, ref_idx, MvpredShape::Default);
    derive_mvpred_with_d(&inputs, d)
}

/// Variant of `cabac_neighbour_partition_mv` for the B_8x8 mixed path.
/// The same-MB case distinguishes between "cell decoded" (returns
/// `intra_but_mb_available` when the queried list is unused — partition
/// IS available per §6.4.11.1) and "cell not yet decoded" (returns
/// `partition_not_yet_decoded_same_mb` — partition IS NOT available).
#[allow(clippy::too_many_arguments)]
fn cabac_neighbour_partition_mv_b8x8(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    bx_4x4: i32,
    by_4x4: i32,
    list: u8,
    cell_decoded: [bool; 4],
    mv_inflight: [Mv; 4],
    ref_inflight: [i32; 4],
) -> NeighbourMv {
    let h = grid.mbs.len() / grid.width_mbs;
    let (nmb_x, nmb_y, lx, ly) = if bx_4x4 < 0 && (0..4).contains(&by_4x4) {
        if mb_x == 0 {
            return NeighbourMv::UNAVAILABLE;
        }
        (mb_x - 1, mb_y, 3, by_4x4)
    } else if (0..4).contains(&bx_4x4) && by_4x4 < 0 {
        if mb_y == 0 {
            return NeighbourMv::UNAVAILABLE;
        }
        (mb_x, mb_y - 1, bx_4x4, 3)
    } else if bx_4x4 < 0 && by_4x4 < 0 {
        if mb_x == 0 || mb_y == 0 {
            return NeighbourMv::UNAVAILABLE;
        }
        (mb_x - 1, mb_y - 1, 3, 3)
    } else if (0..4).contains(&bx_4x4) && (0..4).contains(&by_4x4) {
        // Same MB — use cell_decoded + inflight.
        let part = 2 * (by_4x4 as usize / 2) + (bx_4x4 as usize / 2);
        if !cell_decoded[part] {
            return NeighbourMv::partition_not_yet_decoded_same_mb();
        }
        // Cell IS decoded. If the queried list isn't used by that cell
        // (ref_inflight < 0), the decoder grid has the default (0,0)/-1
        // pair → `intra_but_mb_available` (partition available, but list
        // unused → mvLXN=0, refIdxLXN=-1 in §8.4.1.3.2 step 2a sense).
        if ref_inflight[part] < 0 {
            return NeighbourMv::intra_but_mb_available();
        }
        return NeighbourMv {
            available: true,
            mb_available: true,
            partition_available: true,
            ref_idx: ref_inflight[part],
            mv: mv_inflight[part],
        };
    } else if (4..).contains(&bx_4x4) && by_4x4 < 0 {
        if mb_y == 0 || mb_x + 1 >= grid.width_mbs {
            return NeighbourMv::UNAVAILABLE;
        }
        (mb_x + 1, mb_y - 1, bx_4x4 - 4, 3)
    } else {
        return NeighbourMv::UNAVAILABLE;
    };
    if nmb_y >= h {
        return NeighbourMv::UNAVAILABLE;
    }
    let s = grid.at(nmb_x, nmb_y);
    if !s.available {
        return NeighbourMv::UNAVAILABLE;
    }
    if s.is_intra {
        return NeighbourMv::intra_but_mb_available();
    }
    let part = 2 * (ly as usize / 2) + (lx as usize / 2);
    let (ref_idx, mv) = if list == 0 {
        (s.ref_idx_l0_8x8[part], s.mv_l0_8x8[part])
    } else {
        (s.ref_idx_l1_8x8[part], s.mv_l1_8x8[part])
    };
    if ref_idx < 0 {
        return NeighbourMv::intra_but_mb_available();
    }
    NeighbourMv {
        available: true,
        mb_available: true,
        partition_available: true,
        ref_idx,
        mv,
    }
}

/// §9.3.3.1.1.9 — CBF neighbour conditions for a block at the MB level
/// (LumaDC, ChromaDC). Returns `(cond_left, cond_above)`.
///
/// For unavailable neighbour: `current_is_intra ? true : false` (the spec's
/// `unavail_cbf` rule). For I_PCM neighbour: `true`. For skip: `false`.
fn cbf_neighbour_mb_level(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    current_is_intra: bool,
    plane: CbfPlane,
) -> (bool, bool) {
    let pick = |o: Option<&CabacEncMbInfo>| -> bool {
        match o {
            None => current_is_intra,
            Some(info) => {
                if !info.available {
                    current_is_intra
                } else if info.is_i_pcm {
                    true
                } else if info.is_skip {
                    false
                } else {
                    match plane {
                        CbfPlane::LumaDc => info.cbf_luma_dc,
                        CbfPlane::CbDc => info.cbf_cb_dc,
                        CbfPlane::CrDc => info.cbf_cr_dc,
                    }
                }
            }
        }
    };
    (pick(grid.left(mb_x, mb_y)), pick(grid.above(mb_x, mb_y)))
}

#[derive(Clone, Copy)]
enum CbfPlane {
    LumaDc,
    CbDc,
    CrDc,
}

/// §9.3.3.1.1.9 — CBF neighbour conditions for a 4x4 luma AC block of the
/// CURRENT MB. `blk_idx` is the §6.4.3 raster-Z scan index. The "internal
/// neighbour" branch reads the running CBF state of the current MB; the
/// "external neighbour" branch reads from the left/above MB's CBF arrays.
#[allow(clippy::too_many_arguments)]
fn cbf_neighbour_luma_ac(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    current: &CabacEncMbInfo,
    current_is_intra: bool,
    block_type: BlockType,
    blk_idx: u8,
) -> (bool, bool) {
    // 4x4 (x,y) inside the MB for `blk_idx`.
    let (bx, by) = blk4x4_xy(blk_idx);
    let pick = |xn: i32, yn: i32, is_left: bool| -> bool {
        if xn >= 0 && yn >= 0 {
            // Internal — read running CBF of current MB.
            let bi = blk4x4_idx(xn, yn) as usize;
            cbf_luma_for_local(current, block_type, bi)
        } else {
            // External MB.
            let nbr = if is_left {
                grid.left(mb_x, mb_y)
            } else {
                grid.above(mb_x, mb_y)
            };
            let Some(info) = nbr else {
                return current_is_intra;
            };
            if !info.available {
                return current_is_intra;
            }
            if info.is_i_pcm {
                return true;
            }
            if info.is_skip {
                return false;
            }
            // Wrap into neighbour MB.
            let (wx, wy) = if is_left {
                (xn + 16, yn)
            } else {
                (xn, yn + 16)
            };
            let bi = blk4x4_idx(wx, wy) as usize;
            // Check 8x8 CBP gate.
            let blk8 = (bi >> 2) as u8;
            if ((info.cbp_luma >> blk8) & 1) == 0 {
                return false;
            }
            cbf_luma_for_local(info, block_type, bi)
        }
    };
    let cond_a = pick(bx - 1, by, true);
    let cond_b = pick(bx, by - 1, false);
    (cond_a, cond_b)
}

#[inline]
fn blk4x4_xy(idx: u8) -> (i32, i32) {
    let hi = (idx / 4) as i32;
    let lo = (idx % 4) as i32;
    let x_hi = (hi % 2) * 8;
    let y_hi = (hi / 2) * 8;
    let x_lo = (lo % 2) * 4;
    let y_lo = (lo / 2) * 4;
    (x_hi + x_lo, y_hi + y_lo)
}

#[inline]
fn blk4x4_idx(x: i32, y: i32) -> u8 {
    (8 * (y / 8) + 4 * (x / 8) + 2 * ((y % 8) / 4) + ((x % 8) / 4)) as u8
}

/// §9.3.3.1.1.7 — derive `absMvdCompA + absMvdCompB` for the current
/// 4x4 block `blk4x4` of the given list / component, mirroring the
/// decoder-side [`crate::macroblock_layer::cabac_mvd_abs_sum`]. Used
/// for the encoder ctxIdxInc derivation when emitting `mvd_lN` so the
/// encoder and decoder pick the same context.
///
/// `inflight` carries the current MB's per-4x4 |mvd| values for any
/// already-emitted partitions (when the (A, B) lookup falls inside
/// the current MB).
#[allow(clippy::too_many_arguments)]
fn cabac_enc_mvd_abs_sum(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    list: u8,
    comp: MvdComponent,
    blk4x4: u8,
    inflight: &[u32; 16],
) -> u32 {
    let (bx, by) = blk4x4_xy(blk4x4);
    let pick = |xn: i32, yn: i32| -> u32 {
        if xn >= 0 && yn >= 0 {
            // Internal — current MB's already-decoded partition state.
            let idx = blk4x4_idx(xn, yn) as usize;
            return inflight[idx];
        }
        // External neighbour MB.
        let nbr = if xn < 0 && yn >= 0 {
            // Left MB — wrap xn into right edge (xn + 16).
            if mb_x == 0 {
                return 0;
            }
            let info = grid.at(mb_x - 1, mb_y);
            (info, xn + 16, yn)
        } else if xn >= 0 && yn < 0 {
            if mb_y == 0 {
                return 0;
            }
            let info = grid.at(mb_x, mb_y - 1);
            (info, xn, yn + 16)
        } else {
            return 0;
        };
        let (info, nxn, nyn) = nbr;
        if !info.available {
            return 0;
        }
        if info.is_skip || info.is_intra {
            return 0;
        }
        let idx = blk4x4_idx(nxn, nyn) as usize;
        match (list, comp) {
            (0, MvdComponent::X) => info.abs_mvd_l0_x[idx],
            (0, MvdComponent::Y) => info.abs_mvd_l0_y[idx],
            (1, MvdComponent::X) => info.abs_mvd_l1_x[idx],
            _ => info.abs_mvd_l1_y[idx],
        }
    };
    pick(bx - 1, by) + pick(bx, by - 1)
}

#[inline]
fn cbf_luma_for_local(info: &CabacEncMbInfo, block_type: BlockType, bi: usize) -> bool {
    match block_type {
        BlockType::Luma4x4 | BlockType::Luma16x16Ac => {
            info.cbf_luma_4x4.get(bi).copied().unwrap_or(false)
                || info.cbf_luma_ac.get(bi).copied().unwrap_or(false)
        }
        // 4:4:4 chroma planes: coded "like luma" with 16 4x4 AC blocks.
        BlockType::CbIntra16x16Ac | BlockType::CbLuma4x4 => {
            info.cbf_cb_ac_444.get(bi).copied().unwrap_or(false)
        }
        BlockType::CrIntra16x16Ac | BlockType::CrLuma4x4 => {
            info.cbf_cr_ac_444.get(bi).copied().unwrap_or(false)
        }
        _ => false,
    }
}

/// §9.3.3.1.1.9 — CBF for chroma AC sub-blocks. Internal neighbour
/// reads the current MB's running CBF state, external goes to the
/// neighbour MB. `is_cr` selects between Cb and Cr.
#[allow(clippy::too_many_arguments)]
fn cbf_neighbour_chroma_ac(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    current: &CabacEncMbInfo,
    current_is_intra: bool,
    blk_idx: u8,
    is_cr: bool,
    chroma_array_type: u32,
) -> (bool, bool) {
    // Chroma block layout: 2x2 blocks at 4:2:0, 2x4 at 4:2:2.
    // Coordinates in 4-pixel units.
    let cx = ((blk_idx as i32) % 2) * 4;
    let cy = ((blk_idx as i32) / 2) * 4;
    let pick = |xn: i32, yn: i32, is_left: bool| -> bool {
        if xn >= 0 && yn >= 0 {
            // Internal: read current MB's running chroma AC state.
            let bi = ((yn / 4) * 2 + (xn / 4)) as usize;
            if is_cr {
                current.cbf_cr_ac.get(bi).copied().unwrap_or(false)
            } else {
                current.cbf_cb_ac.get(bi).copied().unwrap_or(false)
            }
        } else {
            let nbr = if is_left {
                grid.left(mb_x, mb_y)
            } else {
                grid.above(mb_x, mb_y)
            };
            let Some(info) = nbr else {
                return current_is_intra;
            };
            if !info.available {
                return current_is_intra;
            }
            if info.is_i_pcm {
                return true;
            }
            if info.is_skip {
                return false;
            }
            // Wrap into the neighbour's chroma tile (§9.3.3.1.1.9
            // cat-4 → §6.4.11.5): height 8 at 4:2:0, 16 at 4:2:2 —
            // decoder mirror (`cbf_cond_for` InternalChromaAc).
            let wrap_h = if chroma_array_type == 2 { 16 } else { 8 };
            let (wx, wy) = if is_left {
                (xn + 8, yn)
            } else {
                (xn, yn + wrap_h)
            };
            let bi = ((wy / 4) * 2 + (wx / 4)) as usize;
            if is_cr {
                info.cbf_cr_ac.get(bi).copied().unwrap_or(false)
            } else {
                info.cbf_cb_ac.get(bi).copied().unwrap_or(false)
            }
        }
    };
    let cond_a = pick(cx - 1, cy, true);
    let cond_b = pick(cx, cy - 1, false);
    (cond_a, cond_b)
}

/// Build a NeighbourCtx from the encoder's grid.
fn build_neighbour_ctx(grid: &CabacEncGrid, mb_x: usize, mb_y: usize) -> NeighbourCtx {
    let left = grid.left(mb_x, mb_y);
    let above = grid.above(mb_x, mb_y);
    let mk = |o: Option<&CabacEncMbInfo>| -> (bool, bool, bool, bool, bool, u8, u8, u8, bool) {
        match o {
            None => (false, false, false, false, false, 0, 0, 0, false),
            Some(m) => (
                m.available,
                m.is_skip,
                !m.is_intra,
                m.is_i_pcm,
                m.is_i_nxn,
                m.cbp_luma,
                m.cbp_chroma,
                m.intra_chroma_pred_mode,
                m.is_b_skip_or_direct,
            ),
        }
    };
    let (la, ls, li, lpcm, linxn, lcbpl, lcbpc, licpm, lbsd) = mk(left);
    let (aa, as_, ai, apcm, ainxn, acbpl, acbpc, aicpm, absd) = mk(above);
    NeighbourCtx {
        available_left: la,
        available_above: aa,
        mb_skip_flag_left: ls,
        mb_skip_flag_above: as_,
        left_is_si: false,
        above_is_si: false,
        left_is_i_nxn: linxn,
        above_is_i_nxn: ainxn,
        left_is_b_skip_or_direct: lbsd,
        above_is_b_skip_or_direct: absd,
        left_inter: li,
        above_inter: ai,
        left_is_i_pcm: lpcm,
        above_is_i_pcm: apcm,
        left_intra_chroma_pred_mode_nonzero: licpm != 0,
        above_intra_chroma_pred_mode_nonzero: aicpm != 0,
        left_transform_8x8: left
            .map(|m| m.available && m.transform_size_8x8)
            .unwrap_or(false),
        above_transform_8x8: above
            .map(|m| m.available && m.transform_size_8x8)
            .unwrap_or(false),
        left_cbp_luma: lcbpl,
        above_cbp_luma: acbpl,
        left_cbp_chroma: lcbpc,
        above_cbp_chroma: acbpc,
        left_is_p_or_b_skip: ls,
        above_is_p_or_b_skip: as_,
        // Encoder emits progressive (non-MBAFF) streams only — the
        // legacy MB-level CBP derivation applies (§9.3.3.1.1.4).
        cbp_luma_mbaff: None,
    }
}

// ---------------------------------------------------------------------------
// Per-MB encode helpers.
// ---------------------------------------------------------------------------

pub(super) fn pick_intra16x16_mode(
    frame: &YuvFrame<'_>,
    recon_y: &[u8],
    width: usize,
    height: usize,
    mb_x: usize,
    mb_y: usize,
) -> (I16x16Mode, [i32; 256]) {
    let mut best_mode = I16x16Mode::Dc;
    let mut best_pred = [0i32; 256];
    let mut best_sad = u64::MAX;
    for &mode in &[
        I16x16Mode::Vertical,
        I16x16Mode::Horizontal,
        I16x16Mode::Dc,
        I16x16Mode::Plane,
    ] {
        let Some(pred) = predict_16x16(mode, recon_y, width, height, mb_x, mb_y) else {
            continue;
        };
        // SAD against source.
        let mut sad: u64 = 0;
        for j in 0..16usize {
            for i in 0..16usize {
                let s = frame.y[(mb_y * 16 + j) * width + (mb_x * 16 + i)] as i32;
                sad += (s - pred[j * 16 + i]).unsigned_abs() as u64;
            }
        }
        if sad < best_sad {
            best_sad = sad;
            best_mode = mode;
            best_pred = pred;
        }
    }
    (best_mode, best_pred)
}

pub(super) fn pick_chroma_mode(
    frame_u: &[u8],
    frame_v: &[u8],
    recon_u: &[u8],
    recon_v: &[u8],
    chroma_w: usize,
    chroma_h: usize,
    mb_x: usize,
    mb_y: usize,
) -> (IntraChromaMode, [i32; 64], [i32; 64]) {
    let mut best_mode = IntraChromaMode::Dc;
    let mut best_pred_u = [0i32; 64];
    let mut best_pred_v = [0i32; 64];
    let mut best_sad = u64::MAX;
    for &mode in &[
        IntraChromaMode::Dc,
        IntraChromaMode::Horizontal,
        IntraChromaMode::Vertical,
        IntraChromaMode::Plane,
    ] {
        let Some(pred_u) = predict_chroma_8x8(mode, recon_u, chroma_w, chroma_h, mb_x, mb_y) else {
            continue;
        };
        let Some(pred_v) = predict_chroma_8x8(mode, recon_v, chroma_w, chroma_h, mb_x, mb_y) else {
            continue;
        };
        let sad_u = sad_8x8(frame_u, chroma_w, mb_x * 8, mb_y * 8, &pred_u);
        let sad_v = sad_8x8(frame_v, chroma_w, mb_x * 8, mb_y * 8, &pred_v);
        let sad = sad_u as u64 + sad_v as u64;
        if sad < best_sad {
            best_sad = sad;
            best_mode = mode;
            best_pred_u = pred_u;
            best_pred_v = pred_v;
        }
    }
    (best_mode, best_pred_u, best_pred_v)
}

/// Quantise a 16x16 luma residual: returns per-block (DC, AC quant raster,
/// AC scan) plus a flag for any AC nonzero.
///
/// `trellis` enables the §9.3.3.1.3-aware AC refinement applied per
/// 4x4 block with `skip_dc=true` so the §8.5.10 Hadamard DC chain is
/// not disturbed. The refinement is bitstream-compatible — it only
/// changes which non-zero AC levels are emitted; the decoder is
/// unchanged.
pub(super) fn quantize_intra16x16_luma(
    residual: &[i32; 256],
    qp_y: i32,
    trellis: bool,
    w4: &[i32; 16],
) -> ([i32; 16], [[i32; 16]; 16], [[i32; 16]; 16], bool) {
    // Per-block forward 4x4. The source residual is kept aside per
    // 4x4 block as well so the trellis refinement (which works in the
    // spatial domain) can compute SSD without recomputing slices.
    let mut coeffs_4x4 = [[0i32; 16]; 16];
    let mut residual_4x4 = [[0i32; 16]; 16];
    for blk in 0..16usize {
        let bx = blk % 4;
        let by = blk / 4;
        let mut block = [0i32; 16];
        for j in 0..4 {
            for i in 0..4 {
                block[j * 4 + i] = residual[(by * 4 + j) * 16 + bx * 4 + i];
            }
        }
        residual_4x4[blk] = block;
        coeffs_4x4[blk] = forward_core_4x4(&block);
    }
    // DC matrix.
    let mut dc_coeffs = [0i32; 16];
    for (blk, c) in coeffs_4x4.iter().enumerate() {
        let bx = blk % 4;
        let by = blk / 4;
        dc_coeffs[by * 4 + bx] = c[0];
    }
    let dc_hadamard = forward_hadamard_4x4(&dc_coeffs);
    let dc_levels = quantize_luma_dc_w(&dc_hadamard, qp_y, true, w4[0]);

    // Per-block AC quantise.
    let lambda_q16 = if trellis {
        crate::encoder::transform::trellis_lambda_q16(qp_y)
    } else {
        0
    };
    let mut ac_quant_raster = [[0i32; 16]; 16];
    let mut ac_scan = [[0i32; 16]; 16];
    let mut any_ac_nz = false;
    for blkz in 0..16usize {
        let (bx, by) = LUMA_4X4_BLK[blkz];
        let raster = by * 4 + bx;
        let mut z = quantize_4x4_ac_w(&coeffs_4x4[raster], qp_y, true, w4);
        // Trellis refinement on AC only — DC is rewritten by the
        // §8.5.10 inverse Hadamard at reconstruct time and must stay
        // untouched here. `skip_dc=true` pins z[0] across the refine.
        if trellis && z.iter().any(|&v| v != 0) {
            z = crate::encoder::transform::trellis_refine_4x4_ac_dispatch(
                &residual_4x4[raster],
                &coeffs_4x4[raster],
                &z,
                qp_y,
                lambda_q16,
                true,
                1,
                crate::cabac_ctx::SliceKind::I,
                None,
            );
        }
        ac_quant_raster[raster] = z;
        let scan_ac = zigzag_scan_4x4_ac(&z);
        ac_scan[blkz] = scan_ac;
        if scan_ac.iter().any(|&v| v != 0) {
            any_ac_nz = true;
        }
    }
    (dc_levels, ac_quant_raster, ac_scan, any_ac_nz)
}

/// Reconstruct an Intra_16x16 luma MB into `recon_y`.
#[allow(clippy::too_many_arguments)]
pub(super) fn reconstruct_intra16x16_luma(
    mb_x: usize,
    mb_y: usize,
    width: usize,
    pred: &[i32; 256],
    dc_levels: &[i32; 16],
    ac_quant_raster: &[[i32; 16]; 16],
    cbp_luma: u8,
    qp_y: i32,
    recon_y: &mut [u8],
    w4: &[i32; 16],
) {
    let inv_dc = inverse_hadamard_luma_dc_16x16(dc_levels, qp_y, w4, 8).expect("luma DC inverse");
    for blk in 0..16usize {
        let bx = blk % 4;
        let by = blk / 4;
        let mut coeffs_in = if cbp_luma == 15 {
            ac_quant_raster[blk]
        } else {
            [0i32; 16]
        };
        coeffs_in[0] = inv_dc[by * 4 + bx];
        let r = inverse_transform_4x4_dc_preserved(&coeffs_in, qp_y, w4, 8).expect("inverse 4x4");
        for j in 0..4 {
            for i in 0..4 {
                let px = mb_x * 16 + bx * 4 + i;
                let py = mb_y * 16 + by * 4 + j;
                let p = pred[(by * 4 + j) * 16 + bx * 4 + i];
                recon_y[py * width + px] = (p + r[j * 4 + i]).clamp(0, 255) as u8;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Round-385 — Intra_8x8 (I_NxN with transform_size_8x8_flag = 1) trial
// machinery for the CABAC IDR path.
// ---------------------------------------------------------------------------

/// Snapshot one MB's 16x16 luma recon window for trial rollback.
fn save_mb_luma_window(recon_y: &[u8], width: usize, mb_x: usize, mb_y: usize) -> [u8; 256] {
    let mut out = [0u8; 256];
    for j in 0..16usize {
        let row = (mb_y * 16 + j) * width + mb_x * 16;
        out[j * 16..j * 16 + 16].copy_from_slice(&recon_y[row..row + 16]);
    }
    out
}

fn restore_mb_luma_window(
    recon_y: &mut [u8],
    width: usize,
    mb_x: usize,
    mb_y: usize,
    saved: &[u8; 256],
) {
    for j in 0..16usize {
        let row = (mb_y * 16 + j) * width + mb_x * 16;
        recon_y[row..row + 16].copy_from_slice(&saved[j * 16..j * 16 + 16]);
    }
}

/// SSD of the current recon window vs the source luma MB.
fn mb_luma_ssd(
    frame: &YuvFrame<'_>,
    recon_y: &[u8],
    width: usize,
    mb_x: usize,
    mb_y: usize,
) -> u64 {
    let mut d = 0u64;
    for j in 0..16usize {
        for i in 0..16usize {
            let idx = (mb_y * 16 + j) * width + mb_x * 16 + i;
            let e = (frame.y[idx] as i64) - (recon_y[idx] as i64);
            d += (e * e) as u64;
        }
    }
    d
}

/// Lagrangian cost estimate of the Intra_16x16 luma candidate: the
/// §8.5.10 recon SSD plus a trial-CAVLC rate proxy of the DC + AC
/// blocks at nC = 0 (same decision policy as the CAVLC-path RDO — the
/// proxy only steers the per-MB choice, the emitted syntax is CABAC).
#[allow(clippy::too_many_arguments)]
fn intra16x16_luma_cost_estimate(
    frame: &YuvFrame<'_>,
    recon_y: &mut [u8],
    width: usize,
    mb_x: usize,
    mb_y: usize,
    pred: &[i32; 256],
    dc: &[i32; 16],
    ac_quant: &[[i32; 16]; 16],
    ac_scan: &[[i32; 16]; 16],
    cbp_luma: u8,
    qp_y: i32,
    w4: &[i32; 16],
) -> u64 {
    let saved = save_mb_luma_window(recon_y, width, mb_x, mb_y);
    reconstruct_intra16x16_luma(
        mb_x, mb_y, width, pred, dc, ac_quant, cbp_luma, qp_y, recon_y, w4,
    );
    let d = mb_luma_ssd(frame, recon_y, width, mb_x, mb_y);
    restore_mb_luma_window(recon_y, width, mb_x, mb_y, &saved);

    let mut w = BitWriter::new();
    let dc_scan = zigzag_scan_4x4(dc);
    let _ = encode_residual_block_cavlc(&mut w, CoeffTokenContext::Numeric(0), 16, &dc_scan);
    if cbp_luma == 15 {
        for blk in ac_scan.iter() {
            let _ =
                encode_residual_block_cavlc(&mut w, CoeffTokenContext::Numeric(0), 15, &blk[..15]);
        }
    }
    // +7 — flat mb_type-syntax seed (Table 9-36 suffix width), matching
    // the CAVLC RDO's I_16x16 seeding so the cross-path bias carries over.
    let bits = 7 + w.bits_emitted() as u64;
    cost_combined(d, bits, lambda_ssd(qp_y, true))
}

/// Per-MB Intra_8x8 candidate produced by [`trial_intra8x8_for_cabac`].
struct CabacI8x8Candidate {
    prev_flag: [bool; 4],
    rem: [u8; 4],
    /// Table 8-14 zig-zag scan list per 8x8 quadrant — the blockCat-5
    /// CABAC residual payload.
    scan8: [[i32; 64]; 4],
    blk8_has_nz: [bool; 4],
    cost: u64,
}

/// §8.3.2 Intra_8x8 luma trial for the CABAC IDR path. Mirrors the
/// CAVLC `encode_mb_intra8x8` per-quadrant loop: all nine §8.3.2.2
/// prediction modes (availability-gated), the §8.3.2.1 eq. 8-73
/// `predIntra8x8PredMode` derivation via the shared [`IntraGrid`], the
/// §8.6.4 forward transform + §8.5.13.1 quantiser, and the normative
/// inverse for the local recon. **Commits** the winning recon into
/// `recon_y` and the chosen modes into `intra_grid` — the caller
/// snapshots both and rolls back when the I_16x16 candidate wins.
#[allow(clippy::too_many_arguments)]
fn trial_intra8x8_for_cabac(
    frame: &YuvFrame<'_>,
    recon_y: &mut [u8],
    width: usize,
    mb_x: usize,
    mb_y: usize,
    qp_y: i32,
    intra_grid: &mut IntraGrid,
    w8: &[i32; 64],
) -> CabacI8x8Candidate {
    let lambda = lambda_ssd(qp_y, true);

    // Pre-mark the slot so in-MB neighbour lookups (blocks 1..3) see
    // this MB's earlier-block modes — mirrors the decoder's ordering.
    {
        let s = intra_grid.slot_mut(mb_x, mb_y);
        s.available = true;
        s.is_i_nxn = false;
        s.is_i8x8 = true;
        s.intra_8x8_pred_modes = [2u8; 4];
    }

    let mut prev_flag = [false; 4];
    let mut rem = [0u8; 4];
    let mut scan8 = [[0i32; 64]; 4];
    let mut blk8_has_nz = [false; 4];
    // Same MB-overhead seeding as the CAVLC I_8x8 trial (mb_type +
    // transform_size_8x8_flag + chroma mode + cbp + qp_delta).
    let mb_overhead_bits: u64 = 26;
    let mut cost: u64 = cost_combined(0, mb_overhead_bits, lambda);

    for blk8 in 0..4usize {
        let bx = mb_x * 16 + (blk8 % 2) * 8;
        let by = mb_y * 16 + (blk8 / 2) * 8;
        let predicted = predicted_intra8x8_mode(intra_grid, mb_x, mb_y, blk8);

        let raw = gather_8x8_from_recon(recon_y, width, mb_x, mb_y, blk8);
        let filtered = filter_samples_8x8(&raw, 8);

        let mut best_mode = Intra8x8Mode::Dc;
        let mut best_cost = u64::MAX;
        let mut best_z_raster = [0i32; 64];
        let mut best_recon = [0i32; 64];
        for mode_idx in 0..9u8 {
            let mode = Intra8x8Mode::from_index(mode_idx).expect("mode index in range");
            if !intra8x8_mode_available(mode, &raw.availability) {
                continue;
            }
            let mut pred = [0i32; 64];
            predict_8x8(mode, &filtered, 8, &mut pred);

            let mut res = [0i32; 64];
            for j in 0..8 {
                for i in 0..8 {
                    let s = frame.y[(by + j) * width + bx + i] as i32;
                    res[j * 8 + i] = s - pred[j * 8 + i];
                }
            }
            let w_coeffs = forward_core_8x8(&res);
            let z_raster = quantize_8x8_w(&w_coeffs, qp_y, true, w8);
            let r = inverse_transform_8x8(&z_raster, qp_y, w8, 8).expect("inverse 8x8");
            let mut recon_blk = [0i32; 64];
            let mut d: u64 = 0;
            for j in 0..8 {
                for i in 0..8 {
                    let v = (pred[j * 8 + i] + r[j * 8 + i]).clamp(0, 255);
                    recon_blk[j * 8 + i] = v;
                    let s = frame.y[(by + j) * width + bx + i] as i32;
                    let e = (s - v) as i64;
                    d += (e * e) as u64;
                }
            }

            // Rate proxy: prev_flag (1) + rem (3 on miss) + trial CAVLC
            // of the four §7.4.5.3.3 de-interleaved sub-blocks at nC=0.
            let mut bits: u64 = 1;
            if mode_idx != predicted {
                bits += 3;
            }
            let scan = zigzag_scan_8x8(&z_raster);
            let subs = deinterleave_8x8_to_4x4(&scan);
            let mut trial_w = BitWriter::new();
            for sub in &subs {
                if encode_residual_block_cavlc(&mut trial_w, CoeffTokenContext::Numeric(0), 16, sub)
                    .is_err()
                {
                    break;
                }
            }
            bits += trial_w.bits_emitted() as u64;
            let c = cost_combined(d, bits, lambda);
            if c < best_cost {
                best_cost = c;
                best_mode = mode;
                best_z_raster = z_raster;
                best_recon = recon_blk;
            }
        }

        let chosen = best_mode.as_index();
        cost = cost.saturating_add(best_cost);
        if chosen == predicted {
            prev_flag[blk8] = true;
        } else {
            prev_flag[blk8] = false;
            rem[blk8] = if chosen < predicted {
                chosen
            } else {
                chosen - 1
            };
        }
        intra_grid.slot_mut(mb_x, mb_y).intra_8x8_pred_modes[blk8] = chosen;

        scan8[blk8] = zigzag_scan_8x8(&best_z_raster);
        blk8_has_nz[blk8] = best_z_raster.iter().any(|&v| v != 0);

        // Commit the recon so later blocks (and MBs) predict from it —
        // a zero-residual quadrant reconstructs to pred + 0, exactly
        // what the decoder computes for a cbp-bit-0 quadrant.
        for j in 0..8 {
            for i in 0..8 {
                recon_y[(by + j) * width + bx + i] = best_recon[j * 8 + i] as u8;
            }
        }
    }

    CabacI8x8Candidate {
        prev_flag,
        rem,
        scan8,
        blk8_has_nz,
        cost,
    }
}

/// §8.3.4.5 / §7.3.5.3 — encode one chroma plane of a 4:4:4 Intra_8x8
/// MB under the "coded like luma" rule: each 8x8 quadrant reuses the
/// luma-chosen Intra_8x8 prediction mode on the chroma plane, runs the
/// §8.6.4 forward 8x8 transform + §8.5.13.1 quantiser at the chroma QP
/// and commits the normative inverse into the plane recon. Returns the
/// Table 8-14 scan list + non-zero flag per quadrant (the blockCat-9/13
/// CABAC residual payload). Mirrors the CAVLC `encode_mb_intra8x8_444`
/// chroma half.
fn chroma_plane_i8x8_444_cabac(
    plane_src: &[u8],
    plane_recon: &mut [u8],
    width: usize,
    mb_x: usize,
    mb_y: usize,
    luma_modes: &[u8; 4],
    qp_c: i32,
    w8: &[i32; 64],
) -> ([[i32; 64]; 4], [bool; 4]) {
    let sl8 = *w8;
    let mut scan8 = [[0i32; 64]; 4];
    let mut has_nz = [false; 4];
    for blk8 in 0..4usize {
        let bx = mb_x * 16 + (blk8 % 2) * 8;
        let by = mb_y * 16 + (blk8 / 2) * 8;
        let mode = Intra8x8Mode::from_index(luma_modes[blk8]).expect("mode index in range");
        let raw = gather_8x8_from_recon(plane_recon, width, mb_x, mb_y, blk8);
        let filtered = filter_samples_8x8(&raw, 8);
        let mut pred = [0i32; 64];
        predict_8x8(mode, &filtered, 8, &mut pred);
        let mut res = [0i32; 64];
        for j in 0..8 {
            for i in 0..8 {
                let s = plane_src[(by + j) * width + bx + i] as i32;
                res[j * 8 + i] = s - pred[j * 8 + i];
            }
        }
        let w_coeffs = forward_core_8x8(&res);
        let z_raster = quantize_8x8_w(&w_coeffs, qp_c, true, &sl8);
        let r = inverse_transform_8x8(&z_raster, qp_c, &sl8, 8).expect("inverse 8x8");
        for j in 0..8 {
            for i in 0..8 {
                let v = (pred[j * 8 + i] + r[j * 8 + i]).clamp(0, 255);
                plane_recon[(by + j) * width + bx + i] = v as u8;
            }
        }
        scan8[blk8] = zigzag_scan_8x8(&z_raster);
        has_nz[blk8] = z_raster.iter().any(|&v| v != 0);
    }
    (scan8, has_nz)
}

/// §9.3.3.1.1.9 cat 5 / 9 / 13 — coded_block_flag cond terms for an
/// 8x8 transform block (encoder mirror of the decoder's
/// `CbfLoc::Internal8x8` arm). transBlockN is assigned only when the
/// neighbour MB used `transform_size_8x8_flag == 1` AND its CBP bit
/// covers the wrapped 8x8 index; the 8x8 CBF is folded into the four
/// per-plane 4x4 slots (top-left slot carries the value).
fn cbf_neighbour_8x8(
    grid: &CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    current: &CabacEncMbInfo,
    current_is_intra: bool,
    block_type: BlockType,
    blk8: usize,
) -> (bool, bool) {
    let folded = |info: &CabacEncMbInfo, b8: usize| -> bool {
        let bi = b8 * 4;
        match block_type {
            BlockType::Luma8x8 => info.cbf_luma_4x4.get(bi).copied().unwrap_or(false),
            BlockType::Cb8x8 => info.cbf_cb_ac_444.get(bi).copied().unwrap_or(false),
            BlockType::Cr8x8 => info.cbf_cr_ac_444.get(bi).copied().unwrap_or(false),
            _ => false,
        }
    };
    let x8 = (blk8 % 2) as i32;
    let y8 = (blk8 / 2) as i32;
    let pick = |xn: i32, yn: i32, is_left: bool| -> bool {
        if xn >= 0 && yn >= 0 {
            // Internal — the current MB's progressive folded state
            // (CBP-bit-0 quadrants stay false, matching the spec's
            // "transBlockN not available → 0" rule).
            folded(current, (yn * 2 + xn) as usize)
        } else {
            let nbr = if is_left {
                grid.left(mb_x, mb_y)
            } else {
                grid.above(mb_x, mb_y)
            };
            let Some(info) = nbr else {
                return current_is_intra;
            };
            if !info.available {
                return current_is_intra;
            }
            if info.is_i_pcm {
                return true;
            }
            if info.is_skip {
                return false;
            }
            let (wx8, wy8) = if is_left { (xn + 2, yn) } else { (xn, yn + 2) };
            let blk8n = (wy8 * 2 + wx8) as usize;
            if ((info.cbp_luma >> blk8n) & 1) == 0 || !info.transform_size_8x8 {
                return false;
            }
            folded(info, blk8n)
        }
    };
    (pick(x8 - 1, y8, true), pick(x8, y8 - 1, false))
}

/// Encode a chroma plane (Cb or Cr) for an Intra_16x16 MB at 4:2:0.
/// Returns (dc_levels[4], ac_scan[4][16], ac_quant_raster[4][16],
/// any_dc_nz, any_ac_nz, recon_residual[64]).
///
/// `trellis` (round-151) gates the §9.3.3.1.3-aware AC refinement
/// applied per 4x4 block with `skip_dc=true` so the §8.5.11.1
/// 2×2 chroma-DC Hadamard chain is not disturbed. The refinement is
/// bitstream-compatible — it only changes which non-zero AC levels
/// are emitted; the decoder is unchanged.
#[allow(clippy::type_complexity)]
pub(super) fn encode_chroma_intra16x16_420(
    frame_c: &[u8],
    recon_c: &[u8],
    chroma_w: usize,
    chroma_h: usize,
    mb_x: usize,
    mb_y: usize,
    mode: IntraChromaMode,
    qp_c: i32,
    trellis: bool,
    w4: &[i32; 16],
) -> (
    [i32; 4],
    [[i32; 16]; 4],
    [[i32; 16]; 4],
    bool,
    bool,
    [i32; 64],
) {
    let _ = recon_c;
    let pred = predict_chroma_8x8(mode, recon_c, chroma_w, chroma_h, mb_x, mb_y).unwrap();
    // Residual.
    let mut residual = [0i32; 64];
    for j in 0..8usize {
        for i in 0..8usize {
            let s = frame_c[(mb_y * 8 + j) * chroma_w + (mb_x * 8 + i)] as i32;
            residual[j * 8 + i] = s - pred[j * 8 + i];
        }
    }
    // Per-block 4x4 forward. Keep the spatial-domain residual aside per
    // block so the trellis refinement (operating in pixel SSD) can run
    // without recomputing slices.
    let mut residual_4x4 = [[0i32; 16]; 4];
    let mut blocks = [[0i32; 16]; 4];
    for blk in 0..4usize {
        let bx = blk % 2;
        let by = blk / 2;
        for j in 0..4 {
            for i in 0..4 {
                blocks[blk][j * 4 + i] = residual[(by * 4 + j) * 8 + bx * 4 + i];
            }
        }
        residual_4x4[blk] = blocks[blk];
        blocks[blk] = forward_core_4x4(&blocks[blk]);
    }
    // DC matrix (4 entries).
    let dc_in = [blocks[0][0], blocks[1][0], blocks[2][0], blocks[3][0]];
    let dc_had = forward_hadamard_2x2(&dc_in);
    let dc_levels = quantize_chroma_dc_w(&dc_had, qp_c, true, w4[0]);
    // Per-block AC. Trellis (round-151) refines on `skip_dc=true` so the
    // §8.5.11.1 chroma-DC inverse Hadamard chain stays bit-exact.
    let lambda_q16 = if trellis {
        crate::encoder::transform::trellis_lambda_q16(qp_c)
    } else {
        0
    };
    let mut ac_quant = [[0i32; 16]; 4];
    let mut ac_scan = [[0i32; 16]; 4];
    let mut any_ac_nz = false;
    for blk in 0..4usize {
        let mut z = quantize_4x4_ac_w(&blocks[blk], qp_c, true, w4);
        if trellis && z.iter().any(|&v| v != 0) {
            z = crate::encoder::transform::trellis_refine_4x4_ac_dispatch(
                &residual_4x4[blk],
                &blocks[blk],
                &z,
                qp_c,
                lambda_q16,
                true,
                4,
                crate::cabac_ctx::SliceKind::I,
                None,
            );
        }
        ac_quant[blk] = z;
        let s = zigzag_scan_4x4_ac(&z);
        ac_scan[blk] = s;
        if s.iter().any(|&v| v != 0) {
            any_ac_nz = true;
        }
    }
    let any_dc_nz = dc_levels.iter().any(|&v| v != 0);

    // Inverse path for recon (use the inverse Hadamard + inverse 4x4 with
    // DC overwritten).
    let inv_dc =
        inverse_hadamard_chroma_dc_420(&dc_levels, qp_c, w4, 8).expect("chroma DC inverse");
    let mut recon_residual = [0i32; 64];
    for blk in 0..4usize {
        let bx = blk % 2;
        let by = blk / 2;
        let mut coeffs_in = ac_quant[blk];
        // Note: the decoder reads chroma AC blocks ONLY when cbp_chroma==2.
        // For DC-only (cbp_chroma==1) the AC slots are zero when decoded.
        // We'll handle this in the caller by zeroing if DC-only.
        coeffs_in[0] = inv_dc[blk];
        let r = inverse_transform_4x4_dc_preserved(&coeffs_in, qp_c, w4, 8)
            .expect("inverse 4x4 chroma");
        for j in 0..4 {
            for i in 0..4 {
                recon_residual[(by * 4 + j) * 8 + bx * 4 + i] = r[j * 4 + i];
            }
        }
    }
    (
        dc_levels,
        ac_scan,
        ac_quant,
        any_dc_nz,
        any_ac_nz,
        recon_residual,
    )
}

// ---------------------------------------------------------------------------
// IDR / P entry points.
// ---------------------------------------------------------------------------

impl Encoder {
    /// Round-30 — encode an IDR access unit using **CABAC** entropy coding.
    /// `EncoderConfig::cabac` must be `true` and `profile_idc >= 77`.
    pub fn encode_idr_cabac(&self, frame: &YuvFrame<'_>) -> EncodedIdr {
        crate::encoder::transform::set_trellis_full(self.cfg.trellis_full);
        self.encode_idr_cabac_with_qp(frame, self.config().qp)
    }

    /// [`encode_idr_cabac`](Self::encode_idr_cabac) with a per-frame
    /// QP override. The PPS keeps `pic_init_qp_minus26 = cfg.qp - 26`;
    /// the §7.4.3 `slice_qp_delta` moves this picture to `frame_qp`,
    /// and the §9.3.1.1 context initialisation runs at the resulting
    /// SliceQP_Y. `frame_qp` must be in 0..=51.
    pub fn encode_idr_cabac_with_qp(&self, frame: &YuvFrame<'_>, frame_qp: i32) -> EncodedIdr {
        self.encode_idr_cabac_impl(frame, frame_qp, None)
    }

    /// [`encode_idr_cabac_with_qp`](Self::encode_idr_cabac_with_qp)
    /// plus **MB-row QP modulation** toward a whole-picture bit budget
    /// (round 430) — the IDR counterpart of
    /// [`encode_p_cabac_rate_adaptive`](Self::encode_p_cabac_rate_adaptive).
    /// IDR pictures are the largest of a CBR GOP, so a mid-frame
    /// overshoot here is exactly where the VBV retry loop used to pay
    /// a whole re-encode; row modulation absorbs most of it in-slice.
    /// Row-QP steps ride §7.4.5 `mb_qp_delta` under the §9.3.3.1.1.5
    /// prev-delta-nonzero context chain (Intra_16x16 always carries
    /// the delta; I_NxN only when cbp > 0, resetting the chain
    /// otherwise). 4:2:0 only, mirroring the P-path entry.
    pub fn encode_idr_cabac_rate_adaptive(
        &self,
        frame: &YuvFrame<'_>,
        frame_qp: i32,
        frame_budget_bits: u64,
    ) -> EncodedIdr {
        assert_eq!(
            self.config().chroma_format_idc,
            1,
            "encode_idr_cabac_rate_adaptive requires 4:2:0"
        );
        self.encode_idr_cabac_impl(frame, frame_qp, Some(frame_budget_bits))
    }

    fn encode_idr_cabac_impl(
        &self,
        frame: &YuvFrame<'_>,
        frame_qp: i32,
        row_budget_bits: Option<u64>,
    ) -> EncodedIdr {
        // The quantiser's trellis mode is per-thread state: set it on
        // whichever thread codes this picture.
        crate::encoder::transform::set_trellis_full(self.cfg.trellis_full);
        assert!(
            (0..=51).contains(&frame_qp),
            "frame_qp {frame_qp} out of 0..=51"
        );
        let cfg = self.config();
        assert!(
            cfg.cabac,
            "encode_idr_cabac requires EncoderConfig::cabac = true",
        );
        assert!(
            cfg.profile_idc >= 77,
            "CABAC requires Main profile or higher (got profile_idc={})",
            cfg.profile_idc,
        );
        assert!(
            matches!(cfg.chroma_format_idc, 0..=3),
            "encode_idr_cabac supports chroma_format_idc 0 (4:0:0), 1 (4:2:0), 2 (4:2:2) and 3 (4:4:4)",
        );
        // Round-397 — non-flat scaling matrices run under CABAC at
        // every chroma format (see encode_idr). The trellis
        // refinements still assume flat dequantisation.
        if !cfg.scaling_matrix.is_flat() {
            assert!(
                !cfg.trellis_quant_intra && !cfg.trellis_quant_intra_chroma,
                "trellis intra refinement assumes flat scaling lists",
            );
            if let crate::encoder::ScalingMatrixMode::SeqCustom(l)
            | crate::encoder::ScalingMatrixMode::PicCustom(l) = cfg.scaling_matrix
            {
                assert!(
                    l.is_valid(),
                    "custom scaling-list values must all be in 1..=255",
                );
            }
        }

        let width = cfg.width as usize;
        let height = cfg.height as usize;
        let width_mbs = (cfg.width / 16) as usize;
        let height_mbs = (cfg.height / 16) as usize;
        // §6.2 Table 6-1 — chroma plane dimensions.
        let chroma_w = match cfg.chroma_format_idc {
            0 => 0,
            3 => width,
            _ => width / 2,
        };
        let chroma_h = match cfg.chroma_format_idc {
            0 => 0,
            2 | 3 => height,
            _ => height / 2,
        };

        // §8.5.8 BD-aware chroma-QP. `qp_bd_offset_c = 6 *
        // bit_depth_chroma_minus8` extends the eq. 8-311 qPI clamp
        // from 0..=51 to −QpBdOffsetC..=51. Today the SPS pins
        // bit_depth_chroma_minus8=0 (round-30 scope), so this is
        // equivalent to the legacy 8-bit shim; the BD-aware call lets
        // a future High10/422/444 round wire a non-zero BD without
        // re-touching the encoder math.
        let qp_bd_offset_c = qp_bd_offset(cfg.bit_depth_chroma_minus8);
        // §7.4.5 decoded-QP chain (round 430) — see
        // `encode_p_cabac_impl`: `chain_qp` is the decoder's rolling
        // QP_Y, `want_qp` the row-modulated target. Without a row
        // budget both stay at `frame_qp` and the bitstream matches the
        // pre-round-430 output exactly.
        let mut chain_qp = frame_qp;
        let mut want_qp = frame_qp;

        // SPS / PPS bytes — shared with the CAVLC IDR path
        // (`Encoder::parameter_sets`).
        let (sps, pps) = self.parameter_sets(true);
        let mut stream: Vec<u8> = Vec::new();
        stream.extend_from_slice(&build_nal_unit(3, NalUnitType::Sps, &sps));
        stream.extend_from_slice(&build_nal_unit(3, NalUnitType::Pps, &pps));

        // Slice header.
        let mut sw = BitWriter::new();
        write_idr_i_slice_header(
            &mut sw,
            &IdrSliceHeaderConfig {
                first_mb_in_slice: 0,
                slice_type_raw: 7,
                pic_parameter_set_id: 0,
                colour_plane_id: cfg.colour_plane_id,
                frame_num: 0,
                frame_num_bits: 8,
                idr_pic_id: self.idr_pic_id(),
                pic_order_cnt_lsb: 0,
                poc_lsb_bits: 8,
                slice_qp_delta: frame_qp - cfg.qp,
                // Disable deblocking for 4:4:4 — the deblock module's
                // chroma filter assumes 4:2:0 8x8 planes; 4:4:4 uses the
                // luma filter on full-size chroma planes which is not yet
                // wired in the deblock layer.
                disable_deblocking_filter_idc: if cfg.chroma_format_idc == 3 { 1 } else { 0 },
                slice_alpha_c0_offset_div2: 0,
                slice_beta_offset_div2: 0,
                field: FieldPicSignal::FrameMbsOnly,
                idr: true,
                nal_ref_idc: 3,
                long_term_reference_flag: false,
                mmco: &[],
                redundant_pic_cnt: None,
                slice_group_change_cycle: None,
            },
        );
        // §7.3.4 — cabac_alignment_one_bit until byte aligned.
        while !sw.byte_aligned() {
            sw.u(1, 1);
        }

        // ---- CABAC engine setup ----
        let mut cabac = CabacEncoder::new();
        // §9.3.1.1 — context variables initialise from SliceQP_Y (the
        // slice-header QP), NOT the row-modulated per-MB QP.
        let mut ctxs = CabacContexts::init(SliceKind::I, None, frame_qp).expect("ctx init");

        // §8.5.9 — effective intra weightScale (round-391): all intra
        // shapes on this path quantise / dequantise under it. Flat mode
        // reduces to the legacy all-16 arithmetic.
        let wq_i = cfg.scaling_matrix.intra_weights();

        let mut recon_y = vec![0u8; width * height];
        let mut recon_u = vec![0u8; chroma_w * chroma_h];
        let mut recon_v = vec![0u8; chroma_w * chroma_h];
        let mut grid = CabacEncGrid::new(width_mbs, height_mbs);
        let mut mb_dbl: Vec<MbDeblockInfo> = vec![MbDeblockInfo::default(); width_mbs * height_mbs];

        // §9.3.3.1.1.5 — prev_mb_qp_delta_nonzero is per-slice rolling state.
        let mut prev_mb_qp_delta_nonzero = false;

        // Round-385 — §8.3.2.1 pred-mode grid + per-picture Intra_8x8
        // counter for the `transform_8x8` trial.
        let mut intra_grid = IntraGrid::new(width_mbs, height_mbs);
        let mut i8x8_mb_count = 0u32;

        for mb_y in 0..height_mbs {
            // Round 430 — MB-row QP modulation (IDR): identical
            // response curve to `encode_p_cabac_impl` (see there for
            // the rationale on the asymmetric clamp windows).
            if let Some(budget) = row_budget_bits
                && mb_y > 0
                && budget > 0
            {
                let frac = mb_y as f64 / height_mbs as f64;
                let spent = (sw.bits_emitted() + cabac.bits_emitted()) as f64;
                let expected = (budget as f64 * frac).max(1.0);
                let ratio = spent.max(1.0) / expected;
                let adj = if ratio >= 1.0 {
                    (6.0 * ratio.log2()).round() as i32
                } else {
                    (3.0 * ratio.log2()).round() as i32
                };
                let mut new_want = frame_qp + adj;
                if new_want < frame_qp && frac < 0.6 {
                    new_want = frame_qp;
                }
                want_qp = new_want
                    .clamp(want_qp - 1, want_qp + 2)
                    .clamp(frame_qp - 2, frame_qp + 6)
                    .clamp(0, 51);
            }
            let qp_y = want_qp;
            let qp_c = qp_y_to_qp_c_with_bd_offset(qp_y, 0, qp_bd_offset_c);
            for mb_x in 0..width_mbs {
                let mb_addr = mb_y * width_mbs + mb_x;
                let nb = build_neighbour_ctx(&grid, mb_x, mb_y);

                // Pick intra modes. 4:2:0 picks the chroma mode here;
                // 4:2:2 delegates to `encode_chroma_block` below (8x16
                // tile geometry); 4:4:4 reuses the luma mode (§8.3.4.1).
                let (luma_mode, luma_pred) =
                    pick_intra16x16_mode(frame, &recon_y, width, height, mb_x, mb_y);
                let mut chroma_mode = IntraChromaMode::Dc;
                if cfg.chroma_format_idc == 1 {
                    let (m, _, _) = pick_chroma_mode(
                        frame.u, frame.v, &recon_u, &recon_v, chroma_w, chroma_h, mb_x, mb_y,
                    );
                    chroma_mode = m;
                }

                // Residual + transform + quant.
                let mut residual = [0i32; 256];
                for j in 0..16usize {
                    for i in 0..16usize {
                        let s = frame.y[(mb_y * 16 + j) * width + (mb_x * 16 + i)] as i32;
                        residual[j * 16 + i] = s - luma_pred[j * 16 + i];
                    }
                }
                let (luma_dc, luma_ac_quant, luma_ac_scan, any_luma_ac_nz) =
                    quantize_intra16x16_luma(&residual, qp_y, cfg.trellis_quant_intra, &wq_i.w4);
                let mut cbp_luma: u8 = if any_luma_ac_nz { 15 } else { 0 };

                // Round-385 — Intra_8x8 trial under `transform_8x8`
                // (4:2:0 only, asserted above). The trial commits its
                // recon + pred modes; the loser is rolled back.
                // Round-388 — the I_16x16-vs-Intra_8x8 trial runs at
                // every chroma format. The cost estimates are
                // luma-only (CAVLC-rate proxy); at 4:4:4 the chroma
                // planes follow the winning luma shape (§8.3.4.5 /
                // §7.3.5.3 coded-like-luma), so the luma decision is a
                // proxy for the whole-MB trade-off.
                let mut i8x8_cand: Option<CabacI8x8Candidate> = None;
                if cfg.transform_8x8 {
                    let cost16 = intra16x16_luma_cost_estimate(
                        frame,
                        &mut recon_y,
                        width,
                        mb_x,
                        mb_y,
                        &luma_pred,
                        &luma_dc,
                        &luma_ac_quant,
                        &luma_ac_scan,
                        cbp_luma,
                        qp_y,
                        &wq_i.w4,
                    );
                    let window_saved = save_mb_luma_window(&recon_y, width, mb_x, mb_y);
                    let slot_saved = intra_grid.slot(mb_x, mb_y).clone();
                    let cand = trial_intra8x8_for_cabac(
                        frame,
                        &mut recon_y,
                        width,
                        mb_x,
                        mb_y,
                        qp_y,
                        &mut intra_grid,
                        &wq_i.w8,
                    );
                    if cand.cost < cost16 {
                        i8x8_cand = Some(cand);
                    } else {
                        restore_mb_luma_window(&mut recon_y, width, mb_x, mb_y, &window_saved);
                        *intra_grid.slot_mut(mb_x, mb_y) = slot_saved;
                    }
                }

                // --------------- chroma encode (4:2:0 vs 4:4:4) ---------------
                //
                // 4:4:4: chroma coded "like luma" per §7.3.5.3:
                //   • encode_chroma_intra16x16_444 both modifies recon_u/v and
                //     returns the quantized DC + AC arrays for CABAC emit.
                //   • cbp_chroma stays 0 (the 4:4:4 cbp is folded into mb_type
                //     via cbp_luma per §7.4.5.1 Table 7-11).
                //   • intra_chroma_pred_mode is NOT emitted (§7.3.5.1 note).
                //
                // 4:2:0: legacy path with separate ChromaDc/ChromaAc blocks.

                // 4:4:4 chroma residual arrays (only populated when fmt==3).
                let mut cb_dc_444 = [0i32; 16];
                let mut cr_dc_444 = [0i32; 16];
                let mut cb_ac_scan_444 = [[0i32; 16]; 16];
                let mut cr_ac_scan_444 = [[0i32; 16]; 16];
                // 4:4:4 Intra_8x8 chroma residual (blockCat-9/13 payload;
                // only populated when fmt==3 AND the MB is Intra_8x8).
                let mut cb_scan8_444 = [[0i32; 64]; 4];
                let mut cr_scan8_444 = [[0i32; 64]; 4];
                let mut cb8_nz_444 = [false; 4];
                let mut cr8_nz_444 = [false; 4];
                // 4:2:0 chroma residual arrays (only populated when fmt==1).
                let mut cb_dc_420 = [0i32; 4];
                let mut cr_dc_420 = [0i32; 4];
                let mut cb_ac_scan_420 = [[0i32; 16]; 4];
                let mut cr_ac_scan_420 = [[0i32; 16]; 4];
                // 4:2:2 chroma block (only populated when fmt==2).
                let mut chroma_422: Option<super::ChromaBlock> = None;
                let cbp_chroma: u8;

                if cfg.chroma_format_idc == 2 {
                    // 4:2:2 — §8.5.11.2 chain (mode pick + 4x2-Hadamard
                    // DC + per-4x4 AC + recon residual) shared with the
                    // CAVLC path.
                    let cbk = super::encode_chroma_block(
                        2, frame.u, frame.v, &recon_u, &recon_v, chroma_w, chroma_h, mb_x, mb_y,
                        qp_c, &wq_i.w4, None,
                    );
                    chroma_mode = cbk.pred_mode;
                    cbp_chroma = cbk.cbp_chroma;
                    super::install_chroma_recon(
                        2,
                        chroma_w,
                        mb_x,
                        mb_y,
                        &cbk,
                        &mut recon_u,
                        &mut recon_v,
                    );
                    chroma_422 = Some(cbk);
                } else if cfg.chroma_format_idc == 3 && i8x8_cand.is_some() {
                    // 4:4:4 Intra_8x8 — §8.3.4.5 chroma coded like luma
                    // with the 8x8 transform at the chroma QP, reusing
                    // the per-quadrant luma-chosen modes.
                    let luma_modes = intra_grid.slot(mb_x, mb_y).intra_8x8_pred_modes;
                    let (cbs, cbnz) = chroma_plane_i8x8_444_cabac(
                        frame.u,
                        &mut recon_u,
                        chroma_w,
                        mb_x,
                        mb_y,
                        &luma_modes,
                        qp_c,
                        &wq_i.w8,
                    );
                    cb_scan8_444 = cbs;
                    cb8_nz_444 = cbnz;
                    let (crs, crnz) = chroma_plane_i8x8_444_cabac(
                        frame.v,
                        &mut recon_v,
                        chroma_w,
                        mb_x,
                        mb_y,
                        &luma_modes,
                        qp_c,
                        &wq_i.w8,
                    );
                    cr_scan8_444 = crs;
                    cr8_nz_444 = crnz;
                    cbp_chroma = 0;
                } else if cfg.chroma_format_idc == 3 {
                    // 4:4:4 — encode and reconstruct directly into recon_u/v.
                    let (cdc, cac, _, any_cb_ac_nz, _) = encode_chroma_intra16x16_444(
                        frame.u,
                        &mut recon_u,
                        chroma_w,
                        chroma_h,
                        mb_x,
                        mb_y,
                        luma_mode,
                        qp_c,
                        cfg.trellis_quant_intra_chroma,
                        &wq_i.w4,
                    );
                    cb_dc_444 = cdc;
                    cb_ac_scan_444 = cac;
                    let (cdc2, cac2, _, any_cr_ac_nz, _) = encode_chroma_intra16x16_444(
                        frame.v,
                        &mut recon_v,
                        chroma_w,
                        chroma_h,
                        mb_x,
                        mb_y,
                        luma_mode,
                        qp_c,
                        cfg.trellis_quant_intra_chroma,
                        &wq_i.w4,
                    );
                    cr_dc_444 = cdc2;
                    cr_ac_scan_444 = cac2;
                    // §7.4.5.1 / §7.3.5.3 — for 4:4:4 cbp_chroma is always 0
                    // (chroma coded "like luma"). The chroma AC gate is
                    // cbp_luma == 15, so promote cbp_luma when any chroma
                    // plane has nonzero AC, mirroring the CAVLC path (mod.rs
                    // line "if cb_nz || cr_nz { cbp_luma = 15 }").
                    if any_cb_ac_nz || any_cr_ac_nz {
                        cbp_luma = 15;
                    }
                    cbp_chroma = 0;
                } else if cfg.chroma_format_idc == 0 {
                    // Round-448 — 4:0:0: no chroma planes, no chroma
                    // syntax (§7.3.5.1 / §7.3.5.3 at ChromaArrayType 0).
                    cbp_chroma = 0;
                } else {
                    // 4:2:0 encode.
                    let (cdc, cac, _, _, any_cb_ac_nz, cb_res) = encode_chroma_intra16x16_420(
                        frame.u,
                        &recon_u,
                        chroma_w,
                        chroma_h,
                        mb_x,
                        mb_y,
                        chroma_mode,
                        qp_c,
                        cfg.trellis_quant_intra_chroma,
                        &wq_i.w4,
                    );
                    let (cdc2, cac2, _, _, any_cr_ac_nz, cr_res) = encode_chroma_intra16x16_420(
                        frame.v,
                        &recon_v,
                        chroma_w,
                        chroma_h,
                        mb_x,
                        mb_y,
                        chroma_mode,
                        qp_c,
                        cfg.trellis_quant_intra_chroma,
                        &wq_i.w4,
                    );
                    cb_dc_420 = cdc;
                    cr_dc_420 = cdc2;
                    cb_ac_scan_420 = cac;
                    cr_ac_scan_420 = cac2;
                    let any_dc_nz =
                        cb_dc_420.iter().any(|&v| v != 0) || cr_dc_420.iter().any(|&v| v != 0);
                    let any_ac_nz = any_cb_ac_nz || any_cr_ac_nz;
                    cbp_chroma = if any_ac_nz {
                        2
                    } else if any_dc_nz {
                        1
                    } else {
                        0
                    };

                    // Reconstruct chroma into recon buffers.
                    let chroma_pred_u =
                        predict_chroma_8x8(chroma_mode, &recon_u, chroma_w, chroma_h, mb_x, mb_y)
                            .unwrap();
                    let chroma_pred_v =
                        predict_chroma_8x8(chroma_mode, &recon_v, chroma_w, chroma_h, mb_x, mb_y)
                            .unwrap();
                    let recon_cb_res = if cbp_chroma == 2 {
                        cb_res
                    } else if cbp_chroma == 1 {
                        chroma_residual_dc_only(&cb_dc_420, qp_c, &wq_i.w4)
                    } else {
                        [0i32; 64]
                    };
                    let recon_cr_res = if cbp_chroma == 2 {
                        cr_res
                    } else if cbp_chroma == 1 {
                        chroma_residual_dc_only(&cr_dc_420, qp_c, &wq_i.w4)
                    } else {
                        [0i32; 64]
                    };
                    for j in 0..8usize {
                        for i in 0..8usize {
                            let cy = mb_y * 8 + j;
                            let cx = mb_x * 8 + i;
                            recon_u[cy * chroma_w + cx] =
                                (chroma_pred_u[j * 8 + i] + recon_cb_res[j * 8 + i]).clamp(0, 255)
                                    as u8;
                            recon_v[cy * chroma_w + cx] =
                                (chroma_pred_v[j * 8 + i] + recon_cr_res[j * 8 + i]).clamp(0, 255)
                                    as u8;
                        }
                    }
                }

                // §7.4.5.1 — cbp_luma for the emitted MB: I_16x16 codes
                // 0/15 via mb_type; Intra_8x8 codes a per-quadrant CBP.
                let cbp_luma_i8x8: u8 = i8x8_cand
                    .as_ref()
                    .map(|c| {
                        let mut v = 0u8;
                        for (b, &nz) in c.blk8_has_nz.iter().enumerate() {
                            // §7.4.5.1 at ChromaArrayType == 3: a
                            // quadrant's CBP bit covers all three planes.
                            if nz
                                || (cfg.chroma_format_idc == 3 && (cb8_nz_444[b] || cr8_nz_444[b]))
                            {
                                v |= 1 << b;
                            }
                        }
                        v
                    })
                    .unwrap_or(0);

                if i8x8_cand.is_none() {
                    // Reconstruct luma (the Intra_8x8 trial already
                    // committed its recon when it won).
                    reconstruct_intra16x16_luma(
                        mb_x,
                        mb_y,
                        width,
                        &luma_pred,
                        &luma_dc,
                        &luma_ac_quant,
                        cbp_luma,
                        qp_y,
                        &mut recon_y,
                        &wq_i.w4,
                    );
                }

                // ---- CABAC emit ----
                if let Some(c8) = &i8x8_cand {
                    // §7.3.5 — mb_type = I_NxN (Table 9-36 row 0), then
                    // transform_size_8x8_flag = 1 immediately after.
                    encode_mb_type_i(&mut cabac, &mut ctxs, &nb, 0);
                    encode_transform_size_8x8_flag(&mut cabac, &mut ctxs, &nb, true);
                    // §7.3.5.1 mb_pred — four prev/rem Intra_8x8 pairs
                    // (ctxIdx 68/69, shared with the Intra_4x4 forms).
                    for blk8 in 0..4usize {
                        encode_prev_intra_pred_mode_flag(&mut cabac, &mut ctxs, c8.prev_flag[blk8]);
                        if !c8.prev_flag[blk8] {
                            encode_rem_intra_pred_mode(&mut cabac, &mut ctxs, c8.rem[blk8] as u32);
                        }
                    }
                    // §7.3.5.1 — intra_chroma_pred_mode is absent when
                    // ChromaArrayType == 0 (monochrome) or 3 (chroma
                    // coded like luma).
                    if !matches!(cfg.chroma_format_idc, 0 | 3) {
                        encode_intra_chroma_pred_mode(
                            &mut cabac,
                            &mut ctxs,
                            &nb,
                            chroma_mode as u32,
                        );
                    }
                    // §7.3.5 — I_NxN codes coded_block_pattern explicitly.
                    // The chroma TU suffix is emitted only at
                    // ChromaArrayType 1 / 2 (§9.3.3.1.1.4).
                    encode_coded_block_pattern(
                        &mut cabac,
                        &mut ctxs,
                        &nb,
                        cfg.chroma_format_idc,
                        cbp_luma_i8x8,
                        cbp_chroma,
                    );
                    // mb_qp_delta only when any CBP bit is set —
                    // §7.4.5: only then does the decoded QP_Y chain
                    // advance to this MB's (row-modulated) QP.
                    if cbp_luma_i8x8 > 0 || cbp_chroma > 0 {
                        let qpd = qp_y - chain_qp;
                        chain_qp = qp_y;
                        encode_mb_qp_delta(&mut cabac, &mut ctxs, prev_mb_qp_delta_nonzero, qpd);
                        // §9.3.3.1.1.5 — the next MB's bin-0 ctxIdxInc
                        // follows whether THIS delta was non-zero.
                        prev_mb_qp_delta_nonzero = qpd != 0;
                    } else {
                        // Absent → decoder infers 0; chain QP unchanged.
                        prev_mb_qp_delta_nonzero = false;
                    }

                    // Mark the running slot for in-MB neighbour reads.
                    {
                        let cur = grid.at_mut(mb_x, mb_y);
                        cur.is_intra = true;
                        cur.cbp_luma = cbp_luma_i8x8;
                        cur.cbp_chroma = cbp_chroma;
                    }
                    // §7.3.5.3.3 — one blockCat-5 residual per coded 8x8
                    // quadrant. At ChromaArrayType != 3 coded_block_flag
                    // is suppressed (inferred from CBP); at 4:4:4 the CBF
                    // IS coded with the §9.3.3.1.1.9 cat-5 cond terms.
                    // Either way the value folds into the four 4x4 slots
                    // for downstream neighbour reads (decoder mirror).
                    let cbf_coded_444 = cfg.chroma_format_idc == 3;
                    for blk8 in 0..4usize {
                        if (cbp_luma_i8x8 >> blk8) & 1 == 1 {
                            let (ca, cb) = if cbf_coded_444 {
                                let cur = grid.at(mb_x, mb_y).clone();
                                let (a, b) = cbf_neighbour_8x8(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    &cur,
                                    true,
                                    BlockType::Luma8x8,
                                    blk8,
                                );
                                (Some(a), Some(b))
                            } else {
                                (None, None)
                            };
                            let coded = encode_residual_block_cabac(
                                &mut cabac,
                                &mut ctxs,
                                BlockType::Luma8x8,
                                &c8.scan8[blk8],
                                64,
                                ca,
                                cb,
                                !cbf_coded_444,
                                1,
                            );
                            for sub in 0..4usize {
                                grid.at_mut(mb_x, mb_y).cbf_luma_4x4[blk8 * 4 + sub] = coded;
                            }
                        }
                    }
                } else {
                    // mb_type. Table 9-36 row index = §7.4.5.1 Intra_16x16
                    // group: 1 + group*4 + pred_mode where group is from
                    // (cbp_luma, cbp_chroma).
                    let group = match (cbp_luma, cbp_chroma) {
                        (0, 0) => 0u32,
                        (0, 1) => 1,
                        (0, 2) => 2,
                        (15, 0) => 3,
                        (15, 1) => 4,
                        (15, 2) => 5,
                        _ => unreachable!(),
                    };
                    let mb_type_value = 1 + group * 4 + luma_mode as u32;
                    encode_mb_type_i(&mut cabac, &mut ctxs, &nb, mb_type_value);

                    // intra_chroma_pred_mode — absent for 4:0:0 and
                    // 4:4:4 (§7.3.5.1: present only when ChromaArrayType
                    // is 1 or 2).
                    if !matches!(cfg.chroma_format_idc, 0 | 3) {
                        encode_intra_chroma_pred_mode(
                            &mut cabac,
                            &mut ctxs,
                            &nb,
                            chroma_mode as u32,
                        );
                    }

                    // No coded_block_pattern (carried by mb_type for Intra_16x16).
                    // mb_qp_delta — always present for Intra_16x16
                    // (§7.3.5: the luma DC block is always coded), so
                    // the chain steps onto the row-modulated QP here
                    // unconditionally.
                    let qp_delta = qp_y - chain_qp;
                    chain_qp = qp_y;
                    encode_mb_qp_delta(&mut cabac, &mut ctxs, prev_mb_qp_delta_nonzero, qp_delta);
                    prev_mb_qp_delta_nonzero = qp_delta != 0;

                    // §7.3.5.3 — Luma DC block (Intra_16x16). CBF neighbour
                    // context is MB-level (LumaDC).
                    let (cbf_a, cbf_b) =
                        cbf_neighbour_mb_level(&grid, mb_x, mb_y, true, CbfPlane::LumaDc);
                    let luma_dc_scan = zigzag_scan_4x4(&luma_dc);
                    let cbf_luma_dc = encode_residual_block_cabac(
                        &mut cabac,
                        &mut ctxs,
                        BlockType::Luma16x16Dc,
                        &luma_dc_scan,
                        16,
                        Some(cbf_a),
                        Some(cbf_b),
                        false,
                        1,
                    );
                    // Update current MB grid slot's running state for downstream
                    // neighbour reads (luma AC blocks and chroma DC/AC).
                    {
                        let cur = grid.at_mut(mb_x, mb_y);
                        cur.is_intra = true;
                        cur.cbf_luma_dc = cbf_luma_dc;
                    }
                    if cbp_luma == 15 {
                        for blkz in 0..16usize {
                            // Snapshot current MB info for in-MB neighbour reads.
                            let cur_snapshot = grid.at(mb_x, mb_y).clone();
                            let (ca, cb) = cbf_neighbour_luma_ac(
                                &grid,
                                mb_x,
                                mb_y,
                                &cur_snapshot,
                                true,
                                BlockType::Luma16x16Ac,
                                blkz as u8,
                            );
                            let coded = encode_residual_block_cabac(
                                &mut cabac,
                                &mut ctxs,
                                BlockType::Luma16x16Ac,
                                &luma_ac_scan[blkz][..15],
                                15,
                                Some(ca),
                                Some(cb),
                                false,
                                1,
                            );
                            grid.at_mut(mb_x, mb_y).cbf_luma_ac[blkz] = coded;
                        }
                    }
                }

                // Chroma residual — 4:2:0/4:2:2 or 4:4:4 path.
                if cfg.chroma_format_idc == 3 && i8x8_cand.is_some() {
                    // §7.3.5.3 — each chroma plane repeats the luma
                    // residual layout: one blockCat-9 (Cb) / blockCat-13
                    // (Cr) 64-coefficient block per coded quadrant, CBF
                    // explicitly coded (§7.3.5.3.3 at ChromaArrayType 3)
                    // and folded into the per-plane 4x4 slots.
                    for (bt, scans) in [
                        (BlockType::Cb8x8, &cb_scan8_444),
                        (BlockType::Cr8x8, &cr_scan8_444),
                    ] {
                        for blk8 in 0..4usize {
                            if (cbp_luma_i8x8 >> blk8) & 1 == 1 {
                                let cur = grid.at(mb_x, mb_y).clone();
                                let (ca, cb) =
                                    cbf_neighbour_8x8(&grid, mb_x, mb_y, &cur, true, bt, blk8);
                                let coded = encode_residual_block_cabac(
                                    &mut cabac,
                                    &mut ctxs,
                                    bt,
                                    &scans[blk8],
                                    64,
                                    Some(ca),
                                    Some(cb),
                                    false,
                                    1,
                                );
                                let info = grid.at_mut(mb_x, mb_y);
                                for sub in 0..4usize {
                                    if bt == BlockType::Cb8x8 {
                                        info.cbf_cb_ac_444[blk8 * 4 + sub] = coded;
                                    } else {
                                        info.cbf_cr_ac_444[blk8 * 4 + sub] = coded;
                                    }
                                }
                            }
                        }
                    }
                } else if cfg.chroma_format_idc == 3 {
                    // 4:4:4: Cb plane first (CbIntra16x16Dc + CbIntra16x16Ac),
                    // then Cr (CrIntra16x16Dc + CrIntra16x16Ac), per §7.3.5.3.
                    // The cbp_luma gate (cbp_luma == 15) applies here too.
                    let (cbf_cb_dc, _cbf_cb_ac) = emit_444_chroma_plane_cabac(
                        &mut cabac,
                        &mut ctxs,
                        &mut grid,
                        mb_x,
                        mb_y,
                        &cb_dc_444,
                        &cb_ac_scan_444,
                        cbp_luma,
                        BlockType::CbIntra16x16Dc,
                        BlockType::CbIntra16x16Ac,
                    );
                    grid.at_mut(mb_x, mb_y).cbf_cb_dc = cbf_cb_dc;
                    let (cbf_cr_dc, _cbf_cr_ac) = emit_444_chroma_plane_cabac(
                        &mut cabac,
                        &mut ctxs,
                        &mut grid,
                        mb_x,
                        mb_y,
                        &cr_dc_444,
                        &cr_ac_scan_444,
                        cbp_luma,
                        BlockType::CrIntra16x16Dc,
                        BlockType::CrIntra16x16Ac,
                    );
                    grid.at_mut(mb_x, mb_y).cbf_cr_dc = cbf_cr_dc;
                } else if cfg.chroma_format_idc != 0 {
                    // 4:2:0 / 4:2:2 chroma residual. §7.3.5.3.3 —
                    // ChromaDCLevel carries 4 coefficients at 4:2:0 and
                    // 8 at 4:2:2 (NumC8x8 = 2 → eq. (9-22) contexts);
                    // ChromaACLevel covers 4 / 8 blocks per plane.
                    let num_c8x8: u32 = if cfg.chroma_format_idc == 2 { 2 } else { 1 };
                    let n_dc = (4 * num_c8x8) as usize;
                    let dc_cb_slice: &[i32] = match &chroma_422 {
                        Some(cbk) => &cbk.dc_cb[..n_dc],
                        None => &cb_dc_420[..],
                    };
                    let dc_cr_slice: &[i32] = match &chroma_422 {
                        Some(cbk) => &cbk.dc_cr[..n_dc],
                        None => &cr_dc_420[..],
                    };
                    if cbp_chroma > 0 {
                        let (cb_a, cb_b) =
                            cbf_neighbour_mb_level(&grid, mb_x, mb_y, true, CbfPlane::CbDc);
                        let cb_dc_coded = encode_residual_block_cabac(
                            &mut cabac,
                            &mut ctxs,
                            BlockType::ChromaDc,
                            dc_cb_slice,
                            n_dc as u32,
                            Some(cb_a),
                            Some(cb_b),
                            false,
                            num_c8x8,
                        );
                        grid.at_mut(mb_x, mb_y).cbf_cb_dc = cb_dc_coded;
                        let (cr_a, cr_b) =
                            cbf_neighbour_mb_level(&grid, mb_x, mb_y, true, CbfPlane::CrDc);
                        let cr_dc_coded = encode_residual_block_cabac(
                            &mut cabac,
                            &mut ctxs,
                            BlockType::ChromaDc,
                            dc_cr_slice,
                            n_dc as u32,
                            Some(cr_a),
                            Some(cr_b),
                            false,
                            num_c8x8,
                        );
                        grid.at_mut(mb_x, mb_y).cbf_cr_dc = cr_dc_coded;
                    }
                    if cbp_chroma == 2 {
                        for blk in 0..n_dc {
                            let ac: &[i32] = match &chroma_422 {
                                Some(cbk) => &cbk.ac_cb[blk][..15],
                                None => &cb_ac_scan_420[blk][..15],
                            };
                            let cur = grid.at(mb_x, mb_y).clone();
                            let (ca, cb) = cbf_neighbour_chroma_ac(
                                &grid,
                                mb_x,
                                mb_y,
                                &cur,
                                true,
                                blk as u8,
                                false,
                                cfg.chroma_format_idc,
                            );
                            let coded = encode_residual_block_cabac(
                                &mut cabac,
                                &mut ctxs,
                                BlockType::ChromaAc,
                                ac,
                                15,
                                Some(ca),
                                Some(cb),
                                false,
                                num_c8x8,
                            );
                            grid.at_mut(mb_x, mb_y).cbf_cb_ac[blk] = coded;
                        }
                        for blk in 0..n_dc {
                            let ac: &[i32] = match &chroma_422 {
                                Some(cbk) => &cbk.ac_cr[blk][..15],
                                None => &cr_ac_scan_420[blk][..15],
                            };
                            let cur = grid.at(mb_x, mb_y).clone();
                            let (ca, cb) = cbf_neighbour_chroma_ac(
                                &grid,
                                mb_x,
                                mb_y,
                                &cur,
                                true,
                                blk as u8,
                                true,
                                cfg.chroma_format_idc,
                            );
                            let coded = encode_residual_block_cabac(
                                &mut cabac,
                                &mut ctxs,
                                BlockType::ChromaAc,
                                ac,
                                15,
                                Some(ca),
                                Some(cb),
                                false,
                                num_c8x8,
                            );
                            grid.at_mut(mb_x, mb_y).cbf_cr_ac[blk] = coded;
                        }
                    }
                }

                // Update grid (final MB state for next-MB neighbour reads).
                let is_i8x8_mb = i8x8_cand.is_some();
                let info = grid.at_mut(mb_x, mb_y);
                info.available = true;
                info.is_intra = true;
                info.is_skip = false;
                info.is_i_pcm = false;
                info.is_i_nxn = is_i8x8_mb;
                info.transform_size_8x8 = is_i8x8_mb;
                info.cbp_luma = if is_i8x8_mb { cbp_luma_i8x8 } else { cbp_luma };
                info.cbp_chroma = cbp_chroma;
                info.intra_chroma_pred_mode = chroma_mode as u8;

                // Mark the pred-mode grid for the I_16x16 winner (the
                // Intra_8x8 trial stamps its own slot when it wins).
                if !is_i8x8_mb {
                    let s = intra_grid.slot_mut(mb_x, mb_y);
                    s.available = true;
                    s.is_i_nxn = false;
                    s.is_i8x8 = false;
                } else {
                    i8x8_mb_count += 1;
                }

                // §8.7 deblock info. For Intra_8x8 every 4x4 of a coded
                // quadrant inherits the quadrant's nonzero status
                // (decoder's `compute_luma_nonzero_mask` 8x8 branch).
                let any_ac_per4x4: [bool; 16] = if let Some(c8) = &i8x8_cand {
                    std::array::from_fn(|i| c8.blk8_has_nz[i / 4])
                } else {
                    std::array::from_fn(|i| {
                        cbp_luma == 15 && luma_ac_scan[i].iter().any(|&v| v != 0)
                    })
                };
                let chroma_nonzero_4x4: u16 = if matches!(cfg.chroma_format_idc, 0 | 3) {
                    // 4:0:0: no chroma at all; 4:4:4: no separate
                    // 4-block chroma (deblock uses the luma filter).
                    0
                } else if let Some(cbk) = &chroma_422 {
                    super::chroma_nz_mask_from_chroma_block(cbk, 8)
                } else {
                    let cb_nz: [bool; 4] = std::array::from_fn(|i| {
                        cbp_chroma == 2 && cb_ac_scan_420[i].iter().any(|&v| v != 0)
                    });
                    let cr_nz: [bool; 4] = std::array::from_fn(|i| {
                        cbp_chroma == 2 && cr_ac_scan_420[i].iter().any(|&v| v != 0)
                    });
                    chroma_nz_mask_from_blocks(&cb_nz, &cr_nz)
                };
                let dbl = MbDeblockInfo {
                    is_intra: true,
                    // §7.4.5 / §8.7 — the decoder's chain QP_Y: equals
                    // `qp_y` when this MB carried a delta (Intra_16x16
                    // always; I_NxN with cbp > 0), otherwise the
                    // inherited previous-MB QP.
                    qp_y: chain_qp,
                    luma_nonzero_4x4: luma_nz_mask_from_blocks(&any_ac_per4x4),
                    chroma_nonzero_4x4,
                    transform_size_8x8_flag: is_i8x8_mb,
                    ..Default::default()
                };
                mb_dbl[mb_addr] = dbl;

                // §7.3.4 — end_of_slice_flag (terminate(0) until last MB).
                let is_last = mb_x + 1 == width_mbs && mb_y + 1 == height_mbs;
                encode_end_of_slice_flag(&mut cabac, is_last);
            }
        }
        // §7.3.4 — flush CABAC payload + rbsp_stop_one_bit + alignment.
        // EncodeTerminate(1) on the last MB already finalised the
        // arithmetic state; finish() now writes the rbsp_stop_one_bit.
        let cabac_payload = cabac.finish();
        // Splice the byte-aligned slice header + cabac payload.
        // The slice header writer leaves us at a byte boundary because
        // the cabac_alignment_one_bit padding aligned the writer; we now
        // append the cabac payload bytes directly.
        debug_assert!(sw.byte_aligned());
        let mut slice_rbsp = sw.into_bytes();
        slice_rbsp.extend_from_slice(&cabac_payload);
        stream.extend_from_slice(&build_nal_unit(3, NalUnitType::SliceIdr, &slice_rbsp));

        // Picture-level deblocking (skip for 4:4:4 — disabled in slice header).
        if cfg.chroma_format_idc != 3 {
            crate::encoder::deblock::deblock_recon_with_chroma_array_type(
                cfg.width,
                cfg.height,
                chroma_w as u32,
                chroma_h as u32,
                &mut recon_y,
                &mut recon_u,
                &mut recon_v,
                &mb_dbl,
                0,
                cfg.width / 16,
                cfg.height / 16,
                cfg.chroma_format_idc,
            );
        }

        // Build partition_mvs (all intra → is_intra=true, mv=0, ref=-1).
        let n_parts = width_mbs * height_mbs * 4;
        let partition_mvs = vec![
            FrameRefPartitionMv {
                mv_l0: (0, 0),
                ref_idx_l0: -1,
                is_intra: true,
            };
            n_parts
        ];

        EncodedIdr {
            annex_b: stream,
            recon_y,
            recon_u,
            recon_v,
            recon_width: cfg.width,
            recon_height: cfg.height,
            partition_mvs,
            i8x8_mb_count,
            // The CABAC IDR trial set is I_16x16 / Intra_8x8; no I_4x4
            // leg on this path yet.
            i4x4_mb_count: 0,
        }
    }

    /// Round-30 — encode a P-slice using **CABAC** entropy coding.
    ///
    /// Strategy per MB: integer-pel ME ±16. If chosen MV equals the
    /// §8.4.1.2 skip-MV AND CBP would be 0 → P_Skip. Otherwise emit
    /// P_L0_16x16 with full residual (luma 4x4 DC+AC + chroma DC ± AC).
    pub fn encode_p_cabac(
        &self,
        frame: &YuvFrame<'_>,
        prev: &EncodedFrameRef<'_>,
        frame_num: u32,
        pic_order_cnt_lsb: u32,
    ) -> EncodedP {
        crate::encoder::transform::set_trellis_full(self.cfg.trellis_full);
        self.encode_p_cabac_with_qp(frame, prev, frame_num, pic_order_cnt_lsb, self.config().qp)
    }

    /// [`encode_p_cabac`](Self::encode_p_cabac) with a per-frame QP
    /// override — same mechanics as
    /// [`encode_idr_cabac_with_qp`](Self::encode_idr_cabac_with_qp).
    pub fn encode_p_cabac_with_qp(
        &self,
        frame: &YuvFrame<'_>,
        prev: &EncodedFrameRef<'_>,
        frame_num: u32,
        pic_order_cnt_lsb: u32,
        frame_qp: i32,
    ) -> EncodedP {
        self.encode_p_cabac_impl(frame, prev, frame_num, pic_order_cnt_lsb, frame_qp, None)
    }

    /// [`encode_p_cabac_with_qp`](Self::encode_p_cabac_with_qp) plus
    /// **MB-row QP modulation** toward a whole-slice bit budget — the
    /// CABAC counterpart of
    /// [`encode_p_rate_adaptive`](Self::encode_p_rate_adaptive)
    /// (round 430; round 420 landed the CAVLC path only).
    ///
    /// Row-QP steps ride the §7.4.5 `mb_qp_delta` syntax, binarised
    /// per §9.3.2.7 and coded with the §9.3.3.1.1.5 context chain:
    /// ctxIdxInc(bin 0) is 1 exactly when the PREVIOUS MB in decoding
    /// order carried a non-zero `mb_qp_delta` — P_Skip MBs and coded
    /// MBs without residual (cbp == 0) reset the chain, and the
    /// encoder mirrors that decoder-side rolling state bit-exactly.
    /// The decoded QP_Y chain (skip / cbp==0 MBs inherit the previous
    /// QP) also feeds the §8.7 deblock strengths, exactly as the
    /// decoder derives them.
    ///
    /// 4:2:0 only, mirroring the CAVLC entry point.
    pub fn encode_p_cabac_rate_adaptive(
        &self,
        frame: &YuvFrame<'_>,
        prev: &EncodedFrameRef<'_>,
        frame_num: u32,
        pic_order_cnt_lsb: u32,
        frame_qp: i32,
        frame_budget_bits: u64,
    ) -> EncodedP {
        assert_eq!(
            self.config().chroma_format_idc,
            1,
            "encode_p_cabac_rate_adaptive requires 4:2:0"
        );
        self.encode_p_cabac_impl(
            frame,
            prev,
            frame_num,
            pic_order_cnt_lsb,
            frame_qp,
            Some(frame_budget_bits),
        )
    }

    fn encode_p_cabac_impl(
        &self,
        frame: &YuvFrame<'_>,
        prev: &EncodedFrameRef<'_>,
        frame_num: u32,
        pic_order_cnt_lsb: u32,
        frame_qp: i32,
        row_budget_bits: Option<u64>,
    ) -> EncodedP {
        // The quantiser's trellis mode is per-thread state: set it on
        // whichever thread codes this picture.
        crate::encoder::transform::set_trellis_full(self.cfg.trellis_full);
        assert!(
            (0..=51).contains(&frame_qp),
            "frame_qp {frame_qp} out of 0..=51"
        );
        let cfg = self.config();
        assert!(cfg.cabac);
        assert!(cfg.profile_idc >= 77);
        // Round-391 — CABAC P now runs at 4:2:0, 4:2:2 (High 4:2:2)
        // and 4:4:4 (High 4:4:4 Predictive, chroma coded like luma).
        assert!(
            matches!(cfg.chroma_format_idc, 0..=3),
            "encode_p_cabac supports chroma_format_idc 0 (4:0:0), 1 (4:2:0), 2 (4:2:2) and 3 (4:4:4)",
        );
        // Round-391 — non-flat scaling matrices run on the CABAC P
        // path at 4:2:0: inter residuals quantise / dequantise under
        // the inter weightScale lists (flat reduces to the legacy
        // arithmetic bit-exactly).
        // Round-397 — non-flat scaling matrices run at every chroma
        // format (see encode_idr).
        let wq = cfg.scaling_matrix.inter_weights();
        let width = cfg.width as usize;
        let height = cfg.height as usize;
        let width_mbs = (cfg.width / 16) as usize;
        let height_mbs = (cfg.height / 16) as usize;
        // Every macroblock's motion search runs ahead of the loop, on
        // the thread budget.
        let _plan = crate::encoder::plan::MotionPlan::install(
            frame.y,
            width,
            prev.recon_y,
            prev.width as usize,
            prev.width,
            prev.height,
            width_mbs,
            height_mbs,
            crate::encoder::plan::PlanSpec {
                range: (16, 16),
                cell_range: Some((16, 16)),
            },
            cfg.threads,
        );
        // §6.2 Table 6-1 — chroma plane dimensions.
        let chroma_w = match cfg.chroma_format_idc {
            0 => 0,
            3 => width,
            _ => width / 2,
        };
        let chroma_h = match cfg.chroma_format_idc {
            0 => 0,
            2 | 3 => height,
            _ => height / 2,
        };
        // Per-MB chroma tile dimensions.
        let (ct_w, ct_h) = match cfg.chroma_format_idc {
            0 => (0usize, 0usize),
            3 => (16usize, 16usize),
            2 => (8usize, 16usize),
            _ => (8usize, 8usize),
        };
        // §8.5.8 BD-aware chroma-QP — see encode_idr_cabac; identical reasoning.
        let qp_bd_offset_c = qp_bd_offset(cfg.bit_depth_chroma_minus8);
        // §7.4.5 decoded-QP chain (round 430): `chain_qp` is the QP_Y
        // the decoder holds after the most recent MB — the predictor
        // for the next `mb_qp_delta`. `want_qp` is the row-modulated
        // target QP; the two diverge only until the next MB with coded
        // residual carries the delta. Without a row budget both stay
        // pinned at `frame_qp` and every emitted delta is 0, matching
        // the pre-round-430 bitstream exactly.
        let mut chain_qp = frame_qp;
        let mut want_qp = frame_qp;

        // SPS / PPS not re-emitted (caller shipped them with IDR).
        let mut stream: Vec<u8> = Vec::new();

        let mut sw = BitWriter::new();
        write_p_slice_header(
            &mut sw,
            &PSliceHeaderConfig {
                first_mb_in_slice: 0,
                slice_type_raw: 5,
                pic_parameter_set_id: 0,
                colour_plane_id: cfg.colour_plane_id,
                frame_num,
                frame_num_bits: 8,
                pic_order_cnt_lsb,
                poc_lsb_bits: 8,
                slice_qp_delta: frame_qp - cfg.qp,
                // 4:4:4 mirrors encode_idr_cabac: deblocking disabled
                // (the §8.7 luma-filter-on-chroma path is not wired).
                disable_deblocking_filter_idc: if cfg.chroma_format_idc == 3 { 1 } else { 0 },
                slice_alpha_c0_offset_div2: 0,
                slice_beta_offset_div2: 0,
                nal_ref_idc: 2,
                cabac: Some(CabacSliceParams { cabac_init_idc: 0 }),
                field: FieldPicSignal::FrameMbsOnly,
                rplm_l0: &[],
                mmco: &[],
                pred_weight_table: None,
                num_ref_idx_l0_active_minus1: None,
                redundant_pic_cnt: None,
                slice_group_change_cycle: None,
            },
        );
        while !sw.byte_aligned() {
            sw.u(1, 1);
        }

        let mut cabac = CabacEncoder::new();
        // §9.3.1.1 — context variables initialise from SliceQP_Y (the
        // slice-header QP), NOT the row-modulated per-MB QP.
        let mut ctxs = CabacContexts::init(SliceKind::P, Some(0), frame_qp).expect("ctx init");

        let mut recon_y = vec![0u8; width * height];
        let mut recon_u = vec![0u8; chroma_w * chroma_h];
        let mut recon_v = vec![0u8; chroma_w * chroma_h];
        let mut grid = CabacEncGrid::new(width_mbs, height_mbs);
        let mut mb_dbl: Vec<MbDeblockInfo> = vec![MbDeblockInfo::default(); width_mbs * height_mbs];
        let mut prev_mb_qp_delta_nonzero = false;
        // Round-385 — count of MBs coded with transform_size_8x8_flag = 1.
        let mut i8x8_mb_count = 0u32;

        // Per-MB MV grid for skip-MV derivation. Round-30 simplification:
        // skip-MV is just (0, 0) (the §8.4.1.2 derivation reduces to
        // zero-MV for the all-zero case which dominates static content).
        // For non-trivial MV neighbours we still use 0 — the encoder
        // simply won't pick P_Skip in those cases (cbp will be non-zero
        // or MV will differ).
        for mb_y in 0..height_mbs {
            // Round 430 — MB-row QP modulation, CABAC counterpart of
            // the round-420 CAVLC controller (same response curve, see
            // `encode_p_impl`): compare bits spent so far (slice
            // header + arithmetic payload) against the pro-rata share
            // of the slice budget, step the working QP by up to +2 /
            // −1 per row inside frame_qp −2..+6. Overshoot reacts
            // fast, undershoot is only trusted once 60% of the slice
            // has proven cheap.
            if let Some(budget) = row_budget_bits
                && mb_y > 0
                && budget > 0
            {
                let frac = mb_y as f64 / height_mbs as f64;
                let spent = (sw.bits_emitted() + cabac.bits_emitted()) as f64;
                let expected = (budget as f64 * frac).max(1.0);
                let ratio = spent.max(1.0) / expected;
                let adj = if ratio >= 1.0 {
                    (6.0 * ratio.log2()).round() as i32
                } else {
                    (3.0 * ratio.log2()).round() as i32
                };
                let mut new_want = frame_qp + adj;
                if new_want < frame_qp && frac < 0.6 {
                    new_want = frame_qp;
                }
                want_qp = new_want
                    .clamp(want_qp - 1, want_qp + 2)
                    .clamp(frame_qp - 2, frame_qp + 6)
                    .clamp(0, 51);
            }
            let qp_y = want_qp;
            let qp_c = qp_y_to_qp_c_with_bd_offset(qp_y, 0, qp_bd_offset_c);
            for mb_x in 0..width_mbs {
                let mb_addr = mb_y * width_mbs + mb_x;

                // Round-32 — real motion estimation (integer + ½-pel +
                // ¼-pel) via the existing `search_quarter_pel_16x16`
                // helper, and §8.4.1.3 / §8.4.1.2 mvp / skip-MV using
                // `cabac_mvp_for_16x16` / `cabac_p_skip_mv` reading the
                // per-MB MV grid we now maintain in `CabacEncMbInfo`.
                let me = search_quarter_pel_16x16(
                    frame.y,
                    width,
                    cfg.width,
                    cfg.height,
                    prev.recon_y,
                    prev.width as usize,
                    prev.width,
                    prev.height,
                    mb_x,
                    mb_y,
                    16,
                    16,
                );
                let chosen_mv = Mv::new(me.mv_x, me.mv_y);
                let mvp = cabac_mvp_for_16x16(&grid, mb_x, mb_y, 0, 0);
                let (_skip_ref, skip_mv) = cabac_p_skip_mv(&grid, mb_x, mb_y);

                // Build inter predictor (luma + chroma).
                let mut pred_y = build_inter_pred_luma_local(
                    prev.recon_y,
                    prev.width,
                    prev.height,
                    mb_x,
                    mb_y,
                    chosen_mv,
                );
                // §8.4.1.4 / §8.4.2.2 — chroma predictor per format:
                //   * 4:2:0 — 1/8-pel bilinear, mvC = mvL (÷2 implicit).
                //   * 4:2:2 — x as 4:2:0, y full-height (mvC.y = mvL.y·2
                //     in 1/8 units).
                //   * 4:4:4 — the §8.4.2.2.1 LUMA 6-tap process on each
                //     chroma plane with mvC = mvL (eq. 8-235..8-238).
                let (mut pred_u, mut pred_v): (Vec<i32>, Vec<i32>) = match cfg.chroma_format_idc {
                    // Round-448 — 4:0:0: no chroma planes to predict.
                    0 => (Vec::new(), Vec::new()),
                    3 => (
                        build_inter_pred_luma_local(
                            prev.recon_u,
                            chroma_w as u32,
                            chroma_h as u32,
                            mb_x,
                            mb_y,
                            chosen_mv,
                        )
                        .to_vec(),
                        build_inter_pred_luma_local(
                            prev.recon_v,
                            chroma_w as u32,
                            chroma_h as u32,
                            mb_x,
                            mb_y,
                            chosen_mv,
                        )
                        .to_vec(),
                    ),
                    2 => (
                        build_inter_pred_chroma_local_422(
                            prev.recon_u,
                            chroma_w as u32,
                            chroma_h as u32,
                            mb_x,
                            mb_y,
                            chosen_mv,
                        )
                        .to_vec(),
                        build_inter_pred_chroma_local_422(
                            prev.recon_v,
                            chroma_w as u32,
                            chroma_h as u32,
                            mb_x,
                            mb_y,
                            chosen_mv,
                        )
                        .to_vec(),
                    ),
                    _ => (
                        build_inter_pred_chroma_local(
                            prev.recon_u,
                            chroma_w as u32,
                            chroma_h as u32,
                            mb_x,
                            mb_y,
                            chosen_mv,
                        )
                        .to_vec(),
                        build_inter_pred_chroma_local(
                            prev.recon_v,
                            chroma_w as u32,
                            chroma_h as u32,
                            mb_x,
                            mb_y,
                            chosen_mv,
                        )
                        .to_vec(),
                    ),
                };

                // P_8x8 with four P_L0_8x8 partitions: one quarter-sample
                // search per 8x8 cell; the split is taken when the four
                // cells together predict clearly better than the single
                // vector (the same thresholds as the CAVLC path: a 16x16
                // SAD of at least 4 per sample, and the cells' sum under
                // 70 % of it). The composite predictor then replaces the
                // single-vector one; residual, reconstruction and the
                // syntax after the prediction part are shared.
                let me_cells: [crate::encoder::me::MeResult; 4] = std::array::from_fn(|i| {
                    search_quarter_pel_8x8(
                        frame.y,
                        width,
                        cfg.width,
                        cfg.height,
                        prev.recon_y,
                        prev.width as usize,
                        prev.width,
                        prev.height,
                        mb_x,
                        mb_y,
                        i % 2,
                        i / 2,
                        16,
                        16,
                    )
                });
                let cells_sad: u64 = me_cells.iter().map(|m| u64::from(m.sad)).sum();
                let split = cfg.p_8x8 && me.sad >= 1024 && cells_sad * 10 < u64::from(me.sad) * 7;
                // The vector of each 8x8 quadrant and, for a split
                // macroblock, the §7.3.5.2 vector differences.
                let mut mvs_8x8 = [chosen_mv; 4];
                let mut mvds_8x8 = [(0i32, 0i32); 4];
                if split {
                    let mut decoded = [false; 4];
                    let mut mv_inflight = [Mv::ZERO; 4];
                    let mut ref_inflight = [-1i32; 4];
                    let (ct_w, ct_h) = match cfg.chroma_format_idc {
                        0 => (0usize, 0usize),
                        2 => (8, 16),
                        3 => (16, 16),
                        _ => (8, 8),
                    };
                    let (pw, ph) = (ct_w / 2, ct_h / 2);
                    for (sub, cell) in me_cells.iter().enumerate() {
                        let mv = Mv::new(cell.mv_x, cell.mv_y);
                        // §8.4.1.3 — the predictor sees the partitions
                        // before this one.
                        let p = cabac_mvp_for_b_8x8_partition(
                            &grid,
                            mb_x,
                            mb_y,
                            sub,
                            0,
                            0,
                            decoded,
                            mv_inflight,
                            ref_inflight,
                        );
                        mvs_8x8[sub] = mv;
                        mvds_8x8[sub] = (mv.x - p.x, mv.y - p.y);
                        decoded[sub] = true;
                        mv_inflight[sub] = mv;
                        ref_inflight[sub] = 0;
                        let (sub_x, sub_y) = (sub % 2, sub / 2);
                        let py = crate::encoder::build_inter_pred_luma_8x8(
                            prev.recon_y,
                            prev.width,
                            prev.height,
                            mb_x,
                            mb_y,
                            sub_x,
                            sub_y,
                            mv,
                        );
                        for j in 0..8usize {
                            pred_y[(sub_y * 8 + j) * 16 + sub_x * 8..][..8]
                                .copy_from_slice(&py[j * 8..][..8]);
                        }
                        if cfg.chroma_format_idc != 0 {
                            for (plane, pred) in
                                [(prev.recon_u, &mut pred_u), (prev.recon_v, &mut pred_v)]
                            {
                                let pc = crate::encoder::build_chroma_rect_pred_fmt(
                                    plane,
                                    chroma_w as u32,
                                    chroma_h as u32,
                                    mb_x * ct_w + sub_x * pw,
                                    mb_y * ct_h + sub_y * ph,
                                    pw,
                                    ph,
                                    mv,
                                    cfg.chroma_format_idc,
                                );
                                for j in 0..ph {
                                    pred[(sub_y * ph + j) * ct_w + sub_x * pw..][..pw]
                                        .copy_from_slice(&pc[j * pw..][..pw]);
                                }
                            }
                        }
                    }
                }

                // Luma residual + transform + AC quantise (no DC Hadamard
                // for inter MBs).
                let mut residual = [0i32; 256];
                for j in 0..16usize {
                    for i in 0..16usize {
                        let s = frame.y[(mb_y * 16 + j) * width + (mb_x * 16 + i)] as i32;
                        residual[j * 16 + i] = s - pred_y[j * 16 + i];
                    }
                }
                let mut luma_blocks = [[0i32; 16]; 16];
                let mut blk_has_nz = [false; 16];
                let mut recon_residual_y = [0i32; 256];
                for blkz in 0..16usize {
                    let (bx, by) = LUMA_4X4_BLK[blkz];
                    let mut block = [0i32; 16];
                    for j in 0..4 {
                        for i in 0..4 {
                            block[j * 4 + i] = residual[(by * 4 + j) * 16 + bx * 4 + i];
                        }
                    }
                    let coeffs = forward_core_4x4(&block);
                    // Inter MBs quantise both DC and AC together (no Hadamard).
                    // We use the AC quantise function on the *full* 4x4 block
                    // by passing it through quantize_4x4_ac... wait, that
                    // clears DC. We need a full 4x4 quantiser. Re-use
                    // `quantize_4x4` from the transform module.
                    let mut q =
                        crate::encoder::transform::quantize_4x4_w(&coeffs, qp_y, false, &wq.w4);
                    // Round 49 — trellis-quant refinement (informative,
                    // §9): pull small-magnitude coefficients toward zero
                    // when the resulting `D + λ·R` cost is strictly
                    // lower. Decoder-transparent; only the encoded
                    // bitstream shrinks.
                    if cfg.trellis_quant && q.iter().any(|&v| v != 0) {
                        let lambda_q16 = crate::encoder::transform::trellis_lambda_q16(qp_y);
                        q = crate::encoder::transform::trellis_refine_4x4_ac_dispatch(
                            &block,
                            &coeffs,
                            &q,
                            qp_y,
                            lambda_q16,
                            false, // inter — DC participates
                            2,
                            crate::cabac_ctx::SliceKind::P,
                            Some(0),
                        );
                    }
                    let scan = zigzag_scan_4x4(&q);
                    luma_blocks[blkz] = scan;
                    if scan.iter().any(|&v| v != 0) {
                        blk_has_nz[blkz] = true;
                    }
                    // Inverse path for recon.
                    let r = crate::transform::inverse_transform_4x4(&q, qp_y, &wq.w4, 8)
                        .expect("inverse 4x4");
                    for j in 0..4 {
                        for i in 0..4 {
                            recon_residual_y[(by * 4 + j) * 16 + bx * 4 + i] = r[j * 4 + i];
                        }
                    }
                }
                // Per-8x8 cbp_luma.
                let mut cbp_luma: u8 = 0;
                for blk8 in 0..4usize {
                    if (0..4).any(|sub| blk_has_nz[blk8 * 4 + sub]) {
                        cbp_luma |= 1 << blk8;
                    }
                }

                // Round-385 — §8.6.4 inter 8x8-transform alternative.
                // Same J = D + λ·R trial as the CAVLC path; the winner's
                // §7.3.5 second-gate flag is coded after CBP whenever
                // cbp_luma > 0, so the flag bit cancels out of the
                // comparison. `scan8_blocks` carries the blockCat-5
                // 64-coefficient payload per coded quadrant.
                let mut transform_size_8x8 = false;
                let mut scan8_blocks = [[0i32; 64]; 4];
                if cfg.transform_8x8 {
                    let inter_luma8 = forward_inter_luma_8x8(
                        frame.y, width, mb_x, mb_y, &pred_y, qp_y, &wq.w8, false,
                    );
                    let mut cbp_luma8: u8 = 0;
                    for blk8 in 0..4usize {
                        if inter_luma8.blk_has_nz[blk8 * 4] {
                            cbp_luma8 |= 1u8 << blk8;
                        }
                    }
                    // View the already-computed 4x4 coding through the
                    // shared cost helper's tile layout.
                    let mut recon_tiles = [[0i32; 16]; 16];
                    for (blk, &(bx, by)) in LUMA_4X4_BLK.iter().enumerate() {
                        for j in 0..4usize {
                            for i in 0..4usize {
                                recon_tiles[blk][j * 4 + i] =
                                    recon_residual_y[(by * 4 + j) * 16 + bx * 4 + i];
                            }
                        }
                    }
                    let fwd4 = InterLumaForward {
                        levels_scan: luma_blocks,
                        quant_raster: [[0i32; 16]; 16],
                        blk_has_nz,
                        recon_residual: recon_tiles,
                    };
                    let lambda = lambda_ssd(qp_y, false);
                    let j4 = inter_luma_transform_cost(
                        frame.y, width, mb_x, mb_y, &pred_y, &fwd4, cbp_luma, lambda,
                    );
                    let j8 = inter_luma_transform_cost(
                        frame.y,
                        width,
                        mb_x,
                        mb_y,
                        &pred_y,
                        &inter_luma8,
                        cbp_luma8,
                        lambda,
                    );
                    if j8 < j4 {
                        transform_size_8x8 = true;
                        cbp_luma = cbp_luma8;
                        blk_has_nz = inter_luma8.blk_has_nz;
                        // Install the 8x8 recon residual into the raster
                        // buffer the recon commit below reads.
                        for (blk, &(bx, by)) in LUMA_4X4_BLK.iter().enumerate() {
                            for j in 0..4usize {
                                for i in 0..4usize {
                                    recon_residual_y[(by * 4 + j) * 16 + bx * 4 + i] =
                                        inter_luma8.recon_residual[blk][j * 4 + i];
                                }
                            }
                        }
                        // Re-interleave the §7.4.5.3.3 four-4x4 split back
                        // into the Table 8-14 64-entry scan per quadrant.
                        for blk8 in 0..4usize {
                            for i4 in 0..4usize {
                                for k in 0..16usize {
                                    scan8_blocks[blk8][4 * k + i4] =
                                        inter_luma8.levels_scan[blk8 * 4 + i4][k];
                                }
                            }
                        }
                    }
                    // The flag is normalised (§7.3.5: not coded, inferred
                    // 0, when cbp_luma == 0) only after the chroma planes
                    // are coded: at ChromaArrayType 3 they follow the luma
                    // transform size and can raise cbp_luma, and a flag
                    // dropped here would send the 4x4 luma levels of a
                    // macroblock whose reconstruction used the (all-zero)
                    // 8x8 residual.
                }

                // Chroma residual — per-format dispatch.
                // 4:2:0 containers.
                let mut cb_dc = [0i32; 4];
                let mut cr_dc = [0i32; 4];
                let mut cb_ac_scan = [[0i32; 16]; 4];
                let mut cr_ac_scan = [[0i32; 16]; 4];
                let mut cb_recon_res = [0i32; 64];
                let mut cr_recon_res = [0i32; 64];
                // 4:2:2 containers (§8.5.11.2 — 8-coefficient DC + 2x4 AC grid).
                let mut cb_dc8 = [0i32; 8];
                let mut cr_dc8 = [0i32; 8];
                let mut cb_ac8 = [[0i32; 16]; 8];
                let mut cr_ac8 = [[0i32; 16]; 8];
                let mut cb_recon_res_422 = [0i32; 128];
                let mut cr_recon_res_422 = [0i32; 128];
                // 4:4:4 containers (§7.3.5.3 — chroma coded like luma; the
                // per-plane residual follows the LUMA transform-size pick).
                let mut cb444 = InterLumaForward::default();
                let mut cr444 = InterLumaForward::default();
                let mut cb444_scan8 = [[0i32; 64]; 4];
                let mut cr444_scan8 = [[0i32; 64]; 4];
                let mut cbp_chroma: u8 = 0;
                match cfg.chroma_format_idc {
                    // Round-448 — 4:0:0: no chroma residual
                    // (§7.3.5.3 residual() is luma-only); cbp_chroma stays 0.
                    0 => {}
                    3 => {
                        let pu: &[i32; 256] = pred_u[..256].try_into().expect("pred tile");
                        let pv: &[i32; 256] = pred_v[..256].try_into().expect("pred tile");
                        if transform_size_8x8 {
                            cb444 = forward_inter_luma_8x8(
                                frame.u, chroma_w, mb_x, mb_y, pu, qp_c, &wq.w8, false,
                            );
                            cr444 = forward_inter_luma_8x8(
                                frame.v, chroma_w, mb_x, mb_y, pv, qp_c, &wq.w8, false,
                            );
                            // Re-interleave the §7.4.5.3.3 four-4x4 split back
                            // into the Table 8-14 64-entry scan per quadrant.
                            for blk8 in 0..4usize {
                                for i4 in 0..4usize {
                                    for k in 0..16usize {
                                        cb444_scan8[blk8][4 * k + i4] =
                                            cb444.levels_scan[blk8 * 4 + i4][k];
                                        cr444_scan8[blk8][4 * k + i4] =
                                            cr444.levels_scan[blk8 * 4 + i4][k];
                                    }
                                }
                            }
                        } else {
                            cb444 = super::forward_inter_luma(
                                frame.u, chroma_w, mb_x, mb_y, pu, qp_c, &wq.w4,
                            );
                            cr444 = super::forward_inter_luma(
                                frame.v, chroma_w, mb_x, mb_y, pv, qp_c, &wq.w4,
                            );
                        }
                        // §7.4.5.1 at ChromaArrayType == 3 — a CBP quadrant
                        // bit covers all three planes; CodedBlockPatternChroma
                        // is 0 (no chroma CBP suffix).
                        for blk8 in 0..4usize {
                            let cb_nz = (0..4).any(|sub| cb444.blk_has_nz[blk8 * 4 + sub]);
                            let cr_nz = (0..4).any(|sub| cr444.blk_has_nz[blk8 * 4 + sub]);
                            if cb_nz || cr_nz {
                                cbp_luma |= 1u8 << blk8;
                            }
                        }
                    }
                    2 => {
                        let pu: &[i32; 128] = pred_u[..128].try_into().expect("pred tile");
                        let pv: &[i32; 128] = pred_v[..128].try_into().expect("pred tile");
                        let (dcu, acu, ru) = super::encode_chroma_residual_422(
                            frame.u, chroma_w, mb_x, mb_y, pu, qp_c, &wq.w4,
                        );
                        let (dcv, acv, rv) = super::encode_chroma_residual_422(
                            frame.v, chroma_w, mb_x, mb_y, pv, qp_c, &wq.w4,
                        );
                        cb_dc8 = dcu;
                        cr_dc8 = dcv;
                        cb_ac8 = acu;
                        cr_ac8 = acv;
                        cb_recon_res_422 = ru;
                        cr_recon_res_422 = rv;
                        let any_dc_nz =
                            cb_dc8.iter().any(|&v| v != 0) || cr_dc8.iter().any(|&v| v != 0);
                        let any_ac_nz = cb_ac8.iter().any(|b| b.iter().any(|&v| v != 0))
                            || cr_ac8.iter().any(|b| b.iter().any(|&v| v != 0));
                        cbp_chroma = if any_ac_nz {
                            2
                        } else if any_dc_nz {
                            1
                        } else {
                            0
                        };
                    }
                    _ => {
                        let pu: &[i32; 64] = pred_u[..64].try_into().expect("pred tile");
                        let pv: &[i32; 64] = pred_v[..64].try_into().expect("pred tile");
                        let (dcu, acu, _q1, _d1, cb_ac_nz, ru) = encode_chroma_inter_420(
                            frame.u, pu, chroma_w, mb_x, mb_y, qp_c, &wq.w4,
                        );
                        let (dcv, acv, _q2, _d2, cr_ac_nz, rv) = encode_chroma_inter_420(
                            frame.v, pv, chroma_w, mb_x, mb_y, qp_c, &wq.w4,
                        );
                        cb_dc = dcu;
                        cr_dc = dcv;
                        cb_ac_scan = acu;
                        cr_ac_scan = acv;
                        cb_recon_res = ru;
                        cr_recon_res = rv;
                        let any_dc_nz =
                            cb_dc.iter().any(|&v| v != 0) || cr_dc.iter().any(|&v| v != 0);
                        let any_ac_nz = cb_ac_nz || cr_ac_nz;
                        cbp_chroma = if any_ac_nz {
                            2
                        } else if any_dc_nz {
                            1
                        } else {
                            0
                        };
                    }
                }
                // §7.3.5 — re-normalise the second-gate flag after the
                // 4:4:4 CBP merge (with cbp_luma == 0 it is not coded and
                // the decoder infers 0).
                if cbp_luma == 0 {
                    transform_size_8x8 = false;
                }

                // P_Skip eligibility: chosen MV == §8.4.1.2 skip MV AND
                // CBP == 0. Round-32 — with real ME wired the MV check
                // is no longer trivial; many MBs on static / near-static
                // content will still satisfy chosen_mv == skip_mv == (0, 0)
                // and skip out, but moving content forces a mvd emit.
                let is_skip = !split && chosen_mv == skip_mv && cbp_luma == 0 && cbp_chroma == 0;

                let nb = build_neighbour_ctx(&grid, mb_x, mb_y);

                // mb_skip_flag.
                encode_mb_skip_flag(&mut cabac, &mut ctxs, SliceKind::P, &nb, is_skip);

                if is_skip {
                    // §9.3.3.1.1.5 — P_Skip forces the next MB's
                    // mb_qp_delta ctxIdxInc(bin 0) → 0. Mirror the
                    // decoder's slice-walker behaviour.
                    prev_mb_qp_delta_nonzero = false;
                    // Apply pure predictor recon.
                    for j in 0..16usize {
                        for i in 0..16usize {
                            let py = mb_y * 16 + j;
                            let px = mb_x * 16 + i;
                            recon_y[py * width + px] = pred_y[j * 16 + i].clamp(0, 255) as u8;
                        }
                    }
                    for j in 0..ct_h {
                        for i in 0..ct_w {
                            let cy = mb_y * ct_h + j;
                            let cx = mb_x * ct_w + i;
                            recon_u[cy * chroma_w + cx] = pred_u[j * ct_w + i].clamp(0, 255) as u8;
                            recon_v[cy * chroma_w + cx] = pred_v[j * ct_w + i].clamp(0, 255) as u8;
                        }
                    }
                    // Update grid.
                    let info = grid.at_mut(mb_x, mb_y);
                    info.available = true;
                    info.is_intra = false;
                    info.is_skip = true;
                    info.cbp_luma = 0;
                    info.cbp_chroma = 0;
                    // P_Skip — record the §8.4.1.2 skip MV across all 4
                    // 8x8 partitions for downstream neighbour reads.
                    info.ref_idx_l0_8x8 = [0; 4];
                    info.mv_l0_8x8 = [skip_mv; 4];
                    let skip_mv_t = (
                        skip_mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        skip_mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    );
                    mb_dbl[mb_addr] = MbDeblockInfo {
                        is_intra: false,
                        // §7.4.5 — a skipped MB carries no mb_qp_delta;
                        // the decoder keeps the previous chain QP_Y and
                        // the §8.7 strengths follow it.
                        qp_y: chain_qp,
                        luma_nonzero_4x4: 0,
                        chroma_nonzero_4x4: 0,
                        mv_l0: [skip_mv_t; 16],
                        ref_idx_l0: [0; 4],
                        ref_poc_l0: [0; 4],
                        ..Default::default()
                    };
                    let is_last = mb_x + 1 == width_mbs && mb_y + 1 == height_mbs;
                    encode_end_of_slice_flag(&mut cabac, is_last);
                    continue;
                }

                // mb_type: P_L0_16x16 (Table 7-13 raw 0) or P_8x8 (raw 3)
                // with four P_L0_8x8 sub-macroblocks (Table 7-17 raw 0).
                // One reference is active, so no ref_idx_l0 is coded.
                // §9.3.3.1.1.7 — ctxIdxInc of the first mvd bin comes
                // from the |mvd| of the partitions to the left of and
                // above each partition's first 4x4 block, in this
                // macroblock (those coded so far) or its neighbours.
                let mut abs_mvd_x = [0u32; 16];
                let mut abs_mvd_y = [0u32; 16];
                if split {
                    encode_mb_type_p(&mut cabac, &mut ctxs, &nb, 3);
                    for _ in 0..4 {
                        encode_sub_mb_type_p(&mut cabac, &mut ctxs, 0);
                    }
                    for (sub, &(mvd_x, mvd_y)) in mvds_8x8.iter().enumerate() {
                        // First 4x4 block of the 8x8 (§6.4.3 order).
                        let blk4 = (sub * 4) as u8;
                        let sum_x = cabac_enc_mvd_abs_sum(
                            &grid,
                            mb_x,
                            mb_y,
                            0,
                            MvdComponent::X,
                            blk4,
                            &abs_mvd_x,
                        );
                        let sum_y = cabac_enc_mvd_abs_sum(
                            &grid,
                            mb_x,
                            mb_y,
                            0,
                            MvdComponent::Y,
                            blk4,
                            &abs_mvd_y,
                        );
                        encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::X, sum_x, mvd_x);
                        encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::Y, sum_y, mvd_y);
                        for k in 0..4usize {
                            abs_mvd_x[sub * 4 + k] = mvd_x.unsigned_abs();
                            abs_mvd_y[sub * 4 + k] = mvd_y.unsigned_abs();
                        }
                    }
                } else {
                    encode_mb_type_p(&mut cabac, &mut ctxs, &nb, 0);
                    let mvd_x = chosen_mv.x - mvp.x;
                    let mvd_y = chosen_mv.y - mvp.y;
                    let sum_x =
                        cabac_enc_mvd_abs_sum(&grid, mb_x, mb_y, 0, MvdComponent::X, 0, &abs_mvd_x);
                    let sum_y =
                        cabac_enc_mvd_abs_sum(&grid, mb_x, mb_y, 0, MvdComponent::Y, 0, &abs_mvd_y);
                    encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::X, sum_x, mvd_x);
                    encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::Y, sum_y, mvd_y);
                    abs_mvd_x = [mvd_x.unsigned_abs(); 16];
                    abs_mvd_y = [mvd_y.unsigned_abs(); 16];
                }

                // coded_block_pattern (§9.3.3.1.1.4 — the chroma TU
                // suffix is emitted only at ChromaArrayType 1 / 2).
                encode_coded_block_pattern(
                    &mut cabac,
                    &mut ctxs,
                    &nb,
                    cfg.chroma_format_idc,
                    cbp_luma,
                    cbp_chroma,
                );

                // §7.3.5 second gate — transform_size_8x8_flag when
                // cbp_luma > 0 inside a transform_8x8_mode_flag = 1
                // stream (P_L0_16x16 has no sub-8x8 partitions, so
                // noSubMbPartSizeLessThan8x8Flag = 1).
                if cfg.transform_8x8 && cbp_luma > 0 {
                    encode_transform_size_8x8_flag(&mut cabac, &mut ctxs, &nb, transform_size_8x8);
                }

                // mb_qp_delta if cbp > 0.
                let needs_qpd = cbp_luma > 0 || cbp_chroma > 0;
                if needs_qpd {
                    // §7.4.5 — step the decoded QP_Y chain onto the
                    // row-modulated target (delta 0 while they agree).
                    // §9.3.3.1.1.5 — ctxIdxInc(bin 0) of the NEXT
                    // mb_qp_delta follows whether THIS one was
                    // non-zero; the residual was quantised at `qp_y`,
                    // which the decoder now adopts via the delta.
                    let qpd = qp_y - chain_qp;
                    chain_qp = qp_y;
                    encode_mb_qp_delta(&mut cabac, &mut ctxs, prev_mb_qp_delta_nonzero, qpd);
                    prev_mb_qp_delta_nonzero = qpd != 0;
                } else {
                    // §9.3.3.1.1.5 — when mb_qp_delta is not present, the
                    // decoder treats it as 0 → prev_mb_qp_delta_nonzero
                    // becomes false. Mirror that here so the next MB's
                    // ctxIdxInc(bin 0) lookup is identical. The chain
                    // QP_Y likewise stays at the previous MB's value.
                    prev_mb_qp_delta_nonzero = false;
                }

                // Mark current MB available so in-MB neighbour reads see
                // the right state (we'll update CBP / CBFs as we go).
                {
                    let cur = grid.at_mut(mb_x, mb_y);
                    cur.is_intra = false;
                    cur.is_skip = false;
                    cur.cbp_luma = cbp_luma;
                    cur.cbp_chroma = cbp_chroma;
                }
                // Luma residual: per 8x8 quadrant gated by cbp_luma.
                let cbf_coded_444 = cfg.chroma_format_idc == 3;
                if transform_size_8x8 {
                    // §7.3.5.3.3 — one blockCat-5 residual per coded 8x8
                    // quadrant. coded_block_flag is suppressed at
                    // ChromaArrayType != 3 (inferred from CBP); at 4:4:4
                    // it IS coded with the §9.3.3.1.1.9 cat-5 cond terms.
                    for blk8 in 0..4usize {
                        if (cbp_luma >> blk8) & 1 == 1 {
                            let (ca, cb) = if cbf_coded_444 {
                                let cur = grid.at(mb_x, mb_y).clone();
                                let (a, b) = cbf_neighbour_8x8(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    &cur,
                                    false,
                                    BlockType::Luma8x8,
                                    blk8,
                                );
                                (Some(a), Some(b))
                            } else {
                                (None, None)
                            };
                            let coded = encode_residual_block_cabac(
                                &mut cabac,
                                &mut ctxs,
                                BlockType::Luma8x8,
                                &scan8_blocks[blk8],
                                64,
                                ca,
                                cb,
                                !cbf_coded_444,
                                1,
                            );
                            for sub in 0..4usize {
                                grid.at_mut(mb_x, mb_y).cbf_luma_4x4[blk8 * 4 + sub] = coded;
                            }
                        }
                    }
                } else {
                    for blk8 in 0..4u8 {
                        if (cbp_luma >> blk8) & 1 == 1 {
                            for sub in 0..4u8 {
                                let blkz = (blk8 * 4 + sub) as usize;
                                let cur = grid.at(mb_x, mb_y).clone();
                                let (ca, cb) = cbf_neighbour_luma_ac(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    &cur,
                                    false,
                                    BlockType::Luma4x4,
                                    blkz as u8,
                                );
                                let coded = encode_residual_block_cabac(
                                    &mut cabac,
                                    &mut ctxs,
                                    BlockType::Luma4x4,
                                    &luma_blocks[blkz],
                                    16,
                                    Some(ca),
                                    Some(cb),
                                    false,
                                    1,
                                );
                                grid.at_mut(mb_x, mb_y).cbf_luma_4x4[blkz] = coded;
                            }
                        }
                    }
                }

                if cfg.chroma_format_idc == 3 {
                    // §7.3.5.3 — 4:4:4 chroma coded like luma: Cb plane
                    // first, then Cr, each walking the coded quadrants of
                    // the shared cbp_luma. blockCat 9/13 8x8 residuals
                    // (explicit cat-9/13 CBF) under transform_size_8x8;
                    // blockCat 8/12 full 4x4 residuals otherwise.
                    for (is_cr, fwd, scan8, blk8_type, blk4_type) in [
                        (
                            false,
                            &cb444,
                            &cb444_scan8,
                            BlockType::Cb8x8,
                            BlockType::CbLuma4x4,
                        ),
                        (
                            true,
                            &cr444,
                            &cr444_scan8,
                            BlockType::Cr8x8,
                            BlockType::CrLuma4x4,
                        ),
                    ] {
                        if transform_size_8x8 {
                            for blk8 in 0..4usize {
                                if (cbp_luma >> blk8) & 1 == 1 {
                                    let cur = grid.at(mb_x, mb_y).clone();
                                    let (a, b) = cbf_neighbour_8x8(
                                        &grid, mb_x, mb_y, &cur, false, blk8_type, blk8,
                                    );
                                    let coded = encode_residual_block_cabac(
                                        &mut cabac,
                                        &mut ctxs,
                                        blk8_type,
                                        &scan8[blk8],
                                        64,
                                        Some(a),
                                        Some(b),
                                        false,
                                        1,
                                    );
                                    let info = grid.at_mut(mb_x, mb_y);
                                    for sub in 0..4usize {
                                        if is_cr {
                                            info.cbf_cr_ac_444[blk8 * 4 + sub] = coded;
                                        } else {
                                            info.cbf_cb_ac_444[blk8 * 4 + sub] = coded;
                                        }
                                    }
                                }
                            }
                        } else {
                            for blk8 in 0..4u8 {
                                if (cbp_luma >> blk8) & 1 == 1 {
                                    for sub in 0..4u8 {
                                        let blkz = (blk8 * 4 + sub) as usize;
                                        let cur = grid.at(mb_x, mb_y).clone();
                                        let (ca, cb) = cbf_neighbour_luma_ac(
                                            &grid, mb_x, mb_y, &cur, false, blk4_type, blkz as u8,
                                        );
                                        let coded = encode_residual_block_cabac(
                                            &mut cabac,
                                            &mut ctxs,
                                            blk4_type,
                                            &fwd.levels_scan[blkz],
                                            16,
                                            Some(ca),
                                            Some(cb),
                                            false,
                                            1,
                                        );
                                        let info = grid.at_mut(mb_x, mb_y);
                                        if is_cr {
                                            info.cbf_cr_ac_444[blkz] = coded;
                                        } else {
                                            info.cbf_cb_ac_444[blkz] = coded;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if cfg.chroma_format_idc != 0 {
                    // 4:2:0 / 4:2:2 — ChromaDCLevel (4 / 8 coefficients,
                    // NumC8x8-aware eq. (9-22) contexts) + per-plane
                    // ChromaACLevel blocks on the 2x2 / 2x4 grid.
                    let num_c8x8: u32 = if cfg.chroma_format_idc == 2 { 2 } else { 1 };
                    let n_dc = (4 * num_c8x8) as usize;
                    let dc_cb_slice: &[i32] = if cfg.chroma_format_idc == 2 {
                        &cb_dc8[..]
                    } else {
                        &cb_dc[..]
                    };
                    let dc_cr_slice: &[i32] = if cfg.chroma_format_idc == 2 {
                        &cr_dc8[..]
                    } else {
                        &cr_dc[..]
                    };
                    if cbp_chroma > 0 {
                        let (cb_a, cb_b) =
                            cbf_neighbour_mb_level(&grid, mb_x, mb_y, false, CbfPlane::CbDc);
                        let cb_dc_coded = encode_residual_block_cabac(
                            &mut cabac,
                            &mut ctxs,
                            BlockType::ChromaDc,
                            dc_cb_slice,
                            n_dc as u32,
                            Some(cb_a),
                            Some(cb_b),
                            false,
                            num_c8x8,
                        );
                        grid.at_mut(mb_x, mb_y).cbf_cb_dc = cb_dc_coded;
                        let (cr_a, cr_b) =
                            cbf_neighbour_mb_level(&grid, mb_x, mb_y, false, CbfPlane::CrDc);
                        let cr_dc_coded = encode_residual_block_cabac(
                            &mut cabac,
                            &mut ctxs,
                            BlockType::ChromaDc,
                            dc_cr_slice,
                            n_dc as u32,
                            Some(cr_a),
                            Some(cr_b),
                            false,
                            num_c8x8,
                        );
                        grid.at_mut(mb_x, mb_y).cbf_cr_dc = cr_dc_coded;
                    }
                    if cbp_chroma == 2 {
                        for blk in 0..n_dc {
                            let ac: &[i32] = if cfg.chroma_format_idc == 2 {
                                &cb_ac8[blk][..15]
                            } else {
                                &cb_ac_scan[blk][..15]
                            };
                            let cur = grid.at(mb_x, mb_y).clone();
                            let (ca, cb) = cbf_neighbour_chroma_ac(
                                &grid,
                                mb_x,
                                mb_y,
                                &cur,
                                false,
                                blk as u8,
                                false,
                                cfg.chroma_format_idc,
                            );
                            let coded = encode_residual_block_cabac(
                                &mut cabac,
                                &mut ctxs,
                                BlockType::ChromaAc,
                                ac,
                                15,
                                Some(ca),
                                Some(cb),
                                false,
                                num_c8x8,
                            );
                            grid.at_mut(mb_x, mb_y).cbf_cb_ac[blk] = coded;
                        }
                        for blk in 0..n_dc {
                            let ac: &[i32] = if cfg.chroma_format_idc == 2 {
                                &cr_ac8[blk][..15]
                            } else {
                                &cr_ac_scan[blk][..15]
                            };
                            let cur = grid.at(mb_x, mb_y).clone();
                            let (ca, cb) = cbf_neighbour_chroma_ac(
                                &grid,
                                mb_x,
                                mb_y,
                                &cur,
                                false,
                                blk as u8,
                                true,
                                cfg.chroma_format_idc,
                            );
                            let coded = encode_residual_block_cabac(
                                &mut cabac,
                                &mut ctxs,
                                BlockType::ChromaAc,
                                ac,
                                15,
                                Some(ca),
                                Some(cb),
                                false,
                                num_c8x8,
                            );
                            grid.at_mut(mb_x, mb_y).cbf_cr_ac[blk] = coded;
                        }
                    }
                }

                // Reconstruct luma (pred + residual) per 8x8 quadrant.
                for blk8 in 0..4usize {
                    let send = (cbp_luma >> blk8) & 1 == 1;
                    for sub in 0..4usize {
                        let blkz = blk8 * 4 + sub;
                        let (bx, by) = LUMA_4X4_BLK[blkz];
                        for j in 0..4usize {
                            for i in 0..4usize {
                                let p = pred_y[(by * 4 + j) * 16 + bx * 4 + i];
                                let r = if send {
                                    recon_residual_y[(by * 4 + j) * 16 + bx * 4 + i]
                                } else {
                                    0
                                };
                                let py = mb_y * 16 + by * 4 + j;
                                let px = mb_x * 16 + bx * 4 + i;
                                recon_y[py * width + px] = (p + r).clamp(0, 255) as u8;
                            }
                        }
                    }
                }
                // Reconstruct chroma — apply the residual to the predictor.
                match cfg.chroma_format_idc {
                    // Round-448 — 4:0:0: nothing to reconstruct.
                    0 => {}
                    3 => {
                        // §8.5.5 — per-quadrant gating by the shared
                        // cbp_luma, like luma (a cbp-0 quadrant is pred+0).
                        for (fwd, pred, recon) in [
                            (&cb444, &pred_u, &mut recon_u),
                            (&cr444, &pred_v, &mut recon_v),
                        ] {
                            for blk8 in 0..4usize {
                                let send = (cbp_luma >> blk8) & 1 == 1;
                                for sub in 0..4usize {
                                    let blkz = blk8 * 4 + sub;
                                    let (bx, by) = LUMA_4X4_BLK[blkz];
                                    for j in 0..4usize {
                                        for i in 0..4usize {
                                            let p = pred[(by * 4 + j) * 16 + bx * 4 + i];
                                            let r = if send {
                                                fwd.recon_residual[blkz][j * 4 + i]
                                            } else {
                                                0
                                            };
                                            let cy = mb_y * 16 + by * 4 + j;
                                            let cx = mb_x * 16 + bx * 4 + i;
                                            recon[cy * chroma_w + cx] = (p + r).clamp(0, 255) as u8;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    2 => {
                        // §8.5.11.2 — a cbp_chroma == 1 MB has every AC
                        // level at zero, so the full recon residual is
                        // already the DC-only reconstruction.
                        for j in 0..16usize {
                            for i in 0..8usize {
                                let cy = mb_y * 16 + j;
                                let cx = mb_x * 8 + i;
                                let (ru, rv) = if cbp_chroma > 0 {
                                    (cb_recon_res_422[j * 8 + i], cr_recon_res_422[j * 8 + i])
                                } else {
                                    (0, 0)
                                };
                                recon_u[cy * chroma_w + cx] =
                                    (pred_u[j * 8 + i] + ru).clamp(0, 255) as u8;
                                recon_v[cy * chroma_w + cx] =
                                    (pred_v[j * 8 + i] + rv).clamp(0, 255) as u8;
                            }
                        }
                    }
                    _ => {
                        let recon_cb_residual = if cbp_chroma == 2 {
                            cb_recon_res
                        } else if cbp_chroma == 1 {
                            chroma_residual_dc_only(&cb_dc, qp_c, &wq.w4)
                        } else {
                            [0i32; 64]
                        };
                        let recon_cr_residual = if cbp_chroma == 2 {
                            cr_recon_res
                        } else if cbp_chroma == 1 {
                            chroma_residual_dc_only(&cr_dc, qp_c, &wq.w4)
                        } else {
                            [0i32; 64]
                        };
                        for j in 0..8usize {
                            for i in 0..8usize {
                                let cy = mb_y * 8 + j;
                                let cx = mb_x * 8 + i;
                                recon_u[cy * chroma_w + cx] = (pred_u[j * 8 + i]
                                    + recon_cb_residual[j * 8 + i])
                                    .clamp(0, 255)
                                    as u8;
                                recon_v[cy * chroma_w + cx] = (pred_v[j * 8 + i]
                                    + recon_cr_residual[j * 8 + i])
                                    .clamp(0, 255)
                                    as u8;
                            }
                        }
                    }
                }

                // Update grid.
                let info = grid.at_mut(mb_x, mb_y);
                info.available = true;
                info.is_intra = false;
                info.is_skip = false;
                info.cbp_luma = cbp_luma;
                info.cbp_chroma = cbp_chroma;
                info.transform_size_8x8 = transform_size_8x8;
                info.abs_mvd_l0_x = abs_mvd_x;
                info.abs_mvd_l0_y = abs_mvd_y;
                info.ref_idx_l0_8x8 = [0; 4];
                info.mv_l0_8x8 = mvs_8x8;
                if transform_size_8x8 {
                    i8x8_mb_count += 1;
                }

                // §8.7.2.1 — the vector of each 4x4 block (§6.4.3 order:
                // four per 8x8 quadrant).
                let mv_l0_4x4: [(i16, i16); 16] = std::array::from_fn(|blk| {
                    let mv = mvs_8x8[blk / 4];
                    (
                        mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    )
                });
                let chroma_nonzero_4x4: u16 = match cfg.chroma_format_idc {
                    0 => 0, // no chroma at 4:0:0.
                    3 => 0, // deblock disabled at 4:4:4.
                    2 => {
                        let mut mask = 0u16;
                        if cbp_chroma == 2 {
                            for k in 0..8usize {
                                if cb_ac8[k].iter().any(|&v| v != 0) {
                                    mask |= 1u16 << k;
                                }
                                if cr_ac8[k].iter().any(|&v| v != 0) {
                                    mask |= 1u16 << (8 + k);
                                }
                            }
                        }
                        mask
                    }
                    _ => {
                        let cb_ac_per4x4: [bool; 4] = std::array::from_fn(|i| {
                            cbp_chroma == 2 && cb_ac_scan[i].iter().any(|&v| v != 0)
                        });
                        let cr_ac_per4x4: [bool; 4] = std::array::from_fn(|i| {
                            cbp_chroma == 2 && cr_ac_scan[i].iter().any(|&v| v != 0)
                        });
                        chroma_nz_mask_from_blocks(&cb_ac_per4x4, &cr_ac_per4x4)
                    }
                };
                mb_dbl[mb_addr] = MbDeblockInfo {
                    is_intra: false,
                    // §7.4.5 / §8.7 — the decoder's chain QP_Y: equals
                    // `qp_y` when this MB carried a delta (cbp > 0),
                    // otherwise the inherited previous-MB QP.
                    qp_y: chain_qp,
                    luma_nonzero_4x4: luma_nz_mask_from_blocks(&blk_has_nz),
                    chroma_nonzero_4x4,
                    mv_l0: mv_l0_4x4,
                    ref_idx_l0: [0; 4],
                    ref_poc_l0: [0; 4],
                    transform_size_8x8_flag: transform_size_8x8,
                    ..Default::default()
                };

                let is_last = mb_x + 1 == width_mbs && mb_y + 1 == height_mbs;
                encode_end_of_slice_flag(&mut cabac, is_last);
            }
        }

        let cabac_payload = cabac.finish();
        let mut slice_rbsp = sw.into_bytes();
        slice_rbsp.extend_from_slice(&cabac_payload);
        stream.extend_from_slice(&build_nal_unit(2, NalUnitType::SliceNonIdr, &slice_rbsp));

        // Picture-level deblocking (skipped at 4:4:4 — disabled in the
        // slice header, mirroring encode_idr_cabac).
        if cfg.chroma_format_idc != 3 {
            crate::encoder::deblock::deblock_recon_with_chroma_array_type(
                cfg.width,
                cfg.height,
                chroma_w as u32,
                chroma_h as u32,
                &mut recon_y,
                &mut recon_u,
                &mut recon_v,
                &mb_dbl,
                0,
                cfg.width / 16,
                cfg.height / 16,
                cfg.chroma_format_idc,
            );
        }

        // Round-32 — capture per-8x8 MV state from the grid so a
        // downstream B-slice's colZeroFlag check (§8.4.1.2.2 step 7)
        // sees real MVs, not all-zero. Intra MBs and unencoded slots
        // map to (mv=0, ref=-1, is_intra=true) per §8.4.1.2.1.
        let n_parts = width_mbs * height_mbs * 4;
        let mut partition_mvs = Vec::with_capacity(n_parts);
        for slot in &grid.mbs {
            for part in 0..4usize {
                let (mv, ref_idx, is_intra) = if !slot.available || slot.is_intra {
                    (Mv::ZERO, -1i32, true)
                } else {
                    (slot.mv_l0_8x8[part], slot.ref_idx_l0_8x8[part], false)
                };
                partition_mvs.push(FrameRefPartitionMv {
                    mv_l0: (
                        mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    ),
                    ref_idx_l0: ref_idx.clamp(-1, 127) as i8,
                    is_intra,
                });
            }
        }

        EncodedP {
            annex_b: stream,
            recon_y,
            recon_u,
            recon_v,
            recon_width: cfg.width,
            recon_height: cfg.height,
            frame_num,
            pic_order_cnt_lsb,
            partition_mvs,
            i8x8_mb_count,
            pred_weight_table: None,
            skipped_mb_count: 0,
        }
    }

    /// Round-31 — encode a non-reference B-slice using **CABAC** entropy
    /// coding.
    ///
    /// Per-MB strategy (intentionally simple, matching the round-30 P
    /// path): compute four candidate inter predictors at forced MV =
    /// (0, 0):
    ///
    /// 1. `B_L0_16x16` — list-0 predictor only.
    /// 2. `B_L1_16x16` — list-1 predictor only.
    /// 3. `B_Bi_16x16` — §8.4.2.3.1 default merge `(L0 + L1 + 1) >> 1`.
    ///
    /// Pick the lowest-SAD candidate, transform/quantise the residual,
    /// emit `mb_skip_flag = 0`, the chosen mb_type, the L0/L1 mvds (each
    /// at zero), `coded_block_pattern`, optional `mb_qp_delta`, and the
    /// residual blocks.
    ///
    /// `B_Skip` and `B_Direct_16x16` are intentionally **not** emitted by
    /// this round. Both rely on the §8.4.1.2 direct-mode derivation which
    /// is non-trivial to mirror in the CABAC encoder; with the encoder /
    /// decoder mvp both fixed at zero, the explicit `B_L*_16x16` types
    /// already deliver the correct samples.
    ///
    /// Caller is responsible for emitting the SPS / PPS / IDR before
    /// calling this method (the same as for [`Encoder::encode_p_cabac`]).
    /// The SPS must declare `max_num_ref_frames >= 2` and
    /// `profile_idc >= 77` (Main); the PPS must have
    /// `entropy_coding_mode_flag = 1`.
    pub fn encode_b_cabac(
        &self,
        frame: &YuvFrame<'_>,
        ref_l0: &EncodedFrameRef<'_>,
        ref_l1: &EncodedFrameRef<'_>,
        frame_num: u32,
        pic_order_cnt_lsb: u32,
    ) -> EncodedB {
        crate::encoder::transform::set_trellis_full(self.cfg.trellis_full);
        self.encode_b_cabac_with_qp(
            frame,
            ref_l0,
            ref_l1,
            frame_num,
            pic_order_cnt_lsb,
            self.config().qp,
        )
    }

    /// [`encode_b_cabac`](Self::encode_b_cabac) with a per-frame QP
    /// override — same mechanics as
    /// [`encode_idr_cabac_with_qp`](Self::encode_idr_cabac_with_qp).
    pub fn encode_b_cabac_with_qp(
        &self,
        frame: &YuvFrame<'_>,
        ref_l0: &EncodedFrameRef<'_>,
        ref_l1: &EncodedFrameRef<'_>,
        frame_num: u32,
        pic_order_cnt_lsb: u32,
        frame_qp: i32,
    ) -> EncodedB {
        self.encode_b_cabac_impl(
            frame,
            ref_l0,
            ref_l1,
            frame_num,
            pic_order_cnt_lsb,
            frame_qp,
            None,
        )
    }

    /// [`encode_b_cabac_with_qp`](Self::encode_b_cabac_with_qp) plus
    /// **MB-row QP modulation** toward a whole-slice bit budget
    /// (round-443) — the CABAC sibling of
    /// [`encode_b_rate_adaptive`](Self::encode_b_rate_adaptive), with
    /// the same row controller as
    /// [`encode_p_cabac_rate_adaptive`](Self::encode_p_cabac_rate_adaptive).
    /// Row-QP steps ride §7.4.5 `mb_qp_delta` under the §9.3.3.1.1.5
    /// context chain (B_Skip and cbp == 0 MBs reset
    /// `prev_mb_qp_delta_nonzero` and inherit the previous QP_Y; the
    /// §8.7 deblock strengths follow the decoder's chain).
    ///
    /// 4:2:0 only, mirroring the CAVLC entry point.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_b_cabac_rate_adaptive(
        &self,
        frame: &YuvFrame<'_>,
        ref_l0: &EncodedFrameRef<'_>,
        ref_l1: &EncodedFrameRef<'_>,
        frame_num: u32,
        pic_order_cnt_lsb: u32,
        frame_qp: i32,
        frame_budget_bits: u64,
    ) -> EncodedB {
        assert_eq!(
            self.config().chroma_format_idc,
            1,
            "encode_b_cabac_rate_adaptive requires 4:2:0"
        );
        self.encode_b_cabac_impl(
            frame,
            ref_l0,
            ref_l1,
            frame_num,
            pic_order_cnt_lsb,
            frame_qp,
            Some(frame_budget_bits),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_b_cabac_impl(
        &self,
        frame: &YuvFrame<'_>,
        ref_l0: &EncodedFrameRef<'_>,
        ref_l1: &EncodedFrameRef<'_>,
        frame_num: u32,
        pic_order_cnt_lsb: u32,
        frame_qp: i32,
        row_budget_bits: Option<u64>,
    ) -> EncodedB {
        // The quantiser's trellis mode is per-thread state: set it on
        // whichever thread codes this picture.
        crate::encoder::transform::set_trellis_full(self.cfg.trellis_full);
        assert!(
            (0..=51).contains(&frame_qp),
            "frame_qp {frame_qp} out of 0..=51"
        );
        let cfg = self.config();
        assert!(
            cfg.cabac,
            "encode_b_cabac requires EncoderConfig::cabac = true",
        );
        // Round-391 — non-flat scaling matrices run on the CABAC B
        // path at 4:2:0 (see encode_p_cabac).
        let wq = cfg.scaling_matrix.inter_weights();
        assert!(
            cfg.profile_idc >= 77,
            "CABAC + B-slices require Main profile or higher (got profile_idc={})",
            cfg.profile_idc,
        );
        // Round-391 — CABAC B also runs at 4:2:2 / 4:4:4; round-397
        // extends those formats with B_Skip / B_Direct_16x16 (§8.4.1.2.2
        // spatial direct). Partitions + mixed B_8x8 stay 4:2:0-only
        // encoder choices.
        assert!(
            matches!(cfg.chroma_format_idc, 0..=3),
            "encode_b_cabac supports chroma_format_idc 0 (4:0:0), 1 (4:2:0), 2 (4:2:2) and 3 (4:4:4)",
        );
        // Round-397 — non-flat scaling matrices run at every chroma
        // format (see encode_idr).
        assert_eq!(frame.width, cfg.width);
        assert_eq!(frame.height, cfg.height);
        assert_eq!(ref_l0.width, cfg.width);
        assert_eq!(ref_l0.height, cfg.height);
        assert_eq!(ref_l1.width, cfg.width);
        assert_eq!(ref_l1.height, cfg.height);

        let width = cfg.width as usize;
        let height = cfg.height as usize;
        let width_mbs = (cfg.width / 16) as usize;
        let height_mbs = (cfg.height / 16) as usize;
        // Both lists' motion searches of every macroblock run ahead of
        // the loop, on the thread budget.
        let _plans = crate::encoder::plan::install_b(
            frame.y,
            width,
            ref_l0,
            ref_l1,
            width_mbs,
            height_mbs,
            cfg.threads,
        );
        // §6.2 Table 6-1 — chroma plane dimensions.
        let chroma_w = match cfg.chroma_format_idc {
            0 => 0,
            3 => width,
            _ => width / 2,
        };
        let chroma_h = match cfg.chroma_format_idc {
            0 => 0,
            2 | 3 => height,
            _ => height / 2,
        };
        // Per-MB chroma tile dimensions.
        let (ct_w, ct_h) = match cfg.chroma_format_idc {
            0 => (0usize, 0usize),
            3 => (16usize, 16usize),
            2 => (8usize, 16usize),
            _ => (8usize, 8usize),
        };

        let qp_bd_offset_c = qp_bd_offset(cfg.bit_depth_chroma_minus8);
        // §7.4.5 decoded-QP chain (round 443): `chain_qp` is the QP_Y
        // the decoder holds after the most recent MB — the predictor
        // for the next `mb_qp_delta`. `want_qp` is the row-modulated
        // target QP. Without a row budget both stay pinned at
        // `frame_qp` and every emitted delta is 0, matching the
        // pre-round-443 bitstream exactly.
        let mut chain_qp = frame_qp;
        let mut want_qp = frame_qp;

        let mut stream: Vec<u8> = Vec::new();

        let mut sw = BitWriter::new();
        write_b_slice_header(
            &mut sw,
            &BSliceHeaderConfig {
                first_mb_in_slice: 0,
                slice_type_raw: 6, // B, all-same-type
                pic_parameter_set_id: 0,
                colour_plane_id: cfg.colour_plane_id,
                frame_num,
                frame_num_bits: 8,
                pic_order_cnt_lsb,
                poc_lsb_bits: 8,
                // §8.4.1.2.2 spatial direct — the CABAC B encoder emits
                // B_Skip / B_Direct_16x16 against the spatial derivation
                // (mirrored in `cabac_b_spatial_direct_derive`).
                direct_spatial_mv_pred_flag: true,
                slice_qp_delta: frame_qp - cfg.qp,
                // 4:4:4 mirrors encode_idr_cabac: deblocking disabled.
                disable_deblocking_filter_idc: if cfg.chroma_format_idc == 3 { 1 } else { 0 },
                slice_alpha_c0_offset_div2: 0,
                slice_beta_offset_div2: 0,
                nal_ref_idc: 0, // non-reference B
                pred_weight_table: None,
                cabac: Some(CabacSliceParams { cabac_init_idc: 0 }),
                field: FieldPicSignal::FrameMbsOnly,
            },
        );
        // §7.3.4 — cabac_alignment_one_bit until byte aligned.
        while !sw.byte_aligned() {
            sw.u(1, 1);
        }

        let mut cabac = CabacEncoder::new();
        // §9.3.1.1 — context variables initialise from SliceQP_Y (the
        // slice-header QP), NOT the row-modulated per-MB QP.
        let mut ctxs = CabacContexts::init(SliceKind::B, Some(0), frame_qp).expect("ctx init");

        let mut recon_y = vec![0u8; width * height];
        let mut recon_u = vec![0u8; chroma_w * chroma_h];
        let mut recon_v = vec![0u8; chroma_w * chroma_h];
        let mut grid = CabacEncGrid::new(width_mbs, height_mbs);
        let mut mb_dbl: Vec<MbDeblockInfo> = vec![MbDeblockInfo::default(); width_mbs * height_mbs];
        let mut prev_mb_qp_delta_nonzero = false;
        // Round-385 — count of MBs coded with transform_size_8x8_flag = 1.
        let mut i8x8_mb_count = 0u32;

        for mb_y in 0..height_mbs {
            // Round 443 — MB-row QP modulation, CABAC B counterpart of
            // the round-420/430 controllers (same response curve, see
            // `encode_p_cabac_impl`).
            if let Some(budget) = row_budget_bits
                && mb_y > 0
                && budget > 0
            {
                let frac = mb_y as f64 / height_mbs as f64;
                let spent = (sw.bits_emitted() + cabac.bits_emitted()) as f64;
                let expected = (budget as f64 * frac).max(1.0);
                let ratio = spent.max(1.0) / expected;
                let adj = if ratio >= 1.0 {
                    (6.0 * ratio.log2()).round() as i32
                } else {
                    (3.0 * ratio.log2()).round() as i32
                };
                let mut new_want = frame_qp + adj;
                if new_want < frame_qp && frac < 0.6 {
                    new_want = frame_qp;
                }
                want_qp = new_want
                    .clamp(want_qp - 1, want_qp + 2)
                    .clamp(frame_qp - 2, frame_qp + 6)
                    .clamp(0, 51);
            }
            let qp_y = want_qp;
            let qp_c = qp_y_to_qp_c_with_bd_offset(qp_y, 0, qp_bd_offset_c);
            for mb_x in 0..width_mbs {
                let mb_addr = mb_y * width_mbs + mb_x;

                // Round-32 — per-list quarter-pel ME. Same routine as the
                // CAVLC encode_b_mb path; only the reference plane differs.
                let me_l0 = search_quarter_pel_16x16(
                    frame.y,
                    width,
                    cfg.width,
                    cfg.height,
                    ref_l0.recon_y,
                    ref_l0.width as usize,
                    ref_l0.width,
                    ref_l0.height,
                    mb_x,
                    mb_y,
                    16,
                    16,
                );
                let me_l1 = search_quarter_pel_16x16(
                    frame.y,
                    width,
                    cfg.width,
                    cfg.height,
                    ref_l1.recon_y,
                    ref_l1.width as usize,
                    ref_l1.width,
                    ref_l1.height,
                    mb_x,
                    mb_y,
                    16,
                    16,
                );
                let mv_l0 = Mv::new(me_l0.mv_x, me_l0.mv_y);
                let mv_l1 = Mv::new(me_l1.mv_x, me_l1.mv_y);
                // §8.4.1.3 mvp per list (single ref → ref_idx = 0). Used
                // when we emit the explicit `B_L0/L1/Bi_16x16` rows.
                let mvp_l0 = cabac_mvp_for_16x16(&grid, mb_x, mb_y, 0, 0);
                let mvp_l1 = cabac_mvp_for_16x16(&grid, mb_x, mb_y, 1, 0);

                // ---- Round-391/397: 4:2:2 / 4:4:4 CABAC B MB ----
                //
                // Mode set: B_Skip / B_Direct_16x16 (§8.4.1.2.2 spatial
                // direct, uniform gate — round-397) plus the explicit
                // 16x16 rows (B_L0 / B_L1 / B_Bi). Per-list luma SAD
                // picks the shape; chroma is motion-compensated per
                // §8.4.1.4 (4:2:2) or like luma per §8.4.2.2 (4:4:4);
                // the residual pipeline and the blockCat-8/12 / 5/9/13
                // emit mirror encode_p_cabac.
                if cfg.chroma_format_idc != 1 {
                    let pred_y_l0 = build_inter_pred_luma_local(
                        ref_l0.recon_y,
                        ref_l0.width,
                        ref_l0.height,
                        mb_x,
                        mb_y,
                        mv_l0,
                    );
                    let pred_y_l1 = build_inter_pred_luma_local(
                        ref_l1.recon_y,
                        ref_l1.width,
                        ref_l1.height,
                        mb_x,
                        mb_y,
                        mv_l1,
                    );
                    let mut pred_y_bi = [0i32; 256];
                    for i in 0..256 {
                        pred_y_bi[i] = ((pred_y_l0[i] + pred_y_l1[i] + 1) >> 1).clamp(0, 255);
                    }
                    let sad_of = |pred: &[i32; 256]| -> u64 {
                        let mut d = 0u64;
                        for j in 0..16usize {
                            for i in 0..16usize {
                                let sv = frame.y[(mb_y * 16 + j) * width + mb_x * 16 + i] as i32;
                                d += sv.abs_diff(pred[j * 16 + i]) as u64;
                            }
                        }
                        d
                    };
                    let sad_l0 = sad_of(&pred_y_l0);
                    let sad_l1 = sad_of(&pred_y_l1);
                    let sad_bi = sad_of(&pred_y_bi);

                    // Round-397 — §8.4.1.2.2 spatial-direct trial at
                    // 4:2:2 / 4:4:4 (uniform-derivation gate as in the
                    // 4:2:0 branch below). Direct wins when its SAD is
                    // within the Lagrangian rate-savings bias of every
                    // explicit candidate; a winning direct MB whose
                    // residual quantises to zero folds into B_Skip.
                    let direct = cabac_b_spatial_direct_derive(
                        &grid,
                        ref_l1.partition_mvs,
                        width_mbs,
                        mb_x,
                        mb_y,
                    );
                    let direct_pred_kind: Option<u32> =
                        match (direct.ref_idx_l0 >= 0, direct.ref_idx_l1 >= 0) {
                            (true, true) => Some(3),  // Bi
                            (true, false) => Some(1), // L0
                            (false, true) => Some(2), // L1
                            (false, false) => None,
                        };
                    let build_y_kind = |kind: u32, l0mv: Mv, l1mv: Mv| -> [i32; 256] {
                        match kind {
                            1 => build_inter_pred_luma_local(
                                ref_l0.recon_y,
                                ref_l0.width,
                                ref_l0.height,
                                mb_x,
                                mb_y,
                                l0mv,
                            ),
                            2 => build_inter_pred_luma_local(
                                ref_l1.recon_y,
                                ref_l1.width,
                                ref_l1.height,
                                mb_x,
                                mb_y,
                                l1mv,
                            ),
                            _ => {
                                let a = build_inter_pred_luma_local(
                                    ref_l0.recon_y,
                                    ref_l0.width,
                                    ref_l0.height,
                                    mb_x,
                                    mb_y,
                                    l0mv,
                                );
                                let b = build_inter_pred_luma_local(
                                    ref_l1.recon_y,
                                    ref_l1.width,
                                    ref_l1.height,
                                    mb_x,
                                    mb_y,
                                    l1mv,
                                );
                                let mut bi = [0i32; 256];
                                for i in 0..256 {
                                    bi[i] = ((a[i] + b[i] + 1) >> 1).clamp(0, 255);
                                }
                                bi
                            }
                        }
                    };
                    let (direct_competitive, direct_pred_y, sad_direct) =
                        match (direct.is_uniform(), direct_pred_kind) {
                            (true, Some(dpk)) => {
                                let dy = build_y_kind(dpk, direct.mv_l0(), direct.mv_l1());
                                let dsad = sad_of(&dy);
                                (true, dy, dsad)
                            }
                            _ => (false, [0i32; 256], u64::MAX),
                        };
                    let lambda = (qp_y / 6).clamp(0, 8) as u64;
                    let direct_bias_sad: u64 = (lambda + 1) * 16;
                    let is_direct = direct_competitive
                        && sad_direct <= sad_l0.saturating_add(direct_bias_sad)
                        && sad_direct <= sad_l1.saturating_add(direct_bias_sad)
                        && sad_direct <= sad_bi.saturating_add(direct_bias_sad);

                    // Tie-break Bi → L0 → L1 (round-20 policy); direct
                    // overrides with mb_type raw 0 when competitive.
                    let explicit_kind: u32 = if sad_bi <= sad_l0 && sad_bi <= sad_l1 {
                        3
                    } else if sad_l0 <= sad_l1 {
                        1
                    } else {
                        2
                    };
                    // Effective list usage + MVs: direct MBs take the
                    // §8.4.1.2.2 derivation outputs; explicit MBs take
                    // the per-list ME winners.
                    let (pred_y, eff_kind, eff_mv_l0, eff_mv_l1) = if is_direct {
                        (
                            direct_pred_y,
                            direct_pred_kind.expect("direct chosen → kind set"),
                            direct.mv_l0(),
                            direct.mv_l1(),
                        )
                    } else {
                        (
                            match explicit_kind {
                                1 => pred_y_l0,
                                2 => pred_y_l1,
                                _ => pred_y_bi,
                            },
                            explicit_kind,
                            mv_l0,
                            mv_l1,
                        )
                    };
                    let uses_l0 = eff_kind == 1 || eff_kind == 3;
                    let uses_l1 = eff_kind == 2 || eff_kind == 3;

                    // Chroma predictor per list + format, then merge.
                    let build_c = |plane: &[u8], mv: Mv| -> Vec<i32> {
                        match cfg.chroma_format_idc {
                            // Round-448 — 4:0:0: no chroma planes.
                            0 => Vec::new(),
                            3 => build_inter_pred_luma_local(
                                plane,
                                chroma_w as u32,
                                chroma_h as u32,
                                mb_x,
                                mb_y,
                                mv,
                            )
                            .to_vec(),
                            _ => build_inter_pred_chroma_local_422(
                                plane,
                                chroma_w as u32,
                                chroma_h as u32,
                                mb_x,
                                mb_y,
                                mv,
                            )
                            .to_vec(),
                        }
                    };
                    let tile = ct_w * ct_h;
                    let (pred_u, pred_v): (Vec<i32>, Vec<i32>) = match eff_kind {
                        1 => (
                            build_c(ref_l0.recon_u, eff_mv_l0),
                            build_c(ref_l0.recon_v, eff_mv_l0),
                        ),
                        2 => (
                            build_c(ref_l1.recon_u, eff_mv_l1),
                            build_c(ref_l1.recon_v, eff_mv_l1),
                        ),
                        _ => {
                            let u0 = build_c(ref_l0.recon_u, eff_mv_l0);
                            let u1 = build_c(ref_l1.recon_u, eff_mv_l1);
                            let v0 = build_c(ref_l0.recon_v, eff_mv_l0);
                            let v1 = build_c(ref_l1.recon_v, eff_mv_l1);
                            let mut u = vec![0i32; tile];
                            let mut v = vec![0i32; tile];
                            for k in 0..tile {
                                u[k] = ((u0[k] + u1[k] + 1) >> 1).clamp(0, 255);
                                v[k] = ((v0[k] + v1[k] + 1) >> 1).clamp(0, 255);
                            }
                            (u, v)
                        }
                    };

                    // ---- Round-397: 16x8 / 8x16 partition trial ----
                    // (round-22 logic; per-format chroma-rect MC). The
                    // Direct winner is never overridden — B_Skip
                    // dominates any partition mode rate-wise.
                    #[allow(clippy::type_complexity)]
                    let mut partition_choice: Option<(
                        PartitionShape,
                        BPartPred,
                        BPartPred,
                        Mv,
                        Mv,
                        Mv,
                        Mv,
                    )> = None;
                    if !is_direct {
                        let mut me_l0_cells = [Mv::ZERO; 4];
                        let mut me_l1_cells = [Mv::ZERO; 4];
                        for cell in 0..4usize {
                            let sx = cell % 2;
                            let sy = cell / 2;
                            let r0 = search_quarter_pel_8x8(
                                frame.y,
                                width,
                                cfg.width,
                                cfg.height,
                                ref_l0.recon_y,
                                ref_l0.width as usize,
                                ref_l0.width,
                                ref_l0.height,
                                mb_x,
                                mb_y,
                                sx,
                                sy,
                                4,
                                4,
                            );
                            let r1 = search_quarter_pel_8x8(
                                frame.y,
                                width,
                                cfg.width,
                                cfg.height,
                                ref_l1.recon_y,
                                ref_l1.width as usize,
                                ref_l1.width,
                                ref_l1.height,
                                mb_x,
                                mb_y,
                                sx,
                                sy,
                                4,
                                4,
                            );
                            me_l0_cells[cell] = Mv::new(r0.mv_x, r0.mv_y);
                            me_l1_cells[cell] = Mv::new(r1.mv_x, r1.mv_y);
                        }
                        let cand_top_l0 = [mv_l0, me_l0_cells[0], me_l0_cells[1]];
                        let cand_top_l1 = [mv_l1, me_l1_cells[0], me_l1_cells[1]];
                        let cand_bot_l0 = [mv_l0, me_l0_cells[2], me_l0_cells[3]];
                        let cand_bot_l1 = [mv_l1, me_l1_cells[2], me_l1_cells[3]];
                        let (top_mode, top_mv_l0, top_mv_l1, sad_top) =
                            best_partition_mode_b(&cand_top_l0, &cand_top_l1, |pred, mv0, mv1| {
                                partition_sad_b_16x8(
                                    pred, frame.y, width, ref_l0, ref_l1, mb_x, mb_y, 0, mv0, mv1,
                                )
                            });
                        let (bot_mode, bot_mv_l0, bot_mv_l1, sad_bot) =
                            best_partition_mode_b(&cand_bot_l0, &cand_bot_l1, |pred, mv0, mv1| {
                                partition_sad_b_16x8(
                                    pred, frame.y, width, ref_l0, ref_l1, mb_x, mb_y, 8, mv0, mv1,
                                )
                            });
                        let sad_16x8_total = (sad_top as u64).saturating_add(sad_bot as u64);
                        let cand_left_l0 = [mv_l0, me_l0_cells[0], me_l0_cells[2]];
                        let cand_left_l1 = [mv_l1, me_l1_cells[0], me_l1_cells[2]];
                        let cand_right_l0 = [mv_l0, me_l0_cells[1], me_l0_cells[3]];
                        let cand_right_l1 = [mv_l1, me_l1_cells[1], me_l1_cells[3]];
                        let (left_mode, left_mv_l0, left_mv_l1, sad_left) = best_partition_mode_b(
                            &cand_left_l0,
                            &cand_left_l1,
                            |pred, mv0, mv1| {
                                partition_sad_b_8x16(
                                    pred, frame.y, width, ref_l0, ref_l1, mb_x, mb_y, 0, mv0, mv1,
                                )
                            },
                        );
                        let (right_mode, right_mv_l0, right_mv_l1, sad_right) =
                            best_partition_mode_b(
                                &cand_right_l0,
                                &cand_right_l1,
                                |pred, mv0, mv1| {
                                    partition_sad_b_8x16(
                                        pred, frame.y, width, ref_l0, ref_l1, mb_x, mb_y, 8, mv0,
                                        mv1,
                                    )
                                },
                            );
                        let sad_8x16_total = (sad_left as u64).saturating_add(sad_right as u64);
                        let best_16x16_sad = sad_bi.min(sad_l0).min(sad_l1);
                        let part_bias_sad: u64 = (lambda + 1) * 8;
                        let part_threshold = best_16x16_sad.saturating_sub(part_bias_sad);
                        let (part_winner, part_winner_sad) = if sad_16x8_total <= sad_8x16_total {
                            (PartitionShape::P16x8, sad_16x8_total)
                        } else {
                            (PartitionShape::P8x16, sad_8x16_total)
                        };
                        if part_winner_sad < part_threshold {
                            partition_choice = Some(match part_winner {
                                PartitionShape::P16x8 => (
                                    PartitionShape::P16x8,
                                    top_mode,
                                    bot_mode,
                                    top_mv_l0,
                                    top_mv_l1,
                                    bot_mv_l0,
                                    bot_mv_l1,
                                ),
                                PartitionShape::P8x16 => (
                                    PartitionShape::P8x16,
                                    left_mode,
                                    right_mode,
                                    left_mv_l0,
                                    left_mv_l1,
                                    right_mv_l0,
                                    right_mv_l1,
                                ),
                            });
                        }
                    }
                    // Composite predictor override for the partition
                    // winner: luma via the shared partition predictors,
                    // chroma via the per-format rect MC (§8.4.1.4 /
                    // §8.4.2.2 — a 16x8 luma half maps to a
                    // ct_w x ct_h/2 chroma rect, an 8x16 half to
                    // ct_w/2 x ct_h).
                    let (pred_y, pred_u, pred_v) =
                        if let Some((shape, mode_a, mode_b, mv0_a, mv1_a, mv0_b, mv1_b)) =
                            partition_choice
                        {
                            let mut py = [0i32; 256];
                            match shape {
                                PartitionShape::P16x8 => {
                                    let p0 = build_b_partition_pred_luma_16x8(
                                        mode_a, ref_l0, ref_l1, mb_x, mb_y, 0, mv0_a, mv1_a,
                                    );
                                    let p1 = build_b_partition_pred_luma_16x8(
                                        mode_b, ref_l0, ref_l1, mb_x, mb_y, 8, mv0_b, mv1_b,
                                    );
                                    for j in 0..8usize {
                                        for i in 0..16usize {
                                            py[j * 16 + i] = p0[j * 16 + i];
                                            py[(8 + j) * 16 + i] = p1[j * 16 + i];
                                        }
                                    }
                                }
                                PartitionShape::P8x16 => {
                                    let p0 = build_b_partition_pred_luma_8x16(
                                        mode_a, ref_l0, ref_l1, mb_x, mb_y, 0, mv0_a, mv1_a,
                                    );
                                    let p1 = build_b_partition_pred_luma_8x16(
                                        mode_b, ref_l0, ref_l1, mb_x, mb_y, 8, mv0_b, mv1_b,
                                    );
                                    for j in 0..16usize {
                                        for i in 0..8usize {
                                            py[j * 16 + i] = p0[j * 8 + i];
                                            py[j * 16 + 8 + i] = p1[j * 8 + i];
                                        }
                                    }
                                }
                            }
                            let mut pu = vec![0i32; tile];
                            let mut pv = vec![0i32; tile];
                            for (half, (mode, hmv0, hmv1)) in
                                [(mode_a, mv0_a, mv1_a), (mode_b, mv0_b, mv1_b)]
                                    .into_iter()
                                    .enumerate()
                            {
                                let (cx0, cy0, rw, rh) = match shape {
                                    PartitionShape::P16x8 => (
                                        mb_x * ct_w,
                                        mb_y * ct_h + half * (ct_h / 2),
                                        ct_w,
                                        ct_h / 2,
                                    ),
                                    PartitionShape::P8x16 => (
                                        mb_x * ct_w + half * (ct_w / 2),
                                        mb_y * ct_h,
                                        ct_w / 2,
                                        ct_h,
                                    ),
                                };
                                let ru = super::build_b_partition_chroma_rect_fmt(
                                    mode,
                                    ref_l0.recon_u,
                                    ref_l1.recon_u,
                                    chroma_w as u32,
                                    chroma_h as u32,
                                    cx0,
                                    cy0,
                                    rw,
                                    rh,
                                    hmv0,
                                    hmv1,
                                    cfg.chroma_format_idc,
                                );
                                let rv = super::build_b_partition_chroma_rect_fmt(
                                    mode,
                                    ref_l0.recon_v,
                                    ref_l1.recon_v,
                                    chroma_w as u32,
                                    chroma_h as u32,
                                    cx0,
                                    cy0,
                                    rw,
                                    rh,
                                    hmv0,
                                    hmv1,
                                    cfg.chroma_format_idc,
                                );
                                let ox = cx0 - mb_x * ct_w;
                                let oy = cy0 - mb_y * ct_h;
                                for j in 0..rh {
                                    for i in 0..rw {
                                        pu[(oy + j) * ct_w + ox + i] = ru[j * rw + i];
                                        pv[(oy + j) * ct_w + ox + i] = rv[j * rw + i];
                                    }
                                }
                            }
                            (py, pu, pv)
                        } else {
                            (pred_y, pred_u, pred_v)
                        };

                    // Luma residual (4x4, with the §8.6.4 8x8 alternative).
                    let fwd4 = super::forward_inter_luma(
                        frame.y, width, mb_x, mb_y, &pred_y, qp_y, &wq.w4,
                    );
                    let mut cbp_luma: u8 = 0;
                    for blk8 in 0..4usize {
                        if (0..4).any(|sub| fwd4.blk_has_nz[blk8 * 4 + sub]) {
                            cbp_luma |= 1u8 << blk8;
                        }
                    }
                    let mut transform_size_8x8 = false;
                    let mut fwd = fwd4;
                    let mut scan8_blocks = [[0i32; 64]; 4];
                    if cfg.transform_8x8 {
                        let fwd8 = forward_inter_luma_8x8(
                            frame.y, width, mb_x, mb_y, &pred_y, qp_y, &wq.w8, false,
                        );
                        let mut cbp_luma8: u8 = 0;
                        for blk8 in 0..4usize {
                            if fwd8.blk_has_nz[blk8 * 4] {
                                cbp_luma8 |= 1u8 << blk8;
                            }
                        }
                        let lambda = lambda_ssd(qp_y, false);
                        let j4 = inter_luma_transform_cost(
                            frame.y, width, mb_x, mb_y, &pred_y, &fwd, cbp_luma, lambda,
                        );
                        let j8 = inter_luma_transform_cost(
                            frame.y, width, mb_x, mb_y, &pred_y, &fwd8, cbp_luma8, lambda,
                        );
                        if j8 < j4 {
                            transform_size_8x8 = true;
                            cbp_luma = cbp_luma8;
                            for blk8 in 0..4usize {
                                for i4 in 0..4usize {
                                    for k in 0..16usize {
                                        scan8_blocks[blk8][4 * k + i4] =
                                            fwd8.levels_scan[blk8 * 4 + i4][k];
                                    }
                                }
                            }
                            fwd = fwd8;
                        }
                    }

                    // Chroma residual per format.
                    let mut cb_dc8 = [0i32; 8];
                    let mut cr_dc8 = [0i32; 8];
                    let mut cb_ac8 = [[0i32; 16]; 8];
                    let mut cr_ac8 = [[0i32; 16]; 8];
                    let mut cb_recon_res_422 = [0i32; 128];
                    let mut cr_recon_res_422 = [0i32; 128];
                    let mut cb444 = InterLumaForward::default();
                    let mut cr444 = InterLumaForward::default();
                    let mut cb444_scan8 = [[0i32; 64]; 4];
                    let mut cr444_scan8 = [[0i32; 64]; 4];
                    let mut cbp_chroma: u8 = 0;
                    if cfg.chroma_format_idc == 3 {
                        let pu: &[i32; 256] = pred_u[..256].try_into().expect("pred tile");
                        let pv: &[i32; 256] = pred_v[..256].try_into().expect("pred tile");
                        if transform_size_8x8 {
                            cb444 = forward_inter_luma_8x8(
                                frame.u, chroma_w, mb_x, mb_y, pu, qp_c, &wq.w8, false,
                            );
                            cr444 = forward_inter_luma_8x8(
                                frame.v, chroma_w, mb_x, mb_y, pv, qp_c, &wq.w8, false,
                            );
                            for blk8 in 0..4usize {
                                for i4 in 0..4usize {
                                    for k in 0..16usize {
                                        cb444_scan8[blk8][4 * k + i4] =
                                            cb444.levels_scan[blk8 * 4 + i4][k];
                                        cr444_scan8[blk8][4 * k + i4] =
                                            cr444.levels_scan[blk8 * 4 + i4][k];
                                    }
                                }
                            }
                        } else {
                            cb444 = super::forward_inter_luma(
                                frame.u, chroma_w, mb_x, mb_y, pu, qp_c, &wq.w4,
                            );
                            cr444 = super::forward_inter_luma(
                                frame.v, chroma_w, mb_x, mb_y, pv, qp_c, &wq.w4,
                            );
                        }
                        for blk8 in 0..4usize {
                            let cb_nz = (0..4).any(|sub| cb444.blk_has_nz[blk8 * 4 + sub]);
                            let cr_nz = (0..4).any(|sub| cr444.blk_has_nz[blk8 * 4 + sub]);
                            if cb_nz || cr_nz {
                                cbp_luma |= 1u8 << blk8;
                            }
                        }
                    } else if cfg.chroma_format_idc == 0 {
                        // Round-448 — 4:0:0: no chroma residual.
                    } else {
                        let pu: &[i32; 128] = pred_u[..128].try_into().expect("pred tile");
                        let pv: &[i32; 128] = pred_v[..128].try_into().expect("pred tile");
                        let (dcu, acu, ru) = super::encode_chroma_residual_422(
                            frame.u, chroma_w, mb_x, mb_y, pu, qp_c, &wq.w4,
                        );
                        let (dcv, acv, rv) = super::encode_chroma_residual_422(
                            frame.v, chroma_w, mb_x, mb_y, pv, qp_c, &wq.w4,
                        );
                        cb_dc8 = dcu;
                        cr_dc8 = dcv;
                        cb_ac8 = acu;
                        cr_ac8 = acv;
                        cb_recon_res_422 = ru;
                        cr_recon_res_422 = rv;
                        let any_dc_nz =
                            cb_dc8.iter().any(|&v| v != 0) || cr_dc8.iter().any(|&v| v != 0);
                        let any_ac_nz = cb_ac8.iter().any(|b| b.iter().any(|&v| v != 0))
                            || cr_ac8.iter().any(|b| b.iter().any(|&v| v != 0));
                        cbp_chroma = if any_ac_nz {
                            2
                        } else if any_dc_nz {
                            1
                        } else {
                            0
                        };
                    }
                    if cbp_luma == 0 {
                        transform_size_8x8 = false;
                    }

                    // ---- Emit ----
                    let nb = build_neighbour_ctx(&grid, mb_x, mb_y);

                    // Round-397 — B_Skip at 4:2:2 / 4:4:4 (§7.3.4
                    // mb_skip_flag = 1): direct winner with an all-zero
                    // residual. No further MB syntax; the decoder
                    // re-derives the motion via §8.4.1.2.2, applies the
                    // predictor, and moves on.
                    let is_b_skip = is_direct && cbp_luma == 0 && cbp_chroma == 0;
                    encode_mb_skip_flag(&mut cabac, &mut ctxs, SliceKind::B, &nb, is_b_skip);
                    if is_b_skip {
                        // §9.3.3.1.1.5 — skipped MBs reset
                        // prev_mb_qp_delta_nonzero (no qpd is emitted).
                        prev_mb_qp_delta_nonzero = false;
                        for j in 0..16usize {
                            for i in 0..16usize {
                                let py = mb_y * 16 + j;
                                let px = mb_x * 16 + i;
                                recon_y[py * width + px] = pred_y[j * 16 + i].clamp(0, 255) as u8;
                            }
                        }
                        for j in 0..ct_h {
                            for i in 0..ct_w {
                                let cy = mb_y * ct_h + j;
                                let cx = mb_x * ct_w + i;
                                recon_u[cy * chroma_w + cx] =
                                    pred_u[j * ct_w + i].clamp(0, 255) as u8;
                                recon_v[cy * chroma_w + cx] =
                                    pred_v[j * ct_w + i].clamp(0, 255) as u8;
                            }
                        }
                        let info = grid.at_mut(mb_x, mb_y);
                        info.available = true;
                        info.is_intra = false;
                        info.is_skip = true;
                        info.is_b_skip_or_direct = true;
                        info.cbp_luma = 0;
                        info.cbp_chroma = 0;
                        info.ref_idx_l0_8x8 = [direct.ref_idx_l0; 4];
                        info.mv_l0_8x8 = direct.mv_l0_per_8x8;
                        info.ref_idx_l1_8x8 = [direct.ref_idx_l1; 4];
                        info.mv_l1_8x8 = direct.mv_l1_per_8x8;
                        info.abs_mvd_l0_x = [0; 16];
                        info.abs_mvd_l0_y = [0; 16];
                        info.abs_mvd_l1_x = [0; 16];
                        info.abs_mvd_l1_y = [0; 16];

                        // §8.7.2.1 — the deblock walker's ref/MV
                        // identity must carry BOTH lists of the direct
                        // derivation, or an edge against a coded direct
                        // neighbour reads a phantom ref mismatch
                        // (bS 0 → 1) the decoder doesn't see.
                        let clamp_mv_t = |mv: Mv| {
                            (
                                mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                                mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            )
                        };
                        let l0_used = direct.ref_idx_l0 >= 0;
                        let l1_used = direct.ref_idx_l1 >= 0;
                        mb_dbl[mb_addr] = MbDeblockInfo {
                            is_intra: false,
                            qp_y,
                            luma_nonzero_4x4: 0,
                            chroma_nonzero_4x4: 0,
                            mv_l0: [if l0_used {
                                clamp_mv_t(direct.mv_l0())
                            } else {
                                (0, 0)
                            }; 16],
                            ref_idx_l0: [if l0_used { 0 } else { -1 }; 4],
                            ref_poc_l0: [if l0_used { 0 } else { i32::MIN }; 4],
                            mv_l1: [if l1_used {
                                clamp_mv_t(direct.mv_l1())
                            } else {
                                (0, 0)
                            }; 16],
                            ref_idx_l1: [if l1_used { 0 } else { -1 }; 4],
                            ref_poc_l1: [if l1_used { 1000 } else { i32::MIN }; 4],
                            ..Default::default()
                        };

                        let is_last = mb_x + 1 == width_mbs && mb_y + 1 == height_mbs;
                        encode_end_of_slice_flag(&mut cabac, is_last);
                        continue;
                    }

                    // mb_type — raw 0 (B_Direct_16x16) for a coded
                    // direct MB, the Table 7-14 partition row for a
                    // partition winner, else the explicit 16x16 row.
                    let mb_type_raw = if is_direct {
                        0
                    } else if let Some((shape, mode_a, mode_b, ..)) = partition_choice {
                        match shape {
                            PartitionShape::P16x8 => b_16x8_mb_type_raw(mode_a, mode_b),
                            PartitionShape::P8x16 => b_8x16_mb_type_raw(mode_a, mode_b),
                        }
                    } else {
                        eff_kind
                    };
                    encode_mb_type_b(&mut cabac, &mut ctxs, &nb, mb_type_raw);

                    // mvd_l0 / mvd_l1 (single ref → no ref_idx emit).
                    // B_Direct_16x16 carries no mvd — the decoder
                    // re-derives the motion itself. Partition shapes
                    // emit per-partition mvds below instead.
                    let mut inflight_abs_l0_x = [0u32; 16];
                    let mut inflight_abs_l0_y = [0u32; 16];
                    let mut inflight_abs_l1_x = [0u32; 16];
                    let mut inflight_abs_l1_y = [0u32; 16];
                    let (mvd_l0_x, mvd_l0_y) =
                        if !is_direct && partition_choice.is_none() && uses_l0 {
                            let mvd_x = eff_mv_l0.x - mvp_l0.x;
                            let mvd_y = eff_mv_l0.y - mvp_l0.y;
                            let sum_x = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                0,
                                MvdComponent::X,
                                0,
                                &inflight_abs_l0_x,
                            );
                            encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::X, sum_x, mvd_x);
                            let sum_y = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                0,
                                MvdComponent::Y,
                                0,
                                &inflight_abs_l0_y,
                            );
                            encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::Y, sum_y, mvd_y);
                            (mvd_x, mvd_y)
                        } else {
                            (0i32, 0i32)
                        };
                    let (mvd_l1_x, mvd_l1_y) =
                        if !is_direct && partition_choice.is_none() && uses_l1 {
                            let mvd_x = eff_mv_l1.x - mvp_l1.x;
                            let mvd_y = eff_mv_l1.y - mvp_l1.y;
                            let sum_x = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                1,
                                MvdComponent::X,
                                0,
                                &inflight_abs_l1_x,
                            );
                            encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::X, sum_x, mvd_x);
                            let sum_y = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                1,
                                MvdComponent::Y,
                                0,
                                &inflight_abs_l1_y,
                            );
                            encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::Y, sum_y, mvd_y);
                            (mvd_x, mvd_y)
                        } else {
                            (0i32, 0i32)
                        };

                    // Partition-mode per-partition mvds: §8.4.1.3 mvp
                    // via the shared partition helpers (with within-MB
                    // inflight state for partition 1), then §7.3.5.1
                    // field-order emit (mvd_l0[0..=1], mvd_l1[0..=1];
                    // single ref → no ref_idx fields).
                    let (part_mvd_l0_x, part_mvd_l0_y, part_mvd_l1_x, part_mvd_l1_y) =
                        if let Some((shape, mode_a, mode_b, mv0_a, mv1_a, mv0_b, mv1_b)) =
                            partition_choice
                        {
                            let mut mvd0_x = [0i32; 2];
                            let mut mvd0_y = [0i32; 2];
                            let mut mvd1_x = [0i32; 2];
                            let mut mvd1_y = [0i32; 2];
                            let inflight_avail0 = [false; 4];
                            let mv_inflight0 = [Mv::ZERO; 4];
                            let ref_inflight0 = [-1i32; 4];
                            let (mvp0_l0, mvp0_l1) = match shape {
                                PartitionShape::P16x8 => (
                                    cabac_mvp_for_b_16x8_partition(
                                        &grid,
                                        mb_x,
                                        mb_y,
                                        true,
                                        0,
                                        0,
                                        inflight_avail0,
                                        mv_inflight0,
                                        ref_inflight0,
                                    ),
                                    cabac_mvp_for_b_16x8_partition(
                                        &grid,
                                        mb_x,
                                        mb_y,
                                        true,
                                        0,
                                        1,
                                        inflight_avail0,
                                        mv_inflight0,
                                        ref_inflight0,
                                    ),
                                ),
                                PartitionShape::P8x16 => (
                                    cabac_mvp_for_b_8x16_partition(
                                        &grid,
                                        mb_x,
                                        mb_y,
                                        true,
                                        0,
                                        0,
                                        inflight_avail0,
                                        mv_inflight0,
                                        ref_inflight0,
                                    ),
                                    cabac_mvp_for_b_8x16_partition(
                                        &grid,
                                        mb_x,
                                        mb_y,
                                        true,
                                        0,
                                        1,
                                        inflight_avail0,
                                        mv_inflight0,
                                        ref_inflight0,
                                    ),
                                ),
                            };
                            if mode_a.uses_l0() {
                                mvd0_x[0] = mv0_a.x - mvp0_l0.x;
                                mvd0_y[0] = mv0_a.y - mvp0_l0.y;
                            }
                            if mode_a.uses_l1() {
                                mvd1_x[0] = mv1_a.x - mvp0_l1.x;
                                mvd1_y[0] = mv1_a.y - mvp0_l1.y;
                            }
                            let (
                                inflight_avail1,
                                mv_inflight1_l0,
                                mv_inflight1_l1,
                                ref_inflight1_l0,
                                ref_inflight1_l1,
                            ) = match shape {
                                PartitionShape::P16x8 => (
                                    [true, true, false, false],
                                    [mv0_a, mv0_a, Mv::ZERO, Mv::ZERO],
                                    [mv1_a, mv1_a, Mv::ZERO, Mv::ZERO],
                                    [
                                        if mode_a.uses_l0() { 0 } else { -1 },
                                        if mode_a.uses_l0() { 0 } else { -1 },
                                        -1,
                                        -1,
                                    ],
                                    [
                                        if mode_a.uses_l1() { 0 } else { -1 },
                                        if mode_a.uses_l1() { 0 } else { -1 },
                                        -1,
                                        -1,
                                    ],
                                ),
                                PartitionShape::P8x16 => (
                                    [true, false, true, false],
                                    [mv0_a, Mv::ZERO, mv0_a, Mv::ZERO],
                                    [mv1_a, Mv::ZERO, mv1_a, Mv::ZERO],
                                    [
                                        if mode_a.uses_l0() { 0 } else { -1 },
                                        -1,
                                        if mode_a.uses_l0() { 0 } else { -1 },
                                        -1,
                                    ],
                                    [
                                        if mode_a.uses_l1() { 0 } else { -1 },
                                        -1,
                                        if mode_a.uses_l1() { 0 } else { -1 },
                                        -1,
                                    ],
                                ),
                            };
                            let (mvp1_l0, mvp1_l1) = match shape {
                                PartitionShape::P16x8 => (
                                    cabac_mvp_for_b_16x8_partition(
                                        &grid,
                                        mb_x,
                                        mb_y,
                                        false,
                                        0,
                                        0,
                                        inflight_avail1,
                                        mv_inflight1_l0,
                                        ref_inflight1_l0,
                                    ),
                                    cabac_mvp_for_b_16x8_partition(
                                        &grid,
                                        mb_x,
                                        mb_y,
                                        false,
                                        0,
                                        1,
                                        inflight_avail1,
                                        mv_inflight1_l1,
                                        ref_inflight1_l1,
                                    ),
                                ),
                                PartitionShape::P8x16 => (
                                    cabac_mvp_for_b_8x16_partition(
                                        &grid,
                                        mb_x,
                                        mb_y,
                                        false,
                                        0,
                                        0,
                                        inflight_avail1,
                                        mv_inflight1_l0,
                                        ref_inflight1_l0,
                                    ),
                                    cabac_mvp_for_b_8x16_partition(
                                        &grid,
                                        mb_x,
                                        mb_y,
                                        false,
                                        0,
                                        1,
                                        inflight_avail1,
                                        mv_inflight1_l1,
                                        ref_inflight1_l1,
                                    ),
                                ),
                            };
                            if mode_b.uses_l0() {
                                mvd0_x[1] = mv0_b.x - mvp1_l0.x;
                                mvd0_y[1] = mv0_b.y - mvp1_l0.y;
                            }
                            if mode_b.uses_l1() {
                                mvd1_x[1] = mv1_b.x - mvp1_l1.x;
                                mvd1_y[1] = mv1_b.y - mvp1_l1.y;
                            }
                            (mvd0_x, mvd0_y, mvd1_x, mvd1_y)
                        } else {
                            ([0i32; 2], [0i32; 2], [0i32; 2], [0i32; 2])
                        };
                    if let Some((shape, mode_a, mode_b, ..)) = partition_choice {
                        let parts = [mode_a, mode_b];
                        let top_left_blk = match shape {
                            PartitionShape::P16x8 => [0u8, 8u8],
                            PartitionShape::P8x16 => [0u8, 4u8],
                        };
                        let part_4x4_ranges: [[u8; 8]; 2] = match shape {
                            PartitionShape::P16x8 => {
                                [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]]
                            }
                            PartitionShape::P8x16 => {
                                [[0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]]
                            }
                        };
                        for p in 0..2 {
                            if parts[p].uses_l0() {
                                let blk4 = top_left_blk[p];
                                let sum_x = cabac_enc_mvd_abs_sum(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    0,
                                    MvdComponent::X,
                                    blk4,
                                    &inflight_abs_l0_x,
                                );
                                let sum_y = cabac_enc_mvd_abs_sum(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    0,
                                    MvdComponent::Y,
                                    blk4,
                                    &inflight_abs_l0_y,
                                );
                                encode_mvd_lx(
                                    &mut cabac,
                                    &mut ctxs,
                                    MvdComponent::X,
                                    sum_x,
                                    part_mvd_l0_x[p],
                                );
                                encode_mvd_lx(
                                    &mut cabac,
                                    &mut ctxs,
                                    MvdComponent::Y,
                                    sum_y,
                                    part_mvd_l0_y[p],
                                );
                                let ax = part_mvd_l0_x[p].unsigned_abs();
                                let ay = part_mvd_l0_y[p].unsigned_abs();
                                for &b4 in &part_4x4_ranges[p] {
                                    inflight_abs_l0_x[b4 as usize] = ax;
                                    inflight_abs_l0_y[b4 as usize] = ay;
                                }
                            }
                        }
                        for p in 0..2 {
                            if parts[p].uses_l1() {
                                let blk4 = top_left_blk[p];
                                let sum_x = cabac_enc_mvd_abs_sum(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    1,
                                    MvdComponent::X,
                                    blk4,
                                    &inflight_abs_l1_x,
                                );
                                let sum_y = cabac_enc_mvd_abs_sum(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    1,
                                    MvdComponent::Y,
                                    blk4,
                                    &inflight_abs_l1_y,
                                );
                                encode_mvd_lx(
                                    &mut cabac,
                                    &mut ctxs,
                                    MvdComponent::X,
                                    sum_x,
                                    part_mvd_l1_x[p],
                                );
                                encode_mvd_lx(
                                    &mut cabac,
                                    &mut ctxs,
                                    MvdComponent::Y,
                                    sum_y,
                                    part_mvd_l1_y[p],
                                );
                                let ax = part_mvd_l1_x[p].unsigned_abs();
                                let ay = part_mvd_l1_y[p].unsigned_abs();
                                for &b4 in &part_4x4_ranges[p] {
                                    inflight_abs_l1_x[b4 as usize] = ax;
                                    inflight_abs_l1_y[b4 as usize] = ay;
                                }
                            }
                        }
                    }

                    encode_coded_block_pattern(
                        &mut cabac,
                        &mut ctxs,
                        &nb,
                        cfg.chroma_format_idc,
                        cbp_luma,
                        cbp_chroma,
                    );
                    if cfg.transform_8x8 && cbp_luma > 0 {
                        encode_transform_size_8x8_flag(
                            &mut cabac,
                            &mut ctxs,
                            &nb,
                            transform_size_8x8,
                        );
                    }
                    if cbp_luma > 0 || cbp_chroma > 0 {
                        encode_mb_qp_delta(&mut cabac, &mut ctxs, prev_mb_qp_delta_nonzero, 0);
                    }
                    prev_mb_qp_delta_nonzero = false;

                    // Mark the slot for in-MB neighbour reads.
                    {
                        let cur = grid.at_mut(mb_x, mb_y);
                        cur.is_intra = false;
                        cur.is_skip = false;
                        cur.cbp_luma = cbp_luma;
                        cur.cbp_chroma = cbp_chroma;
                    }
                    emit_inter_luma_residual_cabac(
                        &mut cabac,
                        &mut ctxs,
                        &mut grid,
                        mb_x,
                        mb_y,
                        cfg.chroma_format_idc,
                        transform_size_8x8,
                        cbp_luma,
                        &fwd.levels_scan,
                        &scan8_blocks,
                    );
                    emit_inter_chroma_residual_cabac(
                        &mut cabac,
                        &mut ctxs,
                        &mut grid,
                        mb_x,
                        mb_y,
                        cfg.chroma_format_idc,
                        transform_size_8x8,
                        cbp_luma,
                        cbp_chroma,
                        &cb_dc8,
                        &cr_dc8,
                        &cb_ac8,
                        &cr_ac8,
                        &cb444,
                        &cr444,
                        &cb444_scan8,
                        &cr444_scan8,
                    );

                    // ---- Recon ----
                    for blk8 in 0..4usize {
                        let send = (cbp_luma >> blk8) & 1 == 1;
                        for sub in 0..4usize {
                            let blkz = blk8 * 4 + sub;
                            let (bx, by) = LUMA_4X4_BLK[blkz];
                            for j in 0..4usize {
                                for i in 0..4usize {
                                    let pv = pred_y[(by * 4 + j) * 16 + bx * 4 + i];
                                    let r = if send {
                                        fwd.recon_residual[blkz][j * 4 + i]
                                    } else {
                                        0
                                    };
                                    let py = mb_y * 16 + by * 4 + j;
                                    let px = mb_x * 16 + bx * 4 + i;
                                    recon_y[py * width + px] = (pv + r).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }
                    if cfg.chroma_format_idc == 3 {
                        for (cfwd, cpred, recon) in [
                            (&cb444, &pred_u, &mut recon_u),
                            (&cr444, &pred_v, &mut recon_v),
                        ] {
                            for blk8 in 0..4usize {
                                let send = (cbp_luma >> blk8) & 1 == 1;
                                for sub in 0..4usize {
                                    let blkz = blk8 * 4 + sub;
                                    let (bx, by) = LUMA_4X4_BLK[blkz];
                                    for j in 0..4usize {
                                        for i in 0..4usize {
                                            let pv = cpred[(by * 4 + j) * 16 + bx * 4 + i];
                                            let r = if send {
                                                cfwd.recon_residual[blkz][j * 4 + i]
                                            } else {
                                                0
                                            };
                                            let cy = mb_y * 16 + by * 4 + j;
                                            let cx = mb_x * 16 + bx * 4 + i;
                                            recon[cy * chroma_w + cx] =
                                                (pv + r).clamp(0, 255) as u8;
                                        }
                                    }
                                }
                            }
                        }
                    } else if cfg.chroma_format_idc != 0 {
                        // 4:2:2 — cbp_chroma == 1 has all-zero AC, so the
                        // full recon residual is already DC-only.
                        for j in 0..16usize {
                            for i in 0..8usize {
                                let cy = mb_y * 16 + j;
                                let cx = mb_x * 8 + i;
                                let (ru, rv) = if cbp_chroma > 0 {
                                    (cb_recon_res_422[j * 8 + i], cr_recon_res_422[j * 8 + i])
                                } else {
                                    (0, 0)
                                };
                                recon_u[cy * chroma_w + cx] =
                                    (pred_u[j * 8 + i] + ru).clamp(0, 255) as u8;
                                recon_v[cy * chroma_w + cx] =
                                    (pred_v[j * 8 + i] + rv).clamp(0, 255) as u8;
                            }
                        }
                    }

                    // ---- Grid + deblock info ----
                    let info = grid.at_mut(mb_x, mb_y);
                    info.available = true;
                    info.is_intra = false;
                    info.is_skip = false;
                    info.is_b_skip_or_direct = is_direct;
                    info.cbp_luma = cbp_luma;
                    info.cbp_chroma = cbp_chroma;
                    info.transform_size_8x8 = transform_size_8x8;
                    if let Some((shape, mode_a, mode_b, mv0_a, mv1_a, mv0_b, mv1_b)) =
                        partition_choice
                    {
                        // Per-partition per-8x8 MV / ref / |mvd| layout.
                        // 16x8: 8x8 #0/#1 = top, #2/#3 = bottom.
                        // 8x16: 8x8 #0/#2 = left, #1/#3 = right.
                        let (cell_a_idx, cell_b_idx): ([usize; 2], [usize; 2]) = match shape {
                            PartitionShape::P16x8 => ([0, 1], [2, 3]),
                            PartitionShape::P8x16 => ([0, 2], [1, 3]),
                        };
                        let mut ref_l0 = [-1i32; 4];
                        let mut ref_l1 = [-1i32; 4];
                        let mut mv_l0_arr = [Mv::ZERO; 4];
                        let mut mv_l1_arr = [Mv::ZERO; 4];
                        for &i in &cell_a_idx {
                            if mode_a.uses_l0() {
                                ref_l0[i] = 0;
                                mv_l0_arr[i] = mv0_a;
                            }
                            if mode_a.uses_l1() {
                                ref_l1[i] = 0;
                                mv_l1_arr[i] = mv1_a;
                            }
                        }
                        for &i in &cell_b_idx {
                            if mode_b.uses_l0() {
                                ref_l0[i] = 0;
                                mv_l0_arr[i] = mv0_b;
                            }
                            if mode_b.uses_l1() {
                                ref_l1[i] = 0;
                                mv_l1_arr[i] = mv1_b;
                            }
                        }
                        info.ref_idx_l0_8x8 = ref_l0;
                        info.mv_l0_8x8 = mv_l0_arr;
                        info.ref_idx_l1_8x8 = ref_l1;
                        info.mv_l1_8x8 = mv_l1_arr;
                        // |mvd| arrays — per-4x4 fan-out of the two
                        // partitions' mvds (raster Z-order layout).
                        let mut abs_mvd_l0_x = [0u32; 16];
                        let mut abs_mvd_l0_y = [0u32; 16];
                        let mut abs_mvd_l1_x = [0u32; 16];
                        let mut abs_mvd_l1_y = [0u32; 16];
                        for blkz in 0..16usize {
                            let (bx, by) = LUMA_4X4_BLK[blkz];
                            let cell = (by / 2) * 2 + (bx / 2);
                            let pidx = if cell_a_idx.contains(&cell) { 0 } else { 1 };
                            abs_mvd_l0_x[blkz] = part_mvd_l0_x[pidx].unsigned_abs();
                            abs_mvd_l0_y[blkz] = part_mvd_l0_y[pidx].unsigned_abs();
                            abs_mvd_l1_x[blkz] = part_mvd_l1_x[pidx].unsigned_abs();
                            abs_mvd_l1_y[blkz] = part_mvd_l1_y[pidx].unsigned_abs();
                        }
                        info.abs_mvd_l0_x = abs_mvd_l0_x;
                        info.abs_mvd_l0_y = abs_mvd_l0_y;
                        info.abs_mvd_l1_x = abs_mvd_l1_x;
                        info.abs_mvd_l1_y = abs_mvd_l1_y;
                    } else {
                        info.abs_mvd_l0_x = [mvd_l0_x.unsigned_abs(); 16];
                        info.abs_mvd_l0_y = [mvd_l0_y.unsigned_abs(); 16];
                        info.abs_mvd_l1_x = [mvd_l1_x.unsigned_abs(); 16];
                        info.abs_mvd_l1_y = [mvd_l1_y.unsigned_abs(); 16];
                        info.ref_idx_l0_8x8 = [if uses_l0 { 0 } else { -1 }; 4];
                        info.mv_l0_8x8 = [if uses_l0 { eff_mv_l0 } else { Mv::ZERO }; 4];
                        info.ref_idx_l1_8x8 = [if uses_l1 { 0 } else { -1 }; 4];
                        info.mv_l1_8x8 = [if uses_l1 { eff_mv_l1 } else { Mv::ZERO }; 4];
                    }
                    if transform_size_8x8 {
                        i8x8_mb_count += 1;
                    }

                    let clamp_mv = |mv: Mv| {
                        (
                            mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        )
                    };
                    let chroma_nonzero_4x4: u16 = if cfg.chroma_format_idc == 2 {
                        let mut mask = 0u16;
                        if cbp_chroma == 2 {
                            for k in 0..8usize {
                                if cb_ac8[k].iter().any(|&v| v != 0) {
                                    mask |= 1u16 << k;
                                }
                                if cr_ac8[k].iter().any(|&v| v != 0) {
                                    mask |= 1u16 << (8 + k);
                                }
                            }
                        }
                        mask
                    } else {
                        0 // deblock disabled at 4:4:4.
                    };
                    let blk_nz: [bool; 16] = fwd.blk_has_nz;
                    // §8.7 deblock — per-4x4 MV + per-8x8 ref/POC
                    // arrays. Partition shapes carry per-half values so
                    // the bS derivation mirrors the decoder's.
                    let dbl_lists = |is_l0: bool| -> ([(i16, i16); 16], [i8; 4], [i32; 4]) {
                        let poc_used = if is_l0 { 0 } else { 1000 };
                        if let Some((shape, mode_a, mode_b, mv0_a, mv1_a, mv0_b, mv1_b)) =
                            partition_choice
                        {
                            let (used_a, used_b, mv_a, mv_b) = if is_l0 {
                                (mode_a.uses_l0(), mode_b.uses_l0(), mv0_a, mv0_b)
                            } else {
                                (mode_a.uses_l1(), mode_b.uses_l1(), mv1_a, mv1_b)
                            };
                            let (cell_a_idx, _cell_b_idx): ([usize; 2], [usize; 2]) = match shape {
                                PartitionShape::P16x8 => ([0, 1], [2, 3]),
                                PartitionShape::P8x16 => ([0, 2], [1, 3]),
                            };
                            let mut mvs = [(0i16, 0i16); 16];
                            let mut refs = [-1i8; 4];
                            let mut pocs = [i32::MIN; 4];
                            for blkz in 0..16usize {
                                let (bx, by) = LUMA_4X4_BLK[blkz];
                                let cell = (by / 2) * 2 + (bx / 2);
                                let in_a = cell_a_idx.contains(&cell);
                                let (used, mv) = if in_a { (used_a, mv_a) } else { (used_b, mv_b) };
                                if used {
                                    mvs[blkz] = clamp_mv(mv);
                                }
                            }
                            for q in 0..4usize {
                                let in_a = cell_a_idx.contains(&q);
                                let used = if in_a { used_a } else { used_b };
                                if used {
                                    refs[q] = 0;
                                    pocs[q] = poc_used;
                                }
                            }
                            (mvs, refs, pocs)
                        } else {
                            let (used, mv) = if is_l0 {
                                (uses_l0, eff_mv_l0)
                            } else {
                                (uses_l1, eff_mv_l1)
                            };
                            (
                                [if used { clamp_mv(mv) } else { (0, 0) }; 16],
                                [if used { 0 } else { -1 }; 4],
                                [if used { poc_used } else { i32::MIN }; 4],
                            )
                        }
                    };
                    let (dbl_mv_l0, dbl_ref_l0, dbl_poc_l0) = dbl_lists(true);
                    let (dbl_mv_l1, dbl_ref_l1, dbl_poc_l1) = dbl_lists(false);
                    mb_dbl[mb_addr] = MbDeblockInfo {
                        is_intra: false,
                        qp_y,
                        luma_nonzero_4x4: luma_nz_mask_from_blocks(&blk_nz),
                        chroma_nonzero_4x4,
                        mv_l0: dbl_mv_l0,
                        ref_idx_l0: dbl_ref_l0,
                        ref_poc_l0: dbl_poc_l0,
                        mv_l1: dbl_mv_l1,
                        ref_idx_l1: dbl_ref_l1,
                        ref_poc_l1: dbl_poc_l1,
                        transform_size_8x8_flag: transform_size_8x8,
                        ..Default::default()
                    };

                    let is_last = mb_x + 1 == width_mbs && mb_y + 1 == height_mbs;
                    encode_end_of_slice_flag(&mut cabac, is_last);
                    continue;
                }

                // Build the three explicit-inter predictor candidates at
                // the per-list ME-chosen MVs.
                let pred_y_l0 = build_inter_pred_luma_local(
                    ref_l0.recon_y,
                    ref_l0.width,
                    ref_l0.height,
                    mb_x,
                    mb_y,
                    mv_l0,
                );
                let pred_u_l0 = build_inter_pred_chroma_local(
                    ref_l0.recon_u,
                    chroma_w as u32,
                    chroma_h as u32,
                    mb_x,
                    mb_y,
                    mv_l0,
                );
                let pred_v_l0 = build_inter_pred_chroma_local(
                    ref_l0.recon_v,
                    chroma_w as u32,
                    chroma_h as u32,
                    mb_x,
                    mb_y,
                    mv_l0,
                );
                let pred_y_l1 = build_inter_pred_luma_local(
                    ref_l1.recon_y,
                    ref_l1.width,
                    ref_l1.height,
                    mb_x,
                    mb_y,
                    mv_l1,
                );
                let pred_u_l1 = build_inter_pred_chroma_local(
                    ref_l1.recon_u,
                    chroma_w as u32,
                    chroma_h as u32,
                    mb_x,
                    mb_y,
                    mv_l1,
                );
                let pred_v_l1 = build_inter_pred_chroma_local(
                    ref_l1.recon_v,
                    chroma_w as u32,
                    chroma_h as u32,
                    mb_x,
                    mb_y,
                    mv_l1,
                );
                // §8.4.2.3.1 default-merge bipred = ((L0 + L1 + 1) >> 1)
                // followed by Clip1Y. The two operands are already
                // Clip1Y-ed by the per-list interpolation, so we only
                // need the average + clip.
                let mut pred_y_bi = [0i32; 256];
                for i in 0..256 {
                    pred_y_bi[i] = ((pred_y_l0[i] + pred_y_l1[i] + 1) >> 1).clamp(0, 255);
                }
                let mut pred_u_bi = [0i32; 64];
                let mut pred_v_bi = [0i32; 64];
                for i in 0..64 {
                    pred_u_bi[i] = ((pred_u_l0[i] + pred_u_l1[i] + 1) >> 1).clamp(0, 255);
                    pred_v_bi[i] = ((pred_v_l0[i] + pred_v_l1[i] + 1) >> 1).clamp(0, 255);
                }

                // Round-32 — §8.4.1.2.2 spatial-direct derivation.
                // Build the direct predictor when the derivation produces
                // a uniform per-MB MV across all 4 8x8 partitions
                // (round-32 only emits B_Direct_16x16 / B_Skip in that
                // case; per-8x8 / mixed B_8x8+all-Direct under CABAC is
                // out of scope for this round). When at least one list
                // is used, build the direct predictor and SAD it.
                let direct = cabac_b_spatial_direct_derive(
                    &grid,
                    ref_l1.partition_mvs,
                    width_mbs,
                    mb_x,
                    mb_y,
                );
                let direct_uniform = direct.is_uniform();
                let direct_pred_kind: Option<u32> =
                    match (direct.ref_idx_l0 >= 0, direct.ref_idx_l1 >= 0) {
                        (true, true) => Some(3),  // Bi
                        (true, false) => Some(1), // L0
                        (false, true) => Some(2), // L1
                        (false, false) => None,
                    };
                let (direct_competitive, direct_pred_y, direct_pred_u, direct_pred_v) =
                    match (direct_uniform, direct_pred_kind) {
                        (true, Some(dpk)) => {
                            let dy = match dpk {
                                1 => build_inter_pred_luma_local(
                                    ref_l0.recon_y,
                                    ref_l0.width,
                                    ref_l0.height,
                                    mb_x,
                                    mb_y,
                                    direct.mv_l0(),
                                ),
                                2 => build_inter_pred_luma_local(
                                    ref_l1.recon_y,
                                    ref_l1.width,
                                    ref_l1.height,
                                    mb_x,
                                    mb_y,
                                    direct.mv_l1(),
                                ),
                                _ => {
                                    let l0 = build_inter_pred_luma_local(
                                        ref_l0.recon_y,
                                        ref_l0.width,
                                        ref_l0.height,
                                        mb_x,
                                        mb_y,
                                        direct.mv_l0(),
                                    );
                                    let l1 = build_inter_pred_luma_local(
                                        ref_l1.recon_y,
                                        ref_l1.width,
                                        ref_l1.height,
                                        mb_x,
                                        mb_y,
                                        direct.mv_l1(),
                                    );
                                    let mut bi = [0i32; 256];
                                    for i in 0..256 {
                                        bi[i] = ((l0[i] + l1[i] + 1) >> 1).clamp(0, 255);
                                    }
                                    bi
                                }
                            };
                            let du = match dpk {
                                1 => build_inter_pred_chroma_local(
                                    ref_l0.recon_u,
                                    chroma_w as u32,
                                    chroma_h as u32,
                                    mb_x,
                                    mb_y,
                                    direct.mv_l0(),
                                ),
                                2 => build_inter_pred_chroma_local(
                                    ref_l1.recon_u,
                                    chroma_w as u32,
                                    chroma_h as u32,
                                    mb_x,
                                    mb_y,
                                    direct.mv_l1(),
                                ),
                                _ => {
                                    let l0 = build_inter_pred_chroma_local(
                                        ref_l0.recon_u,
                                        chroma_w as u32,
                                        chroma_h as u32,
                                        mb_x,
                                        mb_y,
                                        direct.mv_l0(),
                                    );
                                    let l1 = build_inter_pred_chroma_local(
                                        ref_l1.recon_u,
                                        chroma_w as u32,
                                        chroma_h as u32,
                                        mb_x,
                                        mb_y,
                                        direct.mv_l1(),
                                    );
                                    let mut bi = [0i32; 64];
                                    for i in 0..64 {
                                        bi[i] = ((l0[i] + l1[i] + 1) >> 1).clamp(0, 255);
                                    }
                                    bi
                                }
                            };
                            let dv = match dpk {
                                1 => build_inter_pred_chroma_local(
                                    ref_l0.recon_v,
                                    chroma_w as u32,
                                    chroma_h as u32,
                                    mb_x,
                                    mb_y,
                                    direct.mv_l0(),
                                ),
                                2 => build_inter_pred_chroma_local(
                                    ref_l1.recon_v,
                                    chroma_w as u32,
                                    chroma_h as u32,
                                    mb_x,
                                    mb_y,
                                    direct.mv_l1(),
                                ),
                                _ => {
                                    let l0 = build_inter_pred_chroma_local(
                                        ref_l0.recon_v,
                                        chroma_w as u32,
                                        chroma_h as u32,
                                        mb_x,
                                        mb_y,
                                        direct.mv_l0(),
                                    );
                                    let l1 = build_inter_pred_chroma_local(
                                        ref_l1.recon_v,
                                        chroma_w as u32,
                                        chroma_h as u32,
                                        mb_x,
                                        mb_y,
                                        direct.mv_l1(),
                                    );
                                    let mut bi = [0i32; 64];
                                    for i in 0..64 {
                                        bi[i] = ((l0[i] + l1[i] + 1) >> 1).clamp(0, 255);
                                    }
                                    bi
                                }
                            };
                            (true, dy, du, dv)
                        }
                        _ => (false, [0i32; 256], [0i32; 64], [0i32; 64]),
                    };

                // Round-475 — `B_8x8` with all four sub_mb_type =
                // `B_Direct_8x8`. This honours the per-8x8 MVs from the
                // §8.4.1.2.2 step-7 colZeroFlag override (which can drive
                // individual quadrants' MVs to (0,0) while leaving others
                // on the median MVpred). Predictor is stitched per-8x8.
                //
                // Only worth competing when the MB-level direct kind
                // is well-defined AND the per-8x8 MVs disagree (else the
                // simpler B_Direct_16x16 wins on syntax cost).
                let (
                    direct_8x8_competitive,
                    direct_8x8_pred_y,
                    direct_8x8_pred_u,
                    direct_8x8_pred_v,
                ) = if direct_pred_kind.is_some() && !direct_uniform {
                    let mut py = [0i32; 256];
                    let mut pu = [0i32; 64];
                    let mut pv = [0i32; 64];
                    for q in 0..4usize {
                        let sub_x = q % 2;
                        let sub_y = q / 2;
                        let mv0 = direct.mv_l0_per_8x8[q];
                        let mv1 = direct.mv_l1_per_8x8[q];
                        let l0_used = direct.ref_idx_l0 >= 0;
                        let l1_used = direct.ref_idx_l1 >= 0;
                        let l0_y = if l0_used {
                            Some(build_inter_pred_luma_8x8(
                                ref_l0.recon_y,
                                ref_l0.width,
                                ref_l0.height,
                                mb_x,
                                mb_y,
                                sub_x,
                                sub_y,
                                mv0,
                            ))
                        } else {
                            None
                        };
                        let l1_y = if l1_used {
                            Some(build_inter_pred_luma_8x8(
                                ref_l1.recon_y,
                                ref_l1.width,
                                ref_l1.height,
                                mb_x,
                                mb_y,
                                sub_x,
                                sub_y,
                                mv1,
                            ))
                        } else {
                            None
                        };
                        let q_y: [i32; 64] = match (l0_used, l1_used) {
                            (true, true) => {
                                let l0 = l0_y.unwrap();
                                let l1 = l1_y.unwrap();
                                let mut out = [0i32; 64];
                                for i in 0..64 {
                                    out[i] = ((l0[i] + l1[i] + 1) >> 1).clamp(0, 255);
                                }
                                out
                            }
                            (true, false) => l0_y.unwrap(),
                            (false, true) => l1_y.unwrap(),
                            (false, false) => [0i32; 64],
                        };
                        for j in 0..8usize {
                            for i in 0..8usize {
                                py[(sub_y * 8 + j) * 16 + sub_x * 8 + i] = q_y[j * 8 + i];
                            }
                        }
                        // Chroma 4x4 quadrant per list.
                        let l0_cb = if l0_used {
                            Some(build_inter_pred_chroma_4x4(
                                ref_l0.recon_u,
                                chroma_w as u32,
                                chroma_h as u32,
                                mb_x,
                                mb_y,
                                sub_x,
                                sub_y,
                                mv0,
                            ))
                        } else {
                            None
                        };
                        let l1_cb = if l1_used {
                            Some(build_inter_pred_chroma_4x4(
                                ref_l1.recon_u,
                                chroma_w as u32,
                                chroma_h as u32,
                                mb_x,
                                mb_y,
                                sub_x,
                                sub_y,
                                mv1,
                            ))
                        } else {
                            None
                        };
                        let q_cb: [i32; 16] = match (l0_used, l1_used) {
                            (true, true) => {
                                let l0 = l0_cb.unwrap();
                                let l1 = l1_cb.unwrap();
                                let mut out = [0i32; 16];
                                for i in 0..16 {
                                    out[i] = ((l0[i] + l1[i] + 1) >> 1).clamp(0, 255);
                                }
                                out
                            }
                            (true, false) => l0_cb.unwrap(),
                            (false, true) => l1_cb.unwrap(),
                            (false, false) => [0i32; 16],
                        };
                        let l0_cr = if l0_used {
                            Some(build_inter_pred_chroma_4x4(
                                ref_l0.recon_v,
                                chroma_w as u32,
                                chroma_h as u32,
                                mb_x,
                                mb_y,
                                sub_x,
                                sub_y,
                                mv0,
                            ))
                        } else {
                            None
                        };
                        let l1_cr = if l1_used {
                            Some(build_inter_pred_chroma_4x4(
                                ref_l1.recon_v,
                                chroma_w as u32,
                                chroma_h as u32,
                                mb_x,
                                mb_y,
                                sub_x,
                                sub_y,
                                mv1,
                            ))
                        } else {
                            None
                        };
                        let q_cr: [i32; 16] = match (l0_used, l1_used) {
                            (true, true) => {
                                let l0 = l0_cr.unwrap();
                                let l1 = l1_cr.unwrap();
                                let mut out = [0i32; 16];
                                for i in 0..16 {
                                    out[i] = ((l0[i] + l1[i] + 1) >> 1).clamp(0, 255);
                                }
                                out
                            }
                            (true, false) => l0_cr.unwrap(),
                            (false, true) => l1_cr.unwrap(),
                            (false, false) => [0i32; 16],
                        };
                        for j in 0..4usize {
                            for i in 0..4usize {
                                pu[(sub_y * 4 + j) * 8 + sub_x * 4 + i] = q_cb[j * 4 + i];
                                pv[(sub_y * 4 + j) * 8 + sub_x * 4 + i] = q_cr[j * 4 + i];
                            }
                        }
                    }
                    (true, py, pu, pv)
                } else {
                    (false, [0i32; 256], [0i32; 64], [0i32; 64])
                };

                // SAD against source (luma only — chroma trail-along).
                let sad = |pred: &[i32; 256]| -> u64 {
                    let mut s: u64 = 0;
                    for j in 0..16usize {
                        for i in 0..16usize {
                            let v = frame.y[(mb_y * 16 + j) * width + (mb_x * 16 + i)] as i32;
                            s += (v - pred[j * 16 + i]).unsigned_abs() as u64;
                        }
                    }
                    s
                };
                let sad_l0 = sad(&pred_y_l0);
                let sad_l1 = sad(&pred_y_l1);
                let sad_bi = sad(&pred_y_bi);
                let sad_direct = if direct_competitive {
                    sad(&direct_pred_y)
                } else {
                    u64::MAX
                };
                let sad_direct_8x8 = if direct_8x8_competitive {
                    sad(&direct_8x8_pred_y)
                } else {
                    u64::MAX
                };

                // Lagrangian rate bias for direct mode. Direct emits
                // ~1 bit (mb_type=0), explicit-inter rows emit ~12-20
                // bits (mvds + mb_type). Bias the comparison so direct
                // wins on near-tie SADs. λ scales coarsely with QP.
                let lambda = (qp_y / 6).clamp(0, 8) as u64;
                let direct_bias_sad: u64 = (lambda + 1) * 16;

                // Round-475 — also consider direct_8x8 (B_8x8 + 4×
                // B_Direct_8x8). It carries ~5 bits of mb_type/sub_mb_type
                // overhead compared to ~1 bit for B_Direct_16x16, so we
                // bias it modestly.
                let direct_8x8_bias_sad: u64 = (lambda + 1) * 4;
                let prefer_direct_8x8 = direct_8x8_competitive
                    && sad_direct_8x8.saturating_add(direct_8x8_bias_sad) < sad_direct
                    && sad_direct_8x8 <= sad_l0
                    && sad_direct_8x8 <= sad_l1
                    && sad_direct_8x8 <= sad_bi;

                // Pick best — prefer direct when its SAD plus bias still
                // beats the explicit candidates' SAD; otherwise pick the
                // best explicit row by raw SAD.
                let prefer_direct = !prefer_direct_8x8
                    && direct_competitive
                    && sad_direct <= sad_l0.saturating_add(direct_bias_sad)
                    && sad_direct <= sad_l1.saturating_add(direct_bias_sad)
                    && sad_direct <= sad_bi.saturating_add(direct_bias_sad);
                // chosen_mb_type: 0 = B_Direct_16x16, 1 = B_L0, 2 = B_L1,
                // 3 = B_Bi. (22 = B_8x8 carried separately by
                // `is_direct_per_8x8` flag.)
                let (chosen_mb_type, pred_y_16, pred_u_16, pred_v_16) = if prefer_direct_8x8 {
                    // Use B_8x8 all-Direct predictor; chosen_mb_type=22
                    // is the marker emitted later, but for the SAD path
                    // we still use the per-8x8 predictor as the base.
                    (
                        22u32,
                        direct_8x8_pred_y,
                        direct_8x8_pred_u,
                        direct_8x8_pred_v,
                    )
                } else if prefer_direct {
                    (0u32, direct_pred_y, direct_pred_u, direct_pred_v)
                } else if sad_l0 <= sad_l1 && sad_l0 <= sad_bi {
                    (1u32, pred_y_l0, pred_u_l0, pred_v_l0) // B_L0_16x16
                } else if sad_l1 <= sad_bi {
                    (2u32, pred_y_l1, pred_u_l1, pred_v_l1) // B_L1_16x16
                } else {
                    (3u32, pred_y_bi, pred_u_bi, pred_v_bi) // B_Bi_16x16
                };
                let mut is_direct = chosen_mb_type == 0;
                let mut is_direct_per_8x8 = chosen_mb_type == 22;

                // -------------------------------------------------------
                // Round-475 — B 16x8 / 8x16 partition decision.
                //
                // Run a qpel ME per 8x8 cell × per list (4 cells × 2
                // lists), use those plus the 16x16 ME pick as candidates
                // for each partition's per-list MV, and pick the best
                // (mode, mv_l0, mv_l1) per partition with §6.4 SAD.
                //
                // If a partition shape's combined SAD beats the best
                // 16x16 candidate by more than the Lagrangian bias,
                // override to that partition mode (mb_type ∈ 4..21 per
                // Table 7-14). Direct / B_Skip stays exclusive — its bin
                // cost is ~1 bit so we don't override it with partitions.
                // -------------------------------------------------------
                let best_16x16_sad = match chosen_mb_type {
                    0 => sad_direct,
                    1 => sad_l0,
                    2 => sad_l1,
                    3 => sad_bi,
                    // B_8x8 with four B_Direct_8x8 sub-macroblocks.
                    _ => sad_direct_8x8,
                };
                // Per-cell qpel ME on each list (4 cells × 2 lists).
                let mut me_l0_cells = [Mv::ZERO; 4];
                let mut me_l1_cells = [Mv::ZERO; 4];
                for cell in 0..4usize {
                    let sub_x = cell % 2;
                    let sub_y = cell / 2;
                    let r0 = search_quarter_pel_8x8(
                        frame.y,
                        width,
                        cfg.width,
                        cfg.height,
                        ref_l0.recon_y,
                        ref_l0.width as usize,
                        ref_l0.width,
                        ref_l0.height,
                        mb_x,
                        mb_y,
                        sub_x,
                        sub_y,
                        4,
                        4,
                    );
                    let r1 = search_quarter_pel_8x8(
                        frame.y,
                        width,
                        cfg.width,
                        cfg.height,
                        ref_l1.recon_y,
                        ref_l1.width as usize,
                        ref_l1.width,
                        ref_l1.height,
                        mb_x,
                        mb_y,
                        sub_x,
                        sub_y,
                        4,
                        4,
                    );
                    me_l0_cells[cell] = Mv::new(r0.mv_x, r0.mv_y);
                    me_l1_cells[cell] = Mv::new(r1.mv_x, r1.mv_y);
                }
                // 16x8: top covers cells 0/1; bottom covers 2/3.
                let cand_top_l0 = [mv_l0, me_l0_cells[0], me_l0_cells[1]];
                let cand_top_l1 = [mv_l1, me_l1_cells[0], me_l1_cells[1]];
                let cand_bot_l0 = [mv_l0, me_l0_cells[2], me_l0_cells[3]];
                let cand_bot_l1 = [mv_l1, me_l1_cells[2], me_l1_cells[3]];
                let (top_mode, top_mv_l0, top_mv_l1, sad_top) =
                    best_partition_mode_b(&cand_top_l0, &cand_top_l1, |pred, mv0, mv1| {
                        partition_sad_b_16x8(
                            pred, frame.y, width, ref_l0, ref_l1, mb_x, mb_y, 0, mv0, mv1,
                        )
                    });
                let (bot_mode, bot_mv_l0, bot_mv_l1, sad_bot) =
                    best_partition_mode_b(&cand_bot_l0, &cand_bot_l1, |pred, mv0, mv1| {
                        partition_sad_b_16x8(
                            pred, frame.y, width, ref_l0, ref_l1, mb_x, mb_y, 8, mv0, mv1,
                        )
                    });
                let sad_16x8_total = (sad_top as u64).saturating_add(sad_bot as u64);
                // 8x16: left = cells 0/2; right = cells 1/3.
                let cand_left_l0 = [mv_l0, me_l0_cells[0], me_l0_cells[2]];
                let cand_left_l1 = [mv_l1, me_l1_cells[0], me_l1_cells[2]];
                let cand_right_l0 = [mv_l0, me_l0_cells[1], me_l0_cells[3]];
                let cand_right_l1 = [mv_l1, me_l1_cells[1], me_l1_cells[3]];
                let (left_mode, left_mv_l0, left_mv_l1, sad_left) =
                    best_partition_mode_b(&cand_left_l0, &cand_left_l1, |pred, mv0, mv1| {
                        partition_sad_b_8x16(
                            pred, frame.y, width, ref_l0, ref_l1, mb_x, mb_y, 0, mv0, mv1,
                        )
                    });
                let (right_mode, right_mv_l0, right_mv_l1, sad_right) =
                    best_partition_mode_b(&cand_right_l0, &cand_right_l1, |pred, mv0, mv1| {
                        partition_sad_b_8x16(
                            pred, frame.y, width, ref_l0, ref_l1, mb_x, mb_y, 8, mv0, mv1,
                        )
                    });
                let sad_8x16_total = (sad_left as u64).saturating_add(sad_right as u64);

                // Lagrangian rate penalty for partition modes vs 16x16.
                let part_bias_sad: u64 = (lambda + 1) * 8;
                let part_threshold = best_16x16_sad.saturating_sub(part_bias_sad);
                let (part_winner, part_winner_sad) = if sad_16x8_total <= sad_8x16_total {
                    (PartitionShape::P16x8, sad_16x8_total)
                } else {
                    (PartitionShape::P8x16, sad_8x16_total)
                };

                // Don't override Direct: it may collapse to B_Skip (no
                // bins). Partition override only beats explicit-inter
                // 16x16 candidates.
                let mut partition_choice: Option<(
                    PartitionShape,
                    BPartPred,
                    BPartPred,
                    Mv,
                    Mv,
                    Mv,
                    Mv,
                )> = None;
                if !is_direct && !is_direct_per_8x8 && part_winner_sad < part_threshold {
                    partition_choice = Some(match part_winner {
                        PartitionShape::P16x8 => (
                            PartitionShape::P16x8,
                            top_mode,
                            bot_mode,
                            top_mv_l0,
                            top_mv_l1,
                            bot_mv_l0,
                            bot_mv_l1,
                        ),
                        PartitionShape::P8x16 => (
                            PartitionShape::P8x16,
                            left_mode,
                            right_mode,
                            left_mv_l0,
                            left_mv_l1,
                            right_mv_l0,
                            right_mv_l1,
                        ),
                    });
                    is_direct = false;
                }

                // -------------------------------------------------------
                // Round-475 — per-cell mixed `B_8x8` decision.
                //
                // Per-cell pick from {Direct, L0, L1, Bi}. Each non-
                // Direct cell pays ~6-12 bits of MB syntax (sub_mb_type
                // + per-cell mvd_l0/_l1) — `pick_best_b8x8_cell` already
                // bakes that rate cost into its Lagrangian score. The
                // mixed mode is only worth emitting when at least one
                // cell picks non-Direct AND the total cell SAD beats the
                // best alternative by enough to amortise the +12-bit MB
                // header cost vs B_Direct_16x16 (or 0 vs B_8x8+all-
                // Direct). Mirror of the CAVLC `Mixed8x8` selector.
                // -------------------------------------------------------
                let mut mixed_choice: Option<(
                    [BSubMbCell; 4],
                    [Mv; 4], // per-cell mv L0
                    [Mv; 4], // per-cell mv L1
                )> = None;
                if direct_pred_kind.is_some() {
                    let mut mixed_cells = [BSubMbCell::Direct; 4];
                    let mut mixed_mv_l0 = [Mv::ZERO; 4];
                    let mut mixed_mv_l1 = [Mv::ZERO; 4];
                    let mut mixed_pred_per_cell = [[0i32; 64]; 4];
                    let mut mixed_total_sad: u32 = 0;
                    for cell in 0..4usize {
                        let sub_x = cell % 2;
                        let sub_y = cell / 2;
                        // Build per-cell Direct predictor directly from
                        // §8.4.1.2.2-derived MVs (don't slice from
                        // `direct_8x8_pred_y` — that's only populated
                        // when `!direct_uniform`).
                        let l0_used = direct.ref_idx_l0 >= 0;
                        let l1_used = direct.ref_idx_l1 >= 0;
                        let mv0d = direct.mv_l0_per_8x8[cell];
                        let mv1d = direct.mv_l1_per_8x8[cell];
                        let direct_cell_pred = match (l0_used, l1_used) {
                            (true, true) => {
                                let a = build_inter_pred_luma_8x8(
                                    ref_l0.recon_y,
                                    ref_l0.width,
                                    ref_l0.height,
                                    mb_x,
                                    mb_y,
                                    sub_x,
                                    sub_y,
                                    mv0d,
                                );
                                let b = build_inter_pred_luma_8x8(
                                    ref_l1.recon_y,
                                    ref_l1.width,
                                    ref_l1.height,
                                    mb_x,
                                    mb_y,
                                    sub_x,
                                    sub_y,
                                    mv1d,
                                );
                                let mut out = [0i32; 64];
                                for i in 0..64 {
                                    out[i] = ((a[i] + b[i] + 1) >> 1).clamp(0, 255);
                                }
                                out
                            }
                            (true, false) => build_inter_pred_luma_8x8(
                                ref_l0.recon_y,
                                ref_l0.width,
                                ref_l0.height,
                                mb_x,
                                mb_y,
                                sub_x,
                                sub_y,
                                mv0d,
                            ),
                            (false, true) => build_inter_pred_luma_8x8(
                                ref_l1.recon_y,
                                ref_l1.width,
                                ref_l1.height,
                                mb_x,
                                mb_y,
                                sub_x,
                                sub_y,
                                mv1d,
                            ),
                            (false, false) => [0i32; 64],
                        };
                        let (k, m0, m1, p, s) = pick_best_b8x8_cell(
                            frame.y,
                            width,
                            ref_l0,
                            ref_l1,
                            mb_x,
                            mb_y,
                            sub_x,
                            sub_y,
                            &direct_cell_pred,
                            me_l0_cells[cell],
                            me_l1_cells[cell],
                            qp_y,
                        );
                        mixed_cells[cell] = k;
                        mixed_mv_l0[cell] = m0;
                        mixed_mv_l1[cell] = m1;
                        mixed_pred_per_cell[cell] = p;
                        mixed_total_sad = mixed_total_sad.saturating_add(s);
                    }
                    let mixed_has_non_direct = mixed_cells.iter().any(|&c| c != BSubMbCell::Direct);
                    if mixed_has_non_direct {
                        // Compare mixed-total-SAD vs the best current
                        // candidate (after partition / direct decisions).
                        // Mixed costs +12 bits MB header vs B_Direct_16x16
                        // and 0 vs DirectPer8x8.
                        let mixed_mb_header_bias_sad: u64 = if is_direct_per_8x8 {
                            0
                        } else {
                            (lambda + 1) * 12
                        };
                        let mixed_tiebreak_bias: u64 = (lambda + 1) * 8;
                        let mixed_score = (mixed_total_sad as u64)
                            .saturating_add(mixed_mb_header_bias_sad)
                            .saturating_add(mixed_tiebreak_bias);
                        // Reference SAD from current best.
                        let current_best_sad: u64 = if partition_choice.is_some() {
                            part_winner_sad
                        } else {
                            best_16x16_sad
                        };
                        if mixed_score < current_best_sad {
                            // Build per-cell predictors (luma + chroma)
                            // and stitch them into the MB-level buffers.
                            // Done after the gating to avoid wasted work.
                            mixed_choice = Some((mixed_cells, mixed_mv_l0, mixed_mv_l1));
                            // Mixed wins; clear partition / direct flags.
                            partition_choice = None;
                            is_direct = false;
                            is_direct_per_8x8 = false;
                        }
                    }
                }

                // Build the working luma + chroma predictors. For
                // partition modes, build the composite from the two
                // per-partition predictors; for mixed B_8x8, stitch the
                // four cell predictors; otherwise use the 16x16
                // predictor selected above.
                let (pred_y, pred_u, pred_v) = if let Some((cells, mv0s, mv1s)) = mixed_choice {
                    let mut py = [0i32; 256];
                    let mut pu = [0i32; 64];
                    let mut pv = [0i32; 64];
                    let chroma_w_l0 = ref_l0.width / 2;
                    let chroma_h_l0 = ref_l0.height / 2;
                    let chroma_w_l1 = ref_l1.width / 2;
                    let chroma_h_l1 = ref_l1.height / 2;
                    for cell in 0..4usize {
                        let sub_x = cell % 2;
                        let sub_y = cell / 2;
                        // Luma 8x8.
                        let cell_y = match cells[cell] {
                            BSubMbCell::Direct => {
                                // Direct cell uses §8.4.1.2.2-derived
                                // per-8x8 MVs. Build per-cell predictor
                                // directly (we can't slice from
                                // `direct_8x8_pred_y` because that's
                                // only populated when `!direct_uniform`,
                                // and mixed mode is gated on
                                // `direct_pred_kind.is_some()` only).
                                let l0_used = direct.ref_idx_l0 >= 0;
                                let l1_used = direct.ref_idx_l1 >= 0;
                                let mv0 = direct.mv_l0_per_8x8[cell];
                                let mv1 = direct.mv_l1_per_8x8[cell];
                                match (l0_used, l1_used) {
                                    (true, true) => {
                                        let a = build_inter_pred_luma_8x8(
                                            ref_l0.recon_y,
                                            ref_l0.width,
                                            ref_l0.height,
                                            mb_x,
                                            mb_y,
                                            sub_x,
                                            sub_y,
                                            mv0,
                                        );
                                        let b = build_inter_pred_luma_8x8(
                                            ref_l1.recon_y,
                                            ref_l1.width,
                                            ref_l1.height,
                                            mb_x,
                                            mb_y,
                                            sub_x,
                                            sub_y,
                                            mv1,
                                        );
                                        let mut out = [0i32; 64];
                                        for i in 0..64 {
                                            out[i] = ((a[i] + b[i] + 1) >> 1).clamp(0, 255);
                                        }
                                        out
                                    }
                                    (true, false) => build_inter_pred_luma_8x8(
                                        ref_l0.recon_y,
                                        ref_l0.width,
                                        ref_l0.height,
                                        mb_x,
                                        mb_y,
                                        sub_x,
                                        sub_y,
                                        mv0,
                                    ),
                                    (false, true) => build_inter_pred_luma_8x8(
                                        ref_l1.recon_y,
                                        ref_l1.width,
                                        ref_l1.height,
                                        mb_x,
                                        mb_y,
                                        sub_x,
                                        sub_y,
                                        mv1,
                                    ),
                                    (false, false) => [0i32; 64],
                                }
                            }
                            other => build_b_explicit_8x8_cell_luma(
                                other, ref_l0, ref_l1, mb_x, mb_y, sub_x, sub_y, mv0s[cell],
                                mv1s[cell],
                            ),
                        };
                        for j in 0..8usize {
                            for i in 0..8usize {
                                py[(sub_y * 8 + j) * 16 + sub_x * 8 + i] = cell_y[j * 8 + i];
                            }
                        }
                        // Chroma 4x4 per cell.
                        let (mv0_eff, mv1_eff, chroma_kind) = match cells[cell] {
                            BSubMbCell::Direct => {
                                let kind = match (direct.ref_idx_l0 >= 0, direct.ref_idx_l1 >= 0) {
                                    (true, true) => BSubMbCell::Bi,
                                    (true, false) => BSubMbCell::L0,
                                    (false, true) => BSubMbCell::L1,
                                    (false, false) => BSubMbCell::L0, // defensive
                                };
                                (direct.mv_l0_per_8x8[cell], direct.mv_l1_per_8x8[cell], kind)
                            }
                            other => (mv0s[cell], mv1s[cell], other),
                        };
                        let cu = build_b_explicit_4x4_cell_chroma(
                            chroma_kind,
                            ref_l0.recon_u,
                            ref_l1.recon_u,
                            chroma_w_l0,
                            chroma_h_l0,
                            chroma_w_l1,
                            chroma_h_l1,
                            mb_x,
                            mb_y,
                            sub_x,
                            sub_y,
                            mv0_eff,
                            mv1_eff,
                        );
                        let cv = build_b_explicit_4x4_cell_chroma(
                            chroma_kind,
                            ref_l0.recon_v,
                            ref_l1.recon_v,
                            chroma_w_l0,
                            chroma_h_l0,
                            chroma_w_l1,
                            chroma_h_l1,
                            mb_x,
                            mb_y,
                            sub_x,
                            sub_y,
                            mv0_eff,
                            mv1_eff,
                        );
                        for j in 0..4usize {
                            for i in 0..4usize {
                                pu[(sub_y * 4 + j) * 8 + sub_x * 4 + i] = cu[j * 4 + i];
                                pv[(sub_y * 4 + j) * 8 + sub_x * 4 + i] = cv[j * 4 + i];
                            }
                        }
                    }
                    (py, pu, pv)
                } else if let Some((shape, mode_a, mode_b, mv0_a, mv1_a, mv0_b, mv1_b)) =
                    partition_choice
                {
                    let mut py = [0i32; 256];
                    let mut pu = [0i32; 64];
                    let mut pv = [0i32; 64];
                    match shape {
                        PartitionShape::P16x8 => {
                            let p0 = build_b_partition_pred_luma_16x8(
                                mode_a, ref_l0, ref_l1, mb_x, mb_y, 0, mv0_a, mv1_a,
                            );
                            let p1 = build_b_partition_pred_luma_16x8(
                                mode_b, ref_l0, ref_l1, mb_x, mb_y, 8, mv0_b, mv1_b,
                            );
                            for j in 0..8usize {
                                for i in 0..16usize {
                                    py[j * 16 + i] = p0[j * 16 + i];
                                    py[(8 + j) * 16 + i] = p1[j * 16 + i];
                                }
                            }
                            let (cb0, cr0) = build_b_partition_pred_chroma_16x8(
                                mode_a, ref_l0, ref_l1, mb_x, mb_y, 0, mv0_a, mv1_a,
                            );
                            let (cb1, cr1) = build_b_partition_pred_chroma_16x8(
                                mode_b, ref_l0, ref_l1, mb_x, mb_y, 8, mv0_b, mv1_b,
                            );
                            for j in 0..4usize {
                                for i in 0..8usize {
                                    pu[j * 8 + i] = cb0[j * 8 + i];
                                    pv[j * 8 + i] = cr0[j * 8 + i];
                                    pu[(4 + j) * 8 + i] = cb1[j * 8 + i];
                                    pv[(4 + j) * 8 + i] = cr1[j * 8 + i];
                                }
                            }
                        }
                        PartitionShape::P8x16 => {
                            let p0 = build_b_partition_pred_luma_8x16(
                                mode_a, ref_l0, ref_l1, mb_x, mb_y, 0, mv0_a, mv1_a,
                            );
                            let p1 = build_b_partition_pred_luma_8x16(
                                mode_b, ref_l0, ref_l1, mb_x, mb_y, 8, mv0_b, mv1_b,
                            );
                            for j in 0..16usize {
                                for i in 0..8usize {
                                    py[j * 16 + i] = p0[j * 8 + i];
                                    py[j * 16 + 8 + i] = p1[j * 8 + i];
                                }
                            }
                            let (cb0, cr0) = build_b_partition_pred_chroma_8x16(
                                mode_a, ref_l0, ref_l1, mb_x, mb_y, 0, mv0_a, mv1_a,
                            );
                            let (cb1, cr1) = build_b_partition_pred_chroma_8x16(
                                mode_b, ref_l0, ref_l1, mb_x, mb_y, 8, mv0_b, mv1_b,
                            );
                            for j in 0..8usize {
                                for i in 0..4usize {
                                    pu[j * 8 + i] = cb0[j * 4 + i];
                                    pv[j * 8 + i] = cr0[j * 4 + i];
                                    pu[j * 8 + 4 + i] = cb1[j * 4 + i];
                                    pv[j * 8 + 4 + i] = cr1[j * 4 + i];
                                }
                            }
                        }
                    }
                    (py, pu, pv)
                } else {
                    (pred_y_16, pred_u_16, pred_v_16)
                };

                // Luma residual + per-4x4 quantise.
                let mut residual = [0i32; 256];
                for j in 0..16usize {
                    for i in 0..16usize {
                        let s = frame.y[(mb_y * 16 + j) * width + (mb_x * 16 + i)] as i32;
                        residual[j * 16 + i] = s - pred_y[j * 16 + i];
                    }
                }
                let mut luma_blocks = [[0i32; 16]; 16];
                let mut blk_has_nz = [false; 16];
                let mut recon_residual_y = [0i32; 256];
                for blkz in 0..16usize {
                    let (bx, by) = LUMA_4X4_BLK[blkz];
                    let mut block = [0i32; 16];
                    for j in 0..4 {
                        for i in 0..4 {
                            block[j * 4 + i] = residual[(by * 4 + j) * 16 + bx * 4 + i];
                        }
                    }
                    let coeffs = forward_core_4x4(&block);
                    let mut q =
                        crate::encoder::transform::quantize_4x4_w(&coeffs, qp_y, false, &wq.w4);
                    // Round 49 — trellis-quant refinement on the B-slice
                    // inter luma path. Mirrors the P-CABAC call above.
                    if cfg.trellis_quant && q.iter().any(|&v| v != 0) {
                        let lambda_q16 = crate::encoder::transform::trellis_lambda_q16(qp_y);
                        q = crate::encoder::transform::trellis_refine_4x4_ac_dispatch(
                            &block,
                            &coeffs,
                            &q,
                            qp_y,
                            lambda_q16,
                            false,
                            2,
                            crate::cabac_ctx::SliceKind::B,
                            Some(0),
                        );
                    }
                    let scan = zigzag_scan_4x4(&q);
                    luma_blocks[blkz] = scan;
                    if scan.iter().any(|&v| v != 0) {
                        blk_has_nz[blkz] = true;
                    }
                    let r = crate::transform::inverse_transform_4x4(&q, qp_y, &wq.w4, 8)
                        .expect("inverse 4x4");
                    for j in 0..4 {
                        for i in 0..4 {
                            recon_residual_y[(by * 4 + j) * 16 + bx * 4 + i] = r[j * 4 + i];
                        }
                    }
                }
                let mut cbp_luma: u8 = 0;
                for blk8 in 0..4usize {
                    if (0..4).any(|sub| blk_has_nz[blk8 * 4 + sub]) {
                        cbp_luma |= 1 << blk8;
                    }
                }

                // Round-385 — §8.6.4 inter 8x8-transform alternative on
                // the B luma residual (same J = D + λ·R trial as the P
                // CABAC path). Every mb_type this encoder emits passes
                // the §7.3.5 second gate in a transform_8x8_mode_flag=1
                // stream: no sub-partition below 8x8 and
                // direct_8x8_inference_flag = 1 in our SPS.
                let mut transform_size_8x8 = false;
                let mut scan8_blocks = [[0i32; 64]; 4];
                if cfg.transform_8x8 {
                    let inter_luma8 = forward_inter_luma_8x8(
                        frame.y, width, mb_x, mb_y, &pred_y, qp_y, &wq.w8, false,
                    );
                    let mut cbp_luma8: u8 = 0;
                    for blk8 in 0..4usize {
                        if inter_luma8.blk_has_nz[blk8 * 4] {
                            cbp_luma8 |= 1u8 << blk8;
                        }
                    }
                    let mut recon_tiles = [[0i32; 16]; 16];
                    for (blk, &(bx, by)) in LUMA_4X4_BLK.iter().enumerate() {
                        for j in 0..4usize {
                            for i in 0..4usize {
                                recon_tiles[blk][j * 4 + i] =
                                    recon_residual_y[(by * 4 + j) * 16 + bx * 4 + i];
                            }
                        }
                    }
                    let fwd4 = InterLumaForward {
                        levels_scan: luma_blocks,
                        quant_raster: [[0i32; 16]; 16],
                        blk_has_nz,
                        recon_residual: recon_tiles,
                    };
                    let lambda = lambda_ssd(qp_y, false);
                    let j4 = inter_luma_transform_cost(
                        frame.y, width, mb_x, mb_y, &pred_y, &fwd4, cbp_luma, lambda,
                    );
                    let j8 = inter_luma_transform_cost(
                        frame.y,
                        width,
                        mb_x,
                        mb_y,
                        &pred_y,
                        &inter_luma8,
                        cbp_luma8,
                        lambda,
                    );
                    if j8 < j4 {
                        transform_size_8x8 = true;
                        cbp_luma = cbp_luma8;
                        blk_has_nz = inter_luma8.blk_has_nz;
                        for (blk, &(bx, by)) in LUMA_4X4_BLK.iter().enumerate() {
                            for j in 0..4usize {
                                for i in 0..4usize {
                                    recon_residual_y[(by * 4 + j) * 16 + bx * 4 + i] =
                                        inter_luma8.recon_residual[blk][j * 4 + i];
                                }
                            }
                        }
                        for blk8 in 0..4usize {
                            for i4 in 0..4usize {
                                for k in 0..16usize {
                                    scan8_blocks[blk8][4 * k + i4] =
                                        inter_luma8.levels_scan[blk8 * 4 + i4][k];
                                }
                            }
                        }
                    }
                    // §7.3.5 — with cbp_luma == 0 the second-gate flag is
                    // not coded and the decoder infers 0; normalise so the
                    // grid / deblock mirrors agree with the decoder.
                    if cbp_luma == 0 {
                        transform_size_8x8 = false;
                    }
                }

                // Chroma residual.
                let (cb_dc, cb_ac_scan, _cb_ac_quant, _cb_dc_nz, cb_ac_nz, cb_recon_res) =
                    encode_chroma_inter_420(frame.u, &pred_u, chroma_w, mb_x, mb_y, qp_c, &wq.w4);
                let (cr_dc, cr_ac_scan, _cr_ac_quant, _cr_dc_nz, cr_ac_nz, cr_recon_res) =
                    encode_chroma_inter_420(frame.v, &pred_v, chroma_w, mb_x, mb_y, qp_c, &wq.w4);
                let any_dc_nz = cb_dc.iter().any(|&v| v != 0) || cr_dc.iter().any(|&v| v != 0);
                let any_ac_nz = cb_ac_nz || cr_ac_nz;
                let cbp_chroma: u8 = if any_ac_nz {
                    2
                } else if any_dc_nz {
                    1
                } else {
                    0
                };

                let nb = build_neighbour_ctx(&grid, mb_x, mb_y);

                // Round-32 — B_Skip emission (§7.3.4 mb_skip_flag = 1).
                // Eligible iff:
                //   * direct mode is the chosen winner above, AND
                //   * residual (luma + chroma) quantises to all-zero.
                //
                // B_Skip carries NO further MB syntax — the decoder
                // re-derives MVs / refIdxs via §8.4.1.2.2 spatial
                // direct, applies the predictor, and moves on. The
                // encoder's cbp_luma / cbp_chroma must therefore be 0.
                let is_b_skip = is_direct && cbp_luma == 0 && cbp_chroma == 0;

                // mb_skip_flag.
                encode_mb_skip_flag(&mut cabac, &mut ctxs, SliceKind::B, &nb, is_b_skip);

                if is_b_skip {
                    // §9.3.3.1.1.5 — skipped MBs reset
                    // prev_mb_qp_delta_nonzero (no qpd is emitted).
                    prev_mb_qp_delta_nonzero = false;

                    // Apply the direct predictor to the recon (no residual).
                    for j in 0..16usize {
                        for i in 0..16usize {
                            let py = mb_y * 16 + j;
                            let px = mb_x * 16 + i;
                            recon_y[py * width + px] = pred_y[j * 16 + i].clamp(0, 255) as u8;
                        }
                    }
                    for j in 0..8usize {
                        for i in 0..8usize {
                            let cy = mb_y * 8 + j;
                            let cx = mb_x * 8 + i;
                            recon_u[cy * chroma_w + cx] = pred_u[j * 8 + i].clamp(0, 255) as u8;
                            recon_v[cy * chroma_w + cx] = pred_v[j * 8 + i].clamp(0, 255) as u8;
                        }
                    }
                    // Update grid — record the per-8x8 direct MVs so
                    // downstream MBs reading our slot get the right
                    // §8.4.1.3 neighbour data.
                    let info = grid.at_mut(mb_x, mb_y);
                    info.available = true;
                    info.is_intra = false;
                    info.is_skip = true;
                    info.is_b_skip_or_direct = true;
                    info.cbp_luma = 0;
                    info.cbp_chroma = 0;
                    info.ref_idx_l0_8x8 = [direct.ref_idx_l0; 4];
                    info.mv_l0_8x8 = direct.mv_l0_per_8x8;
                    info.ref_idx_l1_8x8 = [direct.ref_idx_l1; 4];
                    info.mv_l1_8x8 = direct.mv_l1_per_8x8;
                    // mvd magnitudes stay zero (B_Skip carries no mvd).
                    info.abs_mvd_l0_x = [0; 16];
                    info.abs_mvd_l0_y = [0; 16];
                    info.abs_mvd_l1_x = [0; 16];
                    info.abs_mvd_l1_y = [0; 16];

                    // §8.7.2.1 — carry BOTH lists of the direct
                    // derivation into the deblock walker's ref/MV
                    // identity (round-397 fix: the L1-less record made
                    // edges against coded direct neighbours read a
                    // phantom ref mismatch, bS 0 → 1, that the decoder
                    // doesn't see).
                    let clamp_mv_t = |mv: Mv| {
                        (
                            mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        )
                    };
                    let l0_used = direct.ref_idx_l0 >= 0;
                    let l1_used = direct.ref_idx_l1 >= 0;
                    mb_dbl[mb_addr] = MbDeblockInfo {
                        is_intra: false,
                        // §7.4.5 — a skipped MB carries no mb_qp_delta;
                        // its QP_Y (for the §8.7 deblock strengths) is
                        // the decoder's running chain value.
                        qp_y: chain_qp,
                        luma_nonzero_4x4: 0,
                        chroma_nonzero_4x4: 0,
                        mv_l0: [if l0_used {
                            clamp_mv_t(direct.mv_l0())
                        } else {
                            (0, 0)
                        }; 16],
                        ref_idx_l0: [if l0_used { 0 } else { -1 }; 4],
                        ref_poc_l0: [if l0_used { 0 } else { i32::MIN }; 4],
                        mv_l1: [if l1_used {
                            clamp_mv_t(direct.mv_l1())
                        } else {
                            (0, 0)
                        }; 16],
                        ref_idx_l1: [if l1_used { 0 } else { -1 }; 4],
                        ref_poc_l1: [if l1_used { 1000 } else { i32::MIN }; 4],
                        ..Default::default()
                    };

                    let is_last = mb_x + 1 == width_mbs && mb_y + 1 == height_mbs;
                    encode_end_of_slice_flag(&mut cabac, is_last);
                    continue;
                }

                // mb_type.
                //
                // Round-475 — partition mode override (mb_type ∈ 4..21
                // per Table 7-14) collapses to a single ue(v) with the
                // shape-specific raw value. Direct / Bi / L0 / L1 16x16
                // (raw 0..3) goes through the unchanged code path.
                // B_8x8 + 4× B_Direct_8x8 emits raw mb_type=22 + 4
                // sub_mb_type=0 (B_Direct_8x8).
                let chosen_mb_type_emitted =
                    if let Some((shape, mode_a, mode_b, ..)) = partition_choice {
                        match shape {
                            PartitionShape::P16x8 => b_16x8_mb_type_raw(mode_a, mode_b),
                            PartitionShape::P8x16 => b_8x16_mb_type_raw(mode_a, mode_b),
                        }
                    } else if is_direct_per_8x8 || mixed_choice.is_some() {
                        22u32
                    } else {
                        chosen_mb_type
                    };
                encode_mb_type_b(&mut cabac, &mut ctxs, &nb, chosen_mb_type_emitted);
                // §7.3.5.2 — B_8x8 sub_mb_pred(): four sub_mb_type entries.
                // For all-Direct (round-475 round-32) all four are 0
                // (B_Direct_8x8). For mixed (round-475 task #475), per-
                // cell ∈ {0, 1, 2, 3} per Table 7-18.
                if is_direct_per_8x8 {
                    for _ in 0..4 {
                        encode_sub_mb_type_b(&mut cabac, &mut ctxs, 0);
                    }
                } else if let Some((cells, _, _)) = mixed_choice {
                    for &c in &cells {
                        encode_sub_mb_type_b(&mut cabac, &mut ctxs, c.sub_mb_type_raw());
                    }
                }

                // 16x16 explicit branch flags (only meaningful when
                // partition_choice is None and mixed_choice is None).
                let pred_kind = chosen_mb_type; // 0 = Direct, 1 = L0, 2 = L1, 3 = Bi
                let uses_l0_explicit_16x16 = partition_choice.is_none()
                    && mixed_choice.is_none()
                    && (pred_kind == 1 || pred_kind == 3);
                let uses_l1_explicit_16x16 = partition_choice.is_none()
                    && mixed_choice.is_none()
                    && (pred_kind == 2 || pred_kind == 3);

                // num_ref_idx_lN_active_minus1 = 0 in our PPS, so ref_idx_lN
                // is NOT emitted (single ref per list). B_Direct_16x16
                // also emits no mvd / ref_idx — the decoder re-derives
                // them via §8.4.1.2.2.

                // Per-partition MVDs for the 16x8 / 8x16 path.
                //
                // §7.3.5.1 emits per-partition mvd_l0 then mvd_l1 in
                // partition order (top→bottom or left→right). Within-MB
                // neighbour reads (for partition 1) see partition 0's
                // MVs through the inflight arrays.
                let (part_mvd_l0_x, part_mvd_l0_y, part_mvd_l1_x, part_mvd_l1_y) =
                    if let Some((shape, mode_a, mode_b, mv0_a, mv1_a, mv0_b, mv1_b)) =
                        partition_choice
                    {
                        let mut mvd0_x = [0i32; 2];
                        let mut mvd0_y = [0i32; 2];
                        let mut mvd1_x = [0i32; 2];
                        let mut mvd1_y = [0i32; 2];
                        let inflight_avail0 = [false; 4];
                        let mv_inflight0 = [Mv::ZERO; 4];
                        let ref_inflight0 = [-1i32; 4];

                        // Partition 0.
                        let (mvp0_l0, mvp0_l1) = match shape {
                            PartitionShape::P16x8 => (
                                cabac_mvp_for_b_16x8_partition(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    true,
                                    0,
                                    0,
                                    inflight_avail0,
                                    mv_inflight0,
                                    ref_inflight0,
                                ),
                                cabac_mvp_for_b_16x8_partition(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    true,
                                    0,
                                    1,
                                    inflight_avail0,
                                    mv_inflight0,
                                    ref_inflight0,
                                ),
                            ),
                            PartitionShape::P8x16 => (
                                cabac_mvp_for_b_8x16_partition(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    true,
                                    0,
                                    0,
                                    inflight_avail0,
                                    mv_inflight0,
                                    ref_inflight0,
                                ),
                                cabac_mvp_for_b_8x16_partition(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    true,
                                    0,
                                    1,
                                    inflight_avail0,
                                    mv_inflight0,
                                    ref_inflight0,
                                ),
                            ),
                        };
                        if mode_a.uses_l0() {
                            mvd0_x[0] = mv0_a.x - mvp0_l0.x;
                            mvd0_y[0] = mv0_a.y - mvp0_l0.y;
                        }
                        if mode_a.uses_l1() {
                            mvd1_x[0] = mv1_a.x - mvp0_l1.x;
                            mvd1_y[0] = mv1_a.y - mvp0_l1.y;
                        }

                        // Partition 1 — inflight 8x8 layout depends on shape.
                        // 16x8: top covers 8x8 #0 + #1 → inflight[0,1]=true.
                        // 8x16: left covers 8x8 #0 + #2 → inflight[0,2]=true.
                        let (
                            inflight_avail1,
                            mv_inflight1_l0,
                            mv_inflight1_l1,
                            ref_inflight1_l0,
                            ref_inflight1_l1,
                        ) = match shape {
                            PartitionShape::P16x8 => (
                                [true, true, false, false],
                                [mv0_a, mv0_a, Mv::ZERO, Mv::ZERO],
                                [mv1_a, mv1_a, Mv::ZERO, Mv::ZERO],
                                [
                                    if mode_a.uses_l0() { 0 } else { -1 },
                                    if mode_a.uses_l0() { 0 } else { -1 },
                                    -1,
                                    -1,
                                ],
                                [
                                    if mode_a.uses_l1() { 0 } else { -1 },
                                    if mode_a.uses_l1() { 0 } else { -1 },
                                    -1,
                                    -1,
                                ],
                            ),
                            PartitionShape::P8x16 => (
                                [true, false, true, false],
                                [mv0_a, Mv::ZERO, mv0_a, Mv::ZERO],
                                [mv1_a, Mv::ZERO, mv1_a, Mv::ZERO],
                                [
                                    if mode_a.uses_l0() { 0 } else { -1 },
                                    -1,
                                    if mode_a.uses_l0() { 0 } else { -1 },
                                    -1,
                                ],
                                [
                                    if mode_a.uses_l1() { 0 } else { -1 },
                                    -1,
                                    if mode_a.uses_l1() { 0 } else { -1 },
                                    -1,
                                ],
                            ),
                        };

                        let (mvp1_l0, mvp1_l1) = match shape {
                            PartitionShape::P16x8 => (
                                cabac_mvp_for_b_16x8_partition(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    false,
                                    0,
                                    0,
                                    inflight_avail1,
                                    mv_inflight1_l0,
                                    ref_inflight1_l0,
                                ),
                                cabac_mvp_for_b_16x8_partition(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    false,
                                    0,
                                    1,
                                    inflight_avail1,
                                    mv_inflight1_l1,
                                    ref_inflight1_l1,
                                ),
                            ),
                            PartitionShape::P8x16 => (
                                cabac_mvp_for_b_8x16_partition(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    false,
                                    0,
                                    0,
                                    inflight_avail1,
                                    mv_inflight1_l0,
                                    ref_inflight1_l0,
                                ),
                                cabac_mvp_for_b_8x16_partition(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    false,
                                    0,
                                    1,
                                    inflight_avail1,
                                    mv_inflight1_l1,
                                    ref_inflight1_l1,
                                ),
                            ),
                        };
                        if mode_b.uses_l0() {
                            mvd0_x[1] = mv0_b.x - mvp1_l0.x;
                            mvd0_y[1] = mv0_b.y - mvp1_l0.y;
                        }
                        if mode_b.uses_l1() {
                            mvd1_x[1] = mv1_b.x - mvp1_l1.x;
                            mvd1_y[1] = mv1_b.y - mvp1_l1.y;
                        }
                        (mvd0_x, mvd0_y, mvd1_x, mvd1_y)
                    } else {
                        ([0i32; 2], [0i32; 2], [0i32; 2], [0i32; 2])
                    };

                // Track |mvd|-per-4x4 inflight for within-MB neighbour
                // reads. For 16x16 path the only mvd is at blk4=0, so
                // populate that slot after emission. For partition path
                // we fan out to the partition's 4x4 range.
                let mut inflight_abs_l0_x = [0u32; 16];
                let mut inflight_abs_l0_y = [0u32; 16];
                let mut inflight_abs_l1_x = [0u32; 16];
                let mut inflight_abs_l1_y = [0u32; 16];

                // mvd_l0 (only for explicit B_L0_16x16 / B_Bi_16x16).
                let (mvd_l0_x, mvd_l0_y) = if uses_l0_explicit_16x16 {
                    let mvd_x = mv_l0.x - mvp_l0.x;
                    let mvd_y = mv_l0.y - mvp_l0.y;
                    let sum_x = cabac_enc_mvd_abs_sum(
                        &grid,
                        mb_x,
                        mb_y,
                        0,
                        MvdComponent::X,
                        0,
                        &inflight_abs_l0_x,
                    );
                    encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::X, sum_x, mvd_x);
                    let sum_y = cabac_enc_mvd_abs_sum(
                        &grid,
                        mb_x,
                        mb_y,
                        0,
                        MvdComponent::Y,
                        0,
                        &inflight_abs_l0_y,
                    );
                    encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::Y, sum_y, mvd_y);
                    let ax = mvd_x.unsigned_abs();
                    let ay = mvd_y.unsigned_abs();
                    for slot in inflight_abs_l0_x.iter_mut() {
                        *slot = ax;
                    }
                    for slot in inflight_abs_l0_y.iter_mut() {
                        *slot = ay;
                    }
                    (mvd_x, mvd_y)
                } else {
                    (0i32, 0i32)
                };
                // mvd_l1.
                let (mvd_l1_x, mvd_l1_y) = if uses_l1_explicit_16x16 {
                    let mvd_x = mv_l1.x - mvp_l1.x;
                    let mvd_y = mv_l1.y - mvp_l1.y;
                    let sum_x = cabac_enc_mvd_abs_sum(
                        &grid,
                        mb_x,
                        mb_y,
                        1,
                        MvdComponent::X,
                        0,
                        &inflight_abs_l1_x,
                    );
                    encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::X, sum_x, mvd_x);
                    let sum_y = cabac_enc_mvd_abs_sum(
                        &grid,
                        mb_x,
                        mb_y,
                        1,
                        MvdComponent::Y,
                        0,
                        &inflight_abs_l1_y,
                    );
                    encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::Y, sum_y, mvd_y);
                    let ax = mvd_x.unsigned_abs();
                    let ay = mvd_y.unsigned_abs();
                    for slot in inflight_abs_l1_x.iter_mut() {
                        *slot = ax;
                    }
                    for slot in inflight_abs_l1_y.iter_mut() {
                        *slot = ay;
                    }
                    (mvd_x, mvd_y)
                } else {
                    (0i32, 0i32)
                };

                // Partition-mode mvd emission. §7.3.5.1 order:
                //   for part: ref_idx_l0[part]   (none — single ref)
                //   for part: ref_idx_l1[part]   (none — single ref)
                //   for part: if uses L0: mvd_l0[part].x, .y
                //   for part: if uses L1: mvd_l1[part].x, .y
                if let Some((shape, mode_a, mode_b, ..)) = partition_choice {
                    let parts = [mode_a, mode_b];
                    // Per-partition top-left 4x4 block index (mirror of
                    // decoder's `mb_part_top_left_4x4`):
                    //   16x8: part 0 → blk 0, part 1 → blk 8.
                    //   8x16: part 0 → blk 0, part 1 → blk 4.
                    let top_left_blk = match shape {
                        PartitionShape::P16x8 => [0u8, 8u8],
                        PartitionShape::P8x16 => [0u8, 4u8],
                    };
                    // Per-partition 4x4-block index ranges (mirror of
                    // `mb_part_4x4_range`): each partition covers 8 blocks.
                    let part_4x4_ranges: [[u8; 8]; 2] = match shape {
                        PartitionShape::P16x8 => {
                            [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]]
                        }
                        PartitionShape::P8x16 => {
                            [[0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]]
                        }
                    };
                    // mvd_l0[0..=1].
                    for p in 0..2 {
                        if parts[p].uses_l0() {
                            let blk4 = top_left_blk[p];
                            let sum_x = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                0,
                                MvdComponent::X,
                                blk4,
                                &inflight_abs_l0_x,
                            );
                            let sum_y = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                0,
                                MvdComponent::Y,
                                blk4,
                                &inflight_abs_l0_y,
                            );
                            encode_mvd_lx(
                                &mut cabac,
                                &mut ctxs,
                                MvdComponent::X,
                                sum_x,
                                part_mvd_l0_x[p],
                            );
                            encode_mvd_lx(
                                &mut cabac,
                                &mut ctxs,
                                MvdComponent::Y,
                                sum_y,
                                part_mvd_l0_y[p],
                            );
                            // Fan out this partition's |mvd| into all
                            // 4x4 blocks it covers, per decoder
                            // `mb_part_4x4_range`.
                            let ax = part_mvd_l0_x[p].unsigned_abs();
                            let ay = part_mvd_l0_y[p].unsigned_abs();
                            for &b4 in &part_4x4_ranges[p] {
                                inflight_abs_l0_x[b4 as usize] = ax;
                                inflight_abs_l0_y[b4 as usize] = ay;
                            }
                        }
                    }
                    // mvd_l1[0..=1].
                    for p in 0..2 {
                        if parts[p].uses_l1() {
                            let blk4 = top_left_blk[p];
                            let sum_x = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                1,
                                MvdComponent::X,
                                blk4,
                                &inflight_abs_l1_x,
                            );
                            let sum_y = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                1,
                                MvdComponent::Y,
                                blk4,
                                &inflight_abs_l1_y,
                            );
                            encode_mvd_lx(
                                &mut cabac,
                                &mut ctxs,
                                MvdComponent::X,
                                sum_x,
                                part_mvd_l1_x[p],
                            );
                            encode_mvd_lx(
                                &mut cabac,
                                &mut ctxs,
                                MvdComponent::Y,
                                sum_y,
                                part_mvd_l1_y[p],
                            );
                            let ax = part_mvd_l1_x[p].unsigned_abs();
                            let ay = part_mvd_l1_y[p].unsigned_abs();
                            for &b4 in &part_4x4_ranges[p] {
                                inflight_abs_l1_x[b4 as usize] = ax;
                                inflight_abs_l1_y[b4 as usize] = ay;
                            }
                        }
                    }
                }

                // Round-475 — per-cell mixed `B_8x8` mvd emission.
                //
                // §7.3.5.2 sub_mb_pred() field order (per Table 7-18,
                // single-ref → no ref_idx_lN te(v) since
                // num_ref_idx_l0_active_minus1 == 0):
                //   for i in 0..4: if cell uses L0: mvd_l0[i].x, .y
                //   for i in 0..4: if cell uses L1: mvd_l1[i].x, .y
                //
                // Per-cell MVPs come from `cabac_mvp_for_b_8x8_partition`
                // with the inflight per-quadrant MV / ref state of cells
                // emitted earlier in the MB.
                //
                // Per-4x4 |mvd| fan-out: each 8x8 cell covers a 2x2 block
                // of 4x4 indices. Cell `c` (sub_x, sub_y) covers blk4 in
                // {(2*sub_y+0)*4 + 2*sub_x + 0, +1, (2*sub_y+1)*4 + ...}
                // — but we use the §6.4.3 raster-Z layout below for
                // consistency with the rest of the encoder.
                let mut mixed_per_cell_mvd_l0_x = [0i32; 4];
                let mut mixed_per_cell_mvd_l0_y = [0i32; 4];
                let mut mixed_per_cell_mvd_l1_x = [0i32; 4];
                let mut mixed_per_cell_mvd_l1_y = [0i32; 4];
                if let Some((cells, mv0s, mv1s)) = mixed_choice {
                    // Per-cell decoded flag + per-cell L0/L1 inflight
                    // state, updated in raster order to mirror the
                    // decoder's `process_partition` loop. The decoder
                    // iterates partitions in raster cell order (0, 1,
                    // 2, 3); for each partition it derives mvp_l0 +
                    // mvp_l1 from the current grid state, then stores
                    // (mv_l0, mv_l1) into the grid. So cell c's MVPs
                    // for both lists read inflight reflecting cells
                    // 0..(c-1)'s MVs.
                    //
                    // `cell_decoded[c]` carries whether cell c has been
                    // processed (regardless of which list); the
                    // per-list inflight slot may have ref_idx = -1 when
                    // the cell uses only the OTHER list. The MVP helper
                    // uses this distinction for the §8.4.1.3.2 C→D
                    // substitution (decoded-but-other-list-only cells
                    // are partition-available + intra-like; not-yet-
                    // decoded cells are partition-unavailable).
                    let mut cell_decoded = [false; 4];
                    let mut cell_mv_inflight_l0 = [Mv::ZERO; 4];
                    let mut cell_mv_inflight_l1 = [Mv::ZERO; 4];
                    let mut cell_ref_inflight_l0 = [-1i32; 4];
                    let mut cell_ref_inflight_l1 = [-1i32; 4];

                    // Per-cell top-left 4x4 block index (Table 6-10
                    // raster-Z layout): cell 0 → blk 0, cell 1 → blk 4,
                    // cell 2 → blk 8, cell 3 → blk 12. (cell index `c`
                    // maps to block `4*c` because the §6.4.3 LUMA_4X4_BLK
                    // groups all 4 4x4s of one 8x8 quadrant first.)
                    let cell_top_left_blk: [u8; 4] = [0, 4, 8, 12];
                    let cell_4x4_ranges: [[u8; 4]; 4] = [
                        [0, 1, 2, 3],     // cell 0 → blocks 0..=3
                        [4, 5, 6, 7],     // cell 1 → blocks 4..=7
                        [8, 9, 10, 11],   // cell 2 → blocks 8..=11
                        [12, 13, 14, 15], // cell 3 → blocks 12..=15
                    ];

                    // §7.3.5.2 — emit mvd_l0[0..4] in cell order. After
                    // each cell's MVP derivation, mark cell as decoded
                    // and populate L0 + L1 inflight (Direct cells use
                    // §8.4.1.2.2 MVs / refs; explicit cells use ME MVs
                    // with refIdx = 0). This mirrors the decoder's per-
                    // cell `process_partition` grid update.
                    for c in 0..4usize {
                        if cells[c].writes_l0() {
                            let mvp = cabac_mvp_for_b_8x8_partition(
                                &grid,
                                mb_x,
                                mb_y,
                                c,
                                0,
                                0,
                                cell_decoded,
                                cell_mv_inflight_l0,
                                cell_ref_inflight_l0,
                            );
                            let mvd_x = mv0s[c].x - mvp.x;
                            let mvd_y = mv0s[c].y - mvp.y;
                            let blk4 = cell_top_left_blk[c];
                            let sum_x = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                0,
                                MvdComponent::X,
                                blk4,
                                &inflight_abs_l0_x,
                            );
                            let sum_y = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                0,
                                MvdComponent::Y,
                                blk4,
                                &inflight_abs_l0_y,
                            );
                            encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::X, sum_x, mvd_x);
                            encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::Y, sum_y, mvd_y);
                            mixed_per_cell_mvd_l0_x[c] = mvd_x;
                            mixed_per_cell_mvd_l0_y[c] = mvd_y;
                            let ax = mvd_x.unsigned_abs();
                            let ay = mvd_y.unsigned_abs();
                            for &b4 in &cell_4x4_ranges[c] {
                                inflight_abs_l0_x[b4 as usize] = ax;
                                inflight_abs_l0_y[b4 as usize] = ay;
                            }
                        }
                        // Update both L0 and L1 inflight at end of cell's
                        // iteration (mirrors decoder).
                        cell_decoded[c] = true;
                        match cells[c] {
                            BSubMbCell::Direct => {
                                if direct.ref_idx_l0 >= 0 {
                                    cell_mv_inflight_l0[c] = direct.mv_l0_per_8x8[c];
                                    cell_ref_inflight_l0[c] = direct.ref_idx_l0;
                                }
                                if direct.ref_idx_l1 >= 0 {
                                    cell_mv_inflight_l1[c] = direct.mv_l1_per_8x8[c];
                                    cell_ref_inflight_l1[c] = direct.ref_idx_l1;
                                }
                            }
                            BSubMbCell::L0 => {
                                cell_mv_inflight_l0[c] = mv0s[c];
                                cell_ref_inflight_l0[c] = 0;
                            }
                            BSubMbCell::L1 => {
                                cell_mv_inflight_l1[c] = mv1s[c];
                                cell_ref_inflight_l1[c] = 0;
                            }
                            BSubMbCell::Bi => {
                                cell_mv_inflight_l0[c] = mv0s[c];
                                cell_ref_inflight_l0[c] = 0;
                                cell_mv_inflight_l1[c] = mv1s[c];
                                cell_ref_inflight_l1[c] = 0;
                            }
                        }
                    }
                    // §7.3.5.2 — emit mvd_l1[0..4] in cell order. The L1
                    // mvp for cell c reads cells 0..(c-1)'s L1 grid
                    // state (already populated by the L0 loop above for
                    // ALL cells). To match the decoder we need fresh
                    // per-cell state that reflects cells 0..(c-1) only.
                    let mut cell_decoded_walk = [false; 4];
                    let mut cell_mv_inflight_l1_walk = [Mv::ZERO; 4];
                    let mut cell_ref_inflight_l1_walk = [-1i32; 4];
                    for c in 0..4usize {
                        if cells[c].writes_l1() {
                            let mvp = cabac_mvp_for_b_8x8_partition(
                                &grid,
                                mb_x,
                                mb_y,
                                c,
                                0,
                                1,
                                cell_decoded_walk,
                                cell_mv_inflight_l1_walk,
                                cell_ref_inflight_l1_walk,
                            );
                            let mvd_x = mv1s[c].x - mvp.x;
                            let mvd_y = mv1s[c].y - mvp.y;
                            let blk4 = cell_top_left_blk[c];
                            let sum_x = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                1,
                                MvdComponent::X,
                                blk4,
                                &inflight_abs_l1_x,
                            );
                            let sum_y = cabac_enc_mvd_abs_sum(
                                &grid,
                                mb_x,
                                mb_y,
                                1,
                                MvdComponent::Y,
                                blk4,
                                &inflight_abs_l1_y,
                            );
                            encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::X, sum_x, mvd_x);
                            encode_mvd_lx(&mut cabac, &mut ctxs, MvdComponent::Y, sum_y, mvd_y);
                            mixed_per_cell_mvd_l1_x[c] = mvd_x;
                            mixed_per_cell_mvd_l1_y[c] = mvd_y;
                            let ax = mvd_x.unsigned_abs();
                            let ay = mvd_y.unsigned_abs();
                            for &b4 in &cell_4x4_ranges[c] {
                                inflight_abs_l1_x[b4 as usize] = ax;
                                inflight_abs_l1_y[b4 as usize] = ay;
                            }
                        }
                        cell_decoded_walk[c] = true;
                        match cells[c] {
                            BSubMbCell::Direct if direct.ref_idx_l1 >= 0 => {
                                cell_mv_inflight_l1_walk[c] = direct.mv_l1_per_8x8[c];
                                cell_ref_inflight_l1_walk[c] = direct.ref_idx_l1;
                            }
                            BSubMbCell::L1 | BSubMbCell::Bi => {
                                cell_mv_inflight_l1_walk[c] = mv1s[c];
                                cell_ref_inflight_l1_walk[c] = 0;
                            }
                            _ => {}
                        }
                    }
                    let _ = (
                        cell_decoded,
                        cell_mv_inflight_l0,
                        cell_ref_inflight_l0,
                        cell_mv_inflight_l1,
                        cell_ref_inflight_l1,
                    );
                }

                // coded_block_pattern.
                encode_coded_block_pattern(&mut cabac, &mut ctxs, &nb, 1, cbp_luma, cbp_chroma);

                // §7.3.5 second gate — every coded B shape this encoder
                // emits qualifies (no sub-partition below 8x8;
                // direct_8x8_inference_flag = 1 covers B_Direct_16x16 and
                // B_Direct_8x8 sub-partitions).
                if cfg.transform_8x8 && cbp_luma > 0 {
                    encode_transform_size_8x8_flag(&mut cabac, &mut ctxs, &nb, transform_size_8x8);
                }

                // mb_qp_delta only when CBP > 0. Round-443 row
                // modulation: emit the step from the decoder's running
                // §7.4.5 predictor; cbp == 0 MBs inherit it (and reset
                // the §9.3.3.1.1.5 context chain).
                let needs_qpd = cbp_luma > 0 || cbp_chroma > 0;
                if needs_qpd {
                    let qpd = qp_y - chain_qp;
                    chain_qp = qp_y;
                    encode_mb_qp_delta(&mut cabac, &mut ctxs, prev_mb_qp_delta_nonzero, qpd);
                    prev_mb_qp_delta_nonzero = qpd != 0;
                } else {
                    prev_mb_qp_delta_nonzero = false;
                }

                {
                    let cur = grid.at_mut(mb_x, mb_y);
                    cur.is_intra = false;
                    cur.is_skip = false;
                    cur.is_b_skip_or_direct = is_direct;
                    cur.cbp_luma = cbp_luma;
                    cur.cbp_chroma = cbp_chroma;
                }

                // Luma residual blocks (per-8x8 gated).
                if transform_size_8x8 {
                    // §7.3.5.3.3 — blockCat-5 64-coefficient residual per
                    // coded quadrant; CBF suppressed at 4:2:0 and folded
                    // into the 4x4 slots (decoder mirror).
                    for blk8 in 0..4usize {
                        if (cbp_luma >> blk8) & 1 == 1 {
                            let coded = encode_residual_block_cabac(
                                &mut cabac,
                                &mut ctxs,
                                BlockType::Luma8x8,
                                &scan8_blocks[blk8],
                                64,
                                None,
                                None,
                                true,
                                1,
                            );
                            for sub in 0..4usize {
                                grid.at_mut(mb_x, mb_y).cbf_luma_4x4[blk8 * 4 + sub] = coded;
                            }
                        }
                    }
                } else {
                    for blk8 in 0..4u8 {
                        if (cbp_luma >> blk8) & 1 == 1 {
                            for sub in 0..4u8 {
                                let blkz = (blk8 * 4 + sub) as usize;
                                let cur = grid.at(mb_x, mb_y).clone();
                                let (ca, cb) = cbf_neighbour_luma_ac(
                                    &grid,
                                    mb_x,
                                    mb_y,
                                    &cur,
                                    false,
                                    BlockType::Luma4x4,
                                    blkz as u8,
                                );
                                let coded = encode_residual_block_cabac(
                                    &mut cabac,
                                    &mut ctxs,
                                    BlockType::Luma4x4,
                                    &luma_blocks[blkz],
                                    16,
                                    Some(ca),
                                    Some(cb),
                                    false,
                                    1,
                                );
                                grid.at_mut(mb_x, mb_y).cbf_luma_4x4[blkz] = coded;
                            }
                        }
                    }
                }

                // Chroma DC + AC residual.
                if cbp_chroma > 0 {
                    let (cb_a, cb_b) =
                        cbf_neighbour_mb_level(&grid, mb_x, mb_y, false, CbfPlane::CbDc);
                    let cb_dc_coded = encode_residual_block_cabac(
                        &mut cabac,
                        &mut ctxs,
                        BlockType::ChromaDc,
                        &cb_dc,
                        4,
                        Some(cb_a),
                        Some(cb_b),
                        false,
                        1,
                    );
                    grid.at_mut(mb_x, mb_y).cbf_cb_dc = cb_dc_coded;
                    let (cr_a, cr_b) =
                        cbf_neighbour_mb_level(&grid, mb_x, mb_y, false, CbfPlane::CrDc);
                    let cr_dc_coded = encode_residual_block_cabac(
                        &mut cabac,
                        &mut ctxs,
                        BlockType::ChromaDc,
                        &cr_dc,
                        4,
                        Some(cr_a),
                        Some(cr_b),
                        false,
                        1,
                    );
                    grid.at_mut(mb_x, mb_y).cbf_cr_dc = cr_dc_coded;
                }
                if cbp_chroma == 2 {
                    for blk in 0..4usize {
                        let cur = grid.at(mb_x, mb_y).clone();
                        let (ca, cb) = cbf_neighbour_chroma_ac(
                            &grid, mb_x, mb_y, &cur, false, blk as u8, false, 1,
                        );
                        let coded = encode_residual_block_cabac(
                            &mut cabac,
                            &mut ctxs,
                            BlockType::ChromaAc,
                            &cb_ac_scan[blk][..15],
                            15,
                            Some(ca),
                            Some(cb),
                            false,
                            1,
                        );
                        grid.at_mut(mb_x, mb_y).cbf_cb_ac[blk] = coded;
                    }
                    for blk in 0..4usize {
                        let cur = grid.at(mb_x, mb_y).clone();
                        let (ca, cb) = cbf_neighbour_chroma_ac(
                            &grid, mb_x, mb_y, &cur, false, blk as u8, true, 1,
                        );
                        let coded = encode_residual_block_cabac(
                            &mut cabac,
                            &mut ctxs,
                            BlockType::ChromaAc,
                            &cr_ac_scan[blk][..15],
                            15,
                            Some(ca),
                            Some(cb),
                            false,
                            1,
                        );
                        grid.at_mut(mb_x, mb_y).cbf_cr_ac[blk] = coded;
                    }
                }

                // Reconstruct luma.
                for blk8 in 0..4usize {
                    let send = (cbp_luma >> blk8) & 1 == 1;
                    for sub in 0..4usize {
                        let blkz = blk8 * 4 + sub;
                        let (bx, by) = LUMA_4X4_BLK[blkz];
                        for j in 0..4usize {
                            for i in 0..4usize {
                                let p = pred_y[(by * 4 + j) * 16 + bx * 4 + i];
                                let r = if send {
                                    recon_residual_y[(by * 4 + j) * 16 + bx * 4 + i]
                                } else {
                                    0
                                };
                                let py = mb_y * 16 + by * 4 + j;
                                let px = mb_x * 16 + bx * 4 + i;
                                recon_y[py * width + px] = (p + r).clamp(0, 255) as u8;
                            }
                        }
                    }
                }

                // Reconstruct chroma.
                let recon_cb_residual = if cbp_chroma == 2 {
                    cb_recon_res
                } else if cbp_chroma == 1 {
                    chroma_residual_dc_only(&cb_dc, qp_c, &wq.w4)
                } else {
                    [0i32; 64]
                };
                let recon_cr_residual = if cbp_chroma == 2 {
                    cr_recon_res
                } else if cbp_chroma == 1 {
                    chroma_residual_dc_only(&cr_dc, qp_c, &wq.w4)
                } else {
                    [0i32; 64]
                };
                for j in 0..8usize {
                    for i in 0..8usize {
                        let cy = mb_y * 8 + j;
                        let cx = mb_x * 8 + i;
                        recon_u[cy * chroma_w + cx] =
                            (pred_u[j * 8 + i] + recon_cb_residual[j * 8 + i]).clamp(0, 255) as u8;
                        recon_v[cy * chroma_w + cx] =
                            (pred_v[j * 8 + i] + recon_cr_residual[j * 8 + i]).clamp(0, 255) as u8;
                    }
                }

                // Update grid — record real per-8x8 MVs / refIdxs for
                // both lists so downstream MBs reading our slot get the
                // right §8.4.1.3 neighbour data + §8.4.1.2.2 step-7
                // colZeroFlag input. For B_Direct we use the §8.4.1.2.2
                // derivation's per-8x8 MVs; for explicit-inter we use
                // the chosen ME MVs (replicated across all 4 partitions
                // since round-32 only emits 16x16 partitions in CABAC B).
                let info = grid.at_mut(mb_x, mb_y);
                info.available = true;
                info.is_intra = false;
                info.is_skip = false;
                info.is_b_skip_or_direct = is_direct;
                info.cbp_luma = cbp_luma;
                info.cbp_chroma = cbp_chroma;
                info.transform_size_8x8 = transform_size_8x8;
                if transform_size_8x8 {
                    i8x8_mb_count += 1;
                }
                if is_direct || is_direct_per_8x8 {
                    info.ref_idx_l0_8x8 = [direct.ref_idx_l0; 4];
                    info.mv_l0_8x8 = direct.mv_l0_per_8x8;
                    info.ref_idx_l1_8x8 = [direct.ref_idx_l1; 4];
                    info.mv_l1_8x8 = direct.mv_l1_per_8x8;
                    info.abs_mvd_l0_x = [0; 16];
                    info.abs_mvd_l0_y = [0; 16];
                    info.abs_mvd_l1_x = [0; 16];
                    info.abs_mvd_l1_y = [0; 16];
                } else if let Some((cells, mv0s, mv1s)) = mixed_choice {
                    // Round-475 — mixed B_8x8 per-cell grid update.
                    let mut ref_l0 = [-1i32; 4];
                    let mut ref_l1 = [-1i32; 4];
                    let mut mv_l0_arr = [Mv::ZERO; 4];
                    let mut mv_l1_arr = [Mv::ZERO; 4];
                    for c in 0..4usize {
                        match cells[c] {
                            BSubMbCell::Direct => {
                                ref_l0[c] = direct.ref_idx_l0;
                                ref_l1[c] = direct.ref_idx_l1;
                                mv_l0_arr[c] = direct.mv_l0_per_8x8[c];
                                mv_l1_arr[c] = direct.mv_l1_per_8x8[c];
                            }
                            BSubMbCell::L0 => {
                                ref_l0[c] = 0;
                                mv_l0_arr[c] = mv0s[c];
                            }
                            BSubMbCell::L1 => {
                                ref_l1[c] = 0;
                                mv_l1_arr[c] = mv1s[c];
                            }
                            BSubMbCell::Bi => {
                                ref_l0[c] = 0;
                                ref_l1[c] = 0;
                                mv_l0_arr[c] = mv0s[c];
                                mv_l1_arr[c] = mv1s[c];
                            }
                        }
                    }
                    info.ref_idx_l0_8x8 = ref_l0;
                    info.mv_l0_8x8 = mv_l0_arr;
                    info.ref_idx_l1_8x8 = ref_l1;
                    info.mv_l1_8x8 = mv_l1_arr;
                    // Per-4x4 |mvd| layout. Cell c covers blocks {4c..4c+3}
                    // in §6.4.3 raster-Z order (cell groups by 8x8).
                    let mut abs_mvd_l0_x = [0u32; 16];
                    let mut abs_mvd_l0_y = [0u32; 16];
                    let mut abs_mvd_l1_x = [0u32; 16];
                    let mut abs_mvd_l1_y = [0u32; 16];
                    for c in 0..4usize {
                        let ax_l0 = mixed_per_cell_mvd_l0_x[c].unsigned_abs();
                        let ay_l0 = mixed_per_cell_mvd_l0_y[c].unsigned_abs();
                        let ax_l1 = mixed_per_cell_mvd_l1_x[c].unsigned_abs();
                        let ay_l1 = mixed_per_cell_mvd_l1_y[c].unsigned_abs();
                        for sub in 0..4usize {
                            let blkz = c * 4 + sub;
                            abs_mvd_l0_x[blkz] = ax_l0;
                            abs_mvd_l0_y[blkz] = ay_l0;
                            abs_mvd_l1_x[blkz] = ax_l1;
                            abs_mvd_l1_y[blkz] = ay_l1;
                        }
                    }
                    info.abs_mvd_l0_x = abs_mvd_l0_x;
                    info.abs_mvd_l0_y = abs_mvd_l0_y;
                    info.abs_mvd_l1_x = abs_mvd_l1_x;
                    info.abs_mvd_l1_y = abs_mvd_l1_y;
                } else if let Some((shape, mode_a, mode_b, mv0_a, mv1_a, mv0_b, mv1_b)) =
                    partition_choice
                {
                    // Per-partition per-8x8 MV / ref / |mvd| layout.
                    // 16x8: 8x8 #0/#1 = top, #2/#3 = bottom.
                    // 8x16: 8x8 #0/#2 = left, #1/#3 = right.
                    let (cell_a_idx, cell_b_idx): ([usize; 2], [usize; 2]) = match shape {
                        PartitionShape::P16x8 => ([0, 1], [2, 3]),
                        PartitionShape::P8x16 => ([0, 2], [1, 3]),
                    };
                    let mut ref_l0 = [-1i32; 4];
                    let mut ref_l1 = [-1i32; 4];
                    let mut mv_l0_arr = [Mv::ZERO; 4];
                    let mut mv_l1_arr = [Mv::ZERO; 4];
                    for &i in &cell_a_idx {
                        if mode_a.uses_l0() {
                            ref_l0[i] = 0;
                            mv_l0_arr[i] = mv0_a;
                        }
                        if mode_a.uses_l1() {
                            ref_l1[i] = 0;
                            mv_l1_arr[i] = mv1_a;
                        }
                    }
                    for &i in &cell_b_idx {
                        if mode_b.uses_l0() {
                            ref_l0[i] = 0;
                            mv_l0_arr[i] = mv0_b;
                        }
                        if mode_b.uses_l1() {
                            ref_l1[i] = 0;
                            mv_l1_arr[i] = mv1_b;
                        }
                    }
                    info.ref_idx_l0_8x8 = ref_l0;
                    info.mv_l0_8x8 = mv_l0_arr;
                    info.ref_idx_l1_8x8 = ref_l1;
                    info.mv_l1_8x8 = mv_l1_arr;
                    // |mvd| arrays — coarsely set per 8x8 quadrant. The
                    // 4x4 layout below mirrors the 8x8 → 4x4 fan-out
                    // (each 8x8 cell covers a 2x2 block of 4x4s in
                    // raster Z-order). For the |mvd|-sum neighbour
                    // calculation we only ever read index 0 (top-left
                    // 4x4 of left/above MB), so the partition layout
                    // matters: top-left 4x4 → cell 0.
                    let abs_l0_x_a: u32 = part_mvd_l0_x[0].unsigned_abs();
                    let abs_l0_y_a: u32 = part_mvd_l0_y[0].unsigned_abs();
                    let abs_l1_x_a: u32 = part_mvd_l1_x[0].unsigned_abs();
                    let abs_l1_y_a: u32 = part_mvd_l1_y[0].unsigned_abs();
                    let abs_l0_x_b: u32 = part_mvd_l0_x[1].unsigned_abs();
                    let abs_l0_y_b: u32 = part_mvd_l0_y[1].unsigned_abs();
                    let abs_l1_x_b: u32 = part_mvd_l1_x[1].unsigned_abs();
                    let abs_l1_y_b: u32 = part_mvd_l1_y[1].unsigned_abs();
                    let mut abs_mvd_l0_x = [0u32; 16];
                    let mut abs_mvd_l0_y = [0u32; 16];
                    let mut abs_mvd_l1_x = [0u32; 16];
                    let mut abs_mvd_l1_y = [0u32; 16];
                    for blkz in 0..16usize {
                        let (bx, by) = LUMA_4X4_BLK[blkz];
                        let cell = (by / 2) * 2 + (bx / 2);
                        let in_a = cell_a_idx.contains(&cell);
                        if in_a {
                            abs_mvd_l0_x[blkz] = abs_l0_x_a;
                            abs_mvd_l0_y[blkz] = abs_l0_y_a;
                            abs_mvd_l1_x[blkz] = abs_l1_x_a;
                            abs_mvd_l1_y[blkz] = abs_l1_y_a;
                        } else {
                            abs_mvd_l0_x[blkz] = abs_l0_x_b;
                            abs_mvd_l0_y[blkz] = abs_l0_y_b;
                            abs_mvd_l1_x[blkz] = abs_l1_x_b;
                            abs_mvd_l1_y[blkz] = abs_l1_y_b;
                        }
                    }
                    info.abs_mvd_l0_x = abs_mvd_l0_x;
                    info.abs_mvd_l0_y = abs_mvd_l0_y;
                    info.abs_mvd_l1_x = abs_mvd_l1_x;
                    info.abs_mvd_l1_y = abs_mvd_l1_y;
                } else {
                    if uses_l0_explicit_16x16 {
                        info.ref_idx_l0_8x8 = [0; 4];
                        info.mv_l0_8x8 = [mv_l0; 4];
                        info.abs_mvd_l0_x = [mvd_l0_x.unsigned_abs(); 16];
                        info.abs_mvd_l0_y = [mvd_l0_y.unsigned_abs(); 16];
                    } else {
                        info.ref_idx_l0_8x8 = [-1; 4];
                        info.mv_l0_8x8 = [Mv::ZERO; 4];
                        info.abs_mvd_l0_x = [0; 16];
                        info.abs_mvd_l0_y = [0; 16];
                    }
                    if uses_l1_explicit_16x16 {
                        info.ref_idx_l1_8x8 = [0; 4];
                        info.mv_l1_8x8 = [mv_l1; 4];
                        info.abs_mvd_l1_x = [mvd_l1_x.unsigned_abs(); 16];
                        info.abs_mvd_l1_y = [mvd_l1_y.unsigned_abs(); 16];
                    } else {
                        info.ref_idx_l1_8x8 = [-1; 4];
                        info.mv_l1_8x8 = [Mv::ZERO; 4];
                        info.abs_mvd_l1_x = [0; 16];
                        info.abs_mvd_l1_y = [0; 16];
                    }
                }

                // Pick a representative L0 MV for the deblocker fallback
                // (legacy 16x16 path). The partition / direct_per_8x8
                // paths fill `mv_l0_arr` per-4x4 above and ignore this.
                let dbl_mv_l0 = if is_direct {
                    direct.mv_l0()
                } else if is_direct_per_8x8 {
                    direct.mv_l0_per_8x8[0]
                } else if let Some((cells, mv0s, _)) = mixed_choice {
                    // Top-left cell (idx 0) is the representative.
                    match cells[0] {
                        BSubMbCell::Direct => direct.mv_l0_per_8x8[0],
                        BSubMbCell::L0 | BSubMbCell::Bi => mv0s[0],
                        BSubMbCell::L1 => Mv::ZERO,
                    }
                } else if let Some((_, mode_a, _, mv0_a, _, _, _)) = partition_choice {
                    if mode_a.uses_l0() { mv0_a } else { Mv::ZERO }
                } else if uses_l0_explicit_16x16 {
                    mv_l0
                } else {
                    Mv::ZERO
                };
                let mv_l0_t = (
                    dbl_mv_l0.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    dbl_mv_l0.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                );

                let cb_ac_per4x4: [bool; 4] = std::array::from_fn(|i| {
                    cbp_chroma == 2 && cb_ac_scan[i].iter().any(|&v| v != 0)
                });
                let cr_ac_per4x4: [bool; 4] = std::array::from_fn(|i| {
                    cbp_chroma == 2 && cr_ac_scan[i].iter().any(|&v| v != 0)
                });

                // §8.7 deblock — per-4x4 MV + per-8x8 ref / POC arrays.
                // For partition modes (16x8 / 8x16) each half carries its
                // own MV / ref; the §8.7.2.1 bS derivation reads these
                // per-block values, so the encoder's deblock state must
                // mirror what the decoder will compute (else internal
                // partition boundaries get the wrong filter strength).
                // For B_8x8 + all-Direct each 8x8 quadrant carries the
                // §8.4.1.2.2 derivation's per-quadrant (mvL0, mvL1).
                let (mv_l0_arr, ref_idx_l0_arr, ref_poc_l0_arr): (
                    [(i16, i16); 16],
                    [i8; 4],
                    [i32; 4],
                ) = if is_direct_per_8x8 {
                    let l0_used = direct.ref_idx_l0 >= 0;
                    let mut mvs = [(0i16, 0i16); 16];
                    let mut refs = [-1i8; 4];
                    let mut pocs = [i32::MIN; 4];
                    if l0_used {
                        for blk in 0..16usize {
                            let (bx, by) = LUMA_4X4_BLK[blk];
                            let q = (by / 2) * 2 + (bx / 2);
                            let mv = direct.mv_l0_per_8x8[q];
                            mvs[blk] = (
                                mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                                mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            );
                        }
                        for q in 0..4 {
                            refs[q] = direct.ref_idx_l0.clamp(i8::MIN as i32, i8::MAX as i32) as i8;
                            pocs[q] = 0;
                        }
                    }
                    (mvs, refs, pocs)
                } else if let Some((cells, mv0s, _)) = mixed_choice {
                    // Round-475 mixed B_8x8 — per-cell L0 MV / ref / poc.
                    let mut mvs = [(0i16, 0i16); 16];
                    let mut refs = [-1i8; 4];
                    let mut pocs = [i32::MIN; 4];
                    for c in 0..4usize {
                        let (mv, ref_idx, poc) = match cells[c] {
                            BSubMbCell::Direct => (
                                direct.mv_l0_per_8x8[c],
                                direct.ref_idx_l0,
                                if direct.ref_idx_l0 >= 0 { 0 } else { i32::MIN },
                            ),
                            BSubMbCell::L0 | BSubMbCell::Bi => (mv0s[c], 0, 0),
                            BSubMbCell::L1 => (Mv::ZERO, -1, i32::MIN),
                        };
                        let mvt = (
                            mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        );
                        for sub in 0..4usize {
                            mvs[c * 4 + sub] = mvt;
                        }
                        refs[c] = ref_idx.clamp(i8::MIN as i32, i8::MAX as i32) as i8;
                        pocs[c] = poc;
                    }
                    (mvs, refs, pocs)
                } else if let Some((shape, mode_a, mode_b, mv0_a, _, mv0_b, _)) = partition_choice {
                    let used_a = mode_a.uses_l0();
                    let used_b = mode_b.uses_l0();
                    let mv_a_t = (
                        mv0_a.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        mv0_a.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    );
                    let mv_b_t = (
                        mv0_b.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        mv0_b.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    );
                    let mut mvs = [(0i16, 0i16); 16];
                    let mut refs = [-1i8; 4];
                    let mut pocs = [i32::MIN; 4];
                    match shape {
                        PartitionShape::P16x8 => {
                            for (blk, slot) in mvs.iter_mut().enumerate() {
                                let (_bx, by) = LUMA_4X4_BLK[blk];
                                *slot = if by < 2 {
                                    if used_a { mv_a_t } else { (0, 0) }
                                } else if used_b {
                                    mv_b_t
                                } else {
                                    (0, 0)
                                };
                            }
                            refs[0] = if used_a { 0 } else { -1 };
                            refs[1] = if used_a { 0 } else { -1 };
                            refs[2] = if used_b { 0 } else { -1 };
                            refs[3] = if used_b { 0 } else { -1 };
                            pocs[0] = if used_a { 0 } else { i32::MIN };
                            pocs[1] = if used_a { 0 } else { i32::MIN };
                            pocs[2] = if used_b { 0 } else { i32::MIN };
                            pocs[3] = if used_b { 0 } else { i32::MIN };
                        }
                        PartitionShape::P8x16 => {
                            for (blk, slot) in mvs.iter_mut().enumerate() {
                                let (bx, _by) = LUMA_4X4_BLK[blk];
                                *slot = if bx < 2 {
                                    if used_a { mv_a_t } else { (0, 0) }
                                } else if used_b {
                                    mv_b_t
                                } else {
                                    (0, 0)
                                };
                            }
                            refs[0] = if used_a { 0 } else { -1 };
                            refs[2] = if used_a { 0 } else { -1 };
                            refs[1] = if used_b { 0 } else { -1 };
                            refs[3] = if used_b { 0 } else { -1 };
                            pocs[0] = if used_a { 0 } else { i32::MIN };
                            pocs[2] = if used_a { 0 } else { i32::MIN };
                            pocs[1] = if used_b { 0 } else { i32::MIN };
                            pocs[3] = if used_b { 0 } else { i32::MIN };
                        }
                    }
                    (mvs, refs, pocs)
                } else if uses_l0_explicit_16x16 || (is_direct && direct.ref_idx_l0 >= 0) {
                    // B_L0 / B_Bi 16x16, or a direct macroblock whose
                    // derivation uses list 0.
                    ([mv_l0_t; 16], [0; 4], [0; 4])
                } else {
                    // List 0 not used (B_L1_16x16, or direct from list
                    // 1 only): §8.7.2.1 compares the references and
                    // vectors actually used.
                    ([(0, 0); 16], [-1; 4], [i32::MIN; 4])
                };
                let (mv_l1_arr, ref_idx_l1_arr, ref_poc_l1_arr): (
                    [(i16, i16); 16],
                    [i8; 4],
                    [i32; 4],
                ) = if is_direct_per_8x8 {
                    let l1_used = direct.ref_idx_l1 >= 0;
                    let mut mvs = [(0i16, 0i16); 16];
                    let mut refs = [-1i8; 4];
                    let mut pocs = [i32::MIN; 4];
                    if l1_used {
                        for blk in 0..16usize {
                            let (bx, by) = LUMA_4X4_BLK[blk];
                            let q = (by / 2) * 2 + (bx / 2);
                            let mv = direct.mv_l1_per_8x8[q];
                            mvs[blk] = (
                                mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                                mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            );
                        }
                        for q in 0..4 {
                            refs[q] = direct.ref_idx_l1.clamp(i8::MIN as i32, i8::MAX as i32) as i8;
                            pocs[q] = 1000;
                        }
                    }
                    (mvs, refs, pocs)
                } else if let Some((cells, _, mv1s)) = mixed_choice {
                    // Round-475 mixed B_8x8 — per-cell L1 MV / ref / poc.
                    let mut mvs = [(0i16, 0i16); 16];
                    let mut refs = [-1i8; 4];
                    let mut pocs = [i32::MIN; 4];
                    for c in 0..4usize {
                        let (mv, ref_idx, poc) = match cells[c] {
                            BSubMbCell::Direct => (
                                direct.mv_l1_per_8x8[c],
                                direct.ref_idx_l1,
                                if direct.ref_idx_l1 >= 0 {
                                    1000
                                } else {
                                    i32::MIN
                                },
                            ),
                            BSubMbCell::L1 | BSubMbCell::Bi => (mv1s[c], 0, 1000),
                            BSubMbCell::L0 => (Mv::ZERO, -1, i32::MIN),
                        };
                        let mvt = (
                            mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        );
                        for sub in 0..4usize {
                            mvs[c * 4 + sub] = mvt;
                        }
                        refs[c] = ref_idx.clamp(i8::MIN as i32, i8::MAX as i32) as i8;
                        pocs[c] = poc;
                    }
                    (mvs, refs, pocs)
                } else if let Some((shape, mode_a, mode_b, _, mv1_a, _, mv1_b)) = partition_choice {
                    let used_a = mode_a.uses_l1();
                    let used_b = mode_b.uses_l1();
                    let mv_a_t = (
                        mv1_a.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        mv1_a.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    );
                    let mv_b_t = (
                        mv1_b.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        mv1_b.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    );
                    let mut mvs = [(0i16, 0i16); 16];
                    let mut refs = [-1i8; 4];
                    let mut pocs = [i32::MIN; 4];
                    match shape {
                        PartitionShape::P16x8 => {
                            for (blk, slot) in mvs.iter_mut().enumerate() {
                                let (_bx, by) = LUMA_4X4_BLK[blk];
                                *slot = if by < 2 {
                                    if used_a { mv_a_t } else { (0, 0) }
                                } else if used_b {
                                    mv_b_t
                                } else {
                                    (0, 0)
                                };
                            }
                            refs[0] = if used_a { 0 } else { -1 };
                            refs[1] = if used_a { 0 } else { -1 };
                            refs[2] = if used_b { 0 } else { -1 };
                            refs[3] = if used_b { 0 } else { -1 };
                            pocs[0] = if used_a { 1000 } else { i32::MIN };
                            pocs[1] = if used_a { 1000 } else { i32::MIN };
                            pocs[2] = if used_b { 1000 } else { i32::MIN };
                            pocs[3] = if used_b { 1000 } else { i32::MIN };
                        }
                        PartitionShape::P8x16 => {
                            for (blk, slot) in mvs.iter_mut().enumerate() {
                                let (bx, _by) = LUMA_4X4_BLK[blk];
                                *slot = if bx < 2 {
                                    if used_a { mv_a_t } else { (0, 0) }
                                } else if used_b {
                                    mv_b_t
                                } else {
                                    (0, 0)
                                };
                            }
                            refs[0] = if used_a { 0 } else { -1 };
                            refs[2] = if used_a { 0 } else { -1 };
                            refs[1] = if used_b { 0 } else { -1 };
                            refs[3] = if used_b { 0 } else { -1 };
                            pocs[0] = if used_a { 1000 } else { i32::MIN };
                            pocs[2] = if used_a { 1000 } else { i32::MIN };
                            pocs[1] = if used_b { 1000 } else { i32::MIN };
                            pocs[3] = if used_b { 1000 } else { i32::MIN };
                        }
                    }
                    (mvs, refs, pocs)
                } else if uses_l1_explicit_16x16 || (is_direct && direct.ref_idx_l1 >= 0) {
                    // B_L1 / B_Bi 16x16, or a direct macroblock whose
                    // derivation uses list 1.
                    let mv = if is_direct { direct.mv_l1() } else { mv_l1 };
                    let mv_t = (
                        mv.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        mv.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    );
                    ([mv_t; 16], [0; 4], [1000; 4])
                } else {
                    ([(0, 0); 16], [-1; 4], [i32::MIN; 4])
                };

                mb_dbl[mb_addr] = MbDeblockInfo {
                    is_intra: false,
                    // §7.4.5 chain: chain_qp equals qp_y when this MB
                    // coded a residual (delta emitted above), else the
                    // inherited predecessor QP — the value the
                    // decoder's §8.7 deblock will use.
                    qp_y: chain_qp,
                    luma_nonzero_4x4: luma_nz_mask_from_blocks(&blk_has_nz),
                    chroma_nonzero_4x4: chroma_nz_mask_from_blocks(&cb_ac_per4x4, &cr_ac_per4x4),
                    mv_l0: mv_l0_arr,
                    ref_idx_l0: ref_idx_l0_arr,
                    ref_poc_l0: ref_poc_l0_arr,
                    mv_l1: mv_l1_arr,
                    ref_idx_l1: ref_idx_l1_arr,
                    ref_poc_l1: ref_poc_l1_arr,
                    transform_size_8x8_flag: transform_size_8x8,
                    is_intra_4x4: false,
                };

                let is_last = mb_x + 1 == width_mbs && mb_y + 1 == height_mbs;
                encode_end_of_slice_flag(&mut cabac, is_last);
            }
        }

        let cabac_payload = cabac.finish();
        let mut slice_rbsp = sw.into_bytes();
        slice_rbsp.extend_from_slice(&cabac_payload);
        // nal_ref_idc = 0 (non-reference B).
        stream.extend_from_slice(&build_nal_unit(0, NalUnitType::SliceNonIdr, &slice_rbsp));

        // Picture-level deblocking (skipped at 4:4:4 — disabled in the
        // slice header, mirroring encode_idr_cabac).
        if cfg.chroma_format_idc != 3 {
            crate::encoder::deblock::deblock_recon_with_chroma_array_type(
                cfg.width,
                cfg.height,
                chroma_w as u32,
                chroma_h as u32,
                &mut recon_y,
                &mut recon_u,
                &mut recon_v,
                &mb_dbl,
                0,
                cfg.width / 16,
                cfg.height / 16,
                cfg.chroma_format_idc,
            );
        }

        let n_parts = width_mbs * height_mbs * 4;
        let partition_mvs = vec![
            FrameRefPartitionMv {
                mv_l0: (0, 0),
                ref_idx_l0: 0,
                is_intra: false,
            };
            n_parts
        ];

        EncodedB {
            annex_b: stream,
            recon_y,
            recon_u,
            recon_v,
            recon_width: cfg.width,
            recon_height: cfg.height,
            frame_num,
            pic_order_cnt_lsb,
            partition_mvs,
            i8x8_mb_count,
        }
    }
}

// ---------------------------------------------------------------------------
// Inter helpers (luma + chroma predictor build using the spec's
// interpolation primitives).
// ---------------------------------------------------------------------------

/// Round-391 — emit one inter MB's **luma** residual (shared by the
/// multi-format P and B CABAC paths). 4x4 blocks go out as blockCat-2
/// with explicit CBF; 8x8 quadrants as blockCat-5 with CBF suppressed
/// at ChromaArrayType != 3 and explicitly coded (§9.3.3.1.1.9 cat-5
/// cond terms) at 4:4:4. Folds the CBF values into the grid slots for
/// downstream neighbour reads.
#[allow(clippy::too_many_arguments)]
fn emit_inter_luma_residual_cabac(
    cabac: &mut CabacEncoder,
    ctxs: &mut CabacContexts,
    grid: &mut CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    chroma_format_idc: u32,
    transform_size_8x8: bool,
    cbp_luma: u8,
    luma_blocks: &[[i32; 16]; 16],
    scan8_blocks: &[[i32; 64]; 4],
) {
    let cbf_coded_444 = chroma_format_idc == 3;
    if transform_size_8x8 {
        for blk8 in 0..4usize {
            if (cbp_luma >> blk8) & 1 == 1 {
                let (ca, cb) = if cbf_coded_444 {
                    let cur = grid.at(mb_x, mb_y).clone();
                    let (a, b) =
                        cbf_neighbour_8x8(grid, mb_x, mb_y, &cur, false, BlockType::Luma8x8, blk8);
                    (Some(a), Some(b))
                } else {
                    (None, None)
                };
                let coded = encode_residual_block_cabac(
                    cabac,
                    ctxs,
                    BlockType::Luma8x8,
                    &scan8_blocks[blk8],
                    64,
                    ca,
                    cb,
                    !cbf_coded_444,
                    1,
                );
                for sub in 0..4usize {
                    grid.at_mut(mb_x, mb_y).cbf_luma_4x4[blk8 * 4 + sub] = coded;
                }
            }
        }
    } else {
        for blk8 in 0..4u8 {
            if (cbp_luma >> blk8) & 1 == 1 {
                for sub in 0..4u8 {
                    let blkz = (blk8 * 4 + sub) as usize;
                    let cur = grid.at(mb_x, mb_y).clone();
                    let (ca, cb) = cbf_neighbour_luma_ac(
                        grid,
                        mb_x,
                        mb_y,
                        &cur,
                        false,
                        BlockType::Luma4x4,
                        blkz as u8,
                    );
                    let coded = encode_residual_block_cabac(
                        cabac,
                        ctxs,
                        BlockType::Luma4x4,
                        &luma_blocks[blkz],
                        16,
                        Some(ca),
                        Some(cb),
                        false,
                        1,
                    );
                    grid.at_mut(mb_x, mb_y).cbf_luma_4x4[blkz] = coded;
                }
            }
        }
    }
}

/// Round-391 — emit one inter MB's **chroma** residual for any chroma
/// format (shared by the multi-format P and B CABAC paths):
///   * 4:2:0 / 4:2:2 — ChromaDCLevel (4 / 8 coefficients, NumC8x8-aware
///     eq. (9-22) contexts) + per-plane ChromaACLevel blocks.
///   * 4:4:4 — §7.3.5.3 chroma coded like luma: blockCat-9/13 8x8
///     residuals (explicit CBF) under transform_size_8x8, blockCat-8/12
///     full 4x4 residuals otherwise, gated by the shared cbp_luma.
#[allow(clippy::too_many_arguments)]
fn emit_inter_chroma_residual_cabac(
    cabac: &mut CabacEncoder,
    ctxs: &mut CabacContexts,
    grid: &mut CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    chroma_format_idc: u32,
    transform_size_8x8: bool,
    cbp_luma: u8,
    cbp_chroma: u8,
    cb_dc: &[i32],
    cr_dc: &[i32],
    cb_ac: &[[i32; 16]],
    cr_ac: &[[i32; 16]],
    cb444: &InterLumaForward,
    cr444: &InterLumaForward,
    cb444_scan8: &[[i32; 64]; 4],
    cr444_scan8: &[[i32; 64]; 4],
) {
    if chroma_format_idc == 3 {
        for (is_cr, fwd, scan8, blk8_type, blk4_type) in [
            (
                false,
                cb444,
                cb444_scan8,
                BlockType::Cb8x8,
                BlockType::CbLuma4x4,
            ),
            (
                true,
                cr444,
                cr444_scan8,
                BlockType::Cr8x8,
                BlockType::CrLuma4x4,
            ),
        ] {
            if transform_size_8x8 {
                for blk8 in 0..4usize {
                    if (cbp_luma >> blk8) & 1 == 1 {
                        let cur = grid.at(mb_x, mb_y).clone();
                        let (a, b) =
                            cbf_neighbour_8x8(grid, mb_x, mb_y, &cur, false, blk8_type, blk8);
                        let coded = encode_residual_block_cabac(
                            cabac,
                            ctxs,
                            blk8_type,
                            &scan8[blk8],
                            64,
                            Some(a),
                            Some(b),
                            false,
                            1,
                        );
                        let info = grid.at_mut(mb_x, mb_y);
                        for sub in 0..4usize {
                            if is_cr {
                                info.cbf_cr_ac_444[blk8 * 4 + sub] = coded;
                            } else {
                                info.cbf_cb_ac_444[blk8 * 4 + sub] = coded;
                            }
                        }
                    }
                }
            } else {
                for blk8 in 0..4u8 {
                    if (cbp_luma >> blk8) & 1 == 1 {
                        for sub in 0..4u8 {
                            let blkz = (blk8 * 4 + sub) as usize;
                            let cur = grid.at(mb_x, mb_y).clone();
                            let (ca, cb) = cbf_neighbour_luma_ac(
                                grid, mb_x, mb_y, &cur, false, blk4_type, blkz as u8,
                            );
                            let coded = encode_residual_block_cabac(
                                cabac,
                                ctxs,
                                blk4_type,
                                &fwd.levels_scan[blkz],
                                16,
                                Some(ca),
                                Some(cb),
                                false,
                                1,
                            );
                            let info = grid.at_mut(mb_x, mb_y);
                            if is_cr {
                                info.cbf_cr_ac_444[blkz] = coded;
                            } else {
                                info.cbf_cb_ac_444[blkz] = coded;
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    // 4:0:0 — no chroma residual syntax at all (§7.3.5.3).
    if chroma_format_idc == 0 {
        return;
    }
    // 4:2:0 / 4:2:2.
    let num_c8x8: u32 = if chroma_format_idc == 2 { 2 } else { 1 };
    let n_dc = (4 * num_c8x8) as usize;
    if cbp_chroma > 0 {
        let (cb_a, cb_b) = cbf_neighbour_mb_level(grid, mb_x, mb_y, false, CbfPlane::CbDc);
        let cb_dc_coded = encode_residual_block_cabac(
            cabac,
            ctxs,
            BlockType::ChromaDc,
            &cb_dc[..n_dc],
            n_dc as u32,
            Some(cb_a),
            Some(cb_b),
            false,
            num_c8x8,
        );
        grid.at_mut(mb_x, mb_y).cbf_cb_dc = cb_dc_coded;
        let (cr_a, cr_b) = cbf_neighbour_mb_level(grid, mb_x, mb_y, false, CbfPlane::CrDc);
        let cr_dc_coded = encode_residual_block_cabac(
            cabac,
            ctxs,
            BlockType::ChromaDc,
            &cr_dc[..n_dc],
            n_dc as u32,
            Some(cr_a),
            Some(cr_b),
            false,
            num_c8x8,
        );
        grid.at_mut(mb_x, mb_y).cbf_cr_dc = cr_dc_coded;
    }
    if cbp_chroma == 2 {
        for (is_cr, ac) in [(false, cb_ac), (true, cr_ac)] {
            for blk in 0..n_dc {
                let cur = grid.at(mb_x, mb_y).clone();
                let (ca, cb) = cbf_neighbour_chroma_ac(
                    grid,
                    mb_x,
                    mb_y,
                    &cur,
                    false,
                    blk as u8,
                    is_cr,
                    chroma_format_idc,
                );
                let coded = encode_residual_block_cabac(
                    cabac,
                    ctxs,
                    BlockType::ChromaAc,
                    &ac[blk][..15],
                    15,
                    Some(ca),
                    Some(cb),
                    false,
                    num_c8x8,
                );
                let info = grid.at_mut(mb_x, mb_y);
                if is_cr {
                    info.cbf_cr_ac[blk] = coded;
                } else {
                    info.cbf_cb_ac[blk] = coded;
                }
            }
        }
    }
}

pub(super) fn build_inter_pred_luma_local(
    ref_y: &[u8],
    ref_w: u32,
    ref_h: u32,
    mb_x: usize,
    mb_y: usize,
    mv: Mv,
) -> [i32; 256] {
    let stride = ref_w as usize;
    let h = ref_h as usize;
    let mv_int_x = mv.x >> 2;
    let mv_int_y = mv.y >> 2;
    let x_frac = (mv.x & 3) as u8;
    let y_frac = (mv.y & 3) as u8;
    let int_x = (mb_x * 16) as i32 + mv_int_x;
    let int_y = (mb_y * 16) as i32 + mv_int_y;
    let mut dst = [0i32; 256];
    super::refwin::luma_from_plane(
        ref_y, stride, stride, h, int_x, int_y, x_frac, y_frac, 16, 16, &mut dst, 16,
    );
    dst
}

/// §8.4.1.4 / §8.4.2.2.2 — 4:2:2 chroma predictor for one 8x16 MB
/// tile. Horizontal is subsampled like 4:2:0; vertical is full height,
/// so the 1/8-pel chroma MV is `mvC.y = mvL.y * 2` (mvL in 1/4-pel).
pub(super) fn build_inter_pred_chroma_local_422(
    ref_c: &[u8],
    ref_cw: u32,
    ref_ch: u32,
    mb_x: usize,
    mb_y: usize,
    mv: Mv,
) -> [i32; 128] {
    let stride = ref_cw as usize;
    let h = ref_ch as usize;
    let mv_cx = mv.x;
    let mv_cy = mv.y * 2;
    let int_x = (mb_x * 8) as i32 + (mv_cx >> 3);
    let int_y = (mb_y * 16) as i32 + (mv_cy >> 3);
    let x_frac = (mv_cx & 7) as u8;
    let y_frac = (mv_cy & 7) as u8;
    let mut dst = [0i32; 128];
    super::refwin::chroma_from_plane(
        ref_c, stride, stride, h, int_x, int_y, x_frac, y_frac, 8, 16, &mut dst, 8,
    );
    dst
}

pub(super) fn build_inter_pred_chroma_local(
    ref_c: &[u8],
    ref_cw: u32,
    ref_ch: u32,
    mb_x: usize,
    mb_y: usize,
    mv: Mv,
) -> [i32; 64] {
    let stride = ref_cw as usize;
    let h = ref_ch as usize;
    let int_x = (mb_x * 8) as i32 + (mv.x >> 3);
    let int_y = (mb_y * 8) as i32 + (mv.y >> 3);
    let x_frac = (mv.x & 7) as u8;
    let y_frac = (mv.y & 7) as u8;
    let mut dst = [0i32; 64];
    super::refwin::chroma_from_plane(
        ref_c, stride, stride, h, int_x, int_y, x_frac, y_frac, 8, 8, &mut dst, 8,
    );
    dst
}

#[allow(clippy::type_complexity)]
pub(super) fn encode_chroma_inter_420(
    frame_c: &[u8],
    pred: &[i32; 64],
    chroma_w: usize,
    mb_x: usize,
    mb_y: usize,
    qp_c: i32,
    w4: &[i32; 16],
) -> (
    [i32; 4],
    [[i32; 16]; 4],
    [[i32; 16]; 4],
    bool,
    bool,
    [i32; 64],
) {
    let mut residual = [0i32; 64];
    for j in 0..8usize {
        for i in 0..8usize {
            let s = frame_c[(mb_y * 8 + j) * chroma_w + (mb_x * 8 + i)] as i32;
            residual[j * 8 + i] = s - pred[j * 8 + i];
        }
    }
    let mut blocks = [[0i32; 16]; 4];
    for blk in 0..4usize {
        let bx = blk % 2;
        let by = blk / 2;
        let mut block = [0i32; 16];
        for j in 0..4 {
            for i in 0..4 {
                block[j * 4 + i] = residual[(by * 4 + j) * 8 + bx * 4 + i];
            }
        }
        blocks[blk] = forward_core_4x4(&block);
    }
    let dc_in = [blocks[0][0], blocks[1][0], blocks[2][0], blocks[3][0]];
    let dc_had = forward_hadamard_2x2(&dc_in);
    let dc_levels = quantize_chroma_dc_w(&dc_had, qp_c, false, w4[0]);
    let mut ac_scan = [[0i32; 16]; 4];
    let mut ac_quant = [[0i32; 16]; 4];
    let mut any_ac_nz = false;
    for blk in 0..4usize {
        let z = quantize_4x4_ac_w(&blocks[blk], qp_c, false, w4);
        ac_quant[blk] = z;
        let s = zigzag_scan_4x4_ac(&z);
        ac_scan[blk] = s;
        if s.iter().any(|&v| v != 0) {
            any_ac_nz = true;
        }
    }
    let any_dc_nz = dc_levels.iter().any(|&v| v != 0);
    let inv_dc = inverse_hadamard_chroma_dc_420(&dc_levels, qp_c, w4, 8).unwrap();
    let mut recon_res = [0i32; 64];
    for blk in 0..4usize {
        let bx = blk % 2;
        let by = blk / 2;
        let mut coeffs_in = ac_quant[blk];
        coeffs_in[0] = inv_dc[blk];
        let r = inverse_transform_4x4_dc_preserved(&coeffs_in, qp_c, w4, 8).unwrap();
        for j in 0..4 {
            for i in 0..4 {
                recon_res[(by * 4 + j) * 8 + bx * 4 + i] = r[j * 4 + i];
            }
        }
    }
    (
        dc_levels, ac_scan, ac_quant, any_dc_nz, any_ac_nz, recon_res,
    )
}

pub(super) fn chroma_residual_dc_only(dc: &[i32; 4], qp_c: i32, w4: &[i32; 16]) -> [i32; 64] {
    let inv_dc = inverse_hadamard_chroma_dc_420(dc, qp_c, w4, 8).unwrap();
    let mut out = [0i32; 64];
    for blk in 0..4usize {
        let bx = blk % 2;
        let by = blk / 2;
        let mut coeffs_in = [0i32; 16];
        coeffs_in[0] = inv_dc[blk];
        let r = inverse_transform_4x4_dc_preserved(&coeffs_in, qp_c, w4, 8).unwrap();
        for j in 0..4 {
            for i in 0..4 {
                out[(by * 4 + j) * 8 + bx * 4 + i] = r[j * 4 + i];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Round-33 — 4:4:4 chroma plane CABAC encode helper (used by encode_idr_cabac
// when chroma_format_idc == 3). Each chroma plane is coded "like luma" per
// §7.3.5.3 / §8.5.10: a 16-entry DC Hadamard block + 16 4x4 AC blocks in
// §6.4.3 raster-Z order, using the luma Intra_16x16 prediction mode.
// ---------------------------------------------------------------------------

/// Encode one 4:4:4 chroma plane (Cb or Cr) for an Intra_16x16 CABAC MB.
///
/// Returns `(dc_levels[16], ac_scan[16][16], ac_quant_raster[16][16],
///           any_ac_nz, recon_444[256])`.
///
/// `recon_c` contains the prior-MB recon (for predictor). After this call
/// the caller should write the 16x16 tile into the chroma recon buffer.
/// The tile is returned in `recon_444` already as pred+residual.
#[allow(clippy::type_complexity)]
fn encode_chroma_intra16x16_444(
    src_plane: &[u8],
    recon_c: &mut [u8],
    chroma_width: usize,
    chroma_height: usize,
    mb_x: usize,
    mb_y: usize,
    mode: I16x16Mode,
    qp_c: i32,
    trellis: bool,
    w4: &[i32; 16],
) -> (
    [i32; 16],
    [[i32; 16]; 16],
    [[i32; 16]; 16],
    bool,
    [i32; 256],
) {
    use crate::encoder::transform::{forward_core_4x4, forward_hadamard_4x4, quantize_luma_dc_w};
    use crate::transform::{inverse_hadamard_luma_dc_16x16, inverse_transform_4x4_dc_preserved};

    // (1) Predictor from chroma recon plane (treated like luma).
    let pred = predict_16x16(mode, recon_c, chroma_width, chroma_height, mb_x, mb_y)
        .unwrap_or([128i32; 256]);

    // (2) Residual.
    let mut residual = [0i32; 256];
    for j in 0..16usize {
        for i in 0..16usize {
            let s = src_plane[(mb_y * 16 + j) * chroma_width + (mb_x * 16 + i)] as i32;
            residual[j * 16 + i] = s - pred[j * 16 + i];
        }
    }

    // (3) Per-4x4 forward integer transform; pull DCs. Keep the
    // spatial-domain residual aside per block so the round-151 chroma
    // trellis refinement (§9.3.3.1.3) can run without recomputing
    // slices.
    let mut coeffs_4x4 = [[0i32; 16]; 16];
    let mut residual_4x4 = [[0i32; 16]; 16];
    for blk in 0..16usize {
        let bx = blk % 4;
        let by = blk / 4;
        let mut block = [0i32; 16];
        for j in 0..4 {
            for i in 0..4 {
                block[j * 4 + i] = residual[(by * 4 + j) * 16 + bx * 4 + i];
            }
        }
        residual_4x4[blk] = block;
        coeffs_4x4[blk] = forward_core_4x4(&block);
    }
    let mut dc_coeffs = [0i32; 16];
    for (blk, c) in coeffs_4x4.iter().enumerate() {
        let bx = blk % 4;
        let by = blk / 4;
        dc_coeffs[by * 4 + bx] = c[0];
    }
    let dc_t = forward_hadamard_4x4(&dc_coeffs);
    let dc_levels = quantize_luma_dc_w(&dc_t, qp_c, true, w4[0]);

    // (4) Per-block AC quantize (raster and scan order). Trellis
    // (round-151) refines each 4x4 with `skip_dc=true` so the §8.5.10
    // luma-style DC inverse Hadamard chain on the 4:4:4 chroma plane
    // stays bit-exact.
    let lambda_q16 = if trellis {
        crate::encoder::transform::trellis_lambda_q16(qp_c)
    } else {
        0
    };
    let mut ac_quant_raster = [[0i32; 16]; 16];
    let mut ac_scan = [[0i32; 16]; 16];
    let mut any_ac_nz = false;
    for blkz in 0..16usize {
        let (bx, by) = LUMA_4X4_BLK[blkz];
        let raster = by * 4 + bx;
        let mut z = quantize_4x4_ac_w(&coeffs_4x4[raster], qp_c, true, w4);
        if trellis && z.iter().any(|&v| v != 0) {
            z = crate::encoder::transform::trellis_refine_4x4_ac_dispatch(
                &residual_4x4[raster],
                &coeffs_4x4[raster],
                &z,
                qp_c,
                lambda_q16,
                true,
                2,
                crate::cabac_ctx::SliceKind::I,
                None,
            );
        }
        ac_quant_raster[raster] = z;
        ac_scan[blkz] = zigzag_scan_4x4_ac(&z);
        if ac_scan[blkz].iter().any(|&v| v != 0) {
            any_ac_nz = true;
        }
    }

    // (5) Inverse path → produce decoder-bit-exact recon tile.
    let inv_dc =
        inverse_hadamard_luma_dc_16x16(&dc_levels, qp_c, w4, 8).expect("4:4:4 chroma DC inverse");
    let mut recon_tile = [0i32; 256];
    #[allow(clippy::needless_range_loop)]
    for blk in 0..16usize {
        let bx = blk % 4;
        let by = blk / 4;
        let mut coeffs_in = if any_ac_nz {
            ac_quant_raster[blk]
        } else {
            [0i32; 16]
        };
        coeffs_in[0] = inv_dc[by * 4 + bx];
        let r = inverse_transform_4x4_dc_preserved(&coeffs_in, qp_c, w4, 8)
            .expect("4:4:4 chroma 4x4 inverse");
        for j in 0..4 {
            for i in 0..4 {
                let p = pred[(by * 4 + j) * 16 + bx * 4 + i];
                let px = mb_x * 16 + bx * 4 + i;
                let py = mb_y * 16 + by * 4 + j;
                let v = (p + r[j * 4 + i]).clamp(0, 255);
                recon_tile[(by * 4 + j) * 16 + bx * 4 + i] = v;
                recon_c[py * chroma_width + px] = v as u8;
            }
        }
    }

    (dc_levels, ac_scan, ac_quant_raster, any_ac_nz, recon_tile)
}

/// Emit a 4:4:4 chroma plane residual over CABAC (Cb or Cr).
///
/// The DC block uses `dc_block_type` (`CbIntra16x16Dc` or `CrIntra16x16Dc`).
/// The AC blocks use `ac_block_type` (`CbIntra16x16Ac` or `CrIntra16x16Ac`).
/// Returns `cbf_dc: bool` and `cbf_ac: [bool; 16]` for grid state updates.
#[allow(clippy::too_many_arguments)]
fn emit_444_chroma_plane_cabac(
    cabac: &mut CabacEncoder,
    ctxs: &mut CabacContexts,
    grid: &mut CabacEncGrid,
    mb_x: usize,
    mb_y: usize,
    dc_levels: &[i32; 16],
    ac_scan: &[[i32; 16]; 16],
    cbp_luma: u8,
    dc_block_type: BlockType,
    ac_block_type: BlockType,
) -> (bool, [bool; 16]) {
    // The CBF neighbour for the DC block uses the correct chroma-DC plane.
    // §9.3.3.1.1.9 Table 9-40: CbIntra16x16Dc → blockCat 6, CrIntra16x16Dc → blockCat 9.
    // For the DC context we derive from the appropriate neighbour cbf_cb_dc / cbf_cr_dc.
    let dc_plane = match dc_block_type {
        BlockType::CrIntra16x16Dc => CbfPlane::CrDc,
        _ => CbfPlane::CbDc,
    };
    let (cbf_a, cbf_b) = cbf_neighbour_mb_level(grid, mb_x, mb_y, true, dc_plane);
    let dc_scan = zigzag_scan_4x4(dc_levels);
    let cbf_dc = encode_residual_block_cabac(
        cabac,
        ctxs,
        dc_block_type,
        &dc_scan,
        16,
        Some(cbf_a),
        Some(cbf_b),
        false,
        1,
    );

    let mut cbf_ac = [false; 16];
    if cbp_luma == 15 {
        let is_cr = matches!(
            ac_block_type,
            BlockType::CrIntra16x16Ac | BlockType::CrLuma4x4
        );
        for blkz in 0..16usize {
            let cur_snap = grid.at(mb_x, mb_y).clone();
            let (ca, cb) =
                cbf_neighbour_luma_ac(grid, mb_x, mb_y, &cur_snap, true, ac_block_type, blkz as u8);
            let coded = encode_residual_block_cabac(
                cabac,
                ctxs,
                ac_block_type,
                &ac_scan[blkz][..15],
                15,
                Some(ca),
                Some(cb),
                false,
                1,
            );
            cbf_ac[blkz] = coded;
            // Update the plane-specific 4:4:4 chroma AC CBF array so
            // intra-MB neighbours can read the correct CBF state.
            if is_cr {
                grid.at_mut(mb_x, mb_y).cbf_cr_ac_444[blkz] |= coded;
            } else {
                grid.at_mut(mb_x, mb_y).cbf_cb_ac_444[blkz] |= coded;
            }
        }
    }

    (cbf_dc, cbf_ac)
}
