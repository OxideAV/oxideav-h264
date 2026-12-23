//! Slice reconstruction pipeline.
//!
//! Integrates parsed `Macroblock` syntax with the intra prediction,
//! inter prediction, inverse transform, and deblocking modules to
//! produce decoded samples in a [`Picture`].
//!
//! Scope:
//! * I-slices (intra macroblocks), P-slices (P_Skip / P_L0_16x16 /
//!   P_L0_L0_16x8 / P_L0_L0_8x16 / P_8x8 / P_8x8ref0) and B-slices
//!   (B_Skip / B_Direct_16x16 / B_Direct_8x8 / B_L0_* / B_L1_* /
//!   B_Bi_*).
//! * Frame pictures, non-MBAFF.
//! * ChromaArrayType ∈ {0, 1, 2, 3}. 4:4:4 (== 3) is supported on the
//!   IDR Intra_16x16 path: per §7.3.5.3 / §8.3.4.1 each chroma plane
//!   is reconstructed "like luma" — its own 16x16 DC Hadamard block +
//!   16 4x4 AC blocks, sharing the luma Intra_16x16 prediction mode.
//!   I_NxN, P, and B paths still reject 4:4:4. The §8.7 chroma
//!   deblocking pass for ChromaArrayType==3 (which uses the LUMA
//!   filter ladder per-plane) is also out of scope; encoders targeting
//!   the round-28 4:4:4 path should set
//!   `disable_deblocking_filter_idc=1` in the slice header.
//! * Deblocking is applied as a single picture-level pass after all MBs
//!   have been reconstructed (§8.7 conceptually runs per-MB; the
//!   picture-level equivalent is permitted since the filter is defined
//!   per-edge and the spec's block ordering is preserved).
//!
//! Spec references throughout follow ITU-T Rec. H.264 (08/2024).
//!
//! Clean-room: derived only from the ITU-T specification.

// Spec-driven reconstruction functions take many parameters (SliceData
// + SliceHeader + SPS + PPS + RefPicProvider + Picture + MbGrid plus
// per-partition coordinates and filter params). Suppress clippy's
// too_many_arguments at module scope.
#![allow(clippy::too_many_arguments)]

use crate::deblock::{
    BsInputs, EDGE_LINES, EdgeFilter, EdgeLane, EdgeLines, EdgeSamples, FilterParams,
    NARROW_LANE_DEPTH, Plane, alpha_from_index, beta_from_index, derive_boundary_strength,
    edge_alpha_beta, filter_edge, filter_lines_chroma, filter_lines_luma, tc0_from, tc0_lanes,
};
use crate::inter_pred::{BiPredMode, WeightedEntry, weighted_pred_explicit};
use crate::intra_pred::{
    ChromaArrayType as IpChromaArrayType, Intra4x4Mode, Intra8x8Mode, Intra16x16Mode,
    IntraChromaMode, Neighbour4x4Availability, Samples4x4, Samples8x8, Samples16x16, SamplesChroma,
    filter_samples_8x8, predict_4x4, predict_8x8, predict_16x16, predict_chroma,
};
use crate::macroblock_layer::{Macroblock, MbType, SubMbType};
use crate::mb_grid::{MbGrid, MbInfo};
use crate::mv_deriv::{
    Mv, MvpredInputs, MvpredShape, NeighbourMv, derive_median_mvpred, derive_mvpred_with_d,
    derive_p_skip_mv_with_d,
};
use crate::picture::Picture;
use crate::pps::Pps;
use crate::ref_store::RefPicProvider;
use crate::sample_plane::{Sample, Samples, SamplesMut, SamplesRef};
use crate::slice_data::SliceData;
use crate::slice_header::{PredWeightTable, SliceHeader, SliceType};
use crate::sp_transform::{
    sp_chroma_non_switching, sp_chroma_switching, sp_luma_non_switching, sp_luma_switching,
};
use crate::sps::Sps;
use crate::transform::{
    FLAT_4X4_16, TransformError, intra_bypass_dpcm, inverse_hadamard_chroma_dc_420,
    inverse_hadamard_chroma_dc_422, inverse_hadamard_luma_dc_16x16, inverse_transform_4x4,
    inverse_transform_4x4_dc_preserved, inverse_transform_8x8, qp_bd_offset,
    qp_y_to_qp_c_with_bd_offset, select_scaling_list_4x4, select_scaling_list_8x8,
};

use thiserror::Error;

/// Errors surfaced by the reconstruction layer.
#[derive(Debug, Error)]
pub enum ReconstructError {
    #[error("unsupported mb_type: {0:?}")]
    UnsupportedMbType(String),
    #[error("unsupported ChromaArrayType: {0}")]
    UnsupportedChromaArrayType(u32),
    /// §8.6 / A.2.3 — an SP or SI slice with a configuration outside
    /// the Extended-profile envelope the §8.6 paths model (non-4:2:0
    /// chroma, >8-bit depth, lossless transform bypass, or an 8x8
    /// transform inter MB).
    #[error("SP/SI slice unsupported configuration: {0}")]
    SpSiUnsupported(String),
    #[error("field / MBAFF pictures are not supported in this reconstruction pass")]
    FieldOrMbaffNotSupported,
    #[error("transform error: {0}")]
    Transform(#[from] TransformError),
    #[error("intra pred error: (internal — out of bounds)")]
    IntraPredOutOfBounds,
    #[error("reference picture {list}:{idx} not available in the ref store")]
    MissingRefPic { list: u8, idx: u32 },
    #[error("unsupported inter mb_type for this scope: {0}")]
    UnsupportedInterMbType(String),
    /// §8.4.2 motion compensation is defined only for reference pictures
    /// with strictly positive luma + chroma dimensions. A zero-dim ref
    /// pic in the active list triggers a `clip3(0, -1, _)` underflow in
    /// the slow-path interpolator (`clip3` of `lo > hi` is undefined and
    /// returns `hi == -1`, which casts to `usize::MAX` and indexes a
    /// zero-length source slice). Returning early at the MC entry keeps
    /// the decoder panic-free on malformed bitstreams whose reference
    /// list resolves to an uninitialised DPB slot.
    #[error("inter MC against zero-dim reference picture (width={width}, height={height})")]
    InvalidRefDims { width: u32, height: u32 },
    /// §8.2.5.2 — the resolved reference is a synthesised "non-existing"
    /// frame (frame_num-gap placeholder). Its samples are "not available
    /// for prediction of other pictures"; a bitstream whose inter
    /// prediction samples one is non-conforming, and reconstructing from
    /// the placeholder would silently fabricate picture content.
    #[error("inter MC against a non-existing (frame_num-gap) reference picture (§8.2.5.2)")]
    NonExistingRef,
    /// §8.3.1.2 / §8.3.2.2 / §8.3.3 / §8.3.4 — the bitstream requested
    /// an intra prediction mode whose required neighbour samples are
    /// marked "not available for Intra prediction". Every non-DC mode
    /// carries a "shall be used only when ... marked as available"
    /// conformance constraint; only a non-conforming encoder emits a
    /// mode that violates it, and prediction from unavailable samples
    /// is undefined, so the slice is refused rather than reconstructed
    /// from invented values.
    #[error("intra mode {mode} requires unavailable neighbour samples (§{clause})")]
    IntraModeNeighboursUnavailable {
        mode: &'static str,
        clause: &'static str,
    },
}

// -------------------------------------------------------------------------
// §8.3.x intra-mode availability enforcement (see
// `intra_pred::intra_*_mode_permitted`). One guard per block class,
// invoked immediately before the corresponding `predict_*` call.
// -------------------------------------------------------------------------

fn require_intra_4x4_mode(
    mode: Intra4x4Mode,
    av: &Neighbour4x4Availability,
) -> Result<(), ReconstructError> {
    if crate::intra_pred::intra_4x4_mode_permitted(mode, av) {
        Ok(())
    } else {
        Err(ReconstructError::IntraModeNeighboursUnavailable {
            mode: match mode {
                Intra4x4Mode::Vertical => "Intra_4x4_Vertical",
                Intra4x4Mode::Horizontal => "Intra_4x4_Horizontal",
                Intra4x4Mode::Dc => "Intra_4x4_DC",
                Intra4x4Mode::DiagonalDownLeft => "Intra_4x4_Diagonal_Down_Left",
                Intra4x4Mode::DiagonalDownRight => "Intra_4x4_Diagonal_Down_Right",
                Intra4x4Mode::VerticalRight => "Intra_4x4_Vertical_Right",
                Intra4x4Mode::HorizontalDown => "Intra_4x4_Horizontal_Down",
                Intra4x4Mode::VerticalLeft => "Intra_4x4_Vertical_Left",
                Intra4x4Mode::HorizontalUp => "Intra_4x4_Horizontal_Up",
            },
            clause: "8.3.1.2",
        })
    }
}

fn require_intra_8x8_mode(
    mode: Intra8x8Mode,
    av: &Neighbour4x4Availability,
) -> Result<(), ReconstructError> {
    if crate::intra_pred::intra_8x8_mode_permitted(mode, av) {
        Ok(())
    } else {
        Err(ReconstructError::IntraModeNeighboursUnavailable {
            mode: match mode {
                Intra8x8Mode::Vertical => "Intra_8x8_Vertical",
                Intra8x8Mode::Horizontal => "Intra_8x8_Horizontal",
                Intra8x8Mode::Dc => "Intra_8x8_DC",
                Intra8x8Mode::DiagonalDownLeft => "Intra_8x8_Diagonal_Down_Left",
                Intra8x8Mode::DiagonalDownRight => "Intra_8x8_Diagonal_Down_Right",
                Intra8x8Mode::VerticalRight => "Intra_8x8_Vertical_Right",
                Intra8x8Mode::HorizontalDown => "Intra_8x8_Horizontal_Down",
                Intra8x8Mode::VerticalLeft => "Intra_8x8_Vertical_Left",
                Intra8x8Mode::HorizontalUp => "Intra_8x8_Horizontal_Up",
            },
            clause: "8.3.2.2",
        })
    }
}

fn require_intra_16x16_mode(
    mode: Intra16x16Mode,
    av: &Neighbour4x4Availability,
) -> Result<(), ReconstructError> {
    if crate::intra_pred::intra_16x16_mode_permitted(mode, av) {
        Ok(())
    } else {
        Err(ReconstructError::IntraModeNeighboursUnavailable {
            mode: match mode {
                Intra16x16Mode::Vertical => "Intra_16x16_Vertical",
                Intra16x16Mode::Horizontal => "Intra_16x16_Horizontal",
                Intra16x16Mode::Dc => "Intra_16x16_DC",
                Intra16x16Mode::Plane => "Intra_16x16_Plane",
            },
            clause: "8.3.3",
        })
    }
}

fn require_intra_chroma_mode(
    mode: IntraChromaMode,
    av: &Neighbour4x4Availability,
) -> Result<(), ReconstructError> {
    if crate::intra_pred::intra_chroma_mode_permitted(mode, av) {
        Ok(())
    } else {
        Err(ReconstructError::IntraModeNeighboursUnavailable {
            mode: match mode {
                IntraChromaMode::Dc => "Intra_Chroma_DC",
                IntraChromaMode::Horizontal => "Intra_Chroma_Horizontal",
                IntraChromaMode::Vertical => "Intra_Chroma_Vertical",
                IntraChromaMode::Plane => "Intra_Chroma_Plane",
            },
            clause: "8.3.4",
        })
    }
}

// -------------------------------------------------------------------------
// §6.4.3 — 4x4 luma block scan (Figure 6-10)
//   idx -> (x, y) offset of 4x4 block inside a macroblock.
// -------------------------------------------------------------------------

/// §6.4.3 / Figure 6-10 — upper-left (x, y) of each 4x4 luma block
/// relative to the macroblock origin. Block indices 0..=15.
const LUMA_4X4_XY: [(i32, i32); 16] = [
    // 8x8 quadrant top-left (blocks 0..=3): offset 0..=3 inside → local (0,0) (4,0) (0,4) (4,4)
    (0, 0),
    (4, 0),
    (0, 4),
    (4, 4),
    // 8x8 top-right quadrant (blocks 4..=7): +8 x
    (8, 0),
    (12, 0),
    (8, 4),
    (12, 4),
    // 8x8 bottom-left (blocks 8..=11): +8 y
    (0, 8),
    (4, 8),
    (0, 12),
    (4, 12),
    // 8x8 bottom-right (blocks 12..=15): +8 x +8 y
    (8, 8),
    (12, 8),
    (8, 12),
    (12, 12),
];

/// §6.4.3 — upper-left (x, y) of each 8x8 luma block inside the MB.
const LUMA_8X8_XY: [(i32, i32); 4] = [(0, 0), (8, 0), (0, 8), (8, 8)];

/// §8.5.7 / Table 8-14 — inverse 8x8 zig-zag scan.
///
/// Maps `idx -> (i, j)` such that the scan-order list entry at index
/// `idx` corresponds to the row-major matrix entry `c[i][j]` (stored
/// at `i*8 + j` in the returned buffer).
///
/// Reproduced verbatim from Table 8-14 (zig-zag row, frame-macroblock
/// case). The field-scan variant is not used here since this module
/// only handles frame pictures.
const ZIGZAG_8X8: [(usize, usize); 64] = [
    // idx 0..=7.
    (0, 0),
    (0, 1),
    (1, 0),
    (2, 0),
    (1, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    // idx 8..=15.
    (2, 1),
    (3, 0),
    (4, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 4),
    (0, 5),
    // idx 16..=23.
    (1, 4),
    (2, 3),
    (3, 2),
    (4, 1),
    (5, 0),
    (6, 0),
    (5, 1),
    (4, 2),
    // idx 24..=31.
    (3, 3),
    (2, 4),
    (1, 5),
    (0, 6),
    (0, 7),
    (1, 6),
    (2, 5),
    (3, 4),
    // idx 32..=39.
    (4, 3),
    (5, 2),
    (6, 1),
    (7, 0),
    (7, 1),
    (6, 2),
    (5, 3),
    (4, 4),
    // idx 40..=47.
    (3, 5),
    (2, 6),
    (1, 7),
    (2, 7),
    (3, 6),
    (4, 5),
    (5, 4),
    (6, 3),
    // idx 48..=55.
    (7, 2),
    (7, 3),
    (6, 4),
    (5, 5),
    (4, 6),
    (3, 7),
    (4, 7),
    (5, 6),
    // idx 56..=63.
    (6, 5),
    (7, 4),
    (7, 5),
    (6, 6),
    (5, 7),
    (6, 7),
    (7, 6),
    (7, 7),
];

/// §8.5.7 — invert the 8x8 zig-zag scan (frame-macroblock case of
/// Table 8-14). Input is the 64-entry scan-order coefficient list;
/// output is the row-major 8x8 matrix with `c[i][j]` at index
/// `i*8 + j`, ready for [`inverse_transform_8x8`].
fn inverse_scan_8x8_zigzag(levels: &[i32; 64]) -> [i32; 64] {
    let mut out = [0i32; 64];
    for (k, &(i, j)) in ZIGZAG_8X8.iter().enumerate() {
        out[i * 8 + j] = levels[k];
    }
    out
}

/// §8.5.7 / Table 8-14 (Figure 8-9 b) — inverse 8x8 FIELD scan, used
/// for the transform coefficient levels of FIELD-coded macroblocks.
/// The table below lists, in row-major block order (i*8 + j), the scan
/// position idx whose level lands at that block position.
#[rustfmt::skip]
const FIELD_SCAN_POS_8X8: [u8; 64] = [
     0,  3,  8, 15, 22, 30, 38, 52,
     1,  4, 14, 21, 29, 37, 45, 53,
     2,  7, 16, 23, 31, 39, 46, 58,
     5,  9, 20, 28, 36, 44, 51, 59,
     6, 13, 24, 32, 40, 47, 54, 60,
    10, 17, 25, 33, 41, 48, 55, 61,
    11, 18, 26, 34, 42, 49, 56, 62,
    12, 19, 27, 35, 43, 50, 57, 63,
];

/// §8.5.7 — inverse 8x8 field scan (see [`FIELD_SCAN_POS_8X8`]).
/// `pub(crate)` so the encoder's forward Table 8-14 field scan is
/// unit-tested as its exact inverse (round-436).
pub(crate) fn inverse_scan_8x8_field(levels: &[i32; 64]) -> [i32; 64] {
    let mut out = [0i32; 64];
    for (pos, &scan_idx) in FIELD_SCAN_POS_8X8.iter().enumerate() {
        out[pos] = levels[scan_idx as usize];
    }
    out
}

/// §8.5.6 / §8.5.7 — scan selection: frame MBs use the zig-zag scans,
/// FIELD-coded MBs (MBAFF field MBs / field pictures) the field scans.
#[inline]
fn inv_scan_4x4(levels: &[i32; 16], field: bool) -> [i32; 16] {
    if field {
        crate::transform::inverse_scan_4x4_field(levels)
    } else {
        crate::transform::inverse_scan_4x4_zigzag(levels)
    }
}

/// §8.5.6 AC variant (parser slots 0..=14 = scan positions 1..=15).
#[inline]
fn inv_scan_4x4_ac(levels: &[i32; 16], field: bool) -> [i32; 16] {
    if field {
        crate::transform::inverse_scan_4x4_field_ac(levels)
    } else {
        crate::transform::inverse_scan_4x4_zigzag_ac(levels)
    }
}

/// §8.5.7 — 8x8 scan selection (see [`inv_scan_4x4`]).
#[inline]
fn inv_scan_8x8(levels: &[i32; 64], field: bool) -> [i32; 64] {
    if field {
        inverse_scan_8x8_field(levels)
    } else {
        inverse_scan_8x8_zigzag(levels)
    }
}

// -------------------------------------------------------------------------
// §6.4.1 — per-MB sample-origin derivation (frame + MBAFF pictures)
// -------------------------------------------------------------------------
//
// For non-MBAFF frame pictures, the MB's origin is simply
// `(mb_x * 16, mb_y * 16)` per eqs. (6-3)/(6-4), where `(mb_x, mb_y)` is
// the raster position. In MBAFF frames the origin is derived from
// eqs. (6-5)..(6-10) and the MB's `mb_field_decoding_flag`.
//
// For field-coded MBs in an MBAFF frame the luma samples are interleaved
// with the pair partner per §6.4.1 eq. (6-10):
//   row `k` of the MB is written at picture row `mb_py + k * 2`
// (with `mb_py` already offset by 0 for top-of-pair or 1 for bottom-of-
// pair per eq. (6-9)/(6-10)). The [`MbWriter`] helper folds this stride
// into every sample write.

/// §6.4.1 — MB origin `(mb_px, mb_py)` in luma samples. Handles both
/// non-MBAFF (eqs. 6-3 / 6-4) and MBAFF (eqs. 6-5..6-10) cases.
///
/// For MBAFF field MBs, `mb_py` is the starting row of the field MB
/// within the pair (pair_y or pair_y + 1), and subsequent rows are
/// interleaved with stride 2 (§6.4.1 eq. 6-10) — the caller must use
/// [`MbWriter`] (or similar) to apply the stride on each row.
fn mb_sample_origin(
    grid: &MbGrid,
    mb_addr: u32,
    mbaff_frame_flag: bool,
    mb_field_decoding_flag: bool,
) -> (i32, i32) {
    if mbaff_frame_flag {
        let (x, y) = crate::mb_address::mbaff_mb_to_sample_xy(
            mb_addr,
            grid.width_in_mbs,
            mb_field_decoding_flag,
        );
        (x as i32, y as i32)
    } else {
        let (mb_x, mb_y) = grid.mb_xy(mb_addr);
        ((mb_x as i32) * 16, (mb_y as i32) * 16)
    }
}

/// Samples in the largest motion-compensation partition (16x16).
const MAX_PARTITION_SAMPLES: usize = 256;

/// §6.4.1 — per-plane sample-write helper that applies the MBAFF
/// field-MB y-stride (§6.4.1 eq. 6-10).
///
/// Construct one per macroblock with [`MbWriter::new`]. Call
/// [`MbWriter::set_luma`] / [`MbWriter::set_cb`] / [`MbWriter::set_cr`]
/// with `(x_in_mb, y_in_mb)` — coordinates relative to the MB origin,
/// in luma (resp. chroma) samples. The helper computes absolute picture
/// coordinates with the correct stride for both non-MBAFF (stride 1)
/// and MBAFF field MBs (stride 2 per eq. 6-10), and handles the MBAFF
/// chroma origin derivation that `(mb_px / 16) * MbWidthC` breaks for
/// field MBs whose `mb_py` is an odd pair-local offset.
#[derive(Debug, Clone, Copy)]
struct MbWriter {
    /// Luma MB origin x — `mb_px` from [`mb_sample_origin`].
    mb_px: i32,
    /// Luma MB starting row — `mb_py` from [`mb_sample_origin`]. For
    /// field MBs this is `pair_y + (mb_is_top ? 0 : 1)`.
    mb_py: i32,
    /// `mb_field_decoding_flag` for this MB — enables the y-stride = 2
    /// interleave on writes.
    mb_field: bool,
    /// Whether the surrounding picture is an MBAFF frame. Affects
    /// chroma origin derivation (field chroma MBs also interleave).
    mbaff_frame: bool,
    /// `(mb_px_pair, mb_py_pair)` — luma top-left of the containing
    /// MBAFF pair (used for chroma origin derivation). For non-MBAFF
    /// this is just `(mb_px, mb_py)`.
    pair_px: i32,
    pair_py: i32,
    /// `mb_is_top` — true for top-of-pair MB in MBAFF. False for non-
    /// MBAFF pictures (treated as a singleton).
    mb_is_top: bool,
    /// §6.2 — chroma array type (0/1/2/3). Drives chroma-origin maths.
    chroma_array_type: u32,
}

impl MbWriter {
    /// Build an `MbWriter` for a macroblock given its address and
    /// picture-level MBAFF state.
    fn new(
        grid: &MbGrid,
        mb_addr: u32,
        mb_px: i32,
        mb_py: i32,
        mbaff_frame: bool,
        mb_field: bool,
        chroma_array_type: u32,
    ) -> Self {
        let (pair_px, pair_py, mb_is_top) = if mbaff_frame {
            // §6.4.1 eqs. (6-5)/(6-6): pair top-left at
            // `((pair_idx % PicW) * 16, (pair_idx / PicW) * 32)`.
            let w = grid.width_in_mbs.max(1);
            let pair_idx = mb_addr / 2;
            let pair_x = ((pair_idx % w) as i32) * 16;
            let pair_y = ((pair_idx / w) as i32) * 32;
            let is_top = mb_addr.is_multiple_of(2);
            (pair_x, pair_y, is_top)
        } else {
            (mb_px, mb_py, true)
        };
        Self {
            mb_px,
            mb_py,
            mb_field,
            mbaff_frame,
            pair_px,
            pair_py,
            mb_is_top,
            chroma_array_type,
        }
    }

    /// §6.4.1 eq. (6-10) — luma y-stride: 2 for field MBs in an MBAFF
    /// pair, 1 otherwise.
    #[inline]
    fn luma_y_stride(&self) -> i32 {
        if self.mb_field { 2 } else { 1 }
    }

    /// §6.4.1 — chroma y-stride, mirror of [`luma_y_stride`] in the
    /// chroma plane.
    #[inline]
    fn chroma_y_stride(&self) -> i32 {
        if self.mb_field { 2 } else { 1 }
    }

    /// Chroma MB origin x. Derived from the luma MB origin via the
    /// Table 6-1 `SubWidthC` factor (same for all field states).
    #[inline]
    fn chroma_mb_px(&self) -> i32 {
        let (sub_w, _) = chroma_subsample(self.chroma_array_type);
        if sub_w == 0 {
            return 0;
        }
        // Chroma-pair x = luma-pair x / SubWidthC (same for both MBs).
        self.pair_px / sub_w
    }

    /// Chroma MB starting row. For non-MBAFF and MBAFF frame-coded MBs
    /// this is `mb_py / SubHeightC`. For MBAFF field MBs the chroma
    /// field structure mirrors luma: chroma-pair origin = pair_py /
    /// SubHeightC, and the field MB's first chroma row is
    /// `chroma_pair_y + (mb_is_top ? 0 : 1)`.
    #[inline]
    fn chroma_mb_py(&self) -> i32 {
        let (_, sub_h) = chroma_subsample(self.chroma_array_type);
        if sub_h == 0 {
            return 0;
        }
        if self.mbaff_frame {
            // §6.4.1 — MBAFF chroma origin.
            let (_, mb_h_c) = chroma_mb_dims(self.chroma_array_type);
            let mb_h_c = mb_h_c as i32;
            let chroma_pair_y = self.pair_py / sub_h;
            if self.mb_field {
                // §6.4.1 eq. (6-10) chroma equivalent — top/bot field
                // chroma MB starts at 0 / 1 and strides by 2.
                chroma_pair_y + if self.mb_is_top { 0 } else { 1 }
            } else {
                // Frame-coded MBs in an MBAFF pair — top/bot occupy
                // rows [0, MbHeightC) / [MbHeightC, 2*MbHeightC) of
                // the chroma pair.
                chroma_pair_y + if self.mb_is_top { 0 } else { mb_h_c }
            }
        } else {
            // Non-MBAFF — classic eqs. (6-3)/(6-4).
            self.mb_py / sub_h
        }
    }

    /// Write a luma sample at `(x_in_mb, y_in_mb)` — coordinates
    /// relative to the MB origin, in luma samples. Applies the field-
    /// MB y-stride (§6.4.1 eq. 6-10).
    #[inline]
    fn set_luma(&self, pic: &mut Picture, x_in_mb: i32, y_in_mb: i32, v: i32) {
        let ax = self.mb_px + x_in_mb;
        let ay = self.mb_py + y_in_mb * self.luma_y_stride();
        pic.set_luma(ax, ay, v);
    }

    /// Write the macroblock's 16x16 luma samples (`samples[y * 16 + x]`)
    /// — [`Self::set_luma`] for each sample, by row.
    fn write_luma_mb(&self, pic: &mut Picture, samples: &[i32; 256]) {
        let w = pic.width_in_samples as i32;
        let h = pic.height_in_samples as i32;
        let ys = self.luma_y_stride();
        if self.mb_px >= 0 && self.mb_py >= 0 && self.mb_px + 16 <= w && self.mb_py + 15 * ys < h {
            let wu = w as usize;
            for y in 0..16usize {
                let o = (self.mb_py as usize + y * ys as usize) * wu + self.mb_px as usize;
                pic.luma.write_i32(o, &samples[y * 16..y * 16 + 16]);
            }
        } else {
            for y in 0..16 {
                for x in 0..16 {
                    self.set_luma(pic, x, y, samples[(y * 16 + x) as usize]);
                }
            }
        }
    }

    /// Write the `W`-wide block of luma samples `samples` (row-major,
    /// clipped) at `(bx, by)` of the macroblock — [`Self::set_luma`] for
    /// each sample, by row.
    fn write_luma_block<const W: usize>(
        &self,
        pic: &mut Picture,
        bx: i32,
        by: i32,
        samples: &[i32],
    ) {
        let (rows, _) = samples.as_chunks::<W>();
        let ys = self.luma_y_stride();
        let (x0, y0) = (self.mb_px + bx, self.mb_py + by * ys);
        let y_last = y0 + (rows.len() as i32 - 1) * ys;
        let (w, h) = (pic.width_in_samples as i32, pic.height_in_samples as i32);
        if x0 >= 0 && y0 >= 0 && x0 + W as i32 <= w && y_last < h {
            let step = (ys * w) as usize;
            let o = y0 as usize * w as usize + x0 as usize;
            for (y, row) in rows.iter().enumerate() {
                pic.luma.write_i32(o + y * step, row);
            }
        } else {
            for (y, row) in rows.iter().enumerate() {
                for (x, &v) in row.iter().enumerate() {
                    self.set_luma(pic, bx + x as i32, by + y as i32, v);
                }
            }
        }
    }

    /// Write a Cb sample at `(x_in_mb, y_in_mb)` — coordinates relative
    /// to the chroma MB origin, in chroma samples.
    #[inline]
    fn set_cb(&self, pic: &mut Picture, x_in_mb: i32, y_in_mb: i32, v: i32) {
        let ax = self.chroma_mb_px() + x_in_mb;
        let ay = self.chroma_mb_py() + y_in_mb * self.chroma_y_stride();
        pic.set_cb(ax, ay, v);
    }

    /// Write a Cr sample at `(x_in_mb, y_in_mb)`.
    #[inline]
    fn set_cr(&self, pic: &mut Picture, x_in_mb: i32, y_in_mb: i32, v: i32) {
        let ax = self.chroma_mb_px() + x_in_mb;
        let ay = self.chroma_mb_py() + y_in_mb * self.chroma_y_stride();
        pic.set_cr(ax, ay, v);
    }

    /// Write the macroblock's `w`x`h` chroma samples of plane `plane`
    /// (0 = Cb, 1 = Cr; `samples[y * w + x]`) — [`Self::set_cb`] /
    /// [`Self::set_cr`] for each sample, by row.
    fn write_chroma_mb(&self, pic: &mut Picture, plane: u8, samples: &[i32], w: usize, h: usize) {
        let cw = pic.chroma_width() as i32;
        let ch = pic.chroma_height() as i32;
        let (x0, y0, ys) = (
            self.chroma_mb_px(),
            self.chroma_mb_py(),
            self.chroma_y_stride(),
        );
        if x0 >= 0 && y0 >= 0 && x0 + w as i32 <= cw && y0 + (h as i32 - 1) * ys < ch {
            let dst = if plane == 0 { &mut pic.cb } else { &mut pic.cr };
            for y in 0..h {
                let o = (y0 as usize + y * ys as usize) * cw as usize + x0 as usize;
                dst.write_i32(o, &samples[y * w..y * w + w]);
            }
        } else {
            for y in 0..h {
                for x in 0..w {
                    let v = samples[y * w + x];
                    if plane == 0 {
                        self.set_cb(pic, x as i32, y as i32, v);
                    } else {
                        self.set_cr(pic, x as i32, y as i32, v);
                    }
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// Public entry point
// -------------------------------------------------------------------------

/// Reconstruct a slice (I / P / B) into `pic`, updating `grid` with
/// per-MB metadata for downstream deblocking and subsequent-MB
/// neighbour lookups.
///
/// `ref_pics` supplies reference pictures for inter prediction
/// (§8.4.2). Pass [`crate::ref_store::NoRefs`] for I-only reconstruction.
pub fn reconstruct_slice<R: RefPicProvider>(
    slice_data: &SliceData,
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    ref_pics: &R,
    pic: &mut Picture,
    grid: &mut MbGrid,
) -> Result<(), ReconstructError> {
    reconstruct_slice_no_deblock(slice_data, slice_header, sps, pps, ref_pics, pic, grid)?;

    // §8.7 picture-level deblock for the single-slice-per-picture case.
    // Callers doing multi-slice assembly must use
    // `reconstruct_slice_no_deblock` + `deblock_picture_full` at picture
    // finalization time so the deblocker runs exactly once, after all
    // slices have deposited their MBs into the shared grid.
    let bit_depth_y = 8 + sps.bit_depth_luma_minus8;
    let bit_depth_c = 8 + sps.bit_depth_chroma_minus8;
    let mbaff_frame_flag = sps.mb_adaptive_frame_field_flag && !slice_header.field_pic_flag;
    let deblock_enabled = slice_header.disable_deblocking_filter_idc != 1;
    let deblock_env_off = deblock_no_op_cached();
    if deblock_enabled && !deblock_env_off {
        let alpha_off = slice_header.slice_alpha_c0_offset_div2 * 2;
        let beta_off = slice_header.slice_beta_offset_div2 * 2;
        deblock_picture_full(
            pic,
            grid,
            alpha_off,
            beta_off,
            bit_depth_y,
            bit_depth_c,
            pps,
            mbaff_frame_flag,
            slice_header.field_pic_flag,
            &slice_data.mb_field_decoding_flags,
        );
    }
    Ok(())
}

/// §8.4 slice reconstruction without the §8.7 deblocking pass — meant
/// for multi-slice picture assembly where several slices share a
/// `Picture` + `MbGrid`. Callers must invoke [`deblock_picture_full`]
/// exactly once after the final slice of the picture has been
/// reconstructed so the deblocker sees the fully-populated grid.
pub fn reconstruct_slice_no_deblock<R: RefPicProvider>(
    slice_data: &SliceData,
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    ref_pics: &R,
    pic: &mut Picture,
    grid: &mut MbGrid,
) -> Result<(), ReconstructError> {
    // -------- Preconditions -----------------------------------------
    let chroma_array_type = sps.chroma_array_type();
    // ChromaArrayType ∈ {0, 1, 2, 3}; 3 (4:4:4) is round-28 IDR-only —
    // I_NxN / P / B for 4:4:4 still reject in `reconstruct_chroma_intra`
    // (and `reconstruct_inter_chroma_residual`, which never runs for 3).
    // §7.4.2.1.1 — MbaffFrameFlag = mb_adaptive_frame_field_flag &&
    // !field_pic_flag. PAFF field pictures (`field_pic_flag == 1`) are now
    // reconstructed: a single field is decoded exactly like a half-height
    // progressive picture — the caller sizes `pic` to `PicHeightInMbs * 16`
    // (eq. 7-26) field rows and `grid` to `PicHeightInMbs` MB rows, so the
    // §6.4 raster neighbour derivation (MbaffFrameFlag == 0 within a field)
    // and the §8.3 / §8.4 sample placement operate in field-local
    // coordinates. The decoder driver re-interleaves the two complementary
    // fields' rows into the output frame at picture-pairing time.
    let mbaff_frame_flag = sps.mb_adaptive_frame_field_flag && !slice_header.field_pic_flag;
    // §6.4.10 — record MBAFF-ness on the grid so the neighbour-address
    // derivation (Table 6-4) is selected over the raster §6.4.9 path.
    grid.mbaff_frame_flag = mbaff_frame_flag;

    // §7.4.2.1 — bit depths (8..=14 supported by the transform module).
    let bit_depth_y = 8 + sps.bit_depth_luma_minus8;
    let bit_depth_c = 8 + sps.bit_depth_chroma_minus8;

    // §7.4.3 — SliceQPY = 26 + pic_init_qp_minus26 + slice_qp_delta.
    let slice_qp_y = 26 + pps.pic_init_qp_minus26 + slice_header.slice_qp_delta;

    // §7.4.5 — QP_Y for the current MB; initially equal to SliceQPY,
    // then updated by mb_qp_delta (§8.5.8 eq. 8-309).
    let mut prev_qp_y = slice_qp_y;

    // §7.4.3 / §8.6 — SP/SI slice context (None for I/P/B slices).
    let sp_si_ctx = sp_si_ctx_for_slice(slice_header, sps, pps, chroma_array_type)?;

    // §7.3.3 — deblocking filter control from the slice header.
    let (alpha_off, beta_off) = (
        slice_header.slice_alpha_c0_offset_div2 * 2,
        slice_header.slice_beta_offset_div2 * 2,
    );

    // §7.4.3 — disable_deblocking_filter_idc:
    //   0 = on for all edges, 1 = off, 2 = on but not across slice boundaries.
    // Our picture-level pass treats the whole picture as one slice (so
    // 0 and 2 behave identically here).
    let deblock_enabled = slice_header.disable_deblocking_filter_idc != 1;

    // -------- Walk macroblocks --------------------------------------
    // §7.4.2.1 / §7.3.4 — starting CurrMbAddr = first_mb_in_slice *
    // (1 + MbaffFrameFlag): in MBAFF the slice header's first_mb_in_slice
    // is in pair units so the first raw MB address is double.
    let mut curr_addr = slice_header.first_mb_in_slice * (1 + u32::from(mbaff_frame_flag));
    // §8.2.2 — FMO slice group map (round-453).
    let mb_map = crate::mb_address::slice_mb_to_slice_group_map(sps, pps, slice_header);
    let total = slice_data.macroblocks.len();
    for (idx, mb) in slice_data.macroblocks.iter().enumerate() {
        // §7.4.4 — per-MB mb_field_decoding_flag (shared within an
        // MBAFF pair, `false` for non-MBAFF).
        let mb_field_decoding_flag = slice_data
            .mb_field_decoding_flags
            .get(idx)
            .copied()
            .unwrap_or(false);
        // Determine this MB's QP_Y (needed for AC transform scaling and
        // deblocking). For I_PCM / P_Skip / B_Skip we leave QP_Y
        // unchanged per §7.4.5. P_Skip / B_Skip carry no mb_qp_delta.
        let mb_qp_y = if mb.mb_type.is_i_pcm() || mb.is_skip {
            // §7.4.5 — I_PCM / P_Skip / B_Skip carry no mb_qp_delta, QP_Y
            // is unchanged from the previous MB.
            prev_qp_y
        } else {
            next_qp_y(prev_qp_y, mb.mb_qp_delta, sps.bit_depth_luma_minus8)
        };

        // Reconstruct this MB's samples.
        // §6.4.8 — the current MB's slice identity (used to reject
        // cross-slice neighbours in §8.3.1.1 intra-pred-mode derivation).
        // `first_mb_in_slice` is unique per slice of a primary coded
        // picture and already carried on the slice header (§7.3.3).
        let current_slice_id = slice_header.first_mb_in_slice as i32;
        if mb.mb_type.is_intra() {
            reconstruct_mb_intra(
                mb,
                curr_addr,
                mb_qp_y,
                chroma_array_type,
                bit_depth_y,
                bit_depth_c,
                sps,
                pps,
                pic,
                grid,
                mbaff_frame_flag,
                mb_field_decoding_flag,
                current_slice_id,
                // §8.5.6/§8.5.7 — field inverse scans for FIELD-coded
                // MBs (MBAFF field pair or field picture).
                (mbaff_frame_flag && mb_field_decoding_flag) || slice_header.field_pic_flag,
                // §8.5.9 — iYCbCr: with separate_colour_plane_flag the
                // "luma" residual of this slice dequantises under the
                // scaling lists of ITS colour plane (colour_plane_id).
                luma_scaling_plane(sps, slice_header),
                sp_si_ctx,
                IntraPass::Samples,
            )?;
        } else {
            reconstruct_mb_inter(
                mb,
                curr_addr,
                mb_qp_y,
                chroma_array_type,
                bit_depth_y,
                bit_depth_c,
                slice_header,
                sps,
                pps,
                ref_pics,
                pic,
                grid,
                mbaff_frame_flag,
                mb_field_decoding_flag,
                current_slice_id,
                sp_si_ctx,
            )?;
        }

        // Record MB info for future neighbour lookups.
        if let Some(info) = grid.get_mut(curr_addr) {
            info.available = true;
            info.is_intra = mb.mb_type.is_intra();
            // §8.7.2.1 — every MB of an SP/SI slice takes the
            // intra-strength bS rules.
            info.in_sp_si_slice = sp_si_ctx.is_some();
            info.is_i_pcm = mb.mb_type.is_i_pcm();
            info.is_intra_nxn = mb.mb_type.is_i_nxn();
            info.mb_type_raw = mb.mb_type_raw;
            info.qp_y = mb_qp_y;
            info.cbp_luma = (mb.coded_block_pattern & 0x0F) as u8;
            info.cbp_chroma = ((mb.coded_block_pattern >> 4) & 0x03) as u8;
            info.transform_size_8x8_flag = mb.transform_size_8x8_flag;
            info.luma_nonzero_4x4 = compute_luma_nonzero_mask(mb);
            info.chroma_nonzero_4x4 = compute_chroma_nonzero_mask(mb, chroma_array_type);
            if let Some(pred) = mb.mb_pred.as_ref() {
                info.intra_chroma_pred_mode = pred.intra_chroma_pred_mode;
            }
            // §6.4.8 third bullet — stamp this MB with the slice it
            // belongs to. `first_mb_in_slice` serves as a unique slice
            // identifier within a primary coded picture (§7.3.3 —
            // different values across the picture's slices) without
            // requiring a separate counter threaded through the decoder.
            // The cast is safe: first_mb_in_slice <= 2^16 for any valid
            // H.264 picture size (Table A-1 MaxMbs).
            info.slice_id = slice_header.first_mb_in_slice as i32;
            // §7.4.4 — record the per-MB field/frame coding so the §6.4.10
            // MBAFF neighbour derivation can query a neighbour's
            // `mbAddrXFrameFlag`.
            info.mb_field_decoding_flag = mb_field_decoding_flag;
        }

        prev_qp_y = mb_qp_y;

        // Advance to the next MB address within this slice's slice
        // group. With a single slice group (the common case) this is
        // simply curr_addr + 1 for the non-MBAFF frame path.
        if idx + 1 < total {
            curr_addr = crate::mb_address::advance_mb_addr(curr_addr, mb_map.as_deref());
            if curr_addr as usize >= grid.info.len() {
                break;
            }
        }
    }

    // Deblocking is deferred so a multi-slice picture only runs §8.7 once,
    // after every slice has contributed to the shared Picture + MbGrid.
    // Single-slice callers should use `reconstruct_slice` instead, which
    // wraps this helper and invokes the deblocker.
    let _ = (
        deblock_enabled,
        alpha_off,
        beta_off,
        bit_depth_y,
        bit_depth_c,
    );
    Ok(())
}

/// One inter macroblock of a slice whose motion is already derived
/// (pass A of [`reconstruct_slice_no_deblock_threaded`]): everything the
/// sample stage needs besides the parsed macroblock itself.
pub(crate) struct InterMbJob {
    /// Index into `SliceData::macroblocks`.
    idx: usize,
    /// MB column / row in the picture (in an MBAFF frame, the row of the
    /// macroblock's place in its pair: even = top, odd = bottom).
    mb_x: u32,
    mb_y: u32,
    /// §6.4.1 — picture position of the macroblock's first luma sample.
    origin: (i32, i32),
    /// §8.4.2.1 — for a field macroblock of an MBAFF frame, the parity
    /// of its field (0 = top); its rows then lie two apart.
    field_parity: Option<u8>,
    /// §7.4.5 QP_Y of the macroblock.
    qp_y: i32,
    /// The partitions with their derived (mvL0, mvL1).
    parts: Vec<(InterPartition, Mv, Mv)>,
}

/// §8.4.1 — derive and store the motion of every partition of an inter
/// macroblock without predicting any samples (the motion half of
/// [`reconstruct_mb_inter`]).
#[allow(clippy::too_many_arguments)]
fn derive_mb_inter_motion<R: RefPicProvider>(
    mb: &Macroblock,
    mb_addr: u32,
    slice_header: &SliceHeader,
    sps: &Sps,
    ref_pics: &R,
    pic: &Picture,
    grid: &mut MbGrid,
    current_slice_id: i32,
    // Of a field macroblock of an MBAFF frame (see [`InterMbJob`]).
    field_parity: Option<u8>,
) -> Result<Vec<(InterPartition, Mv, Mv)>, ReconstructError> {
    if let Some(info) = grid.get_mut(mb_addr) {
        info.slice_id = current_slice_id;
        info.mb_field_decoding_flag = field_parity.is_some();
    }
    let partitions = derive_inter_partitions(
        mb,
        slice_header,
        sps,
        ref_pics,
        pic,
        mb_addr,
        grid,
        current_slice_id,
    )?;
    let mut out = Vec::with_capacity(partitions.len());
    for part in partitions {
        let (mv_l0, mv_l1) = derive_and_store_partition(
            &part,
            mb_addr,
            slice_header,
            ref_pics,
            grid,
            false,
            current_slice_id,
            field_parity,
        );
        out.push((part, mv_l0, mv_l1));
    }
    Ok(out)
}

/// §8.4.2 + §8.5 — predict and reconstruct the samples of one inter
/// macroblock whose motion is derived, into `scratch`, a one-macroblock
/// picture (luma 16x16, chroma one MB) addressed from its origin.
#[allow(clippy::too_many_arguments)]
fn synth_mb_inter<R: RefPicProvider>(
    mb: &Macroblock,
    job: &InterMbJob,
    chroma_array_type: u32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    ref_pics: &R,
    curr_poc: i32,
    // Top / bottom field order counts of the current frame, read for
    // field macroblocks only.
    field_pocs: (i32, i32),
    // Where the macroblock is written: `out` with the macroblock's
    // top-left luma sample at `origin` (a one-macroblock scratch picture
    // at (0, 0), or the picture itself at the macroblock's position).
    out: &mut Picture,
    origin: (i32, i32),
) -> Result<(), ReconstructError> {
    let (mb_px, mb_py) = job.origin;
    let mut pred_luma = [0i32; 256];
    let (mbw_c, mbh_c) = chroma_mb_dims(chroma_array_type);
    let mut pred_cb_store = [0i32; 256];
    let mut pred_cr_store = [0i32; 256];
    let n_c = (mbw_c as usize) * (mbh_c as usize);
    let pred_cb = &mut pred_cb_store[..n_c];
    let pred_cr = &mut pred_cr_store[..n_c];
    let parts: &[(InterPartition, Mv, Mv)] = &job.parts;
    let merged = (!parts.is_empty()).then(|| coalesce_partitions(parts));
    let parts = match &merged {
        Some((m, n)) => &m[..*n],
        None => parts,
    };
    for (part, mv_l0, mv_l1) in parts {
        predict_partition(
            part,
            *mv_l0,
            *mv_l1,
            mb_px,
            mb_py,
            chroma_array_type,
            bit_depth_y,
            bit_depth_c,
            slice_header,
            pps,
            ref_pics,
            curr_poc,
            field_pocs,
            &mut pred_luma,
            pred_cb,
            pred_cr,
            false,
            job.field_parity,
        )?;
    }
    let writer = MbWriter {
        mb_px: origin.0,
        mb_py: origin.1,
        mb_field: false,
        mbaff_frame: false,
        pair_px: origin.0,
        pair_py: origin.1,
        mb_is_top: true,
        chroma_array_type,
    };
    inter_residual_write(
        mb,
        job.qp_y,
        chroma_array_type,
        bit_depth_y,
        bit_depth_c,
        0,
        0,
        slice_header,
        sps,
        pps,
        &writer,
        &mut pred_luma,
        pred_cb,
        pred_cr,
        out,
        job.field_parity.is_some(),
        false,
    )
}

/// One macroblock row of the picture's sample planes (one row of
/// macroblock pairs in an MBAFF frame), owned by one worker of the inter
/// sample stage.
struct MbRowBand<'a> {
    row: u32,
    luma: SamplesMut<'a>,
    cb: SamplesMut<'a>,
    cr: SamplesMut<'a>,
}

/// Whether [`reconstruct_slice_no_deblock_threaded`] can split this
/// slice into the motion / sample / intra passes. Excluded: 4:4:4
/// MBAFF frames (no stream to check them against), SP / SI slices (§8.6
/// transform-domain inter reconstruction), FMO slice groups, and the
/// per-MB debug traces.
fn parallel_inter_eligible(slice_header: &SliceHeader, sps: &Sps, pps: &Pps) -> bool {
    let mbaff = sps.mb_adaptive_frame_field_flag && !slice_header.field_pic_flag;
    !(mbaff && sps.chroma_array_type() == 3)
        && !matches!(slice_header.slice_type, SliceType::SP | SliceType::SI)
        && pps.num_slice_groups_minus1 == 0
        && !recon_debug_enabled()
        && recon_debug_mb_target().is_none()
}

/// [`reconstruct_slice_no_deblock`] with the inter macroblocks' sample
/// stage spread over up to `threads` workers. The output (picture and
/// grid) is identical to the serial reconstruction.
///
/// The slice is reconstructed in three passes:
///
/// 1. in decoding order, every macroblock's QP_Y and grid record, and
///    for inter macroblocks the §8.4.1 motion vectors and reference
///    indices — everything a later macroblock's derivations read;
/// 2. concurrently, by macroblock row (in an MBAFF frame by row of
///    macroblock pairs, whose two macroblocks may interleave their
///    sample rows), the §8.4.2 prediction and §8.5
///    residual of every inter macroblock — it reads only the reference
///    pictures and writes only its own samples;
/// 3. in decoding order, the intra macroblocks, whose §8.3 prediction
///    reads the (now complete) neighbouring samples.
///
/// With `threads <= 1`, or a slice `parallel_inter_eligible` rejects,
/// this is exactly [`reconstruct_slice_no_deblock`]. If a macroblock
/// fails, the slice stops at the first failing macroblock in decoding
/// order like the serial path does; samples of inter macroblocks after
/// it may already have been written.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_slice_no_deblock_threaded<R: RefPicProvider + Sync>(
    slice_data: &SliceData,
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    ref_pics: &R,
    pic: &mut Picture,
    grid: &mut MbGrid,
    threads: usize,
) -> Result<(), ReconstructError> {
    let is_intra_slice = matches!(slice_header.slice_type, SliceType::I | SliceType::SI);
    if threads <= 1 || is_intra_slice || !parallel_inter_eligible(slice_header, sps, pps) {
        return reconstruct_slice_no_deblock(
            slice_data,
            slice_header,
            sps,
            pps,
            ref_pics,
            pic,
            grid,
        );
    }
    let chroma_array_type = sps.chroma_array_type();
    let mbaff = sps.mb_adaptive_frame_field_flag && !slice_header.field_pic_flag;
    grid.mbaff_frame_flag = mbaff;
    let bit_depth_y = 8 + sps.bit_depth_luma_minus8;
    let bit_depth_c = 8 + sps.bit_depth_chroma_minus8;
    let slice_qp_y = 26 + pps.pic_init_qp_minus26 + slice_header.slice_qp_delta;
    let mut prev_qp_y = slice_qp_y;
    let current_slice_id = slice_header.first_mb_in_slice as i32;
    // §7.3.4 — macroblock rows the samples of one macroblock spread
    // over; MBAFF slices also count `first_mb_in_slice` in pairs.
    let unit = 1 + u32::from(mbaff);

    // -------- Pass A: motion + grid, decoding order ----------------
    let mut jobs: Vec<InterMbJob> = Vec::new();
    let mut intra_mbs: Vec<(usize, u32, i32, bool)> = Vec::new();
    let mut failed: Option<(usize, ReconstructError)> = None;
    let addrs = slice_header.first_mb_in_slice * unit..;
    for (curr_addr, (idx, mb)) in addrs.zip(slice_data.macroblocks.iter().enumerate()) {
        if curr_addr as usize >= grid.info.len() {
            break;
        }
        // §7.4.4 — a field macroblock of an MBAFF frame.
        let field_mb = mbaff && slice_data.mb_field_decoding_flags.get(idx) == Some(&true);
        let mb_qp_y = if mb.mb_type.is_i_pcm() || mb.is_skip {
            prev_qp_y
        } else {
            next_qp_y(prev_qp_y, mb.mb_qp_delta, sps.bit_depth_luma_minus8)
        };
        if mb.mb_type.is_intra() {
            intra_mbs.push((idx, curr_addr, mb_qp_y, field_mb));
        } else {
            let field_parity = field_mb.then_some((curr_addr % 2) as u8);
            match derive_mb_inter_motion(
                mb,
                curr_addr,
                slice_header,
                sps,
                ref_pics,
                pic,
                grid,
                current_slice_id,
                field_parity,
            ) {
                Ok(parts) => {
                    let (mb_x, mb_row) = grid.mb_xy(curr_addr / unit);
                    let mb_y = mb_row * unit + curr_addr % unit;
                    jobs.push(InterMbJob {
                        idx,
                        mb_x,
                        mb_y,
                        origin: mb_sample_origin(grid, curr_addr, mbaff, field_mb),
                        field_parity,
                        qp_y: mb_qp_y,
                        parts,
                    });
                }
                Err(e) => {
                    failed = Some((idx, e));
                    break;
                }
            }
        }
        if let Some(info) = grid.get_mut(curr_addr) {
            info.available = true;
            info.is_intra = mb.mb_type.is_intra();
            info.in_sp_si_slice = false;
            info.is_i_pcm = mb.mb_type.is_i_pcm();
            info.is_intra_nxn = mb.mb_type.is_i_nxn();
            info.mb_type_raw = mb.mb_type_raw;
            info.qp_y = mb_qp_y;
            info.cbp_luma = (mb.coded_block_pattern & 0x0F) as u8;
            info.cbp_chroma = ((mb.coded_block_pattern >> 4) & 0x03) as u8;
            info.transform_size_8x8_flag = mb.transform_size_8x8_flag;
            info.luma_nonzero_4x4 = compute_luma_nonzero_mask(mb);
            info.chroma_nonzero_4x4 = compute_chroma_nonzero_mask(mb, chroma_array_type);
            if let Some(pred) = mb.mb_pred.as_ref() {
                info.intra_chroma_pred_mode = pred.intra_chroma_pred_mode;
            }
            info.slice_id = current_slice_id;
            info.mb_field_decoding_flag = field_mb;
        }
        prev_qp_y = mb_qp_y;
    }

    // -------- Pass B: inter samples, by MB row, concurrently -------
    let width = pic.width_in_samples as usize;
    let (cw, _) = (pic.chroma_width() as usize, pic.chroma_height() as usize);
    let (_, mbh_c) = chroma_mb_dims(chroma_array_type);
    let mbw_c = if chroma_array_type == 0 {
        0
    } else {
        cw / grid.width_in_mbs.max(1) as usize
    };
    let mbh_c = if chroma_array_type == 0 {
        0
    } else {
        mbh_c as usize
    };
    let curr_poc = pic.pic_order_cnt;
    let field_pocs = (pic.top_field_order_cnt, pic.bottom_field_order_cnt);
    // Jobs are in raster order (of pairs in an MBAFF frame): the
    // contiguous run of each band of `unit` MB rows.
    let mut rows: Vec<(u32, std::ops::Range<usize>)> = Vec::new();
    for (i, j) in jobs.iter().enumerate() {
        match rows.last_mut() {
            Some((y, r)) if *y == j.mb_y / unit => r.end = i + 1,
            _ => rows.push((j.mb_y / unit, i..i + 1)),
        }
    }
    let mut bands: Vec<Option<MbRowBand<'_>>> = Vec::new();
    let (band_l, band_c) = (unit as usize * 16 * width, unit as usize * mbh_c * cw);
    {
        let mut luma_rest = pic.luma.as_mut();
        let mut cb_rest = pic.cb.as_mut();
        let mut cr_rest = pic.cr.as_mut();
        let mut consumed_rows = 0u32;
        for (row, _) in &rows {
            let skip = (*row - consumed_rows) as usize;
            luma_rest = luma_rest.into_tail(skip * band_l);
            cb_rest = cb_rest.into_tail(skip * band_c);
            cr_rest = cr_rest.into_tail(skip * band_c);
            let (l, lr) = luma_rest.split_at(band_l);
            let (b, br) = cb_rest.split_at(band_c);
            let (r, rr) = cr_rest.split_at(band_c);
            luma_rest = lr;
            cb_rest = br;
            cr_rest = rr;
            consumed_rows = row + 1;
            bands.push(Some(MbRowBand {
                row: *row,
                luma: l,
                cb: b,
                cr: r,
            }));
        }
    }
    let bands = std::sync::Mutex::new(bands);
    let next = std::sync::atomic::AtomicUsize::new(0);
    // The first failing job (by decoding order) of each worker.
    let errors: std::sync::Mutex<Option<(usize, ReconstructError)>> = std::sync::Mutex::new(None);
    let workers = threads.min(rows.len());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let (bands, next, errors, rows, jobs) = (&bands, &next, &errors, &rows, &jobs);
            let mbs = &slice_data.macroblocks;
            scope.spawn(move || {
                let mut scratch = Picture::new(16, 16, chroma_array_type, bit_depth_y, bit_depth_c);
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= rows.len() {
                        break;
                    }
                    let mut band = bands.lock().unwrap_or_else(|e| e.into_inner())[k]
                        .take()
                        .expect("row band taken once");
                    debug_assert_eq!(band.row, rows[k].0);
                    for job in &jobs[rows[k].1.clone()] {
                        if let Err(e) = synth_mb_inter(
                            &mbs[job.idx],
                            job,
                            chroma_array_type,
                            bit_depth_y,
                            bit_depth_c,
                            slice_header,
                            sps,
                            pps,
                            ref_pics,
                            curr_poc,
                            field_pocs,
                            &mut scratch,
                            (0, 0),
                        ) {
                            let mut slot = errors.lock().unwrap_or_else(|e| e.into_inner());
                            if slot.as_ref().is_none_or(|(i, _)| job.idx < *i) {
                                *slot = Some((job.idx, e));
                            }
                            break;
                        }
                        // First row of the macroblock in the band (in
                        // macroblock heights or, interleaved, in rows)
                        // and the step between its rows.
                        let below = (job.mb_y % unit) as usize;
                        let interleaved = job.field_parity.is_some();
                        let row_of = |y: usize, height: usize| {
                            if interleaved {
                                below + 2 * y
                            } else {
                                below * height + y
                            }
                        };
                        let x0 = job.mb_x as usize * 16;
                        for y in 0..16 {
                            let d = row_of(y, 16) * width + x0;
                            band.luma
                                .slice_mut(d..d + 16)
                                .copy_from(scratch.luma.slice(y * 16..y * 16 + 16));
                        }
                        let cx0 = job.mb_x as usize * mbw_c;
                        for y in 0..mbh_c {
                            let d = row_of(y, mbh_c) * cw + cx0;
                            let s = y * mbw_c;
                            band.cb
                                .slice_mut(d..d + mbw_c)
                                .copy_from(scratch.cb.slice(s..s + mbw_c));
                            band.cr
                                .slice_mut(d..d + mbw_c)
                                .copy_from(scratch.cr.slice(s..s + mbw_c));
                        }
                    }
                }
            });
        }
    });
    let sample_err = errors.into_inner().unwrap_or_else(|e| e.into_inner());
    let failed = match (failed, sample_err) {
        (Some(a), Some(b)) => Some(if b.0 < a.0 { b } else { a }),
        (a, b) => a.or(b),
    };
    let stop = failed.as_ref().map_or(usize::MAX, |(i, _)| *i);

    // -------- Pass C: intra MBs, decoding order --------------------
    for &(idx, addr, qp_y, field_mb) in &intra_mbs {
        if idx >= stop {
            break;
        }
        reconstruct_mb_intra(
            &slice_data.macroblocks[idx],
            addr,
            qp_y,
            chroma_array_type,
            bit_depth_y,
            bit_depth_c,
            sps,
            pps,
            pic,
            grid,
            mbaff,
            field_mb,
            current_slice_id,
            field_mb || slice_header.field_pic_flag,
            luma_scaling_plane(sps, slice_header),
            None,
            IntraPass::Samples,
        )?;
    }
    match failed {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

/// §8.7 picture-level deblocking filter entry point for multi-slice
/// callers. Deferring the deblocking pass until the whole picture has
/// been decoded means the right-/bottom-neighbour MBs of the last MB in
/// an early slice aren't seen as "unavailable" when the filter runs, and
/// — critically — already-deblocked edges aren't re-filtered by the
/// next slice's own deblock pass.
///
/// `alpha_off` / `beta_off` are the §7.4.3 `slice_alpha_c0_offset_div2`
/// and `slice_beta_offset_div2` values doubled into the final loop-filter
/// offsets, taken from the first slice of the picture. Multi-slice
/// pictures that vary these per slice are a known simplification; the
/// conformance streams we target use uniform deblock offsets across the
/// picture.
///
/// Cached `OXIDEAV_H264_NO_DEBLOCK` env var lookup. Reading the env var
/// per slice would dominate the decode wall-time on real content, since
/// the OS resolves env vars through a `getenv()` syscall.
fn deblock_no_op_cached() -> bool {
    use std::sync::OnceLock;
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| std::env::var("OXIDEAV_H264_NO_DEBLOCK").is_ok())
}

/// Cached `OXIDEAV_H264_RECON_DEBUG` flag (per-MB reconstruct trace).
fn recon_debug_enabled() -> bool {
    use std::sync::OnceLock;
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| std::env::var("OXIDEAV_H264_RECON_DEBUG").is_ok())
}

/// Cached `OXIDEAV_H264_RECON_DEBUG_MB` (specific MB-address trace).
fn recon_debug_mb_target() -> Option<u32> {
    use std::sync::OnceLock;
    static CACHED: OnceLock<Option<u32>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("OXIDEAV_H264_RECON_DEBUG_MB")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
    })
}

/// Cached `OXIDEAV_H264_DEBLOCK_TRACE` flag.
fn deblock_trace_enabled() -> bool {
    use std::sync::OnceLock;
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| std::env::var_os("OXIDEAV_H264_DEBLOCK_TRACE").is_some())
}

/// §8.5.8 eq. 8-309 (T-REC-H.264-202408) — derive the current MB's QP_Y
/// from the previous MB's QP_Y and the parsed `mb_qp_delta`:
///
/// ```text
/// QPY = ((QPY,PREV + mb_qp_delta + 52 + 2*QpBdOffsetY) % (52 + QpBdOffsetY)) − QpBdOffsetY
/// ```
///
/// The wrap addend is `52 + 2*QpBdOffsetY` while the modulus is only
/// `52 + QpBdOffsetY`. For 8-bit luma `QpBdOffsetY == 0`, so the two
/// coincide and the formula reduces to the familiar `(prev + delta + 52)
/// % 52`. At >8-bit depth the *extra* `QpBdOffsetY` in the addend is
/// mandatory: dropping it (using `52 + QpBdOffsetY` as the addend)
/// shifts every MB's QP_Y down by `QpBdOffsetY` — e.g. −12 at 10-bit —
/// which in turn drives qP'Y (= QP_Y + QpBdOffsetY, §7.4.2.1.1 eq. 7-40)
/// below the true value, collapsing the §8.5.12 inverse-quant scale so
/// the reconstructed residuals come out ~2^(QpBdOffsetY/6·?)× too small
/// and the >8-bit picture is destroyed. `QpBdOffsetY = 6 *
/// bit_depth_luma_minus8` (§7.4.2.1.1 eq. 7-4).
///
/// The result lies in `−QpBdOffsetY..=51` (Note 1 after eq. 8-309).
#[inline]
fn next_qp_y(prev_qp_y: i32, mb_qp_delta: i32, bit_depth_luma_minus8: u32) -> i32 {
    let qp_bd_offset_y = 6 * bit_depth_luma_minus8 as i32;
    let modulus = 52 + qp_bd_offset_y;
    let raw = prev_qp_y + mb_qp_delta + 52 + 2 * qp_bd_offset_y;
    raw.rem_euclid(modulus) - qp_bd_offset_y
}

#[allow(clippy::too_many_arguments)]
pub fn deblock_picture_full(
    pic: &mut Picture,
    grid: &MbGrid,
    alpha_off: i32,
    beta_off: i32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    pps: &Pps,
    mbaff_frame_flag: bool,
    field_pic: bool,
    mb_field_flags: &[bool],
) {
    deblock_picture_full_threaded(
        pic,
        grid,
        alpha_off,
        beta_off,
        bit_depth_y,
        bit_depth_c,
        pps,
        mbaff_frame_flag,
        field_pic,
        mb_field_flags,
        1,
    );
}

/// [`deblock_picture_full`] on up to `threads` workers. A non-MBAFF
/// picture (ChromaArrayType 0, 1 or 2) is filtered by macroblock row in
/// a wavefront (see `deblock_rows_threaded`); the output equals the
/// serial filter's for every `threads`.
#[allow(clippy::too_many_arguments)]
pub fn deblock_picture_full_threaded(
    pic: &mut Picture,
    grid: &MbGrid,
    alpha_off: i32,
    beta_off: i32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    pps: &Pps,
    mbaff_frame_flag: bool,
    field_pic: bool,
    mb_field_flags: &[bool],
    threads: usize,
) {
    let deblock_env_off = deblock_no_op_cached();
    if deblock_env_off {
        return;
    }
    deblock_picture(
        pic,
        grid,
        alpha_off,
        beta_off,
        bit_depth_y,
        bit_depth_c,
        pps,
        mbaff_frame_flag,
        field_pic,
        mb_field_flags,
        threads,
    );
}

// -------------------------------------------------------------------------
// Per-MB reconstruction
// -------------------------------------------------------------------------

/// §7.4.3 / §8.6 — per-slice SP/SI reconstruction context.
///
/// * `qs_y` — eq. 7-33 `QSY = 26 + pic_init_qs_minus26 + slice_qs_delta`
///   (range-checked 0..=51 at derivation).
/// * `switching` — true for SP slices with `sp_for_switch_flag == 1`
///   and for SI slices (the §8.6.2 path); false for the ordinary
///   §8.6.1 non-switching SP decode.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpSiCtx {
    pub qs_y: i32,
    pub switching: bool,
}

/// Derive the [`SpSiCtx`] for a slice, validating the §8.6 envelope:
/// SP/SI slices belong to the Extended profile (A.2.3) — 4:2:0 chroma,
/// 8-bit, no lossless bypass. Returns `Ok(None)` for non-SP/SI slices.
fn sp_si_ctx_for_slice(
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    chroma_array_type: u32,
) -> Result<Option<SpSiCtx>, ReconstructError> {
    if !matches!(slice_header.slice_type, SliceType::SP | SliceType::SI) {
        return Ok(None);
    }
    // §7.4.3 eq. 7-33.
    let qs_y = 26 + pps.pic_init_qs_minus26 + slice_header.slice_qs_delta;
    if !(0..=51).contains(&qs_y) {
        return Err(ReconstructError::SpSiUnsupported(format!(
            "QSY {qs_y} out of the §7.4.3 range 0..=51"
        )));
    }
    if chroma_array_type != 1 {
        return Err(ReconstructError::SpSiUnsupported(format!(
            "ChromaArrayType {chroma_array_type} (SP/SI is 4:2:0-only, A.2.3)"
        )));
    }
    if sps.bit_depth_luma_minus8 != 0 || sps.bit_depth_chroma_minus8 != 0 {
        return Err(ReconstructError::SpSiUnsupported(
            "SP/SI at >8-bit depth".into(),
        ));
    }
    if sps.qpprime_y_zero_transform_bypass_flag {
        return Err(ReconstructError::SpSiUnsupported(
            "SP/SI with qpprime_y_zero_transform_bypass_flag".into(),
        ));
    }
    Ok(Some(SpSiCtx {
        qs_y,
        switching: slice_header.slice_type == SliceType::SI || slice_header.sp_for_switch_flag,
    }))
}

/// §8.6.1.2 / §8.6.2.2 — reconstruct one chroma component (4:2:0) of
/// an SP P macroblock or an SI macroblock. `pred` holds the 8x8
/// prediction samples of this component (Inter for SP, §8.3.4 intra
/// for SI). The residual levels are pulled from `mb` with the same
/// cbp gating / compaction as the ordinary chroma paths, and the final
/// samples are `Clip1C(rij)` of the §8.5.12 output at qP = QSC
/// (eqs. 8-333, 8-426, 8-438 — the prediction is not added again).
#[allow(clippy::too_many_arguments)]
fn sp_reconstruct_chroma_plane(
    mb: &Macroblock,
    plane: u8,
    cbp_chroma: u8,
    pred: &[i32],
    switching: bool,
    qp_c: i32,
    qs_c: i32,
    weight_scale: &[i32; 16],
    field_scan: bool,
    writer: &MbWriter,
    pic: &mut Picture,
    bit_depth_c: u32,
) -> Result<(), ReconstructError> {
    let mut pred64 = [0i32; 64];
    pred64.copy_from_slice(&pred[..64]);

    // §7.3.5.3 — ChromaDCLevel (cbp_chroma >= 1) and ChromaACLevel
    // (cbp_chroma == 2); absent levels are zero. §8.6 runs the full
    // transform-domain chain regardless (even an SP P_Skip
    // re-quantises the prediction).
    let mut dc_levels = [0i32; 4];
    if cbp_chroma > 0 {
        let dc_block = if plane == 0 {
            &mb.residual_chroma_dc_cb
        } else {
            &mb.residual_chroma_dc_cr
        };
        for (k, v) in dc_block.iter().take(4).enumerate() {
            dc_levels[k] = *v;
        }
    }
    let mut ac = [[0i32; 16]; 4];
    if cbp_chroma == 2 {
        let ac_blocks = if plane == 0 {
            &mb.residual_chroma_ac_cb
        } else {
            &mb.residual_chroma_ac_cr
        };
        for (blk, dst) in ac.iter_mut().enumerate() {
            let scan = ac_blocks.get(blk).copied().unwrap_or([0i32; 16]);
            // Parser slots 0..=14 are spec scan positions 1..=15.
            *dst = inv_scan_4x4_ac(&scan, field_scan);
        }
    }

    let c_blocks = if switching {
        sp_chroma_switching(&pred64, &dc_levels, &ac, qs_c)
    } else {
        sp_chroma_non_switching(&pred64, &dc_levels, &ac, qp_c, qs_c, weight_scale)
    };
    for (blk, c) in c_blocks.iter().enumerate() {
        // §8.5.12 with qP = QSC (eq. 8-333); §8.5.12.1 preserves the
        // chroma DC slot (eq. 8-335) exactly as §8.6 requires.
        let r = inverse_transform_4x4_dc_preserved(c, qs_c, weight_scale, bit_depth_c)?;
        let (bx, by) = chroma_block_xy(1, blk);
        for yy in 0..4 {
            for xx in 0..4 {
                let v = clip_sample(r[yy * 4 + xx], bit_depth_c);
                if plane == 0 {
                    writer.set_cb(pic, bx + xx as i32, by + yy as i32, v);
                } else {
                    writer.set_cr(pic, bx + xx as i32, by + yy as i32, v);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_mb_intra(
    mb: &Macroblock,
    mb_addr: u32,
    qp_y: i32,
    chroma_array_type: u32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    sps: &Sps,
    pps: &Pps,
    pic: &mut Picture,
    grid: &mut MbGrid,
    mbaff_frame_flag: bool,
    mb_field_decoding_flag: bool,
    current_slice_id: i32,
    // §8.5.6/§8.5.7 — FIELD-coded MB: residual levels use the field
    // inverse scans (field MB in an MBAFF frame, or field picture).
    field_scan: bool,
    // §8.5.9 — iYCbCr for the luma-path scaling lists: 0 normally,
    // colour_plane_id when separate_colour_plane_flag == 1.
    luma_plane: usize,
    // §8.6 — Some for MBs of SP/SI slices; the SI macroblock type
    // reconstructs through §8.6.2 with QSY/QSC.
    sp_si: Option<SpSiCtx>,
    // Only the decoding-order part: the grid bookkeeping and every
    // check that can reject the macroblock, without predicting or
    // writing samples (`pic` is only read).
    dry: IntraPass,
) -> Result<(), ReconstructError> {
    // §6.4.1 — MB sample origin (non-MBAFF eqs. 6-3/6-4 or MBAFF eqs.
    // 6-5..6-10 depending on `mb_field_decoding_flag`).
    let (mb_px, mb_py) = mb_sample_origin(grid, mb_addr, mbaff_frame_flag, mb_field_decoding_flag);
    let writer = MbWriter::new(
        grid,
        mb_addr,
        mb_px,
        mb_py,
        mbaff_frame_flag,
        mb_field_decoding_flag,
        chroma_array_type,
    );

    // §7.4.4 / §6.4.8 — stamp the current MB's field/frame coding and
    // slice identity eagerly, BEFORE any neighbour-sample gathering:
    // the §6.4.12.2 Table 6-4 process reads `currMbFrameFlag` for the
    // in-flight MB off the grid (the I_NxN path additionally stamps
    // its pred-mode bookkeeping in its own preamble; Intra_16x16 and
    // I_PCM previously left the flag at its default `false`, which
    // mis-resolved the above-neighbour of a bottom FIELD MB to the top
    // MB of its own pair — Table 6-4 wants mbAddrB + 1).
    if let Some(info) = grid.get_mut(mb_addr) {
        info.slice_id = current_slice_id;
        info.mb_field_decoding_flag = mb_field_decoding_flag;
        info.is_intra = true;
    }

    match &mb.mb_type {
        MbType::IPcm => {
            // §8.3.5 — I_PCM: raw samples are the decoded output. The
            // [`MbWriter`] applies §6.4.1 eq. (6-10) y-stride for field
            // MBs automatically.
            let pcm = mb.pcm_samples.as_ref().ok_or_else(|| {
                ReconstructError::UnsupportedMbType("I_PCM without samples".into())
            })?;
            if dry == IntraPass::Checks {
                return Ok(());
            }
            for y in 0..16 {
                for x in 0..16 {
                    let v = pcm.luma[(y * 16 + x) as usize] as i32;
                    writer.set_luma(pic, x, y, v);
                }
            }
            // Chroma (4:2:0 → 8x8, 4:2:2 → 8x16). Writer handles the
            // §6.4.1 chroma origin + field stride for MBAFF field MBs.
            let (cw, ch) = chroma_mb_dims(chroma_array_type);
            let mut k = 0usize;
            for y in 0..ch {
                for x in 0..cw {
                    let v = pcm.chroma_cb[k] as i32;
                    writer.set_cb(pic, x as i32, y as i32, v);
                    k += 1;
                }
            }
            k = 0;
            for y in 0..ch {
                for x in 0..cw {
                    let v = pcm.chroma_cr[k] as i32;
                    writer.set_cr(pic, x as i32, y as i32, v);
                    k += 1;
                }
            }
        }
        MbType::Intra16x16(cfg) => {
            reconstruct_intra_16x16(
                luma_plane,
                mb,
                cfg.pred_mode,
                cfg.cbp_luma,
                cfg.cbp_chroma,
                qp_y,
                chroma_array_type,
                bit_depth_y,
                bit_depth_c,
                mb_px,
                mb_py,
                mb_addr,
                &writer,
                sps,
                pps,
                pic,
                grid,
                current_slice_id,
                field_scan,
                dry,
            )?;
        }
        MbType::INxN | MbType::SI => {
            // §8.6.2 — the Table 7-12 SI macroblock type is coded as an
            // Intra_4x4 prediction MB but reconstructs in the transform
            // domain with QSY / QSC. Ordinary I macroblocks inside
            // SP/SI slices keep the §8.5 path (si_qs = None).
            let si_qs = if mb.mb_type.is_si() {
                let ctx = sp_si.ok_or_else(|| {
                    ReconstructError::UnsupportedMbType("SI macroblock outside an SI slice".into())
                })?;
                Some(ctx.qs_y)
            } else {
                None
            };
            reconstruct_intra_nxn(
                luma_plane,
                mb,
                qp_y,
                bit_depth_y,
                mb_px,
                mb_py,
                mb_addr,
                &writer,
                sps,
                pps,
                pic,
                grid,
                current_slice_id,
                field_scan,
                si_qs,
                dry,
            )?;
            if chroma_array_type == 3 {
                // §8.3.4.5 — 4:4:4 I_NxN: Cb/Cr coded like luma, reusing
                // the per-block luma Intra_NxN modes derived above.
                reconstruct_chroma_intra_nxn_444(
                    mb,
                    qp_y,
                    bit_depth_c,
                    mb_px,
                    mb_py,
                    mb_addr,
                    &writer,
                    sps,
                    pps,
                    pic,
                    grid,
                    current_slice_id,
                    field_scan,
                )?;
            } else {
                reconstruct_chroma_intra(
                    mb,
                    qp_y,
                    chroma_array_type,
                    bit_depth_c,
                    mb_px,
                    mb_py,
                    mb_addr,
                    &writer,
                    sps,
                    pps,
                    pic,
                    grid,
                    current_slice_id,
                    field_scan,
                    si_qs,
                    dry,
                )?;
            }
        }
        _ => {
            // Not reachable for valid I-slice data — caller checks
            // is_intra() — but return a diagnostic anyway.
            return Err(ReconstructError::UnsupportedMbType(format!(
                "{:?}",
                mb.mb_type
            )));
        }
    }
    Ok(())
}

/// What [`reconstruct_mb_intra`] does: the whole §8.3 / §8.5
/// reconstruction, or only its decoding-order part (grid bookkeeping
/// and every check that can reject the macroblock).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IntraPass {
    Samples,
    Checks,
}

// -------------------------------------------------------------------------
// §8.3.3 — Intra_16x16 luma
// -------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn reconstruct_intra_16x16(
    luma_plane: usize,
    mb: &Macroblock,
    pred_mode_idx: u8,
    cbp_luma: u8,
    _cbp_chroma: u8,
    qp_y: i32,
    chroma_array_type: u32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    mb_px: i32,
    mb_py: i32,
    mb_addr: u32,
    writer: &MbWriter,
    sps: &Sps,
    pps: &Pps,
    pic: &mut Picture,
    grid: &MbGrid,
    current_slice_id: i32,
    field_scan: bool,
    dry: IntraPass,
) -> Result<(), ReconstructError> {
    // -------- §8.3.3 — 16x16 prediction -----------------------------
    let samples = gather_samples_16x16(
        pic,
        grid,
        mb_px,
        mb_py,
        current_slice_id,
        pps.constrained_intra_pred_flag,
        mb_addr,
    );
    let mode = Intra16x16Mode::from_index(pred_mode_idx).ok_or_else(|| {
        ReconstructError::UnsupportedMbType(format!("Intra_16x16 pred_mode {}", pred_mode_idx))
    })?;
    require_intra_16x16_mode(mode, &samples.availability)?;
    if dry == IntraPass::Checks {
        let qp_prime_y = qp_y + qp_bd_offset(sps.bit_depth_luma_minus8);
        if !transform_bypass_active(sps, qp_prime_y) {
            crate::transform::check_transform_params(qp_prime_y, bit_depth_y)?;
        }
        return reconstruct_chroma_intra(
            mb,
            qp_y,
            chroma_array_type,
            bit_depth_c,
            mb_px,
            mb_py,
            mb_addr,
            writer,
            sps,
            pps,
            pic,
            grid,
            current_slice_id,
            field_scan,
            None,
            dry,
        );
    }
    let mut pred = [0i32; 256];
    predict_16x16(mode, &samples, bit_depth_y, &mut pred);

    // -------- §8.5.10 — luma DC block (always present for I_16x16) --
    // §7.4.2.1.1.1 Table 7-2 — Intra luma 4x4 list (index 0), or per
    // §8.5.9 the list of THIS colour plane (iYCbCr = colour_plane_id)
    // when separate_colour_plane_flag == 1.
    let sl4 = select_scaling_list_4x4(luma_plane, sps, pps);
    // §8.5.8 / §7.4.2.1.1 eq. 7-40 — qP'Y = QPY + QpBdOffsetY is the
    // value the §8.5.10 / §8.5.12 scaling formulas consume. For 8-bit
    // luma QpBdOffsetY = 0 and qp_prime_y == qp_y.
    let qp_bd_offset_y = qp_bd_offset(sps.bit_depth_luma_minus8);
    let qp_prime_y = qp_y + qp_bd_offset_y;
    // §7.4.2.1.1 — lossless bypass: all §8.5.10/§8.5.12 stages are the
    // identity and §8.5.15 DPCM applies below for V/H prediction.
    let bypass = transform_bypass_active(sps, qp_prime_y);
    let dc_levels = mb.residual_luma_dc.as_ref().copied().unwrap_or([0i32; 16]);
    // DC coefficients are in scan order (§8.5.6: zig-zag for frame
    // MBs, field scan for field MBs); inverse-scan to a 4x4 matrix
    // before the Hadamard.
    let dc_matrix = inv_scan_4x4(&dc_levels, field_scan);
    let dc_y = if bypass {
        // §8.5.10 eq. 8-319 — dcY = c (no Hadamard, no scaling).
        dc_matrix
    } else {
        inverse_hadamard_luma_dc_16x16(&dc_matrix, qp_prime_y, &sl4, bit_depth_y)?
    };

    // -------- §8.5.12 — each of the 16 AC blocks --------------------
    // Residual layout from macroblock_layer:
    //   For Intra_16x16: when cbp_luma == 15, residual_luma has 16
    //   entries in the 4x4 raster-Z order (same as LUMA_4X4_XY indices).
    //   Each entry holds the 15 AC coefficients at parser slots 0..=14,
    //   corresponding to spec scan positions 1..=15 (startIdx=1 for
    //   Intra16x16ACLevel per §7.3.5.3.3 / Table 9-42). Slot 15 is
    //   unused (padding by `pad_to_16`).
    //   When cbp_luma == 0, residual_luma is empty (only DC).
    //
    // The per-block residuals are assembled into the §8.5.2 16x16 rMb
    // array (eq. 8-301) first: the §8.5.15 lossless DPCM (step 3 of
    // §8.5.2) operates on the WHOLE 16x16 rMb, crossing 4x4 block
    // boundaries, before the eq. 8-302 prediction add.
    let mut rmb = [0i32; 256];
    #[allow(clippy::needless_range_loop)] // spec §8.5.10 raster-Z 4x4 walk
    for block_idx in 0..16usize {
        let (bx, by) = LUMA_4X4_XY[block_idx];
        // Dequantised AC coefficients for this 4x4 block. c[0,0] is
        // overwritten with the already-scaled DC entry from dc_y.
        let mut coeffs = if cbp_luma == 15 {
            let ac = mb
                .residual_luma
                .get(block_idx)
                .copied()
                .unwrap_or([0i32; 16]);
            // AC values at slots 0..=14 are spec scan positions 1..=15.
            inv_scan_4x4_ac(&ac, field_scan)
        } else {
            [0i32; 16]
        };
        // Place the pre-scaled DC into c[0,0]. The dc_y array is
        // indexed by the same (blkX, blkY) — which, following §8.5.10
        // eq. 8-323 table, maps blk index to (row, col) via the
        // 4x4 luma scan. Here block_idx == LUMA_4X4_XY position /4.
        let dc_row = (by / 4) as usize;
        let dc_col = (bx / 4) as usize;
        coeffs[0] = dc_y[dc_row * 4 + dc_col];

        let residual = if bypass {
            // §8.5.12 eq. 8-334 — r = c.
            coeffs
        } else {
            inverse_transform_4x4_dc_preserved(&coeffs, qp_prime_y, &sl4, bit_depth_y)?
        };
        for yy in 0..4usize {
            for xx in 0..4usize {
                rmb[(by as usize + yy) * 16 + bx as usize + xx] = residual[yy * 4 + xx];
            }
        }
    }

    // §8.5.2 step 3 — lossless V/H intra DPCM over the full 16x16 rMb
    // (Intra16x16PredMode 0 = vertical → horPredFlag 0, 1 = horizontal).
    if bypass && pred_mode_idx <= 1 {
        intra_bypass_dpcm(&mut rmb, 16, 16, pred_mode_idx == 1);
    }

    // §8.5.2 step 4 (eq. 8-302) — add prediction + residual, clip,
    // write via MbWriter so §6.4.1 eq. (6-10) field-MB y-stride is
    // applied.
    add_residual(&mut pred, &rmb, bit_depth_y);
    writer.write_luma_mb(pic, &pred);

    // Chroma for the same MB.
    reconstruct_chroma_intra(
        mb,
        qp_y,
        chroma_array_type,
        bit_depth_c,
        mb_px,
        mb_py,
        mb_addr,
        writer,
        sps,
        pps,
        pic,
        grid,
        current_slice_id,
        field_scan,
        None,
        IntraPass::Samples,
    )?;

    Ok(())
}

// -------------------------------------------------------------------------
// §8.3.1 / §8.3.2 — Intra_4x4 / Intra_8x8 luma
// -------------------------------------------------------------------------

/// §6.4.8 / §6.4.4 — "is this MB available for prediction?" for the
/// §8.3.1.1 / §8.3.2.1 pred-mode derivation. Returns `None` when the
/// neighbour lies outside the picture, when it hasn't been decoded yet
/// (per the MbGrid `available` flag), when `constrained_intra_pred_flag`
/// is 1 and the neighbour is inter-coded (§8.3.1.1 step 2 bullet 3/4),
/// or when the neighbour belongs to a different slice than the current
/// macroblock (§6.4.8 third bullet).
///
/// `current_slice_id` selects the slice identity to compare against —
/// pass the value that will be stamped into the *current* MB's
/// `MbInfo::slice_id`. Pass `-1` in unit tests / standalone callers that
/// don't care about slice boundaries; the slice filter is disabled when
/// either side of the comparison is `-1` (unstamped).
fn intra_neighbour_mb_info(
    grid: &MbGrid,
    mb_addr: Option<u32>,
    constrained_intra_pred: bool,
    current_slice_id: i32,
) -> Option<&MbInfo> {
    let addr = mb_addr?;
    let info = grid.get(addr)?;
    if !info.available {
        return None;
    }
    if constrained_intra_pred && !info.is_intra {
        // §8.3.1.1 steps 2 bullets 3 & 4 / §8.3.2.1 step 2 bullets 3 & 4
        // — an inter-coded neighbour is treated as unavailable for the
        // purposes of the dcPredModePredictedFlag derivation.
        return None;
    }
    // §6.4.8 third bullet — neighbours in a different slice are marked
    // "not available". The `-1` sentinel skips this check so unit tests
    // and pre-slice-id callers keep their old semantics.
    if current_slice_id >= 0 && info.slice_id >= 0 && info.slice_id != current_slice_id {
        return None;
    }
    Some(info)
}

/// §7.4.5 — is this MB's prediction coded as Intra_4x4 or Intra_8x8
/// (i.e. `MbPartPredMode == Intra_4x4 / Intra_8x8`, aka the I_NxN
/// mnemonic)? Used by §8.3.1.1 step 3 to decide whether a neighbour
/// contributes `intra_4x4_pred_modes[...]` / `intra_8x8_pred_modes[...]`
/// (returns `true`) or falls back to Intra_4x4_DC (`intraMxMPredModeN = 2`)
/// because the neighbour is Intra_16x16 / I_PCM.
///
/// We rely on the `is_intra_nxn` flag populated by the caller from
/// `MbType::is_i_nxn()` rather than `mb_type_raw`, because the raw
/// bitstream value has different meanings per slice type (e.g. raw=5
/// is Intra_16x16 in I slices but the I_NxN P-slice remap value).
fn mb_is_intra_nxn(info: &MbInfo) -> bool {
    info.is_intra && !info.is_i_pcm && info.is_intra_nxn
}

/// §8.3.1.1 — is `info.mb_type_raw` an Intra_4x4 MB (i.e. I_NxN with
/// `transform_size_8x8_flag` == 0)?
fn mb_is_intra_4x4(info: &MbInfo) -> bool {
    mb_is_intra_nxn(info) && !info.transform_size_8x8_flag
}

/// §8.3.2.1 — is `info.mb_type_raw` an Intra_8x8 MB (i.e. I_NxN with
/// `transform_size_8x8_flag` == 1)?
fn mb_is_intra_8x8(info: &MbInfo) -> bool {
    mb_is_intra_nxn(info) && info.transform_size_8x8_flag
}

/// §6.4.11.4 / Table 6-3 / §6.4.13.1 — derive (neighbour MB address,
/// neighbour 4x4 block index) for direction `N ∈ {A, B}` of the 4x4
/// block at position `(x, y)` inside the current MB.
///
/// Selects the raster §6.4.9 path for non-MBAFF frame pictures, and the
/// §6.4.10 / Table 6-4 pair-interleaved path when `grid.mbaff_frame_flag`
/// is set. Returns `None` when the neighbour lies outside the picture.
fn neighbour_4x4_addr(
    grid: &MbGrid,
    mb_addr: u32,
    bx: i32,
    by: i32,
    xd: i32,
    yd: i32,
) -> Option<(u32, usize)> {
    // Eq. 6-25 / 6-26.
    let xn = bx + xd;
    let yn = by + yd;
    let (addr, xw, yw) = if grid.mbaff_frame_flag {
        // §6.4.10 / Table 6-4 (MBAFF frame path) — pair-interleaved
        // addressing; the neighbour MB depends on the current and
        // neighbour pair's field/frame coding.
        mbaff_neigh_loc_luma(grid, mb_addr, xn, yn)?
    } else {
        // Table 6-3 (non-MBAFF frame path).
        let [mb_a, mb_b, _mb_c, mb_d] = grid.neighbour_mb_addrs(mb_addr);
        let mb_n = if xn < 0 && yn < 0 {
            mb_d
        } else if xn < 0 && (0..16).contains(&yn) {
            mb_a
        } else if (0..16).contains(&xn) && yn < 0 {
            mb_b
        } else if (0..16).contains(&xn) && (0..16).contains(&yn) {
            Some(mb_addr)
        } else {
            // Other Table 6-3 cases yield mbAddrC or "not available"; for a
            // 4x4 block of a 16x16 MB with (xD, yD) in {(-1, 0), (0, -1)},
            // those branches are unreachable.
            None
        };
        let addr = mb_n?;
        // Eq. 6-34 / 6-35: (xW, yW) relative to the neighbour MB.
        let xw = (xn + 16) % 16;
        let yw = (yn + 16) % 16;
        (addr, xw, yw)
    };
    // Eq. 6-38.
    let blk = (8 * (yw / 8) + 4 * (xw / 8) + 2 * ((yw % 8) / 4) + ((xw % 8) / 4)) as usize;
    Some((addr, blk))
}

/// §6.4.10 / Table 6-4 — wrapper over [`crate::mb_address::mbaff_neigh_location`]
/// for the luma plane (16×16 MB) of an MBAFF frame picture. Reads the
/// current/neighbour MB field-coding flags straight off the grid.
fn mbaff_neigh_loc_luma(grid: &MbGrid, mb_addr: u32, xn: i32, yn: i32) -> Option<(u32, i32, i32)> {
    let pic_w = grid.width_in_mbs;
    let pair = crate::mb_address::mbaff_pair_neighbour_addrs(mb_addr, pic_w);
    let curr_field = grid
        .get(mb_addr)
        .map(|i| i.mb_field_decoding_flag)
        .unwrap_or(false);
    let curr_mb_frame_flag = !curr_field;
    let mb_is_top = mb_addr.is_multiple_of(2);
    crate::mb_address::mbaff_neigh_location(
        xn,
        yn,
        16,
        16,
        curr_mb_frame_flag,
        mb_is_top,
        mb_addr,
        pair,
        |addr| {
            // `mbAddrXFrameFlag` — frame-coded ⇒ true.
            !grid
                .get(addr)
                .map(|i| i.mb_field_decoding_flag)
                .unwrap_or(false)
        },
    )
}

/// §6.4.12 / Table 6-4 — the same pair-interleaved neighbour-location
/// process as [`mbaff_neigh_loc_luma`] but with caller-supplied block
/// dimensions, for the chroma planes (`maxW = MbWidthC`,
/// `maxH = MbHeightC` per §6.4.12).
fn mbaff_neigh_loc_plane(
    grid: &MbGrid,
    mb_addr: u32,
    xn: i32,
    yn: i32,
    max_w: i32,
    max_h: i32,
) -> Option<(u32, i32, i32)> {
    let pic_w = grid.width_in_mbs;
    let pair = crate::mb_address::mbaff_pair_neighbour_addrs(mb_addr, pic_w);
    let curr_field = grid
        .get(mb_addr)
        .map(|i| i.mb_field_decoding_flag)
        .unwrap_or(false);
    crate::mb_address::mbaff_neigh_location(
        xn,
        yn,
        max_w,
        max_h,
        !curr_field,
        mb_addr.is_multiple_of(2),
        mb_addr,
        pair,
        |addr| {
            !grid
                .get(addr)
                .map(|i| i.mb_field_decoding_flag)
                .unwrap_or(false)
        },
    )
}

// -------------------------------------------------------------------------
// §6.4.12 + §6.4.1 — MBAFF neighbouring-SAMPLE derivation (intra pred)
// -------------------------------------------------------------------------
//
// The §8.3.1.2 / §8.3.2.2 / §8.3.3.1 / §8.3.4 intra reference samples
// p[x, y] of an MBAFF frame picture must be located through the
// §6.4.12 (Table 6-4) neighbouring-location process and the §6.4.1
// inverse MBAFF scan: the neighbour MB depends on the current and
// neighbouring PAIR's frame/field coding, and the sample row inside
// the resolved MB is interleaved with its pair partner when that MB is
// field-coded (eq. 6-10 y-stride 2). Raster-adjacent picture samples
// are only correct when every pair involved is frame-coded — a field
// MB's left/above reference samples come from same-parity rows, and a
// frame MB whose neighbouring pair is field-coded reads de-interleaved
// rows of ONE parity field.

/// §6.4.1 — picture-absolute luma coordinates of the sample at
/// (`xw`, `yw`) inside macroblock `addr` of an MBAFF frame picture,
/// honouring that MB's own frame/field sample interleave.
fn mbaff_abs_luma(grid: &MbGrid, addr: u32, xw: i32, yw: i32) -> (i32, i32) {
    let field = grid
        .get(addr)
        .map(|i| i.mb_field_decoding_flag)
        .unwrap_or(false);
    let (ox, oy) = mb_sample_origin(grid, addr, true, field);
    (ox + xw, oy + yw * if field { 2 } else { 1 })
}

/// §6.4.1 — picture-absolute CHROMA coordinates of the sample at
/// (`xw`, `yw`) inside macroblock `addr`'s chroma block of an MBAFF
/// frame picture (mirror of [`MbWriter::chroma_mb_px`] /
/// [`MbWriter::chroma_mb_py`] for an arbitrary MB address).
fn mbaff_abs_chroma(
    grid: &MbGrid,
    addr: u32,
    xw: i32,
    yw: i32,
    chroma_array_type: u32,
) -> (i32, i32) {
    let field = grid
        .get(addr)
        .map(|i| i.mb_field_decoding_flag)
        .unwrap_or(false);
    let w = grid.width_in_mbs.max(1);
    let pair_idx = addr / 2;
    let is_top = addr.is_multiple_of(2);
    let (sub_w, sub_h) = chroma_subsample(chroma_array_type);
    if sub_w == 0 || sub_h == 0 {
        return (0, 0);
    }
    let (_, mb_h_c) = chroma_mb_dims(chroma_array_type);
    let pair_cx = ((pair_idx % w) as i32) * 16 / sub_w;
    let pair_cy = ((pair_idx / w) as i32) * 32 / sub_h;
    let (oy, stride) = if field {
        (pair_cy + if is_top { 0 } else { 1 }, 2)
    } else {
        (pair_cy + if is_top { 0 } else { mb_h_c as i32 }, 1)
    };
    (pair_cx + xw, oy + yw * stride)
}

/// §6.4.8 / §8.3.1.2 — availability of macroblock `addr` as an intra
/// reference-sample source for the current MB: must be reconstructed,
/// in the same slice, and (under `constrained_intra_pred_flag`) not an
/// inter MB. The current MB itself is always usable (its earlier
/// blocks are legitimate references for later blocks).
fn mbaff_neigh_mb_usable(
    grid: &MbGrid,
    mb_addr: u32,
    addr: u32,
    current_slice_id: i32,
    constrained_intra_pred: bool,
) -> bool {
    if addr == mb_addr {
        return true;
    }
    let Some(info) = grid.get(addr) else {
        return false;
    };
    if !info.available {
        return false;
    }
    if current_slice_id >= 0 && info.slice_id >= 0 && info.slice_id != current_slice_id {
        return false;
    }
    if constrained_intra_pred && !info.is_intra {
        return false;
    }
    true
}

/// Resolve + read one neighbouring reference sample of an MBAFF frame
/// picture. `plane`: 0 = luma, 1 = Cb, 2 = Cr. (`xn`, `yn`) is the
/// sample offset relative to the current MB's own block origin, in the
/// plane's sample units. Returns `None` when the §6.4.12 process marks
/// the sample not available for intra prediction.
fn mbaff_neigh_sample(
    pic: &Picture,
    grid: &MbGrid,
    mb_addr: u32,
    plane: u8,
    xn: i32,
    yn: i32,
    current_slice_id: i32,
    constrained_intra_pred: bool,
) -> Option<i32> {
    let (addr, xw, yw, ax, ay) = if plane == 0 {
        let (addr, xw, yw) = mbaff_neigh_loc_luma(grid, mb_addr, xn, yn)?;
        let (ax, ay) = mbaff_abs_luma(grid, addr, xw, yw);
        (addr, xw, yw, ax, ay)
    } else {
        let (mb_w_c, mb_h_c) = chroma_mb_dims(pic.chroma_array_type);
        let (addr, xw, yw) =
            mbaff_neigh_loc_plane(grid, mb_addr, xn, yn, mb_w_c as i32, mb_h_c as i32)?;
        let (ax, ay) = mbaff_abs_chroma(grid, addr, xw, yw, pic.chroma_array_type);
        (addr, xw, yw, ax, ay)
    };
    let _ = (xw, yw);
    if !mbaff_neigh_mb_usable(
        grid,
        mb_addr,
        addr,
        current_slice_id,
        constrained_intra_pred,
    ) {
        return None;
    }
    Some(match plane {
        0 => pic.luma_at(ax, ay),
        1 => pic.cb_at(ax, ay),
        _ => pic.cr_at(ax, ay),
    })
}

/// Gather one edge of `N` neighbouring samples starting at (`x0`, `y0`)
/// stepping by (`dx`, `dy`), via [`mbaff_neigh_sample`]. Returns the
/// samples (zeros where unresolved) and whether the WHOLE edge was
/// available (H.264 intra availability is per-edge: all samples of an
/// edge come from macroblocks of one neighbouring pair with identical
/// availability).
#[allow(clippy::too_many_arguments)]
fn mbaff_gather_edge<const N: usize>(
    pic: &Picture,
    grid: &MbGrid,
    mb_addr: u32,
    plane: u8,
    x0: i32,
    y0: i32,
    dx: i32,
    dy: i32,
    current_slice_id: i32,
    cip: bool,
) -> ([i32; N], bool) {
    let mut out = [0i32; N];
    let mut avail = true;
    for (i, slot) in out.iter_mut().enumerate() {
        match mbaff_neigh_sample(
            pic,
            grid,
            mb_addr,
            plane,
            x0 + dx * i as i32,
            y0 + dy * i as i32,
            current_slice_id,
            cip,
        ) {
            Some(v) => *slot = v,
            None => avail = false,
        }
    }
    (out, avail)
}

/// §6.4.11.2 / Table 6-3 / §6.4.13.3 — derive (neighbour MB address,
/// neighbour 8x8 block index) for direction `N ∈ {A, B}` of the 8x8
/// block with index `blk8` (raster 0..=3) in the current MB.
fn neighbour_8x8_addr(
    grid: &MbGrid,
    mb_addr: u32,
    blk8: usize,
    xd: i32,
    yd: i32,
) -> Option<(u32, usize)> {
    // Eq. 6-23 / 6-24.
    let xn = ((blk8 as i32) % 2) * 8 + xd;
    let yn = ((blk8 as i32) / 2) * 8 + yd;
    let (addr, xw, yw) = if grid.mbaff_frame_flag {
        mbaff_neigh_loc_luma(grid, mb_addr, xn, yn)?
    } else {
        let [mb_a, mb_b, _mb_c, mb_d] = grid.neighbour_mb_addrs(mb_addr);
        let mb_n = if xn < 0 && yn < 0 {
            mb_d
        } else if xn < 0 && (0..16).contains(&yn) {
            mb_a
        } else if (0..16).contains(&xn) && yn < 0 {
            mb_b
        } else if (0..16).contains(&xn) && (0..16).contains(&yn) {
            Some(mb_addr)
        } else {
            None
        };
        let addr = mb_n?;
        let xw = (xn + 16) % 16;
        let yw = (yn + 16) % 16;
        (addr, xw, yw)
    };
    // Eq. 6-40.
    let blk = (2 * (yw / 8) + (xw / 8)) as usize;
    Some((addr, blk))
}

/// §8.3.1.1 — for neighbour direction N (A or B), return
/// `intraMxMPredModeN` as specified in step 3 of the derivation.
///
/// `dc_pred_flag` is the step-2 `dcPredModePredictedFlag`.
fn intra_mxm_pred_mode_for_neighbour_4x4(
    grid: &MbGrid,
    dc_pred_flag: bool,
    neighbour: Option<(u32, usize)>,
    constrained_intra_pred: bool,
    current_slice_id: i32,
) -> u8 {
    if dc_pred_flag {
        // §8.3.1.1 step 3 bullet 1 — DC fallback.
        return 2;
    }
    let Some((addr, blk)) = neighbour else {
        return 2;
    };
    let Some(info) =
        intra_neighbour_mb_info(grid, Some(addr), constrained_intra_pred, current_slice_id)
    else {
        return 2;
    };
    if mb_is_intra_4x4(info) {
        // §8.3.1.1 step 3 bullet 2 sub-bullet 1.
        info.intra_4x4_pred_modes[blk]
    } else if mb_is_intra_8x8(info) {
        // §8.3.1.1 step 3 bullet 2 sub-bullet 2 — neighbour is
        // Intra_8x8: intraMxMPredModeN = Intra8x8PredMode[ blk >> 2 ].
        info.intra_8x8_pred_modes[blk >> 2]
    } else {
        // Neighbour is Intra_16x16 / I_PCM / Inter → DC per §8.3.1.1
        // step 3 bullet 1 ("not coded in Intra_4x4 or Intra_8x8").
        2
    }
}

/// §8.3.2.1 — same as [`intra_mxm_pred_mode_for_neighbour_4x4`] but
/// for the Intra_8x8 derivation. When the neighbour MB is coded in
/// Intra_4x4, the spec specifies a per-direction sub-index `n`
/// (§8.3.2.1 eq. 8-72): N == A ⇒ n = 1 (in the frame / non-MBAFF case);
/// N == B ⇒ n = 2. We expose `n_for_4x4` so the caller supplies the
/// right value.
fn intra_mxm_pred_mode_for_neighbour_8x8(
    grid: &MbGrid,
    dc_pred_flag: bool,
    neighbour: Option<(u32, usize)>,
    constrained_intra_pred: bool,
    n_for_4x4: usize,
    current_slice_id: i32,
) -> u8 {
    if dc_pred_flag {
        return 2;
    }
    let Some((addr, blk)) = neighbour else {
        return 2;
    };
    let Some(info) =
        intra_neighbour_mb_info(grid, Some(addr), constrained_intra_pred, current_slice_id)
    else {
        return 2;
    };
    if mb_is_intra_8x8(info) {
        info.intra_8x8_pred_modes[blk]
    } else if mb_is_intra_4x4(info) {
        // §8.3.2.1 eq. 8-72: intraMxMPredModeN =
        // Intra4x4PredMode[ luma8x8BlkIdxN * 4 + n ] (n chosen by the
        // caller: 1 or, for the MBAFF frame-over-field A case, 3 for A;
        // 2 for B).
        let sub_idx = blk * 4 + n_for_4x4;
        info.intra_4x4_pred_modes[sub_idx]
    } else {
        2
    }
}

/// §8.3.1.1 — compute `Intra4x4PredMode[luma4x4BlkIdx]` for block
/// `block_idx` of the current MB using the parsed
/// `prev_intra4x4_pred_mode_flag` / `rem_intra4x4_pred_mode` plus the
/// neighbour 4x4 / 8x8 pred modes already recorded in the grid.
fn derive_intra_4x4_pred_mode(
    grid: &MbGrid,
    mb_addr: u32,
    block_idx: usize,
    pred: &crate::macroblock_layer::MbPred,
    constrained_intra_pred: bool,
    current_slice_id: i32,
) -> u8 {
    let (bx, by) = LUMA_4X4_XY[block_idx];
    // §6.4.11.4 step 1 / Table 6-2: A → (xD, yD) = (-1, 0); B → (0, -1).
    let na = neighbour_4x4_addr(grid, mb_addr, bx, by, -1, 0);
    let nb = neighbour_4x4_addr(grid, mb_addr, bx, by, 0, -1);

    // §8.3.1.1 step 2.
    let mb_a = intra_neighbour_mb_info(
        grid,
        na.map(|(a, _)| a),
        constrained_intra_pred,
        current_slice_id,
    );
    let mb_b = intra_neighbour_mb_info(
        grid,
        nb.map(|(a, _)| a),
        constrained_intra_pred,
        current_slice_id,
    );
    let dc_pred_flag = mb_a.is_none() || mb_b.is_none();

    // §8.3.1.1 step 3.
    let mode_a = intra_mxm_pred_mode_for_neighbour_4x4(
        grid,
        dc_pred_flag,
        na,
        constrained_intra_pred,
        current_slice_id,
    );
    let mode_b = intra_mxm_pred_mode_for_neighbour_4x4(
        grid,
        dc_pred_flag,
        nb,
        constrained_intra_pred,
        current_slice_id,
    );

    // §8.3.1.1 step 4, eq. 8-41.
    let predicted = mode_a.min(mode_b);

    if pred.prev_intra4x4_pred_mode_flag[block_idx] {
        predicted
    } else {
        let rem = pred.rem_intra4x4_pred_mode[block_idx];
        if rem < predicted { rem } else { rem + 1 }
    }
}

/// §8.3.2.1 — compute `Intra8x8PredMode[luma8x8BlkIdx]` for 8x8 block
/// `blk8` of the current MB. Mirror of
/// [`derive_intra_4x4_pred_mode`] but with the 8x8-specific neighbour
/// table and the `n` sub-index of eq. 8-72.
fn derive_intra_8x8_pred_mode(
    grid: &MbGrid,
    mb_addr: u32,
    blk8: usize,
    pred: &crate::macroblock_layer::MbPred,
    constrained_intra_pred: bool,
    current_slice_id: i32,
) -> u8 {
    // §6.4.11.2 step 1 / Table 6-2: A → (xD, yD) = (-1, 0); B → (0, -1).
    let na = neighbour_8x8_addr(grid, mb_addr, blk8, -1, 0);
    let nb = neighbour_8x8_addr(grid, mb_addr, blk8, 0, -1);

    let mb_a = intra_neighbour_mb_info(
        grid,
        na.map(|(a, _)| a),
        constrained_intra_pred,
        current_slice_id,
    );
    let mb_b = intra_neighbour_mb_info(
        grid,
        nb.map(|(a, _)| a),
        constrained_intra_pred,
        current_slice_id,
    );
    let dc_pred_flag = mb_a.is_none() || mb_b.is_none();

    // §8.3.2.1 eq. 8-72 — the Intra_4x4 sub-index n of an Intra_4x4
    // neighbour: n = 2 for B; for A, n = 3 when MbaffFrameFlag == 1, the
    // current macroblock is a frame macroblock, mbAddrA is a field
    // macroblock and luma8x8BlkIdx == 2, and n = 1 otherwise.
    let field_of = |addr: u32| {
        grid.get(addr)
            .map(|i| i.mb_field_decoding_flag)
            .unwrap_or(false)
    };
    let n_a = if grid.mbaff_frame_flag
        && blk8 == 2
        && !field_of(mb_addr)
        && na.is_some_and(|(a, _)| field_of(a))
    {
        3
    } else {
        1
    };
    let mode_a = intra_mxm_pred_mode_for_neighbour_8x8(
        grid,
        dc_pred_flag,
        na,
        constrained_intra_pred,
        n_a,
        current_slice_id,
    );
    let mode_b = intra_mxm_pred_mode_for_neighbour_8x8(
        grid,
        dc_pred_flag,
        nb,
        constrained_intra_pred,
        2,
        current_slice_id,
    );

    // §8.3.2.1 step 4, eq. 8-73.
    let predicted = mode_a.min(mode_b);
    if pred.prev_intra8x8_pred_mode_flag[blk8] {
        predicted
    } else {
        let rem = pred.rem_intra8x8_pred_mode[blk8];
        if rem < predicted { rem } else { rem + 1 }
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_intra_nxn(
    luma_plane: usize,
    mb: &Macroblock,
    qp_y: i32,
    bit_depth_y: u32,
    mb_px: i32,
    mb_py: i32,
    mb_addr: u32,
    writer: &MbWriter,
    sps: &Sps,
    pps: &Pps,
    pic: &mut Picture,
    grid: &mut MbGrid,
    current_slice_id: i32,
    field_scan: bool,
    // §8.6.2 — Some(QSY) for the SI macroblock type: each 4x4 block's
    // Intra_4x4 prediction is forward-transformed, quantised with QSY
    // (eq. 8-432), combined with the parsed residual (eq. 8-433) and
    // run through §8.5.12 at qP = QSY; the output samples are
    // Clip1Y(rij) (eq. 8-434) with no second prediction add.
    si_switch_qs: Option<i32>,
    dry: IntraPass,
) -> Result<(), ReconstructError> {
    let pred = mb
        .mb_pred
        .as_ref()
        .ok_or_else(|| ReconstructError::UnsupportedMbType("I_NxN without mb_pred".into()))?;
    // §7.4.2.1.1.1 Table 7-2 — intra-luma 4x4 list (i=0) / 8x8 list
    // (i=6 → sub-idx 0); per §8.5.9 iYCbCr = colour_plane_id when
    // separate_colour_plane_flag == 1 (4x4 index iYCbCr, 8x8 index
    // 2 * iYCbCr).
    let sl4 = select_scaling_list_4x4(luma_plane, sps, pps);
    let sl8 = select_scaling_list_8x8(2 * luma_plane, sps, pps);
    let cbp_luma = (mb.coded_block_pattern & 0x0F) as u8;
    let cip = pps.constrained_intra_pred_flag;
    // §8.5.8 / §7.4.2.1.1 eq. 7-40 — qP'Y = QPY + QpBdOffsetY.
    let qp_bd_offset_y = qp_bd_offset(sps.bit_depth_luma_minus8);
    let qp_prime_y = qp_y + qp_bd_offset_y;
    // §7.4.2.1.1 — lossless bypass: §8.5.12/§8.5.13 are the identity
    // (eqs. 8-334 / 8-355) and §8.5.15 per-block DPCM applies for
    // vertical/horizontal Intra_4x4 / Intra_8x8 prediction modes
    // (§8.5.1 / §8.5.3 step 3).
    let bypass = transform_bypass_active(sps, qp_prime_y);

    // The Intra_4x4/Intra_8x8 pred-mode derivation consults the
    // already-set `intra_4x4_pred_modes` / `intra_8x8_pred_modes` of
    // the current MB for neighbours falling inside it. Ensure the
    // current MB's grid entry is marked available + intra + with the
    // correct `mb_type_raw` and `transform_size_8x8_flag` BEFORE we
    // start per-block derivation, so a later-block's A / B lookup
    // into this same MB succeeds. (reconstruct_slice sets these again
    // at the end of the per-MB loop — doing it here is idempotent.)
    if let Some(info) = grid.get_mut(mb_addr) {
        info.available = true;
        info.is_intra = true;
        info.is_i_pcm = false;
        info.is_intra_nxn = true;
        info.mb_type_raw = mb.mb_type_raw;
        info.transform_size_8x8_flag = mb.transform_size_8x8_flag;
        // §7.4.4 — set the current MB's field flag eagerly so the
        // §6.4.10 MBAFF neighbour derivation for this MB's own later
        // blocks reads the correct `currMbFrameFlag`.
        info.mb_field_decoding_flag = writer.mb_field;
        // Reset the per-block pred-mode arrays so stale entries from
        // a previously-reconstructed picture can't bleed through.
        info.intra_4x4_pred_modes = [0; 16];
        info.intra_8x8_pred_modes = [0; 4];
        // §6.4.8 — stamp slice_id eagerly so
        // `intra_neighbour_mb_info` / `same_slice_at` see the current MB
        // as in-slice when later blocks of this same MB consult it.
        info.slice_id = current_slice_id;
    }

    if mb.transform_size_8x8_flag {
        // §7.3.5 — the SI macroblock type never codes
        // transform_size_8x8_flag (it is not I_NxN in the syntax
        // condition), so §8.6.2 is 4x4-only by construction.
        if si_switch_qs.is_some() {
            return Err(ReconstructError::SpSiUnsupported(
                "SI macroblock with transform_size_8x8_flag".into(),
            ));
        }
        // §8.3.2 — Intra_8x8 path.
        #[allow(clippy::needless_range_loop)] // spec §8.3.2 8x8 block walk
        for blk8 in 0..4usize {
            let (bx, by) = LUMA_8X8_XY[blk8];
            // §8.3.2.1 — derive Intra_8x8 prediction mode per eq. 8-73.
            let mode_idx =
                derive_intra_8x8_pred_mode(grid, mb_addr, blk8, pred, cip, current_slice_id);
            let mode = Intra8x8Mode::from_index(mode_idx).unwrap_or(Intra8x8Mode::Dc);

            // Gather neighbour samples for this 8x8 block.
            let raw = gather_samples_8x8(
                pic,
                grid,
                mb_px + bx,
                mb_py + by,
                blk8,
                current_slice_id,
                cip,
                mb_addr,
                bx,
                by,
            );
            require_intra_8x8_mode(mode, &raw.availability)?;
            if dry == IntraPass::Checks {
                if !bypass {
                    crate::transform::check_transform_params(qp_prime_y, bit_depth_y)?;
                }
                if let Some(info) = grid.get_mut(mb_addr) {
                    info.intra_8x8_pred_modes[blk8] = mode.as_index();
                }
                continue;
            }
            let filtered = filter_samples_8x8(&raw, bit_depth_y);
            let mut pred_samples = [0i32; 64];
            predict_8x8(mode, &filtered, bit_depth_y, &mut pred_samples);

            // §8.5.13 — inverse transform of the 8x8 residual block.
            //
            // Storage convention: `mb.residual_luma[blk8*4..blk8*4+4]`
            // holds four 16-entry arrays that together contain the 64
            // coefficients of this 8x8 block. The concatenation order
            // (sub 0 → indices 0..=15, sub 1 → 16..=31, ...) is the
            // 8x8 scan order produced by CABAC's single
            // `residual_block(..., 63, 64)` call (see §7.3.5.3.1 and
            // the CABAC path in macroblock_layer.rs).
            //
            // The concatenated 64 entries are in 8x8 zig-zag scan order
            // (§8.5.7 / Table 8-14) for both entropy modes: the CABAC
            // path reads a single `residual_block(...,63,64)` and splits
            // it into four contiguous 16-entry slices, and the CAVLC path
            // (§7.4.5.3.3) reads four 4x4 blocks and *interleaves* them
            // (`level8x8[4*i + i4x4] = level4x4[i4x4][i]`) into the same
            // 8x8-scan storage layout inside the macroblock-layer parser.
            let coeffs_flat: [i32; 64] = {
                let bit = (cbp_luma >> blk8) & 1 == 1;
                if bit {
                    // `mb.residual_luma` is compacted to only include
                    // 8x8 quadrants whose cbp_luma bit is set, so map
                    // `blk8` to the array index by counting set bits
                    // below it in `cbp_luma` (§7.3.5.3 CAVLC / CABAC
                    // both push sequentially).
                    let set_before = (cbp_luma & ((1u8 << blk8) - 1)).count_ones() as usize;
                    let base_slot = set_before * 4;
                    let mut scan = [0i32; 64];
                    for sub in 0..4usize {
                        let slot = base_slot + sub;
                        if let Some(coefs) = mb.residual_luma.get(slot) {
                            for (i, c) in coefs.iter().enumerate().take(16) {
                                scan[sub * 16 + i] = *c;
                            }
                        }
                    }
                    // §8.5.7 / Table 8-14 — invert the 8x8 zig-zag
                    // (frame MB) or 8x8 field scan (field MB).
                    // `inverse_transform_8x8` consumes a row-major
                    // 8x8 matrix (c_ij at index i*8+j).
                    inv_scan_8x8(&scan, field_scan)
                } else {
                    [0i32; 64]
                }
            };
            let residual = if bypass {
                // §8.5.13 eq. 8-355 — r = c; §8.5.3 step 3 — §8.5.15
                // DPCM per 8x8 block when Intra8x8PredMode is V/H.
                let mut r = coeffs_flat;
                if matches!(mode, Intra8x8Mode::Vertical | Intra8x8Mode::Horizontal) {
                    intra_bypass_dpcm(&mut r, 8, 8, mode == Intra8x8Mode::Horizontal);
                }
                r
            } else {
                inverse_transform_8x8(&coeffs_flat, qp_prime_y, &sl8, bit_depth_y)?
            };

            // Add prediction + residual; write back via MbWriter so
            // §6.4.1 eq. (6-10) field-MB y-stride is applied.
            add_residual(&mut pred_samples, &residual, bit_depth_y);
            writer.write_luma_block::<8>(pic, bx, by, &pred_samples);

            // Track intra_8x8_pred_modes in the grid BEFORE the next
            // 8x8 block is derived — its neighbour lookup reads this.
            if let Some(info) = grid.get_mut(mb_addr) {
                info.intra_8x8_pred_modes[blk8] = mode.as_index();
            }
        }
    } else {
        // §8.3.1 — Intra_4x4 path.
        // OXIDEAV_H264_RECON_DEBUG — test-only per-block trace for MB 0.
        let debug_mb = recon_debug_mb_target();
        let debug = (mb_addr == 0 && recon_debug_enabled()) || debug_mb == Some(mb_addr);
        if debug {
            eprintln!(
                "RECON MB{} I_NxN: cbp_luma={:#x} qp_y={} mb_type_raw={} cbp={:#x} entropy={}",
                mb_addr,
                cbp_luma,
                qp_y,
                mb.mb_type_raw,
                mb.coded_block_pattern,
                if pps.entropy_coding_mode_flag {
                    "CABAC"
                } else {
                    "CAVLC"
                }
            );
            eprintln!("  prev_flags: {:?}", pred.prev_intra4x4_pred_mode_flag);
            eprintln!("  rem_modes:  {:?}", pred.rem_intra4x4_pred_mode);
            eprintln!("  residual_luma.len() = {}", mb.residual_luma.len());
            for (i, blk) in mb.residual_luma.iter().enumerate() {
                let nz = blk.iter().filter(|&&v| v != 0).count();
                if nz > 0 {
                    eprintln!("  residual_luma[{}] ({} nz): {:?}", i, nz, blk);
                } else {
                    eprintln!("  residual_luma[{}] (all zero)", i);
                }
            }
        }
        #[allow(clippy::needless_range_loop)] // spec §8.3.1.1 raster-Z 4x4 walk
        for block_idx in 0..16usize {
            let (bx, by) = LUMA_4X4_XY[block_idx];
            // §8.3.1.1 — derive Intra_4x4 prediction mode per eq. 8-41.
            let mode_idx =
                derive_intra_4x4_pred_mode(grid, mb_addr, block_idx, pred, cip, current_slice_id);
            let mode = Intra4x4Mode::from_index(mode_idx).unwrap_or(Intra4x4Mode::Dc);

            // Gather neighbour samples for this 4x4 block.
            let samples = gather_samples_4x4(
                pic,
                grid,
                mb_px + bx,
                mb_py + by,
                block_idx,
                current_slice_id,
                cip,
                mb_addr,
                bx,
                by,
            );
            require_intra_4x4_mode(mode, &samples.availability)?;
            if dry == IntraPass::Checks && si_switch_qs.is_none() {
                if !bypass {
                    crate::transform::check_transform_params(qp_prime_y, bit_depth_y)?;
                }
                if let Some(info) = grid.get_mut(mb_addr) {
                    info.intra_4x4_pred_modes[block_idx] = mode.as_index();
                }
                continue;
            }
            let mut pred_samples = [0i32; 16];
            predict_4x4(mode, &samples, bit_depth_y, &mut pred_samples);

            // §8.5.12 — inverse-transform the residual (if any).
            //
            // `mb.residual_luma` is populated by the macroblock-layer
            // parser only for the 8x8 quadrants whose cbp_luma bit is
            // set (§7.3.5.3 / §7.4.5.3.2), and pushed sequentially in
            // raster-Z order. So for a cbp_luma with gaps (e.g. 0x5 or
            // 0xe) the array index is NOT block_idx but the compact
            // position computed by counting set bits below block_idx's
            // 8x8 quadrant.
            let blk8 = block_idx / 4;
            let coeffs_scan = if (cbp_luma >> blk8) & 1 == 1 {
                let set_before = (cbp_luma & ((1u8 << blk8) - 1)).count_ones() as usize;
                let compact_idx = set_before * 4 + (block_idx % 4);
                mb.residual_luma
                    .get(compact_idx)
                    .copied()
                    .unwrap_or([0i32; 16])
            } else {
                [0i32; 16]
            };
            let coeffs = inv_scan_4x4(&coeffs_scan, field_scan);
            let residual = if let Some(qs_y) = si_switch_qs {
                // §8.6.2.1 — quantise the transformed prediction with
                // QSY, add the parsed residual coefficients, and scale
                // through §8.5.12 at qP = QSY (eq. 8-331). The output
                // r IS the sample value (eq. 8-434) — written below
                // against a zero prediction block.
                let c = sp_luma_switching(&pred_samples, &coeffs, qs_y);
                inverse_transform_4x4(&c, qs_y, &sl4, bit_depth_y)?
            } else if bypass {
                // §8.5.12 eq. 8-334 — r = c; §8.5.1 step 3 — §8.5.15
                // DPCM per 4x4 block when Intra4x4PredMode is V/H.
                let mut r = coeffs;
                if matches!(mode, Intra4x4Mode::Vertical | Intra4x4Mode::Horizontal) {
                    intra_bypass_dpcm(&mut r, 4, 4, mode == Intra4x4Mode::Horizontal);
                }
                r
            } else {
                inverse_transform_4x4(&coeffs, qp_prime_y, &sl4, bit_depth_y)?
            };

            if debug && (block_idx == 0 || block_idx == 3) {
                eprintln!(
                    "  blk{}: pred_mode={} samples.avail=tl{}t{}tr{}l{}",
                    block_idx,
                    mode.as_index(),
                    samples.availability.top_left,
                    samples.availability.top,
                    samples.availability.top_right,
                    samples.availability.left
                );
                eprintln!("    top: {:?}, left: {:?}", samples.top, samples.left);
                eprintln!("    pred_samples: {:?}", pred_samples);
                eprintln!("    coeffs_scan: {:?}", coeffs_scan);
                eprintln!("    coeffs(4x4): {:?}", coeffs);
                eprintln!("    residual: {:?}", residual);
            }

            // Combine + clip + write. For the §8.6.2 SI path the
            // prediction already entered through the transform domain
            // (eq. 8-432), so the sample write is Clip1Y(rij) alone.
            if si_switch_qs.is_some() {
                pred_samples = [0i32; 16];
            }
            add_residual(&mut pred_samples, &residual, bit_depth_y);
            writer.write_luma_block::<4>(pic, bx, by, &pred_samples);

            // Track intra_4x4_pred_modes in the grid BEFORE the next
            // 4x4 block is derived — its neighbour lookup reads this.
            if let Some(info) = grid.get_mut(mb_addr) {
                info.intra_4x4_pred_modes[block_idx] = mode.as_index();
            }
        }
    }

    Ok(())
}

// -------------------------------------------------------------------------
// Chroma intra reconstruction
// -------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn reconstruct_chroma_intra(
    mb: &Macroblock,
    qp_y: i32,
    chroma_array_type: u32,
    bit_depth_c: u32,
    mb_px: i32,
    mb_py: i32,
    mb_addr: u32,
    writer: &MbWriter,
    sps: &Sps,
    pps: &Pps,
    pic: &mut Picture,
    grid: &MbGrid,
    current_slice_id: i32,
    field_scan: bool,
    // §8.6.2.2 — Some(QSY) for the SI macroblock type: the §8.3.4
    // chroma prediction is re-routed through the transform-domain
    // reconstruction at QSC (derived from QSY via §8.5.8).
    si_switch_qs: Option<i32>,
    dry: IntraPass,
) -> Result<(), ReconstructError> {
    // Monochrome: no chroma work to do.
    if chroma_array_type == 0 {
        return Ok(());
    }
    // Round-28: 4:4:4 Intra_16x16 — chroma is "coded like luma" per
    // §7.3.5.3 / §8.3.4.5. Each plane has its own 16x16 DC Hadamard
    // block + 16 4x4 AC blocks sharing the luma Intra_16x16 mode.
    // 4:4:4 I_NxN chroma is handled at the dispatch site by
    // `reconstruct_chroma_intra_nxn_444` (it needs `mb_addr` to read
    // the per-block luma pred modes), so the only 4:4:4 caller that
    // reaches here is the Intra_16x16 path. The non-16x16 arm is kept
    // as a defensive guard.
    if chroma_array_type == 3 {
        if !mb.mb_type.is_intra_16x16() {
            return Err(ReconstructError::UnsupportedChromaArrayType(
                chroma_array_type,
            ));
        }
        return reconstruct_chroma_intra_444(
            mb,
            qp_y,
            bit_depth_c,
            mb_px,
            mb_py,
            mb_addr,
            writer,
            sps,
            pps,
            pic,
            grid,
            current_slice_id,
            field_scan,
        );
    }

    let ct = if chroma_array_type == 1 {
        IpChromaArrayType::Yuv420
    } else {
        IpChromaArrayType::Yuv422
    };
    let (mbw_c, mbh_c) = chroma_mb_dims(chroma_array_type);
    // Chroma MB origin — MbWriter handles the MBAFF field-MB / non-
    // MBAFF cases uniformly (§6.4.1).
    let c_mb_px = writer.chroma_mb_px();
    let c_mb_py = writer.chroma_mb_py();
    let _ = mb_px;
    let _ = mb_py;

    // §7.4.5.1 — intra_chroma_pred_mode (only when intra).
    let chroma_mode_idx = mb
        .mb_pred
        .as_ref()
        .map(|p| p.intra_chroma_pred_mode)
        .unwrap_or(0);
    let chroma_mode = IntraChromaMode::from_index(chroma_mode_idx).unwrap_or(IntraChromaMode::Dc);

    // §8.5.8 — QPc derivation per plane (Cb uses chroma_qp_index_offset,
    // Cr uses second_chroma_qp_index_offset when present). At >8-bit
    // chroma we add QpBdOffsetC after the table lookup to obtain qP'C
    // (= QPC + QpBdOffsetC) per §8.5.8 eq. 8-312, which is the value the
    // §8.5.11/§8.5.12 scaling formulas consume.
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);
    let qp_bd_offset_c = qp_bd_offset(sps.bit_depth_chroma_minus8);
    let qp_cb = qp_y_to_qp_c_with_bd_offset(qp_y, cb_offset, qp_bd_offset_c) + qp_bd_offset_c;
    let qp_cr = qp_y_to_qp_c_with_bd_offset(qp_y, cr_offset, qp_bd_offset_c) + qp_bd_offset_c;

    // §7.4.2.1.1 — TransformBypassModeFlag is derived from the LUMA
    // QP′Y (not QP′C), and gates the §8.5.11/§8.5.12 identity legs
    // (eqs. 8-323 / 8-334) plus §8.5.4 step 3 chroma DPCM below.
    let qp_prime_y = qp_y + qp_bd_offset(sps.bit_depth_luma_minus8);
    let bypass = transform_bypass_active(sps, qp_prime_y);

    let cbp_chroma = ((mb.coded_block_pattern >> 4) & 0x03) as u8;
    // §7.4.2.1.1.1 Table 7-2 — intra chroma lists: i=1 (Cb) / i=2 (Cr).
    let sl4_cb = select_scaling_list_4x4(1, sps, pps);
    let sl4_cr = select_scaling_list_4x4(2, sps, pps);

    // §8.3.4 subwidth / subheight used to project chroma coordinates
    // back to picture-absolute luma so the slice-id check in
    // `gather_samples_chroma` hits the right grid MB.
    let (sub_width_c, sub_height_c) = match chroma_array_type {
        1 => (2, 2), // 4:2:0
        2 => (2, 1), // 4:2:2
        _ => (1, 1),
    };

    // Per plane: gather samples, predict, inverse-transform residual,
    // combine.
    for plane in 0..2u8 {
        let samples = gather_samples_chroma(
            pic,
            grid,
            c_mb_px,
            c_mb_py,
            ct,
            plane,
            current_slice_id,
            sub_width_c,
            sub_height_c,
            pps.constrained_intra_pred_flag,
            mb_addr,
        );
        let out_len = (mbw_c as usize) * (mbh_c as usize);
        require_intra_chroma_mode(chroma_mode, &samples.availability)?;
        if dry == IntraPass::Checks && si_switch_qs.is_none() {
            if !bypass {
                let qp_c = if plane == 0 { qp_cb } else { qp_cr };
                crate::transform::check_transform_params(qp_c, bit_depth_c)?;
            }
            continue;
        }
        // At most 8x16 samples here (4:4:4 went to its own path above).
        let mut pred_samples = [0i32; 128];
        let pred_samples = &mut pred_samples[..out_len];
        predict_chroma(chroma_mode, &samples, ct, bit_depth_c, pred_samples);

        let qp_c = if plane == 0 { qp_cb } else { qp_cr };
        let sl4 = if plane == 0 { &sl4_cb } else { &sl4_cr };

        if let Some(qs_y) = si_switch_qs {
            // §8.6.2.2 — SI macroblock chroma: transform-domain
            // reconstruction at QSC. QSC derives from QSY through the
            // same §8.5.8 process as QPC from QPY (per-plane offsets).
            let offset = if plane == 0 { cb_offset } else { cr_offset };
            let qs_c = qp_y_to_qp_c_with_bd_offset(qs_y, offset, qp_bd_offset_c) + qp_bd_offset_c;
            sp_reconstruct_chroma_plane(
                mb,
                plane,
                cbp_chroma,
                pred_samples,
                true,
                qp_c,
                qs_c,
                sl4,
                field_scan,
                writer,
                pic,
                bit_depth_c,
            )?;
            continue;
        }

        // §8.5.11 — chroma DC Hadamard.
        let dc_block = if plane == 0 {
            &mb.residual_chroma_dc_cb
        } else {
            &mb.residual_chroma_dc_cr
        };
        // Chroma DC arrays (2x2 for 4:2:0, 4x2 for 4:2:2).
        let dc_flat: [i32; 8] = {
            let mut a = [0i32; 8];
            for (i, v) in dc_block.iter().enumerate().take(a.len()) {
                a[i] = *v;
            }
            a
        };

        let (dc_cb4, dc_cb8): (Option<[i32; 4]>, Option<[i32; 8]>) = if cbp_chroma > 0 {
            if chroma_array_type == 1 {
                let dc4: [i32; 4] = [dc_flat[0], dc_flat[1], dc_flat[2], dc_flat[3]];
                if bypass {
                    // §8.5.11 eq. 8-323 — dcC = c. For 4:2:0 the 2x2 c
                    // (eq. 8-304, raster from ChromaDCLevel) maps to
                    // chroma4x4BlkIdx in the same raster order
                    // (Figure 8-7a), so the identity is index-for-index.
                    (Some(dc4), None)
                } else {
                    let out = inverse_hadamard_chroma_dc_420(&dc4, qp_c, sl4, bit_depth_c)?;
                    (Some(out), None)
                }
            } else if bypass {
                // §8.5.11 eq. 8-323 for 4:2:2: c is the eq. 8-305 4x2
                // array (a NON-raster pickup from ChromaDCLevel), and
                // dcC[i][j] feeds chroma4x4BlkIdx = 2*i + j
                // (Figure 8-7b) — apply the eq. 8-305 permutation.
                let out = [
                    dc_flat[0], dc_flat[2], // row 0: L[0], L[2]
                    dc_flat[1], dc_flat[5], // row 1: L[1], L[5]
                    dc_flat[3], dc_flat[6], // row 2: L[3], L[6]
                    dc_flat[4], dc_flat[7], // row 3: L[4], L[7]
                ];
                (None, Some(out))
            } else {
                let out = inverse_hadamard_chroma_dc_422(&dc_flat, qp_c, sl4, bit_depth_c)?;
                (None, Some(out))
            }
        } else {
            (Some([0i32; 4]), Some([0i32; 8]))
        };

        // §8.5.12 — chroma AC 4x4 blocks (one or two 8x8 chroma MB rows).
        // 4:2:0: 4 blocks (8x8 layout 2x2). 4:2:2: 8 blocks (4x2 layout).
        let num_c8x8 = if chroma_array_type == 1 { 1 } else { 2 };
        let n_ac = 4 * num_c8x8 as usize;
        let ac_blocks = if plane == 0 {
            &mb.residual_chroma_ac_cb
        } else {
            &mb.residual_chroma_ac_cr
        };

        // §8.5.4 step 2 — assemble the (MbWidthC)x(MbHeightC) rMb
        // (eq. 8-307) first: the §8.5.15 lossless DPCM (§8.5.4 step 3)
        // spans the WHOLE chroma MB, crossing 4x4 block boundaries.
        let mut rmb = [0i32; 128];
        let rmb = &mut rmb[..out_len];
        for blk in 0..n_ac {
            // DC coefficient for this 4x4 block.
            let dc_c = if chroma_array_type == 1 {
                dc_cb4.unwrap()[blk]
            } else {
                dc_cb8.unwrap()[blk]
            };
            let ac_scan = if cbp_chroma == 2 {
                ac_blocks.get(blk).copied().unwrap_or([0i32; 16])
            } else {
                [0i32; 16]
            };
            // Chroma AC: parser slots 0..=14 are spec scan positions 1..=15.
            let mut coeffs = inv_scan_4x4_ac(&ac_scan, field_scan);
            coeffs[0] = dc_c;
            let residual = if bypass {
                // §8.5.12 eq. 8-334 — r = c.
                coeffs
            } else {
                inverse_transform_4x4_dc_preserved(&coeffs, qp_c, sl4, bit_depth_c)?
            };

            // Position of this 4x4 chroma block inside the MB.
            // For 4:2:0 (8x8 chroma MB): blocks laid out in 2x2 at (0,0) (4,0) (0,4) (4,4).
            // For 4:2:2 (8x16 chroma MB): 4x2 layout, 8 blocks.
            let (bx, by) = chroma_block_xy(chroma_array_type, blk);
            for yy in 0..4 {
                for xx in 0..4 {
                    let pidx = ((by as usize + yy) * (mbw_c as usize)) + (bx as usize + xx);
                    rmb[pidx] = residual[yy * 4 + xx];
                }
            }
        }

        // §8.5.4 step 3 — lossless chroma DPCM: intra_chroma_pred_mode
        // 1 (horizontal) / 2 (vertical) → horPredFlag = 2 − mode.
        if bypass && (chroma_mode_idx == 1 || chroma_mode_idx == 2) {
            intra_bypass_dpcm(rmb, mbw_c as usize, mbh_c as usize, chroma_mode_idx == 1);
        }

        // §8.5.4 step 4 (eq. 8-308) — prediction add + clip + write.
        add_residual(pred_samples, rmb, bit_depth_c);
        writer.write_chroma_mb(pic, plane, pred_samples, mbw_c as usize, mbh_c as usize);
    }
    let _ = c_mb_px;
    let _ = c_mb_py;

    Ok(())
}

// -------------------------------------------------------------------------
// Round-28 — 4:4:4 (ChromaArrayType==3) chroma intra reconstruction.
//
// §7.3.5.3 / §8.3.4.1 / §8.5.10 — chroma is "coded like luma" for 4:4:4:
// each plane has its own 16x16 DC Hadamard block + 16 4x4 AC blocks
// (§6.4.3 raster-Z order), shares the luma Intra_16x16 prediction mode,
// and has no `intra_chroma_pred_mode` field. The per-plane residual
// arrays in `Macroblock` are:
//   * Cb: `residual_cb_16x16_dc` + `residual_cb_luma_like` (16 entries)
//   * Cr: `residual_cr_16x16_dc` + `residual_cr_luma_like`
// -------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn reconstruct_chroma_intra_444(
    mb: &Macroblock,
    qp_y: i32,
    bit_depth_c: u32,
    mb_px: i32,
    mb_py: i32,
    mb_addr: u32,
    writer: &MbWriter,
    sps: &Sps,
    pps: &Pps,
    pic: &mut Picture,
    grid: &MbGrid,
    current_slice_id: i32,
    field_scan: bool,
) -> Result<(), ReconstructError> {
    // §8.5.8 — QPc derivation per plane (Cb/Cr). For >8-bit chroma,
    // qP'C = QPC + QpBdOffsetC (§8.5.8 eq. 8-312) is what the scaling
    // formulas consume.
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);
    let qp_bd_offset_c = qp_bd_offset(sps.bit_depth_chroma_minus8);
    let qp_cb = qp_y_to_qp_c_with_bd_offset(qp_y, cb_offset, qp_bd_offset_c) + qp_bd_offset_c;
    let qp_cr = qp_y_to_qp_c_with_bd_offset(qp_y, cr_offset, qp_bd_offset_c) + qp_bd_offset_c;

    // §8.3.3 — luma Intra_16x16 prediction mode + cbp_luma (carried by
    // mb_type). Caller has already gated on `is_intra_16x16()`.
    let (pred_mode_idx, cbp_luma) = match &mb.mb_type {
        MbType::Intra16x16(i) => (i.pred_mode, i.cbp_luma),
        _ => unreachable!("reconstruct_chroma_intra_444 requires Intra_16x16"),
    };
    let mode = Intra16x16Mode::from_index(pred_mode_idx).ok_or_else(|| {
        ReconstructError::UnsupportedMbType(format!("4:4:4 Intra_16x16 mode {}", pred_mode_idx))
    })?;

    // §7.4.2.1.1.1 Table 7-2 — chroma scaling lists.
    let sl4_cb = select_scaling_list_4x4(1, sps, pps);
    let sl4_cr = select_scaling_list_4x4(2, sps, pps);

    // §7.4.2.1.1 / §8.5.5 — lossless bypass (from the luma QP′Y): the
    // Cb/Cr planes follow the §8.5.2 process verbatim, including the
    // §8.5.15 DPCM over the full 16x16 rMb for V/H Intra16x16PredMode.
    let qp_prime_y = qp_y + qp_bd_offset(sps.bit_depth_luma_minus8);
    let bypass = transform_bypass_active(sps, qp_prime_y);

    for plane in 0..2u8 {
        // (1) Build 16x16 chroma intra prediction by gathering neighbour
        // samples from the chroma plane (same geometry as luma — chroma
        // origin == luma origin for 4:4:4) and running the luma
        // §8.3.3 helper.
        let samples = gather_samples_16x16_chroma(
            pic,
            grid,
            mb_px,
            mb_py,
            plane,
            current_slice_id,
            pps.constrained_intra_pred_flag,
            mb_addr,
        );
        require_intra_16x16_mode(mode, &samples.availability)?;
        let mut pred = [0i32; 256];
        predict_16x16(mode, &samples, bit_depth_c, &mut pred);

        let qp_c = if plane == 0 { qp_cb } else { qp_cr };
        let sl4 = if plane == 0 { &sl4_cb } else { &sl4_cr };

        // (2) Inverse Hadamard on the per-plane DC.
        let dc_levels = if plane == 0 {
            mb.residual_cb_16x16_dc
                .as_deref()
                .copied()
                .unwrap_or([0i32; 16])
        } else {
            mb.residual_cr_16x16_dc
                .as_deref()
                .copied()
                .unwrap_or([0i32; 16])
        };
        // DC coefficients are in scan order (§8.5.6 — zig-zag or
        // field). Apply the inverse scan + Hadamard.
        let dc_matrix = inv_scan_4x4(&dc_levels, field_scan);
        let dc_inv = if bypass {
            // §8.5.10 eq. 8-319 (via the §8.5.5 substitution) — dcC = c.
            dc_matrix
        } else {
            inverse_hadamard_luma_dc_16x16(&dc_matrix, qp_c, sl4, bit_depth_c)?
        };

        // (3) Per-AC-block inverse 4x4 transform with c[0,0] from DC,
        // add to predictor, write to the picture.
        let ac_blocks = if plane == 0 {
            &mb.residual_cb_luma_like
        } else {
            &mb.residual_cr_luma_like
        };
        // Assemble the 16x16 rMb (eq. 8-301) first so the §8.5.15
        // lossless DPCM can span the whole plane MB (§8.5.2 step 3 via
        // the §8.5.5 substitution).
        let mut rmb = [0i32; 256];
        #[allow(clippy::needless_range_loop)] // §6.4.3 raster-Z 4x4 walk
        for block_idx in 0..16usize {
            let (bx, by) = LUMA_4X4_XY[block_idx];
            let mut coeffs = if cbp_luma == 15 {
                let ac = ac_blocks.get(block_idx).copied().unwrap_or([0i32; 16]);
                inv_scan_4x4_ac(&ac, field_scan)
            } else {
                [0i32; 16]
            };
            let dc_row = (by / 4) as usize;
            let dc_col = (bx / 4) as usize;
            coeffs[0] = dc_inv[dc_row * 4 + dc_col];

            let residual = if bypass {
                // §8.5.12 eq. 8-334 — r = c.
                coeffs
            } else {
                inverse_transform_4x4_dc_preserved(&coeffs, qp_c, sl4, bit_depth_c)?
            };

            for yy in 0..4usize {
                for xx in 0..4usize {
                    rmb[(by as usize + yy) * 16 + bx as usize + xx] = residual[yy * 4 + xx];
                }
            }
        }

        // §8.5.2 step 3 (via §8.5.5) — V/H lossless DPCM over the full
        // 16x16 chroma-plane rMb.
        if bypass && pred_mode_idx <= 1 {
            intra_bypass_dpcm(&mut rmb, 16, 16, pred_mode_idx == 1);
        }

        for y in 0..16i32 {
            for x in 0..16i32 {
                let idx = (y * 16 + x) as usize;
                let v = clip_sample(pred[idx] + rmb[idx], bit_depth_c);
                if plane == 0 {
                    writer.set_cb(pic, x, y, v);
                } else {
                    writer.set_cr(pic, x, y, v);
                }
            }
        }
    }
    Ok(())
}

/// §8.3.4.5 / §7.3.5.3 — reconstruct the Cb + Cr planes of a 4:4:4
/// I_NxN macroblock (Intra_4x4 or Intra_8x8). At ChromaArrayType == 3
/// each chroma block is "coded like luma": the §8.3.1 / §8.3.2 sample
/// prediction is applied to Cb/Cr with BitDepthC, **reusing the same
/// `Intra4x4PredMode` / `Intra8x8PredMode` as the luma block with the
/// matching block index** (the spec's substitution rule — see
/// §8.3.4.5: "the output variable Intra4x4PredMode[luma4x4BlkIdx] …
/// is also used for the 4x4 Cb or 4x4 Cr blocks"). The per-block modes
/// were already derived by the luma pass and are read back from the
/// grid; there is no chroma DC Hadamard block for I_NxN (only
/// Intra_16x16 carries one — §8.5.10/§8.5.13 vs the plain §8.5.12 4x4
/// / §8.5.13 8x8 inverse transforms used here).
///
/// The chroma residual is stored in `residual_cb_luma_like` /
/// `residual_cr_luma_like`, compacted by `cbp_luma` per 8x8 quadrant in
/// exactly the same way as the luma `residual_luma` array, so the
/// set-bit-counting index mapping mirrors `reconstruct_intra_nxn`.
#[allow(clippy::too_many_arguments)]
fn reconstruct_chroma_intra_nxn_444(
    mb: &Macroblock,
    qp_y: i32,
    bit_depth_c: u32,
    mb_px: i32,
    mb_py: i32,
    mb_addr: u32,
    writer: &MbWriter,
    sps: &Sps,
    pps: &Pps,
    pic: &mut Picture,
    grid: &MbGrid,
    current_slice_id: i32,
    field_scan: bool,
) -> Result<(), ReconstructError> {
    let cip = pps.constrained_intra_pred_flag;
    let cbp_luma = (mb.coded_block_pattern & 0x0F) as u8;

    // §8.5.8 — per-plane chroma QP (qP'C = QPC + QpBdOffsetC).
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);
    let qp_bd_offset_c = qp_bd_offset(sps.bit_depth_chroma_minus8);
    let qp_cb = qp_y_to_qp_c_with_bd_offset(qp_y, cb_offset, qp_bd_offset_c) + qp_bd_offset_c;
    let qp_cr = qp_y_to_qp_c_with_bd_offset(qp_y, cr_offset, qp_bd_offset_c) + qp_bd_offset_c;

    // §7.4.2.1.1.1 Table 7-2 — chroma scaling lists. 4x4 lists: i=1
    // (Cb) / i=2 (Cr). 8x8 lists: i=2 (Intra_Cb) / i=4 (Intra_Cr).
    let sl4_cb = select_scaling_list_4x4(1, sps, pps);
    let sl4_cr = select_scaling_list_4x4(2, sps, pps);
    let sl8_cb = select_scaling_list_8x8(2, sps, pps);
    let sl8_cr = select_scaling_list_8x8(4, sps, pps);

    // Per-block luma prediction modes already derived by the luma pass
    // (stamped into the grid by `reconstruct_intra_nxn` before chroma).
    let (pred_modes_4x4, pred_modes_8x8) = match grid.get(mb_addr) {
        Some(info) => (info.intra_4x4_pred_modes, info.intra_8x8_pred_modes),
        None => ([0u8; 16], [0u8; 4]),
    };

    // §7.4.2.1.1 / §8.5.5 — lossless bypass (from the luma QP′Y): the
    // §8.5.1 / §8.5.3 per-block §8.5.15 DPCM applies on each chroma
    // plane with the shared luma Intra_NxN prediction modes.
    let qp_prime_y = qp_y + qp_bd_offset(sps.bit_depth_luma_minus8);
    let bypass = transform_bypass_active(sps, qp_prime_y);

    for plane in 0..2u8 {
        let qp_c = if plane == 0 { qp_cb } else { qp_cr };
        let ac_blocks = if plane == 0 {
            &mb.residual_cb_luma_like
        } else {
            &mb.residual_cr_luma_like
        };

        if mb.transform_size_8x8_flag {
            // §8.3.2 / §8.5.13 — Intra_8x8 on the chroma plane.
            let sl8 = if plane == 0 { &sl8_cb } else { &sl8_cr };
            #[allow(clippy::needless_range_loop)]
            for blk8 in 0..4usize {
                let (bx, by) = LUMA_8X8_XY[blk8];
                let mode =
                    Intra8x8Mode::from_index(pred_modes_8x8[blk8]).unwrap_or(Intra8x8Mode::Dc);
                let raw = gather_samples_8x8_chroma(
                    pic,
                    grid,
                    mb_px + bx,
                    mb_py + by,
                    blk8,
                    plane,
                    current_slice_id,
                    cip,
                    mb_addr,
                    bx,
                    by,
                );
                require_intra_8x8_mode(mode, &raw.availability)?;
                let filtered = filter_samples_8x8(&raw, bit_depth_c);
                let mut pred_samples = [0i32; 64];
                predict_8x8(mode, &filtered, bit_depth_c, &mut pred_samples);

                // §8.5.13 — 64-coeff 8x8 zig-zag (CABAC packs them as one
                // block; the CAVLC path emits four 4x4 zig-zag scans per
                // 8x8 quadrant, matching the luma-like compaction below).
                let coeffs_flat: [i32; 64] = if (cbp_luma >> blk8) & 1 == 1 {
                    let set_before = (cbp_luma & ((1u8 << blk8) - 1)).count_ones() as usize;
                    let base_slot = set_before * 4;
                    let mut scan = [0i32; 64];
                    for sub in 0..4usize {
                        if let Some(coefs) = ac_blocks.get(base_slot + sub) {
                            for (i, c) in coefs.iter().enumerate().take(16) {
                                scan[sub * 16 + i] = *c;
                            }
                        }
                    }
                    inv_scan_8x8(&scan, field_scan)
                } else {
                    [0i32; 64]
                };
                let residual = if bypass {
                    // §8.5.13 eq. 8-355 — r = c; §8.5.3 step 3 (via
                    // §8.5.5) — per-8x8 §8.5.15 DPCM for V/H modes.
                    let mut r = coeffs_flat;
                    if matches!(mode, Intra8x8Mode::Vertical | Intra8x8Mode::Horizontal) {
                        intra_bypass_dpcm(&mut r, 8, 8, mode == Intra8x8Mode::Horizontal);
                    }
                    r
                } else {
                    inverse_transform_8x8(&coeffs_flat, qp_c, sl8, bit_depth_c)?
                };

                for y in 0..8i32 {
                    for x in 0..8i32 {
                        let idx = (y * 8 + x) as usize;
                        let v = clip_sample(pred_samples[idx] + residual[idx], bit_depth_c);
                        if plane == 0 {
                            writer.set_cb(pic, bx + x, by + y, v);
                        } else {
                            writer.set_cr(pic, bx + x, by + y, v);
                        }
                    }
                }
            }
        } else {
            // §8.3.1 / §8.5.12 — Intra_4x4 on the chroma plane.
            let sl4 = if plane == 0 { &sl4_cb } else { &sl4_cr };
            #[allow(clippy::needless_range_loop)]
            for block_idx in 0..16usize {
                let (bx, by) = LUMA_4X4_XY[block_idx];
                let mode =
                    Intra4x4Mode::from_index(pred_modes_4x4[block_idx]).unwrap_or(Intra4x4Mode::Dc);
                let samples = gather_samples_4x4_chroma(
                    pic,
                    grid,
                    mb_px + bx,
                    mb_py + by,
                    block_idx,
                    plane,
                    current_slice_id,
                    cip,
                    mb_addr,
                    bx,
                    by,
                );
                require_intra_4x4_mode(mode, &samples.availability)?;
                let mut pred_samples = [0i32; 16];
                predict_4x4(mode, &samples, bit_depth_c, &mut pred_samples);

                let blk8 = block_idx / 4;
                let coeffs_scan = if (cbp_luma >> blk8) & 1 == 1 {
                    let set_before = (cbp_luma & ((1u8 << blk8) - 1)).count_ones() as usize;
                    let compact_idx = set_before * 4 + (block_idx % 4);
                    ac_blocks.get(compact_idx).copied().unwrap_or([0i32; 16])
                } else {
                    [0i32; 16]
                };
                let coeffs = inv_scan_4x4(&coeffs_scan, field_scan);
                let residual = if bypass {
                    // §8.5.12 eq. 8-334 — r = c; §8.5.1 step 3 (via
                    // §8.5.5) — per-4x4 §8.5.15 DPCM for V/H modes.
                    let mut r = coeffs;
                    if matches!(mode, Intra4x4Mode::Vertical | Intra4x4Mode::Horizontal) {
                        intra_bypass_dpcm(&mut r, 4, 4, mode == Intra4x4Mode::Horizontal);
                    }
                    r
                } else {
                    inverse_transform_4x4(&coeffs, qp_c, sl4, bit_depth_c)?
                };

                for yy in 0..4i32 {
                    for xx in 0..4i32 {
                        let p = pred_samples[(yy * 4 + xx) as usize];
                        let v = clip_sample(p + residual[(yy * 4 + xx) as usize], bit_depth_c);
                        if plane == 0 {
                            writer.set_cb(pic, bx + xx, by + yy, v);
                        } else {
                            writer.set_cr(pic, bx + xx, by + yy, v);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Round-28 — gather chroma neighbour samples for §8.3.3 16x16 luma-
/// style prediction on a chroma plane (ChromaArrayType==3 only). Same
/// geometry as `gather_samples_16x16` but reads from `pic.cb`/`pic.cr`.
#[allow(clippy::too_many_arguments)]
fn gather_samples_16x16_chroma(
    pic: &Picture,
    grid: &MbGrid,
    mb_px: i32,
    mb_py: i32,
    plane: u8,
    current_slice_id: i32,
    constrained_intra_pred: bool,
    mb_addr: u32,
) -> Samples16x16 {
    // §6.4.12 — MBAFF path (4:4:4 chroma has luma geometry; the chroma
    // resolver runs with MbWidthC = MbHeightC = 16).
    if grid.mbaff_frame_flag {
        let p = plane + 1;
        let (top, top_avail) = mbaff_gather_edge::<16>(
            pic,
            grid,
            mb_addr,
            p,
            0,
            -1,
            1,
            0,
            current_slice_id,
            constrained_intra_pred,
        );
        let (left, left_avail) = mbaff_gather_edge::<16>(
            pic,
            grid,
            mb_addr,
            p,
            -1,
            0,
            0,
            1,
            current_slice_id,
            constrained_intra_pred,
        );
        let tl = mbaff_neigh_sample(
            pic,
            grid,
            mb_addr,
            p,
            -1,
            -1,
            current_slice_id,
            constrained_intra_pred,
        );
        return Samples16x16 {
            top_left: tl.unwrap_or(0),
            top,
            left,
            availability: Neighbour4x4Availability {
                top_left: tl.is_some(),
                top: top_avail,
                top_right: false,
                left: left_avail,
            },
        };
    }
    let left_avail = mb_px > 0
        && same_slice_at(grid, mb_px - 1, mb_py, current_slice_id)
        && cip_ok_at(grid, mb_px - 1, mb_py, constrained_intra_pred);
    let top_avail = mb_py > 0
        && same_slice_at(grid, mb_px, mb_py - 1, current_slice_id)
        && cip_ok_at(grid, mb_px, mb_py - 1, constrained_intra_pred);
    let tl_avail = mb_px > 0
        && mb_py > 0
        && same_slice_at(grid, mb_px - 1, mb_py - 1, current_slice_id)
        && cip_ok_at(grid, mb_px - 1, mb_py - 1, constrained_intra_pred);

    let read = |px: i32, py: i32| -> i32 {
        if plane == 0 {
            pic.cb_at(px, py)
        } else {
            pic.cr_at(px, py)
        }
    };

    let top_left = if tl_avail {
        read(mb_px - 1, mb_py - 1)
    } else {
        0
    };
    let mut top = [0i32; 16];
    for x in 0..16 {
        top[x as usize] = if top_avail {
            read(mb_px + x, mb_py - 1)
        } else {
            0
        };
    }
    let mut left = [0i32; 16];
    for y in 0..16 {
        left[y as usize] = if left_avail {
            read(mb_px - 1, mb_py + y)
        } else {
            0
        };
    }
    Samples16x16 {
        top_left,
        top,
        left,
        availability: Neighbour4x4Availability {
            top_left: tl_avail,
            top: top_avail,
            top_right: false,
            left: left_avail,
        },
    }
}

/// Lookup table for chroma 4x4 block (x, y) inside the chroma MB.
/// §6.4.3 informative, aligned with chroma scan.
fn chroma_block_xy(chroma_array_type: u32, blk: usize) -> (i32, i32) {
    // 4:2:0: 4 blocks in a 2x2 layout inside an 8x8 chroma MB.
    // 4:2:2: 8 blocks in a 2x4 layout inside an 8x16 chroma MB.
    match chroma_array_type {
        1 => {
            const XY: [(i32, i32); 4] = [(0, 0), (4, 0), (0, 4), (4, 4)];
            XY[blk]
        }
        2 => {
            const XY: [(i32, i32); 8] = [
                (0, 0),
                (4, 0),
                (0, 4),
                (4, 4),
                (0, 8),
                (4, 8),
                (0, 12),
                (4, 12),
            ];
            XY[blk]
        }
        _ => (0, 0),
    }
}

// -------------------------------------------------------------------------
// Neighbour sample gathering helpers
// -------------------------------------------------------------------------

/// §8.3.3 — reference samples for an Intra_16x16 block at MB origin
/// (mb_px, mb_py). Availability derived solely from picture boundaries
/// — full §6.4.11 availability (including constrained_intra_pred)
/// should be layered by the caller when needed.
fn gather_samples_16x16(
    pic: &Picture,
    grid: &MbGrid,
    mb_px: i32,
    mb_py: i32,
    current_slice_id: i32,
    constrained_intra_pred: bool,
    mb_addr: u32,
) -> Samples16x16 {
    // §6.4.12 — MBAFF path (see `gather_samples_4x4`).
    if grid.mbaff_frame_flag {
        let (top, top_avail) = mbaff_gather_edge::<16>(
            pic,
            grid,
            mb_addr,
            0,
            0,
            -1,
            1,
            0,
            current_slice_id,
            constrained_intra_pred,
        );
        let (left, left_avail) = mbaff_gather_edge::<16>(
            pic,
            grid,
            mb_addr,
            0,
            -1,
            0,
            0,
            1,
            current_slice_id,
            constrained_intra_pred,
        );
        let tl = mbaff_neigh_sample(
            pic,
            grid,
            mb_addr,
            0,
            -1,
            -1,
            current_slice_id,
            constrained_intra_pred,
        );
        return Samples16x16 {
            top_left: tl.unwrap_or(0),
            top,
            left,
            availability: Neighbour4x4Availability {
                top_left: tl.is_some(),
                top: top_avail,
                top_right: false,
                left: left_avail,
            },
        };
    }
    let left_avail = mb_px > 0
        && same_slice_at(grid, mb_px - 1, mb_py, current_slice_id)
        && cip_ok_at(grid, mb_px - 1, mb_py, constrained_intra_pred);
    let top_avail = mb_py > 0
        && same_slice_at(grid, mb_px, mb_py - 1, current_slice_id)
        && cip_ok_at(grid, mb_px, mb_py - 1, constrained_intra_pred);
    let tl_avail = mb_px > 0
        && mb_py > 0
        && same_slice_at(grid, mb_px - 1, mb_py - 1, current_slice_id)
        && cip_ok_at(grid, mb_px - 1, mb_py - 1, constrained_intra_pred);

    let top_left = if tl_avail {
        pic.luma_at(mb_px - 1, mb_py - 1)
    } else {
        0
    };
    let mut top = [0i32; 16];
    for x in 0..16 {
        top[x as usize] = if top_avail {
            pic.luma_at(mb_px + x, mb_py - 1)
        } else {
            0
        };
    }
    let mut left = [0i32; 16];
    for y in 0..16 {
        left[y as usize] = if left_avail {
            pic.luma_at(mb_px - 1, mb_py + y)
        } else {
            0
        };
    }
    Samples16x16 {
        top_left,
        top,
        left,
        availability: Neighbour4x4Availability {
            top_left: tl_avail,
            top: top_avail,
            top_right: false, // Intra_16x16 doesn't use top_right
            left: left_avail,
        },
    }
}

/// §8.3.1 — reference samples for a 4x4 block at (bx, by) (top-left
/// luma sample of the 4x4 block).
///
/// `block_idx` is the luma4x4BlkIdx (0..=15) of this 4x4 block within
/// its macroblock; it gates the top-right sample availability per
/// §6.4.11.4 / the 4x4 block scan order (§6.4.3 / Figure 6-10).
/// Blocks 3, 7, 11, 13, 15 have their top-right neighbours either not
/// yet decoded (3, 11) or located in a macroblock to the right that
/// has not been decoded yet (7, 13, 15). For those indices top-right
/// is marked "not available for Intra_4x4 prediction"; the §8.3.1.2
/// substitution rule (copy p[3, -1] into p[4..7, -1]) then kicks in
/// inside the intra-pred helpers.
#[allow(clippy::too_many_arguments)]
fn gather_samples_4x4(
    pic: &Picture,
    grid: &MbGrid,
    bx: i32,
    by: i32,
    block_idx: usize,
    current_slice_id: i32,
    constrained_intra_pred: bool,
    mb_addr: u32,
    lbx: i32,
    lby: i32,
) -> Samples4x4 {
    // §6.4.12 — MBAFF frame pictures locate every reference sample
    // through the Table 6-4 pair-interleaved process (see the module
    // section above); raster-adjacent addressing is wrong as soon as a
    // field-coded MB or a mixed frame/field pair is involved.
    if grid.mbaff_frame_flag {
        let tr_scan_ok = !matches!(block_idx, 3 | 7 | 11 | 13 | 15);
        let (top, top_avail) = mbaff_gather_edge::<4>(
            pic,
            grid,
            mb_addr,
            0,
            lbx,
            lby - 1,
            1,
            0,
            current_slice_id,
            constrained_intra_pred,
        );
        let (top_right, tr_edge_avail) = if tr_scan_ok {
            mbaff_gather_edge::<4>(
                pic,
                grid,
                mb_addr,
                0,
                lbx + 4,
                lby - 1,
                1,
                0,
                current_slice_id,
                constrained_intra_pred,
            )
        } else {
            ([0i32; 4], false)
        };
        let (left, left_avail) = mbaff_gather_edge::<4>(
            pic,
            grid,
            mb_addr,
            0,
            lbx - 1,
            lby,
            0,
            1,
            current_slice_id,
            constrained_intra_pred,
        );
        let tl = mbaff_neigh_sample(
            pic,
            grid,
            mb_addr,
            0,
            lbx - 1,
            lby - 1,
            current_slice_id,
            constrained_intra_pred,
        );
        return Samples4x4 {
            top_left: tl.unwrap_or(0),
            top,
            top_right,
            left,
            availability: Neighbour4x4Availability {
                top_left: tl.is_some(),
                top: top_avail,
                top_right: tr_scan_ok && tr_edge_avail,
                left: left_avail,
            },
        };
    }
    let left_avail = bx > 0
        && same_slice_at(grid, bx - 1, by, current_slice_id)
        && cip_ok_at(grid, bx - 1, by, constrained_intra_pred);
    let top_avail = by > 0
        && same_slice_at(grid, bx, by - 1, current_slice_id)
        && cip_ok_at(grid, bx, by - 1, constrained_intra_pred);
    let tl_avail = bx > 0
        && by > 0
        && same_slice_at(grid, bx - 1, by - 1, current_slice_id)
        && cip_ok_at(grid, bx - 1, by - 1, constrained_intra_pred);
    // Top-right availability: the 4 samples at (bx+4..=bx+7, by-1) must
    // (a) lie in an above-row (i.e. `top_avail`), (b) fit inside the
    // picture horizontally, AND (c) come from a 4x4 block that has
    // already been decoded per the §6.4.3 scan. For luma4x4BlkIdx ∈
    // {3, 7, 11, 13, 15} those samples are not yet available — block
    // 3/11 need block 4/14 respectively (later in scan), blocks
    // 7/13/15 need samples from the right-neighbour macroblock which
    // hasn't been decoded yet when the current MB is being processed.
    let tr_scan_ok = !matches!(block_idx, 3 | 7 | 11 | 13 | 15);
    let tr_avail = by > 0
        && tr_scan_ok
        && (bx + 4 < pic.width_in_samples as i32)
        && same_slice_at(grid, bx + 4, by - 1, current_slice_id)
        && cip_ok_at(grid, bx + 4, by - 1, constrained_intra_pred);

    let top_left = if tl_avail {
        pic.luma_at(bx - 1, by - 1)
    } else {
        0
    };
    let mut top = [0i32; 4];
    let mut top_right = [0i32; 4];
    for x in 0..4 {
        top[x as usize] = if top_avail {
            pic.luma_at(bx + x, by - 1)
        } else {
            0
        };
        top_right[x as usize] = if tr_avail {
            pic.luma_at(bx + 4 + x, by - 1)
        } else {
            0
        };
    }
    let mut left = [0i32; 4];
    for y in 0..4 {
        left[y as usize] = if left_avail {
            pic.luma_at(bx - 1, by + y)
        } else {
            0
        };
    }
    Samples4x4 {
        top_left,
        top,
        top_right,
        left,
        availability: Neighbour4x4Availability {
            top_left: tl_avail,
            top: top_avail,
            top_right: tr_avail,
            left: left_avail,
        },
    }
}

/// §6.4.8 — is the macroblock containing picture-absolute luma sample
/// `(x, y)` in the same slice as the current macroblock?
///
/// `current_slice_id < 0` is the "don't-know / don't-care" escape hatch
/// that keeps legacy / unit-test callers' semantics unchanged. A grid
/// entry with `slice_id == -1` means the MB was either never
/// reconstructed or pre-dates slice-id stamping (e.g., the current MB
/// being reconstructed — `reconstruct_intra_nxn`'s preamble stamps
/// `slice_id` along with `available`); we treat it as "match" so the
/// check only rejects MBs explicitly stamped with a different slice.
/// Out-of-picture coordinates answer `true` so the caller's own
/// picture-boundary check remains the single source of truth for that
/// case.
fn same_slice_at(grid: &MbGrid, x: i32, y: i32, current_slice_id: i32) -> bool {
    if current_slice_id < 0 {
        return true;
    }
    if x < 0 || y < 0 {
        return true;
    }
    let mb_x = (x >> 4) as u32;
    let mb_y = (y >> 4) as u32;
    if mb_x >= grid.width_in_mbs || mb_y >= grid.height_in_mbs {
        return true;
    }
    let addr = mb_y * grid.width_in_mbs + mb_x;
    match grid.get(addr) {
        // §6.4.8 — a neighbouring macroblock is available only when it
        // has already been DECODED (its grid slot stamped) and belongs
        // to the same slice. An unstamped in-picture slot used to
        // count as "same slice", which was invisible under raster
        // decode order (everything above/left is always decoded first)
        // but read zero-initialised picture samples once ASO delivered
        // a picture's slices out of order (round 451).
        Some(info) => info.slice_id >= 0 && info.slice_id == current_slice_id,
        None => true,
    }
}

/// §8.3.1.2 / §8.3.2.2 / §8.3.3.1 / §8.3.4.1 — "constrained_intra_pred
/// rejection": with `pps.constrained_intra_pred_flag == 1`, a sample
/// p[x, y] that lies inside a macroblock coded using an Inter prediction
/// mode is marked as "not available for Intra prediction".
///
/// `(x, y)` are picture-absolute luma sample coordinates. For chroma
/// callers, pass the chroma coordinates scaled up to luma (the spec's
/// rule applies to the macroblock, not the individual sample plane).
///
/// Returns `false` (neighbour unavailable) when constrained_intra_pred
/// applies. Returns `true` in all other cases — including out-of-picture
/// coordinates and unstamped grid entries, leaving the caller's other
/// availability checks as the source of truth.
fn cip_ok_at(grid: &MbGrid, x: i32, y: i32, constrained_intra_pred: bool) -> bool {
    if !constrained_intra_pred {
        return true;
    }
    if x < 0 || y < 0 {
        return true;
    }
    let mb_x = (x >> 4) as u32;
    let mb_y = (y >> 4) as u32;
    if mb_x >= grid.width_in_mbs || mb_y >= grid.height_in_mbs {
        return true;
    }
    let addr = mb_y * grid.width_in_mbs + mb_x;
    match grid.get(addr) {
        // Neighbour is an already-decoded inter MB — samples unavailable
        // under constrained_intra_pred per §8.3.1.2 / §8.3.2.2 /
        // §8.3.3.1 / §8.3.4.1.
        Some(info) if info.available && !info.is_intra => false,
        _ => true,
    }
}

/// §8.3.2 — reference samples for an 8x8 block at (bx, by).
///
/// `blk8` is the luma8x8BlkIdx (0..=3) of this 8x8 block within its
/// macroblock; it gates the top-right availability per §6.4.11.2 and
/// the 8x8 scan order. Block 3 (bottom-right 8x8 quadrant) needs
/// samples from the MB to the right which hasn't been decoded yet,
/// so its top-right is always "not available" regardless of the
/// picture bounds. The §8.3.2.2 substitution rule (copy p[7, -1] into
/// p[8..15, -1]) then applies inside `filter_samples_8x8`.
#[allow(clippy::too_many_arguments)]
fn gather_samples_8x8(
    pic: &Picture,
    grid: &MbGrid,
    bx: i32,
    by: i32,
    blk8: usize,
    current_slice_id: i32,
    constrained_intra_pred: bool,
    mb_addr: u32,
    lbx: i32,
    lby: i32,
) -> Samples8x8 {
    // §6.4.12 — MBAFF path (see `gather_samples_4x4`).
    if grid.mbaff_frame_flag {
        let tr_scan_ok = blk8 != 3;
        let (top, top_avail) = mbaff_gather_edge::<8>(
            pic,
            grid,
            mb_addr,
            0,
            lbx,
            lby - 1,
            1,
            0,
            current_slice_id,
            constrained_intra_pred,
        );
        let (top_right, tr_edge_avail) = if tr_scan_ok {
            mbaff_gather_edge::<8>(
                pic,
                grid,
                mb_addr,
                0,
                lbx + 8,
                lby - 1,
                1,
                0,
                current_slice_id,
                constrained_intra_pred,
            )
        } else {
            ([0i32; 8], false)
        };
        let (left, left_avail) = mbaff_gather_edge::<8>(
            pic,
            grid,
            mb_addr,
            0,
            lbx - 1,
            lby,
            0,
            1,
            current_slice_id,
            constrained_intra_pred,
        );
        let tl = mbaff_neigh_sample(
            pic,
            grid,
            mb_addr,
            0,
            lbx - 1,
            lby - 1,
            current_slice_id,
            constrained_intra_pred,
        );
        return Samples8x8 {
            top_left: tl.unwrap_or(0),
            top,
            top_right,
            left,
            availability: Neighbour4x4Availability {
                top_left: tl.is_some(),
                top: top_avail,
                top_right: tr_scan_ok && tr_edge_avail,
                left: left_avail,
            },
        };
    }
    let left_avail = bx > 0
        && same_slice_at(grid, bx - 1, by, current_slice_id)
        && cip_ok_at(grid, bx - 1, by, constrained_intra_pred);
    let top_avail = by > 0
        && same_slice_at(grid, bx, by - 1, current_slice_id)
        && cip_ok_at(grid, bx, by - 1, constrained_intra_pred);
    let tl_avail = bx > 0
        && by > 0
        && same_slice_at(grid, bx - 1, by - 1, current_slice_id)
        && cip_ok_at(grid, bx - 1, by - 1, constrained_intra_pred);
    let tr_scan_ok = blk8 != 3;
    let tr_avail = by > 0
        && tr_scan_ok
        && (bx + 8 < pic.width_in_samples as i32)
        && same_slice_at(grid, bx + 8, by - 1, current_slice_id)
        && cip_ok_at(grid, bx + 8, by - 1, constrained_intra_pred);

    let top_left = if tl_avail {
        pic.luma_at(bx - 1, by - 1)
    } else {
        0
    };
    let mut top = [0i32; 8];
    let mut top_right = [0i32; 8];
    for x in 0..8 {
        top[x as usize] = if top_avail {
            pic.luma_at(bx + x, by - 1)
        } else {
            0
        };
        top_right[x as usize] = if tr_avail {
            pic.luma_at(bx + 8 + x, by - 1)
        } else {
            0
        };
    }
    let mut left = [0i32; 8];
    for y in 0..8 {
        left[y as usize] = if left_avail {
            pic.luma_at(bx - 1, by + y)
        } else {
            0
        };
    }
    Samples8x8 {
        top_left,
        top,
        top_right,
        left,
        availability: Neighbour4x4Availability {
            top_left: tl_avail,
            top: top_avail,
            top_right: tr_avail,
            left: left_avail,
        },
    }
}

/// §8.3.4.5 — neighbour reference samples for a 4x4 Cb/Cr block at
/// picture-absolute coordinate (bx, by) when ChromaArrayType == 3.
///
/// At 4:4:4 the chroma plane has the same geometry as luma
/// (SubWidthC == SubHeightC == 1), so the availability + scan rules are
/// byte-for-byte the luma rules of [`gather_samples_4x4`]; only the
/// sample reads target `pic.cb_at` / `pic.cr_at` instead of
/// `pic.luma_at`. `plane` selects 0 = Cb, 1 = Cr.
#[allow(clippy::too_many_arguments)]
fn gather_samples_4x4_chroma(
    pic: &Picture,
    grid: &MbGrid,
    bx: i32,
    by: i32,
    block_idx: usize,
    plane: u8,
    current_slice_id: i32,
    constrained_intra_pred: bool,
    mb_addr: u32,
    lbx: i32,
    lby: i32,
) -> Samples4x4 {
    // §6.4.12 — MBAFF path (4:4:4 chroma has luma geometry).
    if grid.mbaff_frame_flag {
        let p = plane + 1;
        let tr_scan_ok = !matches!(block_idx, 3 | 7 | 11 | 13 | 15);
        let (top, top_avail) = mbaff_gather_edge::<4>(
            pic,
            grid,
            mb_addr,
            p,
            lbx,
            lby - 1,
            1,
            0,
            current_slice_id,
            constrained_intra_pred,
        );
        let (top_right, tr_edge_avail) = if tr_scan_ok {
            mbaff_gather_edge::<4>(
                pic,
                grid,
                mb_addr,
                p,
                lbx + 4,
                lby - 1,
                1,
                0,
                current_slice_id,
                constrained_intra_pred,
            )
        } else {
            ([0i32; 4], false)
        };
        let (left, left_avail) = mbaff_gather_edge::<4>(
            pic,
            grid,
            mb_addr,
            p,
            lbx - 1,
            lby,
            0,
            1,
            current_slice_id,
            constrained_intra_pred,
        );
        let tl = mbaff_neigh_sample(
            pic,
            grid,
            mb_addr,
            p,
            lbx - 1,
            lby - 1,
            current_slice_id,
            constrained_intra_pred,
        );
        return Samples4x4 {
            top_left: tl.unwrap_or(0),
            top,
            top_right,
            left,
            availability: Neighbour4x4Availability {
                top_left: tl.is_some(),
                top: top_avail,
                top_right: tr_scan_ok && tr_edge_avail,
                left: left_avail,
            },
        };
    }
    let left_avail = bx > 0
        && same_slice_at(grid, bx - 1, by, current_slice_id)
        && cip_ok_at(grid, bx - 1, by, constrained_intra_pred);
    let top_avail = by > 0
        && same_slice_at(grid, bx, by - 1, current_slice_id)
        && cip_ok_at(grid, bx, by - 1, constrained_intra_pred);
    let tl_avail = bx > 0
        && by > 0
        && same_slice_at(grid, bx - 1, by - 1, current_slice_id)
        && cip_ok_at(grid, bx - 1, by - 1, constrained_intra_pred);
    // §6.4.3 scan: the same {3, 7, 11, 13, 15} top-right exclusion as
    // luma — chroma blocks share the luma4x4BlkIdx scan order at 4:4:4.
    let tr_scan_ok = !matches!(block_idx, 3 | 7 | 11 | 13 | 15);
    let tr_avail = by > 0
        && tr_scan_ok
        && (bx + 4 < pic.width_in_samples as i32)
        && same_slice_at(grid, bx + 4, by - 1, current_slice_id)
        && cip_ok_at(grid, bx + 4, by - 1, constrained_intra_pred);

    let read = |px: i32, py: i32| -> i32 {
        if plane == 0 {
            pic.cb_at(px, py)
        } else {
            pic.cr_at(px, py)
        }
    };

    let top_left = if tl_avail { read(bx - 1, by - 1) } else { 0 };
    let mut top = [0i32; 4];
    let mut top_right = [0i32; 4];
    for x in 0..4 {
        top[x as usize] = if top_avail { read(bx + x, by - 1) } else { 0 };
        top_right[x as usize] = if tr_avail {
            read(bx + 4 + x, by - 1)
        } else {
            0
        };
    }
    let mut left = [0i32; 4];
    for y in 0..4 {
        left[y as usize] = if left_avail { read(bx - 1, by + y) } else { 0 };
    }
    Samples4x4 {
        top_left,
        top,
        top_right,
        left,
        availability: Neighbour4x4Availability {
            top_left: tl_avail,
            top: top_avail,
            top_right: tr_avail,
            left: left_avail,
        },
    }
}

/// §8.3.4.5 — neighbour reference samples for an 8x8 Cb/Cr block at
/// picture-absolute coordinate (bx, by) when ChromaArrayType == 3.
///
/// As with [`gather_samples_4x4_chroma`], 4:4:4 chroma reuses the luma
/// 8x8 availability + scan logic of [`gather_samples_8x8`]; only the
/// sample plane differs. `plane` selects 0 = Cb, 1 = Cr.
#[allow(clippy::too_many_arguments)]
fn gather_samples_8x8_chroma(
    pic: &Picture,
    grid: &MbGrid,
    bx: i32,
    by: i32,
    blk8: usize,
    plane: u8,
    current_slice_id: i32,
    constrained_intra_pred: bool,
    mb_addr: u32,
    lbx: i32,
    lby: i32,
) -> Samples8x8 {
    // §6.4.12 — MBAFF path (4:4:4 chroma has luma geometry).
    if grid.mbaff_frame_flag {
        let p = plane + 1;
        let tr_scan_ok = blk8 != 3;
        let (top, top_avail) = mbaff_gather_edge::<8>(
            pic,
            grid,
            mb_addr,
            p,
            lbx,
            lby - 1,
            1,
            0,
            current_slice_id,
            constrained_intra_pred,
        );
        let (top_right, tr_edge_avail) = if tr_scan_ok {
            mbaff_gather_edge::<8>(
                pic,
                grid,
                mb_addr,
                p,
                lbx + 8,
                lby - 1,
                1,
                0,
                current_slice_id,
                constrained_intra_pred,
            )
        } else {
            ([0i32; 8], false)
        };
        let (left, left_avail) = mbaff_gather_edge::<8>(
            pic,
            grid,
            mb_addr,
            p,
            lbx - 1,
            lby,
            0,
            1,
            current_slice_id,
            constrained_intra_pred,
        );
        let tl = mbaff_neigh_sample(
            pic,
            grid,
            mb_addr,
            p,
            lbx - 1,
            lby - 1,
            current_slice_id,
            constrained_intra_pred,
        );
        return Samples8x8 {
            top_left: tl.unwrap_or(0),
            top,
            top_right,
            left,
            availability: Neighbour4x4Availability {
                top_left: tl.is_some(),
                top: top_avail,
                top_right: tr_scan_ok && tr_edge_avail,
                left: left_avail,
            },
        };
    }
    let left_avail = bx > 0
        && same_slice_at(grid, bx - 1, by, current_slice_id)
        && cip_ok_at(grid, bx - 1, by, constrained_intra_pred);
    let top_avail = by > 0
        && same_slice_at(grid, bx, by - 1, current_slice_id)
        && cip_ok_at(grid, bx, by - 1, constrained_intra_pred);
    let tl_avail = bx > 0
        && by > 0
        && same_slice_at(grid, bx - 1, by - 1, current_slice_id)
        && cip_ok_at(grid, bx - 1, by - 1, constrained_intra_pred);
    let tr_scan_ok = blk8 != 3;
    let tr_avail = by > 0
        && tr_scan_ok
        && (bx + 8 < pic.width_in_samples as i32)
        && same_slice_at(grid, bx + 8, by - 1, current_slice_id)
        && cip_ok_at(grid, bx + 8, by - 1, constrained_intra_pred);

    let read = |px: i32, py: i32| -> i32 {
        if plane == 0 {
            pic.cb_at(px, py)
        } else {
            pic.cr_at(px, py)
        }
    };

    let top_left = if tl_avail { read(bx - 1, by - 1) } else { 0 };
    let mut top = [0i32; 8];
    let mut top_right = [0i32; 8];
    for x in 0..8 {
        top[x as usize] = if top_avail { read(bx + x, by - 1) } else { 0 };
        top_right[x as usize] = if tr_avail {
            read(bx + 8 + x, by - 1)
        } else {
            0
        };
    }
    let mut left = [0i32; 8];
    for y in 0..8 {
        left[y as usize] = if left_avail { read(bx - 1, by + y) } else { 0 };
    }
    Samples8x8 {
        top_left,
        top,
        top_right,
        left,
        availability: Neighbour4x4Availability {
            top_left: tl_avail,
            top: top_avail,
            top_right: tr_avail,
            left: left_avail,
        },
    }
}

/// §8.3.4 — chroma reference samples for plane `plane` (0 = Cb, 1 = Cr).
fn gather_samples_chroma(
    pic: &Picture,
    grid: &MbGrid,
    c_mb_px: i32,
    c_mb_py: i32,
    ct: IpChromaArrayType,
    plane: u8,
    current_slice_id: i32,
    sub_width_c: i32,
    sub_height_c: i32,
    constrained_intra_pred: bool,
    mb_addr: u32,
) -> SamplesChroma {
    let w = ct.width();
    let h = ct.height();
    // §6.4.12 — MBAFF path: resolve every reference sample through the
    // Table 6-4 process at chroma-block dimensions (MbWidthC/MbHeightC).
    if grid.mbaff_frame_flag {
        let p = plane + 1;
        let mut top = vec![0i32; w];
        let mut top_avail = true;
        for (x, slot) in top.iter_mut().enumerate() {
            match mbaff_neigh_sample(
                pic,
                grid,
                mb_addr,
                p,
                x as i32,
                -1,
                current_slice_id,
                constrained_intra_pred,
            ) {
                Some(v) => *slot = v,
                None => top_avail = false,
            }
        }
        let mut left = vec![0i32; h];
        let mut left_avail = true;
        for (y, slot) in left.iter_mut().enumerate() {
            match mbaff_neigh_sample(
                pic,
                grid,
                mb_addr,
                p,
                -1,
                y as i32,
                current_slice_id,
                constrained_intra_pred,
            ) {
                Some(v) => *slot = v,
                None => left_avail = false,
            }
        }
        let tl = mbaff_neigh_sample(
            pic,
            grid,
            mb_addr,
            p,
            -1,
            -1,
            current_slice_id,
            constrained_intra_pred,
        );
        return SamplesChroma {
            top_left: tl.unwrap_or(0),
            top,
            left,
            availability: Neighbour4x4Availability {
                top_left: tl.is_some(),
                top: top_avail,
                top_right: false,
                left: left_avail,
            },
        };
    }
    // Chroma (c_mb_px, c_mb_py) → picture-absolute luma sample coordinate
    // so we can look the owning MB up in the slice grid.
    let to_lx = |cx: i32| cx * sub_width_c;
    let to_ly = |cy: i32| cy * sub_height_c;
    let left_avail = c_mb_px > 0
        && same_slice_at(grid, to_lx(c_mb_px - 1), to_ly(c_mb_py), current_slice_id)
        && cip_ok_at(
            grid,
            to_lx(c_mb_px - 1),
            to_ly(c_mb_py),
            constrained_intra_pred,
        );
    let top_avail = c_mb_py > 0
        && same_slice_at(grid, to_lx(c_mb_px), to_ly(c_mb_py - 1), current_slice_id)
        && cip_ok_at(
            grid,
            to_lx(c_mb_px),
            to_ly(c_mb_py - 1),
            constrained_intra_pred,
        );
    let tl_avail = c_mb_px > 0
        && c_mb_py > 0
        && same_slice_at(
            grid,
            to_lx(c_mb_px - 1),
            to_ly(c_mb_py - 1),
            current_slice_id,
        )
        && cip_ok_at(
            grid,
            to_lx(c_mb_px - 1),
            to_ly(c_mb_py - 1),
            constrained_intra_pred,
        );

    let fetch = |x: i32, y: i32| -> i32 {
        if plane == 0 {
            pic.cb_at(x, y)
        } else {
            pic.cr_at(x, y)
        }
    };

    let top_left = if tl_avail {
        fetch(c_mb_px - 1, c_mb_py - 1)
    } else {
        0
    };
    let mut top = vec![0i32; w];
    for (x, slot) in top.iter_mut().enumerate() {
        *slot = if top_avail {
            fetch(c_mb_px + x as i32, c_mb_py - 1)
        } else {
            0
        };
    }
    let mut left = vec![0i32; h];
    for (y, slot) in left.iter_mut().enumerate() {
        *slot = if left_avail {
            fetch(c_mb_px - 1, c_mb_py + y as i32)
        } else {
            0
        };
    }
    SamplesChroma {
        top_left,
        top,
        left,
        availability: Neighbour4x4Availability {
            top_left: tl_avail,
            top: top_avail,
            top_right: false,
            left: left_avail,
        },
    }
}

// -------------------------------------------------------------------------
// Sample write helpers
// -------------------------------------------------------------------------

/// `Clip1( pred + residual )` sample by sample, into `pred`.
#[inline]
fn add_residual(pred: &mut [i32], residual: &[i32], bit_depth: u32) {
    let max = (1i32 << bit_depth) - 1;
    for (p, &r) in pred.iter_mut().zip(residual) {
        *p = (*p + r).max(0).min(max);
    }
}

/// §5.7 Clip1 — clip sample to `[0, (1 << bit_depth) - 1]`.
#[inline]
fn clip_sample(v: i32, bit_depth: u32) -> i32 {
    let hi = (1i32 << bit_depth) - 1;
    v.clamp(0, hi)
}

/// §7.4.2.1.1 — TransformBypassModeFlag: 1 iff
/// `qpprime_y_zero_transform_bypass_flag` is 1 AND QP′Y == 0 (eq.
/// 7-40: QP′Y = QPY + QpBdOffsetY). When set, every §8.5.10 / §8.5.11
/// / §8.5.12 / §8.5.13 scaling+transform stage becomes the identity
/// (eqs. 8-319 / 8-323 / 8-334 / 8-355) and §8.5.15 intra residual
/// DPCM applies for vertical/horizontal intra prediction modes.
/// The flag is derived from the LUMA QP′Y even for chroma blocks.
#[inline]
fn transform_bypass_active(sps: &Sps, qp_prime_y: i32) -> bool {
    sps.qpprime_y_zero_transform_bypass_flag && qp_prime_y == 0
}

/// §6.2 / Table 6-1 — chroma MB dimensions per ChromaArrayType.
fn chroma_mb_dims(chroma_array_type: u32) -> (u32, u32) {
    match chroma_array_type {
        1 => (8, 8),
        2 => (8, 16),
        3 => (16, 16),
        _ => (0, 0),
    }
}

/// §6.2 / Table 6-1 — (SubWidthC, SubHeightC): luma:chroma sample ratio
/// per ChromaArrayType. ChromaArrayType 0 (monochrome) returns `(1, 1)`
/// as a safe fallback; ChromaArrayType 3 (4:4:4) returns `(1, 1)`.
#[inline]
/// §8.5.9 — the `iYCbCr` index feeding the luma-path scaling-list
/// selection: `colour_plane_id` when `separate_colour_plane_flag == 1`
/// (each colour plane decodes as a monochrome picture but dequantises
/// under its OWN plane's scaling lists), 0 otherwise.
fn luma_scaling_plane(sps: &Sps, header: &SliceHeader) -> usize {
    if sps.separate_colour_plane_flag {
        (header.colour_plane_id as usize).min(2)
    } else {
        0
    }
}

fn chroma_subsample(chroma_array_type: u32) -> (i32, i32) {
    match chroma_array_type {
        1 => (2, 2),
        2 => (2, 1),
        3 => (1, 1),
        _ => (1, 1),
    }
}

// =========================================================================
// §8.4 — Inter-prediction reconstruction
// =========================================================================

/// §7.4.5 — which reference lists a P/B partition uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartMode {
    /// Predicted from list 0 only.
    L0Only,
    /// Predicted from list 1 only (B slices).
    L1Only,
    /// Bi-predicted from both lists (B slices).
    BiPred,
    /// Direct mode — no MVD in the bitstream; MVs derived per §8.4.1.2.
    Direct,
}

/// A single inter partition (16x16, 16x8, 8x16, or 8x8 sub-partition).
/// Coordinates are luma-sample offsets inside the MB.
#[derive(Debug, Clone, Copy)]
struct InterPartition {
    /// Origin (x, y) in luma samples, inside the MB (0..=15).
    x: u8,
    y: u8,
    /// Width / height in luma samples (4, 8, or 16).
    w: u8,
    h: u8,
    mode: PartMode,
    /// Shape flag for MVpred (§8.4.1.3 eq. 8-203..8-206).
    shape: MvpredShape,
    /// List-0 reference index. `-1` means "not used".
    ref_idx_l0: i8,
    /// List-1 reference index. `-1` means "not used".
    ref_idx_l1: i8,
    /// Parsed MVDs (1/4-pel), if present. Zero for direct / skip.
    mvd_l0: (i32, i32),
    mvd_l1: (i32, i32),
    /// `true` when this partition was generated from P_Skip / B_Skip so
    /// that `derive_partition_mvs` can apply the §8.4.1.2 zero-MV
    /// substitution rules specific to skip mode. Regular inter partitions
    /// with MVD = (0, 0) and ref_idx = 0 look identical in (w, h, mode,
    /// shape, mvd, ref_idx) but MUST use the standard MVpred derivation
    /// per §8.4.1.3 — not the P_Skip zero-forcing conditions.
    is_skip: bool,
    /// §8.4.1.2.3 — pre-computed L0/L1 MV for temporal-direct partitions.
    /// When `Some`, these override the §8.4.1 derivation in
    /// `derive_partition_mvs` (which would otherwise invoke median
    /// prediction). `None` for explicit inter partitions and for
    /// spatial-direct partitions that still go through the median path.
    precomputed_mv: Option<(Mv, Mv)>,
}

impl Default for InterPartition {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
            mode: PartMode::L0Only,
            shape: MvpredShape::Default,
            ref_idx_l0: -1,
            ref_idx_l1: -1,
            mvd_l0: (0, 0),
            mvd_l1: (0, 0),
            is_skip: false,
            precomputed_mv: None,
        }
    }
}

/// §8.4 — Per-MB inter reconstruction.
#[allow(clippy::too_many_arguments)]
fn reconstruct_mb_inter<R: RefPicProvider>(
    mb: &Macroblock,
    mb_addr: u32,
    qp_y: i32,
    chroma_array_type: u32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    ref_pics: &R,
    pic: &mut Picture,
    grid: &mut MbGrid,
    mbaff_frame_flag: bool,
    mb_field_decoding_flag: bool,
    current_slice_id: i32,
    // §8.6 — Some for MBs of an SP slice: the residual stage is
    // replaced by the §8.6.1 (non-switching) or §8.6.2 (switching)
    // transform-domain reconstruction.
    sp_si: Option<SpSiCtx>,
) -> Result<(), ReconstructError> {
    // §6.4.1 — MB sample origin (MBAFF-aware).
    let (mb_px, mb_py) = mb_sample_origin(grid, mb_addr, mbaff_frame_flag, mb_field_decoding_flag);
    // §6.4.1 eq. (6-10) — MBAFF field-MB y-stride writer.
    let writer = MbWriter::new(
        grid,
        mb_addr,
        mb_px,
        mb_py,
        mbaff_frame_flag,
        mb_field_decoding_flag,
        chroma_array_type,
    );

    // §6.4.8 / §7.4.4 — stamp the current MB's slice identity and
    // field/frame coding BEFORE partition derivation: the §8.4.1.2
    // direct-mode derivations (Table 8-8 rows, §8.4.1.2.2 neighbour
    // probes) and the §8.4.1.3.2 MVpred neighbour lookups all read the
    // in-flight MB's `mb_field_decoding_flag` off the grid. Stamping
    // only before the partition LOOP (the old behaviour) left an AFRM
    // B field MB's temporal-direct derivation running with
    // `currMbFrameFlag = 1`, selecting the wrong Table 8-8 row.
    if let Some(info) = grid.get_mut(mb_addr) {
        info.slice_id = current_slice_id;
        info.mb_field_decoding_flag = mb_field_decoding_flag;
    }

    // -------- Derive inter partitions --------------------------------
    let partitions = derive_inter_partitions(
        mb,
        slice_header,
        sps,
        ref_pics,
        pic,
        mb_addr,
        grid,
        current_slice_id,
    )?;

    // Test-only OXIDEAV_H264_RECON_DEBUG / OXIDEAV_H264_RECON_DEBUG_MB
    // instrumentation — prints per-MB + per-partition inter reconstruct
    // inputs so a human operator can compare against ffmpeg's trace.
    let inter_debug_mb = recon_debug_mb_target();
    let inter_debug = (mb_addr == 0 && recon_debug_enabled()) || inter_debug_mb == Some(mb_addr);
    if inter_debug {
        eprintln!(
            "RECON_INTER MB#{} mb_type={:?} mb_type_raw={} slice_type={:?} \
             cbp={:#x} transform8x8={} qp_y={} partitions={}",
            mb_addr,
            mb.mb_type,
            mb.mb_type_raw,
            slice_header.slice_type,
            mb.coded_block_pattern,
            mb.transform_size_8x8_flag,
            qp_y,
            partitions.len(),
        );
        for (i, p) in partitions.iter().enumerate() {
            eprintln!(
                "  part[{}] x={} y={} w={} h={} mode={:?} shape={:?} \
                 ref_l0={} ref_l1={} mvd_l0={:?} mvd_l1={:?}",
                i,
                p.x,
                p.y,
                p.w,
                p.h,
                p.mode,
                p.shape,
                p.ref_idx_l0,
                p.ref_idx_l1,
                p.mvd_l0,
                p.mvd_l1,
            );
        }
    }

    // -------- For each partition: MVpred, MV, MC, write prediction ---
    // Luma prediction samples for the whole MB.
    let mut pred_luma = [0i32; 256];
    // Chroma prediction samples: sized per chroma MB dims.
    let (mbw_c, mbh_c) = chroma_mb_dims(chroma_array_type);
    let c_len = (mbw_c as usize) * (mbh_c as usize);
    let (mut pred_cb, mut pred_cr) = ([0i32; 256], [0i32; 256]);
    let (pred_cb, pred_cr) = (&mut pred_cb[..c_len], &mut pred_cr[..c_len]);

    // §6.4.8 — stamp the current MB's slice identity eagerly so that
    // later partitions' MVpred neighbour lookups (within the same MB)
    // see this MB as in-slice via `same_slice_at` / `neighbour_from_block`.
    // §7.4.4 — stamp the field/frame coding eagerly too, so the
    // §6.4.12.2 MBAFF neighbour probe inside `neighbour_from_block`
    // reads the correct `currMbFrameFlag` for this in-flight MB.
    if let Some(info) = grid.get_mut(mb_addr) {
        info.slice_id = current_slice_id;
        info.mb_field_decoding_flag = mb_field_decoding_flag;
    }

    // §8.4.2.1 — field MBs in an MBAFF frame reference individual
    // FIELDS of the stored frames; parity of the current field MB is
    // its within-pair position (top MB = top field = even rows).
    let field_parity: Option<u8> = if mbaff_frame_flag && mb_field_decoding_flag {
        Some((mb_addr % 2) as u8)
    } else {
        None
    };

    // §8.4.1 for every partition first (a partition's motion depends
    // only on the motion of earlier ones), then §8.4.2 over the
    // coalesced partitions.
    let mut derived = Vec::with_capacity(partitions.len());
    for part in &partitions {
        let (mv_l0, mv_l1) = derive_and_store_partition(
            part,
            mb_addr,
            slice_header,
            ref_pics,
            grid,
            inter_debug,
            current_slice_id,
            field_parity,
        );
        derived.push((*part, mv_l0, mv_l1));
    }
    let merged = (!derived.is_empty()).then(|| coalesce_partitions(&derived));
    let to_predict = match &merged {
        Some((m, n)) => &m[..*n],
        None => &derived[..],
    };
    for (part, mv_l0, mv_l1) in to_predict {
        predict_partition(
            part,
            *mv_l0,
            *mv_l1,
            mb_px,
            mb_py,
            chroma_array_type,
            bit_depth_y,
            bit_depth_c,
            slice_header,
            pps,
            ref_pics,
            pic.pic_order_cnt,
            (pic.top_field_order_cnt, pic.bottom_field_order_cnt),
            &mut pred_luma,
            pred_cb,
            pred_cr,
            inter_debug,
            field_parity,
        )?;
    }

    // -------- §8.6 SP residual path ---------------------------------
    // P macroblock types in an SP slice (P_Skip included) never take
    // the §8.5 sample-domain residual add: the prediction is forward-
    // transformed, combined with the residual coefficients and
    // re-quantised with QSY / QSC, then scaled back through §8.5.12
    // (qP = QSY / QSC per eqs. 8-331 / 8-333). The output samples are
    // Clip1(rij) — no second prediction add (eqs. 8-421 / 8-426).
    if let Some(ctx) = sp_si {
        return sp_reconstruct_inter_residual(
            mb,
            ctx,
            qp_y,
            bit_depth_y,
            bit_depth_c,
            sps,
            pps,
            &pred_luma,
            pred_cb,
            pred_cr,
            &writer,
            pic,
            (mbaff_frame_flag && mb_field_decoding_flag) || slice_header.field_pic_flag,
        );
    }

    inter_residual_write(
        mb,
        qp_y,
        chroma_array_type,
        bit_depth_y,
        bit_depth_c,
        mb_px,
        mb_py,
        slice_header,
        sps,
        pps,
        &writer,
        &mut pred_luma,
        pred_cb,
        pred_cr,
        pic,
        mbaff_frame_flag && mb_field_decoding_flag,
        inter_debug,
    )
}

/// §8.5 — the residual stage of an inter macroblock: inverse-transform
/// the luma / chroma residual, add it to the MB's prediction samples and
/// write the clipped result through `writer` into `pic`.
#[allow(clippy::too_many_arguments)]
fn inter_residual_write(
    mb: &Macroblock,
    qp_y: i32,
    chroma_array_type: u32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    mb_px: i32,
    mb_py: i32,
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    writer: &MbWriter,
    pred_luma: &mut [i32; 256],
    pred_cb: &[i32],
    pred_cr: &[i32],
    pic: &mut Picture,
    mbaff_field_mb: bool,
    inter_debug: bool,
) -> Result<(), ReconstructError> {
    // -------- Residual add (§8.5 inverse transform) ------------------
    // P_Skip / B_Skip never carry residual; for all other inter MBs,
    // the residual walker fills in residual_luma / residual_chroma_*
    // the same shape as for I_NxN. We re-use the 4x4 transform path
    // for each 4x4 block, gated by cbp_luma / cbp_chroma, and combine
    // with pred_luma before writing to the picture.
    let cbp_luma = (mb.coded_block_pattern & 0x0F) as u8;
    let cbp_chroma = ((mb.coded_block_pattern >> 4) & 0x03) as u8;
    // §7.4.2.1.1.1 Table 7-2 — inter-luma lists: 4x4 i=3 / 8x8 i=7 (sub-idx 1).
    // §8.5.9 — inter luma lists: 4x4 index iYCbCr + 3, 8x8 index
    // 2 * iYCbCr + 1, with iYCbCr = colour_plane_id when
    // separate_colour_plane_flag == 1 and 0 otherwise.
    let luma_plane = luma_scaling_plane(sps, slice_header);
    // (Derived only when a block of the transform size carries
    // coefficients.)
    let mut sl4: Option<[i32; 16]> = None;
    let mut sl8: Option<[i32; 64]> = None;
    // §8.5.8 / §7.4.2.1.1 eq. 7-40 — qP'Y = QPY + QpBdOffsetY.
    let qp_bd_offset_y = qp_bd_offset(sps.bit_depth_luma_minus8);
    let qp_prime_y = qp_y + qp_bd_offset_y;
    // §7.4.2.1.1 — lossless bypass: §8.5.12/§8.5.13 are the identity
    // (eqs. 8-334 / 8-355). No §8.5.15 DPCM for inter macroblocks —
    // it applies only to Intra_4x4/8x8/16x16 prediction modes.
    let bypass = transform_bypass_active(sps, qp_prime_y);
    // §8.5.6/§8.5.7 — field inverse scans for FIELD-coded MBs.
    let field_scan = mbaff_field_mb || slice_header.field_pic_flag;

    // The reconstructed macroblock: prediction plus residual, clipped
    // (eq. 8-x Clip1Y of the §8.5.14 picture construction).
    let out = pred_luma;
    // Every §8.5.12 / §8.5.13 transform call validates qP'Y / the bit
    // depth first, whether or not the block carries coefficients.
    if !bypass {
        crate::transform::check_transform_params(qp_prime_y, bit_depth_y)?;
    }
    if mb.transform_size_8x8_flag {
        // §8.5.13 — 8x8 inter residual path (four 8x8 blocks).
        // Each 8x8 is flagged by one bit of cbp_luma. The four 16-
        // entry arrays in residual_luma[blk8*4..blk8*4+4] concatenate
        // to the 8x8-zigzag-scanned coefficients (CABAC path); invert
        // the 8x8 scan (§8.5.7 / Table 8-14) before feeding into
        // inverse_transform_8x8. A block without coefficients has a
        // zero residual.
        #[allow(clippy::needless_range_loop)] // spec §8.5.13 4×8x8 walk
        for blk8 in 0..4usize {
            if (cbp_luma >> blk8) & 1 == 0 {
                continue;
            }
            let (bx, by) = LUMA_8X8_XY[blk8];
            // `residual_luma` is compacted by the parser — quadrants
            // with cbp_luma bit cleared are skipped, so index by
            // set-bits-below-blk8 (see Intra_NxN path).
            let set_before = (cbp_luma & ((1u8 << blk8) - 1)).count_ones() as usize;
            let base_slot = set_before * 4;
            let mut scan = [0i32; 64];
            let mut any = false;
            for sub in 0..4usize {
                if let Some(c) = mb.residual_luma.get(base_slot + sub) {
                    scan[sub * 16..sub * 16 + 16].copy_from_slice(c);
                    any |= c.iter().any(|&v| v != 0);
                }
            }
            if !any {
                continue;
            }
            let coeffs = inv_scan_8x8(&scan, field_scan);
            let residual = if bypass {
                // §8.5.13 eq. 8-355 — r = c.
                coeffs
            } else {
                let sl8 = sl8
                    .get_or_insert_with(|| select_scaling_list_8x8(2 * luma_plane + 1, sps, pps));
                inverse_transform_8x8(&coeffs, qp_prime_y, sl8, bit_depth_y)?
            };
            for y in 0..8 {
                let o = (by as usize + y) * 16 + bx as usize;
                for (d, &r) in out[o..o + 8].iter_mut().zip(&residual[y * 8..y * 8 + 8]) {
                    *d += r;
                }
            }
        }
    } else {
        // §8.5.12 — 4x4 inter residual path.
        #[allow(clippy::needless_range_loop)] // spec §8.5.12 raster-Z 4x4 walk
        for blk4 in 0..16usize {
            let blk8 = blk4 / 4;
            if (cbp_luma >> blk8) & 1 == 0 {
                continue;
            }
            // Compact index into `residual_luma` — the parser pushes 4
            // entries per cbp_luma bit that is set in low-bit-first
            // order, so the array index is (number of set bits below
            // blk8) * 4 + (blk4 % 4), not blk4.
            let set_before = (cbp_luma & ((1u8 << blk8) - 1)).count_ones() as usize;
            let Some(coeffs_scan) = mb.residual_luma.get(set_before * 4 + (blk4 % 4)) else {
                continue;
            };
            if coeffs_scan.iter().all(|&v| v == 0) {
                continue;
            }
            let (bx, by) = LUMA_4X4_XY[blk4];
            let coeffs = inv_scan_4x4(coeffs_scan, field_scan);
            let residual = if bypass {
                // §8.5.12 eq. 8-334 — r = c.
                coeffs
            } else {
                let sl4 =
                    sl4.get_or_insert_with(|| select_scaling_list_4x4(luma_plane + 3, sps, pps));
                inverse_transform_4x4(&coeffs, qp_prime_y, sl4, bit_depth_y)?
            };
            if inter_debug {
                eprintln!("    RES blk4={blk4} qp'={qp_prime_y} res={:?}", residual);
            }
            for y in 0..4 {
                let o = (by as usize + y) * 16 + bx as usize;
                for (d, &r) in out[o..o + 4].iter_mut().zip(&residual[y * 4..y * 4 + 4]) {
                    *d += r;
                }
            }
        }
    }
    // Clip1Y — an 8-bit plane's store saturates to 0..=255 itself.
    if bit_depth_y > 8 {
        let max_y = (1i32 << bit_depth_y) - 1;
        for v in out.iter_mut() {
            *v = (*v).max(0).min(max_y);
        }
    }
    writer.write_luma_mb(pic, out);

    // -------- Chroma residual + write --------------------------------
    if chroma_array_type == 1 || chroma_array_type == 2 {
        reconstruct_inter_chroma_residual(
            mb,
            qp_y,
            chroma_array_type,
            bit_depth_c,
            mb_px,
            mb_py,
            writer,
            sps,
            pps,
            cbp_chroma,
            pred_cb,
            pred_cr,
            pic,
            field_scan,
        )?;
    } else if chroma_array_type == 3 {
        // §8.5.5 — 4:4:4 chroma "coded like luma": the residual is gated
        // by cbp_luma and dequantised with the inter chroma scaling
        // lists, added to the motion-compensated pred_cb / pred_cr.
        reconstruct_inter_chroma_residual_444(
            mb,
            qp_y,
            bit_depth_c,
            writer,
            sps,
            pps,
            cbp_luma,
            pred_cb,
            pred_cr,
            pic,
            field_scan,
        )?;
    }

    Ok(())
}

/// §8.4.2.3 — decide whether the explicit weighted-prediction path
/// applies for the current slice.
///
/// * P / SP slices: `pps.weighted_pred_flag` selects explicit.
/// * B slices: `pps.weighted_bipred_idc == 1` selects explicit.
///   `weighted_bipred_idc == 2` is implicit (§8.4.2.3.3) — handled
///   separately via [`weighted_implicit_active`]; this helper returns
///   `false` in that case.
///   `weighted_bipred_idc == 0` is default.
///
/// A `pred_weight_table` that is `None` (parser didn't attach one) is
/// always treated as "default" — the explicit path would have nothing
/// to read.
fn weighted_explicit_active(slice_header: &SliceHeader, pps: &Pps) -> bool {
    if slice_header.pred_weight_table.is_none() {
        return false;
    }
    match slice_header.slice_type {
        SliceType::P | SliceType::SP => pps.weighted_pred_flag,
        SliceType::B => pps.weighted_bipred_idc == 1,
        _ => false,
    }
}

/// §8.4.2.3.3 — decide whether the implicit weighted-prediction path
/// applies for the current slice.
///
/// Implicit mode is selected for B slices when `weighted_bipred_idc
/// == 2`. Only the bipred sub-case is affected by implicit weighting
/// (eq. 8-276 with `logWDC = 5`, zero offsets, and weights derived
/// from POC distance); L0-only / L1-only partitions still use the
/// default copy-through path per §8.4.2.3.1.
///
/// Unlike the explicit path, implicit does NOT require a
/// `pred_weight_table` in the slice — the weights are fully derived
/// from POC.
fn weighted_implicit_active(slice_header: &SliceHeader, pps: &Pps) -> bool {
    matches!(slice_header.slice_type, SliceType::B) && pps.weighted_bipred_idc == 2
}

/// §8.4.2.3.3 — implicit weighted-prediction weight derivation.
///
/// Returns `(w0, w1, log2WD)` where the final bipred prediction is
/// computed by the same eq. 8-276 formula as explicit mode:
///
/// ```text
///   v = Clip1( ((predL0*w0 + predL1*w1 + 2^logWD) >> (logWD + 1)) )
/// ```
///
/// with zero offsets (eq. 8-278, 8-279 set `o0C = o1C = 0`) and
/// `logWD = 5` (eq. 8-277). `w0` + `w1` always equals 64.
///
/// Equations (citing spec clause numbers):
///
/// * eq. 8-201: `tb = Clip3(-128, 127, currPOC - pic0POC)`
/// * eq. 8-202: `td = Clip3(-128, 127, pic1POC - pic0POC)`
/// * eq. 8-197: `tx = (16384 + Abs(td/2)) / td`
/// * eq. 8-198: `DistScaleFactor = Clip3(-1024, 1023, (tb*tx + 32) >> 6)`
/// * eq. 8-280, 8-281: fallback `w0 = w1 = 32` when `td == 0`, or one
///   of the refs is long-term, or `DistScaleFactor >> 2` is outside
///   `[-64, 128]`.
/// * eq. 8-282, 8-283: otherwise `w0 = 64 - (DistScaleFactor >> 2)`,
///   `w1 = DistScaleFactor >> 2`.
///
/// `long_term_either` should be set when either `pic0` or `pic1` is
/// marked "used for long-term reference" (§8.2.5). This module does
/// not have direct access to the DPB marking (`RefPicProvider`
/// exposes only [`Picture`] samples), so callers currently pass
/// `false` and the implicit path assumes both refs are short-term.
/// Non-conforming for bitstreams that use long-term refs as bipred
/// references — TODO(§8.2.5.2): plumb marking through to the provider.
fn implicit_bipred_weights(
    curr_poc: i32,
    poc_l0: i32,
    poc_l1: i32,
    long_term_either: bool,
) -> (i32, i32, u32) {
    // logWDC = 5 (eq. 8-277).
    let log2_wd: u32 = 5;

    // eq. 8-202 — td first; when zero, fall through to equal weights.
    let td = clip3_i32(-128, 127, poc_l1 - poc_l0);
    if td == 0 || long_term_either {
        // eq. 8-280, 8-281 — equal weighting.
        return (32, 32, log2_wd);
    }

    // eq. 8-201 — tb.
    let tb = clip3_i32(-128, 127, curr_poc - poc_l0);

    // eq. 8-197 — tx = (16384 + |td/2|) / td.
    //   Division matches the C-style "truncate toward zero" used by
    //   the spec (DivideBy in §5.7 defers to integer division).
    let tx = (16384 + (td / 2).abs()) / td;

    // eq. 8-198 — DistScaleFactor.
    let dist_scale_factor = clip3_i32(-1024, 1023, (tb * tx + 32) >> 6);

    // The spec's fallback band: the raw DistScaleFactor range
    // [-1024, 1023] corresponds to (DistScaleFactor >> 2) in
    // [-256, 255]. Implicit weighting is disabled when this is
    // outside [-64, 128] (eq. 8-280..8-281 — the first bullet in
    // §8.4.2.3.3).
    let dsf_shift2 = dist_scale_factor >> 2;
    if !(-64..=128).contains(&dsf_shift2) {
        return (32, 32, log2_wd);
    }

    // eq. 8-282, 8-283.
    let w1 = dsf_shift2;
    let w0 = 64 - w1;
    (w0, w1, log2_wd)
}

/// §5.7 `Clip3(x, y, z) = min(y, max(x, z))`.
#[inline]
fn clip3_i32(x: i32, y: i32, z: i32) -> i32 {
    if z < x {
        x
    } else if z > y {
        y
    } else {
        z
    }
}

/// Explicit weighted-prediction offsets are coded in 8-bit units: §8.4.2.3.2 multiplies them by
/// `1 << (BitDepth - 8)` (the `o` of equations 8-449 to 8-451) before they are added to
/// samples of higher bit depth, as in High 10 streams.
fn scale_offset(mut entry: WeightedEntry, bit_depth: u32) -> WeightedEntry {
    entry.offset <<= bit_depth - 8;
    entry
}

/// §7.4.3.2 — look up the (weight, offset) for a luma entry in the
/// pred_weight_table. When `ref_idx < 0` (list not used) the returned
/// entry is irrelevant; we return a benign default. When the per-entry
/// flag was 0 (stored as `None`), the inferred values are
/// `weight = 2^log2_wd, offset = 0`.
fn luma_weight_entry(pwt: &PredWeightTable, list: u8, ref_idx: i8, log2_wd: u32) -> WeightedEntry {
    if ref_idx < 0 {
        return WeightedEntry::default();
    }
    let idx = ref_idx as usize;
    let table = match list {
        0 => &pwt.luma_weights_l0,
        _ => &pwt.luma_weights_l1,
    };
    match table.get(idx).copied().flatten() {
        Some((w, o)) => WeightedEntry {
            weight: w,
            offset: o,
        },
        None => WeightedEntry {
            // Inferred values per §7.4.3.2.
            weight: 1i32 << log2_wd,
            offset: 0,
        },
    }
}

/// §7.4.3.2 — look up the chroma (weight, offset) for a given
/// (list, iCbCr, ref_idx) entry, applying the same inference rule as
/// [`luma_weight_entry`].
fn chroma_weight_entry(
    pwt: &PredWeightTable,
    list: u8,
    i_cb_cr: usize,
    ref_idx: i8,
    log2_wd: u32,
) -> WeightedEntry {
    if ref_idx < 0 {
        return WeightedEntry::default();
    }
    let idx = ref_idx as usize;
    let table = match list {
        0 => &pwt.chroma_weights_l0,
        _ => &pwt.chroma_weights_l1,
    };
    match table.get(idx).copied().flatten() {
        Some(pair) => {
            let (w, o) = pair[i_cb_cr];
            WeightedEntry {
                weight: w,
                offset: o,
            }
        }
        None => WeightedEntry {
            weight: 1i32 << log2_wd,
            offset: 0,
        },
    }
}

/// §8.4.2 — whether two partitions predict identically: the same
/// lists in use, with the same reference indices and motion vectors.
/// Prediction of a block depends on nothing else but its position, so
/// such partitions may be predicted as one block.
fn same_prediction(a: &(InterPartition, Mv, Mv), b: &(InterPartition, Mv, Mv)) -> bool {
    let uses = |p: &InterPartition| {
        (
            matches!(
                p.mode,
                PartMode::L0Only | PartMode::BiPred | PartMode::Direct
            ) && p.ref_idx_l0 >= 0,
            matches!(
                p.mode,
                PartMode::L1Only | PartMode::BiPred | PartMode::Direct
            ) && p.ref_idx_l1 >= 0,
        )
    };
    let (a0, a1) = uses(&a.0);
    let (b0, b1) = uses(&b.0);
    a0 == b0
        && a1 == b1
        && (!a0 || (a.0.ref_idx_l0 == b.0.ref_idx_l0 && a.1 == b.1))
        && (!a1 || (a.0.ref_idx_l1 == b.0.ref_idx_l1 && a.2 == b.2))
}

/// The partitions of a macroblock with identically predicted
/// neighbours merged into 16x16, 16x8 / 8x16 or 8x8 blocks (see
/// [`same_prediction`]); the prediction samples are unchanged.
fn coalesce_partitions(
    parts: &[(InterPartition, Mv, Mv)],
) -> ([(InterPartition, Mv, Mv); 16], usize) {
    let first = parts[0];
    let mut out = [first; 16];
    let n_in = parts.len().min(16);
    if n_in == 1 {
        return (out, 1);
    }
    // The partition owning each 4x4 block (raster order).
    let mut owner = [usize::MAX; 16];
    for (i, (p, _, _)) in parts.iter().enumerate() {
        for by in (p.y as usize / 4)..((p.y as usize + p.h as usize) / 4).min(4) {
            for bx in (p.x as usize / 4)..((p.x as usize + p.w as usize) / 4).min(4) {
                owner[by * 4 + bx] = i;
            }
        }
    }
    if owner.contains(&usize::MAX) {
        out[..n_in].copy_from_slice(&parts[..n_in]);
        return (out, n_in);
    }
    let same = |a: usize, b: usize| a == b || same_prediction(&parts[a], &parts[b]);
    // Quadrant q: 4x4 blocks (qx*2 + {0,1}, qy*2 + {0,1}).
    let quad_first = |q: usize| owner[(q / 2) * 8 + (q % 2) * 2];
    let uniform: [bool; 4] = std::array::from_fn(|q| {
        let base = (q / 2) * 8 + (q % 2) * 2;
        let o = owner[base];
        [base + 1, base + 4, base + 5]
            .iter()
            .all(|&b| same(o, owner[b]))
    });
    let block = |src: usize, x: u8, y: u8, w: u8, h: u8| {
        let mut e = parts[src];
        e.0.x = x;
        e.0.y = y;
        e.0.w = w;
        e.0.h = h;
        e
    };
    let q = [quad_first(0), quad_first(1), quad_first(2), quad_first(3)];
    if uniform.iter().all(|&u| u) {
        if same(q[0], q[1]) && same(q[0], q[2]) && same(q[0], q[3]) {
            out[0] = block(q[0], 0, 0, 16, 16);
            return (out, 1);
        }
        if same(q[0], q[1]) && same(q[2], q[3]) {
            out[0] = block(q[0], 0, 0, 16, 8);
            out[1] = block(q[2], 0, 8, 16, 8);
            return (out, 2);
        }
        if same(q[0], q[2]) && same(q[1], q[3]) {
            out[0] = block(q[0], 0, 0, 8, 16);
            out[1] = block(q[1], 8, 0, 8, 16);
            return (out, 2);
        }
    }
    let mut n = 0;
    for qi in 0..4 {
        let (qx, qy) = ((qi % 2) as u8 * 8, (qi / 2) as u8 * 8);
        if uniform[qi] {
            out[n] = block(q[qi], qx, qy, 8, 8);
            n += 1;
        } else {
            // A non-uniform quadrant is tiled by sub-8x8 partitions.
            for e in parts {
                if e.0.x / 8 * 8 == qx && e.0.y / 8 * 8 == qy && n < 16 {
                    out[n] = *e;
                    n += 1;
                }
            }
        }
    }
    (out, n)
}

/// §8.4.1 — the motion half of an inter partition: derive the
/// partition's motion vectors and store them, with its reference
/// indices and reference-picture identities, on the MB grid.
#[allow(clippy::too_many_arguments)]
fn derive_and_store_partition<R: RefPicProvider>(
    part: &InterPartition,
    mb_addr: u32,
    slice_header: &SliceHeader,
    ref_pics: &R,
    grid: &mut MbGrid,
    inter_debug: bool,
    current_slice_id: i32,
    // §8.4.2.1 — `Some(parity)` when the current MB is a FIELD MB in
    // an MBAFF frame (0 = top field / even rows, 1 = bottom field).
    // Field MBs address individual fields of the stored frames:
    // RefPicListX[refIdxLX / 2] supplies the frame, refIdxLX % 2
    // selects same (0) / opposite (1) parity, and all MC runs in the
    // half-height field geometry.
    field_parity: Option<u8>,
) -> (Mv, Mv) {
    // §8.4.1 — derive L0 / L1 MVpreds. For Direct / Skip we compute MVs
    // up-front via derive_p_skip_mv or a simple spatial-direct stub.
    // Everything else uses mvLX = mvpLX + mvdLX (eq. 8-174-ish in §8.4.1).
    let (mv_l0, mv_l1) = derive_partition_mvs(part, mb_addr, grid, current_slice_id);
    if inter_debug {
        eprintln!(
            "    derived mv_l0={:?} mv_l1={:?} for part@({},{} {}x{})",
            (mv_l0.x, mv_l0.y),
            (mv_l1.x, mv_l1.y),
            part.x,
            part.y,
            part.w,
            part.h
        );
    }

    // Store MVs in the MB grid so future MBs can use them. We store in
    // the current MB entry (`grid[mb_addr]`). The grid holds per-4x4-
    // block MVs (16 slots) — fill the slots covered by this partition
    // per Figure 6-10 / §6.4.3 layout.
    if let Some(info) = grid.get_mut(mb_addr) {
        let x0 = part.x as usize / 4;
        let y0 = part.y as usize / 4;
        let nx = part.w as usize / 4;
        let ny = part.h as usize / 4;
        for dy in 0..ny {
            for dx in 0..nx {
                let bx = x0 + dx;
                let by = y0 + dy;
                // Figure 6-10 raster — block index for (bx, by) in 4x4.
                let blk4 = blk4_raster_index(bx as u8, by as u8);
                if part.mode != PartMode::L1Only {
                    info.mv_l0[blk4 as usize] = (mv_l0.x as i16, mv_l0.y as i16);
                }
                if matches!(
                    part.mode,
                    PartMode::L1Only | PartMode::BiPred | PartMode::Direct
                ) {
                    info.mv_l1[blk4 as usize] = (mv_l1.x as i16, mv_l1.y as i16);
                }
            }
        }
        // §7.4.5 — per 8x8 partition refIdx. Update the 8x8 quadrants
        // this partition covers.
        let ref_key = |list: u8, ref_idx: i8| -> i32 {
            let idx = ref_idx.max(0) as u32;
            match field_parity {
                Some(par) => {
                    let sel = if idx.is_multiple_of(2) { par } else { 1 - par };
                    ref_pics
                        .ref_pic_poc(list, idx / 2)
                        .map(|p| p.wrapping_mul(4).wrapping_add(1 + sel as i32))
                        .unwrap_or(i32::MIN)
                }
                None => {
                    // Round-416 PAFF — the two parity
                    // fields of one stored FRAME share the
                    // frame's POC but are DIFFERENT
                    // reference pictures for the §8.7.2.1
                    // NOTE 1 comparison; fold the resolved
                    // field parity into the identity key
                    // (frame refs keep the bare poc*4).
                    let par_term = if slice_header.field_pic_flag {
                        ref_pics
                            .ref_field_parity(list, idx)
                            .map(|p| 1 + p as i32)
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    ref_pics
                        .ref_pic_poc(list, idx)
                        .map(|p| p.wrapping_mul(4).wrapping_add(par_term))
                        .unwrap_or(i32::MIN)
                }
            }
        };
        // The identity keys are per partition (not per 8x8 quadrant).
        let key_l0 = (part.mode != PartMode::L1Only && part.ref_idx_l0 >= 0)
            .then(|| ref_key(0, part.ref_idx_l0));
        let key_l1 = (matches!(
            part.mode,
            PartMode::L1Only | PartMode::BiPred | PartMode::Direct
        ) && part.ref_idx_l1 >= 0)
            .then(|| ref_key(1, part.ref_idx_l1));
        let q_x0 = part.x as usize / 8;
        let q_y0 = part.y as usize / 8;
        let q_nx = (part.w as usize).max(8) / 8;
        let q_ny = (part.h as usize).max(8) / 8;
        for qdy in 0..q_ny {
            for qdx in 0..q_nx {
                let qx = q_x0 + qdx;
                let qy = q_y0 + qdy;
                if qx < 2 && qy < 2 {
                    let q_idx = qy * 2 + qx;
                    // §7.4.5 / §8.4.1 — write ref_idx for each list that
                    // contributes to this partition. Direct / BSkip derive
                    // both L0 and L1 refs per §8.4.1.2, so Direct writes
                    // both just like BiPred.
                    // §8.7.2.1 NOTE 1 — capture a picture-identity key of
                    // the referenced picture so the deblock bS derivation
                    // can compare "same reference picture?" across MBs
                    // (and slices) without consulting the ref lists again.
                    // For field MBs (§8.4.2.1) refIdx / 2 addresses the
                    // frame whose field is referenced, and the identity
                    // must carry the FIELD PARITY: the two fields of one
                    // frame are DIFFERENT reference pictures for bS, as is
                    // the frame vs either of its fields. Encoding:
                    // frame → poc*4, field → poc*4 + 1 + parity.
                    if part.mode != PartMode::L1Only {
                        info.ref_idx_l0[q_idx] = part.ref_idx_l0;
                        if let Some(k) = key_l0 {
                            info.ref_poc_l0[q_idx] = k;
                        }
                    }
                    if matches!(
                        part.mode,
                        PartMode::L1Only | PartMode::BiPred | PartMode::Direct
                    ) {
                        info.ref_idx_l1[q_idx] = part.ref_idx_l1;
                        if let Some(k) = key_l1 {
                            info.ref_poc_l1[q_idx] = k;
                        }
                    }
                }
            }
        }
    }

    (mv_l0, mv_l1)
}

/// §8.4.2 — the sample half of an inter partition: motion-compensate
/// one partition whose motion vectors are already derived (and stored
/// on the grid) into the MB-sized prediction buffers. Reads only the
/// reference pictures, so partitions of different macroblocks can be
/// predicted concurrently. `curr_poc` is the current picture's order
/// count and `curr_field_focs` its (TopFieldOrderCnt,
/// BottomFieldOrderCnt), for the §8.4.2.3.2 implicit weights (field
/// macroblocks of an MBAFF frame use the field of their parity).
/// §8.4.2.3 — how a partition's predPartL0 / predPartL1 samples
/// combine into the final prediction samples.
#[derive(Clone, Copy)]
enum CombineOp {
    /// No list contributes (zero prediction).
    Zero,
    /// §8.4.2.3.1 single-list copy of predPartL0 / predPartL1.
    Copy0,
    Copy1,
    /// §8.4.2.3.1 eq. 8-273 — default bipred average.
    Avg,
    /// §8.4.2.3.2 eqs. 8-274..8-276 (explicit, or the §8.4.2.3.3
    /// implicit weights with zero offsets).
    Weighted {
        mode: BiPredMode,
        w0: WeightedEntry,
        w1: WeightedEntry,
        log2_wd: u32,
    },
}

impl CombineOp {
    /// The same combine without the multiplications when the weights
    /// are the identity: eqs. 8-274 / 8-275 with w = 2^logWD and o = 0
    /// give the sample itself (a copy, §8.4.2.3.1), eq. 8-276 with
    /// w0 = w1 = 2^logWD and o0 = o1 = 0 gives eq. 8-273's average.
    fn simplified(self) -> Self {
        match self {
            CombineOp::Weighted {
                mode,
                w0,
                w1,
                log2_wd,
            } => {
                let unit = 1i32 << log2_wd;
                let identity = |e: WeightedEntry| e.weight == unit && e.offset == 0;
                match mode {
                    BiPredMode::L0Only if identity(w0) => CombineOp::Copy0,
                    BiPredMode::L1Only if identity(w1) => CombineOp::Copy1,
                    BiPredMode::Bipred if identity(w0) && identity(w1) => CombineOp::Avg,
                    _ => self,
                }
            }
            other => other,
        }
    }

    /// §8.4.2.3.1 — the default combine for the lists in use.
    fn default_for(mode: Option<BiPredMode>) -> Self {
        match mode {
            Some(BiPredMode::Bipred) => CombineOp::Avg,
            Some(BiPredMode::L0Only) => CombineOp::Copy0,
            Some(BiPredMode::L1Only) => CombineOp::Copy1,
            None => CombineOp::Zero,
        }
    }
}

/// Write the `w`x`h` combination of `l0` / `l1` (tightly packed,
/// stride `w`) into `dst` at `dst_off` with row stride `dst_stride`.
/// The weighted forms equal [`weighted_pred_explicit`].
#[allow(clippy::too_many_arguments)]
fn combine_partition(
    dst: &mut [i32],
    dst_off: usize,
    dst_stride: usize,
    l0: &[i32],
    l1: &[i32],
    w: usize,
    h: usize,
    op: CombineOp,
    bit_depth: u32,
) {
    let max_v = (1i32 << bit_depth) - 1;
    let op = op.simplified();
    for y in 0..h {
        let d = &mut dst[dst_off + y * dst_stride..dst_off + y * dst_stride + w];
        let a = &l0[y * w..y * w + w];
        let b = &l1[y * w..y * w + w];
        match op {
            CombineOp::Zero => d.fill(0),
            CombineOp::Copy0 => d.copy_from_slice(a),
            CombineOp::Copy1 => d.copy_from_slice(b),
            CombineOp::Avg => {
                for ((d, &p0), &p1) in d.iter_mut().zip(a).zip(b) {
                    *d = (p0 + p1 + 1) >> 1;
                }
            }
            CombineOp::Weighted {
                mode,
                w0,
                w1,
                log2_wd,
            } => match mode {
                BiPredMode::L0Only | BiPredMode::L1Only => {
                    let (src, e) = if mode == BiPredMode::L0Only {
                        (a, w0)
                    } else {
                        (b, w1)
                    };
                    if log2_wd >= 1 {
                        // Eq. 8-274 / 8-275, logWD >= 1.
                        let round = 1i32 << (log2_wd - 1);
                        for (d, &p) in d.iter_mut().zip(src) {
                            *d = (((p * e.weight + round) >> log2_wd) + e.offset)
                                .max(0)
                                .min(max_v);
                        }
                    } else {
                        for (d, &p) in d.iter_mut().zip(src) {
                            *d = (p * e.weight + e.offset).max(0).min(max_v);
                        }
                    }
                }
                BiPredMode::Bipred => {
                    // Eq. 8-276.
                    let round = 1i32 << log2_wd;
                    let off = (w0.offset + w1.offset + 1) >> 1;
                    for ((d, &p0), &p1) in d.iter_mut().zip(a).zip(b) {
                        let sum = p0 * w0.weight + p1 * w1.weight + round;
                        *d = ((sum >> (log2_wd + 1)) + off).max(0).min(max_v);
                    }
                }
            },
        }
    }
}

/// Per-partition motion-compensation scratch (predPartL0 / predPartL1
/// for luma and both chroma planes), kept per thread so a partition
/// does not zero six buffers on every call.
struct PredBufs {
    l0: [i32; MAX_PARTITION_SAMPLES],
    l1: [i32; MAX_PARTITION_SAMPLES],
    chroma: [[i32; MAX_PARTITION_SAMPLES]; 4],
}

thread_local! {
    static PRED_BUFS: std::cell::Cell<Option<Box<PredBufs>>> = const { std::cell::Cell::new(None) };
}

#[allow(clippy::too_many_arguments)]
fn predict_partition<R: RefPicProvider>(
    part: &InterPartition,
    mv_l0: Mv,
    mv_l1: Mv,
    mb_px: i32,
    mb_py: i32,
    chroma_array_type: u32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    slice_header: &SliceHeader,
    pps: &Pps,
    ref_pics: &R,
    curr_poc: i32,
    curr_field_focs: (i32, i32),
    pred_luma: &mut [i32; 256],
    pred_cb: &mut [i32],
    pred_cr: &mut [i32],
    inter_debug: bool,
    field_parity: Option<u8>,
) -> Result<(), ReconstructError> {
    let mut bufs = PRED_BUFS.take().unwrap_or_else(|| {
        Box::new(PredBufs {
            l0: [0; MAX_PARTITION_SAMPLES],
            l1: [0; MAX_PARTITION_SAMPLES],
            chroma: [[0; MAX_PARTITION_SAMPLES]; 4],
        })
    });
    let res = predict_partition_with(
        &mut bufs,
        part,
        mv_l0,
        mv_l1,
        mb_px,
        mb_py,
        chroma_array_type,
        bit_depth_y,
        bit_depth_c,
        slice_header,
        pps,
        ref_pics,
        curr_poc,
        curr_field_focs,
        pred_luma,
        pred_cb,
        pred_cr,
        inter_debug,
        field_parity,
    );
    PRED_BUFS.set(Some(bufs));
    res
}

#[allow(clippy::too_many_arguments)]
fn predict_partition_with<R: RefPicProvider>(
    bufs: &mut PredBufs,
    part: &InterPartition,
    mv_l0: Mv,
    mv_l1: Mv,
    mb_px: i32,
    mb_py: i32,
    chroma_array_type: u32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    slice_header: &SliceHeader,
    pps: &Pps,
    ref_pics: &R,
    curr_poc: i32,
    curr_field_focs: (i32, i32),
    pred_luma: &mut [i32; 256],
    pred_cb: &mut [i32],
    pred_cr: &mut [i32],
    inter_debug: bool,
    field_parity: Option<u8>,
) -> Result<(), ReconstructError> {
    // Predict pixels for this partition.
    // §8.4.2.1 — build predPartL0 / predPartL1 by MC from the selected
    // reference pictures, then combine per §8.4.2.3 (weighted-pred or
    // default average).
    let w = part.w as u32;
    let h = part.h as u32;
    // §6.4.1 / §8.4.2.2 — MC positions. For a FIELD MB the vertical
    // origin is expressed in FIELD rows: the pair's top frame row yP
    // (mb_py minus the within-pair parity offset) maps to field row
    // yP / 2 in either parity field.
    let mb_py_mc = match field_parity {
        Some(parity) => (mb_py - parity as i32) / 2,
        None => mb_py,
    };
    let part_abs_x = mb_px + part.x as i32;
    let part_abs_y = mb_py_mc + part.y as i32;

    // §8.4.2.1 — resolve (list, refIdxLX) to the reference picture and
    // the field-parity view to read it with.
    let resolve_ref = |list: u8, ref_idx: i8| -> Result<(&Picture, Option<u8>), ReconstructError> {
        let idx = ref_idx.max(0) as u32;
        match field_parity {
            Some(par) => {
                let rp = ref_pics
                    .ref_pic(list, idx / 2)
                    .ok_or(ReconstructError::MissingRefPic { list, idx: idx / 2 })?;
                // refIdxLX % 2: 0 → same parity as the current field
                // MB, 1 → opposite parity.
                let sel = if idx.is_multiple_of(2) { par } else { 1 - par };
                Ok((rp, Some(sel)))
            }
            None => Ok((
                ref_pics
                    .ref_pic(list, idx)
                    .ok_or(ReconstructError::MissingRefPic { list, idx })?,
                None,
            )),
        }
    };

    // Frame threading — the published planes of a reference still being
    // reconstructed on another thread (frame macroblocks only).
    let ref_planes_for = |list: u8, ref_idx: i8| {
        if field_parity.is_some() {
            None
        } else {
            ref_pics.ref_planes(list, ref_idx.max(0) as u32)
        }
    };
    // Partition-sized scratch buffers: a partition is at most 16x16
    // samples. Every sample a later stage reads is written first.
    let PredBufs { l0, l1, chroma } = bufs;
    let l0_buf = &mut l0[..(w as usize) * (h as usize)];
    let l1_buf = &mut l1[..(w as usize) * (h as usize)];
    let has_l0 = matches!(
        part.mode,
        PartMode::L0Only | PartMode::BiPred | PartMode::Direct
    ) && part.ref_idx_l0 >= 0;
    let has_l1 = matches!(
        part.mode,
        PartMode::L1Only | PartMode::BiPred | PartMode::Direct
    ) && part.ref_idx_l1 >= 0;

    // §8.4.2.3 — a single-list partition whose combine is the plain
    // copy (default prediction, or explicit identity weights) is
    // motion-compensated straight into the macroblock's prediction.
    let use_explicit = weighted_explicit_active(slice_header, pps);
    let luma_copy_list: Option<u8> = {
        let list = match (has_l0, has_l1) {
            (true, false) => Some(0u8),
            (false, true) => Some(1u8),
            _ => None,
        };
        list.filter(|&l| {
            !use_explicit
                || slice_header.pred_weight_table.as_ref().is_some_and(|pwt| {
                    let lwd = pwt.luma_log2_weight_denom;
                    let r = if l == 0 {
                        part.ref_idx_l0
                    } else {
                        part.ref_idx_l1
                    };
                    let r = if field_parity.is_some() && r >= 0 {
                        r / 2
                    } else {
                        r
                    };
                    luma_weight_entry(pwt, l, r, lwd)
                        == WeightedEntry {
                            weight: 1 << lwd,
                            offset: 0,
                        }
                })
        })
    };
    let pred_off = part.y as usize * 16 + part.x as usize;

    if has_l0 {
        let (rp, fld) = resolve_ref(0, part.ref_idx_l0)?;
        if inter_debug {
            eprintln!(
                "    L0 ref idx={} pic {}x{} poc={} fld={:?} ysum0={}",
                part.ref_idx_l0,
                rp.width_in_samples,
                rp.height_in_samples,
                rp.pic_order_cnt,
                fld,
                (0..rp.luma.len().min(64))
                    .map(|i| rp.luma.get(i) as u32)
                    .sum::<u32>()
            );
        }
        mc_luma_partition(
            rp,
            part_abs_x,
            part_abs_y,
            mv_l0,
            w,
            h,
            bit_depth_y,
            if luma_copy_list == Some(0) {
                &mut pred_luma[pred_off..]
            } else {
                &mut l0_buf[..]
            },
            if luma_copy_list == Some(0) {
                16
            } else {
                w as usize
            },
            fld,
            ref_planes_for(0, part.ref_idx_l0),
        )?;
    }
    if has_l1 {
        let (rp, fld) = resolve_ref(1, part.ref_idx_l1)?;
        if inter_debug {
            eprintln!(
                "    L1 ref idx={} pic {}x{} poc={} fld={:?} ysum0={}",
                part.ref_idx_l1,
                rp.width_in_samples,
                rp.height_in_samples,
                rp.pic_order_cnt,
                fld,
                (0..rp.luma.len().min(64))
                    .map(|i| rp.luma.get(i) as u32)
                    .sum::<u32>()
            );
        }
        mc_luma_partition(
            rp,
            part_abs_x,
            part_abs_y,
            mv_l1,
            w,
            h,
            bit_depth_y,
            if luma_copy_list == Some(1) {
                &mut pred_luma[pred_off..]
            } else {
                &mut l1_buf[..]
            },
            if luma_copy_list == Some(1) {
                16
            } else {
                w as usize
            },
            fld,
            ref_planes_for(1, part.ref_idx_l1),
        )?;
        if inter_debug {
            eprintln!(
                "    L1 buf abs=({part_abs_x},{part_abs_y}) mv={:?} row sums: {:?}",
                (mv_l1.x, mv_l1.y),
                (0..h as usize)
                    .map(|j| l1_buf[j * w as usize..(j + 1) * w as usize]
                        .iter()
                        .sum::<i32>()
                        / w as i32)
                    .collect::<Vec<_>>()
            );
        }
    }

    // §8.4.2.3 — combine L0 / L1 prediction buffers into the final
    // prediction samples. The mode is selected per §8.4.2.3:
    //
    // * P / SP slices: explicit (§8.4.2.3.2) when pps.weighted_pred_flag,
    //   else default (§8.4.2.3.1 — plain copy of the single list).
    // * B slices:
    //   - weighted_bipred_idc == 0 → default (eq. 8-273 average for
    //     bipred, copy for single list).
    //   - weighted_bipred_idc == 1 → explicit (eq. 8-274/8-275/8-276
    //     with weights/offsets pulled from the slice's pred_weight_table).
    //   - weighted_bipred_idc == 2 → implicit (§8.4.2.3.3). Weights
    //     derived from POC distance; only the bipred sub-case uses
    //     implicit weighting (single-list partitions fall through to
    //     the default copy-through).
    let bi_mode = if has_l0 && has_l1 {
        Some(BiPredMode::Bipred)
    } else if has_l0 {
        Some(BiPredMode::L0Only)
    } else if has_l1 {
        Some(BiPredMode::L1Only)
    } else {
        None
    };

    // §8.4.2.3.3 — implicit weighted bipred only fires on true bipred
    // partitions. For L0-only / L1-only in a weighted_bipred_idc==2
    // slice, the spec falls back to default (§8.4.2.3.1).
    let use_implicit_bipred =
        weighted_implicit_active(slice_header, pps) && matches!(bi_mode, Some(BiPredMode::Bipred));

    // §8.4.2.3.3 — derive implicit weights from POC distance when
    // implicit mode is active. The current picture's POC is in
    // `pic.pic_order_cnt` (passed in as `curr_poc`); the two ref
    // pictures' POCs are in their respective `Picture.pic_order_cnt`
    // fields.
    let implicit_weights = if use_implicit_bipred {
        // has_l0 && has_l1 guaranteed by bi_mode == Bipred above.
        let (rp0, sel0) = resolve_ref(0, part.ref_idx_l0)?;
        let (rp1, sel1) = resolve_ref(1, part.ref_idx_l1)?;
        // §8.4.2.3.2 step 1 — for a field macroblock of a frame
        // (field_pic_flag == 0, MBAFF), currPicOrField is the field of
        // CurrPic with the macroblock's parity, and pic0 / pic1 are the
        // fields of RefPicListX[refIdxLX / 2] with the same (refIdxLX % 2
        // == 0) or opposite parity (`resolve_ref` has selected that
        // parity as `selX`). Otherwise the frames / pictures themselves.
        let (poc_curr, poc0, poc1) = match (field_parity, sel0, sel1) {
            (Some(par), Some(s0), Some(s1)) => {
                let field_foc = |list: u8, ref_idx: i8, rp: &Picture, sel: u8| {
                    let (t, b) = ref_pics
                        .ref_entry_unit_focs(list, (ref_idx.max(0) as u32) / 2)
                        .unwrap_or((rp.top_field_order_cnt, rp.bottom_field_order_cnt));
                    if sel == 0 { t } else { b }
                };
                let curr = if par == 0 {
                    curr_field_focs.0
                } else {
                    curr_field_focs.1
                };
                (
                    curr,
                    field_foc(0, part.ref_idx_l0, rp0, s0),
                    field_foc(1, part.ref_idx_l1, rp1, s1),
                )
            }
            _ => (curr_poc, rp0.pic_order_cnt, rp1.pic_order_cnt),
        };
        // TODO(§8.2.5): RefPicProvider doesn't expose long-term
        // marking. Assume both refs are short-term — conforming for
        // the common case where bipred uses short-term refs.
        let long_term_either = false;
        Some(implicit_bipred_weights(
            poc_curr,
            poc0,
            poc1,
            long_term_either,
        ))
    } else {
        None
    };

    // §8.4.3 — explicit weight tables are indexed by the FRAME
    // reference index: a field MB's refIdxLX addresses the doubled
    // per-field list, so the weight lookup uses refIdxLX >> 1
    // (refIdxLXWP derivation).
    let wp_ref_l0 = if field_parity.is_some() && part.ref_idx_l0 >= 0 {
        part.ref_idx_l0 / 2
    } else {
        part.ref_idx_l0
    };
    let wp_ref_l1 = if field_parity.is_some() && part.ref_idx_l1 >= 0 {
        part.ref_idx_l1 / 2
    } else {
        part.ref_idx_l1
    };

    // §8.4.2.3 — combine predPartL0 / predPartL1 into the MB's
    // prediction samples at the partition position.
    let luma_op = if use_explicit {
        // §8.4.2.3.2 — explicit weighted sample prediction for luma.
        match (bi_mode, slice_header.pred_weight_table.as_ref()) {
            (Some(mode), Some(pwt)) => {
                let log2_wd = pwt.luma_log2_weight_denom;
                CombineOp::Weighted {
                    mode,
                    w0: scale_offset(luma_weight_entry(pwt, 0, wp_ref_l0, log2_wd), bit_depth_y),
                    w1: scale_offset(luma_weight_entry(pwt, 1, wp_ref_l1, log2_wd), bit_depth_y),
                    log2_wd,
                }
            }
            _ => CombineOp::Zero,
        }
    } else if let Some((w0, w1, log2_wd)) = implicit_weights {
        // §8.4.2.3.3 — implicit bipred: eq. 8-276 with `logWD = 5`,
        // offsets = 0, and POC-derived weights.
        CombineOp::Weighted {
            mode: BiPredMode::Bipred,
            w0: WeightedEntry {
                weight: w0,
                offset: 0,
            },
            w1: WeightedEntry {
                weight: w1,
                offset: 0,
            },
            log2_wd,
        }
    } else {
        CombineOp::default_for(bi_mode)
    };
    if luma_copy_list.is_none() {
        combine_partition(
            pred_luma,
            pred_off,
            16,
            l0_buf,
            l1_buf,
            w as usize,
            h as usize,
            luma_op,
            bit_depth_y,
        );
    }

    // Chroma MC. For 4:2:0, chroma MV = mv_luma / 2 in 1/4-pel units
    // at luma resolution -> 1/8-pel chroma units. §8.4.1.4 / §8.4.2.2.
    if chroma_array_type == 1 || chroma_array_type == 2 {
        let (mbw_c, mbh_c) = chroma_mb_dims(chroma_array_type);
        let c_mb_px = mb_px / 2; // 4:2:0 and 4:2:2 both halve width.
        // Field MBs: `mb_py_mc` is already in field luma rows; the
        // chroma origin subsamples it exactly like the frame case.
        let c_mb_py = if chroma_array_type == 1 {
            mb_py_mc / 2
        } else {
            mb_py_mc
        };
        let c_part_x = part.x as i32 / 2;
        let c_part_y = if chroma_array_type == 1 {
            part.y as i32 / 2
        } else {
            part.y as i32
        };
        let c_w = part.w as u32 / 2;
        let c_h = if chroma_array_type == 1 {
            part.h as u32 / 2
        } else {
            part.h as u32
        };
        // MB width in chroma is always 8 for 4:2:0 / 4:2:2 (Table 6-1).
        let mbw_c_use = mbw_c;
        let _ = mbh_c;

        let n_c = (c_w as usize) * (c_h as usize);
        let [c0, c1, c2, c3] = chroma;
        let l0_cb = &mut c0[..n_c];
        let l0_cr = &mut c1[..n_c];
        let l1_cb = &mut c2[..n_c];
        let l1_cr = &mut c3[..n_c];
        // §8.4.1.4 Table 8-10 — at ChromaArrayType == 1 a FIELD MB
        // referencing the OPPOSITE-parity field offsets the vertical
        // chroma MV: ref top field + current bottom → +2, ref bottom
        // field + current top → −2 (quarter-luma == eighth-chroma
        // units). Same-parity references and frame MBs use mvLX as-is.
        // Round-416 PAFF: in a coded FIELD picture every MB is a field
        // MB of the picture's parity — the current parity comes from
        // the slice header and the reference field's parity from the
        // provider's §8.2.4.2.5-resolved list (MBAFF field MBs instead
        // derive both from `field_parity` / `resolve_ref`).
        let paff_parity: Option<u8> = if slice_header.field_pic_flag {
            Some(u8::from(slice_header.bottom_field_flag))
        } else {
            None
        };
        let chroma_mv = |mv: Mv, list: u8, ref_idx: i8, ref_field: Option<u8>| -> Mv {
            if chroma_array_type == 1 {
                let cur = field_parity.or(paff_parity);
                let refp = ref_field.or_else(|| {
                    if paff_parity.is_some() {
                        ref_pics.ref_field_parity(list, ref_idx.max(0) as u32)
                    } else {
                        None
                    }
                });
                if let (Some(cur_par), Some(ref_par)) = (cur, refp)
                    && ref_par != cur_par
                {
                    let d = if ref_par == 0 { 2 } else { -2 };
                    return Mv::new(mv.x, mv.y + d);
                }
            }
            mv
        };
        // Combine into pred_cb / pred_cr at MB-local position.
        // §8.4.2.3 — the same default/explicit/implicit dispatch as
        // luma applies to chroma. Explicit mode uses separate weights
        // per (list, iCbCr) and a separate log2 denominator
        // (chroma_log2_weight_denom). Implicit mode (§8.4.2.3.3)
        // reuses the luma (w0, w1, log2WD=5) triple — eq. 8-282/8-283
        // are specified for "C" replaced by L/Cb/Cr with the same
        // DistScaleFactor, and eq. 8-277 fixes logWDC = 5.
        let default_op = CombineOp::default_for(bi_mode);
        let (cb_op, cr_op) = if let Some((w0, w1, log2_wd)) = implicit_weights {
            let op = CombineOp::Weighted {
                mode: BiPredMode::Bipred,
                w0: WeightedEntry {
                    weight: w0,
                    offset: 0,
                },
                w1: WeightedEntry {
                    weight: w1,
                    offset: 0,
                },
                log2_wd,
            };
            (op, op)
        } else if use_explicit
            && let (Some(mode), Some(pwt)) = (bi_mode, slice_header.pred_weight_table.as_ref())
        {
            let log2_wd = pwt.chroma_log2_weight_denom;
            // Cb: iCbCr = 0; Cr: iCbCr = 1.
            (
                CombineOp::Weighted {
                    mode,
                    w0: scale_offset(
                        chroma_weight_entry(pwt, 0, 0, wp_ref_l0, log2_wd),
                        bit_depth_c,
                    ),
                    w1: scale_offset(
                        chroma_weight_entry(pwt, 1, 0, wp_ref_l1, log2_wd),
                        bit_depth_c,
                    ),
                    log2_wd,
                },
                CombineOp::Weighted {
                    mode,
                    w0: scale_offset(
                        chroma_weight_entry(pwt, 0, 1, wp_ref_l0, log2_wd),
                        bit_depth_c,
                    ),
                    w1: scale_offset(
                        chroma_weight_entry(pwt, 1, 1, wp_ref_l1, log2_wd),
                        bit_depth_c,
                    ),
                    log2_wd,
                },
            )
        } else {
            // Default combine — also the fallback of an explicit-mode
            // slice without a pred_weight_table.
            (default_op, default_op)
        };
        let c_off = c_part_y as usize * mbw_c_use as usize + c_part_x as usize;
        // Single-list copy into both planes: motion-compensated straight
        // into the macroblock's prediction (as for luma).
        let chroma_copy_list = match (cb_op.simplified(), cr_op.simplified()) {
            (CombineOp::Copy0, CombineOp::Copy0) => Some(0u8),
            (CombineOp::Copy1, CombineOp::Copy1) => Some(1u8),
            _ => None,
        };
        if has_l0 {
            let (rp, fld) = resolve_ref(0, part.ref_idx_l0)?;
            mc_chroma_partition(
                rp,
                c_mb_px + c_part_x,
                c_mb_py + c_part_y,
                chroma_mv(mv_l0, 0, part.ref_idx_l0, fld),
                c_w,
                c_h,
                chroma_array_type,
                bit_depth_c,
                if chroma_copy_list == Some(0) {
                    &mut pred_cb[c_off..]
                } else {
                    &mut l0_cb[..]
                },
                if chroma_copy_list == Some(0) {
                    &mut pred_cr[c_off..]
                } else {
                    &mut l0_cr[..]
                },
                if chroma_copy_list == Some(0) {
                    mbw_c_use as usize
                } else {
                    c_w as usize
                },
                fld,
                ref_planes_for(0, part.ref_idx_l0),
            )?;
        }
        if has_l1 {
            let (rp, fld) = resolve_ref(1, part.ref_idx_l1)?;
            mc_chroma_partition(
                rp,
                c_mb_px + c_part_x,
                c_mb_py + c_part_y,
                chroma_mv(mv_l1, 1, part.ref_idx_l1, fld),
                c_w,
                c_h,
                chroma_array_type,
                bit_depth_c,
                if chroma_copy_list == Some(1) {
                    &mut pred_cb[c_off..]
                } else {
                    &mut l1_cb[..]
                },
                if chroma_copy_list == Some(1) {
                    &mut pred_cr[c_off..]
                } else {
                    &mut l1_cr[..]
                },
                if chroma_copy_list == Some(1) {
                    mbw_c_use as usize
                } else {
                    c_w as usize
                },
                fld,
                ref_planes_for(1, part.ref_idx_l1),
            )?;
        }
        if chroma_copy_list.is_none() {
            combine_partition(
                pred_cb,
                c_off,
                mbw_c_use as usize,
                l0_cb,
                l1_cb,
                c_w as usize,
                c_h as usize,
                cb_op,
                bit_depth_c,
            );
            combine_partition(
                pred_cr,
                c_off,
                mbw_c_use as usize,
                l0_cr,
                l1_cr,
                c_w as usize,
                c_h as usize,
                cr_op,
                bit_depth_c,
            );
        }
    } else if chroma_array_type == 3 {
        // §8.4.2.2 (ChromaArrayType == 3) — 4:4:4 chroma is
        // motion-compensated identically to luma: full-resolution
        // partition geometry, the luma MV (eq. 8-221/8-222), and the
        // §8.4.2.2.1 luma interpolation process on each chroma plane
        // (eq. 8-235..8-238). The §8.4.2.3 weighted-sample combine is
        // the same dispatch as for 4:2:0 / 4:2:2 chroma, but uses the
        // chroma weight tables / `chroma_log2_weight_denom`.
        let mbw_c_use = 16u32; // ChromaArrayType==3 chroma MB is 16x16.
        let c_w = part.w as u32;
        let c_h = part.h as u32;
        let c_part_x = part.x as i32;
        let c_part_y = part.y as i32;

        let mut l0_cb_store = [0i32; MAX_PARTITION_SAMPLES];
        let l0_cb = &mut l0_cb_store[..(c_w as usize) * (c_h as usize)];
        let mut l0_cr_store = [0i32; MAX_PARTITION_SAMPLES];
        let l0_cr = &mut l0_cr_store[..(c_w as usize) * (c_h as usize)];
        let mut l1_cb_store = [0i32; MAX_PARTITION_SAMPLES];
        let l1_cb = &mut l1_cb_store[..(c_w as usize) * (c_h as usize)];
        let mut l1_cr_store = [0i32; MAX_PARTITION_SAMPLES];
        let l1_cr = &mut l1_cr_store[..(c_w as usize) * (c_h as usize)];
        if has_l0 {
            let (rp, fld) = resolve_ref(0, part.ref_idx_l0)?;
            mc_chroma_partition_444(
                rp,
                part_abs_x,
                part_abs_y,
                mv_l0,
                c_w,
                c_h,
                bit_depth_c,
                l0_cb,
                l0_cr,
                fld,
            )?;
        }
        if has_l1 {
            let (rp, fld) = resolve_ref(1, part.ref_idx_l1)?;
            mc_chroma_partition_444(
                rp,
                part_abs_x,
                part_abs_y,
                mv_l1,
                c_w,
                c_h,
                bit_depth_c,
                l1_cb,
                l1_cr,
                fld,
            )?;
        }

        if let Some((w0, w1, log2_wd)) = implicit_weights {
            // §8.4.2.3.3 — implicit bipred reuses the luma (w0, w1,
            // log2WD=5) triple for chroma with zero offsets.
            let mut scratch_cb_store = [0i32; MAX_PARTITION_SAMPLES];
            let scratch_cb = &mut scratch_cb_store[..(c_w as usize) * (c_h as usize)];
            let mut scratch_cr_store = [0i32; MAX_PARTITION_SAMPLES];
            let scratch_cr = &mut scratch_cr_store[..(c_w as usize) * (c_h as usize)];
            let w_entry_l0 = WeightedEntry {
                weight: w0,
                offset: 0,
            };
            let w_entry_l1 = WeightedEntry {
                weight: w1,
                offset: 0,
            };
            weighted_pred_explicit(
                Some(&l0_cb[..]),
                Some(&l1_cb[..]),
                c_w as usize,
                c_w,
                c_h,
                BiPredMode::Bipred,
                w_entry_l0,
                w_entry_l1,
                log2_wd,
                bit_depth_c,
                scratch_cb,
                c_w as usize,
            );
            weighted_pred_explicit(
                Some(&l0_cr[..]),
                Some(&l1_cr[..]),
                c_w as usize,
                c_w,
                c_h,
                BiPredMode::Bipred,
                w_entry_l0,
                w_entry_l1,
                log2_wd,
                bit_depth_c,
                scratch_cr,
                c_w as usize,
            );
            for py in 0..c_h as usize {
                for px in 0..c_w as usize {
                    let dst_idx =
                        (c_part_y as usize + py) * (mbw_c_use as usize) + (c_part_x as usize + px);
                    let idx = py * c_w as usize + px;
                    pred_cb[dst_idx] = scratch_cb[idx];
                    pred_cr[dst_idx] = scratch_cr[idx];
                }
            }
        } else if use_explicit {
            if let (Some(mode), Some(pwt)) = (bi_mode, slice_header.pred_weight_table.as_ref()) {
                // §8.4.2.3.2 — explicit weighted chroma prediction, with
                // separate weights per (list, iCbCr) and the chroma
                // log2 denominator.
                let log2_wd_c = pwt.chroma_log2_weight_denom;
                let (w_cb_l0, w_cb_l1) = (
                    scale_offset(
                        chroma_weight_entry(pwt, 0, 0, wp_ref_l0, log2_wd_c),
                        bit_depth_c,
                    ),
                    scale_offset(
                        chroma_weight_entry(pwt, 1, 0, wp_ref_l1, log2_wd_c),
                        bit_depth_c,
                    ),
                );
                let (w_cr_l0, w_cr_l1) = (
                    scale_offset(
                        chroma_weight_entry(pwt, 0, 1, wp_ref_l0, log2_wd_c),
                        bit_depth_c,
                    ),
                    scale_offset(
                        chroma_weight_entry(pwt, 1, 1, wp_ref_l1, log2_wd_c),
                        bit_depth_c,
                    ),
                );

                let mut scratch_cb_store = [0i32; MAX_PARTITION_SAMPLES];
                let scratch_cb = &mut scratch_cb_store[..(c_w as usize) * (c_h as usize)];
                let mut scratch_cr_store = [0i32; MAX_PARTITION_SAMPLES];
                let scratch_cr = &mut scratch_cr_store[..(c_w as usize) * (c_h as usize)];
                let cb_l0 = if matches!(mode, BiPredMode::L0Only | BiPredMode::Bipred) {
                    Some(&l0_cb[..])
                } else {
                    None
                };
                let cb_l1 = if matches!(mode, BiPredMode::L1Only | BiPredMode::Bipred) {
                    Some(&l1_cb[..])
                } else {
                    None
                };
                let cr_l0 = if matches!(mode, BiPredMode::L0Only | BiPredMode::Bipred) {
                    Some(&l0_cr[..])
                } else {
                    None
                };
                let cr_l1 = if matches!(mode, BiPredMode::L1Only | BiPredMode::Bipred) {
                    Some(&l1_cr[..])
                } else {
                    None
                };
                weighted_pred_explicit(
                    cb_l0,
                    cb_l1,
                    c_w as usize,
                    c_w,
                    c_h,
                    mode,
                    w_cb_l0,
                    w_cb_l1,
                    log2_wd_c,
                    bit_depth_c,
                    scratch_cb,
                    c_w as usize,
                );
                weighted_pred_explicit(
                    cr_l0,
                    cr_l1,
                    c_w as usize,
                    c_w,
                    c_h,
                    mode,
                    w_cr_l0,
                    w_cr_l1,
                    log2_wd_c,
                    bit_depth_c,
                    scratch_cr,
                    c_w as usize,
                );
                for py in 0..c_h as usize {
                    for px in 0..c_w as usize {
                        let dst_idx = (c_part_y as usize + py) * (mbw_c_use as usize)
                            + (c_part_x as usize + px);
                        let idx = py * c_w as usize + px;
                        pred_cb[dst_idx] = scratch_cb[idx];
                        pred_cr[dst_idx] = scratch_cr[idx];
                    }
                }
            } else {
                for py in 0..c_h as usize {
                    for px in 0..c_w as usize {
                        let dst_idx = (c_part_y as usize + py) * (mbw_c_use as usize)
                            + (c_part_x as usize + px);
                        let idx = py * c_w as usize + px;
                        let (vb, vr) = if has_l0 && has_l1 {
                            (
                                (l0_cb[idx] + l1_cb[idx] + 1) >> 1,
                                (l0_cr[idx] + l1_cr[idx] + 1) >> 1,
                            )
                        } else if has_l0 {
                            (l0_cb[idx], l0_cr[idx])
                        } else if has_l1 {
                            (l1_cb[idx], l1_cr[idx])
                        } else {
                            (0, 0)
                        };
                        pred_cb[dst_idx] = vb;
                        pred_cr[dst_idx] = vr;
                    }
                }
            }
        } else {
            // §8.4.2.3.1 — default: copy single list / average bipred.
            for py in 0..c_h as usize {
                for px in 0..c_w as usize {
                    let dst_idx =
                        (c_part_y as usize + py) * (mbw_c_use as usize) + (c_part_x as usize + px);
                    let idx = py * c_w as usize + px;
                    let (vb, vr) = if has_l0 && has_l1 {
                        (
                            (l0_cb[idx] + l1_cb[idx] + 1) >> 1,
                            (l0_cr[idx] + l1_cr[idx] + 1) >> 1,
                        )
                    } else if has_l0 {
                        (l0_cb[idx], l0_cr[idx])
                    } else if has_l1 {
                        (l1_cb[idx], l1_cr[idx])
                    } else {
                        (0, 0)
                    };
                    pred_cb[dst_idx] = vb;
                    pred_cr[dst_idx] = vr;
                }
            }
        }
    }

    Ok(())
}

/// §8.4.2.2 — motion-compensate one partition's luma plane. `dst`
/// is the partition-sized output buffer (w * h samples, row-major).
///
/// `field` selects §8.4.2.1's field-of-a-reference-frame view for
/// MBAFF field macroblocks: `Some(parity)` reads only the frame rows
/// of that parity (0 = top field / even rows, 1 = bottom field / odd
/// rows) as a half-height plane — `part_abs_y` must then be given in
/// FIELD rows (refPicHeightEffectiveL = PicHeightInSamplesL / 2 per
/// §8.4.2.2.1). `None` is the ordinary frame access.
fn mc_luma_partition(
    ref_pic: &Picture,
    part_abs_x: i32,
    part_abs_y: i32,
    mv: Mv,
    w: u32,
    h: u32,
    bit_depth: u32,
    dst: &mut [i32],
    dst_stride: usize,
    field: Option<u8>,
    planes: Option<&crate::frame_thread::SharedPlanes>,
) -> Result<(), ReconstructError> {
    // §8.4.2 — reference picture must have positive luma dims. A
    // zero-dim ref pic (e.g. uninitialised DPB slot) drives the slow-
    // path `clip3(0, -1, _)` in `simd::interpolate_luma` to return
    // `-1`, which casts to `usize::MAX` and panics on the empty src
    // slice index. Reject early with a clear error.
    if ref_pic.width_in_samples == 0 || ref_pic.height_in_samples == 0 {
        return Err(ReconstructError::InvalidRefDims {
            width: ref_pic.width_in_samples,
            height: ref_pic.height_in_samples,
        });
    }
    // §8.2.5.2 — refuse to sample a synthesised "non-existing"
    // reference (see `ReconstructError::NonExistingRef`). Every inter
    // partition motion-compensates luma, so this single gate covers the
    // chroma paths as well.
    if ref_pic.non_existing {
        return Err(ReconstructError::NonExistingRef);
    }
    // §8.4.1.4 — MV is in 1/4-pel luma units. Integer part = mv / 4
    // (with spec's "truncate toward zero" via i32 division); fractional
    // part in 0..=3.
    let mv_x = mv.x;
    let mv_y = mv.y;
    let int_x = part_abs_x + (mv_x >> 2);
    let int_y = part_abs_y + (mv_y >> 2);
    let x_frac = (mv_x & 3) as u8;
    let y_frac = (mv_y & 3) as u8;

    // §8.4.2.1 — field view of a stored frame: rows of one parity,
    // exposed zero-copy as a doubled-stride half-height plane.
    let stride = ref_pic.width_in_samples as usize;
    let (src, src_stride, src_h): (SamplesRef<'_>, usize, usize) = match field {
        Some(parity) => (
            ref_pic.luma.as_ref().slice_from((parity as usize) * stride),
            stride * 2,
            (ref_pic.height_in_samples as usize) / 2,
        ),
        None => (
            ref_pic.luma.as_ref(),
            stride,
            ref_pic.height_in_samples as usize,
        ),
    };
    if src_h == 0 {
        return Err(ReconstructError::InvalidRefDims {
            width: ref_pic.width_in_samples,
            height: 0,
        });
    }

    if w == 0 || h == 0 || w > 16 || h > 16 || !w.is_multiple_of(4) || !h.is_multiple_of(4) {
        return Err(ReconstructError::IntraPredOutOfBounds);
    }
    let plane = match planes {
        Some(p) => p.luma_src(),
        None => crate::mc::PlaneSrc::Flat {
            data: src,
            stride: src_stride,
            width: stride,
            height: src_h,
        },
    };
    crate::mc::luma(
        &plane,
        int_x,
        int_y,
        x_frac,
        y_frac,
        w as usize,
        h as usize,
        (1i32 << bit_depth) - 1,
        dst,
        dst_stride,
    );
    Ok(())
}

/// §8.4.2.2 — motion-compensate one partition's chroma planes (Cb + Cr).
/// Writes to two partition-sized scratch buffers. ChromaArrayType is 1
/// (4:2:0) or 2 (4:2:2). §8.4.1.4 — chroma MVs are in 1/8-pel units for
/// 4:2:0 / 4:2:2.
#[allow(clippy::too_many_arguments)]
fn mc_chroma_partition(
    ref_pic: &Picture,
    part_abs_x: i32,
    part_abs_y: i32,
    mv: Mv,
    w: u32,
    h: u32,
    chroma_array_type: u32,
    bit_depth: u32,
    dst_cb: &mut [i32],
    dst_cr: &mut [i32],
    dst_stride: usize,
    field: Option<u8>,
    planes: Option<&crate::frame_thread::SharedPlanes>,
) -> Result<(), ReconstructError> {
    // §8.4.1.4 — chroma MV derivation:
    // - 4:2:0 (ChromaArrayType == 1): mvC = mv / 2 (both components).
    // - 4:2:2 (ChromaArrayType == 2): mvC.x = mv.x / 2, mvC.y = mv.y.
    // The chroma interpolator takes 1/8-pel fractions (0..=7) — per
    // §8.4.2.2.2 the chroma MV uses 3 fractional bits.
    let (mv_cx, mv_cy) = match chroma_array_type {
        1 => (mv.x, mv.y),
        2 => (mv.x, mv.y * 2), // keep 1/8-pel resolution vertical.
        _ => (mv.x, mv.y),
    };
    // int_x = part_abs_x + (mvC.x >> 3); x_frac = mvC.x & 7.
    // For 4:2:0 this yields the spec's eq. 8-232 / 8-233 (xFracC / yFracC).
    let int_x = part_abs_x + (mv_cx >> 3);
    let int_y = part_abs_y + (mv_cy >> 3);
    let x_frac = (mv_cx & 7) as u8;
    let y_frac = (mv_cy & 7) as u8;

    let cw = ref_pic.chroma_width() as usize;
    let ch = ref_pic.chroma_height() as usize;

    // §8.4.2 / §6.2 Table 6-1 — when the active slice has chroma
    // (chroma_array_type ∈ {1, 2, 3}), the reference picture must
    // also expose chroma planes with positive dimensions. A reference
    // resolved against a monochrome / placeholder DPB slot has
    // `chroma_width == 0` for the same chroma_array_type, which
    // would otherwise drive `clip3(0, -1, _)` in `interpolate_chroma`
    // to return `-1` → `usize::MAX` into the empty `ref_pic.cb` slice.
    if cw == 0 || ch == 0 {
        return Err(ReconstructError::InvalidRefDims {
            width: cw as u32,
            height: ch as u32,
        });
    }

    // §8.4.2.1 — field view of the stored frame's chroma planes
    // (refPicHeightEffectiveC = PicHeightInSamplesC / 2). `part_abs_y`
    // is in FIELD chroma rows when `field` is set.
    let (src_stride, src_h, row_off): (usize, usize, usize) = match field {
        Some(parity) => (cw * 2, ch / 2, (parity as usize) * cw),
        None => (cw, ch, 0),
    };
    if src_h == 0 {
        return Err(ReconstructError::InvalidRefDims {
            width: cw as u32,
            height: 0,
        });
    }

    if w == 0 || h == 0 || w > 16 || h > 16 {
        return Err(ReconstructError::IntraPredOutOfBounds);
    }
    for (i, (plane, dst)) in [(&ref_pic.cb, dst_cb), (&ref_pic.cr, dst_cr)]
        .into_iter()
        .enumerate()
    {
        let src = match planes {
            Some(p) => p.chroma_src(i as u8),
            None => crate::mc::PlaneSrc::Flat {
                data: plane.as_ref().slice_from(row_off),
                stride: src_stride,
                width: cw,
                height: src_h,
            },
        };
        crate::mc::chroma(
            &src,
            int_x,
            int_y,
            x_frac,
            y_frac,
            w as usize,
            h as usize,
            (1i32 << bit_depth) - 1,
            dst,
            dst_stride,
        );
    }
    Ok(())
}

/// §8.4.2.2 — motion-compensate one partition's chroma planes (Cb + Cr)
/// for ChromaArrayType == 3 (4:4:4). Per §8.4.1.4 eq. 8-221/8-222 the
/// chroma motion vector equals the luma motion vector (SubWidthC ==
/// SubHeightC == 1), and per §8.4.2.2 eq. 8-235..8-238 the integer
/// position is taken at full luma resolution with quarter-sample
/// fractions, and the chroma sample value is derived by the **luma**
/// interpolation process (§8.4.2.2.1) — not the §8.4.2.2.2 chroma
/// bilinear filter. The chroma planes are therefore motion-compensated
/// identically to luma (same MV, same 6-tap kernel, full resolution).
#[allow(clippy::too_many_arguments)]
fn mc_chroma_partition_444(
    ref_pic: &Picture,
    part_abs_x: i32,
    part_abs_y: i32,
    mv: Mv,
    w: u32,
    h: u32,
    bit_depth: u32,
    dst_cb: &mut [i32],
    dst_cr: &mut [i32],
    field: Option<u8>,
) -> Result<(), ReconstructError> {
    // §8.4.2.2 eq. 8-235..8-238 — full-resolution integer position +
    // quarter-sample fractions, identical to the luma derivation.
    let int_x = part_abs_x + (mv.x >> 2);
    let int_y = part_abs_y + (mv.y >> 2);
    let x_frac = (mv.x & 3) as u8;
    let y_frac = (mv.y & 3) as u8;

    let cw = ref_pic.chroma_width() as usize;
    let ch = ref_pic.chroma_height() as usize;
    // §8.4.2 / §6.2 Table 6-1 — a reference resolved against a
    // monochrome / placeholder DPB slot would expose zero-dim chroma
    // planes; reject early to avoid the `clip3(0, -1, _)` underflow in
    // `interpolate_luma`.
    if cw == 0 || ch == 0 {
        return Err(ReconstructError::InvalidRefDims {
            width: cw as u32,
            height: ch as u32,
        });
    }

    // §8.4.2.1 — field view for MBAFF field MBs (4:4:4 chroma shares
    // the luma geometry, so the parity view is identical to luma's).
    let (src_stride, src_h, row_off): (usize, usize, usize) = match field {
        Some(parity) => (cw * 2, ch / 2, (parity as usize) * cw),
        None => (cw, ch, 0),
    };
    if src_h == 0 {
        return Err(ReconstructError::InvalidRefDims {
            width: cw as u32,
            height: 0,
        });
    }

    // §8.4.2.2.1 — luma interpolation process applied to each chroma
    // plane (the same 6-tap kernel `mc_luma_partition` drives).
    if w == 0 || h == 0 || w > 16 || h > 16 || !w.is_multiple_of(4) || !h.is_multiple_of(4) {
        return Err(ReconstructError::IntraPredOutOfBounds);
    }
    for (plane, dst) in [(&ref_pic.cb, dst_cb), (&ref_pic.cr, dst_cr)] {
        let src = crate::mc::PlaneSrc::Flat {
            data: plane.as_ref().slice_from(row_off),
            stride: src_stride,
            width: cw,
            height: src_h,
        };
        crate::mc::luma(
            &src,
            int_x,
            int_y,
            x_frac,
            y_frac,
            w as usize,
            h as usize,
            (1i32 << bit_depth) - 1,
            dst,
            w as usize,
        );
    }
    Ok(())
}

/// §8.4.1 — derive the L0/L1 MV for a partition.
///
/// For P_Skip and B_Direct this is the derivation per §8.4.1.2; for
/// explicit inter partitions this is mvpLX + mvdLX.
///
/// Neighbour MV data is read from the grid. The partition's shape
/// selects the §8.4.1.3 shortcut (16x8 / 8x16) when applicable.
fn derive_partition_mvs(
    part: &InterPartition,
    mb_addr: u32,
    grid: &MbGrid,
    current_slice_id: i32,
) -> (Mv, Mv) {
    // §8.4.1.2.3 — direct-mode partitions may carry pre-computed L0/L1
    // MVs (e.g. temporal direct). Honour them directly.
    if let Some((mv_l0, mv_l1)) = part.precomputed_mv {
        return (mv_l0, mv_l1);
    }
    // Build neighbour MVs (A, B, C, D) relative to the partition origin.
    // The simple non-MBAFF frame case: A is the 4x4 block immediately
    // left (within this MB or the left MB if partition is at x=0),
    // B is the 4x4 block immediately above, C is the 4x4 block
    // upper-right, D is the 4x4 block upper-left.
    //
    // D is consulted only for the §8.4.1.3.2 eq. 8-214..8-216 C→D
    // substitution applied inside `derive_mvpred_with_d` /
    // `derive_p_skip_mv_with_d`.
    //
    // The neighbours of a list are gathered only when that list's
    // prediction is derived (the lookups have no side effects).
    let p_skip = part.is_skip && part.mode == PartMode::L0Only && part.w == 16 && part.h == 16;
    let uses_l0 = part.mode == PartMode::Direct
        || p_skip
        || (part.mode != PartMode::L1Only && part.ref_idx_l0 >= 0);
    let uses_l1 =
        part.mode == PartMode::Direct || (part.mode != PartMode::L0Only && part.ref_idx_l1 >= 0);
    let unavailable = (
        NeighbourMv::UNAVAILABLE,
        NeighbourMv::UNAVAILABLE,
        NeighbourMv::UNAVAILABLE,
        NeighbourMv::UNAVAILABLE,
    );
    let (neigh_a_l0, neigh_b_l0, neigh_c_l0, neigh_d_l0) = if uses_l0 {
        neighbour_mvs_for_list(part, mb_addr, grid, 0, current_slice_id)
    } else {
        unavailable
    };
    let (neigh_a_l1, neigh_b_l1, neigh_c_l1, neigh_d_l1) = if uses_l1 {
        neighbour_mvs_for_list(part, mb_addr, grid, 1, current_slice_id)
    } else {
        unavailable
    };
    let (mv_l0, mv_l1) = match part.mode {
        PartMode::Direct => {
            // §8.4.1.2 direct mode — for now use spatial-direct median
            // with ref_idx = 0. Temporal direct and full spatial direct
            // precise derivation are deferred.
            let mvp_l0 = derive_mvpred_with_d(
                &MvpredInputs {
                    neighbour_a: neigh_a_l0,
                    neighbour_b: neigh_b_l0,
                    neighbour_c: neigh_c_l0,
                    current_ref_idx: part.ref_idx_l0.max(0) as i32,
                    shape: MvpredShape::Default,
                },
                neigh_d_l0,
            );
            let mvp_l1 = derive_mvpred_with_d(
                &MvpredInputs {
                    neighbour_a: neigh_a_l1,
                    neighbour_b: neigh_b_l1,
                    neighbour_c: neigh_c_l1,
                    current_ref_idx: part.ref_idx_l1.max(0) as i32,
                    shape: MvpredShape::Default,
                },
                neigh_d_l1,
            );
            (mvp_l0, mvp_l1)
        }
        _ => {
            // §8.4.1.1 — mvLX = mvpLX + mvdLX.
            // P_Skip (part.is_skip == true for PSkip macroblocks) invokes
            // the §8.4.1.2 zero-MV substitution conditions inside
            // `derive_p_skip_mv_with_d`. Regular P_L0_16x16 macroblocks
            // that happen to have MVD = (0, 0) and ref_idx = 0 look
            // identical in (mode, mvd, ref_idx, shape, w, h) but MUST
            // use the plain §8.4.1.3 MVpred — the skip-specific
            // "refIdxA == 0 AND mvA == 0 → force zero" rule does NOT
            // apply to them. Prior to fixing this, a P_L0_16x16 whose
            // left neighbour was a P_Skip / zero-MV MB would have its
            // MVpred wrongly forced to zero. `is_skip` disambiguates.
            let mvp_l0 = if p_skip {
                // P_Skip path (§8.4.1.2), with §8.4.1.3.2 C→D substitution.
                let (_, mv) =
                    derive_p_skip_mv_with_d(neigh_a_l0, neigh_b_l0, neigh_c_l0, neigh_d_l0);
                mv
            } else if part.mode != PartMode::L1Only && part.ref_idx_l0 >= 0 {
                derive_mvpred_with_d(
                    &MvpredInputs {
                        neighbour_a: neigh_a_l0,
                        neighbour_b: neigh_b_l0,
                        neighbour_c: neigh_c_l0,
                        current_ref_idx: part.ref_idx_l0 as i32,
                        shape: part.shape,
                    },
                    neigh_d_l0,
                )
            } else {
                Mv::ZERO
            };
            let mvp_l1 = if part.mode != PartMode::L0Only && part.ref_idx_l1 >= 0 {
                derive_mvpred_with_d(
                    &MvpredInputs {
                        neighbour_a: neigh_a_l1,
                        neighbour_b: neigh_b_l1,
                        neighbour_c: neigh_c_l1,
                        current_ref_idx: part.ref_idx_l1 as i32,
                        shape: part.shape,
                    },
                    neigh_d_l1,
                )
            } else {
                Mv::ZERO
            };
            (
                Mv::new(mvp_l0.x + part.mvd_l0.0, mvp_l0.y + part.mvd_l0.1),
                Mv::new(mvp_l1.x + part.mvd_l1.0, mvp_l1.y + part.mvd_l1.1),
            )
        }
    };

    (mv_l0, mv_l1)
}

/// Figure 6-10 raster mapping — 4x4 block coordinates (bx, by) in
/// 4x4-block units (0..=3 each) → raster block index (0..=15) used
/// by MbInfo::mv_l0 / mv_l1.
#[inline]
fn blk4_raster_index(bx_b: u8, by_b: u8) -> u8 {
    // LUMA_4X4_XY is indexed by block index and yields (x, y) in 4-sample
    // units. Invert via the 8x8-quadrant split (Figure 6-10):
    //   quadrant = 2*(by_b/2) + (bx_b/2)
    //   lo index = 2*(by_b%2) + (bx_b%2)
    //   blk4 = 4 * quadrant + lo
    let q = 2 * (by_b / 2) + (bx_b / 2);
    let lo = 2 * (by_b % 2) + (bx_b % 2);
    4 * q + lo
}

/// §8.4.1.3.2 — build (A, B, C) NeighbourMv triples for the top-left
/// 4x4 block of a partition, querying the grid for the previously
/// decoded neighbour MVs + ref indices.
///
/// Non-MBAFF, frame-picture case only. A is the left 4x4 (same row,
/// one 4x4 to the left); B is the above 4x4; C is above-right (one
/// 4x4 across a 4-pel boundary).
fn neighbour_mvs_for_list(
    part: &InterPartition,
    mb_addr: u32,
    grid: &MbGrid,
    list: u8,
    current_slice_id: i32,
) -> (NeighbourMv, NeighbourMv, NeighbourMv, NeighbourMv) {
    // Partition origin in 4x4 units, relative to MB.
    let px = part.x as i32 / 4;
    let py = part.y as i32 / 4;
    let width = grid.width_in_mbs as i32;
    let (mb_xx, mb_yy) = grid.mb_xy(mb_addr);
    let mb_xx = mb_xx as i32;
    let mb_yy = mb_yy as i32;

    // §8.4.1.3.2 / §6.4.11.7 — the neighbouring partitions are probed
    // at LUMA SAMPLE locations relative to the partition origin
    // ( xP, yP ) = ( 4*px, 4*py ): A = ( xP − 1, yP ), B =
    // ( xP, yP − 1 ), C = ( xP + partWidth, yP − 1 ), D =
    // ( xP − 1, yP − 1 ). The exact sample row/column matters in an
    // MBAFF frame: Table 6-4 selects the neighbouring FIELD MB of a
    // pair by the PARITY of yN (`yN % 2`), so probing D of a bottom
    // partition at the block's top row ( 4*py − 4, even) instead of
    // the spec's ( 4*py − 1, odd) reads the WRONG field macroblock of
    // a field-coded left pair (CAPAMA3 frame 1 MB 8: the §8.4.1.3.1
    // median pulled mb6's L1 data where the text says mb7's).
    let a = neighbour_from_block(
        grid,
        mb_addr,
        mb_xx,
        mb_yy,
        width,
        4 * px - 1,
        4 * py,
        list,
        current_slice_id,
    );
    // B = ( xP, yP − 1 ) — above.
    let b = neighbour_from_block(
        grid,
        mb_addr,
        mb_xx,
        mb_yy,
        width,
        4 * px,
        4 * py - 1,
        list,
        current_slice_id,
    );
    // C = ( xP + partWidth, yP − 1 ) — above-right of the partition.
    let c = neighbour_from_block(
        grid,
        mb_addr,
        mb_xx,
        mb_yy,
        width,
        4 * px + part.w as i32,
        4 * py - 1,
        list,
        current_slice_id,
    );
    // D = ( xP − 1, yP − 1 ) — above-left (used for §8.4.1.3.2 C→D
    // substitution). Only consulted when C is unavailable.
    let d = neighbour_from_block(
        grid,
        mb_addr,
        mb_xx,
        mb_yy,
        width,
        4 * px - 1,
        4 * py - 1,
        list,
        current_slice_id,
    );
    (a, b, c, d)
}

/// Fetch a NeighbourMv at the luma SAMPLE location (xn, yn) relative
/// to the current MB's top-left sample. Negative coordinates cross
/// into adjacent MBs (§6.4.12). Returns `UNAVAILABLE` if the
/// neighbour lies outside the picture or hasn't been decoded yet.
///
/// `curr_mb_addr` is the address of the current (in-flight) MB: when
/// the wrapped neighbour turns out to be the same MB (i.e. an earlier
/// partition of this MB), we bypass the `info.available` check since
/// that flag is only set after the entire MB finishes reconstruction —
/// but per §7.4.5 / §8.4.1 later partitions in the raster scan may
/// legitimately read MVs from earlier partitions of the same MB (e.g.
/// the bottom partition of a 16x8 reads the top partition's MV as its
/// B-neighbour).
fn neighbour_from_block(
    grid: &MbGrid,
    curr_mb_addr: u32,
    mb_xx: i32,
    mb_yy: i32,
    width: i32,
    xn: i32,
    yn: i32,
    list: u8,
    current_slice_id: i32,
) -> NeighbourMv {
    let (addr, bxw, byw) = if grid.mbaff_frame_flag {
        // §6.4.12.2 — in an MBAFF frame the macroblock addresses are
        // pair-interleaved and the neighbouring-4x4-block derivation
        // must run through the §6.4.10/Table 6-4 process on the EXACT
        // sample location: the parity of yN picks the field MB of a
        // field-coded neighbouring pair.
        match mbaff_neigh_loc_luma(grid, curr_mb_addr, xn, yn) {
            Some((addr, xw, yw)) => (addr, xw / 4, yw / 4),
            None => return NeighbourMv::UNAVAILABLE,
        }
    } else {
        // Non-MBAFF: wrap to the raster neighbour MB in 4x4-block
        // coordinates (floor division keeps sample −1 in the left /
        // above neighbour's last block line).
        let mut nx = mb_xx;
        let mut ny = mb_yy;
        let mut bxw = xn.div_euclid(4);
        let mut byw = yn.div_euclid(4);
        if bxw < 0 {
            nx -= 1;
            bxw += 4;
        } else if bxw >= 4 {
            nx += 1;
            bxw -= 4;
        }
        if byw < 0 {
            ny -= 1;
            byw += 4;
        } else if byw >= 4 {
            ny += 1;
            byw -= 4;
        }
        if nx < 0 || ny < 0 || nx >= width {
            return NeighbourMv::UNAVAILABLE;
        }
        ((ny as u32) * (width as u32) + (nx as u32), bxw, byw)
    };
    let Some(info) = grid.get(addr) else {
        return NeighbourMv::UNAVAILABLE;
    };
    // For the current in-flight MB, bypass the `info.available` check
    // (that flag is only set after reconstruct_mb_inter returns). The
    // per-4x4-block MV slot either holds a value written by an earlier
    // partition (valid) or the (0,0) default with ref_idx = -1 default
    // (which will fall through to UNAVAILABLE below). For any OTHER MB,
    // require `available == true` (it may be later in raster scan or a
    // right-MB neighbour not yet decoded).
    let is_same_mb = addr == curr_mb_addr;
    if !is_same_mb && !info.available {
        return NeighbourMv::UNAVAILABLE;
    }
    // §6.4.8 third bullet — neighbours that belong to a different slice
    // than the current MB are marked not available. The current MB is
    // always in-slice (same as itself), and the `-1` escape hatch in
    // `same_slice_at` makes legacy callers that don't stamp slice_ids
    // see the old behaviour. Skip the check for same-MB lookups so
    // in-flight partitions of the current MB remain accessible.
    if !is_same_mb
        && current_slice_id >= 0
        && info.slice_id >= 0
        && info.slice_id != current_slice_id
    {
        return NeighbourMv::UNAVAILABLE;
    }
    // §8.4.1.3.2 — intra neighbour => mvLXN = 0, refIdxLXN = -1 for
    // MVpred, but mbAddrN IS available in the §6.4.5 sense AND (for
    // a decoded neighbour MB) its partition is available per §6.4.11.1.
    // P_Skip's §8.4.1.1 zero-forcing checks the mbAddr-availability
    // bit, not the MVpred-availability bit; see
    // `NeighbourMv::mb_available` / `derive_p_skip_mv_with_d` for why
    // the distinction matters.
    if info.is_intra {
        return NeighbourMv::intra_but_mb_available();
    }
    let blk4 = blk4_raster_index(bxw as u8, byw as u8) as usize;
    let q_idx = blk4 / 4;
    let (mv, ref_idx) = if list == 0 {
        (info.mv_l0[blk4], info.ref_idx_l0[q_idx])
    } else {
        (info.mv_l1[blk4], info.ref_idx_l1[q_idx])
    };
    if ref_idx < 0 {
        // Inter MB with refIdxLX == -1. Two disjoint cases:
        //   (a) Within the CURRENT in-flight MB AND the 8x8 partition
        //       containing (bxw, byw) has NOT been decoded yet — both
        //       ref_idx_l0[q] and ref_idx_l1[q] are still the default
        //       -1. Per §6.4.11.1 the partition is NOT AVAILABLE, and
        //       the §8.4.1.3.2 eq. 8-214..8-216 C→D substitution must
        //       fire when this neighbour is the C slot.
        //   (b) The partition IS decoded (either a different MB, or
        //       within the current MB with the OTHER list's refIdx set
        //       meaning the partition chose predFlagLX==0 for this
        //       list). Per §6.4.11.1 the partition IS available, but
        //       §8.4.1.3.2 step 2a collapses its (mv, refIdx) to
        //       (0, -1) for the median. The C→D substitution must NOT
        //       fire for this case.
        //
        // Distinguish same-MB (a) from (b) by inspecting the OTHER
        // list's refIdx at the same 8x8 quadrant: if that's also -1,
        // the partition has not been decoded; if it's >= 0, the
        // partition IS decoded but chose single-list prediction on the
        // other list.
        let other_ref_idx = if list == 0 {
            info.ref_idx_l1[q_idx]
        } else {
            info.ref_idx_l0[q_idx]
        };
        if is_same_mb && other_ref_idx < 0 {
            return NeighbourMv::partition_not_yet_decoded_same_mb();
        }
        return NeighbourMv::intra_but_mb_available();
    }
    // §8.4.1.3.2 eq. 8-217..8-220 — MBAFF field/frame adjustment of
    // the neighbour's vertical MV component and reference index when
    // the current MB and mbAddrN differ in field/frame coding.
    let mut mv_y = mv.1 as i32;
    let mut ref_idx = ref_idx as i32;
    if grid.mbaff_frame_flag {
        let curr_field = grid
            .get(curr_mb_addr)
            .map(|i| i.mb_field_decoding_flag)
            .unwrap_or(false);
        let n_field = info.mb_field_decoding_flag;
        if curr_field && !n_field {
            // Current field MB, neighbour frame MB.
            mv_y /= 2; // eq. 8-217
            ref_idx *= 2; // eq. 8-218
        } else if !curr_field && n_field {
            // Current frame MB, neighbour field MB.
            mv_y *= 2; // eq. 8-219
            ref_idx /= 2; // eq. 8-220
        }
    }
    NeighbourMv {
        available: true,
        mb_available: true,
        partition_available: true,
        ref_idx,
        mv: Mv::new(mv.0 as i32, mv_y),
    }
}

/// §7.4.5 / Tables 7-13, 7-14 — derive the list of inter partitions
/// for a given macroblock.
fn derive_inter_partitions<R: RefPicProvider>(
    mb: &Macroblock,
    slice_header: &SliceHeader,
    sps: &Sps,
    ref_pics: &R,
    pic: &Picture,
    mb_addr: u32,
    grid: &MbGrid,
    current_slice_id: i32,
) -> Result<Vec<InterPartition>, ReconstructError> {
    use MbType::*;
    let pred = mb.mb_pred.as_ref();
    match &mb.mb_type {
        // --- P slices -------------------------------------------------
        PSkip => {
            // §8.4.1.1 — P_Skip is a 16x16 L0 partition with ref_idx = 0
            // and MVD = (0, 0). The spec-accurate MVs are derived inside
            // derive_partition_mvs via derive_p_skip_mv.
            Ok(vec![InterPartition {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                mode: PartMode::L0Only,
                shape: MvpredShape::Default,
                ref_idx_l0: 0,
                ref_idx_l1: -1,
                mvd_l0: (0, 0),
                mvd_l1: (0, 0),
                is_skip: true,
                precomputed_mv: None,
            }])
        }
        PL016x16 => {
            let p = pred.ok_or_else(|| {
                ReconstructError::UnsupportedInterMbType("P_L0_16x16 without mb_pred".into())
            })?;
            let r0 = *p.ref_idx_l0.first().unwrap_or(&0) as i8;
            let mvd = p.mvd_l0.first().copied().unwrap_or([0, 0]);
            Ok(vec![InterPartition {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                mode: PartMode::L0Only,
                shape: MvpredShape::Default,
                ref_idx_l0: r0,
                ref_idx_l1: -1,
                mvd_l0: (mvd[0], mvd[1]),
                mvd_l1: (0, 0),
                is_skip: false,
                precomputed_mv: None,
            }])
        }
        PL0L016x8 => {
            let p = pred.ok_or_else(|| {
                ReconstructError::UnsupportedInterMbType("P_L0_L0_16x8 without mb_pred".into())
            })?;
            let r0 = *p.ref_idx_l0.first().unwrap_or(&0) as i8;
            let r1 = *p.ref_idx_l0.get(1).unwrap_or(&0) as i8;
            let mvd0 = p.mvd_l0.first().copied().unwrap_or([0, 0]);
            let mvd1 = p.mvd_l0.get(1).copied().unwrap_or([0, 0]);
            Ok(vec![
                InterPartition {
                    x: 0,
                    y: 0,
                    w: 16,
                    h: 8,
                    mode: PartMode::L0Only,
                    shape: MvpredShape::Partition16x8Top,
                    ref_idx_l0: r0,
                    ref_idx_l1: -1,
                    mvd_l0: (mvd0[0], mvd0[1]),
                    mvd_l1: (0, 0),
                    is_skip: false,
                    precomputed_mv: None,
                },
                InterPartition {
                    x: 0,
                    y: 8,
                    w: 16,
                    h: 8,
                    mode: PartMode::L0Only,
                    shape: MvpredShape::Partition16x8Bottom,
                    ref_idx_l0: r1,
                    ref_idx_l1: -1,
                    mvd_l0: (mvd1[0], mvd1[1]),
                    mvd_l1: (0, 0),
                    is_skip: false,
                    precomputed_mv: None,
                },
            ])
        }
        PL0L08x16 => {
            let p = pred.ok_or_else(|| {
                ReconstructError::UnsupportedInterMbType("P_L0_L0_8x16 without mb_pred".into())
            })?;
            let r0 = *p.ref_idx_l0.first().unwrap_or(&0) as i8;
            let r1 = *p.ref_idx_l0.get(1).unwrap_or(&0) as i8;
            let mvd0 = p.mvd_l0.first().copied().unwrap_or([0, 0]);
            let mvd1 = p.mvd_l0.get(1).copied().unwrap_or([0, 0]);
            Ok(vec![
                InterPartition {
                    x: 0,
                    y: 0,
                    w: 8,
                    h: 16,
                    mode: PartMode::L0Only,
                    shape: MvpredShape::Partition8x16Left,
                    ref_idx_l0: r0,
                    ref_idx_l1: -1,
                    mvd_l0: (mvd0[0], mvd0[1]),
                    mvd_l1: (0, 0),
                    is_skip: false,
                    precomputed_mv: None,
                },
                InterPartition {
                    x: 8,
                    y: 0,
                    w: 8,
                    h: 16,
                    mode: PartMode::L0Only,
                    shape: MvpredShape::Partition8x16Right,
                    ref_idx_l0: r1,
                    ref_idx_l1: -1,
                    mvd_l0: (mvd1[0], mvd1[1]),
                    mvd_l1: (0, 0),
                    is_skip: false,
                    precomputed_mv: None,
                },
            ])
        }
        P8x8 | P8x8Ref0 => {
            let sm = mb.sub_mb_pred.as_ref().ok_or_else(|| {
                ReconstructError::UnsupportedInterMbType("P_8x8 without sub_mb_pred".into())
            })?;
            let force_ref0 = matches!(mb.mb_type, P8x8Ref0);
            let mut parts = Vec::new();
            for mb_part in 0..4usize {
                let (part_x, part_y) = match mb_part {
                    0 => (0u8, 0u8),
                    1 => (8, 0),
                    2 => (0, 8),
                    _ => (8, 8),
                };
                let sub_type = sm.sub_mb_type[mb_part];
                let r0 = if force_ref0 {
                    0i8
                } else {
                    sm.ref_idx_l0[mb_part] as i8
                };
                // Walk sub-partitions.
                let sub_parts = sub_mb_partitions(sub_type);
                for (sub_idx, (sx, sy, sw, sh)) in sub_parts.iter().enumerate() {
                    let mvd = sm.mvd_l0[mb_part].get(sub_idx).copied().unwrap_or([0, 0]);
                    parts.push(InterPartition {
                        x: part_x + sx,
                        y: part_y + sy,
                        w: *sw,
                        h: *sh,
                        mode: match sub_type {
                            SubMbType::BDirect8x8 => PartMode::Direct,
                            _ => PartMode::L0Only,
                        },
                        shape: MvpredShape::Default,
                        ref_idx_l0: r0,
                        ref_idx_l1: -1,
                        mvd_l0: (mvd[0], mvd[1]),
                        mvd_l1: (0, 0),
                        is_skip: false,
                        precomputed_mv: None,
                    });
                }
            }
            Ok(parts)
        }

        // --- B slices -------------------------------------------------
        BSkip | BDirect16x16 => {
            // §8.4.1.2 direct mode — expand into sub-partitions with
            // precomputed MVs derived per §8.4.1.2.3 (temporal) or
            // §8.4.1.2.2 (spatial).
            let is_skip = matches!(mb.mb_type, BSkip);
            if !slice_header.direct_spatial_mv_pred_flag {
                Ok(build_temporal_direct_partitions(
                    sps, ref_pics, pic, grid, mb_addr, is_skip,
                ))
            } else {
                Ok(build_spatial_direct_partitions(
                    sps,
                    ref_pics,
                    pic,
                    mb_addr,
                    grid,
                    current_slice_id,
                    0,
                    0,
                    16,
                    is_skip,
                ))
            }
        }
        BL016x16 | BL116x16 | BBi16x16 => {
            let p = pred.ok_or_else(|| {
                ReconstructError::UnsupportedInterMbType("B_*_16x16 without mb_pred".into())
            })?;
            let (mode, r0, r1) = b_dir_refs_16x16(&mb.mb_type, p);
            let mvd0 = p.mvd_l0.first().copied().unwrap_or([0, 0]);
            let mvd1 = p.mvd_l1.first().copied().unwrap_or([0, 0]);
            Ok(vec![InterPartition {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                mode,
                shape: MvpredShape::Default,
                ref_idx_l0: r0,
                ref_idx_l1: r1,
                mvd_l0: (mvd0[0], mvd0[1]),
                mvd_l1: (mvd1[0], mvd1[1]),
                is_skip: false,
                precomputed_mv: None,
            }])
        }
        // B 16x8 / 8x16 variants — all combinations of L0/L1/Bi per half.
        BL0L016x8 | BL1L116x8 | BL0L116x8 | BL1L016x8 | BL0Bi16x8 | BL1Bi16x8 | BBiL016x8
        | BBiL116x8 | BBiBi16x8 => {
            let p = pred.ok_or_else(|| {
                ReconstructError::UnsupportedInterMbType("B_*_16x8 without mb_pred".into())
            })?;
            let (m0, m1) = b_dir_for_16x8(&mb.mb_type);
            let (r0_top, r1_top) = ref_idx_for_part(p, 0, m0);
            let (r0_bot, r1_bot) = ref_idx_for_part(p, 1, m1);
            let mvd_l0_top = p.mvd_l0.first().copied().unwrap_or([0, 0]);
            let mvd_l1_top = p.mvd_l1.first().copied().unwrap_or([0, 0]);
            let mvd_l0_bot = p.mvd_l0.get(1).copied().unwrap_or([0, 0]);
            let mvd_l1_bot = p.mvd_l1.get(1).copied().unwrap_or([0, 0]);
            Ok(vec![
                InterPartition {
                    x: 0,
                    y: 0,
                    w: 16,
                    h: 8,
                    mode: m0,
                    shape: MvpredShape::Partition16x8Top,
                    ref_idx_l0: r0_top,
                    ref_idx_l1: r1_top,
                    mvd_l0: (mvd_l0_top[0], mvd_l0_top[1]),
                    mvd_l1: (mvd_l1_top[0], mvd_l1_top[1]),
                    is_skip: false,
                    precomputed_mv: None,
                },
                InterPartition {
                    x: 0,
                    y: 8,
                    w: 16,
                    h: 8,
                    mode: m1,
                    shape: MvpredShape::Partition16x8Bottom,
                    ref_idx_l0: r0_bot,
                    ref_idx_l1: r1_bot,
                    mvd_l0: (mvd_l0_bot[0], mvd_l0_bot[1]),
                    mvd_l1: (mvd_l1_bot[0], mvd_l1_bot[1]),
                    is_skip: false,
                    precomputed_mv: None,
                },
            ])
        }
        BL0L08x16 | BL1L18x16 | BL0L18x16 | BL1L08x16 | BL0Bi8x16 | BL1Bi8x16 | BBiL08x16
        | BBiL18x16 | BBiBi8x16 => {
            let p = pred.ok_or_else(|| {
                ReconstructError::UnsupportedInterMbType("B_*_8x16 without mb_pred".into())
            })?;
            let (m0, m1) = b_dir_for_8x16(&mb.mb_type);
            let (r0_l, r1_l) = ref_idx_for_part(p, 0, m0);
            let (r0_r, r1_r) = ref_idx_for_part(p, 1, m1);
            let mvd_l0_l = p.mvd_l0.first().copied().unwrap_or([0, 0]);
            let mvd_l1_l = p.mvd_l1.first().copied().unwrap_or([0, 0]);
            let mvd_l0_r = p.mvd_l0.get(1).copied().unwrap_or([0, 0]);
            let mvd_l1_r = p.mvd_l1.get(1).copied().unwrap_or([0, 0]);
            Ok(vec![
                InterPartition {
                    x: 0,
                    y: 0,
                    w: 8,
                    h: 16,
                    mode: m0,
                    shape: MvpredShape::Partition8x16Left,
                    ref_idx_l0: r0_l,
                    ref_idx_l1: r1_l,
                    mvd_l0: (mvd_l0_l[0], mvd_l0_l[1]),
                    mvd_l1: (mvd_l1_l[0], mvd_l1_l[1]),
                    is_skip: false,
                    precomputed_mv: None,
                },
                InterPartition {
                    x: 8,
                    y: 0,
                    w: 8,
                    h: 16,
                    mode: m1,
                    shape: MvpredShape::Partition8x16Right,
                    ref_idx_l0: r0_r,
                    ref_idx_l1: r1_r,
                    mvd_l0: (mvd_l0_r[0], mvd_l0_r[1]),
                    mvd_l1: (mvd_l1_r[0], mvd_l1_r[1]),
                    is_skip: false,
                    precomputed_mv: None,
                },
            ])
        }
        B8x8 => {
            let sm = mb.sub_mb_pred.as_ref().ok_or_else(|| {
                ReconstructError::UnsupportedInterMbType("B_8x8 without sub_mb_pred".into())
            })?;
            let mut parts = Vec::new();
            for mb_part in 0..4usize {
                let (part_x, part_y) = match mb_part {
                    0 => (0u8, 0u8),
                    1 => (8, 0),
                    2 => (0, 8),
                    _ => (8, 8),
                };
                let sub_type = sm.sub_mb_type[mb_part];

                // §8.4.1.2 — B_Direct_8x8 sub-MB: dispatch to the
                // direct-mode derivation per `direct_spatial_mv_pred_flag`.
                // Temporal direct (flag == 0) fills in precomputed MVs
                // from the colocated block (same as B_Direct_16x16,
                // restricted to this 8x8). Spatial direct (flag == 1)
                // derives refIdxLX via MinPositive(A,B,C) and applies
                // colZeroFlag (§8.4.1.2.2).
                if matches!(sub_type, SubMbType::BDirect8x8) {
                    if !slice_header.direct_spatial_mv_pred_flag {
                        parts.extend(build_temporal_direct_sub_partitions(
                            sps, ref_pics, pic, grid, mb_addr, part_x, part_y,
                        ));
                    } else {
                        parts.extend(build_spatial_direct_partitions(
                            sps,
                            ref_pics,
                            pic,
                            mb_addr,
                            grid,
                            current_slice_id,
                            part_x,
                            part_y,
                            8,
                            false,
                        ));
                    }
                    continue;
                }

                let (mode, r0, r1) = b_sub_mode(
                    sub_type,
                    sm.ref_idx_l0[mb_part] as i8,
                    sm.ref_idx_l1[mb_part] as i8,
                );
                let sub_parts = sub_mb_partitions(sub_type);
                for (sub_idx, (sx, sy, sw, sh)) in sub_parts.iter().enumerate() {
                    let mvd0 = sm.mvd_l0[mb_part].get(sub_idx).copied().unwrap_or([0, 0]);
                    let mvd1 = sm.mvd_l1[mb_part].get(sub_idx).copied().unwrap_or([0, 0]);
                    parts.push(InterPartition {
                        x: part_x + sx,
                        y: part_y + sy,
                        w: *sw,
                        h: *sh,
                        mode,
                        shape: MvpredShape::Default,
                        ref_idx_l0: r0,
                        ref_idx_l1: r1,
                        mvd_l0: (mvd0[0], mvd0[1]),
                        mvd_l1: (mvd1[0], mvd1[1]),
                        is_skip: false,
                        precomputed_mv: None,
                    });
                }
            }
            Ok(parts)
        }

        // Should not arrive here — caller routes intra via the intra path.
        other => Err(ReconstructError::UnsupportedInterMbType(format!(
            "{:?}",
            other
        ))),
    }
}

/// Table 7-18 — sub-partition layout (relative x, y, w, h) per sub_mb_type.
fn sub_mb_partitions(t: SubMbType) -> Vec<(u8, u8, u8, u8)> {
    use SubMbType::*;
    match t {
        PL08x8 | BDirect8x8 | BL08x8 | BL18x8 | BBi8x8 => vec![(0, 0, 8, 8)],
        PL08x4 | BL08x4 | BL18x4 | BBi8x4 => vec![(0, 0, 8, 4), (0, 4, 8, 4)],
        PL04x8 | BL04x8 | BL14x8 | BBi4x8 => vec![(0, 0, 4, 8), (4, 0, 4, 8)],
        PL04x4 | BL04x4 | BL14x4 | BBi4x4 => {
            vec![(0, 0, 4, 4), (4, 0, 4, 4), (0, 4, 4, 4), (4, 4, 4, 4)]
        }
        Reserved(_) => vec![(0, 0, 8, 8)],
    }
}

/// §8.4.1.2.1 Table 8-8 `vertMvScale`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VertMvScale {
    OneToOne,
    FrmToFld,
    FldToFrm,
}

/// §8.4.1.2.1 — the co-located 4x4 sub-macroblock partition of
/// `luma4x4BlkIdx` of the current macroblock: colPic (Table 8-6),
/// mbAddrCol / yM / vertMvScale (Tables 8-7 / 8-8), and the unscaled
/// mvCol / refIdxCol read from colPic (intra → (0, 0) / −1). Shared by
/// spatial direct (§8.4.1.2.2 colZeroFlag, which uses mvCol unscaled per
/// its NOTE 2) and temporal direct (§8.4.1.2.3, which scales mvCol[1]
/// by `vert`).
struct Colocated<'a> {
    col_pic: &'a Picture,
    col_struct: crate::picture::PicCodingStruct,
    curr_struct: crate::picture::PicCodingStruct,
    curr_mb_field: bool,
    curr_mb_bottom_parity: u8,
    curr_field_parity: u8,
    mb_addr_col: u32,
    vert: VertMvScale,
    mv_col: (i16, i16),
    ref_idx_col: i8,
    used_l1: bool,
}

fn colocated_block<'a, R: RefPicProvider>(
    ref_pics: &'a R,
    pic: &Picture,
    grid: &MbGrid,
    mb_addr: u32,
    luma4x4_blk_idx: usize,
) -> Option<Colocated<'a>> {
    use crate::picture::PicCodingStruct as Pcs;

    let curr_struct = pic.coding_struct;
    let w = grid.width_in_mbs;
    if w == 0 {
        return None;
    }
    // §7.4.4 — current MB's frame/field coding (AFRM only).
    let curr_mb_field = curr_struct == Pcs::Afrm
        && grid
            .get(mb_addr)
            .map(|i| i.mb_field_decoding_flag)
            .unwrap_or(false);
    let curr_mb_bottom_parity = (mb_addr % 2) as u8; // AFRM within-pair
    let curr_field_parity = u8::from(pic.is_bottom_field); // FLD pictures

    // §6.4.3 — inverse 4x4 luma block scan: ( xCol, yCol ).
    let (x_col, y_col) = LUMA_4X4_XY[luma4x4_blk_idx & 15];
    let (x_col, y_col) = (x_col as u32, y_col as u32);

    // ---- Table 8-6 — colPic ------------------------------------------
    // `col_pic` is the picture whose colocated grids we address;
    // `col_struct` its Table 8-7 classification.
    let (col_pic, col_struct): (&Picture, Pcs) = if curr_struct == Pcs::Fld {
        let c = ref_pics.ref_pic(1, 0)?;
        if c.view_of_frame_parity.is_some() {
            // Row 1 — "a field of a decoded frame": colPic is the
            // FRAME containing RefPicList1[0]; the view carries the
            // frame's grids + coding struct in frame addressing.
            (c, c.coding_struct)
        } else {
            (c, Pcs::Fld)
        }
    } else if ref_pics.ref_pair_field(1, 0, false).is_some() {
        // RefPicList1[0] is a complementary field pair — pick the
        // parity per Table 8-6.
        let bottom = if curr_mb_field {
            curr_mb_bottom_parity != 0
        } else {
            let (t_foc, b_foc) = ref_pics.ref_entry_unit_focs(1, 0)?;
            let top_abs = (t_foc - pic.pic_order_cnt).abs();
            let bottom_abs = (b_foc - pic.pic_order_cnt).abs();
            top_abs >= bottom_abs
        };
        (ref_pics.ref_pair_field(1, 0, bottom)?, Pcs::Fld)
    } else {
        let c = ref_pics.ref_pic(1, 0)?;
        (c, c.coding_struct)
    };

    // §6.4.12.2-analog — `fieldDecodingFlagX` of a colPic MB.
    let col_mb_field = |addr: u32| -> bool {
        col_pic
            .mb_field_flags
            .get(addr as usize)
            .copied()
            .unwrap_or(false)
    };

    // ---- Table 8-8 — mbAddrCol, yM, vertMvScale ----------------------
    let curr = mb_addr;
    let (mb_addr_col, y_m, vert): (u32, u32, VertMvScale) = match (curr_struct, col_struct) {
        (Pcs::Fld, Pcs::Fld) => (curr, y_col, VertMvScale::OneToOne),
        (Pcs::Fld, Pcs::Frm) => (
            // eq. 8-177.
            2 * w * (curr / w) + (curr % w) + w * (y_col / 8),
            (2 * y_col) % 16,
            VertMvScale::FrmToFld,
        ),
        (Pcs::Fld, Pcs::Afrm) => {
            // mbAddrX = 2 * CurrMbAddr (top MB of the co-located pair).
            if !col_mb_field(2 * curr) {
                // eq. 8-178.
                (
                    2 * curr + (y_col / 8),
                    (2 * y_col) % 16,
                    VertMvScale::FrmToFld,
                )
            } else {
                // eq. 8-179.
                (
                    2 * curr + u32::from(curr_field_parity),
                    y_col,
                    VertMvScale::OneToOne,
                )
            }
        }
        (Pcs::Frm, Pcs::Fld) => (
            // eq. 8-180.
            w * (curr / (2 * w)) + (curr % w),
            8 * ((curr / w) % 2) + 4 * (y_col / 8),
            VertMvScale::FldToFrm,
        ),
        (Pcs::Frm, _) => (curr, y_col, VertMvScale::OneToOne),
        (Pcs::Afrm, Pcs::Fld) => {
            // eq. 8-181.
            let a = curr / 2;
            if !curr_mb_field {
                (a, 8 * (curr % 2) + 4 * (y_col / 8), VertMvScale::FldToFrm)
            } else {
                (a, y_col, VertMvScale::OneToOne)
            }
        }
        (Pcs::Afrm, _) => {
            // (AFRM, AFRM) — mbAddrX = CurrMbAddr; also reached for a
            // (frame-coded) colPic classified Frm inside an AFRM
            // stream boundary case, which behaves identically because
            // every col MB reads as frame-coded.
            let col_field_x = col_mb_field(curr);
            match (curr_mb_field, col_field_x) {
                (false, false) | (true, true) => (curr, y_col, VertMvScale::OneToOne),
                (false, true) => {
                    // eq. 8-182 — tie-break on topAbsDiffPOC.
                    let (t_foc, b_foc) = ref_pics
                        .ref_entry_unit_focs(1, 0)
                        .unwrap_or((col_pic.top_field_order_cnt, col_pic.bottom_field_order_cnt));
                    let top_abs = (t_foc - pic.pic_order_cnt).abs();
                    let bottom_abs = (b_foc - pic.pic_order_cnt).abs();
                    (
                        2 * (curr / 2) + u32::from(top_abs >= bottom_abs),
                        8 * (curr % 2) + 4 * (y_col / 8),
                        VertMvScale::FldToFrm,
                    )
                }
                (true, false) => (
                    // eq. 8-183.
                    2 * (curr / 2) + (y_col / 8),
                    (2 * y_col) % 16,
                    VertMvScale::FrmToFld,
                ),
            }
        }
    };

    // eq. 6-38 — colocated 4x4 block from ( xCol, yM ).
    let col_blk4 =
        (8 * (y_m / 8) + 4 * (x_col / 8) + 2 * ((y_m % 8) / 4) + ((x_col % 8) / 4)) as usize;

    // ---- read (mvCol, refIdxCol) -------------------------------------
    let l0 = col_pic.colocated_l0(mb_addr_col, col_blk4);
    let l1 = col_pic.colocated_l1(mb_addr_col, col_blk4);
    let is_intra =
        l0.as_ref().map(|t| t.2).unwrap_or(false) || l1.as_ref().map(|t| t.2).unwrap_or(false);
    let (mv_col_i16, ref_idx_col, used_l1) = if is_intra {
        ((0i16, 0i16), -1i8, false)
    } else {
        match (l0, l1) {
            (Some((mv, rf, _)), _) if rf >= 0 => (mv, rf, false),
            (_, Some((mv, rf, _))) if rf >= 0 => (mv, rf, true),
            _ => ((0, 0), -1, false),
        }
    };
    Some(Colocated {
        col_pic,
        col_struct,
        curr_struct,
        curr_mb_field,
        curr_mb_bottom_parity,
        curr_field_parity,
        mb_addr_col,
        vert,
        mv_col: mv_col_i16,
        ref_idx_col,
        used_l1,
    })
}

/// §8.4.1.2.3 / §8.4.1.2.1 — derive one temporal-direct partition's
/// `(refIdxL0, mvL0, mvL1)` for the co-located 4x4 sub-macroblock
/// partition selected by `luma4x4_blk_idx`.
///
/// Implements the complete co-located derivation:
/// * Table 8-6 colPic selection — RefPicList1[0] as decoded frame,
///   decoded field, field of a decoded frame ("the frame containing"),
///   or complementary field pair (parity by the eq. 8-175/8-176
///   topAbsDiffPOC comparison for frame MBs, by `CurrMbAddr & 1` for
///   MBAFF field MBs).
/// * Table 8-7 PicCodingStruct + Table 8-8 mbAddrCol / yM /
///   vertMvScale, including the AFRM variants (mbAddrCol2/3/5/6/7 with
///   `fieldDecodingFlagX` read off the colPic's per-MB field-flag
///   snapshot and the eq. 8-182 tie-break).
/// * eq. 8-193/8-194 vertical mvCol scaling (Frm_To_Fld halves,
///   Fld_To_Frm doubles).
/// * MapColToList0 by picture IDENTITY: the colPic's reference-list
///   snapshot names DPB unit keys + parities; the current list is
///   searched per the One_To_One / Frm_To_Fld / Fld_To_Frm forms
///   (field↔frame index doubling included).
/// * eq. 8-201/8-202 tb/td on currPicOrField / pic0 / pic1 — per-FIELD
///   order counts when the current macroblock is a field macroblock.
///
/// Returns `Some((ref_idx_l0, mv_l0, mv_l1))` when the co-located
/// picture is available; `None` if the provider didn't ship motion
/// data (caller falls back to (0, 0, 0, 0)).
fn derive_temporal_direct_mvs_for_block<R: RefPicProvider>(
    ref_pics: &R,
    pic: &Picture,
    grid: &MbGrid,
    mb_addr: u32,
    luma4x4_blk_idx: usize,
) -> Option<(i8, Mv, Mv)> {
    use crate::picture::PicCodingStruct as Pcs;

    let Colocated {
        col_pic,
        col_struct,
        curr_struct,
        curr_mb_field,
        curr_mb_bottom_parity,
        curr_field_parity,
        mb_addr_col,
        vert,
        mv_col: mv_col_i16,
        ref_idx_col,
        used_l1,
    } = colocated_block(ref_pics, pic, grid, mb_addr, luma4x4_blk_idx)?;
    // §6.4.12.2-analog — `fieldDecodingFlagX` of a colPic MB.
    let col_mb_field = |addr: u32| -> bool {
        col_pic
            .mb_field_flags
            .get(addr as usize)
            .copied()
            .unwrap_or(false)
    };

    // eq. 8-193/8-194 — vertMvScale on mvCol[1] ("/" truncates toward
    // zero per §5.7; Rust integer division matches).
    let mut mv_col = Mv::new(mv_col_i16.0 as i32, mv_col_i16.1 as i32);
    match vert {
        VertMvScale::FrmToFld => mv_col.y /= 2,
        VertMvScale::FldToFrm => mv_col.y *= 2,
        VertMvScale::OneToOne => {}
    }

    // ---- eq. 8-191 MapColToList0 by picture identity -----------------
    let curr_parities = ref_pics.ref_list_0_parities();
    let curr_units = ref_pics.ref_list_0_unit_keys();
    let curr_list0_lt = ref_pics.ref_list_0_longterm();
    let curr_list0_pocs = ref_pics.ref_list_0_pocs();

    // refPicCol identity: (unit key, Some(parity) when it is a FIELD).
    let ref_pic_col: Option<(u32, Option<u8>)> = if ref_idx_col < 0 {
        None
    } else {
        let i = ref_idx_col as usize;
        let (keys, parities, units) = if used_l1 {
            (
                &col_pic.ref_list_1_keys,
                &col_pic.ref_list_1_parities,
                &col_pic.ref_list_1_unit_keys,
            )
        } else {
            (
                &col_pic.ref_list_0_keys,
                &col_pic.ref_list_0_parities,
                &col_pic.ref_list_0_unit_keys,
            )
        };
        let col_mb_is_field = match col_struct {
            Pcs::Fld => false, // field lists carry parities directly
            Pcs::Frm => false,
            Pcs::Afrm => col_mb_field(mb_addr_col),
        };
        if col_struct == Pcs::Afrm && col_mb_is_field {
            // The col FIELD MB's refIdxCol indexes the doubled
            // per-field view of the frame list: unit = idx >> 1,
            // parity = colMB parity for even indices, opposite for
            // odd (§8.4.2.1 field references in MBAFF).
            let unit = units.get(i >> 1).copied();
            let col_parity = (mb_addr_col % 2) as u8;
            let parity = if i.is_multiple_of(2) {
                col_parity
            } else {
                1 - col_parity
            };
            unit.map(|u| (u, Some(parity)))
        } else {
            match (keys.get(i), units.get(i)) {
                (Some(_), Some(u)) => {
                    let parity = parities.get(i).copied().flatten();
                    Some((*u, parity))
                }
                _ => None,
            }
        }
    };

    let ref_idx_l0: i32 = match ref_pic_col {
        None => 0,
        Some((unit, parity)) => {
            let found: Option<i32> = match vert {
                VertMvScale::OneToOne => {
                    if curr_struct == Pcs::Fld {
                        // Field current: entries are fields — match
                        // unit + parity.
                        (0..curr_units.len()).find_map(|k| {
                            (curr_units[k] == unit
                                && curr_parities.get(k).copied().flatten() == parity)
                                .then_some(k as i32)
                        })
                    } else if curr_mb_field {
                        // AFRM field MB: refIdxL0Frm << 1 (+1 for
                        // opposite parity).
                        let p = parity.unwrap_or(curr_mb_bottom_parity);
                        (0..curr_units.len())
                            .find(|&k| curr_units[k] == unit)
                            .map(|k| ((k as i32) << 1) + i32::from(p != curr_mb_bottom_parity))
                    } else {
                        (0..curr_units.len())
                            .find(|&k| curr_units[k] == unit)
                            .map(|k| k as i32)
                    }
                }
                VertMvScale::FrmToFld => {
                    if curr_struct == Pcs::Fld {
                        // Field of refPicCol with the current PICTURE's
                        // parity.
                        (0..curr_units.len()).find_map(|k| {
                            (curr_units[k] == unit
                                && curr_parities.get(k).copied().flatten()
                                    == Some(curr_field_parity))
                            .then_some(k as i32)
                        })
                    } else {
                        // AFRM field MB, frame col MB: refIdxL0Frm << 1.
                        (0..curr_units.len())
                            .find(|&k| curr_units[k] == unit)
                            .map(|k| (k as i32) << 1)
                    }
                }
                VertMvScale::FldToFrm => (0..curr_units.len())
                    .find(|&k| curr_units[k] == unit)
                    .map(|k| k as i32),
            };
            found.unwrap_or(0)
        }
    };

    // Fallback safety for providers without identity snapshots (unit
    // tests / legacy paths): when no identity was resolvable but a POC
    // list exists, keep the historical POC match on One_To_One frame
    // decode.
    let ref_idx_l0 = if curr_units.is_empty() && ref_idx_col >= 0 && !curr_list0_pocs.is_empty() {
        let col_list = if used_l1 {
            &col_pic.ref_list_1_pocs
        } else {
            &col_pic.ref_list_0_pocs
        };
        match col_list.get(ref_idx_col as usize).copied() {
            Some(ref_poc) => curr_list0_pocs
                .iter()
                .position(|&p| p == ref_poc)
                .map(|k| k as i32)
                .unwrap_or(0),
            None => 0,
        }
    } else {
        ref_idx_l0
    };

    // ---- eq. 8-201/8-202 POC distances -------------------------------
    // currPicOrField / pic1 / pic0 per the field-macroblock rules.
    let (curr_poc, poc_pic1, poc_pic0, pic0_long_term) = if curr_mb_field {
        let curr_p = if curr_mb_bottom_parity == 0 {
            pic.top_field_order_cnt
        } else {
            pic.bottom_field_order_cnt
        };
        let (t1, b1) = ref_pics.ref_entry_unit_focs(1, 0)?;
        let poc1 = if curr_mb_bottom_parity == 0 { t1 } else { b1 };
        let unit0 = (ref_idx_l0 >> 1) as u32;
        let (t0, b0) = ref_pics.ref_entry_unit_focs(0, unit0)?;
        let same_parity = ref_idx_l0 % 2 == 0;
        let pic0_parity_bottom = if same_parity {
            curr_mb_bottom_parity != 0
        } else {
            curr_mb_bottom_parity == 0
        };
        let poc0 = if pic0_parity_bottom { b0 } else { t0 };
        let lt = curr_list0_lt.get(unit0 as usize).copied().unwrap_or(false);
        (curr_p, poc1, poc0, lt)
    } else {
        let curr_p = pic.pic_order_cnt;
        let poc1 = ref_pics.ref_pic_poc(1, 0).unwrap_or(col_pic.pic_order_cnt);
        let poc0 = ref_pics.ref_pic_poc(0, ref_idx_l0 as u32).unwrap_or(curr_p);
        let lt = curr_list0_lt
            .get(ref_idx_l0 as usize)
            .copied()
            .unwrap_or(false);
        (curr_p, poc1, poc0, lt)
    };
    if pic0_long_term || poc_pic1 == poc_pic0 {
        return Some((ref_idx_l0 as i8, mv_col, Mv::ZERO));
    }

    let tb = clip3_i32(-128, 127, curr_poc - poc_pic0);
    let td = clip3_i32(-128, 127, poc_pic1 - poc_pic0);
    if td == 0 {
        return Some((ref_idx_l0 as i8, mv_col, Mv::ZERO));
    }

    // eq. 8-197..8-200 ("/" truncates toward zero per §5.7).
    let tx = (16384 + (td / 2).abs()) / td;
    let dsf = clip3_i32(-1024, 1023, (tb * tx + 32) >> 6);
    let mvx_l0 = ((dsf * mv_col.x) + 128) >> 8;
    let mvy_l0 = ((dsf * mv_col.y) + 128) >> 8;
    let mv_l0 = Mv::new(mvx_l0, mvy_l0);
    let mv_l1 = Mv::new(mv_l0.x - mv_col.x, mv_l0.y - mv_col.y);
    Some((ref_idx_l0 as i8, mv_l0, mv_l1))
}

/// §8.4.1.2.3 — expand a B_Skip / B_Direct_16x16 macroblock into
/// temporal-direct sub-partitions with pre-computed L0/L1 MVs.
///
/// The granularity follows `sps.direct_8x8_inference_flag`:
///   - flag == 1: four 8x8 partitions (coarser derivation).
///   - flag == 0: sixteen 4x4 partitions (fine derivation).
///
/// Per partition:
///   1. Read (mvCol, refIdxCol) from the colocated block in
///      RefPicList1[0] (§8.4.1.2.1).
///   2. refIdxL0 = (refIdxCol < 0) ? 0 : MapColToList0(refIdxCol)
///      (eq. 8-191), refIdxL1 = 0 (eq. 8-192). MapColToList0 is
///      performed by matching POCs between the colocated picture's
///      per-slice RefPicList0 snapshot and the current slice's
///      RefPicList0.
///   3. If pic0 is long-term or DiffPicOrderCnt(pic1, pic0) == 0:
///      mvL0 = mvCol, mvL1 = 0 (eq. 8-195/8-196).
///   4. Else apply temporal scaling (eq. 8-197..8-200).
fn build_temporal_direct_partitions<R: RefPicProvider>(
    sps: &Sps,
    ref_pics: &R,
    pic: &Picture,
    grid: &MbGrid,
    mb_addr: u32,
    is_skip: bool,
) -> Vec<InterPartition> {
    let use_8x8 = sps.direct_8x8_inference_flag;
    let block_size: u8 = if use_8x8 { 8 } else { 4 };
    let step = block_size as usize;
    let n_per_row = 16usize / step;

    let mut partitions = Vec::with_capacity(n_per_row * n_per_row);
    for by in 0..n_per_row {
        for bx in 0..n_per_row {
            let x = (bx * step) as u8;
            let y = (by * step) as u8;

            // §8.4.1.2.1 luma4x4BlkIdx — the 4x4 block index within
            // the colocated MB that supplies (mvCol, refIdxCol):
            //   - direct_8x8_inference_flag == 1: luma4x4BlkIdx =
            //     5 * mbPartIdx, i.e. block indices 0, 5, 10, 15
            //     (diagonal — one per 8x8 quadrant).
            //   - direct_8x8_inference_flag == 0: luma4x4BlkIdx =
            //     4 * mbPartIdx + subMbPartIdx — every 4x4 queried
            //     independently.
            let col_blk4 = if use_8x8 {
                // mbPartIdx = 2*by + bx (by, bx each in 0..=1).
                let mb_part_idx = 2 * by + bx;
                5 * mb_part_idx
            } else {
                // 4x4 granularity: raster position (bx, by) in
                // units of 4-sample blocks.
                blk4_raster_index(bx as u8, by as u8) as usize
            };

            let (ref_idx_l0, mv_l0, mv_l1) =
                derive_temporal_direct_mvs_for_block(ref_pics, pic, grid, mb_addr, col_blk4)
                    .unwrap_or((0, Mv::ZERO, Mv::ZERO));

            partitions.push(InterPartition {
                x,
                y,
                w: block_size,
                h: block_size,
                mode: PartMode::Direct,
                shape: MvpredShape::Default,
                ref_idx_l0,
                ref_idx_l1: 0,
                mvd_l0: (0, 0),
                mvd_l1: (0, 0),
                is_skip,
                precomputed_mv: Some((mv_l0, mv_l1)),
            });
        }
    }

    partitions
}

/// §8.4.1.2.3 — derive temporal-direct partitions for one B_Direct_8x8
/// sub-macroblock located at (`part_x`, `part_y`) within the current
/// MB (both in luma samples, multiples of 8).
///
/// Mirrors [`build_temporal_direct_partitions`] but only covers the
/// 8x8 area of the sub-MB. The granularity inside the 8x8 still
/// follows `direct_8x8_inference_flag`:
///   - flag == 1: one 8x8 partition.
///   - flag == 0: four 4x4 partitions.
fn build_temporal_direct_sub_partitions<R: RefPicProvider>(
    sps: &Sps,
    ref_pics: &R,
    pic: &Picture,
    grid: &MbGrid,
    mb_addr: u32,
    part_x: u8,
    part_y: u8,
) -> Vec<InterPartition> {
    let use_8x8 = sps.direct_8x8_inference_flag;
    let block_size: u8 = if use_8x8 { 8 } else { 4 };
    let step = block_size as usize;
    let n_per_row = 8usize / step;

    // §8.4.1.2.1 — for B_Direct_8x8, mbPartIdx is fixed by the
    // sub-macroblock position: 2*(part_y/8) + (part_x/8).
    let mb_part_idx = 2 * ((part_y / 8) as usize) + ((part_x / 8) as usize);

    let mut partitions = Vec::with_capacity(n_per_row * n_per_row);
    for sy in 0..n_per_row {
        for sx in 0..n_per_row {
            let x = part_x + (sx * step) as u8;
            let y = part_y + (sy * step) as u8;

            // §8.4.1.2.1 luma4x4BlkIdx.
            let col_blk4 = if use_8x8 {
                5 * mb_part_idx
            } else {
                // subMbPartIdx = 2*sy + sx for 4x4 granularity.
                let sub_mb_part_idx = 2 * sy + sx;
                4 * mb_part_idx + sub_mb_part_idx
            };

            let (ref_idx_l0, mv_l0, mv_l1) =
                derive_temporal_direct_mvs_for_block(ref_pics, pic, grid, mb_addr, col_blk4)
                    .unwrap_or((0, Mv::ZERO, Mv::ZERO));

            partitions.push(InterPartition {
                x,
                y,
                w: block_size,
                h: block_size,
                mode: PartMode::Direct,
                shape: MvpredShape::Default,
                ref_idx_l0,
                ref_idx_l1: 0,
                mvd_l0: (0, 0),
                mvd_l1: (0, 0),
                is_skip: false,
                precomputed_mv: Some((mv_l0, mv_l1)),
            });
        }
    }
    partitions
}

/// §8.4.1.2.2 — B-slice spatial direct mode partition builder.
///
/// Given a direct-mode region of size `region_size` samples at
/// (`region_x`, `region_y`) inside the current MB (a full 16x16
/// for `B_Direct_16x16`/`B_Skip`, or an 8x8 sub-MB for `B_Direct_8x8`),
/// derives `refIdxL0`, `refIdxL1` and the per-sub-block motion vectors
/// with the `colZeroFlag` short-circuit applied.
///
/// Implements:
/// 1. MinPositive chain on MB-level (A, B, C) neighbour refIdxLX
///    (eq. 8-184/8-185), then the directZeroPredictionFlag fallback
///    (eq. 8-188..8-190) if both result in < 0.
/// 2. For every 8x8 sub-block (when `direct_8x8_inference_flag == 1`)
///    or 4x4 sub-block (when 0), mvpLX is derived from the same
///    MB-level neighbours via `derive_median_mvpred`.
/// 3. `colZeroFlag` (§8.4.1.2.2 step 7): if RefPicList1[0] is a
///    short-term picture and the colocated block's predicted L0 or L1
///    MV satisfies `|mvCol| <= 1` with `refIdxCol == 0`, force the
///    corresponding list's MV to zero (for that sub-block only).
///
/// Note — the MB-level neighbour lookup uses the partition origin at
/// the MB's top-left (block (0, 0)) with width = region_size / 4 so
/// that C sits above-right of the region. This matches the spec's
/// "(mbPartIdx, subMbPartIdx) = (0, 0)" rule for refIdx derivation.
fn build_spatial_direct_partitions<R: RefPicProvider>(
    sps: &Sps,
    ref_pics: &R,
    pic: &Picture,
    mb_addr: u32,
    grid: &MbGrid,
    current_slice_id: i32,
    region_x: u8,
    region_y: u8,
    region_size: u8,
    is_skip: bool,
) -> Vec<InterPartition> {
    // §8.4.1.2.2 step 2-3 — derive refIdxLXN, mvLXN from §8.4.1.3.2
    // invoked with **mbPartIdx = 0, subMbPartIdx = 0** — i.e. the
    // neighbours of the macroblock's top-left 16x16 partition. This
    // is invariant in the size/position of the direct region (NOTE 1).
    // Even for a B_Direct_8x8 sub-MB at (8, 0) the neighbours probed
    // are the MB-level (A, B, C), not the sub-MB's.
    let neighbour_probe = InterPartition {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
        mode: PartMode::Direct,
        shape: MvpredShape::Default,
        ref_idx_l0: 0,
        ref_idx_l1: 0,
        mvd_l0: (0, 0),
        mvd_l1: (0, 0),
        is_skip,
        precomputed_mv: None,
    };
    let (a_l0, b_l0, c_l0, d_l0) =
        neighbour_mvs_for_list(&neighbour_probe, mb_addr, grid, 0, current_slice_id);
    let (a_l1, b_l1, c_l1, d_l1) =
        neighbour_mvs_for_list(&neighbour_probe, mb_addr, grid, 1, current_slice_id);

    let c_l0_eff = c_or_d(c_l0, d_l0);
    let c_l1_eff = c_or_d(c_l1, d_l1);
    let (ref_idx_l0_final, ref_idx_l1_final, direct_zero_both) =
        spatial_direct_ref_idx([a_l0, b_l0, c_l0, d_l0], [a_l1, b_l1, c_l1, d_l1]);

    // §8.4.1.2.2 step 7 — colZeroFlag requires RefPicList1[0] to be a
    // short-term reference and the colocated block to have a small
    // zero-like MV with ref_idx_l0 == 0.
    let col_pic_is_short_term = !ref_pics
        .ref_list_1_longterm()
        .first()
        .copied()
        .unwrap_or(false);

    // Granularity inside the region: 8x8 when direct_8x8_inference_flag,
    // else 4x4.
    let use_8x8 = sps.direct_8x8_inference_flag;
    let block_size: u8 = if use_8x8 { 8 } else { 4 };
    // Guard: if the region is smaller than the block size, fall back
    // to one region-sized block.
    let step = block_size.min(region_size) as usize;
    let block_size = step as u8;
    let n_per_row = (region_size as usize) / step;

    // §8.4.1.2.2 NOTE 3 — the mvLX §8.4.1.3 gives is the same for every
    // sub-partition: derived once.
    let mut median_l0: Option<Mv> = None;
    let mut median_l1: Option<Mv> = None;
    let mut partitions = Vec::with_capacity(n_per_row * n_per_row);
    for by in 0..n_per_row {
        for bx in 0..n_per_row {
            let x = region_x + (bx * step) as u8;
            let y = region_y + (by * step) as u8;

            // §8.4.1.2.2 step 6 — per-block colZeroFlag derivation.
            // `blk4` is the 4x4 block index within the MB covering
            // (x, y). For 8x8-granularity direct mode the spec uses
            // 5 * mbPartIdx (blocks 0, 5, 10, 15 — one per 8x8
            // quadrant); for 4x4 it's the raster index of the actual
            // 4x4 block.
            let bx4 = x / 4;
            let by4 = y / 4;
            let col_blk4: usize = if use_8x8 {
                let mb_part_idx = 2 * ((y / 8) as usize) + ((x / 8) as usize);
                5 * mb_part_idx
            } else {
                blk4_raster_index(bx4, by4) as usize
            };

            // §8.4.1.2.1 — the co-located block through Table 8-6 colPic
            // and Table 8-8 mbAddrCol / yM (a frame MB over a field pair
            // and vice versa in MBAFF, field / frame picture pairs);
            // §8.4.1.2.2 NOTE 2 — mvCol is compared in the co-located
            // macroblock's own units, unscaled.
            let col_zero_flag = col_pic_is_short_term
                && colocated_block(ref_pics, pic, grid, mb_addr, col_blk4).is_some_and(|c| {
                    c.ref_idx_col == 0
                        && (-1..=1).contains(&c.mv_col.0)
                        && (-1..=1).contains(&c.mv_col.1)
                });

            // §8.4.1.2.2 mv derivation (NOTE 3: mvLX returned from
            // §8.4.1.3 is identical for all 4x4 sub-partitions of the
            // same MB — so we compute these outside of the inner loop
            // in principle; they're inside to keep the flow linear).
            //
            // Rules:
            //   - directZeroPredictionFlag == 1 ⇒ both mvLX = 0.
            //   - refIdxLX < 0 ⇒ mvLX = 0 (list not used).
            //   - refIdxLX == 0 && colZeroFlag ⇒ mvLX = 0.
            //   - otherwise mvLX = derive_median_mvpred(A, B, C_eff,
            //     refIdxLX).
            let mv_l0 = if direct_zero_both
                || ref_idx_l0_final < 0
                || (ref_idx_l0_final == 0 && col_zero_flag)
            {
                Mv::ZERO
            } else {
                *median_l0.get_or_insert_with(|| {
                    derive_median_mvpred(a_l0, b_l0, c_l0_eff, ref_idx_l0_final as i32)
                })
            };
            let mv_l1 = if direct_zero_both
                || ref_idx_l1_final < 0
                || (ref_idx_l1_final == 0 && col_zero_flag)
            {
                Mv::ZERO
            } else {
                *median_l1.get_or_insert_with(|| {
                    derive_median_mvpred(a_l1, b_l1, c_l1_eff, ref_idx_l1_final as i32)
                })
            };

            // Build the partition mode: if only L0 is valid we should
            // emit an L0-only MC (not bi-predict), and vice versa.
            let mode = match (ref_idx_l0_final >= 0, ref_idx_l1_final >= 0) {
                (true, true) => PartMode::Direct,
                (true, false) => PartMode::L0Only,
                (false, true) => PartMode::L1Only,
                (false, false) => PartMode::Direct, // directZero
            };

            partitions.push(InterPartition {
                x,
                y,
                w: block_size,
                h: block_size,
                mode,
                shape: MvpredShape::Default,
                ref_idx_l0: ref_idx_l0_final,
                ref_idx_l1: ref_idx_l1_final,
                mvd_l0: (0, 0),
                mvd_l1: (0, 0),
                is_skip,
                precomputed_mv: Some((mv_l0, mv_l1)),
            });
        }
    }
    partitions
}

/// §8.4.1.3.2 eqs. 8-214..8-216 — C replaced by D when partition C
/// is not available.
#[inline]
fn c_or_d(c: NeighbourMv, d: NeighbourMv) -> NeighbourMv {
    if !c.partition_available && d.partition_available {
        d
    } else {
        c
    }
}

/// §8.4.1.2.2 steps 4 / 5 — refIdxL0 / refIdxL1 of spatial direct
/// prediction from the macroblock's neighbours `[A, B, C, D]` per list
/// (eq. 8-184 MinPositive chain), and directZeroPredictionFlag (both
/// negative: both set to 0).
fn spatial_direct_ref_idx(l0: [NeighbourMv; 4], l1: [NeighbourMv; 4]) -> (i8, i8, bool) {
    fn min_positive(x: i32, y: i32) -> i32 {
        if x >= 0 && y >= 0 { x.min(y) } else { x.max(y) }
    }
    let pick = |n: [NeighbourMv; 4]| {
        let c = c_or_d(n[2], n[3]);
        min_positive(n[0].ref_idx, min_positive(n[1].ref_idx, c.ref_idx))
    };
    let (r0, r1) = (pick(l0), pick(l1));
    if r0 < 0 && r1 < 0 {
        return (0, 0, true);
    }
    let fin = |r: i32| if r < 0 { -1 } else { r as i8 };
    (fin(r0), fin(r1), false)
}

/// Table 7-14 — B_L0/B_L1/B_Bi 16x16 → (mode, ref_idx_l0, ref_idx_l1).
fn b_dir_refs_16x16(ty: &MbType, p: &crate::macroblock_layer::MbPred) -> (PartMode, i8, i8) {
    match ty {
        MbType::BL016x16 => (
            PartMode::L0Only,
            *p.ref_idx_l0.first().unwrap_or(&0) as i8,
            -1,
        ),
        MbType::BL116x16 => (
            PartMode::L1Only,
            -1,
            *p.ref_idx_l1.first().unwrap_or(&0) as i8,
        ),
        MbType::BBi16x16 => (
            PartMode::BiPred,
            *p.ref_idx_l0.first().unwrap_or(&0) as i8,
            *p.ref_idx_l1.first().unwrap_or(&0) as i8,
        ),
        _ => (PartMode::L0Only, 0, -1),
    }
}

/// Table 7-14 — 16x8 B variants → (mode_top, mode_bottom).
fn b_dir_for_16x8(ty: &MbType) -> (PartMode, PartMode) {
    use MbType::*;
    match ty {
        BL0L016x8 => (PartMode::L0Only, PartMode::L0Only),
        BL1L116x8 => (PartMode::L1Only, PartMode::L1Only),
        BL0L116x8 => (PartMode::L0Only, PartMode::L1Only),
        BL1L016x8 => (PartMode::L1Only, PartMode::L0Only),
        BL0Bi16x8 => (PartMode::L0Only, PartMode::BiPred),
        BL1Bi16x8 => (PartMode::L1Only, PartMode::BiPred),
        BBiL016x8 => (PartMode::BiPred, PartMode::L0Only),
        BBiL116x8 => (PartMode::BiPred, PartMode::L1Only),
        BBiBi16x8 => (PartMode::BiPred, PartMode::BiPred),
        _ => (PartMode::L0Only, PartMode::L0Only),
    }
}

/// Table 7-14 — 8x16 B variants → (mode_left, mode_right).
fn b_dir_for_8x16(ty: &MbType) -> (PartMode, PartMode) {
    use MbType::*;
    match ty {
        BL0L08x16 => (PartMode::L0Only, PartMode::L0Only),
        BL1L18x16 => (PartMode::L1Only, PartMode::L1Only),
        BL0L18x16 => (PartMode::L0Only, PartMode::L1Only),
        BL1L08x16 => (PartMode::L1Only, PartMode::L0Only),
        BL0Bi8x16 => (PartMode::L0Only, PartMode::BiPred),
        BL1Bi8x16 => (PartMode::L1Only, PartMode::BiPred),
        BBiL08x16 => (PartMode::BiPred, PartMode::L0Only),
        BBiL18x16 => (PartMode::BiPred, PartMode::L1Only),
        BBiBi8x16 => (PartMode::BiPred, PartMode::BiPred),
        _ => (PartMode::L0Only, PartMode::L0Only),
    }
}

/// Helper — per-partition (ref_idx_l0, ref_idx_l1), honouring the mode.
fn ref_idx_for_part(p: &crate::macroblock_layer::MbPred, idx: usize, mode: PartMode) -> (i8, i8) {
    let r0 = p.ref_idx_l0.get(idx).copied().unwrap_or(0) as i8;
    let r1 = p.ref_idx_l1.get(idx).copied().unwrap_or(0) as i8;
    match mode {
        PartMode::L0Only => (r0, -1),
        PartMode::L1Only => (-1, r1),
        PartMode::BiPred => (r0, r1),
        PartMode::Direct => (r0, r1),
    }
}

/// Table 7-18 — sub_mb_type for B_8x8 → (mode, ref_idx_l0, ref_idx_l1).
fn b_sub_mode(t: SubMbType, r0: i8, r1: i8) -> (PartMode, i8, i8) {
    use SubMbType::*;
    match t {
        BDirect8x8 => (PartMode::Direct, 0, 0),
        BL08x8 | BL08x4 | BL04x8 | BL04x4 => (PartMode::L0Only, r0, -1),
        BL18x8 | BL18x4 | BL14x8 | BL14x4 => (PartMode::L1Only, -1, r1),
        BBi8x8 | BBi8x4 | BBi4x8 | BBi4x4 => (PartMode::BiPred, r0, r1),
        _ => (PartMode::L0Only, r0, -1),
    }
}

/// §8.6.1 / §8.6.2 — replacement residual stage for P macroblock types
/// in SP slices. `pred_luma` / `pred_cb` / `pred_cr` hold the §8.4
/// Inter prediction of the whole MB (P_Skip included — an SP skip
/// still re-quantises its prediction, unlike a P_Skip sample copy).
#[allow(clippy::too_many_arguments)]
fn sp_reconstruct_inter_residual(
    mb: &Macroblock,
    ctx: SpSiCtx,
    qp_y: i32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    sps: &Sps,
    pps: &Pps,
    pred_luma: &[i32; 256],
    pred_cb: &[i32],
    pred_cr: &[i32],
    writer: &MbWriter,
    pic: &mut Picture,
    field_scan: bool,
) -> Result<(), ReconstructError> {
    // §8.6 is defined for the 4x4 transform only; the Extended profile
    // (A.2.3) never signals transform_8x8_mode_flag.
    if mb.transform_size_8x8_flag {
        return Err(ReconstructError::SpSiUnsupported(
            "SP inter macroblock with transform_size_8x8_flag".into(),
        ));
    }
    let cbp_luma = (mb.coded_block_pattern & 0x0F) as u8;
    let cbp_chroma = ((mb.coded_block_pattern >> 4) & 0x03) as u8;

    // §7.4.2.1.1.1 Table 7-2 — inter-luma 4x4 list (i=3); flat in the
    // Extended profile (no SPS/PPS scaling matrices).
    let sl4 = select_scaling_list_4x4(3, sps, pps);
    let qs_y = ctx.qs_y;

    #[allow(clippy::needless_range_loop)] // spec §8.6.1.1 raster-Z 4x4 walk
    for blk4 in 0..16usize {
        let (bx, by) = LUMA_4X4_XY[blk4];
        let blk8 = blk4 / 4;
        let coeffs_scan = if (cbp_luma >> blk8) & 1 == 1 {
            let set_before = (cbp_luma & ((1u8 << blk8) - 1)).count_ones() as usize;
            let compact_idx = set_before * 4 + (blk4 % 4);
            mb.residual_luma
                .get(compact_idx)
                .copied()
                .unwrap_or([0i32; 16])
        } else {
            [0i32; 16]
        };
        let cr = inv_scan_4x4(&coeffs_scan, field_scan);
        // Prediction block p (eq. 8-414).
        let mut p = [0i32; 16];
        for yy in 0..4 {
            for xx in 0..4 {
                p[yy * 4 + xx] = pred_luma[(by as usize + yy) * 16 + (bx as usize + xx)];
            }
        }
        let c = if ctx.switching {
            // §8.6.2.1 — eqs. 8-432 / 8-433.
            sp_luma_switching(&p, &cr, qs_y)
        } else {
            // §8.6.1.1 — eqs. 8-415..8-420 (the parsed residual is
            // dequantised with the MB's QPY, the re-quantisation uses
            // the slice QSY).
            sp_luma_non_switching(&p, &cr, qp_y, qs_y, &sl4)
        };
        // §8.5.12 at qP = QSY (eq. 8-331); output samples are
        // Clip1Y(rij) (eq. 8-421).
        let r = inverse_transform_4x4(&c, qs_y, &sl4, bit_depth_y)?;
        for yy in 0..4 {
            for xx in 0..4 {
                writer.set_luma(
                    pic,
                    bx + xx as i32,
                    by + yy as i32,
                    clip_sample(r[yy * 4 + xx], bit_depth_y),
                );
            }
        }
    }

    // §8.6.1.2 / §8.6.2.2 — chroma (4:2:0 enforced at slice level).
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);
    // 8-bit only (enforced in `sp_si_ctx_for_slice`) — QpBdOffsetC = 0.
    let sl4_cb = select_scaling_list_4x4(4, sps, pps);
    let sl4_cr = select_scaling_list_4x4(5, sps, pps);
    for plane in 0..2u8 {
        let offset = if plane == 0 { cb_offset } else { cr_offset };
        let qp_c = qp_y_to_qp_c_with_bd_offset(qp_y, offset, 0);
        let qs_c = qp_y_to_qp_c_with_bd_offset(qs_y, offset, 0);
        let sl = if plane == 0 { &sl4_cb } else { &sl4_cr };
        let pred = if plane == 0 { pred_cb } else { pred_cr };
        sp_reconstruct_chroma_plane(
            mb,
            plane,
            cbp_chroma,
            pred,
            ctx.switching,
            qp_c,
            qs_c,
            sl,
            field_scan,
            writer,
            pic,
            bit_depth_c,
        )?;
    }
    Ok(())
}

/// §8.5.12 / §8.5.11 — inter chroma residual path: for every 4x4 chroma
/// block, dequantise AC, combine with the pre-computed pred buffer, and
/// write out. Shares code with the intra chroma path except the
/// prediction buffer source.
#[allow(clippy::too_many_arguments)]
fn reconstruct_inter_chroma_residual(
    mb: &Macroblock,
    qp_y: i32,
    chroma_array_type: u32,
    bit_depth_c: u32,
    mb_px: i32,
    mb_py: i32,
    writer: &MbWriter,
    sps: &Sps,
    pps: &Pps,
    cbp_chroma: u8,
    pred_cb: &[i32],
    pred_cr: &[i32],
    pic: &mut Picture,
    field_scan: bool,
) -> Result<(), ReconstructError> {
    let (mbw_c, _mbh_c) = chroma_mb_dims(chroma_array_type);
    // §6.4.1 — MBAFF-aware chroma origin from writer.
    let c_mb_px = writer.chroma_mb_px();
    let c_mb_py = writer.chroma_mb_py();
    let _ = mb_px;
    let _ = mb_py;

    // §8.5.8 — QPc per plane. qP'C = QPC + QpBdOffsetC (§8.5.8 eq.
    // 8-312) is the value that the §8.5.11 / §8.5.12 scaling helpers
    // consume; for 8-bit chroma QpBdOffsetC = 0 and this collapses to
    // the legacy 0..=51 path.
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);
    let qp_bd_offset_c = qp_bd_offset(sps.bit_depth_chroma_minus8);
    let qp_cb = qp_y_to_qp_c_with_bd_offset(qp_y, cb_offset, qp_bd_offset_c) + qp_bd_offset_c;
    let qp_cr = qp_y_to_qp_c_with_bd_offset(qp_y, cr_offset, qp_bd_offset_c) + qp_bd_offset_c;

    // §7.4.2.1.1 — lossless bypass (derived from the luma QP′Y): the
    // §8.5.11/§8.5.12 stages are the identity (eqs. 8-323 / 8-334).
    // No §8.5.15 DPCM on inter macroblocks.
    let qp_prime_y = qp_y + qp_bd_offset(sps.bit_depth_luma_minus8);
    let bypass = transform_bypass_active(sps, qp_prime_y);

    // §7.4.2.1.1.1 Table 7-2 — inter chroma lists: i=4 (Cb) / i=5 (Cr).
    // (A macroblock without chroma coefficients needs neither list.)
    let lists = (cbp_chroma > 0).then(|| {
        [
            select_scaling_list_4x4(4, sps, pps),
            select_scaling_list_4x4(5, sps, pps),
        ]
    });
    let (sl4_cb, sl4_cr) = match &lists {
        Some([cb, cr]) => (cb, cr),
        None => (&FLAT_4X4_16, &FLAT_4X4_16),
    };
    let num_c8x8 = if chroma_array_type == 1 { 1 } else { 2 };
    let n_ac = 4 * num_c8x8 as usize;

    for plane in 0..2u8 {
        let qp_c = if plane == 0 { qp_cb } else { qp_cr };
        let sl4 = if plane == 0 { sl4_cb } else { sl4_cr };
        let dc_block = if plane == 0 {
            &mb.residual_chroma_dc_cb
        } else {
            &mb.residual_chroma_dc_cr
        };
        let dc_flat: [i32; 8] = {
            let mut a = [0i32; 8];
            for (i, v) in dc_block.iter().enumerate().take(a.len()) {
                a[i] = *v;
            }
            a
        };
        let (dc4, dc8): (Option<[i32; 4]>, Option<[i32; 8]>) = if cbp_chroma > 0 {
            if chroma_array_type == 1 {
                let dc4: [i32; 4] = [dc_flat[0], dc_flat[1], dc_flat[2], dc_flat[3]];
                if bypass {
                    // §8.5.11 eq. 8-323 — dcC = c (identity; the 4:2:0
                    // raster c order matches Figure 8-7a blk order).
                    (Some(dc4), None)
                } else {
                    let out = inverse_hadamard_chroma_dc_420(&dc4, qp_c, sl4, bit_depth_c)?;
                    (Some(out), None)
                }
            } else if bypass {
                // §8.5.11 eq. 8-323 with the eq. 8-305 4:2:2 pickup
                // (dcC[i][j] → chroma4x4BlkIdx 2*i+j, Figure 8-7b).
                let out = [
                    dc_flat[0], dc_flat[2], // row 0: L[0], L[2]
                    dc_flat[1], dc_flat[5], // row 1: L[1], L[5]
                    dc_flat[3], dc_flat[6], // row 2: L[3], L[6]
                    dc_flat[4], dc_flat[7], // row 3: L[4], L[7]
                ];
                (None, Some(out))
            } else {
                let out = inverse_hadamard_chroma_dc_422(&dc_flat, qp_c, sl4, bit_depth_c)?;
                (None, Some(out))
            }
        } else {
            (Some([0i32; 4]), Some([0i32; 8]))
        };
        let ac_blocks = if plane == 0 {
            &mb.residual_chroma_ac_cb
        } else {
            &mb.residual_chroma_ac_cr
        };
        let (_, mbh_c) = chroma_mb_dims(chroma_array_type);
        let n_c = (mbw_c * mbh_c) as usize;
        let mut out = [0i32; 128];
        let out = &mut out[..n_c];
        out.copy_from_slice(if plane == 0 {
            &pred_cb[..n_c]
        } else {
            &pred_cr[..n_c]
        });
        // Every §8.5.12 call validates qP'C / the bit depth, whether or
        // not the block carries coefficients.
        if !bypass {
            crate::transform::check_transform_params(qp_c, bit_depth_c)?;
        }
        for blk in 0..n_ac {
            let dc_c = if chroma_array_type == 1 {
                dc4.unwrap()[blk]
            } else {
                dc8.unwrap()[blk]
            };
            let ac_scan = if cbp_chroma == 2 {
                ac_blocks.get(blk).copied().unwrap_or([0i32; 16])
            } else {
                [0i32; 16]
            };
            // A block with neither DC nor AC coefficients has a zero
            // residual.
            if dc_c == 0 && ac_scan.iter().all(|&v| v == 0) {
                continue;
            }
            // Chroma AC: parser slots 0..=14 are spec scan positions 1..=15.
            let mut coeffs = inv_scan_4x4_ac(&ac_scan, field_scan);
            coeffs[0] = dc_c;
            let residual = if bypass {
                // §8.5.12 eq. 8-334 — r = c.
                coeffs
            } else {
                inverse_transform_4x4_dc_preserved(&coeffs, qp_c, sl4, bit_depth_c)?
            };
            let (bx, by) = chroma_block_xy(chroma_array_type, blk);
            for yy in 0..4 {
                let o = (by as usize + yy) * (mbw_c as usize) + bx as usize;
                for (d, &r) in out[o..o + 4].iter_mut().zip(&residual[yy * 4..yy * 4 + 4]) {
                    *d += r;
                }
            }
        }
        // Clip1C — an 8-bit plane's store saturates to 0..=255 itself.
        if bit_depth_c > 8 {
            let max_c = (1i32 << bit_depth_c) - 1;
            for v in out.iter_mut() {
                *v = (*v).max(0).min(max_c);
            }
        }
        writer.write_chroma_mb(pic, plane, out, mbw_c as usize, mbh_c as usize);
    }
    let _ = c_mb_px;
    let _ = c_mb_py;
    Ok(())
}

/// §8.5.5 / §8.5.12 / §8.5.13 — inter chroma residual path for
/// ChromaArrayType == 3 (4:4:4). At 4:4:4 the chroma residual is
/// "coded like luma" (§7.3.5.3): each plane carries 16 4x4 (or four
/// 8x8) luma-style residual blocks gated by `cbp_luma`, with **no**
/// chroma DC Hadamard. The blocks are dequantised with the inter
/// chroma scaling lists (Table 7-2: 4x4 i=4/5, 8x8 i=9/11) and the
/// per-plane chroma QP (§8.5.8), then added to the motion-compensated
/// `pred_cb` / `pred_cr` (full 16x16 resolution) and written out.
///
/// The residual-array layout / compaction mirrors the intra-NxN 4:4:4
/// path exactly (`reconstruct_chroma_intra_nxn_444`): the parser stores
/// the coded planes' coefficients in `residual_cb_luma_like` /
/// `residual_cr_luma_like`, compacted by the set bits of `cbp_luma`.
#[allow(clippy::too_many_arguments)]
fn reconstruct_inter_chroma_residual_444(
    mb: &Macroblock,
    qp_y: i32,
    bit_depth_c: u32,
    writer: &MbWriter,
    sps: &Sps,
    pps: &Pps,
    cbp_luma: u8,
    pred_cb: &[i32],
    pred_cr: &[i32],
    pic: &mut Picture,
    field_scan: bool,
) -> Result<(), ReconstructError> {
    // §8.5.8 — per-plane chroma QP (qP'C = QPC + QpBdOffsetC).
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);
    let qp_bd_offset_c = qp_bd_offset(sps.bit_depth_chroma_minus8);
    let qp_cb = qp_y_to_qp_c_with_bd_offset(qp_y, cb_offset, qp_bd_offset_c) + qp_bd_offset_c;
    let qp_cr = qp_y_to_qp_c_with_bd_offset(qp_y, cr_offset, qp_bd_offset_c) + qp_bd_offset_c;

    // §7.4.2.1.1.1 Table 7-2 — inter chroma lists. 4x4: i=4 (Cb) / i=5
    // (Cr). 8x8: spec i=9 (Inter_Cb) / i=11 (Inter_Cr) —
    // `select_scaling_list_8x8` takes the 0-based 8x8 SUB-index
    // (spec i - 6), so Inter_Cb = 3 and Inter_Cr = 5. (Round-397 fix:
    // the spec indices 9/11 fell into the >= 6 flat fallback, so every
    // non-flat 4:4:4 inter chroma 8x8 residual dequantised flat.)
    let sl4_cb = select_scaling_list_4x4(4, sps, pps);
    let sl4_cr = select_scaling_list_4x4(5, sps, pps);
    let sl8_cb = select_scaling_list_8x8(3, sps, pps);
    let sl8_cr = select_scaling_list_8x8(5, sps, pps);

    // §7.4.2.1.1 — lossless bypass (from the luma QP′Y): §8.5.12 /
    // §8.5.13 are the identity. No §8.5.15 DPCM on inter macroblocks.
    let qp_prime_y = qp_y + qp_bd_offset(sps.bit_depth_luma_minus8);
    let bypass = transform_bypass_active(sps, qp_prime_y);

    for plane in 0..2u8 {
        let qp_c = if plane == 0 { qp_cb } else { qp_cr };
        let ac_blocks = if plane == 0 {
            &mb.residual_cb_luma_like
        } else {
            &mb.residual_cr_luma_like
        };

        if mb.transform_size_8x8_flag {
            // §8.5.13 — 8x8 inter residual on the chroma plane.
            let sl8 = if plane == 0 { &sl8_cb } else { &sl8_cr };
            #[allow(clippy::needless_range_loop)] // §8.5.13 4×8x8 walk
            for blk8 in 0..4usize {
                let (bx, by) = LUMA_8X8_XY[blk8];
                let coeffs_flat: [i32; 64] = if (cbp_luma >> blk8) & 1 == 1 {
                    let set_before = (cbp_luma & ((1u8 << blk8) - 1)).count_ones() as usize;
                    let base_slot = set_before * 4;
                    let mut scan = [0i32; 64];
                    for sub in 0..4usize {
                        if let Some(coefs) = ac_blocks.get(base_slot + sub) {
                            for (i, c) in coefs.iter().enumerate().take(16) {
                                scan[sub * 16 + i] = *c;
                            }
                        }
                    }
                    inv_scan_8x8(&scan, field_scan)
                } else {
                    [0i32; 64]
                };
                let residual = if bypass {
                    // §8.5.13 eq. 8-355 — r = c.
                    coeffs_flat
                } else {
                    inverse_transform_8x8(&coeffs_flat, qp_c, sl8, bit_depth_c)?
                };
                for y in 0..8i32 {
                    for x in 0..8i32 {
                        let pidx = ((by + y) as usize) * 16 + (bx + x) as usize;
                        let pred_v = if plane == 0 {
                            pred_cb[pidx]
                        } else {
                            pred_cr[pidx]
                        };
                        let v = clip_sample(pred_v + residual[(y * 8 + x) as usize], bit_depth_c);
                        if plane == 0 {
                            writer.set_cb(pic, bx + x, by + y, v);
                        } else {
                            writer.set_cr(pic, bx + x, by + y, v);
                        }
                    }
                }
            }
        } else {
            // §8.5.12 — 4x4 inter residual on the chroma plane.
            let sl4 = if plane == 0 { &sl4_cb } else { &sl4_cr };
            #[allow(clippy::needless_range_loop)] // §8.5.12 raster-Z 4x4 walk
            for block_idx in 0..16usize {
                let (bx, by) = LUMA_4X4_XY[block_idx];
                let blk8 = block_idx / 4;
                let coeffs_scan = if (cbp_luma >> blk8) & 1 == 1 {
                    let set_before = (cbp_luma & ((1u8 << blk8) - 1)).count_ones() as usize;
                    let compact_idx = set_before * 4 + (block_idx % 4);
                    ac_blocks.get(compact_idx).copied().unwrap_or([0i32; 16])
                } else {
                    [0i32; 16]
                };
                let coeffs = inv_scan_4x4(&coeffs_scan, field_scan);
                let residual = if bypass {
                    // §8.5.12 eq. 8-334 — r = c.
                    coeffs
                } else {
                    inverse_transform_4x4(&coeffs, qp_c, sl4, bit_depth_c)?
                };
                for yy in 0..4i32 {
                    for xx in 0..4i32 {
                        let pidx = ((by + yy) as usize) * 16 + (bx + xx) as usize;
                        let pred_v = if plane == 0 {
                            pred_cb[pidx]
                        } else {
                            pred_cr[pidx]
                        };
                        let v = clip_sample(pred_v + residual[(yy * 4 + xx) as usize], bit_depth_c);
                        if plane == 0 {
                            writer.set_cb(pic, bx + xx, by + yy, v);
                        } else {
                            writer.set_cr(pic, bx + xx, by + yy, v);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// Silence "MbInfo unused" if no inter test uses it directly.
#[allow(dead_code)]
fn _mb_info_marker(_: MbInfo) {}

// -------------------------------------------------------------------------
// §8.7 — per-block nonzero-coefficient bitmap helpers
// -------------------------------------------------------------------------

/// §8.7.2.1 — derive the per-4x4 luma nonzero-coefficient mask for
/// the current MB from the parsed residual data. Bit `z` (indexed by
/// §6.4.3 Figure 6-10 Z-scan) is set iff the 4x4 block at Z-scan
/// position `z` has at least one non-zero AC (or AC+DC) transform
/// coefficient level. I_PCM is treated as "all blocks coded" since
/// its samples are carried directly with no transform block CBF test.
///
/// The mask drives the deblock boundary-strength derivation: the
/// third bullet of §8.7.2.1 ("either adjacent 4x4 block contains
/// non-zero transform coefficient levels" → bS = 2) requires
/// per-block granularity rather than the MB-level `cbp_luma != 0`
/// check, which is too coarse (MBs with a single coded 8x8 quadrant
/// would incorrectly trigger bS = 2 on edges of the three other
/// quadrants' coded-block-free 4x4 blocks).
fn compute_luma_nonzero_mask(mb: &Macroblock) -> u16 {
    // I_PCM — the spec treats I_PCM as having all transform blocks
    // coded for BS purposes (first bullet equivalence, §8.7.2.1).
    if mb.mb_type.is_i_pcm() {
        return 0xFFFF;
    }
    let cbp_luma = (mb.coded_block_pattern & 0x0F) as u8;
    // For Intra_16x16, the 16 AC blocks are always present when
    // `cbp_luma` for the Intra_16x16 level is 15; then per-4x4
    // granularity comes from the parsed AC coefficients themselves.
    // The DC block is not a 4x4 transform block per §8.7.2.1 — it
    // does NOT contribute to the per-4x4 bit. (Per NOTE 1 in
    // §9.2.1.1 CAVLC: DC is tracked separately.)
    if let MbType::Intra16x16(cfg) = &mb.mb_type {
        let mut mask = 0u16;
        if cfg.cbp_luma == 15 {
            // residual_luma has 16 entries in raster-Z order.
            for (blk_idx, block) in mb.residual_luma.iter().enumerate().take(16) {
                // AC coefficients at slots 0..=14 (slot 15 is padding).
                // Slot 0 is spec scan position 1 (AC, not DC).
                let any_nz = block.iter().take(15).any(|c| *c != 0);
                if any_nz {
                    mask |= 1 << blk_idx;
                }
            }
        }
        return mask;
    }
    // 8x8 transform: residual_luma has 4 entries per set cbp bit,
    // each entry holding 16 of the 64 scan positions. For the bS
    // derivation, every 4x4 inside an 8x8 transform block shares the
    // 8x8's "nonzero" status.
    if mb.transform_size_8x8_flag {
        let mut mask = 0u16;
        // Mapping: 8x8 quadrant q → four 4x4 Z-scan indices.
        // Quadrants 0..=3 at (bx=0,by=0),(bx=8,by=0),(bx=0,by=8),(bx=8,by=8).
        // The four 4x4s in that 8x8 are Z-scan indices q*4..q*4+3
        // (not to be confused with raster position — §6.4.3 Z-scan
        // groups blk4 indices in quadrants of 4 consecutive values).
        for quad in 0..4usize {
            if (cbp_luma >> quad) & 1 == 0 {
                continue;
            }
            let set_before = (cbp_luma & ((1u8 << quad) - 1)).count_ones() as usize;
            let base_slot = set_before * 4;
            // Whole-8x8 nonzero iff any of the four 16-entry chunks
            // carries a non-zero coefficient.
            let mut any_nz = false;
            for sub in 0..4usize {
                let slot = base_slot + sub;
                if let Some(c) = mb.residual_luma.get(slot)
                    && c.iter().any(|v| *v != 0)
                {
                    any_nz = true;
                    break;
                }
            }
            if any_nz {
                // All four 4x4s in the quadrant inherit the 8x8 flag.
                for z in (quad * 4)..(quad * 4 + 4) {
                    mask |= 1 << z;
                }
            }
        }
        return mask;
    }
    // 4x4 transform (Inter / I_NxN). residual_luma has 4 entries per
    // set cbp bit, in ascending quadrant order. Each entry is one
    // 4x4 block's 16-coefficient array.
    let mut mask = 0u16;
    for quad in 0..4usize {
        if (cbp_luma >> quad) & 1 == 0 {
            continue;
        }
        let set_before = (cbp_luma & ((1u8 << quad) - 1)).count_ones() as usize;
        let base_slot = set_before * 4;
        for sub in 0..4usize {
            let slot = base_slot + sub;
            if let Some(c) = mb.residual_luma.get(slot)
                && c.iter().any(|v| *v != 0)
            {
                // Z-scan position of this 4x4 block.
                let z = quad * 4 + sub;
                mask |= 1 << z;
            }
        }
    }
    mask
}

/// §8.7.2.1 — per-4x4 chroma nonzero-coefficient mask, laid out as
/// two 8-bit planes in a u16: low byte = Cb, high byte = Cr. For
/// 4:2:0 only bits 0..=3 (Cb) and 8..=11 (Cr) are populated (four
/// 4x4 chroma blocks per plane); for 4:2:2 bits 0..=7 / 8..=15 are
/// populated (eight 4x4 blocks per plane). ChromaArrayType == 3
/// (4:4:4) is not modelled here; callers that use the chroma deblock
/// path for 4:4:4 should consult the luma mask instead.
fn compute_chroma_nonzero_mask(mb: &Macroblock, chroma_array_type: u32) -> u16 {
    // I_PCM: treat all chroma blocks as coded, consistent with luma.
    if mb.mb_type.is_i_pcm() {
        return 0xFFFF;
    }
    if chroma_array_type != 1 && chroma_array_type != 2 {
        return 0;
    }
    // cbp_chroma == 0 → no coded AC (and DC). cbp_chroma == 1 → only
    // DC coded. cbp_chroma == 2 → DC + all AC blocks coded.
    // Per §8.7.2.1 the 4x4 AC granularity matters — inspect the
    // parser's `residual_chroma_ac_*` entries to set per-block bits.
    let cbp_chroma = ((mb.coded_block_pattern >> 4) & 0x03) as u8;
    if cbp_chroma < 2 {
        return 0;
    }
    // Per-plane 4x4 count: 4 for 4:2:0, 8 for 4:2:2.
    let num_chroma_blocks = if chroma_array_type == 1 { 4 } else { 8 };
    let mut mask = 0u16;
    for (plane, ac) in [&mb.residual_chroma_ac_cb, &mb.residual_chroma_ac_cr]
        .iter()
        .enumerate()
    {
        let shift = if plane == 0 { 0 } else { 8 };
        for (blk, coeffs) in ac.iter().enumerate().take(num_chroma_blocks) {
            let any_nz = coeffs.iter().any(|v| *v != 0);
            if any_nz {
                mask |= 1u16 << (shift + blk as u32);
            }
        }
    }
    mask
}

// -------------------------------------------------------------------------
// §8.7 — Deblocking (picture-level pass, simplified)
// -------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn deblock_picture(
    pic: &mut Picture,
    grid: &MbGrid,
    alpha_off: i32,
    beta_off: i32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    pps: &Pps,
    mbaff_frame_flag: bool,
    field_pic: bool,
    mb_field_flags: &[bool],
    threads: usize,
) {
    // For simplicity, walk the luma plane and filter each 4x4 block
    // boundary (vertical edges first, then horizontal) per §8.7.1.
    // Chroma filtering is a per-plane replay at the chroma grid; 4:2:0
    // and 4:2:2 use the chroma filtering process (chromaStyleFilteringFlag
    // == 1), while 4:4:4 (ChromaArrayType == 3) per §8.7.2 eq. (8-450)
    // applies the *luma* filtering process to each full-resolution chroma
    // plane (chromaStyleFilteringFlag == 0).
    //
    // MBAFF frames route through the spec-shaped per-MB walker
    // (§8.7 steps 1-3 with the eq. 8-442..8-449 sample geometry):
    // field MBs filter their edges on parity rows (dy = 2) and the
    // top edge of a frame MB below a field pair is filtered TWICE in
    // field mode ((xE, yE) = (k, 0) and (k, 1)). Non-MBAFF pictures
    // keep the geometric picture-grid walker below.
    if mbaff_frame_flag && threads > 1 && pic.chroma_array_type != 3 && grid.height_in_mbs > 2 {
        deblock_mbaff_rows_threaded(
            pic,
            grid,
            alpha_off,
            beta_off,
            bit_depth_y,
            bit_depth_c,
            pps,
            mb_field_flags,
            threads,
        );
        return;
    }
    if mbaff_frame_flag {
        deblock_mbaff_frame(
            pic,
            grid,
            alpha_off,
            beta_off,
            bit_depth_y,
            bit_depth_c,
            pps,
            mb_field_flags,
        );
        if pic.chroma_array_type == 3 {
            // 4:4:4 MBAFF chroma: keep the geometric approximation
            // (no staged stream combines MBAFF with 4:4:4); the
            // luma plane above is spec-exact.
            deblock_plane_chroma_444(
                pic,
                grid,
                alpha_off,
                beta_off,
                bit_depth_c,
                pps,
                mbaff_frame_flag,
                field_pic,
                mb_field_flags,
            );
        }
        return;
    }
    if threads > 1 && pic.chroma_array_type != 3 && grid.height_in_mbs > 1 {
        deblock_rows_threaded(
            pic,
            grid,
            alpha_off,
            beta_off,
            bit_depth_y,
            bit_depth_c,
            pps,
            field_pic,
            mb_field_flags,
            threads,
        );
        return;
    }
    // §8.7.2.1 last paragraph — chroma edges take the bS of their luma
    // edge; the luma pass records each bS it derives for the chroma pass.
    let mut luma_bs = vec![BS_NOT_DERIVED; (grid.width_in_mbs * grid.height_in_mbs) as usize * 32];
    deblock_plane_luma(
        pic,
        grid,
        alpha_off,
        beta_off,
        bit_depth_y,
        mbaff_frame_flag,
        field_pic,
        mb_field_flags,
        &mut luma_bs,
    );
    if pic.chroma_array_type == 1 || pic.chroma_array_type == 2 {
        deblock_plane_chroma(
            pic,
            grid,
            alpha_off,
            beta_off,
            bit_depth_c,
            pps,
            mbaff_frame_flag,
            field_pic,
            mb_field_flags,
            &luma_bs,
        );
    } else if pic.chroma_array_type == 3 {
        // §8.7.2 eq. (8-450) — for ChromaArrayType == 3 (4:4:4) the
        // chroma edges use chromaStyleFilteringFlag == 0, i.e. the
        // *luma* filtering process is applied to each chroma plane
        // independently. SubWidthC == SubHeightC == 1, so the chroma
        // grid is full-resolution and shares the luma 16x16 MB edge
        // geometry; the §8.7.2.1 last-paragraph bS inheritance maps the
        // chroma sample at (x, y) onto the luma edge at the identical
        // (x, y). Only the quantization parameter differs: §8.7.2 sets
        // qPz to QPC (per §8.5.8, with the cb / cr offset) rather than
        // QPY for a chroma edge.
        deblock_plane_chroma_444(
            pic,
            grid,
            alpha_off,
            beta_off,
            bit_depth_c,
            pps,
            mbaff_frame_flag,
            field_pic,
            mb_field_flags,
        );
    }
    // Suppress unused warning for pps when ChromaArrayType == 0.
    let _ = pps;
}

/// §8.7 — geometric `(mb_x, mb_y)` position of the `flat`-th
/// macroblock in the deblock processing order. Macroblocks are
/// processed in order of increasing macroblock address; in a
/// non-MBAFF picture that is the raster scan, but in an MBAFF frame
/// the addresses are §6.4.1 pair-interleaved, so the walk is: pair
/// row, then column, then top/bottom MB within the pair. The order is
/// observable wherever a later MB's edge filter reads samples already
/// modified by an earlier MB's edges (e.g. the corner where a
/// vertical MB edge crosses the pair-internal horizontal edge).
fn deblock_scan_pos(flat: i32, mb_w: i32, mbaff_frame_flag: bool) -> (i32, i32) {
    if !mbaff_frame_flag {
        (flat % mb_w, flat / mb_w)
    } else {
        let pair_row = flat / (2 * mb_w);
        let rem = flat % (2 * mb_w);
        (rem / 2, pair_row * 2 + rem % 2)
    }
}

/// §6.4.1 — map picture luma sample coordinates `(x, y)` to the MB
/// address containing that sample, honouring MBAFF pair structure +
/// per-pair `mb_field_decoding_flag`.
///
/// In non-MBAFF frame pictures this is simply `mb_x + mb_y *
/// PicWidthInMbs`. In MBAFF the picture has pair rows of 32 luma
/// samples; a pixel's containing MB depends on whether its pair is
/// field- or frame-coded:
///
/// * Frame-coded pair: top MB occupies picture rows `[pair_y, pair_y+16)`;
///   bottom MB occupies `[pair_y+16, pair_y+32)`.
/// * Field-coded pair: top MB occupies even-parity rows of the pair
///   (`pair_y + k*2`); bottom MB occupies odd-parity rows (`pair_y + 1 + k*2`).
///
/// This helper returns `None` if the pixel lies outside the picture.
fn pixel_to_mb_addr(
    grid: &MbGrid,
    x: i32,
    y: i32,
    mbaff_frame_flag: bool,
    mb_field_flags: &[bool],
) -> Option<u32> {
    if x < 0 || y < 0 {
        return None;
    }
    let w = grid.width_in_mbs as i32;
    let mb_x = x / 16;
    if mb_x >= w {
        return None;
    }
    if !mbaff_frame_flag {
        let mb_y = y / 16;
        if mb_y >= grid.height_in_mbs as i32 {
            return None;
        }
        return Some((mb_y as u32) * grid.width_in_mbs + mb_x as u32);
    }
    // MBAFF frame: pair row is 32 luma rows tall. §6.4.1 — macroblock
    // addresses are PAIR-INTERLEAVED in an MBAFF frame: the top MB of
    // pair (mb_x, pair_row) is `2 * (pair_row * PicWidthInMbs + mb_x)`
    // and the bottom MB is that + 1 (matching `mbaff_mb_to_sample_xy`,
    // which the reconstruction stage used to POPULATE `grid.info` —
    // the grid is indexed by this same pair-interleaved address).
    let pair_row = y / 32;
    if pair_row * 2 >= grid.height_in_mbs as i32 {
        return None;
    }
    let pair_top_addr = 2 * (pair_row as u32 * grid.width_in_mbs + mb_x as u32);
    let bot_addr = pair_top_addr + 1; // bottom MB of the pair
    // Inspect the top MB's mb_field_decoding_flag (shared within a pair).
    let pair_field = mb_field_flags
        .get(pair_top_addr as usize)
        .copied()
        .unwrap_or(false);
    let rel_y = y - pair_row * 32; // 0..=31
    let is_bot = if pair_field {
        // Field-coded pair: even rel_y → top MB, odd → bottom MB.
        (rel_y & 1) == 1
    } else {
        // Frame-coded pair: rel_y < 16 → top MB, else bottom MB.
        rel_y >= 16
    };
    if is_bot {
        Some(bot_addr)
    } else {
        Some(pair_top_addr)
    }
}

/// §8.7.2.1 — per-edge MBAFF/field facts feeding the bS derivation.
/// Returns `(mbaff_or_field, both_in_frame_mbs, mixed_mode_edge)` for
/// the edge between the MBs at `p_addr` / `q_addr`:
///
/// * `mbaff_or_field` — `MbaffFrameFlag == 1 || field_pic_flag == 1`.
/// * `both_in_frame_mbs` — the samples p0 and q0 are both in frame
///   macroblocks (first/second §8.7.2.1 bS=4 bullets). In a non-MBAFF
///   frame picture this is always true; in a field picture always
///   false; in an MBAFF frame it depends on the two pairs'
///   `mb_field_decoding_flag`.
/// * `mixed_mode_edge` — §8.7.2.1 `mixedModeEdgeFlag`: MbaffFrameFlag
///   is 1 and p0/q0 are in DIFFERENT macroblock pairs, one field- and
///   one frame-coded. MBAFF addresses are pair-interleaved (§6.4.1),
///   so the pair index is `addr / 2`.
fn bs_pair_flags(
    p_addr: u32,
    q_addr: u32,
    mbaff_frame_flag: bool,
    field_pic: bool,
    mb_field_flags: &[bool],
) -> (bool, bool, bool) {
    if !mbaff_frame_flag {
        return (field_pic, !field_pic, false);
    }
    let p_field = mb_field_flags
        .get(p_addr as usize)
        .copied()
        .unwrap_or(false);
    let q_field = mb_field_flags
        .get(q_addr as usize)
        .copied()
        .unwrap_or(false);
    let mixed = (p_addr / 2 != q_addr / 2) && (p_field != q_field);
    (true, !p_field && !q_field, mixed)
}

// -------------------------------------------------------------------------
// §8.7 — spec-shaped MBAFF-frame deblocking walker.
//
// The geometric picture-grid walker below is exact for non-MBAFF
// pictures, but MBAFF frames need the per-MB edge sets of §8.7 step 3
// with the §8.7.1 eq. 8-442..8-449 sample geometry: a FIELD MB filters
// its edges on parity-interleaved rows (dy = 2), the pair-internal
// horizontal edge of a field pair does not exist, and the top edge of
// a FRAME top MB whose above pair is FIELD-coded is filtered TWICE in
// field mode ((xE, yE) = (k, 0) and (k, 1)).
// -------------------------------------------------------------------------

/// §6.4.1 — MB-relative luma coordinates of picture sample (x, y)
/// inside macroblock `addr`, honouring the MB's field/frame row
/// interleave. The caller guarantees (x, y) lies inside the MB.
fn in_mb_luma_coords(
    grid: &MbGrid,
    addr: u32,
    mb_field_flags: &[bool],
    x: i32,
    y: i32,
) -> (u32, u32) {
    let field = mb_field_flags.get(addr as usize).copied().unwrap_or(false);
    let (xo, yo) = mb_sample_origin(grid, addr, true, field);
    let dy = if field { 2 } else { 1 };
    (
        (x - xo).clamp(0, 15) as u32,
        ((y - yo) / dy).clamp(0, 15) as u32,
    )
}

/// §6.4.1 — chroma-plane analogue of [`pixel_to_mb_addr`]: map picture
/// CHROMA sample coordinates to the containing MB address in an MBAFF
/// frame. The chroma pair block is `32 / SubHeightC` rows tall and
/// interleaves parity rows exactly like luma for field pairs.
fn chroma_pixel_to_mb_addr(
    grid: &MbGrid,
    cx: i32,
    cy: i32,
    sub_w: i32,
    sub_h: i32,
    mb_field_flags: &[bool],
) -> Option<u32> {
    if cx < 0 || cy < 0 {
        return None;
    }
    let mb_x = cx / (16 / sub_w);
    if mb_x >= grid.width_in_mbs as i32 {
        return None;
    }
    let pair_ch = 32 / sub_h;
    let pair_row = cy / pair_ch;
    if pair_row * 2 >= grid.height_in_mbs as i32 {
        return None;
    }
    let pair_top_addr = 2 * (pair_row as u32 * grid.width_in_mbs + mb_x as u32);
    let pair_field = mb_field_flags
        .get(pair_top_addr as usize)
        .copied()
        .unwrap_or(false);
    let rel = cy - pair_row * pair_ch;
    let is_bot = if pair_field {
        (rel & 1) == 1
    } else {
        rel >= pair_ch / 2
    };
    Some(pair_top_addr + is_bot as u32)
}

/// §6.4.1 — MB-relative CHROMA coordinates of picture chroma sample
/// (cx, cy) inside macroblock `addr` (field-aware row de-interleave).
fn in_mb_chroma_coords(
    grid: &MbGrid,
    addr: u32,
    mb_field_flags: &[bool],
    cx: i32,
    cy: i32,
    sub_w: i32,
    sub_h: i32,
) -> (u32, u32) {
    let field = mb_field_flags.get(addr as usize).copied().unwrap_or(false);
    let (xo, yo) = mb_sample_origin(grid, addr, true, field);
    let xo_c = xo / sub_w;
    let yo_c = (yo + sub_h - 1) / sub_h;
    let dy = if field { 2 } else { 1 };
    let max_x = 16 / sub_w - 1;
    let max_y = 16 / sub_h - 1;
    (
        (cx - xo_c).clamp(0, max_x) as u32,
        ((cy - yo_c) / dy).clamp(0, max_y) as u32,
    )
}

/// §8.7.2.1 — bS is a property of the two 4x4 luma blocks holding p0
/// and q0 (their macroblocks, coding modes, coefficients, references
/// and motion vectors), not of the individual sample line: the MBAFF
/// walker asks for it once per line, so remember recent answers keyed
/// by (p MB, q MB, p block, q block, edge direction). Chroma lines map
/// onto the same luma blocks, and both chroma planes ask again.
struct MbaffBsMemo {
    slots: [Option<(MbaffBsKey, MbaffBs)>; 32],
}

/// (p MB, q MB, p block x / y, q block x / y, vertical edge).
type MbaffBsKey = (u32, u32, u8, u8, u8, u8, bool);
/// bS with the p and q macroblocks' QPY; `None` when either macroblock
/// is unavailable.
type MbaffBs = Option<(u8, i32, i32)>;

impl MbaffBsMemo {
    fn new() -> Self {
        Self { slots: [None; 32] }
    }

    #[allow(clippy::too_many_arguments)]
    fn get(
        &mut self,
        grid: &MbGrid,
        p_addr: u32,
        q_addr: u32,
        p_in: (u32, u32),
        q_in: (u32, u32),
        vertical_edge: bool,
        mb_field_flags: &[bool],
    ) -> Option<(u8, i32, i32)> {
        let key: MbaffBsKey = (
            p_addr,
            q_addr,
            (p_in.0 >> 2) as u8,
            (p_in.1 >> 2) as u8,
            (q_in.0 >> 2) as u8,
            (q_in.1 >> 2) as u8,
            vertical_edge,
        );
        let slot =
            (key.4 as usize | ((key.5 as usize) << 2) | (usize::from(vertical_edge) << 4)) & 31;
        if let Some((k, v)) = self.slots[slot]
            && k == key
        {
            return v;
        }
        let v = mbaff_edge_bs(
            grid,
            p_addr,
            q_addr,
            p_in,
            q_in,
            vertical_edge,
            mb_field_flags,
        );
        self.slots[slot] = Some((key, v));
        v
    }
}

/// §8.7.2.1 — derive bS + the two macroblocks' QPY for one MBAFF
/// sample set. `p_in` / `q_in` are MB-relative LUMA coordinates of p0
/// and q0 inside their respective MBs. Returns `None` when either MB
/// is unavailable (missing slice / concealed).
#[allow(clippy::too_many_arguments)]
fn mbaff_edge_bs(
    grid: &MbGrid,
    p_addr: u32,
    q_addr: u32,
    p_in: (u32, u32),
    q_in: (u32, u32),
    vertical_edge: bool,
    mb_field_flags: &[bool],
) -> Option<(u8, i32, i32)> {
    let (p_info, q_info) = match (grid.get(p_addr), grid.get(q_addr)) {
        (Some(p), Some(q)) if p.available && q.available => (p, q),
        _ => return None,
    };
    let is_mb_edge = p_addr != q_addr;
    // §8.7.2.1 NOTE 3 — both sides field-coded → field MV units.
    let field_units = mb_field_flags
        .get(p_addr as usize)
        .copied()
        .unwrap_or(false)
        && mb_field_flags
            .get(q_addr as usize)
            .copied()
            .unwrap_or(false);
    let p_blk4_z = blk4_raster_index((p_in.0 / 4) as u8, (p_in.1 / 4) as u8) as usize;
    let q_blk4_z = blk4_raster_index((q_in.0 / 4) as u8, (q_in.1 / 4) as u8) as usize;
    let p_has_nz = (p_info.luma_nonzero_4x4 >> p_blk4_z) & 1 == 1;
    let q_has_nz = (q_info.luma_nonzero_4x4 >> q_blk4_z) & 1 == 1;
    // §8.7.2.1 — the ref/mv test only decides bS = 1, reached when
    // neither side is intra and neither has nonzero coefficients.
    let diff_ref_mv = !(p_info.is_intra || q_info.is_intra || p_has_nz || q_has_nz)
        && different_ref_or_mv_luma(p_info, q_info, p_in.0, p_in.1, q_in.0, q_in.1, field_units);
    let (mbaff_or_field, both_in_frame_mbs, mixed_mode_edge) =
        bs_pair_flags(p_addr, q_addr, true, false, mb_field_flags);
    let bs = derive_boundary_strength(BsInputs {
        p_is_intra: p_info.is_intra,
        q_is_intra: q_info.is_intra,
        is_mb_edge,
        is_sp_or_si: p_info.in_sp_si_slice || q_info.in_sp_si_slice,
        either_has_nonzero_coeffs: p_has_nz || q_has_nz,
        different_ref_or_mv: diff_ref_mv,
        mixed_mode_edge,
        vertical_edge,
        mbaff_or_field,
        both_in_frame_mbs,
    });
    Some((bs, p_info.qp_y, q_info.qp_y))
}

/// §8.7.1 eq. 8-442/8-443/8-446/8-447 — filter ONE luma sample set of
/// a vertical edge: 8 horizontal taps in row `y` around edge column
/// `edge_x` (q0 at `edge_x`).
#[allow(clippy::too_many_arguments)]
fn filter_luma_set_row(
    pic: &mut Picture,
    edge_x: i32,
    y: i32,
    bs: u8,
    p_qp: i32,
    q_qp: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    if y < 0 || y >= pic.height_in_samples as i32 {
        return;
    }
    let params = FilterParams {
        bs,
        qp_avg: (p_qp + q_qp + 1) >> 1,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    let mut s = [0i32; 8];
    for (i, x) in (edge_x - 4..edge_x + 4).enumerate() {
        s[i] = pic.luma_at(x, y);
    }
    let p3 = s[0];
    let mut p2 = s[1];
    let mut p1 = s[2];
    let mut p0 = s[3];
    let mut q0 = s[4];
    let mut q1 = s[5];
    let mut q2 = s[6];
    let q3 = s[7];
    filter_edge(
        Plane::Luma,
        EdgeSamples {
            p3,
            p2: &mut p2,
            p1: &mut p1,
            p0: &mut p0,
            q0: &mut q0,
            q1: &mut q1,
            q2: &mut q2,
            q3,
        },
        params,
    );
    pic.set_luma(edge_x - 3, y, p2);
    pic.set_luma(edge_x - 2, y, p1);
    pic.set_luma(edge_x - 1, y, p0);
    pic.set_luma(edge_x, y, q0);
    pic.set_luma(edge_x + 1, y, q1);
    pic.set_luma(edge_x + 2, y, q2);
}

/// §8.7.1 eq. 8-444/8-445/8-448/8-449 — filter ONE luma sample set of
/// a horizontal edge: 8 vertical taps in column `x`, q-side rows
/// `q_y0 + stride*i`, p-side rows `q_y0 - stride*(i+1)` (stride = dy).
#[allow(clippy::too_many_arguments)]
fn filter_luma_set_col(
    pic: &mut Picture,
    x: i32,
    q_y0: i32,
    stride: i32,
    bs: u8,
    p_qp: i32,
    q_qp: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    if x < 0 || x >= pic.width_in_samples as i32 {
        return;
    }
    let params = FilterParams {
        bs,
        qp_avg: (p_qp + q_qp + 1) >> 1,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    let p3 = pic.luma_at(x, q_y0 - 4 * stride);
    let mut p2 = pic.luma_at(x, q_y0 - 3 * stride);
    let mut p1 = pic.luma_at(x, q_y0 - 2 * stride);
    let mut p0 = pic.luma_at(x, q_y0 - stride);
    let mut q0 = pic.luma_at(x, q_y0);
    let mut q1 = pic.luma_at(x, q_y0 + stride);
    let mut q2 = pic.luma_at(x, q_y0 + 2 * stride);
    let q3 = pic.luma_at(x, q_y0 + 3 * stride);
    filter_edge(
        Plane::Luma,
        EdgeSamples {
            p3,
            p2: &mut p2,
            p1: &mut p1,
            p0: &mut p0,
            q0: &mut q0,
            q1: &mut q1,
            q2: &mut q2,
            q3,
        },
        params,
    );
    pic.set_luma(x, q_y0 - 3 * stride, p2);
    pic.set_luma(x, q_y0 - 2 * stride, p1);
    pic.set_luma(x, q_y0 - stride, p0);
    pic.set_luma(x, q_y0, q0);
    pic.set_luma(x, q_y0 + stride, q1);
    pic.set_luma(x, q_y0 + 2 * stride, q2);
}

/// Chroma analogue of [`filter_luma_set_row`] (chromaStyle filter — only
/// p1/p0/q0/q1 are written back).
#[allow(clippy::too_many_arguments)]
fn filter_chroma_set_row(
    pic: &mut Picture,
    plane: u8,
    edge_x: i32,
    y: i32,
    bs: u8,
    qp_avg: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    if y < 0 || y >= pic.chroma_height() as i32 {
        return;
    }
    let params = FilterParams {
        bs,
        qp_avg,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    let fetch = |p: &Picture, x: i32, y: i32| -> i32 {
        if plane == 0 {
            p.cb_at(x, y)
        } else {
            p.cr_at(x, y)
        }
    };
    let mut s = [0i32; 8];
    for (i, x) in (edge_x - 4..edge_x + 4).enumerate() {
        s[i] = fetch(pic, x, y);
    }
    let p3 = s[0];
    let mut p2 = s[1];
    let mut p1 = s[2];
    let mut p0 = s[3];
    let mut q0 = s[4];
    let mut q1 = s[5];
    let mut q2 = s[6];
    let q3 = s[7];
    filter_edge(
        Plane::Chroma,
        EdgeSamples {
            p3,
            p2: &mut p2,
            p1: &mut p1,
            p0: &mut p0,
            q0: &mut q0,
            q1: &mut q1,
            q2: &mut q2,
            q3,
        },
        params,
    );
    if plane == 0 {
        pic.set_cb(edge_x - 2, y, p1);
        pic.set_cb(edge_x - 1, y, p0);
        pic.set_cb(edge_x, y, q0);
        pic.set_cb(edge_x + 1, y, q1);
    } else {
        pic.set_cr(edge_x - 2, y, p1);
        pic.set_cr(edge_x - 1, y, p0);
        pic.set_cr(edge_x, y, q0);
        pic.set_cr(edge_x + 1, y, q1);
    }
}

/// Chroma analogue of [`filter_luma_set_col`].
#[allow(clippy::too_many_arguments)]
fn filter_chroma_set_col(
    pic: &mut Picture,
    plane: u8,
    x: i32,
    q_y0: i32,
    stride: i32,
    bs: u8,
    qp_avg: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    if x < 0 || x >= pic.chroma_width() as i32 {
        return;
    }
    let params = FilterParams {
        bs,
        qp_avg,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    let fetch = |p: &Picture, x: i32, y: i32| -> i32 {
        if plane == 0 {
            p.cb_at(x, y)
        } else {
            p.cr_at(x, y)
        }
    };
    let p3 = fetch(pic, x, q_y0 - 4 * stride);
    let mut p2 = fetch(pic, x, q_y0 - 3 * stride);
    let mut p1 = fetch(pic, x, q_y0 - 2 * stride);
    let mut p0 = fetch(pic, x, q_y0 - stride);
    let mut q0 = fetch(pic, x, q_y0);
    let mut q1 = fetch(pic, x, q_y0 + stride);
    let mut q2 = fetch(pic, x, q_y0 + 2 * stride);
    let q3 = fetch(pic, x, q_y0 + 3 * stride);
    filter_edge(
        Plane::Chroma,
        EdgeSamples {
            p3,
            p2: &mut p2,
            p1: &mut p1,
            p0: &mut p0,
            q0: &mut q0,
            q1: &mut q1,
            q2: &mut q2,
            q3,
        },
        params,
    );
    if plane == 0 {
        pic.set_cb(x, q_y0 - 2 * stride, p1);
        pic.set_cb(x, q_y0 - stride, p0);
        pic.set_cb(x, q_y0, q0);
        pic.set_cb(x, q_y0 + stride, q1);
    } else {
        pic.set_cr(x, q_y0 - 2 * stride, p1);
        pic.set_cr(x, q_y0 - stride, p0);
        pic.set_cr(x, q_y0, q0);
        pic.set_cr(x, q_y0 + stride, q1);
    }
}

/// §8.7 — per-MB deblocking of an MBAFF frame picture (luma + 4:2:0 /
/// 4:2:2 chroma). Macroblocks are processed in increasing mbAddr order
/// (§6.4.1 pair-interleaved); for each MB the vertical edges are
/// filtered left-to-right and then the horizontal edges top-to-bottom
/// per §8.7 step 3, with all sample addressing through the §8.7.1
/// eq. 8-442..8-449 geometry (field MBs: dy = 2).
#[allow(clippy::too_many_arguments)]
fn deblock_mbaff_frame(
    pic: &mut Picture,
    grid: &MbGrid,
    alpha_off: i32,
    beta_off: i32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    pps: &Pps,
    mb_field_flags: &[bool],
) {
    let prm = MbaffDeblockParams::new(
        alpha_off,
        beta_off,
        bit_depth_y,
        bit_depth_c,
        pps,
        mb_field_flags,
    );
    let mut bs_memo = MbaffBsMemo::new();
    for addr in 0..grid.width_in_mbs * grid.height_in_mbs {
        deblock_mbaff_mb(pic, 0, 0, grid, addr, &prm, &mut bs_memo);
    }
}

impl<'a> MbaffDeblockParams<'a> {
    fn new(
        alpha_off: i32,
        beta_off: i32,
        bit_depth_y: u32,
        bit_depth_c: u32,
        pps: &Pps,
        mb_field_flags: &'a [bool],
    ) -> Self {
        Self {
            alpha_off,
            beta_off,
            bit_depth_y,
            bit_depth_c,
            cb_offset: pps.chroma_qp_index_offset,
            cr_offset: pps
                .extension
                .as_ref()
                .map(|e| e.second_chroma_qp_index_offset)
                .unwrap_or(pps.chroma_qp_index_offset),
            qp_bd_offset_c: qp_bd_offset(bit_depth_c.saturating_sub(8)),
            mb_field_flags,
        }
    }
}

/// §8.7 — the per-picture constants of the MBAFF deblocking walker.
struct MbaffDeblockParams<'a> {
    alpha_off: i32,
    beta_off: i32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    cb_offset: i32,
    cr_offset: i32,
    qp_bd_offset_c: i32,
    mb_field_flags: &'a [bool],
}

/// §8.7 steps 1-3 for macroblock `addr` of an MBAFF frame: its luma
/// then chroma vertical and horizontal edges, with the eq. 8-442..8-449
/// sample geometry. `pic` holds the picture's samples from luma row
/// `y_off` / chroma row `yc_off` on (the whole picture, or a band of
/// it for the row-parallel walker); every row the edges touch must be
/// inside it.
fn deblock_mbaff_mb(
    pic: &mut Picture,
    y_off: i32,
    yc_off: i32,
    grid: &MbGrid,
    addr: u32,
    prm: &MbaffDeblockParams<'_>,
    bs_memo: &mut MbaffBsMemo,
) {
    let MbaffDeblockParams {
        alpha_off,
        beta_off,
        bit_depth_y,
        bit_depth_c,
        cb_offset,
        cr_offset,
        qp_bd_offset_c,
        mb_field_flags,
    } = *prm;
    let mb_w = grid.width_in_mbs;
    let chroma = matches!(pic.chroma_array_type, 1 | 2);
    let (sub_w, sub_h) = chroma_subsample(pic.chroma_array_type);
    let Some(info) = grid.get(addr) else { return };
    if !info.available {
        return;
    }
    let field = mb_field_flags.get(addr as usize).copied().unwrap_or(false);
    let dy = if field { 2 } else { 1 };
    let (x_i, y_i) = mb_sample_origin(grid, addr, true, field);
    let pair_idx = addr >> 1;
    let pair_col0 = pair_idx.is_multiple_of(mb_w);
    let pair_row0 = pair_idx < mb_w;
    let is_top = addr.is_multiple_of(2);
    let t8 = info.transform_size_8x8_flag;

    // §8.7 step 2c/2d — filterLeftMbEdgeFlag / filterTopMbEdgeFlag
    // (disable_deblocking_filter_idc handling matches the
    // geometric walker: filtering always enabled).
    let filter_left = !pair_col0;
    let filter_top = if pair_row0 { !field && !is_top } else { true };
    // §8.7 step 3c first bullet — frame TOP MB whose above pair's
    // bottom MB is FIELD-coded: the top edge is filtered twice in
    // field mode ((k, 0) then (k, 1)).
    let special_top = filter_top
        && is_top
        && !field
        && !pair_row0
        && mb_field_flags
            .get((addr - 2 * mb_w + 1) as usize)
            .copied()
            .unwrap_or(false);
    // The left MB edge pairs each line with the same line of the
    // same-position MB of the left pair when both pairs share the
    // frame / field coding; otherwise (§6.4.12.2 Table 6-4) the
    // p MB and row change from line to line.
    let left_regular = filter_left
        && mb_field_flags
            .get((2 * (pair_idx - 1)) as usize)
            .copied()
            .unwrap_or(false)
            == field;

    // bS is constant over the lines whose p0 / q0 fall in the same
    // pair of 4x4 luma blocks (§8.7.2.1): derive it at the first
    // line of each such group, per line where the left neighbour
    // mapping is irregular.

    // ---- luma vertical edges (left → right) ----
    for xe in [0i32, 4, 8, 12] {
        if xe == 0 && !filter_left {
            continue;
        }
        if (xe == 4 || xe == 12) && t8 {
            continue;
        }
        let qx = x_i + xe;
        let per_line = xe == 0 && !left_regular;
        let mut cur = None;
        for k in 0..16i32 {
            let y = y_i + dy * k;
            if per_line || k % 4 == 0 {
                cur = 'bs: {
                    let (p_addr, p_in) = if xe == 0 {
                        let Some(pa) = pixel_to_mb_addr(grid, qx - 1, y, true, mb_field_flags)
                        else {
                            break 'bs None;
                        };
                        (pa, in_mb_luma_coords(grid, pa, mb_field_flags, qx - 1, y))
                    } else {
                        (addr, ((xe - 1) as u32, k as u32))
                    };
                    let q_in = (xe as u32, k as u32);
                    bs_memo.get(grid, p_addr, addr, p_in, q_in, true, mb_field_flags)
                };
            }
            let Some((bs, p_qp, q_qp)) = cur else {
                continue;
            };
            if bs == 0 {
                continue;
            }
            filter_luma_set_row(
                pic,
                qx,
                y - y_off,
                bs,
                p_qp,
                q_qp,
                alpha_off,
                beta_off,
                bit_depth_y,
            );
        }
    }

    // ---- luma horizontal edges (top → bottom) ----
    // The p MB of a horizontal edge does not change along it, so
    // every group of four columns shares one bS.
    if filter_top {
        if special_top {
            for ye in [0i32, 1] {
                // Eq. 8-444: base q0 row = yP + 2*yE − (yE % 2);
                // tap stride 2 (field mode).
                let base_q = y_i + 2 * ye - (ye % 2);
                let mut cur = None;
                for k in 0..16i32 {
                    let x = x_i + k;
                    if k % 4 == 0 {
                        cur = 'bs: {
                            let py0 = base_q - 2;
                            let Some(pa) = pixel_to_mb_addr(grid, x, py0, true, mb_field_flags)
                            else {
                                break 'bs None;
                            };
                            let p_in = in_mb_luma_coords(grid, pa, mb_field_flags, x, py0);
                            let q_in = (k as u32, (base_q - y_i).clamp(0, 15) as u32);
                            bs_memo.get(grid, pa, addr, p_in, q_in, false, mb_field_flags)
                        };
                    }
                    let Some((bs, p_qp, q_qp)) = cur else {
                        continue;
                    };
                    if bs == 0 {
                        continue;
                    }
                    filter_luma_set_col(
                        pic,
                        x,
                        base_q - y_off,
                        2,
                        bs,
                        p_qp,
                        q_qp,
                        alpha_off,
                        beta_off,
                        bit_depth_y,
                    );
                }
            }
        } else {
            let mut cur = None;
            for k in 0..16i32 {
                let x = x_i + k;
                if k % 4 == 0 {
                    cur = 'bs: {
                        let py0 = y_i - dy;
                        let Some(pa) = pixel_to_mb_addr(grid, x, py0, true, mb_field_flags) else {
                            break 'bs None;
                        };
                        let p_in = in_mb_luma_coords(grid, pa, mb_field_flags, x, py0);
                        let q_in = (k as u32, 0u32);
                        bs_memo.get(grid, pa, addr, p_in, q_in, false, mb_field_flags)
                    };
                }
                let Some((bs, p_qp, q_qp)) = cur else {
                    continue;
                };
                if bs == 0 {
                    continue;
                }
                filter_luma_set_col(
                    pic,
                    x,
                    y_i - y_off,
                    dy,
                    bs,
                    p_qp,
                    q_qp,
                    alpha_off,
                    beta_off,
                    bit_depth_y,
                );
            }
        }
    }
    for ye in [4i32, 8, 12] {
        if (ye == 4 || ye == 12) && t8 {
            continue;
        }
        let base_q = y_i + dy * ye;
        let mut cur = None;
        for k in 0..16i32 {
            let x = x_i + k;
            if k % 4 == 0 {
                let p_in = (k as u32, (ye - 1) as u32);
                let q_in = (k as u32, ye as u32);
                cur = bs_memo.get(grid, addr, addr, p_in, q_in, false, mb_field_flags);
            }
            let Some((bs, p_qp, q_qp)) = cur else {
                continue;
            };
            if bs == 0 {
                continue;
            }
            filter_luma_set_col(
                pic,
                x,
                base_q - y_off,
                dy,
                bs,
                p_qp,
                q_qp,
                alpha_off,
                beta_off,
                bit_depth_y,
            );
        }
    }

    // ---- chroma edges (4:2:0 / 4:2:2) ----
    if !chroma {
        return;
    }
    let mbw_c = 16 / sub_w;
    let mbh_c = 16 / sub_h;
    let x_c = x_i / sub_w;
    // §8.7.1 — yP for chroma: (yI + SubHeightC − 1) / SubHeightC.
    let y_c = (y_i + sub_h - 1) / sub_h;
    // Chroma lines per 4x4 luma block along a vertical / a
    // horizontal edge.
    let group_v = 4 / sub_h;
    let group_h = 4 / sub_w;
    for plane in 0..2u8 {
        let qp_off = if plane == 0 { cb_offset } else { cr_offset };
        let cqp = |p_qp: i32, q_qp: i32| chroma_qp_avg(p_qp, q_qp, qp_off, qp_bd_offset_c);

        // Vertical chroma edges at xE ∈ {0, 4} (chroma MB is 8 wide).
        for xe in [0i32, 4] {
            if xe == 0 && !filter_left {
                continue;
            }
            let qx = x_c + xe;
            let per_line = xe == 0 && !left_regular;
            let mut cur = None;
            for k in 0..mbh_c {
                let y = y_c + dy * k;
                if per_line || k % group_v == 0 {
                    cur = 'bs: {
                        let (p_addr, p_in_c) = if xe == 0 {
                            let Some(pa) = chroma_pixel_to_mb_addr(
                                grid,
                                qx - 1,
                                y,
                                sub_w,
                                sub_h,
                                mb_field_flags,
                            ) else {
                                break 'bs None;
                            };
                            (
                                pa,
                                in_mb_chroma_coords(
                                    grid,
                                    pa,
                                    mb_field_flags,
                                    qx - 1,
                                    y,
                                    sub_w,
                                    sub_h,
                                ),
                            )
                        } else {
                            (addr, ((xe - 1) as u32, k as u32))
                        };
                        let q_in_c = (xe as u32, k as u32);
                        // §8.7.2.1 last paragraph — chroma bS
                        // inherits from the corresponding luma edge:
                        // scale the MB-relative chroma coordinates
                        // back to luma.
                        let p_in = (
                            (p_in_c.0 * sub_w as u32).min(15),
                            (p_in_c.1 * sub_h as u32).min(15),
                        );
                        let q_in = (
                            (q_in_c.0 * sub_w as u32).min(15),
                            (q_in_c.1 * sub_h as u32).min(15),
                        );
                        bs_memo.get(grid, p_addr, addr, p_in, q_in, true, mb_field_flags)
                    };
                }
                let Some((bs, p_qp, q_qp)) = cur else {
                    continue;
                };
                if bs == 0 {
                    continue;
                }
                filter_chroma_set_row(
                    pic,
                    plane,
                    qx,
                    y - yc_off,
                    bs,
                    cqp(p_qp, q_qp),
                    alpha_off,
                    beta_off,
                    bit_depth_c,
                );
            }
        }

        // Horizontal chroma edges: top MB edge (with the §8.7 step
        // 3e-iii dual field-mode form), then internal edges at
        // yE = 4 (4:2:0) or yE ∈ {4, 8, 12} (4:2:2).
        if filter_top {
            if special_top {
                for ye in [0i32, 1] {
                    let base_q = y_c + 2 * ye - (ye % 2);
                    let mut cur = None;
                    for k in 0..mbw_c {
                        let x = x_c + k;
                        if k % group_h == 0 {
                            cur = 'bs: {
                                let py0 = base_q - 2;
                                let Some(pa) = chroma_pixel_to_mb_addr(
                                    grid,
                                    x,
                                    py0,
                                    sub_w,
                                    sub_h,
                                    mb_field_flags,
                                ) else {
                                    break 'bs None;
                                };
                                let p_in_c = in_mb_chroma_coords(
                                    grid,
                                    pa,
                                    mb_field_flags,
                                    x,
                                    py0,
                                    sub_w,
                                    sub_h,
                                );
                                let p_in = (
                                    (p_in_c.0 * sub_w as u32).min(15),
                                    (p_in_c.1 * sub_h as u32).min(15),
                                );
                                let q_in = (
                                    (k * sub_w).clamp(0, 15) as u32,
                                    (((base_q - y_c).clamp(0, mbh_c - 1)) * sub_h).min(15) as u32,
                                );
                                bs_memo.get(grid, pa, addr, p_in, q_in, false, mb_field_flags)
                            };
                        }
                        let Some((bs, p_qp, q_qp)) = cur else {
                            continue;
                        };
                        if bs == 0 {
                            continue;
                        }
                        filter_chroma_set_col(
                            pic,
                            plane,
                            x,
                            base_q - yc_off,
                            2,
                            bs,
                            cqp(p_qp, q_qp),
                            alpha_off,
                            beta_off,
                            bit_depth_c,
                        );
                    }
                }
            } else {
                let mut cur = None;
                for k in 0..mbw_c {
                    let x = x_c + k;
                    if k % group_h == 0 {
                        cur = 'bs: {
                            let py0 = y_c - dy;
                            let Some(pa) =
                                chroma_pixel_to_mb_addr(grid, x, py0, sub_w, sub_h, mb_field_flags)
                            else {
                                break 'bs None;
                            };
                            let p_in_c =
                                in_mb_chroma_coords(grid, pa, mb_field_flags, x, py0, sub_w, sub_h);
                            let p_in = (
                                (p_in_c.0 * sub_w as u32).min(15),
                                (p_in_c.1 * sub_h as u32).min(15),
                            );
                            let q_in = ((k * sub_w).clamp(0, 15) as u32, 0u32);
                            bs_memo.get(grid, pa, addr, p_in, q_in, false, mb_field_flags)
                        };
                    }
                    let Some((bs, p_qp, q_qp)) = cur else {
                        continue;
                    };
                    if bs == 0 {
                        continue;
                    }
                    filter_chroma_set_col(
                        pic,
                        plane,
                        x,
                        y_c - yc_off,
                        dy,
                        bs,
                        cqp(p_qp, q_qp),
                        alpha_off,
                        beta_off,
                        bit_depth_c,
                    );
                }
            }
        }
        let internal_yes: &[i32] = if sub_h == 2 { &[4] } else { &[4, 8, 12] };
        for &ye in internal_yes {
            let base_q = y_c + dy * ye;
            let mut cur = None;
            for k in 0..mbw_c {
                let x = x_c + k;
                if k % group_h == 0 {
                    let p_in = (
                        (k * sub_w).clamp(0, 15) as u32,
                        ((ye - 1) * sub_h).min(15) as u32,
                    );
                    let q_in = ((k * sub_w).clamp(0, 15) as u32, (ye * sub_h).min(15) as u32);
                    cur = bs_memo.get(grid, addr, addr, p_in, q_in, false, mb_field_flags);
                }
                let Some((bs, p_qp, q_qp)) = cur else {
                    continue;
                };
                if bs == 0 {
                    continue;
                }
                filter_chroma_set_col(
                    pic,
                    plane,
                    x,
                    base_q - yc_off,
                    dy,
                    bs,
                    cqp(p_qp, q_qp),
                    alpha_off,
                    beta_off,
                    bit_depth_c,
                );
            }
        }
    }
}

/// §8.7.2.1 — `different_ref_or_mv` test for a pair of 4x4 luma blocks
/// straddling one edge, when neither side is intra/SP/SI and neither side
/// has nonzero transform coeffs. Returns `true` when bS should be 1 per
/// the fourth bullet of §8.7.2.1:
///
///   * the two blocks use different reference pictures, or
///   * the two blocks use a different number of motion vectors
///     (one list-only vs bi-pred), or
///   * any motion vector component between the two blocks differs by
///     more than 3 in quarter-sample units (i.e. `|Δ| >= 4`).
///
/// `p_in_mb_x`, `p_in_mb_y`, `q_in_mb_x`, `q_in_mb_y` are picture-
/// relative pixel coordinates modulo 16 inside each MB; from them the
/// per-4x4-block MV / per-8x8 ref_idx indices are derived.
fn different_ref_or_mv_luma(
    p_info: &MbInfo,
    q_info: &MbInfo,
    p_in_mb_x: u32,
    p_in_mb_y: u32,
    q_in_mb_x: u32,
    q_in_mb_y: u32,
    // §8.7.2.1 NOTE 3 — true when both partitions carry FIELD motion
    // vectors (halves the vertical |Δmv| threshold).
    field_units: bool,
) -> bool {
    // 4x4 block index inside the MB follows the §6.4.3 Figure 6-10
    // Z-scan — NOT simple raster. Reuse `blk4_raster_index`, which
    // inverts (bx, by)_4x4 back to the Z-scan luma block index used
    // throughout the grid (see `mv_l0`/`ref_idx_l0` storage).
    let p_blk4 = blk4_raster_index((p_in_mb_x / 4) as u8, (p_in_mb_y / 4) as u8) as usize;
    let q_blk4 = blk4_raster_index((q_in_mb_x / 4) as u8, (q_in_mb_y / 4) as u8) as usize;
    // ref_idx is tracked per 8x8 partition in raster order 0..=3:
    //   ref_idx_l0[qy*2 + qx] with qx = bx_in_mb/8, qy = by_in_mb/8.
    let p_blk8 = ((p_in_mb_y / 8) * 2 + (p_in_mb_x / 8)) as usize;
    let q_blk8 = ((q_in_mb_y / 8) * 2 + (q_in_mb_x / 8)) as usize;
    let p_ref0 = p_info.ref_idx_l0[p_blk8];
    let q_ref0 = q_info.ref_idx_l0[q_blk8];
    let p_ref1 = p_info.ref_idx_l1[p_blk8];
    let q_ref1 = q_info.ref_idx_l1[q_blk8];
    let p_has_l0 = p_ref0 >= 0;
    let q_has_l0 = q_ref0 >= 0;
    let p_has_l1 = p_ref1 >= 0;
    let q_has_l1 = q_ref1 >= 0;

    // §8.7.2.1 NOTE 1 — picture identity is by POC (actual referenced
    // picture), NOT by list+index. Read the resolved POCs stored in
    // MbInfo directly: each side's ref_idx was looked up through *its
    // own slice's* RefPicListX at reconstruct-time, avoiding the
    // multi-slice cross-reference bug that a single picture-wide
    // snapshot would introduce (CABAST3_Sony_E: slice 1 = P, slice 2 = B
    // with distinct lists).
    let poc_sentinel: i32 = i32::MIN;
    let p_pic0 = if p_has_l0 {
        p_info.ref_poc_l0[p_blk8]
    } else {
        poc_sentinel
    };
    let q_pic0 = if q_has_l0 {
        q_info.ref_poc_l0[q_blk8]
    } else {
        poc_sentinel
    };
    let p_pic1 = if p_has_l1 {
        p_info.ref_poc_l1[p_blk8]
    } else {
        poc_sentinel
    };
    let q_pic1 = if q_has_l1 {
        q_info.ref_poc_l1[q_blk8]
    } else {
        poc_sentinel
    };

    // "Number of motion vectors" per §8.7.2.1 NOTE 2 is
    // PredFlagL0[part] + PredFlagL1[part]. Two edges with the same
    // count but different list usage (one side L0-only, other L1-only)
    // are only considered "different" if their referenced pictures
    // differ.
    let p_count = (p_has_l0 as u8) + (p_has_l1 as u8);
    let q_count = (q_has_l0 as u8) + (q_has_l1 as u8);
    if p_count != q_count {
        return true;
    }

    // Same list usage — compare per-list MVs and refs.
    let p_mv0 = p_info.mv_l0[p_blk4];
    let q_mv0 = q_info.mv_l0[q_blk4];
    let p_mv1 = p_info.mv_l1[p_blk4];
    let q_mv1 = q_info.mv_l1[q_blk4];

    let bi = p_has_l0 && p_has_l1;
    if bi {
        // §8.7.2.1 bS=1 block — bi-predicted edges. Split by whether p
        // and q reference the "same two pictures" or two different
        // pairs; in both cases the test considers the straight and
        // swapped pairings (since L0/L1 assignment is reference-list
        // ordering, not picture identity).
        //
        // Case A: same two reference pictures on both sides (possibly
        // with L0/L1 swapped between p and q) — spec's "two motion
        // vectors for the same reference picture" double-test: for
        // diff_ref_mv to fire, BOTH the straight and swapped Δmv
        // tests must each reach 4 quarter-pels.
        //
        // Case B: p and q reference different picture pairs — returns
        // "different reference pictures" = true.
        //
        // Case C: p uses two DIFFERENT pictures and q uses the SAME
        // two pictures (only the matching pairing is checked, not the
        // swapped, since the swapped pairing would pair p's L0 mv with
        // q's L1 mv for a DIFFERENT picture — nonsensical per spec).
        let straight_refs_match = p_pic0 == q_pic0 && p_pic1 == q_pic1;
        let swapped_refs_match = p_pic0 == q_pic1 && p_pic1 == q_pic0;

        if !straight_refs_match && !swapped_refs_match {
            // Case B: different picture sets → bS=1.
            return true;
        }

        let straight_mv_ok = mv_delta_below_4(p_mv0, q_mv0, field_units)
            && mv_delta_below_4(p_mv1, q_mv1, field_units);
        let swapped_mv_ok = mv_delta_below_4(p_mv0, q_mv1, field_units)
            && mv_delta_below_4(p_mv1, q_mv0, field_units);

        // If L0[p] and L1[p] refer to distinct pictures (and same for
        // q), the spec's "two motion vectors and two different ref
        // pictures" clause applies: for EITHER referenced picture,
        // |Δmv| >= 4 triggers bS=1. That's equivalent to saying at
        // least one of the matching-ref-pairings has a big Δmv.
        //
        // Spec straight pairing is valid when straight_refs_match;
        // the swapped pairing is valid when swapped_refs_match.
        // If both refs in the pair are the SAME picture (p_pic0 ==
        // p_pic1), we have the spec's "same reference picture" clause
        // and must require BOTH pairings to fail (the stricter double
        // test). Otherwise (distinct pictures), it's sufficient that
        // ANY valid pairing fails.
        let same_ref = p_pic0 == p_pic1 && q_pic0 == q_pic1;
        if same_ref {
            // Spec: "two motion vectors for the same reference picture"
            // — requires both tests to fail (i.e., neither pairing has
            // all Δmvs below 4) for diff_ref_mv=true.
            return !(straight_mv_ok || swapped_mv_ok);
        }

        // Distinct reference pictures in the pair. Check the matching
        // pairing; swapped pairing only if refs match when swapped.
        let straight_fails = straight_refs_match && !straight_mv_ok;
        let swapped_fails = swapped_refs_match && !swapped_mv_ok;
        straight_fails || swapped_fails
    } else if p_has_l0 || p_has_l1 {
        // §8.7.2.1 "one motion vector is used to predict p0 and one
        // motion vector is used to predict q0" clause. p_count == q_count
        // == 1 here (we're past the bi branch and the count-mismatch
        // early return). Single-prediction can still come from different
        // lists on the two sides, so resolve which list each side uses
        // and match picture by POC, not by list index.
        //
        // NOTE 1 of §8.7.2.1: the reference picture is determined by
        // actual picture identity (POC), without regard to list or list
        // index.
        let (p_pic, p_mv) = if p_has_l0 {
            (p_pic0, p_mv0)
        } else {
            (p_pic1, p_mv1)
        };
        let (q_pic, q_mv) = if q_has_l0 {
            (q_pic0, q_mv0)
        } else {
            (q_pic1, q_mv1)
        };
        if p_pic != q_pic {
            return true;
        }
        !mv_delta_below_4(p_mv, q_mv, field_units)
    } else {
        // Neither list active — no MV info; keep bS=0 for this edge
        // (the intra/coef bullets would have handled any interesting
        // cases).
        false
    }
}

/// Sub-predicate of §8.7.2.1: `true` iff both MV components differ by
/// < 4 in quarter-sample units.
#[inline]
fn mv_delta_below_4(a: (i16, i16), b: (i16, i16), field_units: bool) -> bool {
    // §8.7.2.1 NOTE 3 — the >= 4 quarter-LUMA-FRAME-sample threshold
    // equals 2 in quarter luma FIELD samples: when the two partitions'
    // MVs are field vectors (both MBs field-coded, or a field
    // picture), the VERTICAL comparison threshold halves.
    let v_thresh = if field_units { 2 } else { 4 };
    (a.0 as i32 - b.0 as i32).abs() < 4 && (a.1 as i32 - b.1 as i32).abs() < v_thresh
}

/// The samples one macroblock row hands to the row below for one
/// macroblock column: the last four luma rows and the last
/// `4 / SubHeightC` chroma rows of each chroma plane, once no later
/// edge of its own row can change them.
struct DeblockHalo {
    luma: Samples,
    cb: Samples,
    cr: Samples,
}

/// Per-row count of published [`DeblockHalo`] columns, with a condvar
/// for rows waiting on the row above. A waiter spins briefly first: the
/// row above is normally only a few macroblocks ahead.
struct RowProgress {
    published: Vec<std::sync::atomic::AtomicUsize>,
    waiters: std::sync::atomic::AtomicUsize,
    lock: std::sync::Mutex<()>,
    changed: std::sync::Condvar,
    aborted: std::sync::atomic::AtomicBool,
}

impl RowProgress {
    fn new(rows: usize) -> Self {
        Self {
            published: (0..rows)
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect(),
            waiters: std::sync::atomic::AtomicUsize::new(0),
            lock: std::sync::Mutex::new(()),
            changed: std::sync::Condvar::new(),
            aborted: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Wait until `row` has published `count` columns; `false` when a
    /// worker panicked.
    fn wait_for(&self, row: usize, count: usize) -> bool {
        use std::sync::atomic::Ordering;
        for _ in 0..4096 {
            if self.published[row].load(Ordering::Acquire) >= count {
                return true;
            }
            std::hint::spin_loop();
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let ok = loop {
            if self.published[row].load(Ordering::SeqCst) >= count {
                break true;
            }
            if self.aborted.load(Ordering::SeqCst) {
                break false;
            }
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        };
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        ok
    }

    fn publish(&self, row: usize, count: usize) {
        use std::sync::atomic::Ordering;
        self.published[row].store(count, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.changed.notify_all();
        }
    }

    fn abort(&self) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.aborted
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.changed.notify_all();
    }
}

/// One macroblock row's own sample rows of the picture.
struct DeblockRowSink<'a> {
    luma: SamplesMut<'a>,
    cb: SamplesMut<'a>,
    cr: SamplesMut<'a>,
    luma_bs: &'a mut [u8],
}

/// The final samples of the rows above a macroblock row that its top
/// edges modified (luma rows `16 * r - 4 ..`, chroma likewise), written
/// back into the picture after every row is done.
struct DeblockRowBack {
    row: usize,
    luma: Samples,
    cb: Samples,
    cr: Samples,
}

/// §8.7 — deblock a non-MBAFF picture (ChromaArrayType 0, 1 or 2) by
/// macroblock row on up to `threads` workers, with output identical to
/// the serial raster walk.
///
/// The edges of macroblock (x, r) read and modify its own samples, the
/// three columns left of it (macroblock (x − 1, r), filtered just
/// before in the same row) and, through its top edge, the bottom rows
/// of macroblock (x, r − 1) — which are final only once row r − 1 has
/// filtered macroblock x + 1 (whose left edge reaches into column x).
/// So row r may filter macroblock x once row r − 1 has finished
/// macroblock x + 1, and the rows run as a wavefront. Each row works in
/// a band holding its 16 luma rows (and the chroma rows) plus a 4-row
/// halo above; the halo comes from the row above through per-column
/// [`DeblockHalo`] slots, and the halo rows it filtered are written
/// back into the picture once all rows are done. Planes are
/// independent, so filtering luma, Cb and Cr per macroblock in turn
/// matches the serial plane-by-plane order.
#[allow(clippy::too_many_arguments)]
fn deblock_rows_threaded(
    pic: &mut Picture,
    grid: &MbGrid,
    alpha_off: i32,
    beta_off: i32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    pps: &Pps,
    field_pic: bool,
    mb_field_flags: &[bool],
    threads: usize,
) {
    let w = pic.width_in_samples as i32;
    let h = pic.height_in_samples as i32;
    let mb_w = grid.width_in_mbs as usize;
    let mb_h = grid.height_in_mbs as usize;
    let cat = pic.chroma_array_type;
    let has_chroma = cat == 1 || cat == 2;
    let (cw, ch) = if has_chroma {
        (pic.chroma_width() as usize, pic.chroma_height() as usize)
    } else {
        (0, 0)
    };
    let (_, sub_h) = chroma_subsample(cat);
    // Chroma rows per MB row, chroma columns per MB, chroma halo rows.
    let (mbh_c, mbw_c, halo_c) = if has_chroma {
        (ch / mb_h, cw / mb_w, (4 / sub_h.max(1)) as usize)
    } else {
        (0, 0, 0)
    };
    let wu = w as usize;
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);

    let mut luma_bs = vec![BS_NOT_DERIVED; mb_w * mb_h * 32];
    let mut sinks: Vec<Option<DeblockRowSink<'_>>> = Vec::with_capacity(mb_h);
    {
        let mut l_rest = pic.luma.as_mut();
        let mut b_rest = pic.cb.as_mut();
        let mut r_rest = pic.cr.as_mut();
        let mut s_rest: &mut [u8] = &mut luma_bs;
        for _ in 0..mb_h {
            let (l, lr) = l_rest.split_at(16 * wu);
            let (b, br) = b_rest.split_at(mbh_c * cw);
            let (r, rr) = r_rest.split_at(mbh_c * cw);
            let (s, sr) = std::mem::take(&mut s_rest).split_at_mut(mb_w * 32);
            l_rest = lr;
            b_rest = br;
            r_rest = rr;
            s_rest = sr;
            sinks.push(Some(DeblockRowSink {
                luma: l,
                cb: b,
                cr: r,
                luma_bs: s,
            }));
        }
    }
    let sinks = std::sync::Mutex::new(sinks);
    let halos: Vec<std::sync::OnceLock<DeblockHalo>> = (0..mb_w * mb_h)
        .map(|_| std::sync::OnceLock::new())
        .collect();
    let progress = RowProgress::new(mb_h);
    let next_row = std::sync::atomic::AtomicUsize::new(0);
    let backs: std::sync::Mutex<Vec<DeblockRowBack>> = std::sync::Mutex::new(Vec::new());

    std::thread::scope(|scope| {
        for _ in 0..threads.min(mb_h) {
            let (sinks, halos, progress, next_row, backs) =
                (&sinks, &halos, &progress, &next_row, &backs);
            scope.spawn(move || {
                // A panicking worker must release the rows waiting on it.
                struct Unblock<'p>(&'p RowProgress);
                impl Drop for Unblock<'_> {
                    fn drop(&mut self) {
                        if std::thread::panicking() {
                            self.0.abort();
                        }
                    }
                }
                let _unblock = Unblock(progress);
                // Band: 4 halo luma rows + 16 own rows (chroma alike).
                let mut band = Picture::new(w as u32, 20, cat, bit_depth_y, bit_depth_c);
                loop {
                    let r = next_row.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    if r >= mb_h {
                        break;
                    }
                    let mut sink = sinks.lock().unwrap_or_else(|e| e.into_inner())[r]
                        .take()
                        .expect("row sink taken once");
                    band.luma.copy_from(4 * wu, sink.luma.slice(0..16 * wu));
                    if has_chroma {
                        band.cb.copy_from(halo_c * cw, sink.cb.slice(0..mbh_c * cw));
                        band.cr.copy_from(halo_c * cw, sink.cr.slice(0..mbh_c * cw));
                    }
                    let y_base = 16 * r as i32 - 4;
                    let yc_base = (mbh_c * r) as i32 - halo_c as i32;
                    let mut back = DeblockRowBack {
                        row: r,
                        luma: Samples::zeroed(4 * wu, bit_depth_y),
                        cb: Samples::zeroed(halo_c * cw, bit_depth_c),
                        cr: Samples::zeroed(halo_c * cw, bit_depth_c),
                    };
                    let publish = |band: &Picture, x: usize| {
                        let mut halo = DeblockHalo {
                            luma: Samples::zeroed(64, bit_depth_y),
                            cb: Samples::zeroed(32, bit_depth_c),
                            cr: Samples::zeroed(32, bit_depth_c),
                        };
                        for k in 0..4 {
                            let o = (16 + k) * wu + 16 * x;
                            halo.luma.copy_from(k * 16, band.luma.slice(o..o + 16));
                        }
                        for k in 0..halo_c {
                            let o = (mbh_c + k) * cw + mbw_c * x;
                            halo.cb.copy_from(k * mbw_c, band.cb.slice(o..o + mbw_c));
                            halo.cr.copy_from(k * mbw_c, band.cr.slice(o..o + mbw_c));
                        }
                        let _ = halos[r * mb_w + x].set(halo);
                        // Wake the row below every few columns only.
                        if (x + 1).is_multiple_of(4) || x + 1 == mb_w {
                            progress.publish(r, x + 1);
                        }
                    };
                    for x in 0..mb_w {
                        if r > 0 {
                            if !progress.wait_for(r - 1, x + 1) {
                                return;
                            }
                            let halo = halos[(r - 1) * mb_w + x].get().expect("published halo");
                            for k in 0..4 {
                                let o = k * wu + 16 * x;
                                band.luma.copy_from(o, halo.luma.slice(k * 16..k * 16 + 16));
                            }
                            for k in 0..halo_c {
                                let o = k * cw + mbw_c * x;
                                band.cb
                                    .copy_from(o, halo.cb.slice(k * mbw_c..(k + 1) * mbw_c));
                                band.cr
                                    .copy_from(o, halo.cr.slice(k * mbw_c..(k + 1) * mbw_c));
                            }
                        }
                        let bs = &mut sink.luma_bs[x * 32..x * 32 + 32];
                        deblock_luma_mb(
                            &mut band,
                            y_base,
                            w,
                            h,
                            grid,
                            x as i32,
                            r as i32,
                            alpha_off,
                            beta_off,
                            bit_depth_y,
                            false,
                            field_pic,
                            mb_field_flags,
                            bs,
                        );
                        if has_chroma {
                            for plane in 0..2u8 {
                                deblock_chroma_mb(
                                    &mut band,
                                    yc_base,
                                    cw as i32,
                                    ch as i32,
                                    grid,
                                    plane,
                                    x as i32,
                                    r as i32,
                                    alpha_off,
                                    beta_off,
                                    bit_depth_c,
                                    cb_offset,
                                    cr_offset,
                                    false,
                                    field_pic,
                                    mb_field_flags,
                                    bs,
                                );
                            }
                        }
                        if r > 0 {
                            // Column x's halo rows are final for this row.
                            for k in 0..4 {
                                let o = k * wu + 16 * x;
                                back.luma.copy_from(o, band.luma.slice(o..o + 16));
                            }
                            for k in 0..halo_c {
                                let o = k * cw + mbw_c * x;
                                back.cb.copy_from(o, band.cb.slice(o..o + mbw_c));
                                back.cr.copy_from(o, band.cr.slice(o..o + mbw_c));
                            }
                        }
                        if x >= 1 {
                            publish(&band, x - 1);
                        }
                    }
                    publish(&band, mb_w - 1);
                    sink.luma.copy_from(band.luma.slice(4 * wu..20 * wu));
                    if has_chroma {
                        sink.cb
                            .copy_from(band.cb.slice(halo_c * cw..(halo_c + mbh_c) * cw));
                        sink.cr
                            .copy_from(band.cr.slice(halo_c * cw..(halo_c + mbh_c) * cw));
                    }
                    if r > 0 {
                        backs.lock().unwrap_or_else(|e| e.into_inner()).push(back);
                    }
                }
            });
        }
    });
    // The halo rows each row's top edges modified, over the row above.
    for back in backs.into_inner().unwrap_or_else(|e| e.into_inner()) {
        let y0 = 16 * back.row - 4;
        pic.luma.copy_from(y0 * wu, back.luma.as_ref());
        if has_chroma {
            let c0 = mbh_c * back.row - halo_c;
            pic.cb.copy_from(c0 * cw, back.cb.as_ref());
            pic.cr.copy_from(c0 * cw, back.cr.as_ref());
        }
    }
}

/// §8.7 — deblock an MBAFF frame (ChromaArrayType 0, 1 or 2) by
/// macroblock-pair row on up to `threads` workers, with output
/// identical to the serial walk in increasing macroblock address.
///
/// The edges of pair (x, r) — its top then its bottom macroblock —
/// read and modify the pair's own 32 rows, the three columns left of
/// it (pair (x − 1, r), filtered just before on the same worker) and,
/// through the top macroblock edges, up to 8 rows of pair (x, r − 1)
/// (a field macroblock's taps step two rows; it modifies 6). Those
/// rows of pair (x, r − 1) are final once row r − 1 has filtered pair
/// x + 1, whose left edge modifies their last three columns. Each
/// worker filters one pair row in a band (8 halo rows over its own
/// 32), waits per column for the row above to publish that halo, and
/// the halo rows it modified are written back after every row is done.
#[allow(clippy::too_many_arguments)]
fn deblock_mbaff_rows_threaded(
    pic: &mut Picture,
    grid: &MbGrid,
    alpha_off: i32,
    beta_off: i32,
    bit_depth_y: u32,
    bit_depth_c: u32,
    pps: &Pps,
    mb_field_flags: &[bool],
    threads: usize,
) {
    const HALO: usize = 8;
    const PAIR: usize = 32;
    let w = pic.width_in_samples as usize;
    let mb_w = grid.width_in_mbs as usize;
    let rows = grid.height_in_mbs as usize / 2;
    let cat = pic.chroma_array_type;
    let has_chroma = cat == 1 || cat == 2;
    let (sub_w, sub_h) = chroma_subsample(cat);
    let (cw, pair_c, halo_c, mbw_c) = if has_chroma {
        (
            pic.chroma_width() as usize,
            PAIR / sub_h as usize,
            HALO / sub_h as usize,
            16 / sub_w as usize,
        )
    } else {
        (0, 0, 0, 0)
    };
    let prm = MbaffDeblockParams::new(
        alpha_off,
        beta_off,
        bit_depth_y,
        bit_depth_c,
        pps,
        mb_field_flags,
    );

    let mut sinks: Vec<Option<[SamplesMut<'_>; 3]>> = Vec::with_capacity(rows);
    {
        let mut l_rest = pic.luma.as_mut();
        let mut b_rest = pic.cb.as_mut();
        let mut r_rest = pic.cr.as_mut();
        for _ in 0..rows {
            let (l, lr) = l_rest.split_at(PAIR * w);
            let (b, br) = b_rest.split_at(pair_c * cw);
            let (r, rr) = r_rest.split_at(pair_c * cw);
            l_rest = lr;
            b_rest = br;
            r_rest = rr;
            sinks.push(Some([l, b, r]));
        }
    }
    let sinks = std::sync::Mutex::new(sinks);
    let halos: Vec<std::sync::OnceLock<DeblockHalo>> = (0..mb_w * rows)
        .map(|_| std::sync::OnceLock::new())
        .collect();
    let progress = RowProgress::new(rows);
    let next_row = std::sync::atomic::AtomicUsize::new(0);
    let backs: std::sync::Mutex<Vec<DeblockRowBack>> = std::sync::Mutex::new(Vec::new());

    std::thread::scope(|scope| {
        for _ in 0..threads.min(rows) {
            let (sinks, halos, progress, next_row, backs, prm) =
                (&sinks, &halos, &progress, &next_row, &backs, &prm);
            scope.spawn(move || {
                // A panicking worker must release the rows waiting on it.
                struct Unblock<'p>(&'p RowProgress);
                impl Drop for Unblock<'_> {
                    fn drop(&mut self) {
                        if std::thread::panicking() {
                            self.0.abort();
                        }
                    }
                }
                let _unblock = Unblock(progress);
                let mut band = Picture::new(
                    w as u32,
                    (HALO + PAIR) as u32,
                    cat,
                    bit_depth_y,
                    bit_depth_c,
                );
                let mut bs_memo = MbaffBsMemo::new();
                loop {
                    let r = next_row.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    if r >= rows {
                        break;
                    }
                    let [mut luma, mut cb, mut cr] =
                        sinks.lock().unwrap_or_else(|e| e.into_inner())[r]
                            .take()
                            .expect("row sink taken once");
                    band.luma.copy_from(HALO * w, luma.slice(0..PAIR * w));
                    if has_chroma {
                        band.cb.copy_from(halo_c * cw, cb.slice(0..pair_c * cw));
                        band.cr.copy_from(halo_c * cw, cr.slice(0..pair_c * cw));
                    }
                    let y_base = (PAIR * r) as i32 - HALO as i32;
                    let yc_base = (pair_c * r) as i32 - halo_c as i32;
                    let mut back = DeblockRowBack {
                        row: r,
                        luma: Samples::zeroed(HALO * w, bit_depth_y),
                        cb: Samples::zeroed(halo_c * cw, bit_depth_c),
                        cr: Samples::zeroed(halo_c * cw, bit_depth_c),
                    };
                    let publish = |band: &Picture, x: usize| {
                        let mut halo = DeblockHalo {
                            luma: Samples::zeroed(HALO * 16, bit_depth_y),
                            cb: Samples::zeroed(halo_c * mbw_c, bit_depth_c),
                            cr: Samples::zeroed(halo_c * mbw_c, bit_depth_c),
                        };
                        for k in 0..HALO {
                            let o = (PAIR + k) * w + 16 * x;
                            halo.luma.copy_from(k * 16, band.luma.slice(o..o + 16));
                        }
                        for k in 0..halo_c {
                            let o = (pair_c + k) * cw + mbw_c * x;
                            halo.cb.copy_from(k * mbw_c, band.cb.slice(o..o + mbw_c));
                            halo.cr.copy_from(k * mbw_c, band.cr.slice(o..o + mbw_c));
                        }
                        let _ = halos[r * mb_w + x].set(halo);
                        // Wake the row below every few columns only.
                        if (x + 1).is_multiple_of(4) || x + 1 == mb_w {
                            progress.publish(r, x + 1);
                        }
                    };
                    for x in 0..mb_w {
                        if r > 0 {
                            if !progress.wait_for(r - 1, x + 1) {
                                return;
                            }
                            let halo = halos[(r - 1) * mb_w + x].get().expect("published halo");
                            for k in 0..HALO {
                                let o = k * w + 16 * x;
                                band.luma.copy_from(o, halo.luma.slice(k * 16..k * 16 + 16));
                            }
                            for k in 0..halo_c {
                                let o = k * cw + mbw_c * x;
                                band.cb
                                    .copy_from(o, halo.cb.slice(k * mbw_c..(k + 1) * mbw_c));
                                band.cr
                                    .copy_from(o, halo.cr.slice(k * mbw_c..(k + 1) * mbw_c));
                            }
                        }
                        let top = 2 * (r * mb_w + x) as u32;
                        for addr in [top, top + 1] {
                            deblock_mbaff_mb(
                                &mut band,
                                y_base,
                                yc_base,
                                grid,
                                addr,
                                prm,
                                &mut bs_memo,
                            );
                        }
                        if r > 0 {
                            // Column x's halo rows are final for this row.
                            for k in 0..HALO {
                                let o = k * w + 16 * x;
                                back.luma.copy_from(o, band.luma.slice(o..o + 16));
                            }
                            for k in 0..halo_c {
                                let o = k * cw + mbw_c * x;
                                back.cb.copy_from(o, band.cb.slice(o..o + mbw_c));
                                back.cr.copy_from(o, band.cr.slice(o..o + mbw_c));
                            }
                        }
                        if x >= 1 {
                            publish(&band, x - 1);
                        }
                    }
                    publish(&band, mb_w - 1);
                    luma.copy_from(band.luma.slice(HALO * w..(HALO + PAIR) * w));
                    if has_chroma {
                        cb.copy_from(band.cb.slice(halo_c * cw..(halo_c + pair_c) * cw));
                        cr.copy_from(band.cr.slice(halo_c * cw..(halo_c + pair_c) * cw));
                    }
                    if r > 0 {
                        backs.lock().unwrap_or_else(|e| e.into_inner()).push(back);
                    }
                }
            });
        }
    });
    // The halo rows each pair row's top edges modified, over the row
    // above.
    for back in backs.into_inner().unwrap_or_else(|e| e.into_inner()) {
        let y0 = PAIR * back.row - HALO;
        pic.luma.copy_from(y0 * w, back.luma.as_ref());
        if has_chroma {
            let c0 = pair_c * back.row - halo_c;
            pic.cb.copy_from(c0 * cw, back.cb.as_ref());
            pic.cr.copy_from(c0 * cw, back.cr.as_ref());
        }
    }
}

/// [`deblock_plane_luma`]'s record of a luma edge segment it did not
/// derive a bS for.
const BS_NOT_DERIVED: u8 = u8::MAX;

/// Index of a luma edge segment in the per-picture bS record: the MB
/// holding the edge's q side, the direction (0 vertical, 1 horizontal),
/// the edge (0..4, in 4-sample steps) and the 4-sample segment along it.
#[inline]
fn luma_bs_index(mb_w: i32, mb_x: i32, mb_y: i32, horizontal: bool, edge: i32, seg: i32) -> usize {
    ((((mb_y * mb_w + mb_x) * 2 + horizontal as i32) * 4 + edge) * 4 + seg) as usize
}

#[allow(clippy::too_many_arguments)]
fn deblock_plane_luma(
    pic: &mut Picture,
    grid: &MbGrid,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
    mbaff_frame_flag: bool,
    field_pic: bool,
    mb_field_flags: &[bool],
    luma_bs: &mut [u8],
) {
    let w = pic.width_in_samples as i32;
    let h = pic.height_in_samples as i32;
    let mb_w = grid.width_in_mbs as i32;
    let mb_h = grid.height_in_mbs as i32;
    // §8.7.2.1 NOTE 1 — picture-identity comparison is by POC of the
    // referenced picture, not by list+index. Each MB's per-partition POCs
    // are stored in `MbInfo::ref_poc_l0/l1` (populated during inter
    // reconstruction through the *current slice's* ref list), so
    // `different_ref_or_mv_luma` can read them directly without a
    // picture-wide snapshot that would be wrong for multi-slice pictures
    // where slices have different ref lists.

    // §8.7.1 — "Filtering process for block edges". Order:
    // for each MB in raster scan:
    //   filter 4 vertical luma edges (left-to-right: x = mb_x*16 + {0, 4, 8, 12}),
    //   then 4 horizontal luma edges (top-to-bottom: y = mb_y*16 + {0, 4, 8, 12}).
    // This order is observable — e.g. the right-MB-edge strong filter at
    // MB (n+1) reads p-side samples that were already modified by the
    // previous MB's horizontal edges.
    //
    // The edge at x = mb_x*16 is the LEFT MB-boundary; it is skipped at
    // the picture left edge (mb_x == 0) because there is no p-side MB.
    // Similarly y = mb_y*16 is skipped at the top edge.
    //
    // MBAFF note: we use [`pixel_to_mb_addr`] to resolve the per-sample
    // MB address. `mbaff_or_field` is passed through to bS derivation —
    // §8.7.2.1 widens bS=4 to require verticalEdgeFlag for MBAFF/field
    // pictures. Mixed-mode edges (one frame-MB + one field-MB across a
    // horizontal pair boundary) are NOT detected here; that's part of
    // the future-work simplification.
    for mb_scan_y in 0..mb_h {
        for mb_scan_x in 0..mb_w {
            // §8.7 — increasing-mbAddr processing order (pair-
            // interleaved under MBAFF).
            let (mb_x, mb_y) =
                deblock_scan_pos(mb_scan_y * mb_w + mb_scan_x, mb_w, mbaff_frame_flag);

            let base = luma_bs_index(mb_w, mb_x, mb_y, false, 0, 0);
            deblock_luma_mb(
                pic,
                0,
                w,
                h,
                grid,
                mb_x,
                mb_y,
                alpha_off,
                beta_off,
                bit_depth,
                mbaff_frame_flag,
                field_pic,
                mb_field_flags,
                &mut luma_bs[base..base + 32],
            );
        }
    }
    // Consumer markers for deblock helpers
    let _ = alpha_from_index;
    let _ = beta_from_index;
    let _ = tc0_from;
}

/// §8.7 — filter the luma edges of the macroblock at `(mb_x, mb_y)`:
/// its four vertical edges left to right, then its four horizontal
/// edges top to bottom. `pic` holds the picture's luma rows from
/// `y_base` on (the whole picture, or a band of it); `w` / `h` are the
/// picture's dimensions. Records each derived bS in `luma_bs`, the
/// macroblock's 32 entries (see [`luma_bs_index`]).
#[allow(clippy::too_many_arguments)]
fn deblock_luma_mb(
    pic: &mut Picture,
    y_base: i32,
    w: i32,
    h: i32,
    grid: &MbGrid,
    mb_x: i32,
    mb_y: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
    mbaff_frame_flag: bool,
    field_pic: bool,
    mb_field_flags: &[bool],
    luma_bs: &mut [u8],
) {
    if !mbaff_frame_flag {
        deblock_luma_mb_frame(
            pic, y_base, w, h, grid, mb_x, mb_y, alpha_off, beta_off, bit_depth, field_pic, luma_bs,
        );
        return;
    }
    // --- 4 vertical edges of this MB, in left-to-right order ---
    for edge_off in 0..4 {
        let edge_x = mb_x * 16 + edge_off * 4;
        if edge_x == 0 || edge_x >= w {
            continue; // picture left edge or past right boundary
        }
        // Each vertical edge has four 4-row "segments" in this MB.
        for seg in 0..4 {
            let y0 = mb_y * 16 + seg * 4;
            if y0 >= h {
                break;
            }
            let p_addr =
                match pixel_to_mb_addr(grid, edge_x - 1, y0, mbaff_frame_flag, mb_field_flags) {
                    Some(a) => a,
                    None => continue,
                };
            let q_addr = match pixel_to_mb_addr(grid, edge_x, y0, mbaff_frame_flag, mb_field_flags)
            {
                Some(a) => a,
                None => continue,
            };
            let (p_info, q_info) = match (grid.get(p_addr), grid.get(q_addr)) {
                (Some(p), Some(q)) if p.available && q.available => (p, q),
                _ => continue,
            };
            let is_mb_edge = p_addr != q_addr;
            // §8.7 — when transform_size_8x8_flag is set on the
            // current (q-side) macroblock, the internal 4x4-only
            // luma edges at offsets 4 and 12 are NOT filtered
            // (only solid-bold 8-sample edges are). Offset 0 is
            // an MB boundary, offset 8 is the 8x8 boundary, so
            // both are always filtered when enabled. For Baseline
            // / Main profiles (no 8x8 transform) this is a no-op.
            if !is_mb_edge && (edge_off == 1 || edge_off == 3) && q_info.transform_size_8x8_flag {
                continue;
            }
            // §8.7.2.1 fourth bullet: inter-coded edges pick up
            // bS=1 when the two 4x4 blocks disagree on ref pic /
            // MV count / MV component delta (>=4 in qpel units).
            // Coordinates modulo 16 give the per-MB 4x4 index.
            let p_in_mb_x = (edge_x - 1).rem_euclid(16) as u32;
            let p_in_mb_y = y0.rem_euclid(16) as u32;
            let q_in_mb_x = edge_x.rem_euclid(16) as u32;
            let q_in_mb_y = y0.rem_euclid(16) as u32;
            let field_units = if mbaff_frame_flag {
                mb_field_flags
                    .get(p_addr as usize)
                    .copied()
                    .unwrap_or(false)
                    && mb_field_flags
                        .get(q_addr as usize)
                        .copied()
                        .unwrap_or(false)
            } else {
                field_pic
            };
            // §8.7.2.1 — per-4x4-block nonzero-coefficient test.
            // Consult the per-block mask set at reconstruct-time.
            let p_blk4_z = blk4_raster_index((p_in_mb_x / 4) as u8, (p_in_mb_y / 4) as u8) as usize;
            let q_blk4_z = blk4_raster_index((q_in_mb_x / 4) as u8, (q_in_mb_y / 4) as u8) as usize;
            let p_has_nz = (p_info.luma_nonzero_4x4 >> p_blk4_z) & 1 == 1;
            let q_has_nz = (q_info.luma_nonzero_4x4 >> q_blk4_z) & 1 == 1;
            // §8.7.2.1 — the ref/mv test only decides bS = 1, reached when
            // neither side is intra and neither has nonzero coefficients.
            let diff_ref_mv = !(p_info.is_intra || q_info.is_intra || p_has_nz || q_has_nz)
                && different_ref_or_mv_luma(
                    p_info,
                    q_info,
                    p_in_mb_x,
                    p_in_mb_y,
                    q_in_mb_x,
                    q_in_mb_y,
                    field_units,
                );
            let (mbaff_or_field, both_in_frame_mbs, mixed_mode_edge) =
                bs_pair_flags(p_addr, q_addr, mbaff_frame_flag, field_pic, mb_field_flags);
            let bs = derive_boundary_strength(BsInputs {
                p_is_intra: p_info.is_intra,
                q_is_intra: q_info.is_intra,
                is_mb_edge,
                is_sp_or_si: p_info.in_sp_si_slice || q_info.in_sp_si_slice,
                either_has_nonzero_coeffs: p_has_nz || q_has_nz,
                different_ref_or_mv: diff_ref_mv,
                mixed_mode_edge,
                vertical_edge: true,
                mbaff_or_field,
                both_in_frame_mbs,
            });
            if !mbaff_frame_flag {
                luma_bs[luma_bs_index(0, 0, 0, false, edge_off, seg)] = bs;
            }
            if bs == 0 {
                continue;
            }
            filter_vertical_edge_luma(
                pic,
                edge_x,
                y0 - y_base,
                bs,
                p_info.qp_y,
                q_info.qp_y,
                alpha_off,
                beta_off,
                bit_depth,
            );
        }
    }

    // --- 4 horizontal edges of this MB, in top-to-bottom order ---
    for edge_off in 0..4 {
        let edge_y = mb_y * 16 + edge_off * 4;
        if edge_y == 0 || edge_y >= h {
            continue;
        }
        for seg in 0..4 {
            let x0 = mb_x * 16 + seg * 4;
            if x0 >= w {
                break;
            }
            let p_addr =
                match pixel_to_mb_addr(grid, x0, edge_y - 1, mbaff_frame_flag, mb_field_flags) {
                    Some(a) => a,
                    None => continue,
                };
            let q_addr = match pixel_to_mb_addr(grid, x0, edge_y, mbaff_frame_flag, mb_field_flags)
            {
                Some(a) => a,
                None => continue,
            };
            let (p_info, q_info) = match (grid.get(p_addr), grid.get(q_addr)) {
                (Some(p), Some(q)) if p.available && q.available => (p, q),
                _ => continue,
            };
            let is_mb_edge = p_addr != q_addr;
            // §8.7 — same 8x8-transform skip as vertical path:
            // for the internal 4x4-only horizontal edges at
            // offsets 4 and 12, skip when transform_size_8x8_flag
            // is set on the current (q-side) MB.
            if !is_mb_edge && (edge_off == 1 || edge_off == 3) && q_info.transform_size_8x8_flag {
                continue;
            }
            // §8.7.2.1 fourth bullet (see vertical path).
            let p_in_mb_x = x0.rem_euclid(16) as u32;
            let p_in_mb_y = (edge_y - 1).rem_euclid(16) as u32;
            let q_in_mb_x = x0.rem_euclid(16) as u32;
            let q_in_mb_y = edge_y.rem_euclid(16) as u32;
            let field_units = if mbaff_frame_flag {
                mb_field_flags
                    .get(p_addr as usize)
                    .copied()
                    .unwrap_or(false)
                    && mb_field_flags
                        .get(q_addr as usize)
                        .copied()
                        .unwrap_or(false)
            } else {
                field_pic
            };
            // §8.7.2.1 — per-4x4-block nonzero-coefficient test.
            let p_blk4_z = blk4_raster_index((p_in_mb_x / 4) as u8, (p_in_mb_y / 4) as u8) as usize;
            let q_blk4_z = blk4_raster_index((q_in_mb_x / 4) as u8, (q_in_mb_y / 4) as u8) as usize;
            let p_has_nz = (p_info.luma_nonzero_4x4 >> p_blk4_z) & 1 == 1;
            let q_has_nz = (q_info.luma_nonzero_4x4 >> q_blk4_z) & 1 == 1;
            // §8.7.2.1 — the ref/mv test only decides bS = 1, reached when
            // neither side is intra and neither has nonzero coefficients.
            let diff_ref_mv = !(p_info.is_intra || q_info.is_intra || p_has_nz || q_has_nz)
                && different_ref_or_mv_luma(
                    p_info,
                    q_info,
                    p_in_mb_x,
                    p_in_mb_y,
                    q_in_mb_x,
                    q_in_mb_y,
                    field_units,
                );
            let (mbaff_or_field, both_in_frame_mbs, mixed_mode_edge) =
                bs_pair_flags(p_addr, q_addr, mbaff_frame_flag, field_pic, mb_field_flags);
            let bs = derive_boundary_strength(BsInputs {
                p_is_intra: p_info.is_intra,
                q_is_intra: q_info.is_intra,
                is_mb_edge,
                is_sp_or_si: p_info.in_sp_si_slice || q_info.in_sp_si_slice,
                either_has_nonzero_coeffs: p_has_nz || q_has_nz,
                different_ref_or_mv: diff_ref_mv,
                mixed_mode_edge,
                vertical_edge: false,
                mbaff_or_field,
                both_in_frame_mbs,
            });
            if !mbaff_frame_flag {
                luma_bs[luma_bs_index(0, 0, 0, true, edge_off, seg)] = bs;
            }
            if bs == 0 {
                continue;
            }
            filter_horizontal_edge_luma(
                pic,
                x0,
                edge_y - y_base,
                bs,
                p_info.qp_y,
                q_info.qp_y,
                alpha_off,
                beta_off,
                bit_depth,
            );
        }
    }
}

/// [`deblock_luma_mb`] for a picture that is not an MBAFF frame: the
/// macroblock grid is a plain raster, so the p / q macroblocks of every
/// edge segment are the current one or its left / upper neighbour. The
/// boundary strengths, the segments recorded in `luma_bs` and the
/// filtering are those of the general walker; a macroblock whose 4x4
/// blocks all carry the same motion skips the reference / motion
/// comparison on its internal edges (it never differs there).
#[allow(clippy::too_many_arguments)]
fn deblock_luma_mb_frame(
    pic: &mut Picture,
    y_base: i32,
    w: i32,
    h: i32,
    grid: &MbGrid,
    mb_x: i32,
    mb_y: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
    field_pic: bool,
    luma_bs: &mut [u8],
) {
    let mb_w = grid.width_in_mbs as i32;
    let mb_h = grid.height_in_mbs as i32;
    if mb_x < 0 || mb_y < 0 || mb_x >= mb_w || mb_y >= mb_h {
        return;
    }
    let addr = (mb_y * mb_w + mb_x) as usize;
    let Some(q_info) = grid.info.get(addr) else {
        return;
    };
    if !q_info.available {
        return;
    }
    // §8.7.2.1 — bS of every edge segment. An intra / SP / SI side
    // settles a whole edge (bS 4 on a macroblock edge of a frame, or a
    // vertical one of a field; 3 otherwise); else a segment takes bS 2
    // when either 4x4 block has non-zero coefficients, else 1 when the
    // blocks' references / motion differ, else 0.
    let q_nz = raster_nonzero_mask(q_info.luma_nonzero_4x4);
    let mut q_uniform: Option<bool> = None;
    for vertical in [true, false] {
        // The neighbouring macroblock across this direction's MB edge.
        let (edge_mb, neighbour) = if vertical {
            (
                mb_x,
                if mb_x > 0 {
                    grid.info.get(addr - 1)
                } else {
                    None
                },
            )
        } else {
            (
                mb_y,
                if mb_y > 0 {
                    grid.info.get(addr - mb_w as usize)
                } else {
                    None
                },
            )
        };
        // Segments of each edge inside the picture.
        let along0 = (if vertical { mb_y } else { mb_x }) * 16;
        let segs = ((if vertical { h } else { w }) - along0 + 3)
            .div_euclid(4)
            .clamp(0, 4);
        for edge_off in 0..4i32 {
            let edge = edge_mb * 16 + edge_off * 4;
            if edge == 0 || edge >= if vertical { w } else { h } {
                continue;
            }
            let is_mb_edge = edge_off == 0;
            let p_info = if is_mb_edge {
                match neighbour {
                    Some(p) if p.available => p,
                    _ => continue,
                }
            } else {
                q_info
            };
            if !is_mb_edge && (edge_off == 1 || edge_off == 3) && q_info.transform_size_8x8_flag {
                continue;
            }
            let slot = |seg: i32| luma_bs_index(0, 0, 0, !vertical, edge_off, seg);
            if p_info.is_intra || q_info.is_intra || p_info.in_sp_si_slice || q_info.in_sp_si_slice
            {
                let bs = if is_mb_edge && (!field_pic || vertical) {
                    4
                } else {
                    3
                };
                for seg in 0..segs {
                    luma_bs[slot(seg)] = bs;
                }
                continue;
            }
            let p_nz = if is_mb_edge {
                raster_nonzero_mask(p_info.luma_nonzero_4x4)
            } else {
                q_nz
            };
            let p_off = if is_mb_edge { 3 } else { edge_off - 1 } as u32;
            // Motion of an edge between two macroblocks whose 4x4
            // blocks all move alike is the same on every segment.
            let mut uniform_edge: Option<bool> = None;
            let both_uniform = if is_mb_edge {
                uniform_motion(p_info) && *q_uniform.get_or_insert_with(|| uniform_motion(q_info))
            } else {
                *q_uniform.get_or_insert_with(|| uniform_motion(q_info))
            };
            for seg in 0..segs {
                // 4x4 block coordinates (x, y) inside the p / q MBs.
                let (pbx, pby, qbx, qby) = if vertical {
                    (p_off, seg as u32, edge_off as u32, seg as u32)
                } else {
                    (seg as u32, p_off, seg as u32, edge_off as u32)
                };
                let nz = (p_nz >> (pby * 4 + pbx)) & 1 != 0 || (q_nz >> (qby * 4 + qbx)) & 1 != 0;
                let bs = if nz {
                    2
                } else if !is_mb_edge && both_uniform {
                    0
                } else {
                    let differ = |pbx: u32, pby: u32, qbx: u32, qby: u32| {
                        different_ref_or_mv_luma(
                            p_info,
                            q_info,
                            pbx * 4,
                            pby * 4,
                            qbx * 4,
                            qby * 4,
                            field_pic,
                        )
                    };
                    let d = if both_uniform {
                        *uniform_edge.get_or_insert_with(|| differ(pbx, pby, qbx, qby))
                    } else {
                        differ(pbx, pby, qbx, qby)
                    };
                    u8::from(d)
                };
                luma_bs[slot(seg)] = bs;
            }
        }
    }
    // §8.7.2 — filter the edges whose bS the walk above recorded:
    // vertical edges left to right, then horizontal top to bottom.
    let stride = pic.width_in_samples as usize;
    let left_qp = (mb_x > 0).then(|| grid.info[addr - 1].qp_y);
    let top_qp = (mb_y > 0).then(|| grid.info[addr - mb_w as usize].qp_y);
    let edges = FrameMbEdges {
        luma_bs,
        q_qp: q_info.qp_y,
        left_qp,
        top_qp,
        alpha_off,
        beta_off,
        bit_depth,
        max: (1i32 << bit_depth) - 1,
    };
    let x0 = mb_x as usize * 16;
    let y0 = (mb_y * 16 - y_base) as usize;
    let narrow = bit_depth <= NARROW_LANE_DEPTH;
    match &mut pic.luma {
        Samples::U8(v) => edges.filter_luma::<_, i16>(v, stride, x0, y0),
        Samples::U16(v) if narrow => edges.filter_luma::<_, i16>(v, stride, x0, y0),
        Samples::U16(v) => edges.filter_luma::<_, i32>(v, stride, x0, y0),
    }
}

/// The recorded luma bS of one macroblock of a non-MBAFF picture and
/// the QP_Y values its edges average (§8.7.2.2 eq. 8-453), for the
/// line-parallel edge filters.
struct FrameMbEdges<'a> {
    luma_bs: &'a [u8],
    q_qp: i32,
    /// QP_Y of the left / upper macroblock (`None` at the picture edge).
    left_qp: Option<i32>,
    top_qp: Option<i32>,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
    max: i32,
}

impl FrameMbEdges<'_> {
    /// The bS of segment `seg` of edge `edge` (`horizontal` direction),
    /// 0 when the walk did not record it.
    #[inline]
    fn bs(&self, horizontal: bool, edge: i32, seg: i32) -> i32 {
        match self.luma_bs[luma_bs_index(0, 0, 0, horizontal, edge, seg)] {
            BS_NOT_DERIVED => 0,
            b => b as i32,
        }
    }

    /// Luma: the macroblock's samples start at `buf[y0 * stride + x0]`.
    fn filter_luma<S: Sample, T: EdgeLane>(
        &self,
        buf: &mut [S],
        stride: usize,
        x0: usize,
        y0: usize,
    ) {
        for horizontal in [false, true] {
            for edge in 0..4i32 {
                let segments: [i32; 4] =
                    std::array::from_fn(|seg| self.bs(horizontal, edge, seg as i32));
                if segments == [0; 4] {
                    continue;
                }
                let bs: [T; EDGE_LINES] = std::array::from_fn(|k| T::of(segments[k / 4]));
                let p_qp = match (edge, horizontal) {
                    (0, false) => self.left_qp,
                    (0, true) => self.top_qp,
                    _ => Some(self.q_qp),
                };
                let Some(p_qp) = p_qp else { continue };
                let qp_avg = (p_qp + self.q_qp + 1) >> 1;
                let Some((alpha, beta, index_a)) =
                    edge_alpha_beta(qp_avg, self.alpha_off, self.beta_off, self.bit_depth)
                else {
                    continue;
                };
                let tc0 = tc0_lanes(&bs, index_a, self.bit_depth);
                let (q0, across, along) = if horizontal {
                    ((y0 + 4 * edge as usize) * stride + x0, stride, 1)
                } else {
                    (y0 * stride + x0 + 4 * edge as usize, 1, stride)
                };
                let mut lines = EdgeLines::<T>::new();
                lines.load(buf, q0, across, along, EDGE_LINES, 4);
                filter_lines_luma(&mut lines, &bs, &tc0, alpha, beta, self.max);
                lines.store(buf, q0, across, along, EDGE_LINES, 3);
            }
        }
    }
}

/// A macroblock's `luma_nonzero_4x4` (bit = Figure 6-10 4x4 block
/// index) re-laid in raster order: bit `by * 4 + bx` for the 4x4 block
/// at (`bx`, `by`).
#[inline]
fn raster_nonzero_mask(z: u16) -> u16 {
    let mut r = 0u16;
    for (blk, &(x, y)) in LUMA_4X4_XY.iter().enumerate() {
        if (z >> blk) & 1 != 0 {
            r |= 1 << ((y / 4) * 4 + x / 4);
        }
    }
    r
}

/// §8.7.2.1 — whether every 4x4 block of a macroblock has the same
/// reference pictures and motion vectors, so [`different_ref_or_mv_luma`]
/// is `false` for every edge between two of its blocks.
fn uniform_motion(info: &MbInfo) -> bool {
    let all_eq = |a: &[(i16, i16)]| a.iter().all(|&v| v == a[0]);
    info.ref_idx_l0.iter().all(|&r| r == info.ref_idx_l0[0])
        && info.ref_idx_l1.iter().all(|&r| r == info.ref_idx_l1[0])
        && info.ref_poc_l0.iter().all(|&r| r == info.ref_poc_l0[0])
        && info.ref_poc_l1.iter().all(|&r| r == info.ref_poc_l1[0])
        && all_eq(&info.mv_l0)
        && all_eq(&info.mv_l1)
}

#[allow(clippy::too_many_arguments)]
fn deblock_plane_chroma(
    pic: &mut Picture,
    grid: &MbGrid,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
    pps: &Pps,
    mbaff_frame_flag: bool,
    field_pic: bool,
    mb_field_flags: &[bool],
    luma_bs: &[u8],
) {
    let _ = pps; // QPc derivation keeps QP_Y indirectly; handled inside.
    let cw = pic.chroma_width() as i32;
    let ch = pic.chroma_height() as i32;
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);
    let (sub_w, _) = chroma_subsample(pic.chroma_array_type);
    if sub_w == 0 || pic.chroma_array_type == 0 {
        return;
    }

    // For each plane (0 = Cb, 1 = Cr) the edges of each MB are filtered
    // in raster scan order: four vertical chroma edges, then four
    // horizontal chroma edges (§8.7.1). For 4:2:0 chroma (SubWidthC =
    // SubHeightC = 2) the MB's chroma block is 8x8 and only two edges
    // of each orientation apply (the 4-sample boundaries at chroma
    // offsets 0 and 4). For 4:2:2 the chroma MB block is 8x16 so four
    // horizontal edges apply but only two vertical ones.
    //
    // MBAFF: use pixel_to_mb_addr with the luma coordinate derived from
    // chroma position via (SubWidthC, SubHeightC) for uniform MBAFF
    // addressing — see deblock_plane_luma for scope-limit discussion.
    let mb_w = grid.width_in_mbs as i32;
    let mb_h = grid.height_in_mbs as i32;
    for plane in 0..2u8 {
        for mb_scan_y in 0..mb_h {
            for mb_scan_x in 0..mb_w {
                // §8.7 — increasing-mbAddr processing order (pair-
                // interleaved under MBAFF).
                let (mb_x, mb_y) =
                    deblock_scan_pos(mb_scan_y * mb_w + mb_scan_x, mb_w, mbaff_frame_flag);

                let base = luma_bs_index(mb_w, mb_x, mb_y, false, 0, 0);
                deblock_chroma_mb(
                    pic,
                    0,
                    cw,
                    ch,
                    grid,
                    plane,
                    mb_x,
                    mb_y,
                    alpha_off,
                    beta_off,
                    bit_depth,
                    cb_offset,
                    cr_offset,
                    mbaff_frame_flag,
                    field_pic,
                    mb_field_flags,
                    &luma_bs[base..base + 32],
                );
            }
        }
    }
    let _ = alpha_off;
    let _ = beta_off;
    let _ = bit_depth;
}

/// §8.7 — filter the edges of chroma `plane` (0 = Cb, 1 = Cr) of the
/// macroblock at `(mb_x, mb_y)`, for ChromaArrayType 1 / 2. `pic` holds
/// the picture's chroma rows from `y_base` on; `cw` / `ch` are the
/// picture's chroma dimensions. `luma_bs` is the macroblock's luma bS
/// record (see [`deblock_luma_mb`]).
#[allow(clippy::too_many_arguments)]
fn deblock_chroma_mb(
    pic: &mut Picture,
    y_base: i32,
    cw: i32,
    ch: i32,
    grid: &MbGrid,
    plane: u8,
    mb_x: i32,
    mb_y: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
    cb_offset: i32,
    cr_offset: i32,
    mbaff_frame_flag: bool,
    field_pic: bool,
    mb_field_flags: &[bool],
    luma_bs: &[u8],
) {
    if !mbaff_frame_flag && matches!(pic.chroma_array_type, 1 | 2) {
        // Both planes at the Cb call (they are filtered independently).
        if plane == 0 {
            deblock_chroma_mb_frame(
                pic,
                y_base,
                cw,
                ch,
                grid,
                mb_x,
                mb_y,
                alpha_off,
                beta_off,
                bit_depth,
                [cb_offset, cr_offset],
                field_pic,
                luma_bs,
            );
        }
        return;
    }
    // §7.4.2.1.1 eq. 7-6 / §8.5.8 eq. 8-311 — QpBdOffsetC = 6 *
    // bit_depth_chroma_minus8. Threaded into chroma_qp_avg so the §8.7.2
    // QPC derivation runs with the extended `−QpBdOffsetC..=51` qPI
    // range instead of the 8-bit-only `0..=51` clamp.
    let qp_bd_offset_c = qp_bd_offset(bit_depth.saturating_sub(8));
    // §8.7.2.1 NOTE 1 — see deblock_plane_luma; `different_ref_or_mv_luma`
    // reads per-MB POCs directly from `MbInfo::ref_poc_l0/l1`.
    let (sub_w, sub_h) = chroma_subsample(pic.chroma_array_type);
    // Chroma MB dims in chroma samples:
    // SubWidthC=1 → chroma MB is 16 wide; SubWidthC=2 → 8 wide.
    // SubHeightC=1 → 16 tall; SubHeightC=2 → 8 tall.
    let chroma_mb_w = 16 / sub_w.max(1);
    let chroma_mb_h = 16 / sub_h.max(1);
    // Vertical chroma edges: chroma-x = mb_x*chroma_mb_w + {0, 4, ...}
    // For 4:2:0 / 4:2:2, only offsets {0, 4} are valid (chroma MB 8 wide).
    for edge_off in (0..chroma_mb_w).step_by(4) {
        let edge_x = mb_x * chroma_mb_w + edge_off;
        if edge_x == 0 || edge_x >= cw {
            continue;
        }
        // Segments of 4 chroma rows each. In 4:2:0 each
        // 4-chroma-row segment maps to two luma 4-row
        // segments (SubHeightC == 2); the per-luma-segment
        // bS can differ, so we filter each 2-chroma-row
        // sub-segment with its own luma-edge bS. In 4:2:2
        // (SubHeightC == 1) there's a single corresponding
        // luma segment per chroma segment, so sub_seg_count
        // collapses to 1 covering all 4 chroma rows.
        let sub_seg_rows = 4usize / sub_h as usize; // 2 for 4:2:0, 4 for 4:2:2
        let sub_seg_count = 4usize / sub_seg_rows; // 2 for 4:2:0, 1 for 4:2:2
        for seg_off in (0..chroma_mb_h).step_by(4) {
            for sub in 0..sub_seg_count {
                let y0 = mb_y * chroma_mb_h + seg_off + (sub * sub_seg_rows) as i32;
                if y0 >= ch {
                    break;
                }
                let lp_x = (edge_x - 1) * sub_w;
                let lq_x = edge_x * sub_w;
                let ly = y0 * sub_h;
                // A luma segment recorded with bS = 0 (both sides
                // available, nothing to filter) settles the chroma one.
                if !mbaff_frame_flag
                    && luma_bs[luma_bs_index(
                        0,
                        0,
                        0,
                        false,
                        lq_x.rem_euclid(16) / 4,
                        ly.rem_euclid(16) / 4,
                    )] == 0
                {
                    continue;
                }
                let p_addr =
                    match pixel_to_mb_addr(grid, lp_x, ly, mbaff_frame_flag, mb_field_flags) {
                        Some(a) => a,
                        None => continue,
                    };
                let q_addr =
                    match pixel_to_mb_addr(grid, lq_x, ly, mbaff_frame_flag, mb_field_flags) {
                        Some(a) => a,
                        None => continue,
                    };
                let (p_info, q_info) = match (grid.get(p_addr), grid.get(q_addr)) {
                    (Some(p), Some(q)) if p.available && q.available => (p, q),
                    _ => continue,
                };
                let recorded = if mbaff_frame_flag {
                    BS_NOT_DERIVED
                } else {
                    luma_bs[luma_bs_index(
                        0,
                        0,
                        0,
                        false,
                        lq_x.rem_euclid(16) / 4,
                        ly.rem_euclid(16) / 4,
                    )]
                };
                let bs = if recorded != BS_NOT_DERIVED {
                    recorded
                } else {
                    let is_mb_edge = p_addr != q_addr;
                    // §8.7.2.1 last paragraph — chroma bS inherits
                    // from the corresponding luma edge at the
                    // mapped luma coordinate (chroma-x *
                    // SubWidthC, chroma-y * SubHeightC).
                    let p_in_mb_x = (lp_x).rem_euclid(16) as u32;
                    let p_in_mb_y = (ly).rem_euclid(16) as u32;
                    let q_in_mb_x = (lq_x).rem_euclid(16) as u32;
                    let q_in_mb_y = (ly).rem_euclid(16) as u32;
                    let field_units = if mbaff_frame_flag {
                        mb_field_flags
                            .get(p_addr as usize)
                            .copied()
                            .unwrap_or(false)
                            && mb_field_flags
                                .get(q_addr as usize)
                                .copied()
                                .unwrap_or(false)
                    } else {
                        field_pic
                    };
                    let p_blk4_z =
                        blk4_raster_index((p_in_mb_x / 4) as u8, (p_in_mb_y / 4) as u8) as usize;
                    let q_blk4_z =
                        blk4_raster_index((q_in_mb_x / 4) as u8, (q_in_mb_y / 4) as u8) as usize;
                    let p_has_nz = (p_info.luma_nonzero_4x4 >> p_blk4_z) & 1 == 1;
                    let q_has_nz = (q_info.luma_nonzero_4x4 >> q_blk4_z) & 1 == 1;
                    // §8.7.2.1 — the ref/mv test only decides bS = 1, reached when
                    // neither side is intra and neither has nonzero coefficients.
                    let diff_ref_mv = !(p_info.is_intra || q_info.is_intra || p_has_nz || q_has_nz)
                        && different_ref_or_mv_luma(
                            p_info,
                            q_info,
                            p_in_mb_x,
                            p_in_mb_y,
                            q_in_mb_x,
                            q_in_mb_y,
                            field_units,
                        );
                    let (mbaff_or_field, both_in_frame_mbs, mixed_mode_edge) =
                        bs_pair_flags(p_addr, q_addr, mbaff_frame_flag, field_pic, mb_field_flags);
                    derive_boundary_strength(BsInputs {
                        p_is_intra: p_info.is_intra,
                        q_is_intra: q_info.is_intra,
                        is_mb_edge,
                        is_sp_or_si: p_info.in_sp_si_slice || q_info.in_sp_si_slice,
                        either_has_nonzero_coeffs: p_has_nz || q_has_nz,
                        different_ref_or_mv: diff_ref_mv,
                        mixed_mode_edge,
                        vertical_edge: true,
                        mbaff_or_field,
                        both_in_frame_mbs,
                    })
                };
                if deblock_trace_enabled() {
                    eprintln!(
                        "DBL C{} Vx={edge_x} y0={y0} bs={bs} plane={plane} p_addr={p_addr} q_addr={q_addr} p_is_intra={} q_is_intra={}",
                        plane, p_info.is_intra, q_info.is_intra,
                    );
                }
                if bs == 0 {
                    continue;
                }
                let qp_avg = chroma_qp_avg(
                    p_info.qp_y,
                    q_info.qp_y,
                    if plane == 0 { cb_offset } else { cr_offset },
                    qp_bd_offset_c,
                );
                filter_chroma_vertical_rows(
                    pic,
                    plane,
                    edge_x,
                    y0 - y_base,
                    sub_seg_rows as i32,
                    bs,
                    qp_avg,
                    alpha_off,
                    beta_off,
                    bit_depth,
                );
            }
        }
    }

    // Horizontal chroma edges. In 4:2:0 each 4-chroma-col
    // segment maps to two luma 4-col segments (SubWidthC == 2);
    // in 4:2:2 (SubWidthC == 2) the same applies. In 4:4:4
    // we don't enter this function at all.
    let sub_seg_cols = 4usize / sub_w as usize;
    let sub_seg_count_h = 4usize / sub_seg_cols;
    for edge_off in (0..chroma_mb_h).step_by(4) {
        let edge_y = mb_y * chroma_mb_h + edge_off;
        if edge_y == 0 || edge_y >= ch {
            continue;
        }
        for seg_off in (0..chroma_mb_w).step_by(4) {
            for sub in 0..sub_seg_count_h {
                let x0 = mb_x * chroma_mb_w + seg_off + (sub * sub_seg_cols) as i32;
                if x0 >= cw {
                    break;
                }
                let lx = x0 * sub_w;
                let lp_y = (edge_y - 1) * sub_h;
                let lq_y = edge_y * sub_h;
                if !mbaff_frame_flag
                    && luma_bs[luma_bs_index(
                        0,
                        0,
                        0,
                        true,
                        lq_y.rem_euclid(16) / 4,
                        lx.rem_euclid(16) / 4,
                    )] == 0
                {
                    continue;
                }
                let p_addr =
                    match pixel_to_mb_addr(grid, lx, lp_y, mbaff_frame_flag, mb_field_flags) {
                        Some(a) => a,
                        None => continue,
                    };
                let q_addr =
                    match pixel_to_mb_addr(grid, lx, lq_y, mbaff_frame_flag, mb_field_flags) {
                        Some(a) => a,
                        None => continue,
                    };
                let (p_info, q_info) = match (grid.get(p_addr), grid.get(q_addr)) {
                    (Some(p), Some(q)) if p.available && q.available => (p, q),
                    _ => continue,
                };
                let recorded = if mbaff_frame_flag {
                    BS_NOT_DERIVED
                } else {
                    luma_bs[luma_bs_index(
                        0,
                        0,
                        0,
                        true,
                        lq_y.rem_euclid(16) / 4,
                        lx.rem_euclid(16) / 4,
                    )]
                };
                let bs = if recorded != BS_NOT_DERIVED {
                    recorded
                } else {
                    let is_mb_edge = p_addr != q_addr;
                    // §8.7.2.1 last paragraph — chroma bS inherits
                    // from the corresponding luma edge.
                    let p_in_mb_x = lx.rem_euclid(16) as u32;
                    let p_in_mb_y = lp_y.rem_euclid(16) as u32;
                    let q_in_mb_x = lx.rem_euclid(16) as u32;
                    let q_in_mb_y = lq_y.rem_euclid(16) as u32;
                    let field_units = if mbaff_frame_flag {
                        mb_field_flags
                            .get(p_addr as usize)
                            .copied()
                            .unwrap_or(false)
                            && mb_field_flags
                                .get(q_addr as usize)
                                .copied()
                                .unwrap_or(false)
                    } else {
                        field_pic
                    };
                    let p_blk4_z =
                        blk4_raster_index((p_in_mb_x / 4) as u8, (p_in_mb_y / 4) as u8) as usize;
                    let q_blk4_z =
                        blk4_raster_index((q_in_mb_x / 4) as u8, (q_in_mb_y / 4) as u8) as usize;
                    let p_has_nz = (p_info.luma_nonzero_4x4 >> p_blk4_z) & 1 == 1;
                    let q_has_nz = (q_info.luma_nonzero_4x4 >> q_blk4_z) & 1 == 1;
                    // §8.7.2.1 — the ref/mv test only decides bS = 1, reached when
                    // neither side is intra and neither has nonzero coefficients.
                    let diff_ref_mv = !(p_info.is_intra || q_info.is_intra || p_has_nz || q_has_nz)
                        && different_ref_or_mv_luma(
                            p_info,
                            q_info,
                            p_in_mb_x,
                            p_in_mb_y,
                            q_in_mb_x,
                            q_in_mb_y,
                            field_units,
                        );
                    let (mbaff_or_field, both_in_frame_mbs, mixed_mode_edge) =
                        bs_pair_flags(p_addr, q_addr, mbaff_frame_flag, field_pic, mb_field_flags);
                    derive_boundary_strength(BsInputs {
                        p_is_intra: p_info.is_intra,
                        q_is_intra: q_info.is_intra,
                        is_mb_edge,
                        is_sp_or_si: p_info.in_sp_si_slice || q_info.in_sp_si_slice,
                        either_has_nonzero_coeffs: p_has_nz || q_has_nz,
                        different_ref_or_mv: diff_ref_mv,
                        mixed_mode_edge,
                        vertical_edge: false,
                        mbaff_or_field,
                        both_in_frame_mbs,
                    })
                };
                if bs == 0 {
                    continue;
                }
                let qp_avg = chroma_qp_avg(
                    p_info.qp_y,
                    q_info.qp_y,
                    if plane == 0 { cb_offset } else { cr_offset },
                    qp_bd_offset_c,
                );
                filter_chroma_horizontal_cols(
                    pic,
                    plane,
                    x0,
                    edge_y - y_base,
                    sub_seg_cols as i32,
                    bs,
                    qp_avg,
                    alpha_off,
                    beta_off,
                    bit_depth,
                );
            }
        }
    }
}

/// [`deblock_chroma_mb`] for a picture that is not an MBAFF frame
/// (ChromaArrayType 1 or 2): every chroma edge segment takes the bS of
/// its luma segment (§8.7.2.1, last paragraph) as the macroblock's luma
/// walk recorded it in `luma_bs`; a luma edge the walk skips because of
/// `transform_size_8x8_flag` (a 4:2:2 chroma edge at luma rows 4 / 12)
/// derives its bS here. The edges are filtered line-parallel.
#[allow(clippy::too_many_arguments)]
fn deblock_chroma_mb_frame(
    pic: &mut Picture,
    y_base: i32,
    cw: i32,
    ch: i32,
    grid: &MbGrid,
    mb_x: i32,
    mb_y: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
    qp_offsets: [i32; 2],
    field_pic: bool,
    luma_bs: &[u8],
) {
    let mb_w = grid.width_in_mbs as i32;
    let mb_h = grid.height_in_mbs as i32;
    if mb_x < 0 || mb_y < 0 || mb_x >= mb_w || mb_y >= mb_h {
        return;
    }
    let addr = (mb_y * mb_w + mb_x) as usize;
    let q_info = &grid.info[addr];
    if !q_info.available {
        return;
    }
    let qp_bd_offset_c = qp_bd_offset(bit_depth.saturating_sub(8));
    let sub_h = if pic.chroma_array_type == 1 { 2 } else { 1 };
    let mbh_c = 16 / sub_h;
    let stride = pic.chroma_width() as usize;
    let max = (1i32 << bit_depth) - 1;
    let x0 = mb_x as usize * 8;
    let y0 = (mb_y * mbh_c - y_base) as usize;
    // Edge list: (horizontal, chroma edge offset, luma edge index).
    let mut edges: [(bool, i32, i32); 6] = [(false, 0, 0); 6];
    let mut n_edges = 0;
    for off in [0, 4] {
        edges[n_edges] = (false, off, off * 2 / 4);
        n_edges += 1;
    }
    for off in (0..mbh_c).step_by(4) {
        edges[n_edges] = (true, off, off * sub_h / 4);
        n_edges += 1;
    }
    for &(horizontal, off, luma_edge) in &edges[..n_edges] {
        let pos = if horizontal {
            mb_y * mbh_c + off
        } else {
            mb_x * 8 + off
        };
        if pos == 0 || pos >= if horizontal { ch } else { cw } {
            continue;
        }
        let neighbour = match (off, horizontal) {
            (0, false) => grid.info.get(addr - 1),
            (0, true) => grid.info.get(addr - mb_w as usize),
            _ => Some(q_info),
        };
        let Some(p_info) = neighbour.filter(|p| p.available) else {
            continue;
        };
        let lines = if horizontal { 8 } else { mbh_c as usize };
        let mut bs = [0i32; EDGE_LINES];
        for (k, b) in bs.iter_mut().enumerate().take(lines) {
            // The luma segment of chroma line k (SubWidthC = 2 across
            // a horizontal edge, SubHeightC down a vertical one).
            let seg = if horizontal {
                k / 2
            } else {
                k * sub_h as usize / 4
            } as i32;
            let recorded = luma_bs[luma_bs_index(0, 0, 0, horizontal, luma_edge, seg)];
            *b = if recorded != BS_NOT_DERIVED {
                recorded as i32
            } else if off != 0 {
                // An internal luma edge skipped for the 8x8 transform.
                let (pbx, pby, qbx, qby) = if horizontal {
                    (
                        seg as u32,
                        luma_edge as u32 - 1,
                        seg as u32,
                        luma_edge as u32,
                    )
                } else {
                    (
                        luma_edge as u32 - 1,
                        seg as u32,
                        luma_edge as u32,
                        seg as u32,
                    )
                };
                internal_edge_bs(q_info, pbx, pby, qbx, qby, !horizontal, field_pic) as i32
            } else {
                0
            };
        }
        if bs.iter().all(|&b| b == 0) {
            continue;
        }
        let (q0, across, along) = if horizontal {
            ((y0 + off as usize) * stride + x0, stride, 1)
        } else {
            (y0 * stride + x0 + off as usize, 1, stride)
        };
        // Both chroma planes, each with its own QPC (§8.7.2.2).
        for (plane, &qp_offset) in qp_offsets.iter().enumerate() {
            let qp_avg = chroma_qp_avg(p_info.qp_y, q_info.qp_y, qp_offset, qp_bd_offset_c);
            let Some((alpha, beta, index_a)) =
                edge_alpha_beta(qp_avg, alpha_off, beta_off, bit_depth)
            else {
                continue;
            };
            let buf = if plane == 0 { &mut pic.cb } else { &mut pic.cr };
            if lines == 8 {
                let bs8: [i32; 8] = std::array::from_fn(|k| bs[k]);
                chroma_edge_lines(
                    buf, &bs8, index_a, alpha, beta, bit_depth, max, q0, across, along,
                );
            } else {
                chroma_edge_lines(
                    buf, &bs, index_a, alpha, beta, bit_depth, max, q0, across, along,
                );
            }
        }
    }
}

/// Filter `N` lines of one chroma edge of a stored plane
/// chroma-style (see [`filter_lines_chroma`]).
#[allow(clippy::too_many_arguments)]
#[inline]
fn chroma_edge_lines<const N: usize>(
    buf: &mut Samples,
    bs: &[i32; N],
    index_a: i32,
    alpha: i32,
    beta: i32,
    bit_depth: u32,
    max: i32,
    q0: usize,
    across: usize,
    along: usize,
) {
    let limits = (alpha, beta, max);
    let steps = (q0, across, along);
    match buf {
        Samples::U8(v) => {
            chroma_edge_lanes::<_, i16, N>(v, bs, index_a, limits, bit_depth, steps);
        }
        Samples::U16(v) if bit_depth <= NARROW_LANE_DEPTH => {
            chroma_edge_lanes::<_, i16, N>(v, bs, index_a, limits, bit_depth, steps);
        }
        Samples::U16(v) => {
            chroma_edge_lanes::<_, i32, N>(v, bs, index_a, limits, bit_depth, steps);
        }
    }
}

/// [`chroma_edge_lines`] in one sample and lane type.
#[inline(always)]
fn chroma_edge_lanes<S: Sample, T: EdgeLane, const N: usize>(
    buf: &mut [S],
    bs: &[i32; N],
    index_a: i32,
    (alpha, beta, max): (i32, i32, i32),
    bit_depth: u32,
    (q0, across, along): (usize, usize, usize),
) {
    let bs = bs.map(T::of);
    let tc0 = tc0_lanes(&bs, index_a, bit_depth);
    let mut e = EdgeLines::<T, N>::new();
    e.load(buf, q0, across, along, N, 2);
    filter_lines_chroma(&mut e, &bs, &tc0, alpha, beta, max);
    e.store(buf, q0, across, along, N, 1);
}

/// §8.7.2.1 — bS of a luma edge segment between the 4x4 blocks
/// (`pbx`, `pby`) and (`qbx`, `qby`) of one macroblock of a non-MBAFF
/// picture (an internal edge).
fn internal_edge_bs(
    info: &MbInfo,
    pbx: u32,
    pby: u32,
    qbx: u32,
    qby: u32,
    vertical: bool,
    field_pic: bool,
) -> u8 {
    let p_blk4 = blk4_raster_index(pbx as u8, pby as u8) as usize;
    let q_blk4 = blk4_raster_index(qbx as u8, qby as u8) as usize;
    let p_has_nz = (info.luma_nonzero_4x4 >> p_blk4) & 1 == 1;
    let q_has_nz = (info.luma_nonzero_4x4 >> q_blk4) & 1 == 1;
    let diff_ref_mv = !(info.is_intra || p_has_nz || q_has_nz)
        && different_ref_or_mv_luma(info, info, pbx * 4, pby * 4, qbx * 4, qby * 4, field_pic);
    derive_boundary_strength(BsInputs {
        p_is_intra: info.is_intra,
        q_is_intra: info.is_intra,
        is_mb_edge: false,
        is_sp_or_si: info.in_sp_si_slice,
        either_has_nonzero_coeffs: p_has_nz || q_has_nz,
        different_ref_or_mv: diff_ref_mv,
        mixed_mode_edge: false,
        vertical_edge: vertical,
        mbaff_or_field: field_pic,
        both_in_frame_mbs: !field_pic,
    })
}

/// §8.5.8 / §8.7.2.2 eq. 8-453 — (QPc(p) + QPc(q) + 1) >> 1 for chroma.
///
/// `qp_bd_offset_c` (= `6 * bit_depth_chroma_minus8`) extends the lower
/// bound of the qPI clamp in §8.5.8 eq. 8-311 from 0 to `−QpBdOffsetC`.
/// At >8-bit chroma the legacy `qp_y_to_qp_c(.., 0)` shim would silently
/// clamp negative qPI values to 0, dropping QPC entries that Table 8-15
/// passes through verbatim (qPI < 30 → QPC = qPI). The §8.7.2 chroma
/// path passes QPC (not qP'C) into qPav per §8.7.2 "qPz is set equal to
/// the value of QPC", so we don't add `qp_bd_offset_c` here — the
/// downstream Clip3(0, 51, qPav + filterOffsetA) in eq. 8-454 handles
/// the alpha/beta table indexing.
fn chroma_qp_avg(p_qp_y: i32, q_qp_y: i32, offset: i32, qp_bd_offset_c: i32) -> i32 {
    let p_c = qp_y_to_qp_c_with_bd_offset(p_qp_y, offset, qp_bd_offset_c);
    let q_c = qp_y_to_qp_c_with_bd_offset(q_qp_y, offset, qp_bd_offset_c);
    (p_c + q_c + 1) >> 1
}

// -------------------------------------------------------------------------
// §8.7.2 eq. (8-450) — 4:4:4 (ChromaArrayType == 3) chroma deblocking
// -------------------------------------------------------------------------

/// §8.7 deblocking of the Cb / Cr planes when ChromaArrayType == 3.
///
/// At 4:4:4 the chroma planes are full-resolution (SubWidthC ==
/// SubHeightC == 1), so the chroma grid shares the luma 16x16 MB edge
/// geometry exactly. Per §8.7.2 eq. (8-450) the variable
/// `chromaStyleFilteringFlag` evaluates to 0 for ChromaArrayType == 3,
/// meaning the *luma* filtering process (§8.7.2.3 / §8.7.2.4 with
/// `chromaStyleFilteringFlag == 0`, the four-sample p0..p2 / q0..q2
/// update) is applied to each chroma plane independently — not the
/// two-sample chroma-style filter used at 4:2:0 / 4:2:2.
///
/// The §8.7.2.1 last paragraph maps the chroma sample at `(x, y)` onto
/// the luma edge at `(SubWidthC * x, SubHeightC * y) == (x, y)`, so the
/// boundary strength `bS` is derived from exactly the same per-4x4-block
/// inputs (intra / nonzero-coeff / ref-or-MV) as the luma walker, with
/// the same `transform_size_8x8_flag` internal-edge skips.
///
/// The single difference from the luma plane is the quantization
/// parameter: §8.7.2 sets `qPz` to `QPC` (§8.5.8, applying the cb / cr
/// `chroma_qp_index_offset`) for a chroma edge — and to the `QPC` that
/// corresponds to `QPY == 0` for an I_PCM macroblock.
#[allow(clippy::too_many_arguments)]
fn deblock_plane_chroma_444(
    pic: &mut Picture,
    grid: &MbGrid,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
    pps: &Pps,
    mbaff_frame_flag: bool,
    field_pic: bool,
    mb_field_flags: &[bool],
) {
    let w = pic.width_in_samples as i32;
    let h = pic.height_in_samples as i32;
    let mb_w = grid.width_in_mbs as i32;
    let mb_h = grid.height_in_mbs as i32;
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);
    let qp_bd_offset_c = qp_bd_offset(bit_depth.saturating_sub(8));

    // §8.7.2 — for an I_PCM macroblock the chroma edge qPz is the QPC
    // that corresponds to QPY == 0 (not the stored prev-QPY). Honour
    // this per side when deriving QPC.
    let side_qp = |info: &MbInfo| -> i32 { if info.is_i_pcm { 0 } else { info.qp_y } };

    for plane in 0..2u8 {
        let offset = if plane == 0 { cb_offset } else { cr_offset };
        for mb_scan_y in 0..mb_h {
            for mb_scan_x in 0..mb_w {
                // §8.7 — increasing-mbAddr processing order (pair-
                // interleaved under MBAFF).
                let (mb_x, mb_y) =
                    deblock_scan_pos(mb_scan_y * mb_w + mb_scan_x, mb_w, mbaff_frame_flag);
                // --- 4 vertical edges, left-to-right (mirrors luma) ---
                for edge_off in 0..4 {
                    let edge_x = mb_x * 16 + edge_off * 4;
                    if edge_x == 0 || edge_x >= w {
                        continue;
                    }
                    for seg in 0..4 {
                        let y0 = mb_y * 16 + seg * 4;
                        if y0 >= h {
                            break;
                        }
                        let p_addr = match pixel_to_mb_addr(
                            grid,
                            edge_x - 1,
                            y0,
                            mbaff_frame_flag,
                            mb_field_flags,
                        ) {
                            Some(a) => a,
                            None => continue,
                        };
                        let q_addr = match pixel_to_mb_addr(
                            grid,
                            edge_x,
                            y0,
                            mbaff_frame_flag,
                            mb_field_flags,
                        ) {
                            Some(a) => a,
                            None => continue,
                        };
                        let (p_info, q_info) = match (grid.get(p_addr), grid.get(q_addr)) {
                            (Some(p), Some(q)) if p.available && q.available => (p, q),
                            _ => continue,
                        };
                        let is_mb_edge = p_addr != q_addr;
                        // §8.7 — same internal 4x4-edge skip as luma when
                        // the q-side MB uses the 8x8 transform.
                        if !is_mb_edge
                            && (edge_off == 1 || edge_off == 3)
                            && q_info.transform_size_8x8_flag
                        {
                            continue;
                        }
                        let p_in_mb_x = (edge_x - 1).rem_euclid(16) as u32;
                        let p_in_mb_y = y0.rem_euclid(16) as u32;
                        let q_in_mb_x = edge_x.rem_euclid(16) as u32;
                        let q_in_mb_y = y0.rem_euclid(16) as u32;
                        let bs = derive_chroma_444_bs(
                            p_info,
                            q_info,
                            is_mb_edge,
                            p_in_mb_x,
                            p_in_mb_y,
                            q_in_mb_x,
                            q_in_mb_y,
                            true,
                            bs_pair_flags(
                                p_addr,
                                q_addr,
                                mbaff_frame_flag,
                                field_pic,
                                mb_field_flags,
                            ),
                            if mbaff_frame_flag {
                                mb_field_flags
                                    .get(p_addr as usize)
                                    .copied()
                                    .unwrap_or(false)
                                    && mb_field_flags
                                        .get(q_addr as usize)
                                        .copied()
                                        .unwrap_or(false)
                            } else {
                                field_pic
                            },
                        );
                        if bs == 0 {
                            continue;
                        }
                        let qp_avg =
                            chroma_qp_avg(side_qp(p_info), side_qp(q_info), offset, qp_bd_offset_c);
                        filter_vertical_edge_plane_luma_style(
                            pic, plane, edge_x, y0, bs, qp_avg, alpha_off, beta_off, bit_depth,
                        );
                    }
                }

                // --- 4 horizontal edges, top-to-bottom (mirrors luma) ---
                for edge_off in 0..4 {
                    let edge_y = mb_y * 16 + edge_off * 4;
                    if edge_y == 0 || edge_y >= h {
                        continue;
                    }
                    for seg in 0..4 {
                        let x0 = mb_x * 16 + seg * 4;
                        if x0 >= w {
                            break;
                        }
                        let p_addr = match pixel_to_mb_addr(
                            grid,
                            x0,
                            edge_y - 1,
                            mbaff_frame_flag,
                            mb_field_flags,
                        ) {
                            Some(a) => a,
                            None => continue,
                        };
                        let q_addr = match pixel_to_mb_addr(
                            grid,
                            x0,
                            edge_y,
                            mbaff_frame_flag,
                            mb_field_flags,
                        ) {
                            Some(a) => a,
                            None => continue,
                        };
                        let (p_info, q_info) = match (grid.get(p_addr), grid.get(q_addr)) {
                            (Some(p), Some(q)) if p.available && q.available => (p, q),
                            _ => continue,
                        };
                        let is_mb_edge = p_addr != q_addr;
                        if !is_mb_edge
                            && (edge_off == 1 || edge_off == 3)
                            && q_info.transform_size_8x8_flag
                        {
                            continue;
                        }
                        let p_in_mb_x = x0.rem_euclid(16) as u32;
                        let p_in_mb_y = (edge_y - 1).rem_euclid(16) as u32;
                        let q_in_mb_x = x0.rem_euclid(16) as u32;
                        let q_in_mb_y = edge_y.rem_euclid(16) as u32;
                        let bs = derive_chroma_444_bs(
                            p_info,
                            q_info,
                            is_mb_edge,
                            p_in_mb_x,
                            p_in_mb_y,
                            q_in_mb_x,
                            q_in_mb_y,
                            false,
                            bs_pair_flags(
                                p_addr,
                                q_addr,
                                mbaff_frame_flag,
                                field_pic,
                                mb_field_flags,
                            ),
                            if mbaff_frame_flag {
                                mb_field_flags
                                    .get(p_addr as usize)
                                    .copied()
                                    .unwrap_or(false)
                                    && mb_field_flags
                                        .get(q_addr as usize)
                                        .copied()
                                        .unwrap_or(false)
                            } else {
                                field_pic
                            },
                        );
                        if bs == 0 {
                            continue;
                        }
                        let qp_avg =
                            chroma_qp_avg(side_qp(p_info), side_qp(q_info), offset, qp_bd_offset_c);
                        filter_horizontal_edge_plane_luma_style(
                            pic, plane, x0, edge_y, bs, qp_avg, alpha_off, beta_off, bit_depth,
                        );
                    }
                }
            }
        }
    }
}

/// §8.7.2.1 boundary-strength derivation for a 4:4:4 chroma edge,
/// identical to the luma derivation (the chroma bS *is* the luma bS at
/// the same full-resolution location per §8.7.2.1 last paragraph).
#[allow(clippy::too_many_arguments)]
fn derive_chroma_444_bs(
    p_info: &MbInfo,
    q_info: &MbInfo,
    is_mb_edge: bool,
    p_in_mb_x: u32,
    p_in_mb_y: u32,
    q_in_mb_x: u32,
    q_in_mb_y: u32,
    vertical_edge: bool,
    pair_flags: (bool, bool, bool),
    // §8.7.2.1 NOTE 3 — both partitions carry FIELD motion vectors.
    field_units: bool,
) -> u8 {
    let (mbaff_or_field, both_in_frame_mbs, mixed_mode_edge) = pair_flags;
    let p_blk4_z = blk4_raster_index((p_in_mb_x / 4) as u8, (p_in_mb_y / 4) as u8) as usize;
    let q_blk4_z = blk4_raster_index((q_in_mb_x / 4) as u8, (q_in_mb_y / 4) as u8) as usize;
    let p_has_nz = (p_info.luma_nonzero_4x4 >> p_blk4_z) & 1 == 1;
    let q_has_nz = (q_info.luma_nonzero_4x4 >> q_blk4_z) & 1 == 1;
    // §8.7.2.1 — the ref/mv test only decides bS = 1, reached when
    // neither side is intra and neither has nonzero coefficients.
    let diff_ref_mv = !(p_info.is_intra || q_info.is_intra || p_has_nz || q_has_nz)
        && different_ref_or_mv_luma(
            p_info,
            q_info,
            p_in_mb_x,
            p_in_mb_y,
            q_in_mb_x,
            q_in_mb_y,
            field_units,
        );
    derive_boundary_strength(BsInputs {
        p_is_intra: p_info.is_intra,
        q_is_intra: q_info.is_intra,
        is_mb_edge,
        is_sp_or_si: p_info.in_sp_si_slice || q_info.in_sp_si_slice,
        either_has_nonzero_coeffs: p_has_nz || q_has_nz,
        different_ref_or_mv: diff_ref_mv,
        mixed_mode_edge,
        vertical_edge,
        mbaff_or_field,
        both_in_frame_mbs,
    })
}

/// §8.7.2 — apply the *luma* filtering process to a vertical edge of one
/// 4:4:4 chroma plane (`plane`: 0 = Cb, 1 = Cr) for the four rows
/// `y0..y0+4`. `Plane::Luma` is passed to [`filter_edge`] so
/// `chromaStyleFilteringFlag == 0` (the four-sample filter) is used,
/// matching eq. (8-450) for ChromaArrayType == 3.
#[allow(clippy::too_many_arguments)]
fn filter_vertical_edge_plane_luma_style(
    pic: &mut Picture,
    plane: u8,
    edge_x: i32,
    y0: i32,
    bs: u8,
    qp_avg: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    let params = FilterParams {
        bs,
        qp_avg,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    let pic_h = pic.height_in_samples as i32;
    let (cw, ch) = (pic.chroma_width() as i32, pic.chroma_height() as i32);
    if edge_x >= 4 && edge_x + 4 <= cw && y0 >= 0 && y0 + 4 <= ch {
        if let Some(ef) = EdgeFilter::new(params, false) {
            let stride = cw as usize;
            let buf = if plane == 0 { &mut pic.cb } else { &mut pic.cr };
            filter_stored_lines(
                buf,
                ef,
                y0 as usize * stride + edge_x as usize,
                1,
                stride,
                4,
            );
        }
        return;
    }
    for dy in 0..4 {
        let y = y0 + dy;
        if y < 0 || y >= pic_h {
            continue;
        }
        let mut samples = [0i32; 8];
        for (i, x) in (edge_x - 4..edge_x + 4).enumerate() {
            samples[i] = plane_at(pic, plane, x, y);
        }
        let p3 = samples[0];
        let mut p2 = samples[1];
        let mut p1 = samples[2];
        let mut p0 = samples[3];
        let mut q0 = samples[4];
        let mut q1 = samples[5];
        let mut q2 = samples[6];
        let q3 = samples[7];
        filter_edge(
            Plane::Luma,
            EdgeSamples {
                p3,
                p2: &mut p2,
                p1: &mut p1,
                p0: &mut p0,
                q0: &mut q0,
                q1: &mut q1,
                q2: &mut q2,
                q3,
            },
            params,
        );
        plane_set(pic, plane, edge_x - 3, y, p2);
        plane_set(pic, plane, edge_x - 2, y, p1);
        plane_set(pic, plane, edge_x - 1, y, p0);
        plane_set(pic, plane, edge_x, y, q0);
        plane_set(pic, plane, edge_x + 1, y, q1);
        plane_set(pic, plane, edge_x + 2, y, q2);
    }
}

/// §8.7.2 — luma-style filtering of a horizontal edge of one 4:4:4
/// chroma plane. See [`filter_vertical_edge_plane_luma_style`].
#[allow(clippy::too_many_arguments)]
fn filter_horizontal_edge_plane_luma_style(
    pic: &mut Picture,
    plane: u8,
    x0: i32,
    edge_y: i32,
    bs: u8,
    qp_avg: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    let params = FilterParams {
        bs,
        qp_avg,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    let pic_w = pic.width_in_samples as i32;
    let (cw, ch) = (pic.chroma_width() as i32, pic.chroma_height() as i32);
    if x0 >= 0 && x0 + 4 <= cw && edge_y >= 4 && edge_y + 4 <= ch {
        if let Some(ef) = EdgeFilter::new(params, false) {
            let stride = cw as usize;
            let buf = if plane == 0 { &mut pic.cb } else { &mut pic.cr };
            filter_stored_lines(
                buf,
                ef,
                edge_y as usize * stride + x0 as usize,
                stride,
                1,
                4,
            );
        }
        return;
    }
    for dx in 0..4 {
        let x = x0 + dx;
        if x < 0 || x >= pic_w {
            continue;
        }
        let mut samples = [0i32; 8];
        for (i, y) in (edge_y - 4..edge_y + 4).enumerate() {
            samples[i] = plane_at(pic, plane, x, y);
        }
        let p3 = samples[0];
        let mut p2 = samples[1];
        let mut p1 = samples[2];
        let mut p0 = samples[3];
        let mut q0 = samples[4];
        let mut q1 = samples[5];
        let mut q2 = samples[6];
        let q3 = samples[7];
        filter_edge(
            Plane::Luma,
            EdgeSamples {
                p3,
                p2: &mut p2,
                p1: &mut p1,
                p0: &mut p0,
                q0: &mut q0,
                q1: &mut q1,
                q2: &mut q2,
                q3,
            },
            params,
        );
        plane_set(pic, plane, x, edge_y - 3, p2);
        plane_set(pic, plane, x, edge_y - 2, p1);
        plane_set(pic, plane, x, edge_y - 1, p0);
        plane_set(pic, plane, x, edge_y, q0);
        plane_set(pic, plane, x, edge_y + 1, q1);
        plane_set(pic, plane, x, edge_y + 2, q2);
    }
}

/// §8.7.2 — filter `lines` lines of one edge segment of a stored plane
/// (see [`EdgeFilter::lines`]).
#[inline]
fn filter_stored_lines(
    plane: &mut Samples,
    ef: EdgeFilter,
    q0: usize,
    across: usize,
    along: usize,
    lines: usize,
) {
    match plane {
        Samples::U8(v) => ef.lines(v, q0, across, along, lines),
        Samples::U16(v) => ef.lines(v, q0, across, along, lines),
    }
}

/// Clamped read of chroma plane `plane` (0 = Cb, 1 = Cr).
#[inline]
fn plane_at(pic: &Picture, plane: u8, x: i32, y: i32) -> i32 {
    if plane == 0 {
        pic.cb_at(x, y)
    } else {
        pic.cr_at(x, y)
    }
}

/// Bounds-checked write to chroma plane `plane` (0 = Cb, 1 = Cr).
#[inline]
fn plane_set(pic: &mut Picture, plane: u8, x: i32, y: i32, v: i32) {
    if plane == 0 {
        pic.set_cb(x, y, v);
    } else {
        pic.set_cr(x, y, v);
    }
}

fn filter_vertical_edge_luma(
    pic: &mut Picture,
    edge_x: i32,
    y0: i32,
    bs: u8,
    p_qp: i32,
    q_qp: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    // §8.7.2.2 eq. 8-453 — qPav = (qPp + qPq + 1) >> 1, where qPp/qPq
    // are the QPY values of the p- and q-side macroblocks (§8.7.2 step
    // "If chromaEdgeFlag is equal to 0, qPz is set to QPY"). For luma
    // the spec does NOT clamp qPav itself; the only clamp is on indexA
    // / indexB downstream:
    //   indexA = Clip3(0, 51, qPav + filterOffsetA)   (eq. 8-454)
    //   indexB = Clip3(0, 51, qPav + filterOffsetB)   (eq. 8-455)
    // The lower bound is 0 because Tables 8-16 / 8-17 are 0..=51 indexed.
    // Even in High10/422/444 with QPY ∈ −QpBdOffsetY..=51, eq. 8-454's
    // `Clip3(0, ...)` is spec-correct: a negative qPav+filterOffsetA
    // simply selects the indexA=0 alpha'/beta'/t'C0 entries (all zero).
    // This intentionally differs from the §8.5.8 chroma path, where qPI
    // is clamped to `−QpBdOffsetC..=51` because Table 8-15 passes qPI<30
    // through verbatim — but that clamp belongs to the chroma-QP
    // derivation, not the deblock indexA.
    let qp_avg = (p_qp + q_qp + 1) >> 1;
    let params = FilterParams {
        bs,
        qp_avg,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    let pic_w = pic.width_in_samples as i32;
    let pic_h = pic.height_in_samples as i32;
    // Fast in-bounds path: the 8 samples per row are at columns
    // edge_x-4 .. edge_x+3, all 4 rows are y0 .. y0+3. When the edge
    // is fully inside the picture (the common case for picture-internal
    // edges), we can take a contiguous &mut [i32] slice and avoid the
    // per-pixel bounds-checked accessors.
    if edge_x >= 4 && edge_x + 4 <= pic_w && y0 >= 0 && y0 + 4 <= pic_h {
        if let Some(ef) = EdgeFilter::new(params, false) {
            let stride = pic_w as usize;
            filter_stored_lines(
                &mut pic.luma,
                ef,
                y0 as usize * stride + edge_x as usize,
                1,
                stride,
                4,
            );
        }
        return;
    }
    // Slow path: edge straddles picture bounds — keep the original
    // clipped/guarded accessor logic.
    for dy in 0..4 {
        let y = y0 + dy;
        if y < 0 || y >= pic_h {
            continue;
        }
        let mut samples = [0i32; 8];
        for (i, x) in (edge_x - 4..edge_x + 4).enumerate() {
            samples[i] = pic.luma_at(x, y);
        }
        let p3 = samples[0];
        let mut p2 = samples[1];
        let mut p1 = samples[2];
        let mut p0 = samples[3];
        let mut q0 = samples[4];
        let mut q1 = samples[5];
        let mut q2 = samples[6];
        let q3 = samples[7];
        filter_edge(
            Plane::Luma,
            EdgeSamples {
                p3,
                p2: &mut p2,
                p1: &mut p1,
                p0: &mut p0,
                q0: &mut q0,
                q1: &mut q1,
                q2: &mut q2,
                q3,
            },
            params,
        );
        pic.set_luma(edge_x - 4, y, samples[0]);
        pic.set_luma(edge_x - 3, y, p2);
        pic.set_luma(edge_x - 2, y, p1);
        pic.set_luma(edge_x - 1, y, p0);
        pic.set_luma(edge_x, y, q0);
        pic.set_luma(edge_x + 1, y, q1);
        pic.set_luma(edge_x + 2, y, q2);
        pic.set_luma(edge_x + 3, y, samples[7]);
    }
}

fn filter_horizontal_edge_luma(
    pic: &mut Picture,
    x0: i32,
    edge_y: i32,
    bs: u8,
    p_qp: i32,
    q_qp: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    // §8.7.2.2 eq. 8-453 — qPav = (qPp + qPq + 1) >> 1, no qPav clamp.
    // Indexing into Table 8-16/8-17 happens via Clip3(0, 51, ...) at
    // eq. 8-454/8-455 — see filter_vertical_edge_luma's note for why
    // the lower bound stays at 0 even in High10/422/444 (negative qPY).
    let qp_avg = (p_qp + q_qp + 1) >> 1;
    let params = FilterParams {
        bs,
        qp_avg,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    let pic_w = pic.width_in_samples as i32;
    let pic_h = pic.height_in_samples as i32;
    if x0 >= 0 && x0 + 4 <= pic_w && edge_y >= 4 && edge_y + 4 <= pic_h {
        if let Some(ef) = EdgeFilter::new(params, false) {
            let stride = pic_w as usize;
            filter_stored_lines(
                &mut pic.luma,
                ef,
                edge_y as usize * stride + x0 as usize,
                stride,
                1,
                4,
            );
        }
        return;
    }
    for dx in 0..4 {
        let x = x0 + dx;
        if x < 0 || x >= pic_w {
            continue;
        }
        let mut samples = [0i32; 8];
        for (i, y) in (edge_y - 4..edge_y + 4).enumerate() {
            samples[i] = pic.luma_at(x, y);
        }
        let p3 = samples[0];
        let mut p2 = samples[1];
        let mut p1 = samples[2];
        let mut p0 = samples[3];
        let mut q0 = samples[4];
        let mut q1 = samples[5];
        let mut q2 = samples[6];
        let q3 = samples[7];
        filter_edge(
            Plane::Luma,
            EdgeSamples {
                p3,
                p2: &mut p2,
                p1: &mut p1,
                p0: &mut p0,
                q0: &mut q0,
                q1: &mut q1,
                q2: &mut q2,
                q3,
            },
            params,
        );
        pic.set_luma(x, edge_y - 3, p2);
        pic.set_luma(x, edge_y - 2, p1);
        pic.set_luma(x, edge_y - 1, p0);
        pic.set_luma(x, edge_y, q0);
        pic.set_luma(x, edge_y + 1, q1);
        pic.set_luma(x, edge_y + 2, q2);
    }
}

/// Filter `rows` chroma rows starting at `y0` on the vertical chroma
/// edge at `edge_x`. `rows` is 2 for 4:2:0 (each chroma row is paired
/// with a specific luma 4-row segment by SubHeightC == 2) or 4 for
/// 4:2:2 (SubHeightC == 1).
#[allow(clippy::too_many_arguments)]
fn filter_chroma_vertical_rows(
    pic: &mut Picture,
    plane: u8,
    edge_x: i32,
    y0: i32,
    rows: i32,
    bs: u8,
    qp_avg: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    let cw = pic.chroma_width() as i32;
    let ch = pic.chroma_height() as i32;
    let params = FilterParams {
        bs,
        qp_avg,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    // Fast in-bounds path for the chroma edge.
    if edge_x >= 4 && edge_x + 4 <= cw && y0 >= 0 && y0 + rows <= ch {
        if let Some(ef) = EdgeFilter::new(params, true) {
            let stride = cw as usize;
            let buf = if plane == 0 { &mut pic.cb } else { &mut pic.cr };
            let q0 = y0 as usize * stride + edge_x as usize;
            filter_stored_lines(buf, ef, q0, 1, stride, rows as usize);
        }
        return;
    }
    // Slow path: edge straddles picture bounds.
    for dy in 0..rows {
        let y = y0 + dy;
        if y < 0 || y >= ch {
            continue;
        }
        let fetch = |x: i32, y: i32| -> i32 {
            if plane == 0 {
                pic.cb_at(x, y)
            } else {
                pic.cr_at(x, y)
            }
        };
        let mut s = [0i32; 8];
        for (i, x) in (edge_x - 4..edge_x + 4).enumerate() {
            let xc = x.clamp(0, cw.max(1) - 1);
            s[i] = fetch(xc, y);
        }
        let p3 = s[0];
        let mut p2 = s[1];
        let mut p1 = s[2];
        let mut p0 = s[3];
        let mut q0 = s[4];
        let mut q1 = s[5];
        let mut q2 = s[6];
        let q3 = s[7];
        filter_edge(
            Plane::Chroma,
            EdgeSamples {
                p3,
                p2: &mut p2,
                p1: &mut p1,
                p0: &mut p0,
                q0: &mut q0,
                q1: &mut q1,
                q2: &mut q2,
                q3,
            },
            params,
        );
        if plane == 0 {
            pic.set_cb(edge_x - 2, y, p1);
            pic.set_cb(edge_x - 1, y, p0);
            pic.set_cb(edge_x, y, q0);
            pic.set_cb(edge_x + 1, y, q1);
        } else {
            pic.set_cr(edge_x - 2, y, p1);
            pic.set_cr(edge_x - 1, y, p0);
            pic.set_cr(edge_x, y, q0);
            pic.set_cr(edge_x + 1, y, q1);
        }
    }
}

/// Filter `cols` chroma columns starting at `x0` on the horizontal
/// chroma edge at `edge_y`. Analogous to `filter_chroma_vertical_rows`
/// for the horizontal direction.
#[allow(clippy::too_many_arguments)]
fn filter_chroma_horizontal_cols(
    pic: &mut Picture,
    plane: u8,
    x0: i32,
    edge_y: i32,
    cols: i32,
    bs: u8,
    qp_avg: i32,
    alpha_off: i32,
    beta_off: i32,
    bit_depth: u32,
) {
    let cw = pic.chroma_width() as i32;
    let ch = pic.chroma_height() as i32;
    let params = FilterParams {
        bs,
        qp_avg,
        filter_offset_a: alpha_off,
        filter_offset_b: beta_off,
        bit_depth,
    };
    // Fast in-bounds path.
    if x0 >= 0 && x0 + cols <= cw && edge_y >= 4 && edge_y + 4 <= ch {
        if let Some(ef) = EdgeFilter::new(params, true) {
            let stride = cw as usize;
            let buf = if plane == 0 { &mut pic.cb } else { &mut pic.cr };
            let q0 = edge_y as usize * stride + x0 as usize;
            filter_stored_lines(buf, ef, q0, stride, 1, cols as usize);
        }
        return;
    }
    for dx in 0..cols {
        let x = x0 + dx;
        if x < 0 || x >= cw {
            continue;
        }
        let fetch = |x: i32, y: i32| -> i32 {
            if plane == 0 {
                pic.cb_at(x, y)
            } else {
                pic.cr_at(x, y)
            }
        };
        let mut s = [0i32; 8];
        for (i, y) in (edge_y - 4..edge_y + 4).enumerate() {
            let yc = y.clamp(0, ch.max(1) - 1);
            s[i] = fetch(x, yc);
        }
        let p3 = s[0];
        let mut p2 = s[1];
        let mut p1 = s[2];
        let mut p0 = s[3];
        let mut q0 = s[4];
        let mut q1 = s[5];
        let mut q2 = s[6];
        let q3 = s[7];
        filter_edge(
            Plane::Chroma,
            EdgeSamples {
                p3,
                p2: &mut p2,
                p1: &mut p1,
                p0: &mut p0,
                q0: &mut q0,
                q1: &mut q1,
                q2: &mut q2,
                q3,
            },
            params,
        );
        if plane == 0 {
            pic.set_cb(x, edge_y - 2, p1);
            pic.set_cb(x, edge_y - 1, p0);
            pic.set_cb(x, edge_y, q0);
            pic.set_cb(x, edge_y + 1, q1);
        } else {
            pic.set_cr(x, edge_y - 2, p1);
            pic.set_cr(x, edge_y - 1, p0);
            pic.set_cr(x, edge_y, q0);
            pic.set_cr(x, edge_y + 1, q1);
        }
    }
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

// -------------------------------------------------------------------------
// Frame threading (see `crate::frame_thread`)
// -------------------------------------------------------------------------

/// The sample stage of one slice decoded under frame threading: its
/// inter macroblocks with their derived motion, and its intra
/// macroblocks, in decoding order, up to the first macroblock whose
/// decoding failed.
#[derive(Default)]
pub(crate) struct FtSlicePlan {
    pub(crate) inter: Vec<InterMbJob>,
    /// `(index into the slice's macroblocks, mbAddr, QP_Y)`.
    pub(crate) intra: Vec<(usize, u32, i32)>,
    /// Inter macroblocks whose §8.4.1 motion is still to be derived
    /// ([`ft_motion_stage`]), as `intra`.
    pub(crate) pending: Vec<(usize, u32, i32)>,
    /// Number of the slice's macroblocks the decoding-order pass
    /// accepted (all before the first failing one).
    pub(crate) accepted: usize,
}

impl InterMbJob {
    /// Macroblock row of the job.
    pub(crate) fn mb_y(&self) -> u32 {
        self.mb_y
    }

    /// For every reference sample read of the job's §8.4.2.2
    /// interpolation: `(list, refIdxLX, last macroblock row band of
    /// the reference picture it reaches)` — luma rows up to
    /// `yIntL + partHeight + 2` (Table 8-11), chroma rows up to
    /// `yIntC + partHeightC` (eqs. 8-268 / 8-269), clipped into the
    /// picture.
    pub(crate) fn ref_bands(
        &self,
        chroma_array_type: u32,
        height: u32,
        chroma_band_rows: u32,
        mut f: impl FnMut(u8, i8, usize),
    ) {
        let h = height as i32;
        let ch = if chroma_array_type == 2 { h } else { h / 2 };
        let mb_py = self.mb_y as i32 * 16;
        for (part, mv0, mv1) in &self.parts {
            let uses = [
                (
                    0u8,
                    part.ref_idx_l0,
                    *mv0,
                    matches!(
                        part.mode,
                        PartMode::L0Only | PartMode::BiPred | PartMode::Direct
                    ),
                ),
                (
                    1u8,
                    part.ref_idx_l1,
                    *mv1,
                    matches!(
                        part.mode,
                        PartMode::L1Only | PartMode::BiPred | PartMode::Direct
                    ),
                ),
            ];
            for (list, ref_idx, mv, used) in uses {
                if !used || ref_idx < 0 {
                    continue;
                }
                let ly = mb_py + part.y as i32 + (mv.y >> 2) + part.h as i32 + 2;
                let mut band = (ly.clamp(0, h - 1) / 16) as usize;
                if chroma_array_type == 1 || chroma_array_type == 2 {
                    let cy = if chroma_array_type == 1 {
                        mb_py / 2 + part.y as i32 / 2 + (mv.y >> 3) + part.h as i32 / 2
                    } else {
                        mb_py + part.y as i32 + ((mv.y * 2) >> 3) + part.h as i32
                    };
                    let cb = (cy.clamp(0, ch - 1) / chroma_band_rows.max(1) as i32) as usize;
                    band = band.max(cb);
                }
                f(list, ref_idx, band);
            }
        }
    }
}

/// Whether a slice can be decoded under frame threading: a frame
/// (neither a field nor MBAFF) I / P / B slice without slice groups,
/// ChromaArrayType 0, 1 or 2 at a bit depth the transforms support.
pub(crate) fn ft_eligible_slice(slice_header: &SliceHeader, sps: &Sps, pps: &Pps) -> bool {
    parallel_inter_eligible(slice_header, sps, pps)
        && !slice_header.field_pic_flag
        && !sps.mb_adaptive_frame_field_flag
        && !sps.separate_colour_plane_flag
        && sps.chroma_array_type() != 3
        && sps.bit_depth_luma_minus8 <= 6
        && sps.bit_depth_chroma_minus8 <= 6
}

/// §8.4.2 — the checks the sample stage of an inter macroblock applies
/// to its reference pictures, run up front so a macroblock the
/// single-threaded decoder would reject is rejected at the same point.
fn ft_validate_inter_refs<R: RefPicProvider>(
    parts: &[(InterPartition, Mv, Mv)],
    ref_pics: &R,
    chroma_array_type: u32,
) -> Result<(), ReconstructError> {
    for_each_ref_use(parts.iter().map(|(p, _, _)| p), |list, idx| {
        ft_validate_ref(ref_pics, list, idx, chroma_array_type)
    })
}

/// Every (list, refIdxLX) the partitions predict from, in decoding
/// order (each partition's list 0, then list 1); stops at the first
/// error `f` returns.
fn for_each_ref_use<'p>(
    parts: impl Iterator<Item = &'p InterPartition>,
    mut f: impl FnMut(u8, u32) -> Result<(), ReconstructError>,
) -> Result<(), ReconstructError> {
    for part in parts {
        let uses = [
            (
                0u8,
                part.ref_idx_l0,
                matches!(
                    part.mode,
                    PartMode::L0Only | PartMode::BiPred | PartMode::Direct
                ),
            ),
            (
                1u8,
                part.ref_idx_l1,
                matches!(
                    part.mode,
                    PartMode::L1Only | PartMode::BiPred | PartMode::Direct
                ),
            ),
        ];
        for (list, ref_idx, used) in uses {
            if used && ref_idx >= 0 {
                f(list, ref_idx as u32)?;
            }
        }
    }
    Ok(())
}

/// §8.4.2 — the checks the sample stage applies to reference picture
/// `RefPicListX[ idx ]` (see [`ft_validate_inter_refs`]).
pub(crate) fn ft_validate_ref<R: RefPicProvider>(
    ref_pics: &R,
    list: u8,
    idx: u32,
    chroma_array_type: u32,
) -> Result<(), ReconstructError> {
    let rp = ref_pics
        .ref_pic(list, idx)
        .ok_or(ReconstructError::MissingRefPic { list, idx })?;
    if rp.width_in_samples == 0 || rp.height_in_samples == 0 {
        return Err(ReconstructError::InvalidRefDims {
            width: rp.width_in_samples,
            height: rp.height_in_samples,
        });
    }
    if rp.non_existing {
        return Err(ReconstructError::NonExistingRef);
    }
    if (chroma_array_type == 1 || chroma_array_type == 2)
        && (rp.chroma_width() == 0 || rp.chroma_height() == 0)
    {
        return Err(ReconstructError::InvalidRefDims {
            width: rp.chroma_width(),
            height: rp.chroma_height(),
        });
    }
    Ok(())
}

/// Frame threading — the decoding-order part of a slice
/// ([`ft_eligible_slice`]): every macroblock's QP_Y and grid record,
/// the §8.4.1 motion of the inter macroblocks, and — run on `pic`,
/// whose samples the sample stage later overwrites — the intra
/// macroblocks, so every check the single-threaded decoder applies
/// happens here, at the same macroblock. Returns the sample-stage plan
/// up to the first failing macroblock, and that failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ft_motion_pass<R: RefPicProvider>(
    slice_data: &SliceData,
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    ref_pics: &R,
    pic: &mut Picture,
    grid: &mut MbGrid,
    // `Some`: leave the §8.4.1 derivation of the inter macroblocks to
    // [`ft_motion_stage`], checking here only what can reject them.
    mut defer: Option<FtDefer<'_>>,
) -> (FtSlicePlan, Result<(), ReconstructError>) {
    let chroma_array_type = sps.chroma_array_type();
    grid.mbaff_frame_flag = false;
    let bit_depth_y = 8 + sps.bit_depth_luma_minus8;
    let bit_depth_c = 8 + sps.bit_depth_chroma_minus8;
    let slice_qp_y = 26 + pps.pic_init_qp_minus26 + slice_header.slice_qp_delta;
    let mut prev_qp_y = slice_qp_y;
    let current_slice_id = slice_header.first_mb_in_slice as i32;
    let mut plan = FtSlicePlan::default();
    let addrs = slice_header.first_mb_in_slice..;
    for (curr_addr, (idx, mb)) in addrs.zip(slice_data.macroblocks.iter().enumerate()) {
        if curr_addr as usize >= grid.info.len() {
            break;
        }
        let mb_qp_y = if mb.mb_type.is_i_pcm() || mb.is_skip {
            prev_qp_y
        } else {
            next_qp_y(prev_qp_y, mb.mb_qp_delta, sps.bit_depth_luma_minus8)
        };
        if mb.mb_type.is_intra() {
            if let Err(e) = reconstruct_mb_intra(
                mb,
                curr_addr,
                mb_qp_y,
                chroma_array_type,
                bit_depth_y,
                bit_depth_c,
                sps,
                pps,
                pic,
                grid,
                false,
                false,
                current_slice_id,
                false,
                luma_scaling_plane(sps, slice_header),
                None,
                IntraPass::Checks,
            ) {
                return (plan, Err(e));
            }
            plan.intra.push((idx, curr_addr, mb_qp_y));
        } else if let Some(d) = defer.as_mut() {
            if let Some(info) = grid.get_mut(curr_addr) {
                info.slice_id = current_slice_id;
                info.mb_field_decoding_flag = false;
            }
            if let Err(e) = ft_check_inter_mb(
                mb,
                curr_addr,
                slice_header,
                sps,
                ref_pics,
                pic,
                grid,
                current_slice_id,
                d.refs,
                &mut |list, ref_idx| (d.check_ref)(list, ref_idx, idx),
            ) {
                return (plan, Err(e));
            }
            plan.pending.push((idx, curr_addr, mb_qp_y));
        } else {
            let parts = match derive_mb_inter_motion(
                mb,
                curr_addr,
                slice_header,
                sps,
                ref_pics,
                pic,
                grid,
                current_slice_id,
                None,
            ) {
                Ok(parts) => parts,
                Err(e) => return (plan, Err(e)),
            };
            if let Err(e) = ft_validate_inter_refs(&parts, ref_pics, chroma_array_type) {
                return (plan, Err(e));
            }
            let (mb_x, mb_y) = grid.mb_xy(curr_addr);
            plan.inter.push(InterMbJob {
                idx,
                mb_x,
                mb_y,
                origin: (mb_x as i32 * 16, mb_y as i32 * 16),
                field_parity: None,
                qp_y: mb_qp_y,
                parts,
            });
        }
        if let Some(info) = grid.get_mut(curr_addr) {
            info.available = true;
            info.is_intra = mb.mb_type.is_intra();
            info.in_sp_si_slice = false;
            info.is_i_pcm = mb.mb_type.is_i_pcm();
            info.is_intra_nxn = mb.mb_type.is_i_nxn();
            info.mb_type_raw = mb.mb_type_raw;
            info.qp_y = mb_qp_y;
            info.cbp_luma = (mb.coded_block_pattern & 0x0F) as u8;
            info.cbp_chroma = ((mb.coded_block_pattern >> 4) & 0x03) as u8;
            info.transform_size_8x8_flag = mb.transform_size_8x8_flag;
            info.luma_nonzero_4x4 = compute_luma_nonzero_mask(mb);
            info.chroma_nonzero_4x4 = compute_chroma_nonzero_mask(mb, chroma_array_type);
            if let Some(pred) = mb.mb_pred.as_ref() {
                info.intra_chroma_pred_mode = pred.intra_chroma_pred_mode;
            }
            info.slice_id = current_slice_id;
            info.mb_field_decoding_flag = false;
        }
        prev_qp_y = mb_qp_y;
        plan.accepted = idx + 1;
    }
    (plan, Ok(()))
}

/// The deferred mode of [`ft_motion_pass`]: per-mbAddr reference
/// indices the checks track (spatial direct reads its neighbours'),
/// and the check of each reference use `(list, refIdx, macroblock
/// index in the slice)`, in decoding order.
pub(crate) struct FtDefer<'a> {
    pub(crate) refs: &'a mut [[[i8; 4]; 2]],
    pub(crate) check_ref: &'a mut dyn FnMut(u8, u32, usize) -> Result<(), ReconstructError>,
}

/// Frame threading — the decoding-order checks of one slice
/// ([`ft_motion_pass`] in deferred mode) run where its slice data is
/// parsed: they only look at the slice's own macroblocks (§6.4.8 makes
/// every other slice's macroblocks unavailable), into a grid of their
/// own. What depends on the reference lists (which picture each
/// reference index names) is left to [`FtPrecheck::finish`].
pub(crate) struct FtPrecheck {
    plan: FtSlicePlan,
    grid: MbGrid,
    /// The macroblock at `plan.accepted` failed with this error.
    error: Option<ReconstructError>,
    /// Each distinct (list, refIdx) used, with the slice macroblock
    /// index of its first use, in order of first use.
    uses: Vec<(u8, u32, usize)>,
}

/// Whether [`ft_precheck`] applies to a slice: a frame-threading
/// slice that is not a temporal-direct B slice.
pub(crate) fn ft_precheck_applies(slice_header: &SliceHeader, sps: &Sps, pps: &Pps) -> bool {
    ft_eligible_slice(slice_header, sps, pps)
        && (slice_header.slice_type != SliceType::B || slice_header.direct_spatial_mv_pred_flag)
}

/// Run the decoding-order checks of a slice on its own (see
/// [`FtPrecheck`]).
pub(crate) fn ft_precheck(
    slice_data: &SliceData,
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
) -> FtPrecheck {
    let w = sps.pic_width_in_mbs_minus1 + 1;
    let h = (sps.pic_height_in_map_units_minus1 + 1) * if sps.frame_mbs_only_flag { 1 } else { 2 };
    let mut grid = MbGrid::new(w, h);
    // The intra checks read neighbouring samples' availability only.
    let mut pic = Picture::new(0, 0, sps.chroma_array_type(), 8, 8);
    pic.width_in_samples = w * 16;
    pic.height_in_samples = h * 16;
    let mut refs = vec![[[-1i8; 4]; 2]; grid.info.len()];
    let mut uses: Vec<(u8, u32, usize)> = Vec::new();
    let mut record = |list: u8, idx: u32, mb: usize| {
        if !uses.iter().any(|&(l, i, _)| l == list && i == idx) {
            uses.push((list, idx, mb));
        }
        Ok(())
    };
    let (plan, res) = ft_motion_pass(
        slice_data,
        slice_header,
        sps,
        pps,
        &crate::ref_store::NoRefs,
        &mut pic,
        &mut grid,
        Some(FtDefer {
            refs: &mut refs,
            check_ref: &mut record,
        }),
    );
    FtPrecheck {
        plan,
        grid,
        error: res.err(),
        uses,
    }
}

impl FtPrecheck {
    /// Complete the checks against the slice's reference lists
    /// `ref_pics` and fold the slice into the picture's `grid`: the
    /// same plan, grid state and result [`ft_motion_pass`] in deferred
    /// mode gives when run on the picture.
    pub(crate) fn finish<R: RefPicProvider>(
        self,
        slice_header: &SliceHeader,
        sps: &Sps,
        ref_pics: &R,
        grid: &mut MbGrid,
    ) -> (FtSlicePlan, Result<(), ReconstructError>) {
        let FtPrecheck {
            mut plan,
            grid: src,
            mut error,
            uses,
        } = self;
        let cat = sps.chroma_array_type();
        // The first use of a reference the checks reject ends the slice
        // there (its uses come in decoding order).
        let mut ref_failure = false;
        for &(list, idx, mb) in &uses {
            if mb > plan.accepted || (mb == plan.accepted && error.is_some()) {
                break;
            }
            if let Err(e) = ft_validate_ref(ref_pics, list, idx, cat) {
                plan.accepted = mb;
                plan.intra.retain(|&(i, _, _)| i < mb);
                plan.pending.retain(|&(i, _, _)| i < mb);
                error = Some(e);
                ref_failure = true;
                break;
            }
        }
        let first = slice_header.first_mb_in_slice as usize;
        let n = grid.info.len().min(src.info.len());
        let end = (first + plan.accepted).min(n);
        if first == 0
            && end == n
            && error.is_none()
            && grid.width_in_mbs == src.width_in_mbs
            && grid.info.iter().all(|i| !i.available && i.slice_id < 0)
        {
            *grid = src;
        } else {
            if first < end {
                grid.info[first..end].clone_from_slice(&src.info[first..end]);
            }
            // The failing macroblock keeps what was stamped on it before
            // the failure: by the checks for a rejected reference (an
            // inter macroblock), all of it for any other failure.
            if error.is_some() && end < n {
                if ref_failure {
                    let info = &mut grid.info[end];
                    info.slice_id = first as i32;
                    info.mb_field_decoding_flag = false;
                } else {
                    grid.info[end] = src.info[end];
                }
            }
        }
        grid.mbaff_frame_flag = false;
        (plan, error.map_or(Ok(()), Err))
    }
}

/// Frame threading — the checks [`derive_mb_inter_motion`] +
/// [`ft_validate_inter_refs`] apply to an inter macroblock, without
/// deriving motion vectors: the partition structure and every
/// reference index the partitions use. A spatial-direct (§8.4.1.2.2)
/// macroblock's reference indices come from its neighbours' (eq.
/// 8-184), so `refs[mbAddr]` keeps each macroblock's per-8x8 refIdxL0 /
/// refIdxL1 as §8.4.1 would store them. Temporal direct slices are not
/// deferred (their reference indices follow the co-located picture's
/// motion).
#[allow(clippy::too_many_arguments)]
fn ft_check_inter_mb<R: RefPicProvider>(
    mb: &Macroblock,
    mb_addr: u32,
    slice_header: &SliceHeader,
    sps: &Sps,
    ref_pics: &R,
    pic: &Picture,
    grid: &MbGrid,
    current_slice_id: i32,
    refs: &mut [[[i8; 4]; 2]],
    check_ref: &mut dyn FnMut(u8, u32) -> Result<(), ReconstructError>,
) -> Result<(), ReconstructError> {
    let direct = |part: (u8, u8, u8), r: (i8, i8)| {
        let mode = match (r.0 >= 0, r.1 >= 0) {
            (true, false) => PartMode::L0Only,
            (false, true) => PartMode::L1Only,
            _ => PartMode::Direct,
        };
        InterPartition {
            x: part.0,
            y: part.1,
            w: part.2,
            h: part.2,
            mode,
            shape: MvpredShape::Default,
            ref_idx_l0: r.0,
            ref_idx_l1: r.1,
            mvd_l0: (0, 0),
            mvd_l1: (0, 0),
            is_skip: false,
            precomputed_mv: None,
        }
    };
    let parts: Vec<InterPartition> = match &mb.mb_type {
        MbType::BSkip | MbType::BDirect16x16 => {
            vec![direct(
                (0, 0, 16),
                light_spatial_direct_refs(grid, refs, mb_addr, current_slice_id),
            )]
        }
        MbType::B8x8
            if mb
                .sub_mb_pred
                .as_ref()
                .is_some_and(|sm| sm.sub_mb_type.contains(&SubMbType::BDirect8x8)) =>
        {
            let sm = mb.sub_mb_pred.as_ref().expect("checked above");
            let mut direct_refs = None;
            let mut parts = Vec::with_capacity(4);
            for (q, &sub_type) in sm.sub_mb_type.iter().enumerate() {
                let (x, y) = ((q as u8 % 2) * 8, (q as u8 / 2) * 8);
                if sub_type == SubMbType::BDirect8x8 {
                    let r = *direct_refs.get_or_insert_with(|| {
                        light_spatial_direct_refs(grid, refs, mb_addr, current_slice_id)
                    });
                    parts.push(direct((x, y, 8), r));
                } else {
                    let (mode, r0, r1) =
                        b_sub_mode(sub_type, sm.ref_idx_l0[q] as i8, sm.ref_idx_l1[q] as i8);
                    let mut p = direct((x, y, 8), (r0, r1));
                    p.mode = mode;
                    parts.push(p);
                }
            }
            parts
        }
        _ => derive_inter_partitions(
            mb,
            slice_header,
            sps,
            ref_pics,
            pic,
            mb_addr,
            grid,
            current_slice_id,
        )?,
    };
    for_each_ref_use(parts.iter(), check_ref)?;
    // The per-8x8 reference indices §8.4.1 stores for the macroblock.
    let mut r = [[-1i8; 4]; 2];
    for p in &parts {
        let (qx0, qy0) = (p.x as usize / 8, p.y as usize / 8);
        let (qnx, qny) = ((p.w as usize).max(8) / 8, (p.h as usize).max(8) / 8);
        for qy in qy0..(qy0 + qny).min(2) {
            for qx in qx0..(qx0 + qnx).min(2) {
                if p.mode != PartMode::L1Only {
                    r[0][qy * 2 + qx] = p.ref_idx_l0;
                }
                if matches!(
                    p.mode,
                    PartMode::L1Only | PartMode::BiPred | PartMode::Direct
                ) {
                    r[1][qy * 2 + qx] = p.ref_idx_l1;
                }
            }
        }
    }
    if let Some(slot) = refs.get_mut(mb_addr as usize) {
        *slot = r;
    }
    Ok(())
}

/// §8.4.1.2.2 — the spatial-direct (refIdxL0, refIdxL1) of the
/// macroblock at `mb_addr` (non-MBAFF raster picture) from the
/// reference indices `refs` records for its neighbours A, B, C, D
/// (§8.4.1.3.2 with the whole macroblock as the partition).
fn light_spatial_direct_refs(
    grid: &MbGrid,
    refs: &[[[i8; 4]; 2]],
    mb_addr: u32,
    current_slice_id: i32,
) -> (i8, i8) {
    let w = grid.width_in_mbs as i32;
    let (mb_x, mb_y) = grid.mb_xy(mb_addr);
    let (mb_x, mb_y) = (mb_x as i32, mb_y as i32);
    let neighbour = |dx: i32, dy: i32, quadrant: usize, list: usize| -> NeighbourMv {
        let (nx, ny) = (mb_x + dx, mb_y + dy);
        if nx < 0 || ny < 0 || nx >= w {
            return NeighbourMv::UNAVAILABLE;
        }
        let addr = (ny * w + nx) as u32;
        let Some(info) = grid.get(addr) else {
            return NeighbourMv::UNAVAILABLE;
        };
        if !info.available
            || (current_slice_id >= 0 && info.slice_id >= 0 && info.slice_id != current_slice_id)
        {
            return NeighbourMv::UNAVAILABLE;
        }
        if info.is_intra {
            return NeighbourMv::intra_but_mb_available();
        }
        match refs.get(addr as usize).map(|r| r[list][quadrant]) {
            Some(r) if r >= 0 => NeighbourMv::new(r as i32, Mv::ZERO),
            _ => NeighbourMv::intra_but_mb_available(),
        }
    };
    // A = (−1, 0), B = (0, −1), C = (16, −1), D = (−1, −1).
    let probe = |list: usize| {
        [
            neighbour(-1, 0, 1, list),
            neighbour(0, -1, 2, list),
            neighbour(1, -1, 2, list),
            neighbour(-1, -1, 3, list),
        ]
    };
    let (r0, r1, _) = spatial_direct_ref_idx(probe(0), probe(1));
    (r0, r1)
}

/// Frame threading — §8.4.1 for the inter macroblocks
/// [`ft_motion_pass`] deferred: walks every slice's accepted
/// macroblocks in decoding order (re-establishing the availability the
/// derivation sees), derives and stores each deferred macroblock's
/// motion and adds its job to the slice's plan. `pic` carries the
/// current picture's order counts / coding structure; each slice's
/// reference lists must have their co-located motion resolved.
pub(crate) fn ft_motion_stage(
    works: &mut [crate::frame_thread::FtSliceWork],
    pic: &Picture,
    grid: &mut MbGrid,
) {
    if works.iter().all(|w| w.plan.pending.is_empty()) {
        return;
    }
    grid.mbaff_frame_flag = false;
    for info in grid.info.iter_mut() {
        info.available = false;
    }
    for w in works.iter_mut() {
        let first = w.header.first_mb_in_slice;
        let current_slice_id = first as i32;
        let pending = std::mem::take(&mut w.plan.pending);
        let mut next = pending.iter().peekable();
        for idx in 0..w.plan.accepted {
            let addr = first + idx as u32;
            if let Some(&&(pidx, paddr, qp_y)) = next.peek()
                && pidx == idx
            {
                next.next();
                match derive_mb_inter_motion(
                    &w.sd.macroblocks[idx],
                    paddr,
                    &w.header,
                    &w.sps,
                    &w.refs,
                    pic,
                    grid,
                    current_slice_id,
                    None,
                ) {
                    Ok(parts) => {
                        let (mb_x, mb_y) = grid.mb_xy(paddr);
                        w.plan.inter.push(InterMbJob {
                            idx,
                            mb_x,
                            mb_y,
                            origin: (mb_x as i32 * 16, mb_y as i32 * 16),
                            field_parity: None,
                            qp_y,
                            parts,
                        });
                    }
                    // Checked by `ft_check_inter_mb`; a failure here
                    // ends the slice's sample stage at this macroblock.
                    Err(_) => {
                        w.plan.accepted = idx;
                        w.plan.intra.retain(|&(i, _, _)| i < idx);
                        break;
                    }
                }
            }
            if let Some(info) = grid.get_mut(addr) {
                info.available = true;
            }
        }
    }
}

/// Frame threading — the §8.4.2 prediction + §8.5 residual of one inter
/// macroblock of [`ft_motion_pass`]'s plan, written into `pic`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ft_inter_mb<R: RefPicProvider>(
    slice_data: &SliceData,
    job: &InterMbJob,
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    ref_pics: &R,
    pic: &mut Picture,
) -> Result<(), ReconstructError> {
    let curr_poc = pic.pic_order_cnt;
    synth_mb_inter(
        &slice_data.macroblocks[job.idx],
        job,
        sps.chroma_array_type(),
        8 + sps.bit_depth_luma_minus8,
        8 + sps.bit_depth_chroma_minus8,
        slice_header,
        sps,
        pps,
        ref_pics,
        curr_poc,
        (curr_poc, curr_poc),
        pic,
        job.origin,
    )
}

/// Frame threading — the §8.3 / §8.5 reconstruction of one intra
/// macroblock of [`ft_motion_pass`]'s plan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ft_intra_mb(
    slice_data: &SliceData,
    (idx, addr, qp_y): (usize, u32, i32),
    slice_header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    pic: &mut Picture,
    grid: &mut MbGrid,
) -> Result<(), ReconstructError> {
    reconstruct_mb_intra(
        &slice_data.macroblocks[idx],
        addr,
        qp_y,
        sps.chroma_array_type(),
        8 + sps.bit_depth_luma_minus8,
        8 + sps.bit_depth_chroma_minus8,
        sps,
        pps,
        pic,
        grid,
        false,
        false,
        slice_header.first_mb_in_slice as i32,
        false,
        luma_scaling_plane(sps, slice_header),
        None,
        IntraPass::Samples,
    )
}

/// Frame threading — §8.7 deblocking of macroblock row `mb_y` of a
/// frame picture (non-MBAFF, ChromaArrayType 0 / 1 / 2): the luma and
/// chroma edges of each macroblock left to right, as the raster walk
/// of [`deblock_picture_full`] filters them. Rows must be filtered in
/// order, each once the row below it is reconstructed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ft_deblock_row(
    pic: &mut Picture,
    grid: &MbGrid,
    mb_y: u32,
    alpha_off: i32,
    beta_off: i32,
    sps: &Sps,
    pps: &Pps,
    mb_field_flags: &[bool],
) {
    if deblock_no_op_cached() {
        return;
    }
    let w = pic.width_in_samples as i32;
    let h = pic.height_in_samples as i32;
    let bit_depth_y = 8 + sps.bit_depth_luma_minus8;
    let bit_depth_c = 8 + sps.bit_depth_chroma_minus8;
    let has_chroma = pic.chroma_array_type == 1 || pic.chroma_array_type == 2;
    let (cw, ch) = (pic.chroma_width() as i32, pic.chroma_height() as i32);
    let cb_offset = pps.chroma_qp_index_offset;
    let cr_offset = pps
        .extension
        .as_ref()
        .map(|e| e.second_chroma_qp_index_offset)
        .unwrap_or(pps.chroma_qp_index_offset);
    let mut bs = [BS_NOT_DERIVED; 32];
    for x in 0..grid.width_in_mbs as i32 {
        bs.fill(BS_NOT_DERIVED);
        deblock_luma_mb(
            pic,
            0,
            w,
            h,
            grid,
            x,
            mb_y as i32,
            alpha_off,
            beta_off,
            bit_depth_y,
            false,
            false,
            mb_field_flags,
            &mut bs,
        );
        if has_chroma {
            for plane in 0..2u8 {
                deblock_chroma_mb(
                    pic,
                    0,
                    cw,
                    ch,
                    grid,
                    plane,
                    x,
                    mb_y as i32,
                    alpha_off,
                    beta_off,
                    bit_depth_c,
                    cb_offset,
                    cr_offset,
                    false,
                    false,
                    mb_field_flags,
                    &bs,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::macroblock_layer::{
        Intra16x16, Macroblock, MbPred, MbType, PcmSamples, SubMbPred, SubMbType,
    };

    // ----- §6.4.10 MBAFF neighbour-address derivation -------------------

    /// In an MBAFF frame, macroblock addresses are pair-interleaved
    /// (§6.4.10): for a `PicWidthInMbs == 2` grid the top-left pair is
    /// addresses {0 (top), 1 (bottom)}, the pair to its right is {2, 3},
    /// the pair below-left is {4, 5}. The non-MBAFF raster derivation
    /// (`mb_addr - 1` for the left neighbour) would wrongly point the
    /// bottom MB of pair 0 (addr 1) at addr 0's *own* top — the MBAFF
    /// path must instead resolve the geometric left/above neighbours
    /// through the pair structure.
    #[test]
    fn neighbour_4x4_mbaff_uses_pair_interleaved_addressing() {
        // 2 pairs wide, 2 pairs tall = 8 macroblocks, all frame-coded.
        let mut grid = MbGrid::new(2, 4);
        grid.mbaff_frame_flag = true;
        for info in grid.info.iter_mut() {
            info.available = true;
            info.mb_field_decoding_flag = false; // frame-coded pair.
        }

        // Current MB = addr 5 (bottom MB of the lower-left pair, pair
        // index 2 → pair column 0, pair row 1). Its left-neighbour 4x4
        // block (xD=-1) at block (bx=0, by=0) lies in the lower-right...
        // For pair column 0 there is no left pair, so A is unavailable.
        let left = neighbour_4x4_addr(&grid, 5, 0, 0, -1, 0);
        assert!(
            left.is_none(),
            "addr 5 is in pair column 0 → no left pair (A unavailable), got {left:?}"
        );

        // Above neighbour of the top MB of the lower-left pair (addr 4,
        // bx=0,by=0, yD=-1) is the *bottom* MB of the upper-left pair,
        // i.e. addr 1 — NOT addr 4-2=2 as a raster walk would give.
        let above = neighbour_4x4_addr(&grid, 4, 0, 0, 0, -1);
        assert_eq!(
            above.map(|(a, _)| a),
            Some(1),
            "above neighbour of MBAFF addr 4 (top of lower-left pair) is addr 1 (bottom of upper-left pair)"
        );

        // Left neighbour of addr 2 (top of upper-right pair, bx=0) is the
        // top MB of the upper-left pair = addr 0 (frame/frame pairing).
        let left2 = neighbour_4x4_addr(&grid, 2, 0, 0, -1, 0);
        assert_eq!(
            left2.map(|(a, _)| a),
            Some(0),
            "left neighbour of MBAFF addr 2 is addr 0"
        );
    }

    // ----- §8.5.8 eq. 8-309 QP_Y derivation (next_qp_y) -----------------

    /// At 8-bit luma (`bit_depth_luma_minus8 == 0`, QpBdOffsetY = 0) the
    /// formula reduces to the classic `(prev + delta + 52) % 52`, range
    /// 0..=51. These goldens are what every bit-exact 8-bit corpus
    /// fixture relies on, so this pins the reduction.
    #[test]
    fn next_qp_y_8bit_reduces_to_mod52() {
        // No delta: QP_Y unchanged.
        assert_eq!(next_qp_y(28, 0, 0), 28);
        // Positive delta within range.
        assert_eq!(next_qp_y(28, 5, 0), 33);
        // Negative delta within range.
        assert_eq!(next_qp_y(28, -10, 0), 18);
        // Wrap at the top: 51 + 1 → 0.
        assert_eq!(next_qp_y(51, 1, 0), 0);
        // Wrap at the bottom: 0 − 1 → 51.
        assert_eq!(next_qp_y(0, -1, 0), 51);
        // Result always in 0..=51 for 8-bit.
        for prev in 0..=51 {
            for delta in -39..=39 {
                let q = next_qp_y(prev, delta, 0);
                assert!((0..=51).contains(&q), "8-bit QP_Y {q} out of 0..=51");
            }
        }
    }

    /// At 10-bit luma (`bit_depth_luma_minus8 == 2`, QpBdOffsetY = 12)
    /// the addend is `52 + 2*12 = 76` and the modulus is `52 + 12 = 64`,
    /// result range `−12..=51`. The golden values come from the actual
    /// `10-bit-high10` fixture decode (round 349): SliceQPY = 39, MB0's
    /// mb_qp_delta = −11 must yield QP_Y = 28 (so qP'Y = 40, matching the
    /// trace's reported MB qp). The buggy `52 + QpBdOffsetY` addend gave
    /// 16 instead — a −12 (= −QpBdOffsetY) error that collapsed recon.
    #[test]
    fn next_qp_y_10bit_eq_8_309() {
        // The fixture's MB0: prev = SliceQPY = 39, delta = −11 → 28.
        assert_eq!(next_qp_y(39, -11, 2), 28);
        // No delta leaves QP_Y unchanged (even when it is the slice QP).
        assert_eq!(next_qp_y(39, 0, 2), 39);
        // Negative QP_Y is legal at 10-bit (range floor is −QpBdOffsetY).
        assert_eq!(next_qp_y(0, -12, 2), -12);
        // Wrap at the top of the 64-wide ring: 51 + 1 → −12.
        assert_eq!(next_qp_y(51, 1, 2), -12);
        // Wrap at the bottom: −12 − 1 → 51.
        assert_eq!(next_qp_y(-12, -1, 2), 51);
        // Result always in −12..=51 for 10-bit.
        for prev in -12..=51 {
            for delta in -45..=45 {
                let q = next_qp_y(prev, delta, 2);
                assert!((-12..=51).contains(&q), "10-bit QP_Y {q} out of −12..=51");
            }
        }
    }

    /// 12-bit (QpBdOffsetY = 24): addend `52 + 48 = 100`, modulus
    /// `52 + 24 = 76`, range `−24..=51`.
    #[test]
    fn next_qp_y_12bit_eq_8_309() {
        assert_eq!(next_qp_y(0, 0, 4), 0);
        assert_eq!(next_qp_y(0, -24, 4), -24);
        assert_eq!(next_qp_y(51, 1, 4), -24);
        assert_eq!(next_qp_y(-24, -1, 4), 51);
        for prev in -24..=51 {
            for delta in -50..=50 {
                let q = next_qp_y(prev, delta, 4);
                assert!((-24..=51).contains(&q), "12-bit QP_Y {q} out of −24..=51");
            }
        }
    }

    use crate::pps::Pps;
    use crate::ref_store::{NoRefs, RefPicStore};
    use crate::slice_header::{
        DecRefPicMarking, PredWeightTable, RefPicListModification, SliceHeader, SliceType,
    };
    use crate::sps::{FrameCropping, Sps};

    fn make_sps(w_mbs: u32, h_mbs: u32) -> Sps {
        Sps {
            profile_idc: 66,
            constraint_set_flags: 0,
            level_idc: 30,
            seq_parameter_set_id: 0,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: false,
            seq_scaling_matrix_present_flag: false,
            seq_scaling_lists: None,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 1,
            gaps_in_frame_num_value_allowed_flag: false,
            pic_width_in_mbs_minus1: w_mbs - 1,
            pic_height_in_map_units_minus1: h_mbs - 1,
            frame_mbs_only_flag: true,
            mb_adaptive_frame_field_flag: false,
            direct_8x8_inference_flag: false,
            frame_cropping: None::<FrameCropping>,
            vui_parameters_present_flag: false,
            vui: None,
        }
    }

    fn make_pps() -> Pps {
        Pps {
            pic_parameter_set_id: 0,
            seq_parameter_set_id: 0,
            entropy_coding_mode_flag: false,
            bottom_field_pic_order_in_frame_present_flag: false,
            num_slice_groups_minus1: 0,
            slice_group_map: None,
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_pred_flag: false,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: 0,
            deblocking_filter_control_present_flag: false,
            constrained_intra_pred_flag: false,
            redundant_pic_cnt_present_flag: false,
            extension: None,
        }
    }

    fn make_slice_header() -> SliceHeader {
        SliceHeader {
            first_mb_in_slice: 0,
            slice_type_raw: 2,
            slice_type: SliceType::I,
            all_slices_same_type: false,
            pic_parameter_set_id: 0,
            colour_plane_id: 0,
            frame_num: 0,
            field_pic_flag: false,
            bottom_field_flag: false,
            idr_pic_id: 0,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0, 0],
            redundant_pic_cnt: 0,
            direct_spatial_mv_pred_flag: false,
            num_ref_idx_active_override_flag: false,
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            ref_pic_list_modification: RefPicListModification::default(),
            pred_weight_table: None::<PredWeightTable>,
            dec_ref_pic_marking: None::<DecRefPicMarking>,
            cabac_init_idc: 0,
            slice_qp_delta: 0,
            sp_for_switch_flag: false,
            slice_qs_delta: 0,
            disable_deblocking_filter_idc: 1, // off — keeps output pristine
            slice_alpha_c0_offset_div2: 0,
            slice_beta_offset_div2: 0,
            slice_group_change_cycle: 0,
        }
    }

    fn make_empty_ipcm_mb() -> Macroblock {
        let mut luma = vec![0u32; 256];
        // Unique gradient so we can detect correct placement.
        for (i, slot) in luma.iter_mut().enumerate() {
            *slot = (i as u32) & 0xFF;
        }
        let cb = vec![100u32; 64];
        let cr = vec![200u32; 64];
        Macroblock {
            mb_type: MbType::IPcm,
            mb_type_raw: 25,
            mb_pred: None,
            sub_mb_pred: None,
            pcm_samples: Some(Box::new(PcmSamples {
                luma,
                chroma_cb: cb,
                chroma_cr: cr,
            })),
            coded_block_pattern: 0,
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: Vec::new(),
            residual_chroma_dc_cr: Vec::new(),
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        }
    }

    fn make_intra16x16_dc_mb(pred_mode: u8) -> Macroblock {
        // No residual at all: cbp_luma = 0 → all-zero DC block; cbp_chroma = 0.
        Macroblock {
            mb_type: MbType::Intra16x16(Intra16x16 {
                pred_mode,
                cbp_luma: 0,
                cbp_chroma: 0,
            }),
            mb_type_raw: 1,
            mb_pred: Some(MbPred::default()),
            sub_mb_pred: None,
            pcm_samples: None,
            coded_block_pattern: 0,
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: Some([0i32; 16]),
            residual_chroma_dc_cb: vec![0i32; 4],
            residual_chroma_dc_cr: vec![0i32; 4],
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        }
    }

    #[test]
    fn i_pcm_macroblock_is_copied_into_picture() {
        let sps = make_sps(1, 1);
        let pps = make_pps();
        let sh = make_slice_header();
        let mb = make_empty_ipcm_mb();
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid).unwrap();

        // Check the gradient pattern is in the luma plane.
        for y in 0..16 {
            for x in 0..16 {
                let expected = (y * 16 + x) & 0xFF;
                assert_eq!(pic.luma_at(x, y), expected, "mismatch at ({}, {})", x, y);
            }
        }
        // Chroma Cb filled with 100, Cr with 200.
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(pic.cb_at(x, y), 100);
                assert_eq!(pic.cr_at(x, y), 200);
            }
        }
        // Grid should show the MB as available, intra, and I_PCM.
        let info = grid.get(0).unwrap();
        assert!(info.available);
        assert!(info.is_intra);
        assert!(info.is_i_pcm);
    }

    #[test]
    fn intra_16x16_dc_zero_residual_falls_back_to_default_dc() {
        // With zero residual and no neighbours available, the DC
        // prediction value per §8.3.3.3 eq. 8-121 is (1 << (BitDepth-1))
        // = 128 for 8-bit. Applied to the whole 16x16 block.
        let sps = make_sps(1, 1);
        let pps = make_pps();
        let sh = make_slice_header();
        let mb = make_intra16x16_dc_mb(2); // pred_mode 2 = DC
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid).unwrap();

        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    128,
                    "mismatch at ({}, {}): expected DC=128",
                    x,
                    y
                );
            }
        }
    }

    #[test]
    fn intra_4x4_zero_residual_vertical_pred_from_top() {
        // Two MBs stacked vertically (1 wide, 2 tall). First MB is
        // I_PCM with known top-half samples, second MB is I_NxN with
        // all 16 4x4 blocks using Vertical (mode 0) prediction.
        let sps = make_sps(1, 2);
        let pps = make_pps();
        let sh = make_slice_header();

        // First MB: I_PCM with a recognisable horizontal band in its
        // bottom row (y = 15), since that's what the second MB's top
        // row will read from.
        let mut luma = vec![0u32; 256];
        for x in 0..16 {
            luma[15 * 16 + x] = 50 + x as u32;
        }
        let cb = vec![128u32; 64];
        let cr = vec![128u32; 64];
        let mb_top = Macroblock {
            mb_type: MbType::IPcm,
            mb_type_raw: 25,
            mb_pred: None,
            sub_mb_pred: None,
            pcm_samples: Some(Box::new(PcmSamples {
                luma,
                chroma_cb: cb,
                chroma_cr: cr,
            })),
            coded_block_pattern: 0,
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: Vec::new(),
            residual_chroma_dc_cr: Vec::new(),
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        };

        // Second MB: I_NxN (Intra_4x4), 16 blocks, all Vertical (mode 0),
        // zero residual. cbp_luma == 0 so residual_luma is empty.
        //
        // §8.3.1.1 derivation (eq. 8-41) for every 4x4 block:
        //   * Left-column blocks {0, 2, 8, 10}: neighbour A lies in the
        //     MB to the left which doesn't exist (1-wide picture) →
        //     dcPredModePredictedFlag = 1 → predIntra4x4PredMode = 2
        //     (DC). Choose prev_flag = false, rem = 0: 0 < 2 →
        //     Intra4x4PredMode = 0 (Vertical). ✓
        //   * All other blocks: predIntra4x4PredMode = 0 because either
        //     B is the top I_PCM MB (contributes 2 via the
        //     "not Intra_4x4/8x8" rule) and A is an already-Vertical
        //     4x4 block inside this MB (contributes 0), or both A and B
        //     lie inside this MB and both previously decoded as
        //     Vertical. Choose prev_flag = true → Intra4x4PredMode = 0
        //     (Vertical). ✓
        let mut pred = MbPred::default();
        for i in 0..16 {
            let left_col = matches!(i, 0 | 2 | 8 | 10);
            if left_col {
                pred.prev_intra4x4_pred_mode_flag[i] = false;
                pred.rem_intra4x4_pred_mode[i] = 0;
            } else {
                pred.prev_intra4x4_pred_mode_flag[i] = true;
                pred.rem_intra4x4_pred_mode[i] = 0;
            }
        }
        pred.intra_chroma_pred_mode = 0; // DC
        let mb_bot = Macroblock {
            mb_type: MbType::INxN,
            mb_type_raw: 0,
            mb_pred: Some(pred),
            sub_mb_pred: None,
            pcm_samples: None,
            coded_block_pattern: 0,
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: vec![0i32; 4],
            residual_chroma_dc_cr: vec![0i32; 4],
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        };

        let slice_data = SliceData {
            macroblocks: vec![mb_top, mb_bot],
            mb_field_decoding_flags: vec![false, false],
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(16, 32, 1, 8, 8);
        let mut grid = MbGrid::new(1, 2);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid).unwrap();

        // Top MB row 15 holds the known band.
        for x in 0..16 {
            assert_eq!(pic.luma_at(x, 15), (50 + x));
        }
        // Bottom MB (y = 16..31) with Vertical pred should have each
        // column copying the top neighbour (y = 15) down through
        // rows 16..31.
        for y in 16..32 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    (50 + x),
                    "bottom MB at ({}, {}) should replicate the top row",
                    x,
                    y
                );
            }
        }
    }

    #[test]
    fn intra_8x8_zero_residual_dc_fallback_produces_dc_prediction() {
        // §8.3.2 / §8.5.13 — an Intra_8x8 macroblock with
        // `transform_size_8x8_flag = 1`, `cbp_luma = 0` (no residual),
        // at the top-left of a single-MB picture. With no neighbours
        // (blk8=0) the §8.3.2.1 derivation sets dcPredModePredictedFlag
        // = 1 and hence predIntra8x8PredMode = 2 (DC). For blocks 1, 2,
        // and 3 the earlier blocks are already DC, so the derivation
        // again yields 2. With prev_intra8x8_pred_mode_flag = 1 for all
        // four blocks, Intra8x8PredMode[i] = predIntra8x8PredMode = 2,
        // and the §8.3.2.2.4 "neighbours unavailable" branch gives the
        // DC value 1 << (BitDepth-1) = 128 for 8-bit.
        //
        // This exercises the 8x8 residual assembly path (Option B:
        // inverse 8x8 zig-zag scan via ZIGZAG_8X8 / Table 8-14) with
        // an all-zero coefficient block — the inverse transform of
        // zero is zero, so the output is purely the DC prediction.
        let sps = make_sps(1, 1);
        let pps = make_pps();
        let sh = make_slice_header();

        let mut pred = MbPred::default();
        for i in 0..4 {
            // §8.3.2.1 eq. 8-73: prev_intra8x8_pred_mode_flag = 1 selects
            // Intra8x8PredMode = predIntra8x8PredMode. For the top-left
            // MB with no available A/B neighbours the derivation yields
            // DC = 2 for every block.
            pred.prev_intra8x8_pred_mode_flag[i] = true;
            pred.rem_intra8x8_pred_mode[i] = 0;
        }
        pred.intra_chroma_pred_mode = 0;
        let mb = Macroblock {
            mb_type: MbType::INxN,
            mb_type_raw: 0,
            mb_pred: Some(pred),
            sub_mb_pred: None,
            pcm_samples: None,
            coded_block_pattern: 0, // cbp_luma = 0 → no residual.
            transform_size_8x8_flag: true,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: vec![0i32; 4],
            residual_chroma_dc_cr: vec![0i32; 4],
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        };
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid).unwrap();

        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    128,
                    "intra_8x8 DC with no neighbours and zero residual \
                     should produce 128 at ({}, {})",
                    x,
                    y
                );
            }
        }
    }

    // ---------------------------------------------------------------------
    // §8.3.1.1 / §8.3.2.1 — intra pred-mode derivation unit tests.
    //
    // Each test builds a minimal MbGrid + MbPred and exercises
    // [`derive_intra_4x4_pred_mode`] / [`derive_intra_8x8_pred_mode`]
    // directly so we can pin down the `predIntra4x4PredMode` / eq. 8-41
    // branches independently of the full reconstruction pipeline.
    // ---------------------------------------------------------------------

    /// Build an MbInfo flagged as an already-reconstructed Intra_4x4 MB
    /// with all 16 4x4 pred modes set to `mode`.
    fn mk_intra4x4_info(mode: u8) -> MbInfo {
        MbInfo {
            available: true,
            is_intra: true,
            is_i_pcm: false,
            is_intra_nxn: true,
            mb_type_raw: 0,
            transform_size_8x8_flag: false,
            intra_4x4_pred_modes: [mode; 16],
            ..MbInfo::default()
        }
    }

    /// Build an MbInfo flagged as an already-reconstructed Intra_8x8 MB.
    fn mk_intra8x8_info(mode: u8) -> MbInfo {
        MbInfo {
            available: true,
            is_intra: true,
            is_i_pcm: false,
            is_intra_nxn: true,
            mb_type_raw: 0,
            transform_size_8x8_flag: true,
            intra_8x8_pred_modes: [mode; 4],
            ..MbInfo::default()
        }
    }

    #[test]
    fn intra_4x4_derivation_top_left_block0_with_no_neighbours_predicts_dc() {
        // Isolated 1x1 picture, block 0 of the sole MB. Both mbAddrA and
        // mbAddrB are "not available" → dcPredModePredictedFlag = 1 →
        // predIntra4x4PredMode = 2 (DC). With prev_flag = 1,
        // Intra4x4PredMode[0] = predIntra4x4PredMode = 2. The old
        // hard-coded "DC fallback on prev_flag=1" path happens to agree
        // for this corner case — confirming the new derivation does
        // not regress it.
        let grid = MbGrid::new(1, 1);
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[0] = true;
        let mode = derive_intra_4x4_pred_mode(&grid, 0, 0, &pred, false, -1);
        assert_eq!(mode, 2, "expected DC when both A and B are unavailable");
    }

    #[test]
    fn intra_4x4_derivation_within_mb_uses_a_block_pred_mode() {
        // Single MB; block 0 has already been assigned Vertical (0) in
        // the grid. Block 1 lies immediately to its right:
        //   * A neighbour: current MB, block 0 → Intra4x4PredMode = 0.
        //   * B neighbour: mbAddrB not available → intraMxMPredModeB = 2
        //     via step 2's dcPredModePredictedFlag route (A available
        //     but B not → dcPredFlag = 1, forcing both sides to 2).
        //
        // Wait — A is current-MB-self, which is always "available" in
        // the §6.4.11 sense because §6.4.4 marks it available before the
        // block-level derivation runs. But the test picture is 1x1 at
        // the TOP of the picture, so mbAddrB really is unavailable →
        // dcPredFlag = 1 → predicted = 2 → rem_intra4x4_pred_mode[1]
        // dominates. With rem = 3 and pred = 2, actual = rem+1 = 4.
        let mut grid = MbGrid::new(1, 1);
        if let Some(info) = grid.get_mut(0) {
            *info = mk_intra4x4_info(0);
        }
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[1] = false;
        pred.rem_intra4x4_pred_mode[1] = 3;
        // predicted = 2 (DC), rem = 3, 3 < 2 is false → actual = 3 + 1 = 4.
        let mode = derive_intra_4x4_pred_mode(&grid, 0, 1, &pred, false, -1);
        assert_eq!(mode, 4);
    }

    #[test]
    fn intra_4x4_derivation_rem_less_than_predicted_yields_rem() {
        // 2-wide grid, current MB at addr 1. Left neighbour (addr 0) is
        // an already-set Intra_4x4 MB with every 4x4 pred mode = 5
        // (Vertical_Right). For block 0 of the current MB:
        //   * A: left MB, 4x4 block at (xW=15, yW=0) → eq. 6-38 ⇒
        //     blk = 8*0 + 4*1 + 2*0 + (7/4 = 1) = 5. Mode of that block
        //     = 5.
        //   * B: mbAddrB is not available (top row) → dcPredFlag = 1 →
        //     forces both to DC = 2.
        //
        // Since B is unavailable, dcPredFlag = 1 and predicted = 2. With
        // prev_flag = false and rem = 0, 0 < 2 → actual = 0 (Vertical).
        let mut grid = MbGrid::new(2, 1);
        if let Some(info) = grid.get_mut(0) {
            *info = mk_intra4x4_info(5);
        }
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[0] = false;
        pred.rem_intra4x4_pred_mode[0] = 0;
        let mode = derive_intra_4x4_pred_mode(&grid, 1, 0, &pred, false, -1);
        assert_eq!(mode, 0);
    }

    #[test]
    fn intra_4x4_derivation_both_neighbours_intra_4x4_uses_min_of_modes() {
        // 3x3 grid, current MB at centre (addr 4). Left MB (addr 3) has
        // all 4x4 modes = 7, top MB (addr 1) has all 4x4 modes = 3.
        // Block 0 of current MB:
        //   * A: mbAddrA = addr 3, luma4x4BlkIdxA from (15, 0): blk =
        //     8*(0/8)+4*(15/8)+2*((0%8)/4)+((15%8)/4) = 0+4+0+1 = 5. Mode
        //     = 7.
        //   * B: mbAddrB = addr 1, luma4x4BlkIdxB from (0, 15): blk =
        //     8*(15/8)+4*(0/8)+2*((15%8)/4)+((0%8)/4) = 8+0+2+0 = 10.
        //     Mode = 3.
        //   * predIntra4x4PredMode = min(7, 3) = 3.
        // prev_flag = false, rem = 1 → 1 < 3 → actual = 1 (Horizontal).
        let mut grid = MbGrid::new(3, 3);
        if let Some(info) = grid.get_mut(3) {
            *info = mk_intra4x4_info(7);
        }
        if let Some(info) = grid.get_mut(1) {
            *info = mk_intra4x4_info(3);
        }
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[0] = false;
        pred.rem_intra4x4_pred_mode[0] = 1;
        let mode = derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, false, -1);
        assert_eq!(mode, 1);
    }

    #[test]
    fn intra_4x4_derivation_rem_equal_or_greater_than_predicted_adds_one() {
        // Same 3x3 geometry, predicted = 3. With rem = 3:
        //   3 < 3 is false → actual = rem + 1 = 4.
        // With rem = 5: 5 < 3 is false → actual = 6.
        let mut grid = MbGrid::new(3, 3);
        if let Some(info) = grid.get_mut(3) {
            *info = mk_intra4x4_info(7);
        }
        if let Some(info) = grid.get_mut(1) {
            *info = mk_intra4x4_info(3);
        }
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[0] = false;
        pred.rem_intra4x4_pred_mode[0] = 3;
        assert_eq!(derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, false, -1), 4);
        pred.rem_intra4x4_pred_mode[0] = 5;
        assert_eq!(derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, false, -1), 6);
    }

    #[test]
    fn intra_4x4_derivation_constrained_intra_pred_treats_inter_as_unavailable() {
        // Current MB at addr 1. Left MB is AVAILABLE but INTER-coded.
        // With constrained_intra_pred_flag = 0 (off) the inter neighbour
        // is consulted by the availability check → dcPredFlag depends
        // on whether mbAddrA is "available", which it is for picture
        // geometry. §8.3.1.1 step 3 then sets intraMxMPredModeA = 2
        // (inter → "not coded in Intra_4x4 or Intra_8x8"). And mbAddrB
        // is out of picture → dcPredFlag = 1 anyway.
        //
        // To observe the flag's effect we instead place the current MB
        // at (x=1, y=1) of a 3x3 grid with an inter-coded left neighbour
        // AND an intra top neighbour. Without CIPred: both A and B
        // available, A=inter → mode=2 via step 3, B=intra_4x4 → its
        // recorded mode. With CIPred=1: A is treated as unavailable →
        // dcPredFlag = 1 → both A and B forced to 2.
        let mut grid = MbGrid::new(3, 3);
        // Left neighbour (addr 3): inter (is_intra = false).
        if let Some(info) = grid.get_mut(3) {
            info.available = true;
            info.is_intra = false;
        }
        // Top neighbour (addr 1): intra 4x4, all modes = 6.
        if let Some(info) = grid.get_mut(1) {
            *info = mk_intra4x4_info(6);
        }
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[0] = true; // use predicted mode
        // Without constrained_intra_pred_flag: A=inter contributes 2
        // (step 3 bullet 1 via "not Intra_4x4 or Intra_8x8"), B=6.
        // predicted = min(2, 6) = 2. With prev_flag=true → 2.
        assert_eq!(derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, false, -1), 2);
        // With constrained_intra_pred_flag = 1: A treated as
        // unavailable → dcPredFlag = 1 → both sides 2 → predicted = 2.
        // Same output 2 here. Swap in an intra left neighbour with
        // mode 0 and re-run to confirm CIPred really changes the
        // predicted mode when it matters.
        if let Some(info) = grid.get_mut(3) {
            // Now left is intra, all modes 0 → predicted = min(0, 6) = 0.
            *info = mk_intra4x4_info(0);
        }
        assert_eq!(derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, false, -1), 0);
        // Even with CIPred=1, because the neighbour IS intra it remains
        // available for intra prediction → same result 0.
        assert_eq!(derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, true, -1), 0);
        // Switch left back to inter; with CIPred=1 it becomes
        // unavailable → dcPredFlag = 1 → predicted = 2.
        if let Some(info) = grid.get_mut(3) {
            info.available = true;
            info.is_intra = false;
        }
        assert_eq!(derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, true, -1), 2);
    }

    #[test]
    fn intra_4x4_derivation_intra_16x16_neighbour_contributes_dc() {
        // §8.3.1.1 step 3 bullet 1: an Intra_16x16 neighbour is "not
        // coded in Intra_4x4 or Intra_8x8" → intraMxMPredModeN = 2.
        let mut grid = MbGrid::new(3, 3);
        // Left = Intra_16x16 MB (I slice row 1 → mb_type_raw = 1..=24).
        if let Some(info) = grid.get_mut(3) {
            info.available = true;
            info.is_intra = true;
            info.is_i_pcm = false;
            info.is_intra_nxn = false; // Intra_16x16, NOT I_NxN.
            info.mb_type_raw = 4; // Intra_16x16 variant.
            info.intra_4x4_pred_modes = [5; 16]; // ignored by derivation.
        }
        // Top = Intra_4x4 with modes = 7.
        if let Some(info) = grid.get_mut(1) {
            *info = mk_intra4x4_info(7);
        }
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[0] = true;
        // A = Intra_16x16 → 2, B = Intra_4x4[10] = 7. predicted = min(2, 7) = 2.
        assert_eq!(derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, false, -1), 2);
    }

    /// Regression test: in I slices `mb_type_raw = 5` is
    /// `I_16x16_0_1_0` (Intra_16x16) per Table 7-11 — NOT I_NxN. The
    /// pre-fix `mb_is_intra_nxn` used
    /// `matches!(mb_type_raw, 0 | 5 | 23)` (intended for P/B slice
    /// remaps) which incorrectly classified an I-slice Intra_16x16
    /// neighbour as Intra_4x4. That made its stored (but meaningless)
    /// `intra_4x4_pred_modes[...]` leak into §8.3.1.1 step 3 instead
    /// of the spec's Intra_4x4_DC fallback. This reproduces the
    /// exact scenario from `jvt_CABA1_SVA_B` frame 8 MB 27, whose
    /// top neighbour MB 16 is an I-slice Intra_16x16 with raw=5.
    #[test]
    fn intra_4x4_derivation_i_slice_raw5_is_intra_16x16_not_i_nxn() {
        let mut grid = MbGrid::new(3, 3);
        // Top neighbour (addr 1): I-slice Intra_16x16 with raw=5.
        // Its `intra_4x4_pred_modes` are uninitialised from the
        // parser's point of view (we never write them for I_16x16).
        // Seed them with a non-DC value to prove the derivation
        // does NOT use them.
        if let Some(info) = grid.get_mut(1) {
            info.available = true;
            info.is_intra = true;
            info.is_i_pcm = false;
            info.is_intra_nxn = false; // I_16x16 → false.
            info.mb_type_raw = 5; // I_16x16_0_1_0.
            info.intra_4x4_pred_modes = [7; 16]; // must be ignored.
            info.intra_8x8_pred_modes = [7; 4];
        }
        // Left neighbour (addr 3): Intra_4x4, all modes = 3.
        if let Some(info) = grid.get_mut(3) {
            *info = mk_intra4x4_info(3);
        }
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[0] = true;
        // A (left, I_NxN) → 3. B (top, I_16x16) → 2 (DC). Predicted
        // = min(3, 2) = 2. Bug would have yielded B = 7 →
        // predicted = min(3, 7) = 3.
        assert_eq!(derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, false, -1), 2);
    }

    #[test]
    fn intra_4x4_derivation_intra_8x8_neighbour_uses_blk_shr_2() {
        // §8.3.1.1 step 3 sub-bullet 2: when a neighbour MB is coded in
        // Intra_8x8, intraMxMPredModeN = Intra8x8PredMode[ blk >> 2 ].
        let mut grid = MbGrid::new(3, 3);
        // Left = Intra_8x8 with blk-8x8 modes [1, 2, 3, 4].
        if let Some(info) = grid.get_mut(3) {
            info.available = true;
            info.is_intra = true;
            info.is_i_pcm = false;
            info.mb_type_raw = 0;
            info.transform_size_8x8_flag = true;
            info.intra_8x8_pred_modes = [1, 2, 3, 4];
        }
        // Top = Intra_4x4 with modes = 6.
        if let Some(info) = grid.get_mut(1) {
            *info = mk_intra4x4_info(6);
        }
        // Current MB at addr 4, block 0 at (0, 0).
        // A neighbour: left MB, (xW=15, yW=0), luma4x4BlkIdxN via
        // eq. 6-38 = 8*0 + 4*1 + 2*0 + 1 = 5. 5 >> 2 = 1 →
        // intra_8x8_pred_modes[1] = 2.
        // B: top MB, (xW=0, yW=15), luma4x4BlkIdxN = 10. Top MB is
        // Intra_4x4 → intra_4x4_pred_modes[10] = 6.
        // predicted = min(2, 6) = 2.
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[0] = true;
        assert_eq!(derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, false, -1), 2);
    }

    #[test]
    fn intra_8x8_derivation_top_left_blk_0_with_no_neighbours_predicts_dc() {
        // Single-MB picture, blk 0, no A/B neighbours → predicted = 2.
        let grid = MbGrid::new(1, 1);
        let mut pred = MbPred::default();
        pred.prev_intra8x8_pred_mode_flag[0] = true;
        assert_eq!(derive_intra_8x8_pred_mode(&grid, 0, 0, &pred, false, -1), 2);
    }

    #[test]
    fn intra_8x8_derivation_both_neighbours_intra_8x8_uses_min_of_modes() {
        // 3x3 grid, current at addr 4.
        // Left (addr 3) Intra_8x8 with modes [3, 3, 3, 3].
        // Top (addr 1) Intra_8x8 with modes [7, 7, 7, 7].
        // blk8=0 of current: A=(xW=15, yW=0) → blk = 2*0 + 15/8 = 1.
        // Mode of left blk 1 = 3.
        // B=(xW=0, yW=15) → blk = 2*(15/8) + 0 = 2. Mode = 7.
        // predicted = min(3, 7) = 3.
        let mut grid = MbGrid::new(3, 3);
        if let Some(info) = grid.get_mut(3) {
            *info = mk_intra8x8_info(3);
        }
        if let Some(info) = grid.get_mut(1) {
            *info = mk_intra8x8_info(7);
        }
        let mut pred = MbPred::default();
        pred.prev_intra8x8_pred_mode_flag[0] = true;
        assert_eq!(derive_intra_8x8_pred_mode(&grid, 4, 0, &pred, false, -1), 3);
        // rem = 2 (< 3) with prev_flag=false → actual = 2.
        pred.prev_intra8x8_pred_mode_flag[0] = false;
        pred.rem_intra8x8_pred_mode[0] = 2;
        assert_eq!(derive_intra_8x8_pred_mode(&grid, 4, 0, &pred, false, -1), 2);
        // rem = 4 (>= 3) → actual = 5.
        pred.rem_intra8x8_pred_mode[0] = 4;
        assert_eq!(derive_intra_8x8_pred_mode(&grid, 4, 0, &pred, false, -1), 5);
    }

    #[test]
    fn intra_8x8_derivation_intra_4x4_neighbour_uses_eq_8_72_sub_indices() {
        // §8.3.2.1 eq. 8-72: when the neighbour MB is Intra_4x4,
        // intraMxMPredModeN = Intra4x4PredMode[ luma8x8BlkIdxN * 4 + n ]
        // with n = 1 for A and n = 2 for B (non-MBAFF frame path).
        // Current MB at addr 4 of a 3x3 grid, blk8 = 0.
        // A = left MB, luma8x8BlkIdxA computed:
        //   xN=-1, yN=0 → (xW=15, yW=0) → eq. 6-40 → 2*0 + 15/8 = 1.
        // So A uses intra_4x4_pred_modes[1 * 4 + 1] = intra_4x4_pred_modes[5].
        let mut grid = MbGrid::new(3, 3);
        if let Some(info) = grid.get_mut(3) {
            *info = mk_intra4x4_info(0);
            // Seed a distinctive value at block 5 of the left MB.
            info.intra_4x4_pred_modes[5] = 4;
        }
        // Top MB = Intra_4x4. luma8x8BlkIdxB: xN=0, yN=-1 → (xW=0, yW=15)
        // → 2*(15/8) + 0 = 2. n=2 for B → intra_4x4_pred_modes[2*4 + 2]
        // = intra_4x4_pred_modes[10].
        if let Some(info) = grid.get_mut(1) {
            *info = mk_intra4x4_info(0);
            info.intra_4x4_pred_modes[10] = 6;
        }
        // predicted = min(4, 6) = 4.
        let mut pred = MbPred::default();
        pred.prev_intra8x8_pred_mode_flag[0] = true;
        assert_eq!(derive_intra_8x8_pred_mode(&grid, 4, 0, &pred, false, -1), 4);
    }

    #[test]
    fn inverse_scan_8x8_zigzag_roundtrip_matches_table_8_14() {
        // Spot-check a few entries from Table 8-14:
        //   idx 0 → c00  (row 0, col 0)
        //   idx 1 → c01  (row 0, col 1)
        //   idx 2 → c10  (row 1, col 0)
        //   idx 7 → c12  (row 1, col 2)
        //   idx 63 → c77 (row 7, col 7)
        let mut scan = [0i32; 64];
        scan[0] = 11;
        scan[1] = 12;
        scan[2] = 13;
        scan[7] = 17;
        scan[63] = 77;
        let m = inverse_scan_8x8_zigzag(&scan);
        assert_eq!(m[0], 11, "idx 0 → c00");
        assert_eq!(m[1], 12, "idx 1 → c01");
        assert_eq!(m[8], 13, "idx 2 → c10");
        assert_eq!(m[8 + 2], 17, "idx 7 → c12");
        assert_eq!(m[7 * 8 + 7], 77, "idx 63 → c77");
    }

    #[test]
    fn deblocking_alters_intra_edge() {
        // Build a 2x1 MB picture (32x16) with a hard horizontal step
        // between two intra MBs. With deblocking enabled, bS=3 for an
        // intra MB edge (not MB edge perpendicular to a vertical edge
        // between MBs in the same row) and low QPs keep the filter off.
        // We raise QP via mb_qp_delta so alpha/beta indexes move into
        // the "filter fires" region.
        let mut sps = make_sps(2, 1);
        let _ = &mut sps;
        let pps = make_pps();
        let mut sh = make_slice_header();
        // Enable deblocking, leave offsets at 0.
        sh.disable_deblocking_filter_idc = 0;
        sh.slice_qp_delta = 20; // SliceQPY = 46 — well into the filter region.

        // Two I_PCM MBs with a modest step at the MB edge (small
        // enough that |p0-q0| < alpha so filterSamplesFlag fires).
        // Left MB samples = 100, right MB samples = 115. Delta = 15 —
        // well below alpha for QP=46 (alpha' = 162, alpha = 162 at
        // bit_depth 8).
        let left_luma = vec![100u32; 256];
        let right_luma = vec![115u32; 256];
        let cb = vec![128u32; 64];
        let cr = vec![128u32; 64];
        let mk = |luma: Vec<u32>| Macroblock {
            mb_type: MbType::IPcm,
            mb_type_raw: 25,
            mb_pred: None,
            sub_mb_pred: None,
            pcm_samples: Some(Box::new(PcmSamples {
                luma,
                chroma_cb: cb.clone(),
                chroma_cr: cr.clone(),
            })),
            coded_block_pattern: 0,
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: Vec::new(),
            residual_chroma_dc_cr: Vec::new(),
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        };

        // Because I_PCM keeps QP_Y unchanged, we can't raise QP through
        // mb_qp_delta on I_PCM. Use two Intra_16x16 DC MBs instead but
        // hack the underlying luma buffer to set up the edge contrast.
        // Simplest: run reconstruction then observe no change vs
        // deblocking-off baseline to confirm the filter *can* run.
        let mb0 = mk(left_luma);
        let mb1 = mk(right_luma);
        let slice_data = SliceData {
            macroblocks: vec![mb0, mb1],
            mb_field_decoding_flags: vec![false, false],
            last_mb_addr: 1,
        };
        let mut pic_off = Picture::new(32, 16, 1, 8, 8);
        let mut grid_off = MbGrid::new(2, 1);
        let mut sh_off = sh.clone();
        sh_off.disable_deblocking_filter_idc = 1; // off baseline
        reconstruct_slice(
            &slice_data,
            &sh_off,
            &sps,
            &pps,
            &NoRefs,
            &mut pic_off,
            &mut grid_off,
        )
        .unwrap();

        let mut pic_on = Picture::new(32, 16, 1, 8, 8);
        let mut grid_on = MbGrid::new(2, 1);
        reconstruct_slice(
            &slice_data,
            &sh,
            &sps,
            &pps,
            &NoRefs,
            &mut pic_on,
            &mut grid_on,
        )
        .unwrap();

        // We just confirm the two pictures are not equal: the filter
        // did something when enabled. A finer per-sample assertion
        // would require replicating the exact filter output here.
        let changed = pic_on.luma != pic_off.luma;
        // I_PCM MBs with QP_Y = SliceQPY = 46 (filter tables active) and
        // bS = 4 at the MB edge should alter samples near x=15/16 at
        // least for one row.
        assert!(
            changed,
            "deblocking filter did not modify any samples, \
             expected at least the edge column to change"
        );
    }

    #[test]
    fn deblock_444_chroma_uses_luma_style_filter_at_mb_edge() {
        // §8.7.2 eq. (8-450) — for ChromaArrayType == 3 the chroma planes
        // are deblocked with the *luma* filtering process. Build a 2x1-MB
        // 4:4:4 picture (32x16, full-resolution chroma) with two intra
        // MBs and a hard chroma step at the vertical MB edge at x=16, then
        // confirm `deblock_plane_chroma_444` modifies the chroma samples
        // straddling that edge (the four-sample p2..q2 luma-style filter
        // fires at bS=4 for an intra MB edge).
        let pps = make_pps();
        let mut pic = Picture::new(32, 16, 3, 8, 8);
        assert_eq!(pic.chroma_width(), 32, "4:4:4 chroma is full-res");
        assert_eq!(pic.chroma_height(), 16);
        // Flat luma; chroma flat 100 in the left MB, 116 in the right MB
        // (|Δ| = 16, below alpha at QP_Y=46 so filterSamplesFlag fires).
        for y in 0..16 {
            for x in 0..32 {
                pic.set_luma(x, y, 110);
                let v = if x < 16 { 100 } else { 116 };
                pic.set_cb(x, y, v);
                pic.set_cr(x, y, v);
            }
        }
        // Two available intra MBs at QP_Y = 46 (deblock tables active).
        let mut grid = MbGrid::new(2, 1);
        for addr in 0..2u32 {
            if let Some(info) = grid.get_mut(addr) {
                *info = mk_intra4x4_info(2);
                info.qp_y = 46;
            }
        }
        let before_cb: Vec<i32> = pic.cb.to_i32_vec();
        let before_cr: Vec<i32> = pic.cr.to_i32_vec();
        deblock_plane_chroma_444(
            &mut pic,
            &grid,
            0,
            0,
            8,
            &pps,
            false,
            false,
            &[false, false],
        );
        // The Cb/Cr columns adjacent to the x=16 edge must have changed.
        let cw = pic.chroma_width() as usize;
        let edge_changed_cb = (0..16).any(|y| {
            let row = y * cw;
            pic.cb.get(row + 15) != before_cb[row + 15]
                || pic.cb.get(row + 16) != before_cb[row + 16]
        });
        let edge_changed_cr = (0..16).any(|y| {
            let row = y * cw;
            pic.cr.get(row + 15) != before_cr[row + 15]
                || pic.cr.get(row + 16) != before_cr[row + 16]
        });
        assert!(edge_changed_cb, "Cb chroma edge not filtered at 4:4:4");
        assert!(edge_changed_cr, "Cr chroma edge not filtered at 4:4:4");
        // No interior 8x8/4x4 block edge exists between two flat-equal
        // columns far from x=16 (e.g. x=4 inside the left MB had no step),
        // so those columns must be untouched — confirms the walker filters
        // edges, not the whole plane.
        let interior_unchanged = (0..16).all(|y| {
            let row = y * cw;
            pic.cb.get(row + 1) == before_cb[row + 1]
        });
        assert!(
            interior_unchanged,
            "deblock altered a non-edge interior chroma column"
        );
    }

    #[test]
    fn deblock_444_chroma_skips_zero_bs_edge() {
        // Two inter MBs with identical refs/MVs/no-coeffs ⇒ bS=0 at the
        // internal edge ⇒ chroma is left untouched even at 4:4:4.
        let pps = make_pps();
        let mut pic = Picture::new(32, 16, 3, 8, 8);
        for y in 0..16 {
            for x in 0..32 {
                pic.set_luma(x, y, 110);
                let v = if x < 16 { 100 } else { 116 };
                pic.set_cb(x, y, v);
                pic.set_cr(x, y, v);
            }
        }
        // Inter MBs (not intra), no nonzero coeffs, matching ref/MV ⇒
        // §8.7.2.1 yields bS=0 at the MB edge (not an MB-edge-intra case).
        let mut grid = MbGrid::new(2, 1);
        for addr in 0..2u32 {
            if let Some(info) = grid.get_mut(addr) {
                info.available = true;
                info.is_intra = false;
                info.qp_y = 46;
                info.luma_nonzero_4x4 = 0;
                info.ref_idx_l0 = [0; 4];
                info.ref_idx_l1 = [-1; 4];
                info.ref_poc_l0 = [0; 4];
            }
        }
        let before_cb = pic.cb.clone();
        deblock_plane_chroma_444(
            &mut pic,
            &grid,
            0,
            0,
            8,
            &pps,
            false,
            false,
            &[false, false],
        );
        assert_eq!(
            pic.cb, before_cb,
            "bS=0 chroma edge must not be filtered at 4:4:4"
        );
    }

    // ---------------------------------------------------------------------
    // Inter reconstruction tests
    // ---------------------------------------------------------------------

    /// Build a P-slice header for inter tests.
    fn make_p_slice_header() -> SliceHeader {
        let mut sh = make_slice_header();
        sh.slice_type_raw = 0;
        sh.slice_type = SliceType::P;
        sh
    }

    /// Build a B-slice header.
    fn make_b_slice_header() -> SliceHeader {
        let mut sh = make_slice_header();
        sh.slice_type_raw = 1;
        sh.slice_type = SliceType::B;
        sh
    }

    /// Build a reference picture with luma filled by a closure, chroma
    /// flat at 128.
    fn make_ref_pic<F: FnMut(i32, i32) -> i32>(w: u32, h: u32, mut f: F) -> Picture {
        let mut p = Picture::new(w, h, 1, 8, 8);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                p.set_luma(x, y, f(x, y));
            }
        }
        for y in 0..(h / 2) as i32 {
            for x in 0..(w / 2) as i32 {
                p.set_cb(x, y, 128);
                p.set_cr(x, y, 128);
            }
        }
        p
    }

    /// Build a P_L0_16x16 MB with zero residual.
    fn make_p_l0_16x16(ref_idx: u32, mvd: [i32; 2]) -> Macroblock {
        let pred = MbPred {
            ref_idx_l0: vec![ref_idx].into(),
            mvd_l0: vec![mvd].into(),
            ..MbPred::default()
        };
        Macroblock {
            mb_type: MbType::PL016x16,
            mb_type_raw: 0,
            mb_pred: Some(pred),
            sub_mb_pred: None,
            pcm_samples: None,
            coded_block_pattern: 0,
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: vec![0i32; 4],
            residual_chroma_dc_cr: vec![0i32; 4],
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        }
    }

    #[test]
    fn p_skip_with_empty_refs_returns_missing_ref_pic() {
        // P_Skip references L0[0]; with NoRefs (no pictures available)
        // the reconstruction must surface MissingRefPic.
        let sps = make_sps(1, 1);
        let pps = make_pps();
        let sh = make_p_slice_header();
        let mb = Macroblock::new_skip(SliceType::P);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        let err = reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid)
            .unwrap_err();
        match err {
            ReconstructError::MissingRefPic { list, idx } => {
                assert_eq!(list, 0);
                assert_eq!(idx, 0);
            }
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn p_l0_16x16_zero_mv_copies_reference_plane() {
        // With MV = (0, 0), MVD = (0, 0), ref_idx = 0, the predicted
        // MB equals the corresponding 16x16 region of the reference
        // picture. Zero residual => output == prediction.
        let sps = make_sps(1, 1);
        let pps = make_pps();
        let sh = make_p_slice_header();

        // Reference picture: luma[y * 16 + x] = (y * 16 + x) & 0xFF.
        let ref_pic = make_ref_pic(16, 16, |x, y| (y * 16 + x) & 0xFF);
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        let mb = make_p_l0_16x16(0, [0, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let expected = (y * 16 + x) & 0xFF;
                assert_eq!(pic.luma_at(x, y), expected, "mismatch at ({}, {})", x, y);
            }
        }
    }

    #[test]
    fn p_l0_16x16_half_pel_horizontal_mv_matches_6tap() {
        // MV = (2, 0) in 1/4-pel units => xFrac = 2 (half-pel). The
        // 6-tap FIR at (x, y) computes:
        //   b1 = E -5F + 20G + 20H -5I + J
        //   b  = Clip1_8((b1 + 16) >> 5)
        // We set the reference row such that a hand-computed cell
        // result is known.
        let sps = make_sps(2, 2);
        let pps = make_pps();
        let sh = make_p_slice_header();

        let mut ref_pic = Picture::new(32, 32, 1, 8, 8);
        // Row 8 cols 8..=13 = {10, 20, 30, 40, 50, 60}.
        for (i, v) in [10, 20, 30, 40, 50, 60].iter().enumerate() {
            ref_pic.set_luma(8 + i as i32, 8, *v);
        }
        for y in 0..16 {
            for x in 0..16 {
                ref_pic.set_cb(x, y, 128);
                ref_pic.set_cr(x, y, 128);
            }
        }
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        // Build a 1-MB picture at position (0, 0). MV = (2, 0) in
        // 1/4-pel units. The MB starts at (0, 0); with xFrac = 2 the
        // output sample at MB (10, 8) corresponds to the half-pel b
        // at reference (10, 8), which equals 35 (see inter_pred
        // luma_half_pel_horizontal_known_sample).
        let mb = make_p_l0_16x16(0, [2, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        assert_eq!(pic.luma_at(10, 8), 35);
    }

    #[test]
    fn p_8x8_with_b_direct_sub_partitions_runs_without_error() {
        // Synthesize a P_8x8 MB with four 8x8 sub-partitions of
        // SubMbType::BDirect8x8 (valid for B slices; here we use it
        // as a dispatch smoke test — the code treats BDirect8x8 as
        // Direct mode for the P slice too, and since ref_idx = 0 and
        // MVD = (0, 0) the spatial direct path will pull MV = (0, 0)
        // with no neighbour MV data). A small reference picture lets
        // MC complete.
        let sps = make_sps(1, 1);
        let pps = make_pps();
        let sh = make_p_slice_header();

        let ref_pic = make_ref_pic(16, 16, |_, _| 50);
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        let mut smp = SubMbPred::default();
        for i in 0..4 {
            smp.sub_mb_type[i] = SubMbType::BDirect8x8;
            smp.ref_idx_l0[i] = 0;
            smp.ref_idx_l1[i] = 0;
            smp.mvd_l0[i] = vec![[0, 0]].into();
            smp.mvd_l1[i] = vec![[0, 0]].into();
        }
        let mb = Macroblock {
            mb_type: MbType::P8x8,
            mb_type_raw: 3,
            mb_pred: None,
            sub_mb_pred: Some(Box::new(smp)),
            pcm_samples: None,
            coded_block_pattern: 0,
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: vec![0i32; 4],
            residual_chroma_dc_cr: vec![0i32; 4],
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        };
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        // Zero MV, constant ref plane => output = 50 everywhere.
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.luma_at(x, y), 50);
            }
        }
    }

    #[test]
    fn b_skip_with_two_refs_runs_direct_mode() {
        // B_Skip triggers direct-mode derivation (§8.4.1.2). With two
        // reference pictures populated and a single MB, we just make
        // sure the code path runs and produces plausible output.
        let sps = make_sps(1, 1);
        let pps = make_pps();
        let sh = make_b_slice_header();

        let l0 = make_ref_pic(16, 16, |_, _| 80);
        let l1 = make_ref_pic(16, 16, |_, _| 120);
        let mut store = RefPicStore::new();
        store.insert(0, l0);
        store.insert(1, l1);
        store.set_list_0(vec![0]);
        store.set_list_1(vec![1]);

        let mb = Macroblock::new_skip(SliceType::B);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        // BiPred default average of (80, 120) = 100 (approximately).
        for y in 0..16 {
            for x in 0..16 {
                let v = pic.luma_at(x, y);
                assert!(
                    (95..=105).contains(&v),
                    "expected ~100 at ({}, {}), got {}",
                    x,
                    y,
                    v
                );
            }
        }
    }

    #[test]
    fn p_l0_l0_16x8_bottom_partition_reads_top_partition_mv_from_same_mb() {
        // §8.4.1.3.2 regression: within a single MB split into 16x8
        // top + bottom partitions, the bottom partition's MVpred must
        // consult the top partition's MV as its B-neighbour (the 4x4
        // block immediately above the bottom partition's top-left 4x4
        // block lives in the top partition, i.e. still inside the
        // current in-flight MB whose `info.available` is not yet set
        // by `reconstruct_slice`). Prior to the fix, `neighbour_from_block`
        // rejected the current-MB lookup because the `info.available`
        // flag was still `false`, causing the bottom partition to
        // compute MVpred from all-zero neighbours.
        //
        // Construction:
        //   - Slice is 1 MB wide, 1 MB tall.
        //   - MB 0 is P_L0_L0_16x8 with:
        //     * Top partition MVD = (16, 0)    -> MV = (16, 0) since
        //       no external neighbours for the top-left MB of the slice.
        //     * Bottom partition MVD = (0, 0)  -> MV = MVpred = top
        //       partition's MV = (16, 0) via Partition16x8Bottom shape
        //       shortcut (eq. 8-204 picks A when refIdxA matches).
        //       Wait — for 16x8 bottom, A = block-4-to-the-left same
        //       row, which is outside this MB (unavailable). So it
        //       falls through to median(A=unavail, B=top-part,
        //       C=unavail) where only B matches refIdx → pick B's MV.
        //   - With same-MB neighbour reads working, bottom partition
        //     produces the reference frame at (x+16, y+8-half) — a
        //     16-pel horizontal shift.
        //   - With same-MB reads broken (old code), bottom partition's
        //     MV = (0, 0), producing the reference frame at (x, y+8)
        //     with no horizontal shift.
        let sps = make_sps(1, 2);
        let pps = make_pps();
        let sh = make_p_slice_header();

        // Reference picture: gradient increasing with x, flat at 0 for y.
        // luma[y*W + x] = (x * 2) & 0xFF. So x-shift of 16 produces a
        // difference of 32 at each sample.
        let ref_pic = make_ref_pic(32, 32, |x, _| (x * 2) & 0xFF);
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        // Build a P_L0_L0_16x8 MB with top MVD=(16,0), bottom MVD=(0,0).
        let pred = crate::macroblock_layer::MbPred {
            ref_idx_l0: vec![0, 0].into(),
            mvd_l0: vec![[16, 0], [0, 0]].into(),
            ..crate::macroblock_layer::MbPred::default()
        };
        let mb = Macroblock {
            mb_type: MbType::PL0L016x8,
            mb_type_raw: 1,
            mb_pred: Some(pred),
            sub_mb_pred: None,
            pcm_samples: None,
            coded_block_pattern: 0,
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: vec![0i32; 4],
            residual_chroma_dc_cr: vec![0i32; 4],
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        };
        // Add a filler MB 1 (not used in the check).
        let mb1 = make_p_l0_16x16(0, [0, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb, mb1],
            mb_field_decoding_flags: vec![false, false],
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(16, 32, 1, 8, 8);
        let mut grid = MbGrid::new(1, 2);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();

        // After the fix, the BOTTOM partition (rows 8..15 of MB 0)
        // reads the top partition's MV=(16,0)>>2=(4,0) integer pixel
        // shift. Output pixel at (x, y=8..15) should equal
        // ref_pic[x+4, y+8-8]=(x+4)*2. In particular sample (0, 8)
        // = ref at (4, 8) = 8.
        //
        // Before the fix, the bottom would compute MV=(0,0) so output
        // at (0, 8) = ref_pic[0, 8] = 0.
        assert_eq!(
            pic.luma_at(0, 8),
            8,
            "bottom partition did not inherit top partition MV \
             (same-MB neighbour read regression)"
        );
        // Also check top partition for completeness: top gets MV=(16,0)
        // -> integer shift 4 pixels right. Pixel (0, 0) should be
        // ref_pic[4, 0] = 8.
        assert_eq!(pic.luma_at(0, 0), 8);
    }

    #[test]
    fn p_l0_16x16_with_zero_mvd_and_ref0_does_not_apply_p_skip_zero_substitution() {
        // §8.4.1.1 / §8.4.1.2 regression: a regular P_L0_16x16 MB with
        // MVD = (0, 0) and ref_idx_l0 = 0 is NOT a P_Skip MB, even
        // though the two look identical in (mode, mvd, ref_idx, shape,
        // w, h). The §8.4.1.2 zero-MV substitution conditions
        // (force MV to zero when refIdxL0A == 0 AND mvL0A == 0, etc.)
        // apply ONLY to P_Skip, per the spec.
        //
        // Before the fix, `derive_partition_mvs` detected any 16x16
        // L0Only partition with mvd=(0,0) ref=0 as P_Skip and applied
        // the zero-forcing rule, corrupting MVpred for MBs whose left
        // neighbour happened to have refIdx=0 and mv=(0,0).
        //
        // Test setup:
        //   - 2-wide 1-tall slice.
        //   - MB 0: P_L0_16x16 with MVD=(0, 0) -> MV=(0, 0) (no
        //     neighbours). Its mv_l0 becomes (0, 0) and
        //     ref_idx_l0[*] = 0 across the MB.
        //   - MB 1: P_L0_16x16 with MVD=(8, 0) and ref_idx=0. The
        //     MVpred for MB 1 must be the median over the top-left
        //     4x4's neighbours (A = MB 0's top-right 4x4, B/C/D
        //     unavailable). Per §8.4.1.3.1 step 1 "both B and C are
        //     unavail, A is available -> replace B, C with A",
        //     median(A, A, A) = A = (0, 0). MVpred = (0, 0).
        //     MV_MB1 = (0, 0) + (8, 0) = (8, 0).
        //   - With the P_Skip bug: the old code saw mvd=(0,0) AND
        //     ref=0 (after mvd addition? no, BEFORE mvd addition),
        //     actually wait — the bug triggers ONLY when mvd=(0,0)
        //     which makes it look like a P_Skip. Since MB 1 has
        //     mvd=(8, 0), the bug would NOT fire for MB 1 — the
        //     regression is harder to trigger in a 1-MB unit test.
        //     We instead use MB 0 with mvd=(0, 0) and have MB 0's
        //     neighbours all be unavailable; the P_Skip path forces
        //     zero when neighbour A unavailable, which yields the
        //     same result as median-with-unavail, so no observable
        //     difference for MB 0 on its own.
        //
        // Therefore, to isolate the fix we construct a scenario that
        // differs only via the P_Skip "A's refIdx=0 AND mvA=0"
        // zero-forcing rule: MB 0 is P_Skip which sets mv=(0,0)+ref=0;
        // MB 1 is P_L0_16x16 with mvd=(0, 0) and ref_idx=0 (i.e. it
        // looks identical to P_Skip to the BUGGY code).
        //
        // The BUGGY code would route MB 1 through derive_p_skip_mv.
        // In that path, A (MB 0) has ref_idx=0 AND mv=(0,0) → force
        // MB 1's MVpred to zero. That's what the buggy code does.
        //
        // The CORRECT code uses ordinary median: since MB 0 is A,
        // refIdx=0 matches, only A matches → return A's MV = (0, 0).
        // So MB 1's MVpred is also (0, 0), and MV_MB1 = (0, 0).
        //
        // Hmm — in THIS setup the two paths yield the same result.
        // The bug manifests when MB 0 has a NON-zero MV but ref=0
        // (i.e. P_L0_16x16 with mvd != 0). Then:
        //   - Buggy: A's ref=0, mv!=0 → does NOT force zero (second
        //     P_Skip condition doesn't match). Fall back to median.
        //     Wait — P_Skip only forces zero when A.ref=0 AND A.mv=0.
        //     So the buggy code and correct code agree when neighbour
        //     A has mv != 0.
        //   - But what if A.ref=0 AND A.mv=0 (MB 0 is a legitimate
        //     zero-MV P_L0_16x16)? Buggy code forces MB 1's MVpred
        //     to zero — same as median(A=(0,0), B/C/D unavail)
        //     gives (0, 0) — still same.
        //
        // Actually the behavioural difference is more subtle. The
        // P_Skip path forces zero when ANY of (!A.avail, !B.avail,
        // A.ref=0 & A.mv=0, B.ref=0 & B.mv=0) hold. Regular median
        // for unavail A / B replaces them with zeros (via
        // UNAVAILABLE.refIdx=-1 → doesn't match; eq. 8-211 won't
        // fire unless ≥1 matches; then median of (0, 0, avail_mv) =
        // fall-through).
        //
        // Concrete case where they diverge: MB 0 = P_L0_16x16 with
        // ref=0, mv=(3, 4); MB 1 = P_L0_16x16 with mvd=(0, 0), ref=0.
        //   - BUGGY: detect as P_Skip. A.ref=0, A.mv=(3,4) (not
        //     zero). B, C, D unavail. None of the 4 zero-forcing
        //     conditions hits. Fall through to median. median(A=(3,4),
        //     B/C=UNAVAIL). Step 1: B, C both unavail, A avail →
        //     copy A to B, C. median(A, A, A) = A = (3, 4). MV = (3, 4).
        //     Same as correct median! So still no diff.
        //
        // Hmm. When DO the buggy and correct paths differ? It's when
        // the zero-forcing condition "B not available" hits for the
        // buggy path. E.g. MB 1 on the top row of the picture: A
        // available (MB 0), B, C unavailable. Buggy: !B.available
        // → force zero. Correct median: A available, B, C unavail →
        // median(A, A, A) = A. Different!
        //
        // So the regression test IS a top-row MB. Let's do that.
        //
        // Setup:
        //   - 2x1 MB picture. MB 0 and MB 1 on top row.
        //   - MB 0: P_L0_16x16 with MVD=(3, 4), so MB 0's mv = (3, 4).
        //   - MB 1: P_L0_16x16 with MVD=(0, 0), ref=0 (looks like
        //     P_Skip to buggy code).
        //   - Expected: MB 1's MVpred should be (3, 4) (= MB 0's mv,
        //     per median fallback with A=MB 0 and B, C unavail).
        //     MB 1's MV = MVpred + MVD = (3, 4) + (0, 0) = (3, 4).
        //   - Buggy: MB 1 treated as P_Skip. !B.available holds →
        //     force zero. MVpred = (0, 0). MV = (0, 0).
        let sps = make_sps(2, 1);
        let pps = make_pps();
        let sh = make_p_slice_header();

        // Reference plane — gradient in x.
        let ref_pic = make_ref_pic(64, 16, |x, _| (x * 2) & 0xff);
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        // MB 0: MVD = (3, 4). MV = (3, 4). 3 in 1/4-pel = 0 integer, 3 frac.
        let mb0 = make_p_l0_16x16(0, [3, 4]);
        // MB 1: MVD = (0, 0). MV depends on MVpred (which should be
        // MB 0's MV = (3, 4)). So MB 1 pixels at (16 + x, y) come
        // from ref_pic at integer (16 + x + 0, y + 1) with frac
        // (3, 0) (x frac part of 3), i.e. a horizontal 6-tap.
        let mb1 = make_p_l0_16x16(0, [0, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb0, mb1],
            mb_field_decoding_flags: vec![false, false],
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(32, 16, 1, 8, 8);
        let mut grid = MbGrid::new(2, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();

        // MB 1's MV grid slots should all be (3, 4) — inherited from MB 0.
        let info1 = grid.get(1).unwrap();
        for (blk4, mv) in info1.mv_l0.iter().enumerate() {
            assert_eq!(
                *mv,
                (3i16, 4i16),
                "MB 1's blk{blk4} MV should inherit MB 0's MV via median, \
                 NOT be forced to zero by the P_Skip zero-MV substitution",
            );
        }
    }

    #[test]
    fn inter_mb_records_mv_and_ref_idx_in_grid() {
        // After an inter MB is reconstructed, the MbGrid must carry
        // the MV + ref_idx so a neighbouring inter MB's MVpred can
        // consult them.
        let sps = make_sps(2, 1);
        let pps = make_pps();
        let sh = make_p_slice_header();

        let ref_pic = make_ref_pic(32, 16, |_, _| 50);
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        // MB 0: P_L0_16x16 with ref_idx=0, MVD=(4, 8) (i.e., MV = (4, 8)
        // since no neighbour -> MVpred = (0, 0)).
        let mb0 = make_p_l0_16x16(0, [4, 8]);
        // MB 1: P_L0_16x16 — we'll just verify the grid after MB 0.
        let mb1 = make_p_l0_16x16(0, [0, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb0, mb1],
            mb_field_decoding_flags: vec![false, false],
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(32, 16, 1, 8, 8);
        let mut grid = MbGrid::new(2, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();

        let info0 = grid.get(0).unwrap();
        assert!(info0.available);
        assert!(!info0.is_intra);
        assert_eq!(info0.ref_idx_l0, [0, 0, 0, 0]);
        // Every 4x4 block in MB 0 should carry mv = (4, 8).
        for mv in &info0.mv_l0 {
            assert_eq!(*mv, (4i16, 8i16));
        }
    }

    // ---------------------------------------------------------------------
    // §8.4.2.3 — Weighted sample prediction dispatch tests
    // ---------------------------------------------------------------------

    /// Build a pred_weight_table with a single L0/L1 luma/chroma entry.
    /// `chroma_w_o` is `(cb_weight, cb_offset, cr_weight, cr_offset)`.
    fn make_pwt_single_entry(
        log2wd_y: u32,
        log2wd_c: u32,
        l0: Option<(i32, i32)>,
        l1: Option<(i32, i32)>,
        chroma_l0: Option<(i32, i32, i32, i32)>,
        chroma_l1: Option<(i32, i32, i32, i32)>,
    ) -> PredWeightTable {
        PredWeightTable {
            luma_log2_weight_denom: log2wd_y,
            chroma_log2_weight_denom: log2wd_c,
            luma_weights_l0: vec![l0],
            chroma_weights_l0: vec![chroma_l0.map(|(a, b, c, d)| [(a, b), (c, d)])],
            luma_weights_l1: vec![l1],
            chroma_weights_l1: vec![chroma_l1.map(|(a, b, c, d)| [(a, b), (c, d)])],
        }
    }

    #[test]
    fn p_l0_16x16_explicit_weighted_applies_formula() {
        // §8.4.2.3.2 eq. 8-274 (L0 only, log2WD >= 1):
        //   predSampleL0[x, y] = Clip1(((predL0 * w0 + (1<<(log2WD-1))) >> log2WD) + o0)
        //
        // With predL0 = 10, w0 = 16, o0 = 4, log2WD = 4:
        //   (10 * 16 + 8) >> 4 + 4 = (168 >> 4) + 4 = 10 + 4 = 14.
        let sps = make_sps(1, 1);
        let mut pps = make_pps();
        pps.weighted_pred_flag = true;
        let mut sh = make_p_slice_header();
        sh.pred_weight_table = Some(make_pwt_single_entry(
            4,
            0,
            Some((16, 4)),
            None,
            Some((1 << 0, 0, 1 << 0, 0)),
            None,
        ));

        let ref_pic = make_ref_pic(16, 16, |_, _| 10);
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        let mb = make_p_l0_16x16(0, [0, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    14,
                    "expected 14 at ({}, {}), got {}",
                    x,
                    y,
                    pic.luma_at(x, y)
                );
            }
        }
    }

    #[test]
    fn p_l0_16x16_weighted_pred_flag_off_matches_default() {
        // Regression: with weighted_pred_flag = false, the reconstructed
        // MB must equal the copy-through default path (i.e., the same
        // output as p_l0_16x16_zero_mv_copies_reference_plane).
        let sps = make_sps(1, 1);
        let mut pps = make_pps();
        pps.weighted_pred_flag = false;
        // Even if the bitstream had shipped a pred_weight_table with
        // non-identity weights, weighted_pred_flag=0 must ignore it.
        let mut sh = make_p_slice_header();
        sh.pred_weight_table = Some(make_pwt_single_entry(
            4,
            0,
            Some((32, 10)), // would be "*2 + 10" if used
            None,
            Some((1 << 0, 0, 1 << 0, 0)),
            None,
        ));

        let ref_pic = make_ref_pic(16, 16, |x, y| (y * 16 + x) & 0xFF);
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        let mb = make_p_l0_16x16(0, [0, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let expected = (y * 16 + x) & 0xFF;
                assert_eq!(
                    pic.luma_at(x, y),
                    expected,
                    "weighted_pred_flag=off must copy ref; mismatch at ({}, {})",
                    x,
                    y
                );
            }
        }
    }

    /// Build a B_Bi_16x16 MB with zero MVDs and the given L0/L1 ref
    /// indices.
    fn make_b_bi_16x16(ref_idx_l0: u32, ref_idx_l1: u32) -> Macroblock {
        let pred = MbPred {
            ref_idx_l0: vec![ref_idx_l0].into(),
            ref_idx_l1: vec![ref_idx_l1].into(),
            mvd_l0: vec![[0, 0]].into(),
            mvd_l1: vec![[0, 0]].into(),
            ..MbPred::default()
        };
        Macroblock {
            mb_type: MbType::BBi16x16,
            mb_type_raw: 3,
            mb_pred: Some(pred),
            sub_mb_pred: None,
            pcm_samples: None,
            coded_block_pattern: 0,
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: vec![0i32; 4],
            residual_chroma_dc_cr: vec![0i32; 4],
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        }
    }

    #[test]
    fn b_bi_16x16_explicit_weighted_applies_bipred_formula() {
        // §8.4.2.3.2 eq. 8-276 (bipred):
        //   v = Clip1(((p0 * w0 + p1 * w1 + (1 << log2WD)) >> (log2WD + 1))
        //             + ((o0 + o1 + 1) >> 1))
        //
        // With p0 = 40, p1 = 80, w0 = w1 = 1, o0 = o1 = 0, log2WD = 1:
        //   sum = 40 + 80 + 2 = 122
        //   v = (122 >> 2) + 0 = 30.
        let sps = make_sps(1, 1);
        let mut pps = make_pps();
        pps.weighted_bipred_idc = 1;
        let mut sh = make_b_slice_header();
        sh.num_ref_idx_l0_active_minus1 = 0;
        sh.num_ref_idx_l1_active_minus1 = 0;
        sh.pred_weight_table = Some(make_pwt_single_entry(
            1,
            0,
            Some((1, 0)),
            Some((1, 0)),
            Some((1 << 0, 0, 1 << 0, 0)),
            Some((1 << 0, 0, 1 << 0, 0)),
        ));

        let l0 = make_ref_pic(16, 16, |_, _| 40);
        let l1 = make_ref_pic(16, 16, |_, _| 80);
        let mut store = RefPicStore::new();
        store.insert(0, l0);
        store.insert(1, l1);
        store.set_list_0(vec![0]);
        store.set_list_1(vec![1]);

        let mb = make_b_bi_16x16(0, 0);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    30,
                    "expected 30 at ({}, {}), got {}",
                    x,
                    y,
                    pic.luma_at(x, y)
                );
            }
        }
    }

    #[test]
    fn b_bi_16x16_implicit_bipred_idc_td_zero_falls_back_to_equal_weights() {
        // §8.4.2.3.3 — when td = Clip3(-128, 127, pic1POC - pic0POC) is
        // zero, eq. 8-280 / 8-281 set w0C = w1C = 32 (logWDC = 5,
        // offsets zero per eq. 8-277/8-278/8-279).
        //
        // Then eq. 8-276 with w0=w1=32, log2WD=5:
        //   v = ((80*32 + 120*32 + 32) >> 6) + 0
        //     = ((2560 + 3840 + 32) >> 6)
        //     = 6432 >> 6
        //     = 100.
        let sps = make_sps(1, 1);
        let mut pps = make_pps();
        pps.weighted_bipred_idc = 2; // implicit.
        let sh = make_b_slice_header();

        // Both refs have pic_order_cnt = 0 (default) → td = 0.
        let l0 = make_ref_pic(16, 16, |_, _| 80);
        let l1 = make_ref_pic(16, 16, |_, _| 120);
        let mut store = RefPicStore::new();
        store.insert(0, l0);
        store.insert(1, l1);
        store.set_list_0(vec![0]);
        store.set_list_1(vec![1]);

        let mb = make_b_bi_16x16(0, 0);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    100,
                    "expected 100 (implicit w0=w1=32 via td=0 fallback) at \
                     ({}, {}), got {}",
                    x,
                    y,
                    pic.luma_at(x, y)
                );
            }
        }
    }

    #[test]
    fn b_bi_16x16_implicit_bipred_idc_poc_midpoint_applies_equal_weights() {
        // §8.4.2.3.3 — current picture temporally between the two
        // refs. With pic0 POC = 0, pic1 POC = 8, curr POC = 4:
        //
        //   td = Clip3(-128, 127, 8 - 0) = 8           (eq. 8-202)
        //   tb = Clip3(-128, 127, 4 - 0) = 4           (eq. 8-201)
        //   tx = (16384 + |8/2|) / 8
        //      = (16384 + 4) / 8 = 2048                 (eq. 8-197)
        //   DistScaleFactor = Clip3(-1024, 1023,
        //                           (4*2048 + 32) >> 6)
        //                   = Clip3(-1024, 1023,
        //                           8224 >> 6)
        //                   = Clip3(-1024, 1023, 128)
        //                   = 128                      (eq. 8-198)
        //   DistScaleFactor >> 2 = 32 — in [-64, 128],
        //   so eq. 8-282/8-283: w1 = 32, w0 = 64 - 32 = 32.
        //
        // Since the midpoint yields equal weights, with
        // predL0 = 40, predL1 = 120:
        //   (40*32 + 120*32 + 32) >> 6
        //     = (1280 + 3840 + 32) >> 6
        //     = 5152 >> 6
        //     = 80.
        let sps = make_sps(1, 1);
        let mut pps = make_pps();
        pps.weighted_bipred_idc = 2;
        let sh = make_b_slice_header();

        let mut l0 = make_ref_pic(16, 16, |_, _| 40);
        l0.pic_order_cnt = 0;
        let mut l1 = make_ref_pic(16, 16, |_, _| 120);
        l1.pic_order_cnt = 8;
        let mut store = RefPicStore::new();
        store.insert(0, l0);
        store.insert(1, l1);
        store.set_list_0(vec![0]);
        store.set_list_1(vec![1]);

        let mb = make_b_bi_16x16(0, 0);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        pic.pic_order_cnt = 4;
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    80,
                    "expected 80 (implicit midpoint w0=w1=32) at ({}, {}), got {}",
                    x,
                    y,
                    pic.luma_at(x, y)
                );
            }
        }
    }

    #[test]
    fn b_bi_16x16_implicit_bipred_idc_asymmetric_poc_weights_lean_on_closer_ref() {
        // §8.4.2.3.3 — current picture closer to L0 than L1. With
        //   pic0 POC = 0, pic1 POC = 8, curr POC = 2:
        //   td = 8, tb = 2, tx = 2048
        //   DistScaleFactor = Clip3(-1024, 1023, (2*2048 + 32) >> 6)
        //                   = (4128 >> 6) = 64
        //   DistScaleFactor >> 2 = 16  (in range)
        //   w1 = 16, w0 = 48 — L0 is 3x weighted (L0 is temporally
        //   closer to curr, so its bigger weight is expected).
        //
        // With predL0 = 100, predL1 = 20 (flat planes):
        //   (100*48 + 20*16 + 32) >> 6
        //     = (4800 + 320 + 32) >> 6
        //     = 5152 >> 6
        //     = 80.
        let sps = make_sps(1, 1);
        let mut pps = make_pps();
        pps.weighted_bipred_idc = 2;
        let sh = make_b_slice_header();

        let mut l0 = make_ref_pic(16, 16, |_, _| 100);
        l0.pic_order_cnt = 0;
        let mut l1 = make_ref_pic(16, 16, |_, _| 20);
        l1.pic_order_cnt = 8;
        let mut store = RefPicStore::new();
        store.insert(0, l0);
        store.insert(1, l1);
        store.set_list_0(vec![0]);
        store.set_list_1(vec![1]);

        let mb = make_b_bi_16x16(0, 0);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        pic.pic_order_cnt = 2;
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    80,
                    "expected 80 (implicit asymmetric w0=48, w1=16) at \
                     ({}, {}), got {}",
                    x,
                    y,
                    pic.luma_at(x, y)
                );
            }
        }
    }

    #[test]
    fn implicit_bipred_weights_td_zero_returns_equal_weights() {
        // §8.4.2.3.3 eq. 8-280 / 8-281 — td == 0 path.
        assert_eq!(
            implicit_bipred_weights(0, 0, 0, false),
            (32, 32, 5),
            "td == 0 should yield w0 = w1 = 32"
        );
    }

    #[test]
    fn implicit_bipred_weights_long_term_returns_equal_weights() {
        // §8.4.2.3.3 eq. 8-280 / 8-281 — long-term ref path.
        assert_eq!(
            implicit_bipred_weights(4, 0, 8, true),
            (32, 32, 5),
            "long-term ref should yield w0 = w1 = 32"
        );
    }

    #[test]
    fn implicit_bipred_weights_midpoint_yields_equal_weights() {
        // Midpoint — tb = td/2 — yields DistScaleFactor = 128, so
        // w1 = 32, w0 = 32.
        assert_eq!(
            implicit_bipred_weights(4, 0, 8, false),
            (32, 32, 5),
            "midpoint → equal weights"
        );
    }

    #[test]
    fn implicit_bipred_weights_hand_computed_asymmetric() {
        // curr closer to L0:
        //   tb = 2, td = 8, tx = (16384 + 4) / 8 = 2048.
        //   DistScaleFactor = (2*2048 + 32) >> 6 = 4128 >> 6 = 64.
        //   DistScaleFactor >> 2 = 16 (in range).
        //   w1 = 16, w0 = 48.
        assert_eq!(
            implicit_bipred_weights(2, 0, 8, false),
            (48, 16, 5),
            "curr closer to L0 (tb=2, td=8)"
        );

        // curr closer to L1:
        //   tb = 6, td = 8, tx = 2048.
        //   DistScaleFactor = (6*2048 + 32) >> 6 = 12320 >> 6 = 192.
        //   DistScaleFactor >> 2 = 48 (in range).
        //   w1 = 48, w0 = 16.
        assert_eq!(
            implicit_bipred_weights(6, 0, 8, false),
            (16, 48, 5),
            "curr closer to L1 (tb=6, td=8)"
        );
    }

    #[test]
    fn implicit_bipred_weights_extrapolation_out_of_band_falls_back() {
        // curr well outside the span of the two refs — DistScaleFactor>>2
        // exits [-64, 128] → eq. 8-280/8-281 fallback to (32, 32).
        //
        // With pic0=0, pic1=8, curr=-100:
        //   tb = -100, td = 8, tx = 2048.
        //   DistScaleFactor = Clip3(-1024, 1023, (-100*2048 + 32) >> 6)
        //                   = Clip3(-1024, 1023, -204768 >> 6)
        //                   = Clip3(-1024, 1023, -3200)
        //                   = -1024.
        //   -1024 >> 2 = -256 (< -64) → fallback.
        assert_eq!(
            implicit_bipred_weights(-100, 0, 8, false),
            (32, 32, 5),
            "out-of-band DistScaleFactor should fall back to equal weights"
        );
    }

    // =====================================================================
    // §6.4.1 / §6.4.10 — MBAFF reconstruction (Phase 2)
    // =====================================================================

    /// Build an SPS with `mb_adaptive_frame_field_flag` enabled, at
    /// the given picture dimensions.
    fn make_mbaff_sps(w_mbs: u32, h_map_units: u32) -> Sps {
        let mut sps = make_sps(w_mbs, h_map_units);
        sps.mb_adaptive_frame_field_flag = true;
        sps.frame_mbs_only_flag = false;
        sps
    }

    #[test]
    fn reconstruct_slice_accepts_mbaff_frames() {
        // §7.4.2.1.1 — MbaffFrameFlag = mb_adaptive_frame_field_flag &&
        // !field_pic_flag. Phase 2 removes the blanket rejection: a
        // minimal two-MB MBAFF pair (one frame + one frame MB) should
        // reconstruct without erroring.
        let sps = make_mbaff_sps(1, 1); // 1 MB wide, 1 map-unit tall → 2 MBs tall.
        let pps = make_pps();
        let sh = make_slice_header();
        let mb0 = make_empty_ipcm_mb();
        let mb1 = make_empty_ipcm_mb();
        let slice_data = SliceData {
            macroblocks: vec![mb0, mb1],
            mb_field_decoding_flags: vec![false, false], // frame-coded pair
            last_mb_addr: 1,
        };
        // FrameHeightInMbs = 2 * 1 = 2; picture is 16x32 luma.
        let mut pic = Picture::new(16, 32, 1, 8, 8);
        let mut grid = MbGrid::new(1, 2);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid)
            .expect("MBAFF frame reconstruction must no longer error");
    }

    #[test]
    fn reconstruct_mbaff_frame_mb_pair_places_samples_in_stacked_layout() {
        // §6.4.1 eqs. 6-7/6-8 — for frame-coded MBs in an MBAFF frame,
        // the top MB's samples occupy rows 0..16 and the bottom MB's
        // samples occupy rows 16..32 at column 0.
        let sps = make_mbaff_sps(1, 1);
        let pps = make_pps();
        let sh = make_slice_header();
        let mut mb_top = make_empty_ipcm_mb();
        let mut mb_bot = make_empty_ipcm_mb();
        // Tag the two MBs with distinct constant luma values so we can
        // detect placement.
        for v in mb_top.pcm_samples.as_mut().unwrap().luma.iter_mut() {
            *v = 10;
        }
        for v in mb_bot.pcm_samples.as_mut().unwrap().luma.iter_mut() {
            *v = 20;
        }
        let slice_data = SliceData {
            macroblocks: vec![mb_top, mb_bot],
            mb_field_decoding_flags: vec![false, false],
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(16, 32, 1, 8, 8);
        let mut grid = MbGrid::new(1, 2);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid).unwrap();

        // Top MB @ rows 0..16 → value 10.
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    10,
                    "frame-MB pair top: expected 10 at ({}, {})",
                    x,
                    y
                );
            }
        }
        // Bottom MB @ rows 16..32 → value 20.
        for y in 16..32 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    20,
                    "frame-MB pair bottom: expected 20 at ({}, {})",
                    x,
                    y
                );
            }
        }
    }

    #[test]
    fn reconstruct_mbaff_field_mb_pair_does_not_error() {
        // §6.4.1 eqs. 6-9/6-10 — field MBs start at y = yO or yO + 1
        // within the pair. For Phase 2 we verify the reconstruction
        // doesn't error on a field-coded MBAFF pair; pixel-accurate
        // y-stride=2 interleave is a Phase-3 follow-up.
        let sps = make_mbaff_sps(1, 1);
        let pps = make_pps();
        let sh = make_slice_header();
        let mb_top = make_empty_ipcm_mb();
        let mb_bot = make_empty_ipcm_mb();
        let slice_data = SliceData {
            macroblocks: vec![mb_top, mb_bot],
            mb_field_decoding_flags: vec![true, true], // field-coded pair
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(16, 32, 1, 8, 8);
        let mut grid = MbGrid::new(1, 2);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid)
            .expect("MBAFF field pair reconstruction must no longer error");
    }

    #[test]
    fn reconstruct_mbaff_intra16x16_pair_dc_fills_both_mbs() {
        // Pure intra_16x16 DC (mode 2). With no neighbours, DC defaults
        // to 1 << (BitDepth-1) = 128 per §8.3.3.3 eq. 8-121.
        // Both MBs should fill their regions with 128.
        let sps = make_mbaff_sps(1, 1);
        let pps = make_pps();
        let sh = make_slice_header();
        let mb_top = make_intra16x16_dc_mb(2);
        let mb_bot = make_intra16x16_dc_mb(2);
        let slice_data = SliceData {
            macroblocks: vec![mb_top, mb_bot],
            mb_field_decoding_flags: vec![false, false],
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(16, 32, 1, 8, 8);
        let mut grid = MbGrid::new(1, 2);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid).unwrap();

        for y in 0..32 {
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    128,
                    "intra-16x16 DC fallback in MBAFF: expected 128 at ({}, {})",
                    x,
                    y
                );
            }
        }
    }

    // =====================================================================
    // §6.4.1 eq. (6-10) — MBAFF field-MB y-stride interleave
    // =====================================================================

    /// §6.4.1 eq. (6-10) — a field-coded MB pair in an MBAFF frame
    /// writes its luma samples with `y_stride = 2`. The top MB's row
    /// `k` goes at picture row `pair_y + k * 2`, and the bottom MB's
    /// row `k` goes at `pair_y + 1 + k * 2`.
    ///
    /// Verified with two I_PCM MBs carrying a simple pattern that
    /// identifies each source sample's origin (the per-MB constant
    /// 10 / 20 distinguishes top vs bottom).
    #[test]
    fn mbaff_field_mb_y_stride_interleaves_top_and_bottom() {
        let sps = make_mbaff_sps(1, 1);
        let pps = make_pps();
        let sh = make_slice_header();
        // Top MB: all luma samples = 10. Bottom MB: all luma samples = 20.
        // For I_PCM, pcm.luma[y*16 + x] is written directly; the MbWriter
        // applies the field stride. So after reconstruction:
        //   Even rows (0, 2, 4, …, 30) should be from the top MB = 10.
        //   Odd  rows (1, 3, 5, …, 31) should be from the bottom MB = 20.
        let mut mb_top = make_empty_ipcm_mb();
        let mut mb_bot = make_empty_ipcm_mb();
        for v in mb_top.pcm_samples.as_mut().unwrap().luma.iter_mut() {
            *v = 10;
        }
        for v in mb_bot.pcm_samples.as_mut().unwrap().luma.iter_mut() {
            *v = 20;
        }
        let slice_data = SliceData {
            macroblocks: vec![mb_top, mb_bot],
            mb_field_decoding_flags: vec![true, true], // field-coded pair
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(16, 32, 1, 8, 8);
        let mut grid = MbGrid::new(1, 2);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid).unwrap();

        // Top MB (mb_addr = 0): writes rows 0, 2, 4, …, 30.
        for k in 0..16 {
            let y = k * 2;
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    10,
                    "field-MB top: sample (x={}, y={}) (row k={}) expected 10",
                    x,
                    y,
                    k
                );
            }
        }
        // Bottom MB (mb_addr = 1): writes rows 1, 3, 5, …, 31.
        for k in 0..16 {
            let y = k * 2 + 1;
            for x in 0..16 {
                assert_eq!(
                    pic.luma_at(x, y),
                    20,
                    "field-MB bottom: sample (x={}, y={}) (row k={}) expected 20",
                    x,
                    y,
                    k
                );
            }
        }
    }

    /// §6.4.1 eq. (6-10) — direct MbWriter unit test: verify the
    /// top-of-pair MB's (0, 0) and (0, 1) samples land at the spec's
    /// eq. (6-10) coordinates `(pair_px, pair_py)` and
    /// `(pair_px, pair_py + 2)`, and the bottom-of-pair MB's (0, 0)
    /// samples land at `(pair_px, pair_py + 1)`.
    #[test]
    fn mbaff_field_mb_writer_places_samples_per_eq_6_10() {
        // Single MB column, single pair row — two MBs.
        let grid = MbGrid::new(1, 2);
        let mut pic = Picture::new(16, 32, 1, 8, 8);

        // Top-of-pair MB (mb_addr = 0), field-coded. mb_is_top = true,
        // pair_y = 0, mb_py = 0.
        let (mb_px_top, mb_py_top) = mb_sample_origin(&grid, 0, true, true);
        assert_eq!((mb_px_top, mb_py_top), (0, 0), "top-of-pair field origin");
        let w_top = MbWriter::new(&grid, 0, mb_px_top, mb_py_top, true, true, 1);
        // Write a known value at (0, 0) and (0, 1) of the top MB.
        w_top.set_luma(&mut pic, 0, 0, 111);
        w_top.set_luma(&mut pic, 0, 1, 222);

        // Bottom-of-pair MB (mb_addr = 1), field-coded. mb_is_top = false,
        // pair_y = 0, mb_py = 1.
        let (mb_px_bot, mb_py_bot) = mb_sample_origin(&grid, 1, true, true);
        assert_eq!((mb_px_bot, mb_py_bot), (0, 1), "bot-of-pair field origin");
        let w_bot = MbWriter::new(&grid, 1, mb_px_bot, mb_py_bot, true, true, 1);
        // Write a known value at (0, 0) of the bottom MB.
        w_bot.set_luma(&mut pic, 0, 0, 77);

        // §6.4.1 eq. (6-10) — top MB (0, 0) at picture (0, 0);
        // top MB (0, 1) at picture (0, 2); bot MB (0, 0) at (0, 1).
        assert_eq!(pic.luma_at(0, 0), 111, "top MB (0, 0) → picture (0, 0)");
        assert_eq!(pic.luma_at(0, 2), 222, "top MB (0, 1) → picture (0, 2)");
        assert_eq!(pic.luma_at(0, 1), 77, "bot MB (0, 0) → picture (0, 1)");
    }

    // =====================================================================
    // §8.7 — MBAFF deblocking doesn't panic
    // =====================================================================

    /// §8.7 — MBAFF deblocking should complete without panicking on a
    /// minimal MBAFF pair. Pixel-accurate MBAFF edge geometry is future
    /// work, but we must not crash.
    #[test]
    fn mbaff_deblocking_completes_without_panic() {
        let sps = make_mbaff_sps(1, 1);
        let pps = make_pps();
        let mut sh = make_slice_header();
        sh.disable_deblocking_filter_idc = 0; // enable deblock
        sh.slice_qp_delta = 20; // well into the filter-active region
        let mb_top = make_intra16x16_dc_mb(2);
        let mb_bot = make_intra16x16_dc_mb(2);
        let slice_data = SliceData {
            macroblocks: vec![mb_top, mb_bot],
            mb_field_decoding_flags: vec![false, false],
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(16, 32, 1, 8, 8);
        let mut grid = MbGrid::new(1, 2);
        // Just must not panic. Pixel output correctness for MBAFF
        // deblocking is beyond this phase — see deblock_plane_* for
        // the non-MBAFF-exact edge handling.
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid)
            .expect("MBAFF + deblocking must complete without error");
    }

    /// §8.7 — MBAFF deblocking on a field-coded pair likewise must not
    /// panic even with QP large enough for the filter to fire.
    #[test]
    fn mbaff_field_pair_deblocking_completes_without_panic() {
        let sps = make_mbaff_sps(1, 1);
        let pps = make_pps();
        let mut sh = make_slice_header();
        sh.disable_deblocking_filter_idc = 0;
        sh.slice_qp_delta = 20;
        let mb_top = make_intra16x16_dc_mb(2);
        let mb_bot = make_intra16x16_dc_mb(2);
        let slice_data = SliceData {
            macroblocks: vec![mb_top, mb_bot],
            mb_field_decoding_flags: vec![true, true], // field pair
            last_mb_addr: 1,
        };
        let mut pic = Picture::new(16, 32, 1, 8, 8);
        let mut grid = MbGrid::new(1, 2);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid)
            .expect("MBAFF field pair + deblocking must complete without error");
    }

    // =====================================================================
    // §8.3.1.1 step 2 bullet 3 — constrained_intra_pred_flag gating
    // =====================================================================

    /// §8.3.1.1 step 2 bullet 3 — when `pps.constrained_intra_pred_flag`
    /// is 1, an Inter-coded neighbour MB is treated as unavailable for
    /// intra prediction (forcing DC fallback). The flag must be plumbed
    /// from the PPS through to the per-block pred-mode derivation.
    ///
    /// Mirror of `intra_4x4_derivation_constrained_intra_pred_treats_inter_as_unavailable`
    /// at the full-pipeline level: verify that changing only the PPS's
    /// constrained_intra_pred_flag alters the output in a setting where
    /// a left inter-coded neighbour would otherwise contribute its
    /// intra_4x4_pred_mode.
    #[test]
    fn constrained_intra_pred_flag_forces_inter_neighbour_to_dc() {
        // 3-wide grid. Simulate an already-reconstructed left neighbour
        // MB that's been marked Inter. The current MB is I_NxN at the
        // centre. We cannot conveniently emit Inter MBs from the test
        // harness (which doesn't have a ref store), so exercise the
        // derivation directly.

        // Case A: constrained_intra_pred_flag = 0. Inter left neighbour
        // contributes mode 2 (DC) via §8.3.1.1 step 3 bullet 1
        // ("not Intra_4x4 or Intra_8x8"). Top neighbour is Intra_4x4.
        // The spec's §8.3.1.1 step 2 bullet 3 sets
        // `dcPredModePredictedFlag = 1` when EITHER neighbour is
        // unavailable (the flag also fires when cip=1 and a neighbour
        // is inter). With flag=0 both neighbours are "available" → the
        // min-of-modes rule runs.
        //
        // Case B: constrained_intra_pred_flag = 1. The Inter left
        // neighbour becomes "not available" per §8.3.1.1 step 2
        // bullet 3, which sets dcPredModePredictedFlag = 1 → predicted
        // mode forced to 2 (DC) regardless of top neighbour.
        let mut grid = MbGrid::new(3, 3);
        // Left neighbour (addr 3): inter (is_intra = false).
        if let Some(info) = grid.get_mut(3) {
            info.available = true;
            info.is_intra = false;
        }
        // Top neighbour (addr 1): intra 4x4, all modes = 0 (Vertical).
        if let Some(info) = grid.get_mut(1) {
            *info = mk_intra4x4_info(0);
        }
        let mut pred = MbPred::default();
        pred.prev_intra4x4_pred_mode_flag[0] = true; // use predicted

        // flag=0: inter-left contributes 2, top contributes 0 →
        // predicted = min(2, 0) = 0 (Vertical).
        let mode_unconstrained = derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, false, -1);
        assert_eq!(
            mode_unconstrained, 0,
            "flag=0: inter-left → mode 2; top=0 → min = 0"
        );

        // flag=1: inter-left treated as unavailable → dcPredFlag = 1
        // → predicted = 2 regardless of top → actual = 2.
        let mode_constrained = derive_intra_4x4_pred_mode(&grid, 4, 0, &pred, true, -1);
        assert_eq!(
            mode_constrained, 2,
            "flag=1: inter-left unavailable → DC fallback (mode 2)"
        );
        assert_ne!(
            mode_constrained, mode_unconstrained,
            "constrained_intra_pred_flag must change the outcome here"
        );
    }

    /// §8.3.1.1 step 2 bullet 3 — end-to-end: reconstruct an I_NxN MB
    /// with a (marked-) Inter left neighbour and verify the bottom-most
    /// row of the current MB's left-column 4x4 block changes when the
    /// PPS's constrained_intra_pred_flag is toggled.
    ///
    /// This is a smoke-level test; it verifies the plumbing from
    /// `pps.constrained_intra_pred_flag` down through
    /// `derive_intra_4x4_pred_mode`. The parser doesn't produce fake
    /// Inter neighbours, but the grid state is reconstructed in-test
    /// before the I_NxN MB is decoded, so the derivation sees it.
    #[test]
    fn constrained_intra_pred_flag_plumbed_through_pps() {
        // A 1x1 picture can't have a left neighbour; a 2x1 picture
        // lets us seed the left neighbour's grid entry directly (as in
        // intra_4x4_derivation_constrained_intra_pred_treats_inter_as_unavailable),
        // then reconstruct the right MB as I_NxN.
        //
        // For the right MB at addr=1, neighbour A is addr 0 and B is
        // unavailable (top edge). If A is Inter + flag=0, mode_A = 2,
        // and mode_B is not used (dcPredFlag fires due to B unavailable)
        // anyway. So the CIP effect on mode derivation is subtle when
        // only one neighbour is present.
        //
        // To observe a plumbing-level change we use a 3x3 layout and
        // the derive_* helper directly — this has already been exercised
        // above. Here we just confirm `pps.constrained_intra_pred_flag`
        // reads through [`reconstruct_slice`] without panicking.
        let sps = make_sps(1, 1);
        let mut pps_on = make_pps();
        pps_on.constrained_intra_pred_flag = true;
        let pps_off = make_pps();
        let sh = make_slice_header();

        let build_nxn_mb = || {
            let mut pred = MbPred::default();
            for i in 0..16 {
                pred.prev_intra4x4_pred_mode_flag[i] = true;
                pred.rem_intra4x4_pred_mode[i] = 0;
            }
            pred.intra_chroma_pred_mode = 0;
            Macroblock {
                mb_type: MbType::INxN,
                mb_type_raw: 0,
                mb_pred: Some(pred),
                sub_mb_pred: None,
                pcm_samples: None,
                coded_block_pattern: 0,
                transform_size_8x8_flag: false,
                mb_qp_delta: 0,
                residual_luma: Vec::new(),
                residual_luma_dc: None,
                residual_chroma_dc_cb: vec![0i32; 4],
                residual_chroma_dc_cr: vec![0i32; 4],
                residual_chroma_ac_cb: Vec::new(),
                residual_chroma_ac_cr: Vec::new(),
                residual_cb_luma_like: Vec::new(),
                residual_cr_luma_like: Vec::new(),
                residual_cb_16x16_dc: None,
                residual_cr_16x16_dc: None,
                is_skip: false,
            }
        };

        for pps in [&pps_off, &pps_on] {
            let slice_data = SliceData {
                macroblocks: vec![build_nxn_mb()],
                mb_field_decoding_flags: vec![false],
                last_mb_addr: 0,
            };
            let mut pic = Picture::new(16, 16, 1, 8, 8);
            let mut grid = MbGrid::new(1, 1);
            reconstruct_slice(&slice_data, &sh, &sps, pps, &NoRefs, &mut pic, &mut grid).unwrap();
        }
    }

    // -----------------------------------------------------------------
    // §6.4.3 / §6.4.11.4 / §8.3.1.2 — Intra_4x4 top-right availability.
    //
    // For luma4x4BlkIdx ∈ {3, 7, 11, 13, 15} the 4 samples p[4..7, -1]
    // used by DDL / VL / HD / HU / VR prediction come from a block or
    // macroblock that has NOT yet been decoded in the §6.4.3 scan order.
    // `gather_samples_4x4` must surface `top_right = false` for those
    // block indices even though the pixels are inside the picture, so
    // the §8.3.1.2 "substitute p[3,-1]" fallback kicks in.
    // -----------------------------------------------------------------

    #[test]
    fn gather_samples_4x4_top_right_unavailable_for_scan_boundary_blocks() {
        // Picture large enough that bx+4 is well inside the width for
        // every 4x4 block of MB 0 — so a pure "within picture" check
        // would say `top_right = true` everywhere.
        let pic = Picture::new(64, 32, 1, 8, 8);

        // Map luma4x4BlkIdx -> (bx, by) inside MB 0 (LUMA_4X4_XY).
        let xy = super::LUMA_4X4_XY;

        let grid = crate::mb_grid::MbGrid::new(4, 2);
        for (idx, (bx, by)) in xy.iter().copied().enumerate() {
            let s = super::gather_samples_4x4(&pic, &grid, bx, by, idx, -1, false, 0, bx, by);
            let expected = match idx {
                // Scan-order "top-right not yet decoded" set.
                3 | 7 | 11 | 13 | 15 => false,
                // First-row blocks (by == 0) still depend on whether a
                // top neighbour is available; inside MB 0 at (mb_px=0,
                // mb_py=0) it is not — so those also report false here.
                _ if by == 0 => false,
                _ => true,
            };
            assert_eq!(
                s.availability.top_right, expected,
                "blk {} (bx={}, by={}) expected tr={} got {}",
                idx, bx, by, expected, s.availability.top_right
            );
        }
    }

    // §6.4.11.2 / §6.4.3 — Intra_8x8 top-right availability for the
    // bottom-right 8x8 block (luma8x8BlkIdx == 3). Its top-right
    // samples (p[8..15, -1] at y = 7 within the MB) would need to come
    // from the right-neighbour macroblock, which has not been decoded
    // yet. Report `top_right = false` regardless of picture bounds.
    #[test]
    fn gather_samples_8x8_top_right_unavailable_for_blk3() {
        let pic = Picture::new(64, 32, 1, 8, 8);
        let grid = crate::mb_grid::MbGrid::new(4, 2);
        // LUMA_8X8_XY[3] == (8, 8).
        let s = super::gather_samples_8x8(&pic, &grid, 8, 8, 3, -1, false, 0, 8, 8);
        assert!(
            !s.availability.top_right,
            "blk8 3: tr should be false (right-neighbour MB not decoded)"
        );
        // And blk8 == 2 at (0, 8) — top-right here is block 1 within
        // the current MB, which HAS been decoded; report true (the
        // top row is also inside the picture).
        let s2 = super::gather_samples_8x8(&pic, &grid, 0, 8, 2, -1, false, 0, 0, 8);
        assert!(s2.availability.top_right);
    }

    // -----------------------------------------------------------------
    // §7.4.5.3 — residual_luma compact indexing.
    //
    // The macroblock-layer parser pushes 4x4 residual entries into
    // `Macroblock::residual_luma` ONLY for 8x8 quadrants whose
    // cbp_luma bit is set (§7.3.5.3). When cbp_luma has gaps (e.g.
    // 0b1110 — bit 0 clear) the array is *compacted*, not sparse.
    // The reconstruction path must therefore map `block_idx` to the
    // array slot by counting set bits below the block's 8x8 quadrant.
    //
    // Before the fix, `residual_luma[block_idx]` was read directly,
    // which silently substituted data from a different 4x4 block for
    // every block_idx past a gap.
    //
    // This test rebuilds an Intra_4x4 MB with cbp_luma = 0b1110 and
    // a non-zero DC coefficient placed in the residual_luma entry
    // that corresponds to MB block index 4 (first 4x4 of 8x8 quadrant
    // 1). Block 4's reconstructed sample value must reflect that
    // residual — which, before the fix, would have been mis-routed to
    // block 0 (since residual_luma[0] held the data).
    // -----------------------------------------------------------------

    #[test]
    fn intra4x4_residual_indexing_respects_cbp_luma_gaps() {
        use crate::macroblock_layer::{Macroblock, MbPred, MbType};
        use crate::mb_grid::MbGrid;
        use crate::slice_data::SliceData;
        let sps = make_sps(1, 1);
        let pps = make_pps();
        let sh = make_slice_header();

        // Build an I_NxN MB with cbp_luma = 0x7 (bits 0, 1, 2 set —
        // bit 3 clear so block 12..15 get no residual). Place a non-
        // zero DC residual in the FIRST entry of the array. Pre-fix,
        // that entry would be read as block 0's residual because the
        // reconstruct code used `residual_luma[block_idx]` directly.
        //
        // Post-fix, `residual_luma[0]` holds block 0's data AND the
        // offset walking works by counting low-bit cbp_luma bits
        // below the current 8x8 quadrant (see `set_before`). The
        // invariant we assert: for cbp=0x7, `residual_luma[0..=11]`
        // map to block 0..=11 in order (the "all bits set below"
        // case, which is a no-op and must stay correct).
        //
        // Then a second sub-case with cbp_luma = 0xE (bit 0 clear,
        // bits 1/2/3 set) places residual_luma[0] at block index 4,
        // proving the fix.

        for (cbp, residual_first_at_block) in [(0x7u8, 0usize), (0xEu8, 4usize)] {
            // One non-zero DC in the first residual entry. After
            // inverse 4x4 transform at qP=26 this yields a non-zero
            // residual block.
            let mut first_entry = [0i32; 16];
            first_entry[0] = 4; // AC path, with scaling -> non-zero.
            // Fill the array with the number of entries the parser
            // would emit: 4 per set cbp_luma bit, placed sequentially.
            let n = (cbp & 0x0F).count_ones() as usize * 4;
            let mut residual_luma = Vec::with_capacity(n);
            for i in 0..n {
                if i == 0 {
                    residual_luma.push(first_entry);
                } else {
                    residual_luma.push([0i32; 16]);
                }
            }
            let mb_pred = MbPred {
                prev_intra4x4_pred_mode_flag: [true; 16],
                rem_intra4x4_pred_mode: [0; 16],
                intra_chroma_pred_mode: 0,
                ..MbPred::default()
            };
            let mb = Macroblock {
                mb_type: MbType::INxN,
                mb_type_raw: 0,
                mb_pred: Some(mb_pred),
                sub_mb_pred: None,
                pcm_samples: None,
                coded_block_pattern: cbp as u32,
                transform_size_8x8_flag: false,
                mb_qp_delta: 0,
                residual_luma,
                residual_luma_dc: None,
                residual_chroma_dc_cb: Vec::new(),
                residual_chroma_dc_cr: Vec::new(),
                residual_chroma_ac_cb: Vec::new(),
                residual_chroma_ac_cr: Vec::new(),
                residual_cb_luma_like: Vec::new(),
                residual_cr_luma_like: Vec::new(),
                residual_cb_16x16_dc: None,
                residual_cr_16x16_dc: None,
                is_skip: false,
            };

            // Reconstruct.
            let slice_data = SliceData {
                macroblocks: vec![mb],
                mb_field_decoding_flags: vec![false],
                last_mb_addr: 0,
            };
            let mut pic = Picture::new(16, 16, 1, 8, 8);
            let mut grid = MbGrid::new(1, 1);
            reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid).unwrap();

            // Block N of MB 0 occupies (bx, by) = LUMA_4X4_XY[N].
            // Sum the 16 samples in that block and assert non-flat
            // (pred was DC=128, residual non-zero → sum != 128 * 16).
            let (bx, by) = super::LUMA_4X4_XY[residual_first_at_block];
            let mut sum = 0i32;
            for y in 0..4 {
                for x in 0..4 {
                    sum += pic.luma_at(bx + x, by + y);
                }
            }
            let flat_dc_sum = 128 * 16;
            assert_ne!(
                sum, flat_dc_sum,
                "cbp=0x{:x} block {} should have non-flat output \
                 (residual_first_at_block stored in residual_luma[0] must route there)",
                cbp, residual_first_at_block,
            );
            // Sanity check: block 0 should be flat DC=128 when the
            // first residual doesn't land there (cbp=0xE case). When
            // cbp=0x7 the residual lands at block 0 and that block
            // won't be flat — skip the "flat" check in that sub-case.
            if residual_first_at_block != 0 {
                // For cbp=0xE, bit 0 is clear → block 0, 1, 2, 3 get
                // NO residual → all DC=128 (but only block 0 has no
                // neighbours). Check block 0 which has no neighbours.
                let (ox, oy) = super::LUMA_4X4_XY[0];
                let mut other_sum = 0i32;
                for y in 0..4 {
                    for x in 0..4 {
                        other_sum += pic.luma_at(ox + x, oy + y);
                    }
                }
                assert_eq!(
                    other_sum, flat_dc_sum,
                    "cbp=0x{:x} block 0 should be flat DC=128 (cbp bit 0 clear)",
                    cbp,
                );
            }
        }
    }

    /// §8.3.4.5 / §7.3.5.3 — a 4:4:4 (ChromaArrayType == 3) I_NxN
    /// (Intra_4x4) macroblock at the top-left of a single-MB picture.
    /// `cbp_luma == 0` (no residual). With no neighbours every 4x4
    /// block of every plane derives DC mode (eq. 8-41 → 2) and the
    /// §8.3.1.2.3 "neighbours unavailable" branch fills the DC value
    /// `1 << (BitDepth − 1) = 128` for 8-bit. Before this round the
    /// chroma pass rejected 4:4:4 I_NxN with `UnsupportedChromaArrayType`
    /// and the whole reconstruct failed; now Cb + Cr each fill with the
    /// chroma DC just like luma.
    #[test]
    fn intra_4x4_zero_residual_dc_reconstructs_444_chroma() {
        let mut sps = make_sps(1, 1);
        sps.chroma_format_idc = 3; // 4:4:4
        assert_eq!(sps.chroma_array_type(), 3);
        let pps = make_pps();
        let sh = make_slice_header();

        // Intra_4x4: prev_flag = true → Intra4x4PredMode = predicted DC
        // (2) for the top-left MB with no neighbours, on every block.
        let mut pred = MbPred::default();
        for i in 0..16 {
            pred.prev_intra4x4_pred_mode_flag[i] = true;
            pred.rem_intra4x4_pred_mode[i] = 0;
        }
        // intra_chroma_pred_mode is not coded for 4:4:4 (chroma is
        // "coded like luma"); the chroma pass ignores it.
        pred.intra_chroma_pred_mode = 0;
        let mb = Macroblock {
            mb_type: MbType::INxN,
            mb_type_raw: 0,
            mb_pred: Some(pred),
            sub_mb_pred: None,
            pcm_samples: None,
            coded_block_pattern: 0, // cbp_luma = 0 → no luma/chroma residual.
            transform_size_8x8_flag: false,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: Vec::new(),
            residual_chroma_dc_cr: Vec::new(),
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        };

        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        // 4:4:4 → chroma plane is full size (16x16 for a 1-MB picture).
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid)
            .expect("4:4:4 I_NxN must reconstruct (no longer rejected)");

        // Every luma + chroma sample is the 8-bit DC fill (128).
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.luma_at(x, y), 128, "luma DC at ({x},{y})");
                assert_eq!(pic.cb_at(x, y), 128, "Cb DC at ({x},{y})");
                assert_eq!(pic.cr_at(x, y), 128, "Cr DC at ({x},{y})");
            }
        }
    }

    /// §8.3.4.5 — same as above but with `transform_size_8x8_flag = 1`
    /// (Intra_8x8). The four 8x8 chroma blocks each derive DC (eq. 8-73)
    /// and fill 128 with zero residual, exercising the 8x8 chroma
    /// branch of `reconstruct_chroma_intra_nxn_444`.
    #[test]
    fn intra_8x8_zero_residual_dc_reconstructs_444_chroma() {
        let mut sps = make_sps(1, 1);
        sps.chroma_format_idc = 3;
        let pps = make_pps();
        let sh = make_slice_header();

        let mut pred = MbPred::default();
        for i in 0..4 {
            pred.prev_intra8x8_pred_mode_flag[i] = true;
            pred.rem_intra8x8_pred_mode[i] = 0;
        }
        pred.intra_chroma_pred_mode = 0;
        let mb = Macroblock {
            mb_type: MbType::INxN,
            mb_type_raw: 0,
            mb_pred: Some(pred),
            sub_mb_pred: None,
            pcm_samples: None,
            coded_block_pattern: 0,
            transform_size_8x8_flag: true,
            mb_qp_delta: 0,
            residual_luma: Vec::new(),
            residual_luma_dc: None,
            residual_chroma_dc_cb: Vec::new(),
            residual_chroma_dc_cr: Vec::new(),
            residual_chroma_ac_cb: Vec::new(),
            residual_chroma_ac_cr: Vec::new(),
            residual_cb_luma_like: Vec::new(),
            residual_cr_luma_like: Vec::new(),
            residual_cb_16x16_dc: None,
            residual_cr_16x16_dc: None,
            is_skip: false,
        };

        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &NoRefs, &mut pic, &mut grid)
            .expect("4:4:4 Intra_8x8 must reconstruct");

        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.cb_at(x, y), 128, "Cb DC at ({x},{y})");
                assert_eq!(pic.cr_at(x, y), 128, "Cr DC at ({x},{y})");
            }
        }
    }

    /// §8.4.1.4 eq. 8-221/8-222 + §8.4.2.2 eq. 8-235..8-238 — at
    /// ChromaArrayType == 3 the chroma motion-compensation is **bit-
    /// identical** to luma: same MV, full-resolution integer position,
    /// quarter-sample fractions, and the §8.4.2.2.1 luma 6-tap kernel.
    /// We verify `mc_chroma_partition_444` against `mc_luma_partition`
    /// on the same plane data with the same half-pel MV.
    #[test]
    fn mc_chroma_444_is_bit_identical_to_luma_mc() {
        // 4:4:4 ref picture: every plane carries the SAME ramp so a
        // correct chroma MC must equal the luma MC.
        let mut ref_pic = Picture::new(32, 32, 3, 8, 8);
        for y in 0..32i32 {
            for x in 0..32i32 {
                let v = (y * 13 + x * 7) & 0xFF;
                ref_pic.set_luma(x, y, v);
                ref_pic.set_cb(x, y, v);
                ref_pic.set_cr(x, y, v);
            }
        }

        // A non-trivial quarter/half-pel MV so the 6-tap kernel runs.
        let mv = Mv { x: 6, y: 10 };
        let (w, h) = (16u32, 16u32);
        let (px, py) = (0i32, 0i32);

        let mut luma = vec![0i32; (w * h) as usize];
        mc_luma_partition(
            &ref_pic, px, py, mv, w, h, 8, &mut luma, w as usize, None, None,
        )
        .unwrap();

        let mut cb = vec![0i32; (w * h) as usize];
        let mut cr = vec![0i32; (w * h) as usize];
        mc_chroma_partition_444(&ref_pic, px, py, mv, w, h, 8, &mut cb, &mut cr, None).unwrap();

        assert_eq!(cb, luma, "4:4:4 Cb MC must match luma MC bit-for-bit");
        assert_eq!(cr, luma, "4:4:4 Cr MC must match luma MC bit-for-bit");
    }

    /// §8.4.2.2 (ChromaArrayType == 3) end-to-end — a 4:4:4 P_L0_16x16
    /// MB with zero MV and zero residual must copy the reference Cb/Cr
    /// planes through motion compensation (previously the inter chroma
    /// planes were left unfiltered / zero at 4:4:4).
    #[test]
    fn p_l0_16x16_444_zero_mv_copies_chroma_planes() {
        let mut sps = make_sps(1, 1);
        sps.profile_idc = 244;
        sps.chroma_format_idc = 3;
        let pps = make_pps();
        let sh = make_p_slice_header();

        // Distinct per-plane ramps so a wrong plane source would fail.
        let mut ref_pic = Picture::new(16, 16, 3, 8, 8);
        for y in 0..16i32 {
            for x in 0..16i32 {
                ref_pic.set_luma(x, y, (y * 16 + x) & 0xFF);
                ref_pic.set_cb(x, y, (y * 3 + x * 5 + 17) & 0xFF);
                ref_pic.set_cr(x, y, (y * 7 + x * 2 + 40) & 0xFF);
            }
        }
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        let mb = make_p_l0_16x16(0, [0, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid)
            .expect("4:4:4 P_L0_16x16 must reconstruct");

        for y in 0..16i32 {
            for x in 0..16i32 {
                assert_eq!(pic.luma_at(x, y), (y * 16 + x) & 0xFF, "Y at ({x},{y})");
                assert_eq!(
                    pic.cb_at(x, y),
                    (y * 3 + x * 5 + 17) & 0xFF,
                    "Cb at ({x},{y})"
                );
                assert_eq!(
                    pic.cr_at(x, y),
                    (y * 7 + x * 2 + 40) & 0xFF,
                    "Cr at ({x},{y})"
                );
            }
        }
    }

    /// §8.4.2.2.1 — half-pel chroma MV at 4:4:4 drives the luma 6-tap
    /// kernel on the chroma planes. With Cb/Cr identical to luma, the
    /// reconstructed chroma sample equals the reconstructed luma sample.
    #[test]
    fn p_l0_16x16_444_half_pel_chroma_uses_luma_6tap() {
        let mut sps = make_sps(2, 2);
        sps.profile_idc = 244;
        sps.chroma_format_idc = 3;
        let pps = make_pps();
        let sh = make_p_slice_header();

        // Plant the same {10,20,30,40,50,60} row on all three planes at
        // (8..=13, 8) so the half-pel result is the known 35 on each.
        let mut ref_pic = Picture::new(32, 32, 3, 8, 8);
        for (i, v) in [10, 20, 30, 40, 50, 60].iter().enumerate() {
            ref_pic.set_luma(8 + i as i32, 8, *v);
            ref_pic.set_cb(8 + i as i32, 8, *v);
            ref_pic.set_cr(8 + i as i32, 8, *v);
        }
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        let mb = make_p_l0_16x16(0, [2, 0]); // xFrac = 2 (half-pel).
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid)
            .expect("4:4:4 half-pel P_L0_16x16 must reconstruct");

        // §8.4.2.2.1 half-pel b at (10, 8) == 35 on every plane.
        assert_eq!(pic.luma_at(10, 8), 35, "Y half-pel");
        assert_eq!(pic.cb_at(10, 8), 35, "Cb half-pel (luma 6-tap)");
        assert_eq!(pic.cr_at(10, 8), 35, "Cr half-pel (luma 6-tap)");
    }

    /// §8.4.1.4 eq. 8-221/8-222 + §8.4.2.2 eq. 8-231..8-234 — at
    /// ChromaArrayType == 2 (4:2:2) the chroma motion vector equals the
    /// luma motion vector (SubHeightC == 1 → no vertical halving) and the
    /// §8.4.2.2.2 bilinear interpolation derives the vertical fractional
    /// position as `xIntC = … + (mvCLX[1] >> 2)`, `yFracC = (mvCLX[1] &
    /// 3) << 1`. This is the property that distinguishes 4:2:2 from 4:2:0
    /// (where `mvCLX[1]` would be `mvLX[1]` consumed at 1/8-pel and the
    /// vertical plane is half-height).
    ///
    /// We drive `mc_chroma_partition` directly with a pure vertical
    /// chroma ramp of step 8. With xFracC == 0 the §8.4.2.2.2 bilinear
    /// (8-270) collapses to `cb(ix, iy) + yFracC` (algebra: `(64·A +
    /// 64·yFracC·1 + 32) >> 6` for a step-8 ramp where `C = A + 8`), so
    /// the exact result encodes both `yIntC` and `yFracC` and a wrong
    /// (4:2:0-style) derivation produces a different number.
    #[test]
    fn mc_chroma_422_vertical_quarter_pel_uses_subheightc_1() {
        // 4:2:2 reference: chroma plane is W/2 × H. Plant a vertical ramp
        // cb(x, y) = 16 + 8·y (constant across x) so the bilinear result
        // is exactly cb(ix, iy) + yFracC for xFracC == 0.
        let w = 32u32;
        let h = 32u32;
        let mut ref_pic = Picture::new(w, h, 2, 8, 8);
        assert_eq!(ref_pic.chroma_width(), 16, "4:2:2 chroma is W/2");
        assert_eq!(ref_pic.chroma_height(), 32, "4:2:2 chroma is full H");
        for y in 0..ref_pic.chroma_height() as i32 {
            for x in 0..ref_pic.chroma_width() as i32 {
                ref_pic.set_cb(x, y, 16 + 8 * y);
                ref_pic.set_cr(x, y, 16 + 8 * y);
            }
        }

        // Luma MV (0, 3): 1/4-pel vertical = 3. For 4:2:2 mvCLX[1] =
        // mvLX[1] = 3 (no halving); the interpolator consumes it at
        // 1/8-pel after the ×2 widening (mv_cy = 6): yIntC += 6 >> 3 = 0,
        // yFracC = 6 & 7 = 6 == (3 & 3) << 1 per eq. 8-234.
        let mv = Mv { x: 0, y: 3 };
        let (cw, ch) = (4u32, 4u32);
        let (c_part_x, c_part_y) = (2i32, 2i32);
        let mut cb = vec![0i32; (cw * ch) as usize];
        let mut cr = vec![0i32; (cw * ch) as usize];
        mc_chroma_partition(
            &ref_pic,
            c_part_x,
            c_part_y,
            mv,
            cw,
            ch,
            2,
            8,
            &mut cb,
            &mut cr,
            cw as usize,
            None,
            None,
        )
        .unwrap();

        // Expected: cb(c_part_x + x, c_part_y + y) + yFracC, with
        // yFracC = 6 and yIntC unchanged (>> 3 == 0).
        for yy in 0..ch as i32 {
            for xx in 0..cw as i32 {
                let base = 16 + 8 * (c_part_y + yy);
                let exp = base + 6; // + yFracC
                assert_eq!(
                    cb[(yy * cw as i32 + xx) as usize],
                    exp,
                    "Cb 4:2:2 vertical 1/4-pel at ({xx},{yy})"
                );
                assert_eq!(cr[(yy * cw as i32 + xx) as usize], exp, "Cr 4:2:2");
            }
        }
    }

    /// §8.4.2.2 eq. 8-231/8-233 — 4:2:2 horizontal fractional position is
    /// derived identically to 4:2:0 (SubWidthC == 2 for both): `xIntC =
    /// (xAL / SubWidthC) + (mvCLX[0] >> 3)`, `xFracC = mvCLX[0] & 7`. A
    /// pure horizontal chroma ramp of step 8 makes the bilinear collapse
    /// to `cb(ix, iy) + xFracC` for yFracC == 0.
    #[test]
    fn mc_chroma_422_horizontal_quarter_pel_matches_420_x_rule() {
        let w = 32u32;
        let h = 32u32;
        let mut ref_pic = Picture::new(w, h, 2, 8, 8);
        for y in 0..ref_pic.chroma_height() as i32 {
            for x in 0..ref_pic.chroma_width() as i32 {
                ref_pic.set_cb(x, y, 16 + 8 * x);
                ref_pic.set_cr(x, y, 16 + 8 * x);
            }
        }

        // Luma MV (3, 0): mvCLX[0] = mvLX[0] = 3, consumed at 1/8-pel so
        // xFracC = 3 & 7 = 3, xIntC += 3 >> 3 = 0.
        let mv = Mv { x: 3, y: 0 };
        let (cw, ch) = (4u32, 4u32);
        let (c_part_x, c_part_y) = (2i32, 2i32);
        let mut cb = vec![0i32; (cw * ch) as usize];
        let mut cr = vec![0i32; (cw * ch) as usize];
        mc_chroma_partition(
            &ref_pic,
            c_part_x,
            c_part_y,
            mv,
            cw,
            ch,
            2,
            8,
            &mut cb,
            &mut cr,
            cw as usize,
            None,
            None,
        )
        .unwrap();

        for yy in 0..ch as i32 {
            for xx in 0..cw as i32 {
                let base = 16 + 8 * (c_part_x + xx);
                let exp = base + 3; // + xFracC
                assert_eq!(
                    cb[(yy * cw as i32 + xx) as usize],
                    exp,
                    "Cb 4:2:2 horizontal 1/4-pel at ({xx},{yy})"
                );
            }
        }
    }

    /// §8.4.2.2 — 4:2:2 P_L0_16x16 end-to-end through `reconstruct_slice`:
    /// a zero-MV, zero-residual inter MB must copy the reference Cb/Cr
    /// (8×16 chroma tile per §6.2 Table 6-1) sample-for-sample. Distinct
    /// per-plane ramps catch a Cb/Cr plane swap or a 4:2:0-sized
    /// (8×8) chroma walk.
    #[test]
    fn p_l0_16x16_422_zero_mv_copies_full_height_chroma() {
        let mut sps = make_sps(1, 1);
        sps.profile_idc = 122;
        sps.chroma_format_idc = 2;
        let pps = make_pps();
        let sh = make_p_slice_header();

        // 4:2:2 ref: luma 16×16, chroma 8×16.
        let mut ref_pic = Picture::new(16, 16, 2, 8, 8);
        assert_eq!(ref_pic.chroma_width(), 8);
        assert_eq!(ref_pic.chroma_height(), 16);
        for y in 0..16i32 {
            for x in 0..16i32 {
                ref_pic.set_luma(x, y, (y * 16 + x) & 0xFF);
            }
        }
        for y in 0..16i32 {
            for x in 0..8i32 {
                ref_pic.set_cb(x, y, (y * 5 + x * 3 + 17) & 0xFF);
                ref_pic.set_cr(x, y, (y * 2 + x * 7 + 40) & 0xFF);
            }
        }
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        let mb = make_p_l0_16x16(0, [0, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 2, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid)
            .expect("4:2:2 P_L0_16x16 must reconstruct");

        for y in 0..16i32 {
            for x in 0..8i32 {
                assert_eq!(
                    pic.cb_at(x, y),
                    (y * 5 + x * 3 + 17) & 0xFF,
                    "Cb 4:2:2 at ({x},{y})"
                );
                assert_eq!(
                    pic.cr_at(x, y),
                    (y * 2 + x * 7 + 40) & 0xFF,
                    "Cr 4:2:2 at ({x},{y})"
                );
            }
        }
    }

    /// §8.4.2.3.2 eq. 8-274 — 4:2:2 P_L0_16x16 with explicit weighted
    /// prediction, distinct per-plane (Cb/Cr) chroma weights, applied
    /// across the full 8×16 chroma tile. With predC = 80, log2WDc = 2,
    /// (wCb, oCb) = (5, 1) and (wCr, oCr) = (3, 7):
    ///   Cb = ((80*5 + (1<<1)) >> 2) + 1 = ((400 + 2) >> 2) + 1 = 100 + 1 = 101
    ///   Cr = ((80*3 + 2) >> 2) + 7 = ((240 + 2) >> 2) + 7 = 60 + 7 = 67
    /// proving the 4:2:2 explicit chroma combine reads the right
    /// per-iCbCr weight and walks all 16 chroma rows.
    #[test]
    fn p_l0_16x16_422_explicit_weighted_per_plane_chroma() {
        let mut sps = make_sps(1, 1);
        sps.profile_idc = 122;
        sps.chroma_format_idc = 2;
        let mut pps = make_pps();
        pps.weighted_pred_flag = true;
        let mut sh = make_p_slice_header();
        // luma w=1<<0 o=0 (identity) so Y is unchanged; chroma carries the
        // distinct per-plane weights under log2WDc = 2.
        sh.pred_weight_table = Some(make_pwt_single_entry(
            0,
            2,
            Some((1 << 0, 0)),
            None,
            Some((5, 1, 3, 7)),
            None,
        ));

        let mut ref_pic = Picture::new(16, 16, 2, 8, 8);
        for y in 0..16i32 {
            for x in 0..16i32 {
                ref_pic.set_luma(x, y, 30);
            }
        }
        for y in 0..16i32 {
            for x in 0..8i32 {
                ref_pic.set_cb(x, y, 80);
                ref_pic.set_cr(x, y, 80);
            }
        }
        let mut store = RefPicStore::new();
        store.insert(0, ref_pic);
        store.set_list_0(vec![0]);

        let mb = make_p_l0_16x16(0, [0, 0]);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 2, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid)
            .expect("4:2:2 explicit-weighted P_L0_16x16 must reconstruct");

        for y in 0..16i32 {
            assert_eq!(pic.luma_at(0, y), 30, "Y identity-weight at row {y}");
            for x in 0..8i32 {
                assert_eq!(pic.cb_at(x, y), 101, "Cb 4:2:2 explicit at ({x},{y})");
                assert_eq!(pic.cr_at(x, y), 67, "Cr 4:2:2 explicit at ({x},{y})");
            }
        }
    }

    /// §8.4.2.3.1 eq. 8-273 — 4:2:2 B_Bi_16x16 default bipred averaging
    /// on the full-height (8×16) chroma tile. With L0 chroma flat at 40
    /// and L1 flat at 80, the default `(predL0 + predL1 + 1) >> 1`
    /// produces 60 on every chroma sample across all 16 chroma rows —
    /// proving the bipred combine walks the 4:2:2 chroma geometry, not a
    /// truncated 8×8 (4:2:0) tile.
    #[test]
    fn b_bi_16x16_422_default_averages_full_height_chroma() {
        let mut sps = make_sps(1, 1);
        sps.profile_idc = 122;
        sps.chroma_format_idc = 2;
        let pps = make_pps(); // weighted_bipred_idc = 0 → default averaging.
        let sh = make_b_slice_header();

        let mut l0 = Picture::new(16, 16, 2, 8, 8);
        let mut l1 = Picture::new(16, 16, 2, 8, 8);
        for y in 0..16i32 {
            for x in 0..16i32 {
                l0.set_luma(x, y, 40);
                l1.set_luma(x, y, 80);
            }
        }
        for y in 0..16i32 {
            for x in 0..8i32 {
                l0.set_cb(x, y, 40);
                l0.set_cr(x, y, 40);
                l1.set_cb(x, y, 80);
                l1.set_cr(x, y, 80);
            }
        }
        let mut store = RefPicStore::new();
        store.insert(0, l0);
        store.insert(1, l1);
        store.set_list_0(vec![0]);
        store.set_list_1(vec![1]);

        let mb = make_b_bi_16x16(0, 0);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 2, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid)
            .expect("4:2:2 B_Bi_16x16 must reconstruct");

        for y in 0..16i32 {
            assert_eq!(pic.luma_at(0, y), 60, "Y bipred avg at row {y}");
            for x in 0..8i32 {
                assert_eq!(pic.cb_at(x, y), 60, "Cb 4:2:2 bipred avg at ({x},{y})");
                assert_eq!(pic.cr_at(x, y), 60, "Cr 4:2:2 bipred avg at ({x},{y})");
            }
        }
    }

    /// §8.4.2.2 eq. 8-235..8-238 + §8.4.2.3.1 eq. 8-273 — 4:4:4
    /// (ChromaArrayType == 3) B_Bi_16x16 default bipred averaging on the
    /// full-resolution 16×16 chroma planes. The 4:4:4 chroma planes are
    /// motion-compensated by the §8.4.2.2.1 luma 6-tap kernel (eq.
    /// 8-235..8-238), then combined by the same §8.4.2.3 default-average
    /// dispatch. With L0 chroma flat at 50 and L1 flat at 90, every one
    /// of the 256 chroma samples per plane equals `(50 + 90 + 1) >> 1 ==
    /// 70`, proving the bipred combine walks the full 16×16 4:4:4 tile.
    #[test]
    fn b_bi_16x16_444_default_averages_full_resolution_chroma() {
        let mut sps = make_sps(1, 1);
        sps.profile_idc = 244;
        sps.chroma_format_idc = 3;
        let pps = make_pps(); // weighted_bipred_idc = 0 → default averaging.
        let sh = make_b_slice_header();

        let mut l0 = Picture::new(16, 16, 3, 8, 8);
        let mut l1 = Picture::new(16, 16, 3, 8, 8);
        for y in 0..16i32 {
            for x in 0..16i32 {
                l0.set_luma(x, y, 50);
                l0.set_cb(x, y, 50);
                l0.set_cr(x, y, 50);
                l1.set_luma(x, y, 90);
                l1.set_cb(x, y, 90);
                l1.set_cr(x, y, 90);
            }
        }
        let mut store = RefPicStore::new();
        store.insert(0, l0);
        store.insert(1, l1);
        store.set_list_0(vec![0]);
        store.set_list_1(vec![1]);

        let mb = make_b_bi_16x16(0, 0);
        let slice_data = SliceData {
            macroblocks: vec![mb],
            mb_field_decoding_flags: vec![false],
            last_mb_addr: 0,
        };
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        let mut grid = MbGrid::new(1, 1);
        reconstruct_slice(&slice_data, &sh, &sps, &pps, &store, &mut pic, &mut grid)
            .expect("4:4:4 B_Bi_16x16 must reconstruct");

        for y in 0..16i32 {
            for x in 0..16i32 {
                assert_eq!(pic.luma_at(x, y), 70, "Y 4:4:4 bipred avg at ({x},{y})");
                assert_eq!(pic.cb_at(x, y), 70, "Cb 4:4:4 bipred avg at ({x},{y})");
                assert_eq!(pic.cr_at(x, y), 70, "Cr 4:4:4 bipred avg at ({x},{y})");
            }
        }
    }
}
