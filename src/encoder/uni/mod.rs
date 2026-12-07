//! One mode-decision core for the I, P and B pictures of the 8-bit
//! 4:2:0 / 4:0:0 frame encoder, with two entropy back-ends.
//!
//! A picture is coded in two strictly separated steps per macroblock:
//!
//! 1. **Analysis** ([`decide`]) turns the source samples, the
//!    reconstruction so far and the reference picture into a
//!    [`MbCode`]: macroblock class, partitioning, motion vectors, intra
//!    modes, quantised levels and the reconstruction. Every decision is
//!    a Lagrangian `D + λ·R` comparison whose rate term is the exact
//!    §9.2 CAVLC length of the candidate's syntax — for both entropy
//!    coders, so the decisions (and with them the reconstruction) do
//!    not depend on `entropy_coding_mode_flag`.
//! 2. A **writer** ([`cavlc`] or [`cabac`]) serialises the `MbCode`.
//!
//! The neighbour state both steps need (motion vectors for the
//! §8.4.1.3 predictors, coefficient counts for §9.2.1.1 `nC`, coded
//! block flags and syntax values for the §9.3.3.1.1 context
//! increments, Intra_4x4 modes for §8.3.1.1) lives in one [`MbInfo`]
//! per macroblock.

// Block and plane indices address several parallel arrays at once.
#![allow(clippy::needless_range_loop)]

pub(crate) mod adapt;
pub(crate) mod bits;
pub(crate) mod cabac;
pub(crate) mod cavlc;
pub(crate) mod decide;
pub(crate) mod intra;
pub(crate) mod picture;
pub(crate) mod resid;
pub(crate) mod search;

/// Slice type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    I,
    /// Table 7-13 `mb_type` numbering, P_Skip.
    P,
    /// Table 7-14 `mb_type` numbering, B_Skip / direct prediction;
    /// one active reference picture per list.
    B,
}

/// Slice-level facts the macroblock syntax depends on.
#[derive(Clone, Copy)]
pub(crate) struct Syntax {
    pub kind: Kind,
    /// Active reference pictures of list 0
    /// (`num_ref_idx_l0_active_minus1 + 1`).
    pub nrefs: usize,
    /// ChromaArrayType 0: no chroma syntax elements.
    pub mono: bool,
    /// PPS `transform_8x8_mode_flag`: `transform_size_8x8_flag` is
    /// part of the macroblock layer.
    pub t8: bool,
}

/// A motion vector (or vector difference) in quarter luma samples.
pub(crate) type Mv = (i16, i16);

/// Column of the 4x4 luma block `luma4x4BlkIdx` (§6.4.3, Figure 6-10).
pub(crate) const BLK_X: [usize; 16] = [0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3];
/// Row of the 4x4 luma block `luma4x4BlkIdx`.
pub(crate) const BLK_Y: [usize; 16] = [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3];
/// `luma4x4BlkIdx` of the block at raster position `x + 4 * y`.
pub(crate) const RASTER_TO_BLK: [usize; 16] =
    [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];
/// §8.5.6 zig-zag scan: raster coefficient index of scan position `k`.
pub(crate) const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Macroblock class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// P_Skip or B_Skip.
    Skip,
    /// B_Direct_16x16.
    Direct,
    /// P_L0_16x16, P_L0_L0_16x8, P_L0_L0_8x16, P_8x8 and their B
    /// counterparts (Table 7-14 rows 1..=22).
    Inter,
    /// Intra_16x16.
    I16,
    /// I_NxN with the 4x4 transform (Intra_4x4).
    I4,
    /// I_NxN with the 8x8 transform (Intra_8x8).
    I8,
}

/// Macroblock partitioning of an inter macroblock (Table 7-13).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Part {
    P16x16,
    P16x8,
    P8x16,
    /// Four 8x8 sub-macroblocks (P_L0_8x8; in B pictures direct, L0,
    /// L1 or Bi each).
    P8x8,
}

/// Prediction of one partition of a B macroblock ([`MbInfo::dir`]).
pub(crate) const DIR_L0: u8 = 0;
pub(crate) const DIR_L1: u8 = 1;
pub(crate) const DIR_BI: u8 = 2;
/// B_Direct_8x8 sub-macroblock.
pub(crate) const DIR_DIRECT: u8 = 3;

/// Table 7-14 — `mb_type` of an inter B macroblock (not direct).
pub(crate) fn b_mb_type(part: Part, dir: &[u8; 4]) -> u32 {
    let pair = |a: u8, b: u8| match (a, b) {
        (DIR_L0, DIR_L0) => 4,
        (DIR_L1, DIR_L1) => 6,
        (DIR_L0, DIR_L1) => 8,
        (DIR_L1, DIR_L0) => 10,
        (DIR_L0, DIR_BI) => 12,
        (DIR_L1, DIR_BI) => 14,
        (DIR_BI, DIR_L0) => 16,
        (DIR_BI, DIR_L1) => 18,
        _ => 20,
    };
    match part {
        Part::P16x16 => 1 + u32::from(dir[0]),
        Part::P16x8 => pair(dir[0], dir[2]),
        Part::P8x16 => pair(dir[0], dir[1]) + 1,
        Part::P8x8 => 22,
    }
}

/// Table 7-18 — `sub_mb_type` of an 8x8 sub-macroblock of a B
/// macroblock predicted as one block.
#[inline]
pub(crate) fn b_sub_mb_type(dir: u8) -> u32 {
    match dir {
        DIR_DIRECT => 0,
        DIR_L0 => 1,
        DIR_L1 => 2,
        _ => 3,
    }
}

/// What later macroblocks (and the writers) need to know about a coded
/// macroblock. 4x4-block arrays are indexed in raster order
/// (`x + 4 * y`), 8x8 arrays as `x8 + 2 * y8`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MbInfo {
    pub class: Class,
    pub part: Part,
    /// B macroblocks of class `Inter`: how each 8x8 quadrant is
    /// predicted (`DIR_*`). All `DIR_L0` in P pictures.
    pub dir: [u8; 4],
    /// Motion vector of every 4x4 block, per list; zero where the
    /// list is not used.
    pub mv: [[Mv; 16]; 2],
    /// Coded vector difference of the partition covering each block,
    /// per list; zero where none is coded (skipped / direct blocks,
    /// unused lists).
    pub mvd: [[Mv; 16]; 2],
    /// Reference index per 8x8 block and list (-1: intra or list not
    /// used).
    pub refi: [[i8; 4]; 2],
    /// §9.2.1 `TotalCoeff` of every luma 4x4 block (for Intra_16x16:
    /// of its AC block); 0 for blocks that are not coded.
    pub nz: [u8; 16],
    /// `TotalCoeff` of the chroma AC blocks, per plane.
    pub nzc: [[u8; 4]; 2],
    /// Coded DC blocks: bit 0 Intra16x16DCLevel, bit 1 Cb DC, bit 2 Cr DC.
    pub dc_cbf: u8,
    /// Intra4x4PredMode per block — for Intra_8x8 the mode of the 8x8
    /// block a 4x4 block lies in; 2 (DC) for every other class
    /// (§8.3.1.1, §8.3.2.1).
    pub i4: [u8; 16],
    /// `transform_size_8x8_flag` (§7.4.5): the luma residual uses the
    /// 8x8 transform. `luma` / `nz` then hold each 8x8 block as the
    /// four interleaved 4x4 blocks of §7.3.5.3.2.
    pub t8: bool,
    pub i16_mode: u8,
    pub chroma_mode: u8,
    pub cbp_luma: u8,
    pub cbp_chroma: u8,
    /// QP_Y of the macroblock (§7.4.5: the previous macroblock's when
    /// this one carries no `mb_qp_delta`).
    pub qp: u8,
    /// Coded `mb_qp_delta` (0 when none is coded).
    pub qp_delta: i8,
}

impl MbInfo {
    pub(crate) const fn blank(qp: u8) -> Self {
        Self {
            class: Class::Skip,
            part: Part::P16x16,
            dir: [DIR_L0; 4],
            mv: [[(0, 0); 16]; 2],
            mvd: [[(0, 0); 16]; 2],
            refi: [[0; 4], [-1; 4]],
            nz: [0; 16],
            nzc: [[0; 4]; 2],
            dc_cbf: 0,
            i4: [2; 16],
            t8: false,
            i16_mode: 0,
            chroma_mode: 0,
            cbp_luma: 0,
            cbp_chroma: 0,
            qp,
            qp_delta: 0,
        }
    }

    #[inline]
    pub(crate) fn is_intra(&self) -> bool {
        matches!(self.class, Class::I16 | Class::I4 | Class::I8)
    }

    /// §9.3.3.1.1.9 — whether the transform block covering the 4x4
    /// luma block `(bx, by)` has `coded_block_flag` 1: with the 8x8
    /// transform (no flag of its own outside 4:4:4) that is the
    /// block's coded_block_pattern bit.
    #[inline]
    pub(crate) fn luma_cbf(&self, bx: usize, by: usize) -> bool {
        if self.t8 {
            self.cbp_luma & (1 << ((by / 2) * 2 + bx / 2)) != 0
        } else {
            self.nz[by * 4 + bx] != 0
        }
    }

    /// Whether the macroblock carries `mb_qp_delta` (§7.3.5).
    #[inline]
    pub(crate) fn has_qp_delta(&self) -> bool {
        match self.class {
            Class::Skip => false,
            Class::I16 => true,
            _ => self.cbp_luma != 0 || self.cbp_chroma != 0,
        }
    }

    /// Mark the macroblock intra: no motion in either list.
    #[inline]
    pub(crate) fn clear_motion(&mut self) {
        self.refi = [[-1; 4]; 2];
        self.mv = [[(0, 0); 16]; 2];
        self.mvd = [[(0, 0); 16]; 2];
        self.dir = [DIR_L0; 4];
    }

    /// Give the 4x4 blocks of a partition their motion in `list`
    /// (`refi < 0`: the list is not used there).
    #[inline]
    pub(crate) fn set_motion(
        &mut self,
        list: usize,
        (bx, by, bw, bh): (usize, usize, usize, usize),
        refi: i8,
        mv: Mv,
    ) {
        let mv = if refi < 0 { (0, 0) } else { mv };
        for y in by..by + bh {
            for x in bx..bx + bw {
                self.mv[list][y * 4 + x] = mv;
                self.refi[list][(y / 2) * 2 + x / 2] = refi;
            }
        }
    }
}

/// A macroblock ready for either writer.
#[derive(Clone)]
pub(crate) struct MbCode {
    pub info: MbInfo,
    /// Luma levels per `luma4x4BlkIdx` in scan order. Intra_16x16:
    /// the 15 AC levels in `[0..15]`.
    pub luma: [[i32; 16]; 16],
    /// Intra16x16DCLevel in scan order.
    pub luma_dc: [i32; 16],
    /// Chroma DC levels per plane (raster order of the four blocks,
    /// which is the §7.4.5.3.2 chroma DC scan at 4:2:0).
    pub cdc: [[i32; 4]; 2],
    /// Chroma AC levels per plane and block, 15 levels in `[0..15]`.
    pub cac: [[[i32; 16]; 4]; 2],
}

impl MbCode {
    pub(crate) fn blank(qp: u8) -> Self {
        Self {
            info: MbInfo::blank(qp),
            luma: [[0; 16]; 16],
            luma_dc: [0; 16],
            cdc: [[0; 4]; 2],
            cac: [[[0; 16]; 4]; 2],
        }
    }
}

/// The four neighbouring macroblocks of §6.4.9 (single slice: a
/// neighbour is available when it exists and precedes the current
/// macroblock).
#[derive(Clone, Copy)]
pub(crate) struct Nb<'a> {
    pub left: Option<&'a MbInfo>,
    pub top: Option<&'a MbInfo>,
    pub topleft: Option<&'a MbInfo>,
    pub topright: Option<&'a MbInfo>,
}

impl<'a> Nb<'a> {
    pub(crate) fn at(grid: &'a [MbInfo], w_mbs: usize, mb_x: usize, mb_y: usize) -> Self {
        let i = mb_y * w_mbs + mb_x;
        Self {
            left: (mb_x > 0).then(|| &grid[i - 1]),
            top: (mb_y > 0).then(|| &grid[i - w_mbs]),
            topleft: (mb_x > 0 && mb_y > 0).then(|| &grid[i - w_mbs - 1]),
            topright: (mb_y > 0 && mb_x + 1 < w_mbs).then(|| &grid[i - w_mbs + 1]),
        }
    }

    /// The neighbours of macroblock `mb_x` from the macroblock row
    /// above (`None` in the first row; complete at least up to
    /// `mb_x + 1`) and the macroblocks of its own row coded so far.
    pub(crate) fn rows(above: Option<&'a [MbInfo]>, cur: &'a [MbInfo], mb_x: usize) -> Self {
        Self {
            left: (mb_x > 0).then(|| &cur[mb_x - 1]),
            top: above.map(|a| &a[mb_x]),
            topleft: above.filter(|_| mb_x > 0).map(|a| &a[mb_x - 1]),
            topright: above.filter(|a| mb_x + 1 < a.len()).map(|a| &a[mb_x + 1]),
        }
    }
}

/// Motion data in `list` of the 4x4 block at `(x, y)` relative to the
/// current macroblock (§6.4.12): `None` when the block is not
/// available; otherwise its reference index (-1 for intra or when it
/// does not use the list) and vector. `done` marks the blocks of the
/// current macroblock already assigned.
#[inline]
fn motion_at(
    nb: &Nb<'_>,
    cur: &MbInfo,
    done: u16,
    x: i32,
    y: i32,
    list: usize,
) -> Option<(i8, Mv)> {
    let pick =
        |m: &MbInfo, x: usize, y: usize| (m.refi[list][(y / 2) * 2 + x / 2], m.mv[list][y * 4 + x]);
    if y < 0 {
        if x < 0 {
            nb.topleft.map(|m| pick(m, 3, 3))
        } else if x < 4 {
            nb.top.map(|m| pick(m, x as usize, 3))
        } else {
            nb.topright.map(|m| pick(m, (x - 4) as usize, 3))
        }
    } else if x < 0 {
        nb.left.map(|m| pick(m, 3, y as usize))
    } else if x >= 4 {
        None
    } else if done & (1 << (y * 4 + x)) != 0 {
        Some(pick(cur, x as usize, y as usize))
    } else {
        None
    }
}

/// Directional shortcut of §8.4.1.3 for the two-partition shapes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MvpRule {
    Median,
    /// Upper 16x8 partition: neighbour B when it uses the reference.
    PreferB,
    /// Lower 16x8 / left 8x16 partition: neighbour A.
    PreferA,
    /// Right 8x16 partition: neighbour C.
    PreferC,
}

#[inline]
fn median3(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

/// §8.4.1.3 — the motion vector predictor in `list` of the partition
/// whose top-left 4x4 block is `(bx, by)` and which is `bw` blocks
/// wide, for reference index `refi`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_mv(
    nb: &Nb<'_>,
    cur: &MbInfo,
    done: u16,
    bx: usize,
    by: usize,
    bw: usize,
    rule: MvpRule,
    list: usize,
    refi: i8,
) -> Mv {
    let (x, y) = (bx as i32, by as i32);
    let a = motion_at(nb, cur, done, x - 1, y, list);
    let b = motion_at(nb, cur, done, x, y - 1, list);
    // §8.4.1.3.2 — C, replaced by D when C is not available.
    let c = motion_at(nb, cur, done, x + bw as i32, y - 1, list)
        .or_else(|| motion_at(nb, cur, done, x - 1, y - 1, list));
    let hit = |n: Option<(i8, Mv)>| n.filter(|n| n.0 == refi).map(|n| n.1);
    match rule {
        MvpRule::PreferB => {
            if let Some(mv) = hit(b) {
                return mv;
            }
        }
        MvpRule::PreferA => {
            if let Some(mv) = hit(a) {
                return mv;
            }
        }
        MvpRule::PreferC => {
            if let Some(mv) = hit(c) {
                return mv;
            }
        }
        MvpRule::Median => {}
    }
    // §8.4.1.3.1 — only A available: B and C take its place.
    let (b, c) = if b.is_none() && c.is_none() && a.is_some() {
        (a, a)
    } else {
        (b, c)
    };
    let val = |n: Option<(i8, Mv)>| n.unwrap_or((-1, (0, 0)));
    let (a, b, c) = (val(a), val(b), val(c));
    let matches = [a, b, c].iter().filter(|n| n.0 == refi).count();
    if matches == 1 {
        return [a, b, c].iter().find(|n| n.0 == refi).unwrap().1;
    }
    (median3(a.1.0, b.1.0, c.1.0), median3(a.1.1, b.1.1, c.1.1))
}

/// §8.4.1.1 — the motion vector of a P_Skip macroblock.
pub(crate) fn skip_mv(nb: &Nb<'_>) -> Mv {
    let (Some(l), Some(t)) = (nb.left, nb.top) else {
        return (0, 0);
    };
    if (l.refi[0][1] == 0 && l.mv[0][3] == (0, 0)) || (t.refi[0][2] == 0 && t.mv[0][12] == (0, 0)) {
        return (0, 0);
    }
    predict_mv(nb, &MbInfo::blank(0), 0, 0, 0, 4, MvpRule::Median, 0, 0)
}

/// Motion of a macroblock (or 8x8 sub-macroblock) predicted in
/// spatial direct mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Direct {
    /// Reference index per list (-1: the list is not used).
    pub refi: [i8; 2],
    /// Motion vector per list and 8x8 quadrant.
    pub mv: [[Mv; 4]; 2],
}

/// §8.4.1.2.2 — spatial direct prediction of the current macroblock
/// (`direct_8x8_inference_flag = 1`: one vector pair per 8x8
/// quadrant). `col_zero[q]` is the `colZeroFlag` of quadrant `q`: the
/// first list-1 picture is a short-term reference and its co-located
/// corner block refers to its reference index 0 with a vector within
/// ±1 quarter sample.
pub(crate) fn spatial_direct(nb: &Nb<'_>, col_zero: [bool; 4]) -> Direct {
    let blank = MbInfo::blank(0);
    // MinPositive(x, y) of eq. 8-185.
    let min_positive = |x: i8, y: i8| if x >= 0 && y >= 0 { x.min(y) } else { x.max(y) };
    let mut refi = [-1i8; 2];
    for (list, r) in refi.iter_mut().enumerate() {
        let idx = |n: Option<(i8, Mv)>| n.map_or(-1, |n| n.0);
        let a = idx(motion_at(nb, &blank, 0, -1, 0, list));
        let b = idx(motion_at(nb, &blank, 0, 0, -1, list));
        let c = idx(motion_at(nb, &blank, 0, 4, -1, list)
            .or_else(|| motion_at(nb, &blank, 0, -1, -1, list)));
        *r = min_positive(a, min_positive(b, c));
    }
    // directZeroPredictionFlag: neither list has a usable neighbour.
    let zero = refi[0] < 0 && refi[1] < 0;
    if zero {
        refi = [0, 0];
    }
    let mut mv = [[(0, 0); 4]; 2];
    for list in 0..2 {
        if zero || refi[list] < 0 {
            continue;
        }
        let mvp = predict_mv(nb, &blank, 0, 0, 0, 4, MvpRule::Median, list, refi[list]);
        for q in 0..4 {
            if !(refi[list] == 0 && col_zero[q]) {
                mv[list][q] = mvp;
            }
        }
    }
    Direct { refi, mv }
}

/// The partitions of an inter macroblock in coding order:
/// `(bx, by, bw, bh)` in 4x4 blocks plus the §8.4.1.3 rule.
pub(crate) fn partitions(part: Part) -> &'static [(usize, usize, usize, usize, MvpRule)] {
    match part {
        Part::P16x16 => &[(0, 0, 4, 4, MvpRule::Median)],
        Part::P16x8 => &[
            (0, 0, 4, 2, MvpRule::PreferB),
            (0, 2, 4, 2, MvpRule::PreferA),
        ],
        Part::P8x16 => &[
            (0, 0, 2, 4, MvpRule::PreferA),
            (2, 0, 2, 4, MvpRule::PreferC),
        ],
        Part::P8x8 => &[
            (0, 0, 2, 2, MvpRule::Median),
            (2, 0, 2, 2, MvpRule::Median),
            (0, 2, 2, 2, MvpRule::Median),
            (2, 2, 2, 2, MvpRule::Median),
        ],
    }
}

/// Bit mask of the raster 4x4 blocks inside a partition.
#[inline]
pub(crate) fn block_mask(bx: usize, by: usize, bw: usize, bh: usize) -> u16 {
    let mut m = 0u16;
    for y in by..by + bh {
        for x in bx..bx + bw {
            m |= 1 << (y * 4 + x);
        }
    }
    m
}

/// §9.2.1.1 — `nC` of the luma 4x4 block at `(bx, by)`.
#[inline]
pub(crate) fn nc_luma(nb: &Nb<'_>, cur: &MbInfo, bx: usize, by: usize) -> i32 {
    let a = if bx > 0 {
        Some(cur.nz[by * 4 + bx - 1])
    } else {
        nb.left.map(|m| m.nz[by * 4 + 3])
    };
    let b = if by > 0 {
        Some(cur.nz[(by - 1) * 4 + bx])
    } else {
        nb.top.map(|m| m.nz[12 + bx])
    };
    match (a, b) {
        (Some(a), Some(b)) => (i32::from(a) + i32::from(b) + 1) >> 1,
        (Some(a), None) => i32::from(a),
        (None, Some(b)) => i32::from(b),
        _ => 0,
    }
}

/// §9.2.1.1 — `nC` of the chroma AC block at `(cx, cy)` of plane
/// `plane`.
#[inline]
pub(crate) fn nc_chroma(nb: &Nb<'_>, cur: &MbInfo, plane: usize, cx: usize, cy: usize) -> i32 {
    let a = if cx > 0 {
        Some(cur.nzc[plane][cy * 2])
    } else {
        nb.left.map(|m| m.nzc[plane][cy * 2 + 1])
    };
    let b = if cy > 0 {
        Some(cur.nzc[plane][cx])
    } else {
        nb.top.map(|m| m.nzc[plane][2 + cx])
    };
    match (a, b) {
        (Some(a), Some(b)) => (i32::from(a) + i32::from(b) + 1) >> 1,
        (Some(a), None) => i32::from(a),
        (None, Some(b)) => i32::from(b),
        _ => 0,
    }
}

/// §8.3.1.1 — predIntra4x4PredMode of the block at `(bx, by)`.
#[inline]
pub(crate) fn predicted_i4_mode(nb: &Nb<'_>, cur: &MbInfo, bx: usize, by: usize) -> u8 {
    let a = if bx > 0 {
        Some(cur.i4[by * 4 + bx - 1])
    } else {
        nb.left.map(|m| m.i4[by * 4 + 3])
    };
    let b = if by > 0 {
        Some(cur.i4[(by - 1) * 4 + bx])
    } else {
        nb.top.map(|m| m.i4[12 + bx])
    };
    match (a, b) {
        (Some(a), Some(b)) => a.min(b),
        _ => 2,
    }
}

#[cfg(all(test, feature = "registry"))]
mod tests;
