//! One mode-decision core for the I and P pictures of the 8-bit 4:2:0
//! frame encoder, with two entropy back-ends.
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

/// Slice-level facts the macroblock syntax depends on.
#[derive(Clone, Copy)]
pub(crate) struct Syntax {
    /// P slice (Table 7-13 `mb_type` numbering, skip signalling).
    pub is_p: bool,
    /// Active reference pictures (`num_ref_idx_l0_active_minus1 + 1`).
    pub nrefs: usize,
    /// ChromaArrayType 0: no chroma syntax elements.
    pub mono: bool,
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
    /// P_Skip.
    Skip,
    /// P_L0_16x16, P_L0_L0_16x8, P_L0_L0_8x16 or P_8x8.
    Inter,
    /// Intra_16x16.
    I16,
    /// I_NxN with the 4x4 transform (Intra_4x4).
    I4,
}

/// Macroblock partitioning of an inter macroblock (Table 7-13).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Part {
    P16x16,
    P16x8,
    P8x16,
    /// Four P_L0_8x8 sub-macroblocks.
    P8x8,
}

/// What later macroblocks (and the writers) need to know about a coded
/// macroblock. 4x4-block arrays are indexed in raster order
/// (`x + 4 * y`), 8x8 arrays as `x8 + 2 * y8`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MbInfo {
    pub class: Class,
    pub part: Part,
    /// Motion vector of every 4x4 block.
    pub mv: [Mv; 16],
    /// Coded vector difference of the partition covering each block.
    pub mvd: [Mv; 16],
    /// Reference index per 8x8 block (-1: intra).
    pub refi: [i8; 4],
    /// §9.2.1 `TotalCoeff` of every luma 4x4 block (for Intra_16x16:
    /// of its AC block); 0 for blocks that are not coded.
    pub nz: [u8; 16],
    /// `TotalCoeff` of the chroma AC blocks, per plane.
    pub nzc: [[u8; 4]; 2],
    /// Coded DC blocks: bit 0 Intra16x16DCLevel, bit 1 Cb DC, bit 2 Cr DC.
    pub dc_cbf: u8,
    /// Intra4x4PredMode per block; 2 (DC) for every other class
    /// (§8.3.1.1).
    pub i4: [u8; 16],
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
            mv: [(0, 0); 16],
            mvd: [(0, 0); 16],
            refi: [0; 4],
            nz: [0; 16],
            nzc: [[0; 4]; 2],
            dc_cbf: 0,
            i4: [2; 16],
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
        matches!(self.class, Class::I16 | Class::I4)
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
}

/// Motion data of the 4x4 block at `(x, y)` relative to the current
/// macroblock (§6.4.12): `None` when the block is not available;
/// otherwise its reference index (-1 for intra) and vector. `done`
/// marks the blocks of the current macroblock already assigned.
#[inline]
fn motion_at(nb: &Nb<'_>, cur: &MbInfo, done: u16, x: i32, y: i32) -> Option<(i8, Mv)> {
    let pick = |m: &MbInfo, x: usize, y: usize| (m.refi[(y / 2) * 2 + x / 2], m.mv[y * 4 + x]);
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

/// §8.4.1.3 — the motion vector predictor of the partition whose
/// top-left 4x4 block is `(bx, by)` and which is `bw` blocks wide,
/// for reference index `refi`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_mv(
    nb: &Nb<'_>,
    cur: &MbInfo,
    done: u16,
    bx: usize,
    by: usize,
    bw: usize,
    rule: MvpRule,
    refi: i8,
) -> Mv {
    let (x, y) = (bx as i32, by as i32);
    let a = motion_at(nb, cur, done, x - 1, y);
    let b = motion_at(nb, cur, done, x, y - 1);
    // §8.4.1.3.2 — C, replaced by D when C is not available.
    let c = motion_at(nb, cur, done, x + bw as i32, y - 1)
        .or_else(|| motion_at(nb, cur, done, x - 1, y - 1));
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
    if (l.refi[1] == 0 && l.mv[3] == (0, 0)) || (t.refi[2] == 0 && t.mv[12] == (0, 0)) {
        return (0, 0);
    }
    predict_mv(nb, &MbInfo::blank(0), 0, 0, 0, 4, MvpRule::Median, 0)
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

#[cfg(test)]
mod tests;
