//! Forward transform, quantisation with rate-aware level decisions,
//! and the decoder-exact reconstruction (§8.5).

use super::ZIGZAG;
use super::bits::residual_len;
use crate::encoder::transform::{
    ZIGZAG_8X8_FWD, forward_core_8x8, forward_mf_8x8, norm_adjust_8x8_class,
};
use crate::transform::{
    inverse_hadamard_chroma_dc_420, inverse_hadamard_luma_dc_16x16, inverse_transform_4x4,
    inverse_transform_4x4_dc_preserved, inverse_transform_8x8,
};
use std::sync::OnceLock;

/// Flat_4x4_16 (§7.4.2.1.1.1 fall-back rule set A/B without lists).
const FLAT: [i32; 16] = [16; 16];

/// Largest level magnitude the writers emit: keeps `level_prefix` at
/// 15 or below (§9.2.2.1), which every profile allows.
const MAX_LEVEL: i32 = 2000;

/// Forward quantiser multipliers per `qP % 6` for the three position
/// classes of the 4x4 core transform — `2^15 / (norm · Qstep)`, the
/// reciprocal of the §8.5.9 `normAdjust4x4` scaling: both row/column
/// indices even, both odd, mixed.
const MF: [[i32; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// Quantiser step size squared, per `qP % 6`, in units of 1/4096
/// (Qstep = 0.625, 0.6875, 0.8125, 0.875, 1, 1.125 times `2^(qP/6)`).
const QSTEP2_Q12: [u64; 6] = [1600, 1936, 2704, 3136, 4096, 5184];

/// Everything the residual coder needs for one QP.
#[derive(Clone)]
pub(crate) struct Quant {
    pub qp: i32,
    mf: [i32; 16],
    qbits: u32,
    /// Lagrange multiplier for sums of squared sample errors.
    pub lambda: f32,
    /// Lagrange multiplier for sums of absolute (transformed) errors.
    pub lambda_abs: f32,
    /// λ in the level-decision domain: squared error in units of
    /// (step / 256)², per bit.
    rd_per_bit: i64,
    /// Qstep² in 1/4096 units.
    pub qstep2_q12: u64,
}

/// Rounding offsets of the starting quantiser, in 1/256 of a step.
/// Close to round-to-nearest for intra residuals — an intra picture
/// is the root of every prediction chain that follows, so its
/// distortion is paid again in each picture that inherits it — and a
/// third of a step for inter residuals. The rate-aware pass in
/// [`Quant::block`] then removes the levels that do not pay for
/// themselves. Both values are the BD-rate optimum of a sweep
/// (0.10..0.50) over the `rd_compare` clip set.
const ROUND_INTRA: i64 = 118;
const ROUND_INTER: i64 = 85;

/// Scale of the Lagrange multiplier relative to Qstep².
///
/// For a uniform quantiser of step Δ at high resolution the distortion
/// is Δ²/12 and one bit less per sample doubles Δ, so
/// `dD/dR = −(ln 2 / 6)·Δ²` ≈ 0.1155·Δ². Coded pictures are far from
/// the high-resolution regime, and a distortion left in a reference
/// picture is inherited by the pictures predicted from it, which
/// argues for a smaller multiplier; the factor below is the BD-rate
/// optimum of a sweep (0.07..0.35) over the `rd_compare` clip set.
pub(crate) const LAMBDA_OVER_QSTEP2: f32 = 0.10;

impl Quant {
    pub(crate) fn new(qp: i32) -> Self {
        let m = (qp % 6) as usize;
        let mut mf = [0i32; 16];
        for (k, v) in mf.iter_mut().enumerate() {
            let (i, j) = (k / 4, k % 4);
            *v = MF[m][match (i & 1, j & 1) {
                (0, 0) => 0,
                (1, 1) => 1,
                _ => 2,
            }];
        }
        let qstep2_q12 = QSTEP2_Q12[m] << (2 * (qp / 6) as u32);
        let qstep2 = qstep2_q12 as f32 / 4096.0;
        let lambda = LAMBDA_OVER_QSTEP2 * qstep2;
        Self {
            qp,
            mf,
            qbits: 15 + (qp / 6) as u32,
            lambda,
            lambda_abs: lambda.sqrt(),
            rd_per_bit: (LAMBDA_OVER_QSTEP2 * 65536.0) as i64,
            qstep2_q12,
        }
    }

    /// Convert a level-domain cost (see [`BlockQuant`]) to squared
    /// sample error.
    #[inline]
    pub(crate) fn cost_to_ssd(&self, cost: i64) -> f32 {
        cost as f32 * (self.qstep2_q12 as f32 / (4096.0 * 65536.0))
    }
}

/// §8.5.12 forward counterpart: `W = Cf · X · Cfᵀ` on a raster block.
#[inline]
pub(crate) fn fdct4(x: &[i32; 16]) -> [i32; 16] {
    let mut t = [0i32; 16];
    for r in 0..4 {
        let (a, b, c, d) = (x[r * 4], x[r * 4 + 1], x[r * 4 + 2], x[r * 4 + 3]);
        let (s0, s1, d0, d1) = (a + d, b + c, a - d, b - c);
        t[r * 4] = s0 + s1;
        t[r * 4 + 1] = 2 * d0 + d1;
        t[r * 4 + 2] = s0 - s1;
        t[r * 4 + 3] = d0 - 2 * d1;
    }
    let mut w = [0i32; 16];
    for c in 0..4 {
        let (a, b, cc, d) = (t[c], t[4 + c], t[8 + c], t[12 + c]);
        let (s0, s1, d0, d1) = (a + d, b + cc, a - d, b - cc);
        w[c] = s0 + s1;
        w[4 + c] = 2 * d0 + d1;
        w[8 + c] = s0 - s1;
        w[12 + c] = d0 - 2 * d1;
    }
    w
}

/// Residual `src − pred` of the 4x4 block at `(x, y)` of two
/// `stride`-wide tiles, transformed.
#[inline]
pub(crate) fn fdct4_diff(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
) -> [i32; 16] {
    let mut d = [0i32; 16];
    for r in 0..4 {
        let s = &src[r * src_stride..][..4];
        let p = &pred[r * pred_stride..][..4];
        for c in 0..4 {
            d[r * 4 + c] = i32::from(s[c]) - i32::from(p[c]);
        }
    }
    fdct4(&d)
}

/// 4x4 Hadamard transform (unnormalised), used for the Intra_16x16 DC
/// block (§8.5.10) and for SATD.
#[inline]
pub(crate) fn hadamard4(x: &[i32; 16]) -> [i32; 16] {
    let mut t = [0i32; 16];
    for r in 0..4 {
        let (a, b, c, d) = (x[r * 4], x[r * 4 + 1], x[r * 4 + 2], x[r * 4 + 3]);
        let (s0, s1, d0, d1) = (a + d, b + c, a - d, b - c);
        t[r * 4] = s0 + s1;
        t[r * 4 + 1] = d0 + d1;
        t[r * 4 + 2] = s0 - s1;
        t[r * 4 + 3] = d0 - d1;
    }
    let mut w = [0i32; 16];
    for c in 0..4 {
        let (a, b, cc, d) = (t[c], t[4 + c], t[8 + c], t[12 + c]);
        let (s0, s1, d0, d1) = (a + d, b + cc, a - d, b - cc);
        w[c] = s0 + s1;
        w[4 + c] = d0 + d1;
        w[8 + c] = s0 - s1;
        w[12 + c] = d0 - d1;
    }
    w
}

/// Sum of absolute Hadamard-transformed differences of a `w` x `h`
/// block (multiples of 4, `w` at most 16), halved to the SAD scale.
///
/// Four rows at a time, the row width fixed at compile time for the
/// three widths that occur, so that the differences and both
/// butterfly passes run on whole rows.
pub(crate) fn satd(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    debug_assert!(w <= 16 && w.is_multiple_of(4) && h.is_multiple_of(4));
    let mut sum = 0u32;
    for by in (0..h).step_by(4) {
        let s = &src[by * src_stride..];
        let p = &pred[by * pred_stride..];
        sum += match w {
            16 => satd_rows::<16>(s, src_stride, p, pred_stride),
            8 => satd_rows::<8>(s, src_stride, p, pred_stride),
            4 => satd_rows::<4>(s, src_stride, p, pred_stride),
            _ => satd_rows::<12>(s, src_stride, p, pred_stride),
        };
    }
    sum.div_ceil(2)
}

/// Un-halved SATD of the `W` x 4 strip at the start of two planes.
#[inline(always)]
fn satd_rows<const W: usize>(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
) -> u32 {
    // Differences.
    let mut d = [[0i16; W]; 4];
    for (r, row) in d.iter_mut().enumerate() {
        let s: &[u8; W] = src[r * src_stride..].first_chunk().expect("row in plane");
        let p: &[u8; W] = pred[r * pred_stride..].first_chunk().expect("row in plane");
        for c in 0..W {
            row[c] = i16::from(s[c]) - i16::from(p[c]);
        }
    }
    // Vertical butterflies, column-wise over whole rows.
    let mut v = [[0i16; W]; 4];
    for c in 0..W {
        let (a, b, cc, e) = (d[0][c], d[1][c], d[2][c], d[3][c]);
        let (s0, s1, d0, d1) = (a + e, b + cc, a - e, b - cc);
        v[0][c] = s0 + s1;
        v[1][c] = d0 + d1;
        v[2][c] = s0 - s1;
        v[3][c] = d0 - d1;
    }
    // Horizontal butterflies inside each group of four columns.
    let mut sum = 0u32;
    for row in &v {
        let mut acc = 0u16;
        for g in row.as_chunks::<4>().0 {
            let (s0, s1, d0, d1) = (g[0] + g[3], g[1] + g[2], g[0] - g[3], g[1] - g[2]);
            acc += (s0 + s1).unsigned_abs()
                + (d0 + d1).unsigned_abs()
                + (s0 - s1).unsigned_abs()
                + (d0 - d1).unsigned_abs();
        }
        sum += u32::from(acc);
    }
    sum
}

/// SATD of one 4x4 block against a 4-wide prediction tile.
#[inline]
pub(crate) fn satd4(src: &[u8], src_stride: usize, pred: &[u8; 16]) -> u32 {
    let mut d = [0i32; 16];
    for r in 0..4 {
        let s = &src[r * src_stride..][..4];
        for c in 0..4 {
            d[r * 4 + c] = i32::from(s[c]) - i32::from(pred[r * 4 + c]);
        }
    }
    hadamard4(&d)
        .iter()
        .map(|v| v.unsigned_abs())
        .sum::<u32>()
        .div_ceil(2)
}

/// Sum of squared differences of a `w` x `h` block.
pub(crate) fn ssd(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0u32;
    for r in 0..h {
        let x = &a[r * a_stride..][..w];
        let y = &b[r * b_stride..][..w];
        sum += x
            .iter()
            .zip(y)
            .map(|(&p, &q)| {
                let d = i32::from(p) - i32::from(q);
                (d * d) as u32
            })
            .sum::<u32>();
    }
    sum
}

/// Sum of absolute differences of a `w` x `h` block.
pub(crate) fn sad(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0u32;
    for r in 0..h {
        let x = &a[r * a_stride..][..w];
        let y = &b[r * b_stride..][..w];
        sum += x
            .iter()
            .zip(y)
            .map(|(&p, &q)| u32::from(p.abs_diff(q)))
            .sum::<u32>();
    }
    sum
}

/// One quantised 4x4 block.
pub(crate) struct BlockQuant {
    /// Levels in scan order; for an AC-only block (`first == 1`) scan
    /// position 1 is at index 0.
    pub levels: [i32; 16],
    /// Number of non-zero levels.
    pub nz: u8,
    /// Level-domain squared error if every coefficient were zero, in
    /// units of (step / 256)².
    pub err_zero: i64,
    /// Level-domain squared error of `levels`.
    pub err: i64,
    /// §9.2 length of the block at the given `nC`.
    pub bits: u32,
}

impl Quant {
    /// Quantise the coefficients `w` (raster) of one 4x4 block from
    /// scan position `first` on.
    ///
    /// The starting point is a dead-zone quantiser ([`ROUND_INTRA`] /
    /// [`ROUND_INTER`]). With `rd`, each level of
    /// magnitude one is then dropped — highest frequency first — when
    /// that lowers `error² + λ·bits`, and the whole block is dropped
    /// when an all-zero block costs less. `nc` is the §9.2.1.1
    /// context used for the lengths.
    pub(crate) fn block(
        &self,
        w: &[i32; 16],
        intra: bool,
        first: usize,
        nc: i32,
        rd: bool,
    ) -> BlockQuant {
        let n = 16 - first;
        let f: i64 = ((1i64 << self.qbits) * if intra { ROUND_INTRA } else { ROUND_INTER }) >> 8;
        let sh = self.qbits - 8;
        let mut out = BlockQuant {
            levels: [0; 16],
            nz: 0,
            err_zero: 0,
            err: 0,
            bits: 0,
        };
        // Scaled magnitudes (units of step / 256) per scan position.
        let mut mag = [0i64; 16];
        for k in 0..n {
            let r = ZIGZAG[k + first];
            let a = i64::from(w[r].unsigned_abs()) * i64::from(self.mf[r]);
            let m = a >> sh;
            mag[k] = m;
            out.err_zero += m * m;
            let level = ((a + f) >> self.qbits).min(i64::from(MAX_LEVEL));
            if level != 0 {
                out.nz += 1;
                out.levels[k] = if w[r] < 0 {
                    -level as i32
                } else {
                    level as i32
                };
                let e = m - (level << 8);
                out.err += e * e;
            } else {
                out.err += m * m;
            }
        }
        if out.nz == 0 {
            out.bits = residual_len(nc, &out.levels[..n]);
            return out;
        }
        out.bits = residual_len(nc, &out.levels[..n]);
        if !rd {
            return out;
        }
        for k in (0..n).rev() {
            if out.levels[k].abs() != 1 {
                continue;
            }
            let keep = out.levels[k];
            out.levels[k] = 0;
            let bits = residual_len(nc, &out.levels[..n]);
            // Error change of dropping the level: m² − (m − 256)².
            let de = 512 * mag[k] - 65536;
            if de + self.rd_per_bit * (i64::from(bits) - i64::from(out.bits)) < 0 {
                out.bits = bits;
                out.err += de;
                out.nz -= 1;
            } else {
                out.levels[k] = keep;
            }
        }
        out
    }

    /// Rate-distortion cost of a block decision in the level domain.
    #[inline]
    pub(crate) fn cost(&self, err: i64, bits: u32) -> i64 {
        err + self.rd_per_bit * i64::from(bits)
    }

    /// Quantise the Intra_16x16 DC block: `had` is the unnormalised
    /// 4x4 Hadamard transform of the sixteen block DCs (raster).
    /// Returns the levels in raster order.
    pub(crate) fn luma_dc(&self, had: &[i32; 16]) -> [i32; 16] {
        let qb = self.qbits + 2;
        let f = (1i64 << qb) / 3;
        let mut z = [0i32; 16];
        for k in 0..16 {
            let level = ((i64::from(had[k].unsigned_abs()) * i64::from(self.mf[0]) + f) >> qb)
                .min(i64::from(MAX_LEVEL)) as i32;
            z[k] = if had[k] < 0 { -level } else { level };
        }
        z
    }

    /// Quantise the 2x2 chroma DC block (`had`: unnormalised 2x2
    /// Hadamard transform of the four block DCs).
    pub(crate) fn chroma_dc(&self, had: &[i32; 4], intra: bool) -> [i32; 4] {
        let qb = self.qbits + 1;
        let f = if intra {
            (1i64 << qb) / 3
        } else {
            (1i64 << qb) / 6
        };
        let mut z = [0i32; 4];
        for k in 0..4 {
            let level = ((i64::from(had[k].unsigned_abs()) * i64::from(self.mf[0]) + f) >> qb)
                .min(i64::from(MAX_LEVEL)) as i32;
            z[k] = if had[k] < 0 { -level } else { level };
        }
        z
    }
}

/// Raster coefficient block from scan-order levels starting at scan
/// position `first`.
#[inline]
pub(crate) fn unscan(levels: &[i32; 16], first: usize) -> [i32; 16] {
    let mut c = [0i32; 16];
    for k in 0..16 - first {
        c[ZIGZAG[k + first]] = levels[k];
    }
    c
}

/// §8.5.12 — residual of a 4x4 block with all sixteen levels.
#[inline]
pub(crate) fn idct4(levels_raster: &[i32; 16], qp: i32) -> [i32; 16] {
    inverse_transform_4x4(levels_raster, qp, &FLAT, 8).expect("qp in range")
}

/// §8.5.12 — residual of a 4x4 block whose DC (`c[0]`) is already
/// scaled (Intra_16x16 and chroma blocks).
#[inline]
pub(crate) fn idct4_dc(coeffs_raster: &[i32; 16], qp: i32) -> [i32; 16] {
    inverse_transform_4x4_dc_preserved(coeffs_raster, qp, &FLAT, 8).expect("qp in range")
}

/// §8.5.10 — scaled DCs (raster over the sixteen blocks) from the
/// Intra16x16DCLevel matrix (raster).
#[inline]
pub(crate) fn luma_dc_inverse(levels_raster: &[i32; 16], qp: i32) -> [i32; 16] {
    inverse_hadamard_luma_dc_16x16(levels_raster, qp, &FLAT, 8).expect("qp in range")
}

/// §8.5.11.1 / §8.5.11.2 — scaled chroma DCs from the 2x2 level
/// matrix.
#[inline]
pub(crate) fn chroma_dc_inverse(levels: &[i32; 4], qp_c: i32) -> [i32; 4] {
    inverse_hadamard_chroma_dc_420(levels, qp_c, &FLAT, 8).expect("qp in range")
}

/// Add a residual block to a prediction and clip (eq. 8-339..8-341).
#[inline]
pub(crate) fn add4(
    pred: &[u8],
    pred_stride: usize,
    res: &[i32; 16],
    out: &mut [u8],
    stride: usize,
) {
    for r in 0..4 {
        for c in 0..4 {
            out[r * stride + c] =
                (i32::from(pred[r * pred_stride + c]) + res[r * 4 + c]).clamp(0, 255) as u8;
        }
    }
}

/// Flat_8x8_16.
const FLAT8: [i32; 64] = [16; 64];

/// Forward quantiser multipliers of the 8x8 transform per `qP % 6`
/// and raster position (the reciprocal of the §8.5.9
/// `normAdjust8x8` scaling, see `encoder::transform`).
fn mf8() -> &'static [[i32; 64]; 6] {
    static TABLE: OnceLock<[[i32; 64]; 6]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0i32; 64]; 6];
        for (m, row) in t.iter_mut().enumerate() {
            for (k, v) in row.iter_mut().enumerate() {
                *v = forward_mf_8x8(m, norm_adjust_8x8_class(k / 8, k % 8)) as i32;
            }
        }
        t
    })
}

/// Residual `src − pred` of an 8x8 block, transformed (§8.5.13
/// forward counterpart).
#[inline]
pub(crate) fn fdct8_diff(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
) -> [i32; 64] {
    let mut d = [0i32; 64];
    for r in 0..8 {
        let s = &src[r * src_stride..][..8];
        let p = &pred[r * pred_stride..][..8];
        for c in 0..8 {
            d[r * 8 + c] = i32::from(s[c]) - i32::from(p[c]);
        }
    }
    forward_core_8x8(&d)
}

/// One quantised 8x8 block, as the four 4x4 blocks CAVLC codes it in
/// (§7.3.5.3.2: block `i` holds scan positions `4·k + i`).
pub(crate) struct Block8Quant {
    pub levels: [[i32; 16]; 4],
    /// Non-zero levels per 4x4 block.
    pub nz: [u8; 4],
    /// Level-domain squared error with every coefficient zero.
    pub err_zero: i64,
    /// Level-domain squared error of `levels`.
    pub err: i64,
    /// §9.2 length of the four blocks (set by [`Quant::finish8`]).
    pub bits: u32,
    /// Scaled magnitudes per scan position (units of step / 256).
    mag: [i64; 64],
}

impl Quant {
    /// Dead-zone quantisation of the 8x8 coefficients `w` (raster).
    pub(crate) fn start8(&self, w: &[i32; 64], intra: bool) -> Block8Quant {
        let mf = &mf8()[(self.qp % 6) as usize];
        let qb = 22 + (self.qp / 6) as u32;
        let f: i64 = ((1i64 << qb) * if intra { ROUND_INTRA } else { ROUND_INTER }) >> 8;
        let mut out = Block8Quant {
            levels: [[0; 16]; 4],
            nz: [0; 4],
            err_zero: 0,
            err: 0,
            bits: 0,
            mag: [0; 64],
        };
        for k in 0..64 {
            let r = ZIGZAG_8X8_FWD[k];
            let a = i64::from(w[r].unsigned_abs()) * i64::from(mf[r]);
            let m = a >> (qb - 8);
            out.mag[k] = m;
            out.err_zero += m * m;
            let level = ((a + f) >> qb).min(i64::from(MAX_LEVEL));
            if level != 0 {
                out.nz[k % 4] += 1;
                out.levels[k % 4][k / 4] = if w[r] < 0 {
                    -level as i32
                } else {
                    level as i32
                };
                let e = m - (level << 8);
                out.err += e * e;
            } else {
                out.err += m * m;
            }
        }
        out
    }

    /// Rate-aware pass over a block from [`Self::start8`]: with `rd`,
    /// levels of magnitude one are dropped, highest frequency first,
    /// where that lowers `error² + λ·bits`. `nc` are the §9.2.1.1
    /// contexts of the four 4x4 blocks.
    pub(crate) fn finish8(&self, b: &mut Block8Quant, nc: [i32; 4], rd: bool) {
        let mut bits = [0u32; 4];
        for i in 0..4 {
            bits[i] = residual_len(nc[i], &b.levels[i]);
        }
        if rd {
            for k in (0..64).rev() {
                let (i, j) = (k % 4, k / 4);
                if b.levels[i][j].abs() != 1 {
                    continue;
                }
                let keep = b.levels[i][j];
                b.levels[i][j] = 0;
                let nb = residual_len(nc[i], &b.levels[i]);
                let de = 512 * b.mag[k] - 65536;
                if de + self.rd_per_bit * (i64::from(nb) - i64::from(bits[i])) < 0 {
                    bits[i] = nb;
                    b.err += de;
                    b.nz[i] -= 1;
                } else {
                    b.levels[i][j] = keep;
                }
            }
        }
        b.bits = bits.iter().sum();
    }
}

/// §8.5.13 — residual of an 8x8 block from its four interleaved level
/// blocks.
pub(crate) fn idct8(levels: &[[i32; 16]; 4], qp: i32) -> [i32; 64] {
    let mut c = [0i32; 64];
    for k in 0..64 {
        c[ZIGZAG_8X8_FWD[k]] = levels[k % 4][k / 4];
    }
    inverse_transform_8x8(&c, qp, &FLAT8, 8).expect("qp in range")
}

/// Add an 8x8 residual to a prediction and clip.
#[inline]
pub(crate) fn add8(
    pred: &[u8],
    pred_stride: usize,
    res: &[i32; 64],
    out: &mut [u8],
    stride: usize,
) {
    for r in 0..8 {
        for c in 0..8 {
            out[r * stride + c] =
                (i32::from(pred[r * pred_stride + c]) + res[r * 8 + c]).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The row-batched SATD equals the per-block definition.
    #[test]
    fn satd_equals_blockwise_hadamard() {
        let mut seed = 7u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as u8
        };
        let a: Vec<u8> = (0..32 * 32).map(|_| rnd()).collect();
        let b: Vec<u8> = (0..32 * 32).map(|_| rnd()).collect();
        for (w, h) in [(16, 16), (16, 8), (8, 16), (8, 8), (4, 4), (8, 4), (4, 8)] {
            let mut want = 0u32;
            for by in (0..h).step_by(4) {
                for bx in (0..w).step_by(4) {
                    let mut d = [0i32; 16];
                    for r in 0..4 {
                        for c in 0..4 {
                            d[r * 4 + c] = i32::from(a[(by + r) * 32 + bx + c + 3])
                                - i32::from(b[(by + r) * 20 + bx + c + 1]);
                        }
                    }
                    want += hadamard4(&d).iter().map(|v| v.unsigned_abs()).sum::<u32>();
                }
            }
            assert_eq!(
                satd(&a[3..], 32, &b[1..], 20, w, h),
                want.div_ceil(2),
                "{w}x{h}"
            );
        }
    }

    /// The 8x8 path: forward transform, quantiser and §8.5.13 inverse
    /// reproduce a residual to within the quantiser step, and the
    /// rate-aware pass only ever removes levels.
    #[test]
    fn quantiser_8x8_round_trip_error_is_bounded_by_the_step() {
        let mut seed = 5u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as i32
        };
        for qp in [0, 7, 18, 26, 33, 44, 51] {
            let q = Quant::new(qp);
            for _ in 0..100 {
                let (mut src, mut pred) = ([0u8; 64], [0u8; 64]);
                for k in 0..64 {
                    pred[k] = (rnd() % 100 + 70) as u8;
                    src[k] = (i32::from(pred[k]) + rnd() % 120 - 60).clamp(0, 255) as u8;
                }
                let w = fdct8_diff(&src, 8, &pred, 8);
                let mut b = q.start8(&w, true);
                let before = b.nz;
                q.finish8(&mut b, [0; 4], false);
                let r = idct8(&b.levels, qp);
                let sse: i64 = (0..64)
                    .map(|k| i64::from(i32::from(src[k]) - i32::from(pred[k]) - r[k]).pow(2))
                    .sum();
                let step2 = q.qstep2_q12 as f64 / 4096.0;
                assert!(
                    (sse as f64) <= 64.0 * (step2 / 3.0 + 1.0) * 1.5,
                    "qp {qp}: sse {sse}"
                );
                q.finish8(&mut b, [0; 4], true);
                assert!((0..4).all(|i| b.nz[i] <= before[i]));
                assert!(b.err_zero >= 0 && b.err >= 0);
            }
        }
    }

    /// Forward transform + quantiser + §8.5.12 inverse reproduce a
    /// residual to within the quantiser step.
    #[test]
    fn quantiser_round_trip_error_is_bounded_by_the_step() {
        let mut seed = 99u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as i32
        };
        for qp in [0, 7, 18, 26, 33, 44, 51] {
            let q = Quant::new(qp);
            for _ in 0..200 {
                let mut x = [0i32; 16];
                for v in &mut x {
                    *v = rnd() % 160 - 80;
                }
                let w = fdct4(&x);
                let b = q.block(&w, true, 0, 0, false);
                let r = idct4(&unscan(&b.levels, 0), qp);
                let sse: i64 = x.iter().zip(&r).map(|(a, b)| i64::from(a - b).pow(2)).sum();
                let step2 = q.qstep2_q12 as f64 / 4096.0;
                // Per-sample error variance of a uniform quantiser is
                // at most step² / 3 with the 1/3 offset; allow slack
                // for the integer transform's rounding.
                assert!(
                    (sse as f64) <= 16.0 * (step2 / 3.0 + 1.0) * 1.5,
                    "qp {qp}: sse {sse}"
                );
            }
        }
    }
}
