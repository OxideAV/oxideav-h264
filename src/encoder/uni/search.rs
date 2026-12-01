//! Motion search and motion-compensated prediction against one
//! reference picture.
//!
//! Every candidate is ranked by `distortion + λ·bits(mvd)`, the
//! vector difference being taken against the §8.4.1.3 predictor of
//! the partition — the same quantity the writer will code.

use super::Mv;
use super::bits::se_len;
use super::resid::satd;
use crate::encoder::halfpel::HalfPel;

/// Padding of the interpolated reference planes, in samples.
pub(crate) const REF_PAD: usize = 40;

/// How far (in whole samples) a block may reach outside the picture.
const OUTSIDE: i32 = REF_PAD as i32 - 8;

/// A reference picture: interpolated luma planes and the chroma
/// planes.
pub(crate) struct RefPic<'a> {
    pub hp: &'a HalfPel,
    pub u: &'a [u8],
    pub v: &'a [u8],
    /// Luma size.
    pub w: usize,
    pub h: usize,
    /// Identity of the picture for §8.7.2.1 (two blocks "use
    /// different reference pictures").
    pub id: i32,
}

/// Bits of a coded vector difference.
#[inline]
pub(crate) fn mvd_bits(mv: Mv, mvp: Mv) -> u32 {
    se_len(i32::from(mv.0) - i32::from(mvp.0)) + se_len(i32::from(mv.1) - i32::from(mvp.1))
}

/// Result of a search.
#[derive(Clone, Copy)]
pub(crate) struct Found {
    pub mv: Mv,
    /// Distortion plus `λ·bits(mvd)`.
    pub cost: u32,
}

/// Distortion metric of the sub-sample refinement stages. The
/// reported cost is in the metric of the last stage.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubPel {
    /// SAD at half and quarter sample positions.
    Sad,
    /// SAD at half, SATD at quarter sample positions.
    SatdQuarter,
    /// SATD at both.
    Satd,
}

/// Search context of one source picture / reference pair.
pub(crate) struct Search<'a> {
    pub src: &'a [u8],
    pub stride: usize,
    pub refp: &'a RefPic<'a>,
    /// λ for absolute-difference distortions, in 1/16 units.
    pub lambda16: u32,
    /// Distortion metric of the sub-sample refinement.
    pub subpel: SubPel,
    /// Largest vector component magnitudes (quarter samples) the
    /// level allows (Table A-1 `MaxVmvR`, and the horizontal range of
    /// §A.3.1).
    pub mv_limit: (i32, i32),
    /// Visible luma size of the picture: the distortion of a block
    /// counts its visible samples only, so the search does not chase
    /// the padding.
    pub vis: (usize, usize),
}

impl Search<'_> {
    /// Whether a `w` x `h` block at `(x, y)` displaced by `mv` stays
    /// inside the padded reference.
    #[inline]
    pub(crate) fn valid(&self, x: usize, y: usize, w: usize, h: usize, mv: Mv) -> bool {
        let qx = 4 * x as i32 + i32::from(mv.0);
        let qy = 4 * y as i32 + i32::from(mv.1);
        i32::from(mv.0).abs() <= self.mv_limit.0
            && i32::from(mv.1).abs() <= self.mv_limit.1
            && qx >= -4 * OUTSIDE
            && qy >= -4 * OUTSIDE
            && qx <= 4 * (self.refp.w as i32 + OUTSIDE - w as i32)
            && qy <= 4 * (self.refp.h as i32 + OUTSIDE - h as i32)
    }

    /// Clamp `mv` so the block stays inside the padded reference.
    #[inline]
    fn clamp(&self, x: usize, y: usize, w: usize, h: usize, mv: Mv) -> Mv {
        let lo_x = (-4 * OUTSIDE - 4 * x as i32).max(-self.mv_limit.0);
        let hi_x =
            (4 * (self.refp.w as i32 + OUTSIDE - w as i32) - 4 * x as i32).min(self.mv_limit.0);
        let lo_y = (-4 * OUTSIDE - 4 * y as i32).max(-self.mv_limit.1);
        let hi_y =
            (4 * (self.refp.h as i32 + OUTSIDE - h as i32) - 4 * y as i32).min(self.mv_limit.1);
        (
            i32::from(mv.0).clamp(lo_x, hi_x) as i16,
            i32::from(mv.1).clamp(lo_y, hi_y) as i16,
        )
    }

    #[inline]
    fn sad(&self, x: usize, y: usize, w: usize, h: usize, mv: Mv) -> u32 {
        let w = w.min(self.vis.0.saturating_sub(x));
        let h = h.min(self.vis.1.saturating_sub(y));
        self.refp.hp.sad_rect(
            self.src,
            self.stride,
            x,
            y,
            4 * x as i32 + i32::from(mv.0),
            4 * y as i32 + i32::from(mv.1),
            w,
            h,
        )
    }

    /// SAD of the 16x16 block at `(x, y)` displaced by `mv` (valid).
    #[inline]
    pub(crate) fn sad_at(&self, x: usize, y: usize, mv: Mv) -> u32 {
        self.sad(x, y, 16, 16, mv)
    }

    #[inline]
    fn rate(&self, mv: Mv, mvp: Mv) -> u32 {
        (self.lambda16 * mvd_bits(mv, mvp)) >> 4
    }

    /// Search the `w` x `h` block at `(x, y)`. `cands` are start
    /// vectors (quarter samples) besides the predictor and zero.
    pub(crate) fn run(
        &self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        mvp: Mv,
        cands: &[Mv],
    ) -> Found {
        let whole = |mv: Mv| (((mv.0 + 2) >> 2) << 2, ((mv.1 + 2) >> 2) << 2);
        // Visible part of the block, and the same rounded up to whole
        // 4x4 blocks for the transformed metric.
        let vw = w.min(self.vis.0.saturating_sub(x));
        let vh = h.min(self.vis.1.saturating_sub(y));
        if vw == 0 || vh == 0 {
            // Nothing of the block is shown: the cheapest vector.
            let mv = if self.valid(x, y, w, h, mvp) {
                mvp
            } else {
                self.clamp(x, y, w, h, whole(mvp))
            };
            return Found {
                mv,
                cost: self.rate(mv, mvp),
            };
        }
        let (sw, sh) = (vw.next_multiple_of(4), vh.next_multiple_of(4));
        let mut best = self.clamp(x, y, w, h, whole(mvp));
        let mut best_cost = self.sad(x, y, w, h, best) + self.rate(best, mvp);
        let try_mv = |mv: Mv, best: &mut Mv, best_cost: &mut u32| {
            if mv == *best || !self.valid(x, y, w, h, mv) {
                return false;
            }
            let c = self.sad(x, y, w, h, mv) + self.rate(mv, mvp);
            if c < *best_cost {
                *best_cost = c;
                *best = mv;
                true
            } else {
                false
            }
        };
        try_mv((0, 0), &mut best, &mut best_cost);
        for &c in cands {
            let c = self.clamp(x, y, w, h, whole(c));
            try_mv(c, &mut best, &mut best_cost);
        }
        // Coarse stage: when the start point is poor (more than about
        // three grey levels per sample), probe the eight compass
        // points at 8, 4 and 2 samples around the running best.
        if best_cost > (3 * vw * vh) as u32 {
            for step in [8i16, 4, 2] {
                let centre = best;
                for (dx, dy) in [
                    (-1i16, 0i16),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, -1),
                    (-1, 1),
                    (1, 1),
                ] {
                    let mv = (centre.0 + 4 * step * dx, centre.1 + 4 * step * dy);
                    try_mv(mv, &mut best, &mut best_cost);
                }
            }
        }
        // Fine stage: steepest descent over the four whole-sample
        // neighbours.
        for _ in 0..16 {
            let centre = best;
            let mut moved = false;
            for (dx, dy) in [(-4i16, 0i16), (4, 0), (0, -4), (0, 4)] {
                moved |= try_mv((centre.0 + dx, centre.1 + dy), &mut best, &mut best_cost);
            }
            if !moved {
                break;
            }
        }
        // Sub-sample refinement: eight neighbours at half, then at
        // quarter sample distance, each stage under its own metric.
        let mut scratch = [0u8; 256];
        let metric = |mv: Mv, scratch: &mut [u8; 256], satd_on: bool| -> u32 {
            if satd_on {
                self.refp.hp.predict(
                    4 * x as i32 + i32::from(mv.0),
                    4 * y as i32 + i32::from(mv.1),
                    sw,
                    sh,
                    scratch,
                    16,
                );
                satd(
                    &self.src[y * self.stride + x..],
                    self.stride,
                    scratch,
                    16,
                    sw,
                    sh,
                )
            } else {
                self.sad(x, y, w, h, mv)
            }
        };
        let mut metric_is_satd = false;
        for (step, satd_on) in [
            (2i16, self.subpel == SubPel::Satd),
            (1, self.subpel != SubPel::Sad),
        ] {
            if satd_on != metric_is_satd {
                best_cost = metric(best, &mut scratch, satd_on) + self.rate(best, mvp);
                metric_is_satd = satd_on;
            }
            let centre = best;
            for (dx, dy) in [
                (-1i16, 0i16),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
                (1, 1),
            ] {
                let mv = (centre.0 + step * dx, centre.1 + step * dy);
                if !self.valid(x, y, w, h, mv) {
                    continue;
                }
                let c = metric(mv, &mut scratch, satd_on) + self.rate(mv, mvp);
                if c < best_cost {
                    best_cost = c;
                    best = mv;
                }
            }
        }
        // The start vectors themselves, at their exact sub-sample
        // positions: a neighbour's vector that predicts as well costs
        // fewer bits than a freshly refined one.
        {
            let satd_on = self.subpel != SubPel::Sad;
            let mut tried = [best; 12];
            let mut n = 1;
            for &mv in std::iter::once(&mvp).chain(cands) {
                if tried[..n].contains(&mv) || !self.valid(x, y, w, h, mv) {
                    continue;
                }
                tried[n] = mv;
                n += 1;
                let c = metric(mv, &mut scratch, satd_on) + self.rate(mv, mvp);
                if c < best_cost {
                    best_cost = c;
                    best = mv;
                }
            }
        }
        Found {
            mv: best,
            cost: best_cost,
        }
    }
}

/// §8.4.2.2.1 — luma prediction of the `w` x `h` block at `(x, y)`
/// into `out` (16-wide tile, written at the block's offset inside the
/// macroblock given by `ox`, `oy`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_luma(
    refp: &RefPic<'_>,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mv: Mv,
    out: &mut [u8; 256],
    ox: usize,
    oy: usize,
) {
    refp.hp.predict(
        4 * x as i32 + i32::from(mv.0),
        4 * y as i32 + i32::from(mv.1),
        w,
        h,
        &mut out[oy * 16 + ox..],
        16,
    );
}

/// §8.4.2.2.2 — chroma prediction (4:2:0) of the `w` x `h` chroma
/// block at chroma position `(x, y)` for luma vector `mv`, into the
/// 8-wide tile `out` at `(ox, oy)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_chroma(
    plane: &[u8],
    cw: usize,
    ch: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mv: Mv,
    out: &mut [u8; 64],
    ox: usize,
    oy: usize,
) {
    let (mx, my) = (i32::from(mv.0), i32::from(mv.1));
    let (xf, yf) = (mx & 7, my & 7);
    let (xi, yi) = (x as i32 + (mx >> 3), y as i32 + (my >> 3));
    let (w00, w01, w10, w11) = ((8 - xf) * (8 - yf), xf * (8 - yf), (8 - xf) * yf, xf * yf);
    let inside = xi >= 0 && yi >= 0 && xi as usize + w < cw && yi as usize + h < ch;
    if inside {
        let (xi, yi) = (xi as usize, yi as usize);
        for r in 0..h {
            let a = &plane[(yi + r) * cw + xi..][..w + 1];
            let b = &plane[(yi + r + 1) * cw + xi..][..w + 1];
            let o = &mut out[(oy + r) * 8 + ox..][..w];
            for c in 0..w {
                o[c] = ((w00 * i32::from(a[c])
                    + w01 * i32::from(a[c + 1])
                    + w10 * i32::from(b[c])
                    + w11 * i32::from(b[c + 1])
                    + 32)
                    >> 6) as u8;
            }
        }
    } else {
        let at = |xx: i32, yy: i32| {
            let xx = xx.clamp(0, cw as i32 - 1) as usize;
            let yy = yy.clamp(0, ch as i32 - 1) as usize;
            i32::from(plane[yy * cw + xx])
        };
        for r in 0..h {
            for c in 0..w {
                let (px, py) = (xi + c as i32, yi + r as i32);
                out[(oy + r) * 8 + ox + c] = ((w00 * at(px, py)
                    + w01 * at(px + 1, py)
                    + w10 * at(px, py + 1)
                    + w11 * at(px + 1, py + 1)
                    + 32)
                    >> 6) as u8;
            }
        }
    }
}
