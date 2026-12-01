//! Adaptive quantisation: a quantiser offset per macroblock from the
//! local activity of the source.
//!
//! The model behind it: a structural-similarity measure charges an
//! error of mean square `D` in a block of variance `σ²` about
//! `D / (2σ² + C)` — the same error is hidden by texture and exposed
//! on a flat surface. Holding that charge equal over a picture asks
//! for `D ∝ σ² + C/2`, and since the quantisation error grows with the
//! square of the step, which doubles every six QP, for a quantiser
//! offset of `3·log2(σ² + C/2)` relative to the picture's mean. That
//! full equalisation moves far more bits than the measure's gain is
//! worth; `strength` scales it, 1.0 standing for one QP per doubling
//! of the variance (a third of the full amount).

/// `C / 2` of the model: half the stabilising constant of the
/// structural-similarity contrast term for 8-bit samples,
/// `(0.03 · 255)² / 2`.
const VARIANCE_FLOOR: f64 = 29.26;

/// Largest offset magnitude.
const MAX_OFFSET: f64 = 10.0;

/// Sum and sum of squares of the `w` x `h` block at `p`.
#[inline]
fn moments(p: &[u8], stride: usize, w: usize, h: usize) -> (u32, u32) {
    let (mut s, mut ss) = (0u32, 0u32);
    for r in 0..h {
        for &v in &p[r * stride..][..w] {
            s += u32::from(v);
            ss += u32::from(v) * u32::from(v);
        }
    }
    (s, ss)
}

/// Activity of every macroblock: the mean over its visible 8x8 luma
/// blocks of `log2(variance + C/2)`.
pub(crate) fn activity(src_y: &[u8], w: usize, h: usize, vis_w: usize, vis_h: usize) -> Vec<f32> {
    let (w_mbs, h_mbs) = (w / 16, h / 16);
    let mut out = Vec::with_capacity(w_mbs * h_mbs);
    for mb_y in 0..h_mbs {
        for mb_x in 0..w_mbs {
            let (mut sum, mut n) = (0f64, 0u32);
            for b in 0..4 {
                let (x, y) = (mb_x * 16 + (b % 2) * 8, mb_y * 16 + (b / 2) * 8);
                if x >= vis_w || y >= vis_h {
                    continue;
                }
                let (bw, bh) = ((vis_w - x).min(8), (vis_h - y).min(8));
                let (s, ss) = moments(&src_y[y * w + x..], w, bw, bh);
                let count = (bw * bh) as f64;
                let var = (f64::from(ss) - f64::from(s) * f64::from(s) / count) / count;
                sum += (var.max(0.0) + VARIANCE_FLOOR).log2();
                n += 1;
            }
            out.push((sum / f64::from(n.max(1))) as f32);
        }
    }
    out
}

/// Quantiser offsets (QP units) for a picture from its macroblock
/// activities. The offsets are centred so that the activity-weighted
/// mean is zero: busy macroblocks, which hold most of the bits, weigh
/// more, which keeps the size of the picture near what the plain
/// quantiser gives.
pub(crate) fn offsets(activity: &[f32], strength: f32) -> Vec<i8> {
    if strength <= 0.0 || activity.is_empty() {
        return vec![0; activity.len()];
    }
    // Weight: the standard deviation the activity stands for.
    let weight = |a: f32| f64::from(a * CENTRE_WEIGHT_EXP).exp2();
    let (mut num, mut den) = (0f64, 0f64);
    for &a in activity {
        let w = weight(a);
        num += w * f64::from(a);
        den += w;
    }
    let centre = num / den;
    activity
        .iter()
        .map(|&a| {
            (f64::from(strength) * (f64::from(a) - centre))
                .round()
                .clamp(-MAX_OFFSET, MAX_OFFSET) as i8
        })
        .collect()
}

/// Exponent of the centring weight over the activity (`0.5`: the
/// standard deviation; `0`: the plain mean).
const CENTRE_WEIGHT_EXP: f32 = 0.5;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_blocks_get_finer_and_textured_blocks_coarser_steps() {
        // Left macroblock flat, right macroblock a checkerboard.
        let (w, h) = (32, 16);
        let mut y = vec![100u8; w * h];
        for r in 0..h {
            for c in 16..32 {
                y[r * w + c] = if (r + c) % 2 == 0 { 60 } else { 180 };
            }
        }
        let a = activity(&y, w, h, w, h);
        assert!(a[0] < a[1]);
        let o = offsets(&a, 1.0);
        assert!(o[0] < 0 && o[1] >= 0, "{o:?}");
        assert_eq!(offsets(&a, 0.0), vec![0, 0]);
        // A uniform picture has nothing to redistribute.
        let flat = activity(&vec![7u8; w * h], w, h, w, h);
        assert_eq!(offsets(&flat, 2.0), vec![0, 0]);
    }

    #[test]
    fn padding_does_not_count() {
        // 16x16 coded, 8x8 visible: only the first block is measured.
        let mut y = vec![0u8; 256];
        for r in 0..8 {
            for c in 0..8 {
                y[r * 16 + c] = ((r * 8 + c) * 3) as u8;
            }
        }
        let a = activity(&y, 16, 16, 8, 8);
        // With the flat padding counted, three of four blocks are
        // flat and the mean drops.
        let full = activity(&y, 16, 16, 16, 16);
        assert!(a[0] > full[0]);
    }
}
