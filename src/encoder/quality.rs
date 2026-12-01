//! Quality-targeted rate mode (`rc=crf`): no bit budget, a constant
//! quality target.
//!
//! **What is held constant.** The quality of a coded picture is
//! measured, not assumed: the structural similarity of its
//! reconstruction to the source, over the 8x8 luma blocks of the
//! visible picture, as `−10·log10(mean(1 − SSIM))` decibels
//! ([`picture_quality_db`]). Structural similarity charges an error by
//! how well the local contrast hides it, so the same quantiser lands
//! at very different values on different content — which is exactly
//! what a constant quantiser leaves uncorrected.
//!
//! **The scale.** `crf` names a target on that decibel scale through a
//! fixed line, [`target_db`]: the quality a picture of middling
//! complexity reaches when its quantiser is `crf + 5`. A stream of such
//! pictures is therefore coded near QP `crf + 5`; simpler pictures
//! (which a given quantiser leaves cleaner than the target) get a
//! coarser quantiser, harder ones a finer one, within
//! `±`[`MAX_EXCURSION`] of that centre.
//!
//! **The loop.** The controller keeps one number, the *level*: the QP
//! at which P pictures are coded. I pictures are coded finer than the
//! level by the session's I offset (2 for the first picture of a
//! stream, which may be all there is; then what the GOP before
//! measured; none in an all-intra stream) and B pictures two coarser
//! — a distortion in a picture others predict from is paid again in
//! each of them, one in a picture nothing predicts from is paid once.
//! After each I or P picture its measured quality corrects the level:
//!
//! * an I picture is the root of its GOP and is re-coded (at most
//!   twice) when the measurement says the level is off by more than
//!   half a QP — the two measurements also give the local slope of
//!   quality over QP, which converts every later error into a QP
//!   correction;
//! * a P picture moves the level by a fraction of its error, weighted
//!   by the share of its macroblocks that were actually coded (a
//!   skipped macroblock shows the quality of the picture it was copied
//!   from, not of this quantiser).

/// Centre of the scale: QP of a middling picture at `crf`.
pub(crate) const CENTRE_OFFSET: f64 = 5.0;

/// Largest distance of the level from `crf + CENTRE_OFFSET`.
pub(crate) const MAX_EXCURSION: f64 = 5.0;

/// Quality (dB) of the reference line at QP 23 and its slope per QP:
/// the mean of this encoder's measured curves over the round's natural
/// test clips (see the README).
const REFERENCE_DB_AT_23: f64 = 20.0;
const REFERENCE_DB_PER_QP: f64 = 0.7;

/// Bounds of the measured slope of quality over QP, dB per QP.
const SLOPE_RANGE: (f64, f64) = (0.25, 1.1);

/// The quality `crf` asks for, in decibels.
pub(crate) fn target_db(crf: f64) -> f64 {
    REFERENCE_DB_AT_23 - REFERENCE_DB_PER_QP * (crf + CENTRE_OFFSET - 23.0)
}

/// Structural similarity of one block from its moments.
#[inline]
fn block_ssim(n: f64, sa: f64, sb: f64, saa: f64, sbb: f64, sab: f64) -> f64 {
    // Stabilising constants for 8-bit samples: (0.01·255)², (0.03·255)².
    const C1: f64 = 6.5025;
    const C2: f64 = 58.5225;
    let (ma, mb) = (sa / n, sb / n);
    let va = saa / n - ma * ma;
    let vb = sbb / n - mb * mb;
    let cov = sab / n - ma * mb;
    ((2.0 * ma * mb + C1) * (2.0 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2))
}

/// Quality of a reconstruction against its source in decibels:
/// `−10·log10` of the mean over the visible picture's 8x8 luma blocks
/// (blocks at the right / bottom edge are as large as the picture
/// leaves them) of `1 − SSIM`. Capped at 60 dB.
pub(crate) fn picture_quality_db(
    src: &[u8],
    rec: &[u8],
    stride: usize,
    vis_w: usize,
    vis_h: usize,
) -> f64 {
    let (mut loss, mut blocks) = (0f64, 0u64);
    for y in (0..vis_h).step_by(8) {
        let bh = (vis_h - y).min(8);
        for x in (0..vis_w).step_by(8) {
            let bw = (vis_w - x).min(8);
            let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0u32, 0u32, 0u32, 0u32, 0u32);
            for r in 0..bh {
                let a = &src[(y + r) * stride + x..][..bw];
                let b = &rec[(y + r) * stride + x..][..bw];
                for (&p, &q) in a.iter().zip(b) {
                    let (p, q) = (u32::from(p), u32::from(q));
                    sa += p;
                    sb += q;
                    saa += p * p;
                    sbb += q * q;
                    sab += p * q;
                }
            }
            loss += 1.0
                - block_ssim(
                    (bw * bh) as f64,
                    f64::from(sa),
                    f64::from(sb),
                    f64::from(saa),
                    f64::from(sbb),
                    f64::from(sab),
                );
            blocks += 1;
        }
    }
    let mean = loss / blocks.max(1) as f64;
    (-10.0 * mean.max(1e-6).log10()).min(60.0)
}

/// State of the quality loop.
#[derive(Debug, Clone)]
pub(crate) struct QualityControl {
    target: f64,
    centre: f64,
    /// QP of P pictures (fractional; rounded per picture).
    level: f64,
    /// Measured quality change per QP, dB (positive).
    slope: f64,
}

impl QualityControl {
    pub(crate) fn new(crf: f64) -> Self {
        let centre = crf + CENTRE_OFFSET;
        Self {
            target: target_db(crf),
            centre,
            level: centre.clamp(0.0, 51.0),
            slope: REFERENCE_DB_PER_QP,
        }
    }

    /// QP of the next picture: the level plus `offset` (the I or B
    /// offset).
    pub(crate) fn qp(&self, offset: i32) -> i32 {
        (self.level.round() as i32 + offset).clamp(0, 51)
    }

    fn clamp_level(&self, level: f64) -> f64 {
        level
            .clamp(self.centre - MAX_EXCURSION, self.centre + MAX_EXCURSION)
            .clamp(0.0, 51.0)
    }

    /// Two measurements of one picture at different quantisers give
    /// the slope of quality over QP.
    pub(crate) fn observe_slope(&mut self, qp_a: i32, db_a: f64, qp_b: i32, db_b: f64) {
        if qp_a != qp_b {
            let s = (db_a - db_b) / f64::from(qp_b - qp_a);
            self.slope = s.clamp(SLOPE_RANGE.0, SLOPE_RANGE.1);
        }
    }

    /// An I picture coded at `level + offset` measured `db`: move the
    /// level to where a picture coded *at* the level would meet the
    /// target. Returns `true` when the rounded level changed, i.e. the
    /// picture is worth coding again.
    pub(crate) fn correct_from_intra(&mut self, offset: i32, db: f64) -> bool {
        // Quality at the level itself, `offset` QPs away.
        let at_level = db + f64::from(offset) * self.slope;
        let before = self.level.round();
        self.level = self.clamp_level(self.level + (at_level - self.target) / self.slope);
        self.level.round() != before
    }

    /// A P picture coded at the level measured `db`; `coded` is the
    /// share of its macroblocks that were not skipped.
    pub(crate) fn correct_from_inter(&mut self, db: f64, coded: f64) {
        let step = ((db - self.target) / self.slope).clamp(-2.0, 2.0);
        self.level = self.clamp_level(self.level + 0.5 * coded.clamp(0.0, 1.0) * step);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_pictures_are_capped_and_noise_lowers_quality() {
        let (w, h) = (24, 20);
        let src: Vec<u8> = (0..w * h).map(|i| ((i * 37) % 251) as u8).collect();
        assert_eq!(picture_quality_db(&src, &src, w, w, h), 60.0);
        let mut small = src.clone();
        let mut large = src.clone();
        for (i, (s, l)) in small.iter_mut().zip(large.iter_mut()).enumerate() {
            let d = if i % 2 == 0 { 1i16 } else { -1 };
            *s = (i16::from(*s) + d).clamp(0, 255) as u8;
            *l = (i16::from(*l) + 9 * d).clamp(0, 255) as u8;
        }
        let (qs, ql) = (
            picture_quality_db(&src, &small, w, w, h),
            picture_quality_db(&src, &large, w, w, h),
        );
        assert!(qs > ql && ql > 0.0, "{qs} {ql}");
        // Only the visible part is measured.
        let mut edge = src.clone();
        for r in 0..h {
            edge[r * w + w - 1] = 0;
        }
        assert_eq!(picture_quality_db(&src, &edge, w, w - 1, h), 60.0);
    }

    #[test]
    fn the_level_follows_the_measurement_within_its_range() {
        let mut c = QualityControl::new(18.0);
        assert_eq!(c.qp(0), 23);
        assert_eq!(c.qp(-4), 19);
        // On target: nothing moves.
        assert!(!c.correct_from_intra(0, target_db(18.0)));
        assert_eq!(c.qp(0), 23);
        // 2.8 dB above the target at 0.7 dB / QP: four QP coarser.
        assert!(c.correct_from_intra(0, target_db(18.0) + 2.8));
        assert_eq!(c.qp(0), 27);
        // Never further than the excursion.
        for _ in 0..10 {
            c.correct_from_intra(0, target_db(18.0) + 9.0);
        }
        assert_eq!(c.qp(0), 28);
        for _ in 0..10 {
            c.correct_from_intra(0, target_db(18.0) - 30.0);
        }
        assert_eq!(c.qp(0), 18);
        // A skipped picture says nothing.
        let before = c.qp(0);
        c.correct_from_inter(60.0, 0.0);
        assert_eq!(c.qp(0), before);
        // Slope from two codings of one picture.
        c.observe_slope(20, 25.0, 24, 22.0);
        assert!((c.slope - 0.75).abs() < 1e-9);
    }

    #[test]
    fn the_scale_is_one_qp_per_unit() {
        assert!((target_db(18.0) - 20.0).abs() < 1e-9);
        assert_eq!(QualityControl::new(10.0).qp(0), 15);
        assert_eq!(QualityControl::new(33.0).qp(0), 38);
        assert!(target_db(10.0) > target_db(33.0));
    }
}
