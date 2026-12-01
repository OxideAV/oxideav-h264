//! Per-macroblock analysis: candidate generation, residual coding and
//! the Lagrangian choice between candidates.
//!
//! The cost of a candidate is `SSD(source, reconstruction) + λ·bits`
//! over luma and both chroma planes, `bits` being the §9.2 length of
//! the candidate's complete macroblock layer. Cheaper estimates
//! (SAD / SATD plus `λ·header bits`) only prune what gets a full
//! trial.

use super::bits::{Counter, ue_len};
use super::cavlc::write_mb;
use super::intra::{Edge4, Edge8, EdgeN};
use super::resid::{
    Quant, add4, add8, chroma_dc_inverse, fdct4_diff, fdct8_diff, hadamard4, idct4, idct4_dc,
    idct8, luma_dc_inverse, satd, satd4, ssd, unscan,
};
use super::search::{Found, RefPic, Search, SubPel, mvd_bits, predict_chroma, predict_luma};
use super::{
    BLK_X, BLK_Y, Class, DIR_BI, DIR_DIRECT, DIR_L0, DIR_L1, Direct, Kind, MbCode, MbInfo, Mv,
    MvpRule, Nb, Part, Syntax, ZIGZAG, b_mb_type, block_mask, nc_chroma, nc_luma, partitions,
    predict_mv, predicted_i4_mode, skip_mv, spatial_direct,
};

/// Picture-level state of the analysis.
pub(crate) struct Pic<'a> {
    pub src_y: &'a [u8],
    pub src_u: &'a [u8],
    pub src_v: &'a [u8],
    /// Luma width / height (multiples of 16).
    pub w: usize,
    pub h: usize,
    pub w_mbs: usize,
    /// Visible luma size (§7.4.2.1.1 cropping): what lies beyond is
    /// padding the decoder never outputs.
    pub vis_w: usize,
    pub vis_h: usize,
    /// Unfiltered reconstruction of the macroblock row being analysed
    /// (16 luma lines), preceded — except in the first row of the
    /// picture — by 16 lines of which the last holds the bottom line
    /// of the row above. Macroblocks address it with [`At::ry`].
    pub rec_y: Vec<u8>,
    pub rec_u: Vec<u8>,
    pub rec_v: Vec<u8>,
    pub kind: Kind,
    /// RefPicList0 (empty for I pictures).
    pub refs: &'a [RefPic<'a>],
    /// RefPicList1 (B pictures: one picture).
    pub refs1: &'a [RefPic<'a>],
    /// B pictures: `colZeroFlag` (§8.4.1.2.2) of every 8x8 quadrant,
    /// four per macroblock.
    pub col_zero: &'a [bool],
    /// B pictures: display distances from the list-0 picture to this
    /// one and from this one to the list-1 picture.
    pub dist: (i32, i32),
    /// Source luma of the picture `refs[0]` was coded from (may be
    /// empty).
    pub prev_src_y: &'a [u8],
    /// Motion vectors of the reference picture's macroblock
    /// partitions (four per macroblock), as start points.
    pub temporal: &'a [Mv],
    /// 0: fastest, 1: default, 2: thorough.
    pub effort: u8,
    /// PPS `transform_8x8_mode_flag`: the 8x8 transform and Intra_8x8
    /// are candidates.
    pub t8: bool,
    pub mv_limit: (i32, i32),
    /// 4:0:0: there are no chroma planes.
    pub mono: bool,
}

/// One fully coded candidate.
struct Trial {
    mb: MbCode,
    y: [u8; 256],
    u: [u8; 64],
    v: [u8; 64],
    j: f32,
}

impl Trial {
    fn new(qp: u8) -> Self {
        Self {
            mb: MbCode::blank(qp),
            y: [0; 256],
            u: [0; 64],
            v: [0; 64],
            j: f32::INFINITY,
        }
    }
}

/// Outcome of the inter analysis of a P macroblock.
struct InterResult {
    best: Option<Trial>,
    /// The macroblock is a P_Skip taken without further analysis.
    early: bool,
    /// Search-stage cost of the best inter shape (SAD scale).
    estimate: u32,
}

/// Position of a macroblock and its neighbourhood.
struct At<'a> {
    mb_x: usize,
    mb_y: usize,
    /// Macroblock row inside the reconstruction strip: 1 when there
    /// is a row above, else 0.
    ry: usize,
    nb: Nb<'a>,
}

impl Pic<'_> {
    #[inline]
    fn cw(&self) -> usize {
        self.w / 2
    }

    /// Visible luma columns and rows of the macroblock (1..=16).
    #[inline]
    fn vis(&self, at: &At<'_>) -> (usize, usize) {
        (
            (self.vis_w - at.mb_x * 16).min(16),
            (self.vis_h - at.mb_y * 16).min(16),
        )
    }

    /// The source luma of the macroblock as a 16-wide tile. A decoder
    /// never shows the samples outside the visible area, so what the
    /// source holds there is free: they are set to the prediction plus
    /// the residual of the nearest visible sample ([`extend_residual`]).
    #[inline]
    fn luma_tile(&self, at: &At<'_>, pred: &[u8; 256]) -> [u8; 256] {
        let src = self.src_luma(at);
        let (vw, vh) = self.vis(at);
        let mut t = *pred;
        for r in 0..vh {
            t[r * 16..r * 16 + vw].copy_from_slice(&src[r * self.w..][..vw]);
        }
        extend_residual(&mut t, pred, 16, vw, vh);
        t
    }

    /// [`Self::luma_tile`] for a chroma plane (8-wide tile).
    #[inline]
    fn chroma_tile(&self, at: &At<'_>, plane: usize, pred: &[u8; 64]) -> [u8; 64] {
        let src = self.src_chroma(at, plane);
        let (vw, vh) = self.vis(at);
        let (vw, vh) = (vw.div_ceil(2), vh.div_ceil(2));
        let cw = self.cw();
        let mut t = *pred;
        for r in 0..vh {
            t[r * 8..r * 8 + vw].copy_from_slice(&src[r * cw..][..vw]);
        }
        extend_residual(&mut t, pred, 8, vw, vh);
        t
    }

    /// SSD of a macroblock reconstruction against the source over the
    /// visible samples.
    fn mb_ssd(&self, at: &At<'_>, y: &[u8; 256], u: &[u8; 64], v: &[u8; 64]) -> u32 {
        let (vw, vh) = self.vis(at);
        let mut d = ssd(self.src_luma(at), self.w, y, 16, vw, vh);
        if !self.mono {
            let cw = self.cw();
            let (cvw, cvh) = (vw.div_ceil(2), vh.div_ceil(2));
            d += ssd(self.src_chroma(at, 0), cw, u, 8, cvw, cvh)
                + ssd(self.src_chroma(at, 1), cw, v, 8, cvw, cvh);
        }
        d
    }

    #[inline]
    fn src_luma(&self, at: &At<'_>) -> &[u8] {
        &self.src_y[at.mb_y * 16 * self.w + at.mb_x * 16..]
    }

    #[inline]
    fn src_chroma(&self, at: &At<'_>, plane: usize) -> &[u8] {
        let p = if plane == 0 { self.src_u } else { self.src_v };
        &p[at.mb_y * 8 * self.cw() + at.mb_x * 8..]
    }

    /// Code the luma residual of an inter macroblock against `pred`.
    fn code_inter_luma(
        &self,
        at: &At<'_>,
        q: &Quant,
        mb: &mut MbCode,
        pred: &[u8; 256],
        rec: &mut [u8; 256],
    ) {
        let src = self.luma_tile(at, pred);
        let rd = self.effort >= 1;
        mb.info.t8 = false;
        mb.info.cbp_luma = 0;
        mb.info.nz = [0; 16];
        for b8 in 0..4 {
            let (mut err_zero, mut err, mut bits) = (0i64, 0i64, 0u32);
            let mut any = false;
            for blk in b8 * 4..b8 * 4 + 4 {
                let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
                let w = fdct4_diff(&src[by * 64 + bx * 4..], 16, &pred[by * 64 + bx * 4..], 16);
                let nc = nc_luma(&at.nb, &mb.info, bx, by);
                let bq = q.block(&w, false, 0, nc, rd);
                mb.luma[blk] = bq.levels;
                mb.info.nz[by * 4 + bx] = bq.nz;
                err_zero += bq.err_zero;
                err += bq.err;
                bits += bq.bits;
                any |= bq.nz != 0;
            }
            // Leaving the whole 8x8 uncoded saves its four blocks'
            // bits (the coded_block_pattern change is not counted).
            if any && rd && q.cost(err_zero, 0) <= q.cost(err, bits) {
                any = false;
            }
            if any {
                mb.info.cbp_luma |= 1 << b8;
            } else {
                for blk in b8 * 4..b8 * 4 + 4 {
                    mb.luma[blk] = [0; 16];
                    mb.info.nz[BLK_Y[blk] * 4 + BLK_X[blk]] = 0;
                }
            }
        }
        *rec = *pred;
        for blk in 0..16 {
            let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
            if mb.info.nz[by * 4 + bx] != 0 {
                let res = idct4(&unscan(&mb.luma[blk], 0), q.qp);
                let o = by * 64 + bx * 4;
                add4(&pred[o..], 16, &res, &mut rec[o..], 16);
            }
        }
    }

    /// [`Self::code_inter_luma`] with the 8x8 transform.
    fn code_inter_luma8(
        &self,
        at: &At<'_>,
        q: &Quant,
        mb: &mut MbCode,
        pred: &[u8; 256],
        rec: &mut [u8; 256],
    ) {
        let src = self.luma_tile(at, pred);
        let rd = self.effort >= 1;
        mb.info.cbp_luma = 0;
        mb.info.nz = [0; 16];
        mb.luma = [[0; 16]; 16];
        *rec = *pred;
        for b8 in 0..4 {
            let o = (b8 / 2) * 128 + (b8 % 2) * 8;
            let w = fdct8_diff(&src[o..], 16, &pred[o..], 16);
            let mut bq = q.start8(&w, false);
            if self.code_block8(at, q, mb, b8, &mut bq, rd, true) {
                let res = idct8(&bq.levels, q.qp);
                add8(&pred[o..], 16, &res, &mut rec[o..], 16);
            }
        }
        // §7.3.5 — without luma residual the flag is not coded and
        // inferred 0.
        mb.info.t8 = mb.info.cbp_luma != 0;
    }

    /// Finish the quantisation of the 8x8 luma block `b8` and enter
    /// it into `mb`. Returns whether the block is coded; with
    /// `may_drop`, a block whose levels do not pay for themselves is
    /// left out of coded_block_pattern.
    #[allow(clippy::too_many_arguments)]
    fn code_block8(
        &self,
        at: &At<'_>,
        q: &Quant,
        mb: &mut MbCode,
        b8: usize,
        bq: &mut super::resid::Block8Quant,
        rd: bool,
        may_drop: bool,
    ) -> bool {
        // §9.2.1.1 contexts of the four 4x4 blocks, from the counts
        // of the starting quantiser for the blocks inside this 8x8.
        let mut nc = [0i32; 4];
        for i in 0..4 {
            let (bx, by) = (BLK_X[b8 * 4 + i], BLK_Y[b8 * 4 + i]);
            mb.info.nz[by * 4 + bx] = bq.nz[i];
        }
        for (i, n) in nc.iter_mut().enumerate() {
            *n = nc_luma(&at.nb, &mb.info, BLK_X[b8 * 4 + i], BLK_Y[b8 * 4 + i]);
        }
        q.finish8(bq, nc, rd);
        let mut any = bq.nz.iter().any(|&n| n != 0);
        if any && may_drop && rd && q.cost(bq.err_zero, 0) <= q.cost(bq.err, bq.bits) {
            any = false;
        }
        for i in 0..4 {
            let (bx, by) = (BLK_X[b8 * 4 + i], BLK_Y[b8 * 4 + i]);
            if any {
                mb.luma[b8 * 4 + i] = bq.levels[i];
                mb.info.nz[by * 4 + bx] = bq.nz[i];
            } else {
                mb.luma[b8 * 4 + i] = [0; 16];
                mb.info.nz[by * 4 + bx] = 0;
            }
        }
        if any {
            mb.info.cbp_luma |= 1 << b8;
        }
        any
    }

    /// Code the luma of an Intra_8x8 macroblock; like
    /// [`Self::code_i4`] the reconstruction is written into the
    /// picture as it goes.
    fn code_i8(&mut self, at: &At<'_>, q: &Quant, mb: &mut MbCode, rec: &mut [u8; 256]) {
        let rd = self.effort >= 1;
        let w = self.w;
        mb.info.class = Class::I8;
        mb.info.t8 = true;
        mb.info.i4 = [2; 16];
        mb.info.clear_motion();
        mb.info.nz = [0; 16];
        mb.info.dc_cbf &= !1;
        mb.info.cbp_luma = 0;
        mb.luma = [[0; 16]; 16];
        let origin = at.ry * 16 * w + at.mb_x * 16;
        let (vw, vh) = self.vis(at);
        for b8 in 0..4 {
            let (bx, by) = (b8 % 2, b8 / 2);
            let o = origin + by * 8 * w + bx * 8;
            // The same block in the source picture.
            let so = (at.mb_y * 16 + by * 8) * w + at.mb_x * 16 + bx * 8;
            let (bvw, bvh) = (
                vw.saturating_sub(bx * 8).min(8),
                vh.saturating_sub(by * 8).min(8),
            );
            let hidden = bvw == 0 || bvh == 0;
            let e = Edge8::gather(&self.rec_y, w, self.w_mbs, at.mb_x, at.ry, bx, by);
            let predicted = predicted_i4_mode(&at.nb, &mb.info, bx * 2, by * 2);
            let mut best = (u32::MAX, 2u8, [0u8; 64]);
            let mut pred = [0u8; 64];
            for mode in 0..9u8 {
                if !e.allows(mode) {
                    continue;
                }
                e.predict(mode, &mut pred);
                let mode_bits = if mode == predicted { 1.0 } else { 4.0 };
                let dist = if hidden {
                    0
                } else {
                    satd(
                        &self.src_y[so..],
                        w,
                        &pred,
                        8,
                        bvw.next_multiple_of(4),
                        bvh.next_multiple_of(4),
                    )
                };
                let c = dist + (q.lambda_abs * mode_bits) as u32;
                if c < best.0 {
                    best = (c, mode, pred);
                }
            }
            let (_, mode, pred) = best;
            for k in 0..4 {
                mb.info.i4[(by * 2 + k / 2) * 4 + bx * 2 + k % 2] = mode;
            }
            let mut sb = pred;
            for r in 0..bvh {
                sb[r * 8..r * 8 + bvw].copy_from_slice(&self.src_y[so + r * w..][..bvw]);
            }
            if !hidden {
                extend_residual(&mut sb, &pred, 8, bvw, bvh);
            }
            let coef = fdct8_diff(&sb, 8, &pred, 8);
            let mut bq = q.start8(&coef, true);
            if self.code_block8(at, q, mb, b8, &mut bq, rd, false) {
                let res = idct8(&bq.levels, q.qp);
                add8(&pred, 8, &res, &mut self.rec_y[o..], w);
            } else {
                for r in 0..8 {
                    self.rec_y[o + r * w..][..8].copy_from_slice(&pred[r * 8..][..8]);
                }
            }
        }
        for r in 0..16 {
            rec[r * 16..][..16].copy_from_slice(&self.rec_y[origin + r * w..][..16]);
        }
    }

    /// Code both chroma planes against their predictions.
    #[allow(clippy::too_many_arguments)]
    fn code_chroma(
        &self,
        at: &At<'_>,
        qc: &Quant,
        mb: &mut MbCode,
        pred: [&[u8; 64]; 2],
        intra: bool,
        rec: [&mut [u8; 64]; 2],
    ) {
        let rd = self.effort >= 1;
        mb.info.nzc = [[0; 4]; 2];
        mb.info.dc_cbf &= 1;
        mb.info.cbp_chroma = 0;
        if self.mono {
            return;
        }
        let (mut err_zero, mut err, mut bits) = (0i64, 0i64, 0u32);
        let mut any_ac = false;
        let mut any_dc = false;
        for plane in 0..2 {
            let src = self.chroma_tile(at, plane, pred[plane]);
            let mut dc = [0i32; 4];
            for blk in 0..4 {
                let (cx, cy) = (blk % 2, blk / 2);
                let w = fdct4_diff(
                    &src[cy * 32 + cx * 4..],
                    8,
                    &pred[plane][cy * 32 + cx * 4..],
                    8,
                );
                dc[blk] = w[0];
                let nc = nc_chroma(&at.nb, &mb.info, plane, cx, cy);
                let bq = qc.block(&w, intra, 1, nc, rd);
                mb.cac[plane][blk] = bq.levels;
                mb.info.nzc[plane][blk] = bq.nz;
                err_zero += bq.err_zero;
                err += bq.err;
                bits += bq.bits;
                any_ac |= bq.nz != 0;
            }
            let had = [
                dc[0] + dc[1] + dc[2] + dc[3],
                dc[0] - dc[1] + dc[2] - dc[3],
                dc[0] + dc[1] - dc[2] - dc[3],
                dc[0] - dc[1] - dc[2] + dc[3],
            ];
            mb.cdc[plane] = qc.chroma_dc(&had, intra);
            if mb.cdc[plane].iter().any(|&v| v != 0) {
                any_dc = true;
                mb.info.dc_cbf |= 2 << plane;
            }
        }
        // The chroma AC blocks are coded all or none
        // (coded_block_pattern chroma 2 against 1 / 0).
        if any_ac && rd && qc.cost(err_zero, 0) <= qc.cost(err, bits) {
            any_ac = false;
        }
        if !any_ac {
            mb.cac = [[[0; 16]; 4]; 2];
            mb.info.nzc = [[0; 4]; 2];
        }
        mb.info.cbp_chroma = if any_ac {
            2
        } else if any_dc {
            1
        } else {
            0
        };
        let [rec_u, rec_v] = rec;
        for (plane, rec) in [rec_u, rec_v].into_iter().enumerate() {
            *rec = *pred[plane];
            if mb.info.cbp_chroma == 0 {
                continue;
            }
            let dcs = chroma_dc_inverse(&mb.cdc[plane], qc.qp);
            for blk in 0..4 {
                let mut c = unscan(&mb.cac[plane][blk], 1);
                c[0] = dcs[blk];
                if c.iter().all(|&v| v == 0) {
                    continue;
                }
                let res = idct4_dc(&c, qc.qp);
                let o = (blk / 2) * 32 + (blk % 2) * 4;
                add4(&pred[plane][o..], 8, &res, &mut rec[o..], 8);
            }
        }
    }

    /// Choose `intra_chroma_pred_mode` and return it with both
    /// predictions.
    fn intra_chroma(&self, at: &At<'_>, q: &Quant) -> (u8, [u8; 64], [u8; 64]) {
        if self.mono {
            return (0, [0; 64], [0; 64]);
        }
        let cw = self.cw();
        let eu = EdgeN::<8>::gather(&self.rec_u, cw, at.mb_x, at.ry);
        let ev = EdgeN::<8>::gather(&self.rec_v, cw, at.mb_x, at.ry);
        let mut best = (u32::MAX, 0u8, [0u8; 64], [0u8; 64]);
        for mode in 0..4u8 {
            if !eu.allows(mode) {
                continue;
            }
            let (mut pu, mut pv) = ([0u8; 64], [0u8; 64]);
            eu.predict(mode, &mut pu);
            ev.predict(mode, &mut pv);
            let c = satd(self.src_chroma(at, 0), cw, &pu, 8, 8, 8)
                + satd(self.src_chroma(at, 1), cw, &pv, 8, 8, 8)
                + (q.lambda_abs * ue_len(u32::from(mode)) as f32) as u32;
            if c < best.0 {
                best = (c, mode, pu, pv);
            }
        }
        (best.1, best.2, best.3)
    }

    /// SATD-ranked Intra_16x16 modes, best first, with their cost.
    fn rank_i16(&self, at: &At<'_>) -> ([(u32, u8); 4], usize) {
        let e = EdgeN::<16>::gather(&self.rec_y, self.w, at.mb_x, at.ry);
        let src = self.src_luma(at);
        let mut ranked = [(u32::MAX, 0u8); 4];
        let mut n = 0;
        let mut pred = [0u8; 256];
        for mode in 0..4u8 {
            if !e.allows(mode) {
                continue;
            }
            e.predict(mode, &mut pred);
            ranked[n] = (satd(src, self.w, &pred, 16, 16, 16), mode);
            n += 1;
        }
        ranked[..n].sort_unstable();
        (ranked, n)
    }

    /// Code the luma of an Intra_16x16 macroblock with `mode`.
    fn code_i16(&self, at: &At<'_>, q: &Quant, mb: &mut MbCode, mode: u8, rec: &mut [u8; 256]) {
        let rd = self.effort >= 1;
        let e = EdgeN::<16>::gather(&self.rec_y, self.w, at.mb_x, at.ry);
        let mut pred = [0u8; 256];
        e.predict(mode, &mut pred);
        let src = self.luma_tile(at, &pred);
        mb.info.class = Class::I16;
        mb.info.t8 = false;
        mb.info.i16_mode = mode;
        mb.info.i4 = [2; 16];
        mb.info.clear_motion();
        mb.info.nz = [0; 16];
        let mut dcm = [0i32; 16];
        let (mut err_zero, mut err, mut bits) = (0i64, 0i64, 0u32);
        let mut any = false;
        for blk in 0..16 {
            let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
            let w = fdct4_diff(&src[by * 64 + bx * 4..], 16, &pred[by * 64 + bx * 4..], 16);
            dcm[by * 4 + bx] = w[0];
            let nc = nc_luma(&at.nb, &mb.info, bx, by);
            let bq = q.block(&w, true, 1, nc, rd);
            mb.luma[blk] = bq.levels;
            mb.info.nz[by * 4 + bx] = bq.nz;
            err_zero += bq.err_zero;
            err += bq.err;
            bits += bq.bits;
            any |= bq.nz != 0;
        }
        // Intra16x16ACLevel is coded for all sixteen blocks or none.
        if any && rd && q.cost(err_zero, 0) <= q.cost(err, bits) {
            any = false;
        }
        if !any {
            mb.luma = [[0; 16]; 16];
            mb.info.nz = [0; 16];
        }
        mb.info.cbp_luma = if any { 15 } else { 0 };
        let dc_levels = q.luma_dc(&hadamard4(&dcm));
        for k in 0..16 {
            mb.luma_dc[k] = dc_levels[ZIGZAG[k]];
        }
        mb.info.dc_cbf = (mb.info.dc_cbf & !1) | u8::from(dc_levels.iter().any(|&v| v != 0));
        let dcs = luma_dc_inverse(&dc_levels, q.qp);
        *rec = pred;
        for blk in 0..16 {
            let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
            let mut c = unscan(&mb.luma[blk], 1);
            c[0] = dcs[by * 4 + bx];
            if c.iter().all(|&v| v == 0) {
                continue;
            }
            let res = idct4_dc(&c, q.qp);
            let o = by * 64 + bx * 4;
            add4(&pred[o..], 16, &res, &mut rec[o..], 16);
        }
    }

    /// Code the luma of an Intra_4x4 macroblock. The reconstruction is
    /// written into the picture as it goes (later blocks predict from
    /// earlier ones) and returned in `rec`.
    fn code_i4(&mut self, at: &At<'_>, q: &Quant, mb: &mut MbCode, rec: &mut [u8; 256]) {
        let rd = self.effort >= 1;
        let w = self.w;
        mb.info.class = Class::I4;
        mb.info.t8 = false;
        mb.info.i4 = [2; 16];
        mb.info.clear_motion();
        mb.info.nz = [0; 16];
        mb.info.dc_cbf &= !1;
        mb.info.cbp_luma = 0;
        let origin = at.ry * 16 * w + at.mb_x * 16;
        let (vw, vh) = self.vis(at);
        for blk in 0..16 {
            let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
            let o = origin + by * 4 * w + bx * 4;
            // The same block in the source picture.
            let so = (at.mb_y * 16 + by * 4) * w + at.mb_x * 16 + bx * 4;
            // Visible columns / rows of the block.
            let (bvw, bvh) = (
                vw.saturating_sub(bx * 4).min(4),
                vh.saturating_sub(by * 4).min(4),
            );
            let hidden = bvw == 0 || bvh == 0;
            let e = Edge4::gather(&self.rec_y, w, self.w_mbs, at.mb_x, at.ry, bx, by);
            let predicted = predicted_i4_mode(&at.nb, &mb.info, bx, by);
            let mut best = (u32::MAX, 2u8, [0u8; 16]);
            let mut pred = [0u8; 16];
            for mode in 0..9u8 {
                if !e.allows(mode) {
                    continue;
                }
                e.predict(mode, &mut pred);
                let mode_bits = if mode == predicted { 1.0 } else { 4.0 };
                // A block nobody sees takes the cheapest mode.
                let dist = if hidden {
                    0
                } else {
                    satd4(&self.src_y[so..], w, &pred)
                };
                let c = dist + (q.lambda_abs * mode_bits) as u32;
                if c < best.0 {
                    best = (c, mode, pred);
                }
            }
            let (_, mode, pred) = best;
            mb.info.i4[by * 4 + bx] = mode;
            let mut sb = pred;
            for r in 0..bvh {
                sb[r * 4..r * 4 + bvw].copy_from_slice(&self.src_y[so + r * w..][..bvw]);
            }
            if !hidden {
                extend_residual(&mut sb, &pred, 4, bvw, bvh);
            }
            let coef = fdct4_diff(&sb, 4, &pred, 4);
            let nc = nc_luma(&at.nb, &mb.info, bx, by);
            let bq = q.block(&coef, true, 0, nc, rd);
            mb.luma[blk] = bq.levels;
            mb.info.nz[by * 4 + bx] = bq.nz;
            if bq.nz != 0 {
                mb.info.cbp_luma |= 1 << (blk / 4);
                let res = idct4(&unscan(&bq.levels, 0), q.qp);
                add4(&pred, 4, &res, &mut self.rec_y[o..], w);
            } else {
                for r in 0..4 {
                    self.rec_y[o + r * w..][..4].copy_from_slice(&pred[r * 4..][..4]);
                }
            }
        }
        for r in 0..16 {
            rec[r * 16..][..16].copy_from_slice(&self.rec_y[origin + r * w..][..16]);
        }
    }

    /// Set the QP fields of a coded macroblock (§7.4.5) and return its
    /// Lagrangian cost.
    #[allow(clippy::too_many_arguments)]
    fn finish(&self, at: &At<'_>, q: &Quant, chain_qp: u8, t: &mut Trial) {
        let info = &mut t.mb.info;
        if info.has_qp_delta() {
            info.qp = q.qp as u8;
            info.qp_delta = (q.qp - i32::from(chain_qp)) as i8;
        } else {
            info.qp = chain_qp;
            info.qp_delta = 0;
        }
        let mut c = Counter::default();
        let sx = Syntax {
            kind: self.kind,
            nrefs: self.refs.len(),
            mono: self.mono,
            t8: self.t8,
        };
        write_mb(&mut c, &t.mb, &at.nb, sx);
        let d = self.mb_ssd(at, &t.y, &t.u, &t.v);
        t.j = d as f32 + q.lambda * c.bits as f32;
    }

    /// Complete an intra candidate whose luma is coded: chroma, QP,
    /// cost.
    #[allow(clippy::too_many_arguments)]
    fn finish_intra(
        &self,
        at: &At<'_>,
        q: &Quant,
        qc: &Quant,
        chain_qp: u8,
        chroma: &(u8, [u8; 64], [u8; 64]),
        t: &mut Trial,
    ) {
        t.mb.info.chroma_mode = chroma.0;
        let (mut ru, mut rv) = ([0u8; 64], [0u8; 64]);
        self.code_chroma(
            at,
            qc,
            &mut t.mb,
            [&chroma.1, &chroma.2],
            true,
            [&mut ru, &mut rv],
        );
        t.u = ru;
        t.v = rv;
        self.finish(at, q, chain_qp, t);
    }

    /// Analyse macroblock `(mb_x, mb_y)` with the neighbours `nb`,
    /// store its reconstruction in the row strip and return its code.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn analyse(
        &mut self,
        nb: Nb<'_>,
        mb_x: usize,
        mb_y: usize,
        q: &Quant,
        qc: &Quant,
        chain_qp: u8,
    ) -> MbCode {
        let inter = self.kind != Kind::I;
        let at = At {
            mb_x,
            mb_y,
            ry: usize::from(mb_y > 0),
            nb,
        };
        let mut best = Trial::new(chain_qp);
        let mut inter_estimate = u32::MAX;
        if inter {
            let r = if self.kind == Kind::B {
                self.analyse_b(&at, q, qc, chain_qp)
            } else {
                self.analyse_inter(&at, q, qc, chain_qp)
            };
            inter_estimate = r.estimate;
            if let Some(t) = r.best {
                best = t;
            }
            if r.early {
                self.store(&at, &best);
                return best.mb;
            }
        }
        // Intra candidates. In P pictures they are tried only when
        // the best Intra_16x16 prediction error (SATD) is in the range
        // of the inter search cost.
        let (ranked, n) = self.rank_i16(&at);
        let try_intra =
            !inter || u64::from(ranked[0].0) * 4 < u64::from(inter_estimate) * 5 + 4 * 64;
        if try_intra {
            let chroma = self.intra_chroma(&at, q);
            let n_modes = if self.effort >= 2 { n } else { 1 };
            for &(_, mode) in &ranked[..n_modes] {
                let mut t = Trial::new(chain_qp);
                let mut y = [0u8; 256];
                self.code_i16(&at, q, &mut t.mb, mode, &mut y);
                t.y = y;
                self.finish_intra(&at, q, qc, chain_qp, &chroma, &mut t);
                if t.j < best.j {
                    best = t;
                }
            }
            let mut t = Trial::new(chain_qp);
            let mut y = [0u8; 256];
            self.code_i4(&at, q, &mut t.mb, &mut y);
            t.y = y;
            self.finish_intra(&at, q, qc, chain_qp, &chroma, &mut t);
            if t.j < best.j {
                best = t;
            }
            if self.t8 {
                let mut t = Trial::new(chain_qp);
                let mut y = [0u8; 256];
                self.code_i8(&at, q, &mut t.mb, &mut y);
                t.y = y;
                self.finish_intra(&at, q, qc, chain_qp, &chroma, &mut t);
                if t.j < best.j {
                    best = t;
                }
            }
        }
        self.store(&at, &best);
        best.mb
    }

    /// Copy a trial's reconstruction into the picture.
    fn store(&mut self, at: &At<'_>, t: &Trial) {
        let w = self.w;
        let cw = self.cw();
        let o = at.ry * 16 * w + at.mb_x * 16;
        for r in 0..16 {
            self.rec_y[o + r * w..][..16].copy_from_slice(&t.y[r * 16..][..16]);
        }
        if self.mono {
            return;
        }
        let o = at.ry * 8 * cw + at.mb_x * 8;
        for r in 0..8 {
            self.rec_u[o + r * cw..][..8].copy_from_slice(&t.u[r * 8..][..8]);
            self.rec_v[o + r * cw..][..8].copy_from_slice(&t.v[r * 8..][..8]);
        }
    }

    /// §8.4.2.2 / §8.4.2.3.1 — prediction of the `bw` x `bh` block (in
    /// 4x4 units) at `(bx, by)` of the macroblock from the motion
    /// `info` holds for it: one list, or the rounded mean of both.
    fn predict_block(
        &self,
        at: &At<'_>,
        info: &MbInfo,
        (bx, by, bw, bh): (usize, usize, usize, usize),
        y: &mut [u8; 256],
        u: &mut [u8; 64],
        v: &mut [u8; 64],
    ) {
        let (cw, ch) = (self.cw(), self.h / 2);
        let quad = (by / 2) * 2 + bx / 2;
        let one = |list: usize, y: &mut [u8; 256], u: &mut [u8; 64], v: &mut [u8; 64]| {
            let refs = if list == 0 { self.refs } else { self.refs1 };
            let refp = &refs[info.refi[list][quad] as usize];
            let mv = info.mv[list][by * 4 + bx];
            predict_luma(
                refp,
                at.mb_x * 16 + bx * 4,
                at.mb_y * 16 + by * 4,
                bw * 4,
                bh * 4,
                mv,
                y,
                bx * 4,
                by * 4,
            );
            if self.mono {
                return;
            }
            for (plane, out) in [(refp.u, &mut *u), (refp.v, &mut *v)] {
                predict_chroma(
                    plane,
                    cw,
                    ch,
                    at.mb_x * 8 + bx * 2,
                    at.mb_y * 8 + by * 2,
                    bw * 2,
                    bh * 2,
                    mv,
                    out,
                    bx * 2,
                    by * 2,
                );
            }
        };
        match (info.refi[0][quad] >= 0, info.refi[1][quad] >= 0) {
            (true, false) => one(0, y, u, v),
            (false, true) => one(1, y, u, v),
            _ => {
                one(0, y, u, v);
                let (mut y1, mut u1, mut v1) = ([0u8; 256], [0u8; 64], [0u8; 64]);
                one(1, &mut y1, &mut u1, &mut v1);
                mean_into(y, &y1, 16, bw * 4, bh * 4, by * 64 + bx * 4);
                if !self.mono {
                    mean_into(u, &u1, 8, bw * 2, bh * 2, by * 16 + bx * 2);
                    mean_into(v, &v1, 8, bw * 2, bh * 2, by * 16 + bx * 2);
                }
            }
        }
    }

    /// The blocks a macroblock is predicted in: its partitions, or
    /// the four 8x8 quadrants of a direct-predicted B macroblock.
    fn prediction_blocks(&self, info: &MbInfo) -> &'static [(usize, usize, usize, usize, MvpRule)] {
        if self.kind == Kind::B && matches!(info.class, Class::Skip | Class::Direct) {
            partitions(Part::P8x8)
        } else {
            partitions(info.part)
        }
    }

    /// Prediction of a whole macroblock from `info.mv` / `info.refi`.
    fn predict_inter(
        &self,
        at: &At<'_>,
        info: &MbInfo,
        y: &mut [u8; 256],
        u: &mut [u8; 64],
        v: &mut [u8; 64],
    ) {
        for &(bx, by, bw, bh, _) in self.prediction_blocks(info) {
            self.predict_block(at, info, (bx, by, bw, bh), y, u, v);
        }
    }

    /// Fully code an inter candidate whose motion is set in `t.mb`.
    fn trial_inter(&self, at: &At<'_>, q: &Quant, qc: &Quant, chain_qp: u8, t: &mut Trial) {
        let (mut py, mut pu, mut pv) = ([0u8; 256], [0u8; 64], [0u8; 64]);
        self.predict_inter(at, &t.mb.info, &mut py, &mut pu, &mut pv);
        let mut y = [0u8; 256];
        self.code_inter_luma(at, q, &mut t.mb, &py, &mut y);
        t.y = y;
        let (mut ru, mut rv) = ([0u8; 64], [0u8; 64]);
        self.code_chroma(at, qc, &mut t.mb, [&pu, &pv], false, [&mut ru, &mut rv]);
        t.u = ru;
        t.v = rv;
        self.finish(at, q, chain_qp, t);
        // The same macroblock with the 8x8 luma transform (the chroma
        // is the same).
        if self.t8 {
            let mut t8 = Trial::new(chain_qp);
            t8.mb = t.mb.clone();
            t8.u = t.u;
            t8.v = t.v;
            let mut y = [0u8; 256];
            self.code_inter_luma8(at, q, &mut t8.mb, &py, &mut y);
            if t8.mb.info.t8 {
                t8.y = y;
                self.finish(at, q, chain_qp, &mut t8);
                if t8.j < t.j {
                    *t = t8;
                }
            }
        }
        // The same motion with no residual at all: the block-level
        // decisions above each kept what paid for itself, but dropping
        // everything also drops coded_block_pattern's long codes and
        // mb_qp_delta.
        if self.effort >= 1 && (t.mb.info.cbp_luma != 0 || t.mb.info.cbp_chroma != 0) {
            let mut z = Trial::new(chain_qp);
            z.mb.info = t.mb.info;
            z.mb.info.t8 = false;
            z.mb.info.cbp_luma = 0;
            z.mb.info.cbp_chroma = 0;
            z.mb.info.nz = [0; 16];
            z.mb.info.nzc = [[0; 4]; 2];
            z.mb.info.dc_cbf = 0;
            z.y = py;
            z.u = pu;
            z.v = pv;
            self.finish(at, q, chain_qp, &mut z);
            if z.j < t.j {
                *t = z;
            }
        }
    }

    /// Inter analysis of a P macroblock: P_Skip, then the best
    /// partitioning by search cost, fully coded.
    fn analyse_inter(&self, at: &At<'_>, q: &Quant, qc: &Quant, chain_qp: u8) -> InterResult {
        let nrefs = self.refs.len();
        let (x, y) = (at.mb_x * 16, at.mb_y * 16);
        let searcher = |r: usize| Search {
            src: self.src_y,
            stride: self.w,
            refp: &self.refs[r],
            lambda16: (q.lambda_abs * 16.0) as u32,
            subpel: match self.effort {
                0 => SubPel::Sad,
                1 => SubPel::SatdQuarter,
                _ => SubPel::Satd,
            },
            mv_limit: self.mv_limit,
            vis: (self.vis_w, self.vis_h),
        };
        let search = searcher(0);
        // Bits of ref_idx_l0 (te(v)).
        let ref_bits = |r: usize| match nrefs {
            1 => 0,
            2 => 1,
            _ => ue_len(r as u32),
        };
        let blank = MbInfo::blank(chain_qp);

        // P_Skip: the inferred vector with no residual.
        let pskip = skip_mv(&at.nb);
        let mut skip: Option<Trial> = None;
        if search.valid(x, y, 16, 16, pskip) {
            let mut t = Trial::new(chain_qp);
            t.mb.info.mv[0] = [pskip; 16];
            let (mut py, mut pu, mut pv) = ([0u8; 256], [0u8; 64], [0u8; 64]);
            self.predict_inter(at, &t.mb.info, &mut py, &mut pu, &mut pv);
            // Would the residual vanish anyway? Then nothing can beat
            // the one-bit macroblock by more than its distortion.
            let mut probe = Trial::new(chain_qp);
            probe.mb.info.class = Class::Inter;
            probe.mb.info.mv[0] = [pskip; 16];
            let mut ry = [0u8; 256];
            self.code_inter_luma(at, q, &mut probe.mb, &py, &mut ry);
            let (mut ru, mut rv) = ([0u8; 64], [0u8; 64]);
            self.code_chroma(at, qc, &mut probe.mb, [&pu, &pv], false, [&mut ru, &mut rv]);
            let natural = probe.mb.info.cbp_luma == 0 && probe.mb.info.cbp_chroma == 0;
            let d = self.mb_ssd(at, &py, &pu, &pv);
            t.y = py;
            t.u = pu;
            t.v = pv;
            t.j = d as f32 + q.lambda;
            // Early termination: the residual vanishes at the inferred
            // vector and the distortion left is in the range of what
            // quantisation leaves in coded macroblocks (step² / 12 per
            // sample at high resolution; twice that here).
            // Early termination: the residual vanishes at a zero
            // inferred vector and the source block is the one the
            // reference picture was coded from — whatever was worth
            // coding for it has been coded.
            if natural
                && self.effort < 2
                && pskip == (0, 0)
                && self.prev_src_y.len() == self.src_y.len()
                && super::resid::sad(
                    self.src_luma(at),
                    self.w,
                    &self.prev_src_y[at.mb_y * 16 * self.w + at.mb_x * 16..],
                    self.w,
                    16,
                    16,
                ) == 0
            {
                let estimate = d;
                return InterResult {
                    best: Some(t),
                    early: true,
                    estimate,
                };
            }
            skip = Some(t);
        }

        // 16x16 search, over every reference picture.
        // Start vectors with the reference index they point into: the
        // inferred skip vector, the neighbours', the co-located ones of
        // the previous picture.
        let mut base: [(Mv, i8); 8] = [((0, 0), 0); 8];
        let mut nb_count = 0;
        let mut push = |mv: Mv, refi: i8| {
            if refi >= 0 && nb_count < 8 {
                base[nb_count] = (mv, refi);
                nb_count += 1;
            }
        };
        push(pskip, 0);
        if let Some(m) = at.nb.left {
            push(m.mv[0][3], m.refi[0][1]);
        }
        if let Some(m) = at.nb.top {
            push(m.mv[0][12], m.refi[0][2]);
        }
        if let Some(m) = at.nb.topright {
            push(m.mv[0][12], m.refi[0][2]);
        }
        if let Some(m) = at.nb.topleft {
            push(m.mv[0][15], m.refi[0][3]);
        }
        let mbi = at.mb_y * self.w_mbs + at.mb_x;
        if let Some(t) = self.temporal.get(mbi * 4..mbi * 4 + 4) {
            push(t[0], 0);
            push(t[3], 0);
        }
        let lam = |bits: u32| (search.lambda16 * bits) >> 4;
        let mut f16 = Found {
            mv: (0, 0),
            cost: u32::MAX,
        };
        let mut r16 = 0usize;
        for r in 0..nrefs {
            let mvp = predict_mv(&at.nb, &blank, 0, 0, 0, 4, MvpRule::Median, 0, r as i8);
            // Constant motion: a vector grows with the temporal
            // distance of the reference it points into.
            let scale = |mv: Mv, from: usize| {
                let (k, d) = ((r + 1) as i32, (from + 1) as i32);
                let s = |v: i16| (i32::from(v) * k / d).clamp(-8000, 8000) as i16;
                (s(mv.0), s(mv.1))
            };
            let mut cands: [Mv; 9] = [(0, 0); 9];
            for (c, &(mv, from)) in cands.iter_mut().zip(&base[..nb_count]) {
                *c = scale(mv, from as usize);
            }
            let mut n = nb_count;
            if r > 0 {
                cands[n] = scale(f16.mv, r16);
                n += 1;
            }
            let mut f = searcher(r).run(x, y, 16, 16, mvp, &cands[..n]);
            f.cost += lam(ref_bits(r));
            if f.cost < f16.cost {
                f16 = f;
                r16 = r;
            }
            // A near-perfect match (under one grey level per sample)
            // is not worth the further searches.
            if f16.cost < 256 + lam(4) {
                break;
            }
        }
        let search = searcher(r16);
        let rr = r16 as i8;
        // Header bits beyond the vector differences: mb_type.
        let mut shapes: [(u32, Part, [Mv; 4]); 4] = [
            (f16.cost + lam(1), Part::P16x16, [f16.mv; 4]),
            (u32::MAX, Part::P16x8, [f16.mv; 4]),
            (u32::MAX, Part::P8x16, [f16.mv; 4]),
            (u32::MAX, Part::P8x8, [f16.mv; 4]),
        ];
        // Smaller partitions only pay when the single vector leaves a
        // residual worth several vector differences.
        if self.effort >= 1 && f16.cost > lam(24) + 64 {
            // Four 8x8 blocks first; their vectors seed the 16x8 and
            // 8x16 searches.
            let mut cur = blank;
            cur.class = Class::Inter;
            cur.refi[0] = [rr; 4];
            let mut done = 0u16;
            let mut mv8 = [f16.mv; 4];
            let mut cost8 = lam(5 + 4 + 4 * ref_bits(r16));
            for (i, &(bx, by, bw, bh, rule)) in partitions(Part::P8x8).iter().enumerate() {
                let mvp = predict_mv(&at.nb, &cur, done, bx, by, bw, rule, 0, rr);
                let f = search.run(x + bx * 4, y + by * 4, 8, 8, mvp, &[f16.mv]);
                mv8[i] = f.mv;
                cost8 += f.cost;
                for yy in by..by + bh {
                    for xx in bx..bx + bw {
                        cur.mv[0][yy * 4 + xx] = f.mv;
                    }
                }
                done |= block_mask(bx, by, bw, bh);
            }
            shapes[3] = (cost8, Part::P8x8, mv8);
            for (slot, part, seeds) in [
                (1usize, Part::P16x8, [[mv8[0], mv8[1]], [mv8[2], mv8[3]]]),
                (2, Part::P8x16, [[mv8[0], mv8[2]], [mv8[1], mv8[3]]]),
            ] {
                let mut cur = blank;
                cur.class = Class::Inter;
                cur.refi[0] = [rr; 4];
                let mut done = 0u16;
                let mut cost = lam(3 + 2 * ref_bits(r16));
                let mut mvs = [f16.mv; 4];
                for (i, &(bx, by, bw, bh, rule)) in partitions(part).iter().enumerate() {
                    let mvp = predict_mv(&at.nb, &cur, done, bx, by, bw, rule, 0, rr);
                    let f: Found = search.run(
                        x + bx * 4,
                        y + by * 4,
                        bw * 4,
                        bh * 4,
                        mvp,
                        &[f16.mv, seeds[i][0], seeds[i][1]],
                    );
                    cost += f.cost;
                    for yy in by..by + bh {
                        for xx in bx..bx + bw {
                            cur.mv[0][yy * 4 + xx] = f.mv;
                            mvs[(yy / 2) * 2 + xx / 2] = f.mv;
                        }
                    }
                    done |= block_mask(bx, by, bw, bh);
                }
                shapes[slot] = (cost, part, mvs);
            }
        }
        shapes.sort_unstable_by_key(|s| s.0);
        let n_trials = match self.effort {
            0 => 1,
            1 => 2,
            _ => 4,
        };
        let mut best = skip;
        for &(cost, part, mv8) in &shapes[..n_trials] {
            if cost == u32::MAX {
                break;
            }
            let mut t = Trial::new(chain_qp);
            let info = &mut t.mb.info;
            info.class = Class::Inter;
            info.part = part;
            info.refi[0] = [rr; 4];
            for k in 0..16 {
                info.mv[0][k] = mv8[(k / 8) * 2 + (k % 4) / 2];
            }
            // Vector differences against the predictors, in coding
            // order.
            let mut done = 0u16;
            for &(bx, by, bw, bh, rule) in partitions(part) {
                let mvp = predict_mv(&at.nb, info, done, bx, by, bw, rule, 0, rr);
                let mv = info.mv[0][by * 4 + bx];
                let d = (mv.0 - mvp.0, mv.1 - mvp.1);
                for yy in by..by + bh {
                    for xx in bx..bx + bw {
                        info.mvd[0][yy * 4 + xx] = d;
                    }
                }
                done |= block_mask(bx, by, bw, bh);
            }
            self.trial_inter(at, q, qc, chain_qp, &mut t);
            // A 16x16 macroblock at the skip vector with no residual
            // is the skip macroblock.
            if part == Part::P16x16
                && r16 == 0
                && t.mb.info.cbp_luma == 0
                && t.mb.info.cbp_chroma == 0
                && t.mb.info.mv[0][0] == pskip
            {
                continue;
            }
            if best.as_ref().is_none_or(|b| t.j < b.j) {
                best = Some(t);
            }
        }
        InterResult {
            best,
            early: false,
            estimate: shapes[0].0,
        }
    }

    /// Search-stage distortion of a prediction tile against the
    /// source over the visible part of a block of the macroblock
    /// (`blk` in 4x4 units), in the metric of the sub-sample search.
    fn block_cost(&self, at: &At<'_>, blk: (usize, usize, usize, usize), pred: &[u8; 256]) -> u32 {
        let (bx, by, bw, bh) = blk;
        let (x, y) = (at.mb_x * 16 + bx * 4, at.mb_y * 16 + by * 4);
        let vw = (bw * 4).min(self.vis_w.saturating_sub(x));
        let vh = (bh * 4).min(self.vis_h.saturating_sub(y));
        if vw == 0 || vh == 0 {
            return 0;
        }
        let src = &self.src_y[y * self.w + x..];
        let pred = &pred[by * 64 + bx * 4..];
        if self.effort == 0 {
            super::resid::sad(src, self.w, pred, 16, vw, vh)
        } else {
            satd(
                src,
                self.w,
                pred,
                16,
                vw.next_multiple_of(4),
                vh.next_multiple_of(4),
            )
        }
    }

    /// Inter analysis of a B macroblock: B_Skip / B_Direct_16x16
    /// (spatial direct prediction), one or two partitions each
    /// predicted from list 0, list 1 or both, and B_8x8 with direct,
    /// L0, L1 or Bi 8x8 sub-macroblocks. The best shapes by search cost
    /// are fully coded.
    fn analyse_b(&self, at: &At<'_>, q: &Quant, qc: &Quant, chain_qp: u8) -> InterResult {
        let (x, y) = (at.mb_x * 16, at.mb_y * 16);
        let mbi = at.mb_y * self.w_mbs + at.mb_x;
        let lambda16 = (q.lambda_abs * 16.0) as u32;
        let searcher = |list: usize| Search {
            src: self.src_y,
            stride: self.w,
            refp: if list == 0 {
                &self.refs[0]
            } else {
                &self.refs1[0]
            },
            lambda16,
            subpel: match self.effort {
                0 => SubPel::Sad,
                1 => SubPel::SatdQuarter,
                _ => SubPel::Satd,
            },
            mv_limit: self.mv_limit,
            vis: (self.vis_w, self.vis_h),
        };
        let search = [searcher(0), searcher(1)];
        let lam = |bits: u32| (lambda16 * bits) >> 4;
        let rate = |mv: Mv, mvp: Mv| lam(mvd_bits(mv, mvp));
        let blank = {
            let mut m = MbInfo::blank(chain_qp);
            m.refi = [[-1; 4]; 2];
            m
        };
        const QUADS: [(usize, usize, usize, usize); 4] =
            [(0, 0, 2, 2), (2, 0, 2, 2), (0, 2, 2, 2), (2, 2, 2, 2)];

        // Spatial direct prediction (§8.4.1.2.2).
        let mut col_zero = [false; 4];
        if let Some(c) = self.col_zero.get(mbi * 4..mbi * 4 + 4) {
            col_zero.copy_from_slice(c);
        }
        let direct: Direct = spatial_direct(&at.nb, col_zero);
        let direct_ok = (0..2).all(|l| {
            direct.refi[l] < 0
                || (0..4).all(|k| {
                    search[l].valid(x + (k % 2) * 8, y + (k / 2) * 8, 8, 8, direct.mv[l][k])
                })
        });
        let set_direct = |info: &mut MbInfo, k: usize| {
            for l in 0..2 {
                info.set_motion(l, QUADS[k], direct.refi[l], direct.mv[l][k]);
                for yy in QUADS[k].1..QUADS[k].1 + 2 {
                    for xx in QUADS[k].0..QUADS[k].0 + 2 {
                        info.mvd[l][yy * 4 + xx] = (0, 0);
                    }
                }
            }
        };
        let mut best: Option<Trial> = None;
        let mut direct_y = [0u8; 256];
        let mut estimate = u32::MAX;
        if direct_ok {
            let mut t = Trial::new(chain_qp);
            t.mb.info.class = Class::Direct;
            t.mb.info.dir = [DIR_DIRECT; 4];
            for k in 0..4 {
                set_direct(&mut t.mb.info, k);
            }
            let (mut py, mut pu, mut pv) = ([0u8; 256], [0u8; 64], [0u8; 64]);
            self.predict_inter(at, &t.mb.info, &mut py, &mut pu, &mut pv);
            direct_y = py;
            estimate = self.block_cost(at, (0, 0, 4, 4), &py);
            // The skipped form: the prediction as it is.
            let mut skip = Trial::new(chain_qp);
            skip.mb.info = t.mb.info;
            skip.mb.info.class = Class::Skip;
            skip.y = py;
            skip.u = pu;
            skip.v = pv;
            skip.j = self.mb_ssd(at, &py, &pu, &pv) as f32 + q.lambda;
            // The coded form.
            let mut ry = [0u8; 256];
            self.code_inter_luma(at, q, &mut t.mb, &py, &mut ry);
            let (mut ru, mut rv) = ([0u8; 64], [0u8; 64]);
            self.code_chroma(at, qc, &mut t.mb, [&pu, &pv], false, [&mut ru, &mut rv]);
            if t.mb.info.cbp_luma == 0 && t.mb.info.cbp_chroma == 0 {
                // Nothing of the residual survives quantisation. A B
                // picture is not predicted from, so the prediction is
                // taken as it is without looking further.
                if self.effort < 2 {
                    return InterResult {
                        best: Some(skip),
                        early: true,
                        estimate,
                    };
                }
            } else {
                t.y = ry;
                t.u = ru;
                t.v = rv;
                self.finish(at, q, chain_qp, &mut t);
                if t.j < skip.j {
                    skip = t;
                }
            }
            best = Some(skip);
        }

        // One vector per list for the whole macroblock.
        let scale = |mv: Mv, num: i32, den: i32| {
            let s = |v: i16| (i32::from(v) * num / den.max(1)).clamp(-8000, 8000) as i16;
            (s(mv.0), s(mv.1))
        };
        let (d0, d1) = self.dist;
        let mut f16 = [Found {
            mv: (0, 0),
            cost: u32::MAX,
        }; 2];
        let mut mvp16 = [(0i16, 0i16); 2];
        for l in 0..2 {
            let mvp = predict_mv(&at.nb, &blank, 0, 0, 0, 4, MvpRule::Median, l, 0);
            mvp16[l] = mvp;
            let mut cands = [(0i16, 0i16); 8];
            let mut n = 0;
            let mut push = |mv: Mv, used: bool| {
                if used && n < cands.len() {
                    cands[n] = mv;
                    n += 1;
                }
            };
            push(direct.mv[l][0], direct.refi[l] >= 0);
            if let Some(m) = at.nb.left {
                push(m.mv[l][3], m.refi[l][1] >= 0);
            }
            if let Some(m) = at.nb.top {
                push(m.mv[l][12], m.refi[l][2] >= 0);
            }
            if let Some(m) = at.nb.topright {
                push(m.mv[l][12], m.refi[l][2] >= 0);
            }
            if let Some(m) = at.nb.topleft {
                push(m.mv[l][15], m.refi[l][3] >= 0);
            }
            // The motion of the co-located macroblock of the list-1
            // picture, split by the display distances.
            if let Some(t) = self.temporal.get(mbi * 4..mbi * 4 + 4) {
                for &mv in [t[0], t[3]].iter() {
                    push(
                        if l == 0 {
                            scale(mv, d0, d0 + d1)
                        } else {
                            scale(mv, -d1, d0 + d1)
                        },
                        true,
                    );
                }
            }
            f16[l] = search[l].run(x, y, 16, 16, mvp, &cands[..n]);
        }
        // Luma prediction of a block from one list / both lists.
        let luma_of = |l: usize, blk: (usize, usize, usize, usize), mv: Mv, out: &mut [u8; 256]| {
            predict_luma(
                search[l].refp,
                x + blk.0 * 4,
                y + blk.1 * 4,
                blk.2 * 4,
                blk.3 * 4,
                mv,
                out,
                blk.0 * 4,
                blk.1 * 4,
            );
        };
        let bi_cost = |blk: (usize, usize, usize, usize), mv: [Mv; 2]| -> u32 {
            let (mut a, mut b) = ([0u8; 256], [0u8; 256]);
            luma_of(0, blk, mv[0], &mut a);
            luma_of(1, blk, mv[1], &mut b);
            mean_into(&mut a, &b, 16, blk.2 * 4, blk.3 * 4, blk.1 * 64 + blk.0 * 4);
            self.block_cost(at, blk, &a)
        };

        /// A candidate partitioning with its search-stage cost.
        #[derive(Clone, Copy)]
        struct Shape {
            cost: u32,
            part: Part,
            /// Per 8x8 quadrant.
            dir: [u8; 4],
            /// Per list and 8x8 quadrant.
            mv: [[Mv; 4]; 2],
        }
        let mut shapes: Vec<Shape> = Vec::with_capacity(6);
        let whole = (0, 0, 4, 4);
        let bi16 = bi_cost(whole, [f16[0].mv, f16[1].mv])
            + rate(f16[0].mv, mvp16[0])
            + rate(f16[1].mv, mvp16[1]);
        let mv16 = [[f16[0].mv; 4], [f16[1].mv; 4]];
        // mb_type lengths: ue(1), ue(2) three bits, ue(3) five.
        for (dir, cost) in [
            (DIR_L0, f16[0].cost.saturating_add(lam(3))),
            (DIR_L1, f16[1].cost.saturating_add(lam(3))),
            (DIR_BI, bi16 + lam(5)),
        ] {
            shapes.push(Shape {
                cost,
                part: Part::P16x16,
                dir: [dir; 4],
                mv: mv16,
            });
        }
        let best16 = shapes.iter().map(|s| s.cost).min().unwrap_or(u32::MAX);

        // Pick the cheapest of L0 / L1 / Bi for a block given the two
        // single-list search results.
        let pick = |blk: (usize, usize, usize, usize), f: [Found; 2], mvp: [Mv; 2]| -> (u8, u32) {
            let bi =
                bi_cost(blk, [f[0].mv, f[1].mv]) + rate(f[0].mv, mvp[0]) + rate(f[1].mv, mvp[1]);
            let mut out = (DIR_L0, f[0].cost);
            if f[1].cost < out.1 {
                out = (DIR_L1, f[1].cost);
            }
            if bi < out.1 {
                out = (DIR_BI, bi);
            }
            out
        };
        let apply =
            |cur: &mut MbInfo, blk: (usize, usize, usize, usize), dir: u8, f: [Found; 2]| {
                cur.set_motion(0, blk, if dir == DIR_L1 { -1 } else { 0 }, f[0].mv);
                cur.set_motion(1, blk, if dir == DIR_L0 { -1 } else { 0 }, f[1].mv);
            };

        if self.effort >= 1 && best16 > lam(24) + 64 {
            // Four 8x8 sub-macroblocks; their vectors seed the
            // two-partition searches.
            let mut cur = blank;
            cur.class = Class::Inter;
            let mut done = 0u16;
            let mut mv8 = mv16;
            let mut dir8 = [DIR_L0; 4];
            let mut cost8 = lam(ue_len(22));
            for (k, &blk) in QUADS.iter().enumerate() {
                let (bx, by, bw, bh) = blk;
                let mut f = f16;
                let mut mvp = [(0i16, 0i16); 2];
                for l in 0..2 {
                    mvp[l] = predict_mv(&at.nb, &cur, done, bx, by, bw, MvpRule::Median, l, 0);
                    f[l] = search[l].run(x + bx * 4, y + by * 4, 8, 8, mvp[l], &[f16[l].mv]);
                    mv8[l][k] = f[l].mv;
                }
                let (mut dir, mut cost) = pick(blk, f, mvp);
                // sub_mb_type lengths: ue(1), ue(2) three bits, ue(3)
                // five, ue(0) one.
                cost += lam(if dir == DIR_BI { 5 } else { 3 });
                if direct_ok {
                    let c = self.block_cost(at, blk, &direct_y) + lam(1);
                    if c <= cost {
                        (dir, cost) = (DIR_DIRECT, c);
                    }
                }
                dir8[k] = dir;
                cost8 += cost;
                if dir == DIR_DIRECT {
                    set_direct(&mut cur, k);
                } else {
                    apply(&mut cur, blk, dir, f);
                }
                done |= block_mask(bx, by, bw, bh);
            }
            // Four direct sub-macroblocks are B_Direct_16x16.
            if dir8 != [DIR_DIRECT; 4] {
                shapes.push(Shape {
                    cost: cost8,
                    part: Part::P8x8,
                    dir: dir8,
                    mv: mv8,
                });
            }
            for (part, seeds) in [
                (Part::P16x8, [[0usize, 1], [2, 3]]),
                (Part::P8x16, [[0, 2], [1, 3]]),
            ] {
                let mut cur = blank;
                cur.class = Class::Inter;
                let mut done = 0u16;
                let mut cost = 0u32;
                let mut dirs = [DIR_L0; 4];
                let mut mvs = mv16;
                for (i, &(bx, by, bw, bh, rule)) in partitions(part).iter().enumerate() {
                    let blk = (bx, by, bw, bh);
                    let mut f = f16;
                    let mut mvp = [(0i16, 0i16); 2];
                    for l in 0..2 {
                        mvp[l] = predict_mv(&at.nb, &cur, done, bx, by, bw, rule, l, 0);
                        f[l] = search[l].run(
                            x + bx * 4,
                            y + by * 4,
                            bw * 4,
                            bh * 4,
                            mvp[l],
                            &[f16[l].mv, mv8[l][seeds[i][0]], mv8[l][seeds[i][1]]],
                        );
                    }
                    let (dir, c) = pick(blk, f, mvp);
                    cost += c;
                    apply(&mut cur, blk, dir, f);
                    for k in seeds[i] {
                        dirs[k] = dir;
                        mvs[0][k] = f[0].mv;
                        mvs[1][k] = f[1].mv;
                    }
                    done |= block_mask(bx, by, bw, bh);
                }
                shapes.push(Shape {
                    cost: cost + lam(ue_len(b_mb_type(part, &dirs))),
                    part,
                    dir: dirs,
                    mv: mvs,
                });
            }
        }
        shapes.sort_by_key(|s| s.cost);
        estimate = estimate.min(shapes[0].cost);
        let n_trials = match self.effort {
            0 => 1,
            1 => 2,
            _ => 4,
        };
        for shape in shapes.iter().take(n_trials) {
            let mut t = Trial::new(chain_qp);
            let info = &mut t.mb.info;
            info.class = Class::Inter;
            info.part = shape.part;
            info.dir = shape.dir;
            info.refi = [[-1; 4]; 2];
            // Motion and vector differences in coding order.
            let mut done = 0u16;
            for &(bx, by, bw, bh, rule) in partitions(shape.part) {
                let k = (by / 2) * 2 + bx / 2;
                let dir = shape.dir[k];
                if dir == DIR_DIRECT {
                    set_direct(info, k);
                } else {
                    for l in 0..2 {
                        let used = dir == DIR_BI || dir == l as u8;
                        let mv = shape.mv[l][k];
                        let d = if used {
                            let mvp = predict_mv(&at.nb, info, done, bx, by, bw, rule, l, 0);
                            (mv.0 - mvp.0, mv.1 - mvp.1)
                        } else {
                            (0, 0)
                        };
                        info.set_motion(l, (bx, by, bw, bh), if used { 0 } else { -1 }, mv);
                        for yy in by..by + bh {
                            for xx in bx..bx + bw {
                                info.mvd[l][yy * 4 + xx] = d;
                            }
                        }
                    }
                }
                done |= block_mask(bx, by, bw, bh);
            }
            self.trial_inter(at, q, qc, chain_qp, &mut t);
            if best.as_ref().is_none_or(|b| t.j < b.j) {
                best = Some(t);
            }
        }
        InterResult {
            best,
            early: false,
            estimate,
        }
    }
}

/// §8.4.2.3.1 default weighted bi-prediction: `a = (a + b + 1) >> 1`
/// over the `w` x `h` block at offset `o` of two `stride`-wide tiles.
fn mean_into(a: &mut [u8], b: &[u8], stride: usize, w: usize, h: usize, o: usize) {
    for r in 0..h {
        let a = &mut a[o + r * stride..][..w];
        let b = &b[o + r * stride..][..w];
        for (a, &b) in a.iter_mut().zip(b) {
            *a = ((u16::from(*a) + u16::from(b) + 1) >> 1) as u8;
        }
    }
}

/// Fill the part of the `n` x `n` source tile `t` outside its visible
/// `vw` x `vh` corner (which already holds the source; `1 <= vw, vh`)
/// with the prediction plus the residual of the nearest visible
/// sample. The residual then continues flat across the picture edge:
/// no step for the transform to spend coefficients on, and nothing to
/// code for what the padding happens to hold.
fn extend_residual(t: &mut [u8], pred: &[u8], n: usize, vw: usize, vh: usize) {
    if vw >= n && vh >= n {
        return;
    }
    let carry = |p: u8, edge_src: u8, edge_pred: u8| {
        (i16::from(p) + i16::from(edge_src) - i16::from(edge_pred)).clamp(0, 255) as u8
    };
    for r in 0..vh {
        let (es, ep) = (t[r * n + vw - 1], pred[r * n + vw - 1]);
        for c in vw..n {
            t[r * n + c] = carry(pred[r * n + c], es, ep);
        }
    }
    for r in vh..n {
        for c in 0..n {
            t[r * n + c] = carry(pred[r * n + c], t[(vh - 1) * n + c], pred[(vh - 1) * n + c]);
        }
    }
}
