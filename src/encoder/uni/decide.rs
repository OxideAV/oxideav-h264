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
use super::intra::{Edge4, EdgeN};
use super::resid::{
    Quant, add4, chroma_dc_inverse, fdct4_diff, hadamard4, idct4, idct4_dc, luma_dc_inverse, satd,
    satd4, ssd, unscan,
};
use super::search::{Found, RefPic, Search, SubPel, predict_chroma, predict_luma};
use super::{
    BLK_X, BLK_Y, Class, MbCode, MbInfo, Mv, Nb, Part, Syntax, ZIGZAG, block_mask, nc_chroma,
    nc_luma, partitions, predict_mv, predicted_i4_mode, skip_mv,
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
    /// Unfiltered reconstruction of the current picture.
    pub rec_y: Vec<u8>,
    pub rec_u: Vec<u8>,
    pub rec_v: Vec<u8>,
    /// RefPicList0 (empty for I pictures).
    pub refs: &'a [RefPic<'a>],
    /// Source luma of the picture `refs[0]` was coded from (may be
    /// empty).
    pub prev_src_y: &'a [u8],
    /// Motion vectors of the reference picture's macroblock
    /// partitions (four per macroblock), as start points.
    pub temporal: &'a [Mv],
    /// 0: fastest, 1: default, 2: thorough.
    pub effort: u8,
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
        let eu = EdgeN::<8>::gather(&self.rec_u, cw, at.mb_x, at.mb_y);
        let ev = EdgeN::<8>::gather(&self.rec_v, cw, at.mb_x, at.mb_y);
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
        let e = EdgeN::<16>::gather(&self.rec_y, self.w, at.mb_x, at.mb_y);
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
        let e = EdgeN::<16>::gather(&self.rec_y, self.w, at.mb_x, at.mb_y);
        let mut pred = [0u8; 256];
        e.predict(mode, &mut pred);
        let src = self.luma_tile(at, &pred);
        mb.info.class = Class::I16;
        mb.info.i16_mode = mode;
        mb.info.i4 = [2; 16];
        mb.info.refi = [-1; 4];
        mb.info.mv = [(0, 0); 16];
        mb.info.mvd = [(0, 0); 16];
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
        mb.info.i4 = [2; 16];
        mb.info.refi = [-1; 4];
        mb.info.mv = [(0, 0); 16];
        mb.info.mvd = [(0, 0); 16];
        mb.info.nz = [0; 16];
        mb.info.dc_cbf &= !1;
        mb.info.cbp_luma = 0;
        let origin = at.mb_y * 16 * w + at.mb_x * 16;
        let (vw, vh) = self.vis(at);
        for blk in 0..16 {
            let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
            let o = origin + by * 4 * w + bx * 4;
            // Visible columns / rows of the block.
            let (bvw, bvh) = (
                vw.saturating_sub(bx * 4).min(4),
                vh.saturating_sub(by * 4).min(4),
            );
            let hidden = bvw == 0 || bvh == 0;
            let e = Edge4::gather(&self.rec_y, w, self.w_mbs, at.mb_x, at.mb_y, bx, by);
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
                    satd4(&self.src_y[o..], w, &pred)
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
                sb[r * 4..r * 4 + bvw].copy_from_slice(&self.src_y[o + r * w..][..bvw]);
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
    fn finish(&self, at: &At<'_>, q: &Quant, chain_qp: u8, is_p: bool, t: &mut Trial) {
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
            is_p,
            nrefs: self.refs.len(),
            mono: self.mono,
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
        is_p: bool,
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
        self.finish(at, q, chain_qp, is_p, t);
    }

    /// Analyse one macroblock, store its reconstruction in the
    /// picture and return its code.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn analyse(
        &mut self,
        grid: &[MbInfo],
        mb_x: usize,
        mb_y: usize,
        q: &Quant,
        qc: &Quant,
        chain_qp: u8,
        is_p: bool,
    ) -> MbCode {
        let at = At {
            mb_x,
            mb_y,
            nb: Nb::at(grid, self.w_mbs, mb_x, mb_y),
        };
        let mut best = Trial::new(chain_qp);
        let mut inter_estimate = u32::MAX;
        if is_p {
            let r = self.analyse_inter(&at, q, qc, chain_qp);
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
            !is_p || u64::from(ranked[0].0) * 4 < u64::from(inter_estimate) * 5 + 4 * 64;
        if try_intra {
            let chroma = self.intra_chroma(&at, q);
            let n_modes = if self.effort >= 2 { n } else { 1 };
            for &(_, mode) in &ranked[..n_modes] {
                let mut t = Trial::new(chain_qp);
                let mut y = [0u8; 256];
                self.code_i16(&at, q, &mut t.mb, mode, &mut y);
                t.y = y;
                self.finish_intra(&at, q, qc, chain_qp, is_p, &chroma, &mut t);
                if t.j < best.j {
                    best = t;
                }
            }
            let mut t = Trial::new(chain_qp);
            let mut y = [0u8; 256];
            self.code_i4(&at, q, &mut t.mb, &mut y);
            t.y = y;
            self.finish_intra(&at, q, qc, chain_qp, is_p, &chroma, &mut t);
            if t.j < best.j {
                best = t;
            }
        }
        self.store(&at, &best);
        best.mb
    }

    /// Copy a trial's reconstruction into the picture.
    fn store(&mut self, at: &At<'_>, t: &Trial) {
        let w = self.w;
        let cw = self.cw();
        let o = at.mb_y * 16 * w + at.mb_x * 16;
        for r in 0..16 {
            self.rec_y[o + r * w..][..16].copy_from_slice(&t.y[r * 16..][..16]);
        }
        if self.mono {
            return;
        }
        let o = at.mb_y * 8 * cw + at.mb_x * 8;
        for r in 0..8 {
            self.rec_u[o + r * cw..][..8].copy_from_slice(&t.u[r * 8..][..8]);
            self.rec_v[o + r * cw..][..8].copy_from_slice(&t.v[r * 8..][..8]);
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
        let (cw, ch) = (self.cw(), self.h / 2);
        for &(bx, by, bw, bh, _) in partitions(info.part) {
            let mv = info.mv[by * 4 + bx];
            let refp = &self.refs[info.refi[(by / 2) * 2 + bx / 2] as usize];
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
                continue;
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
        self.finish(at, q, chain_qp, true, t);
        // The same motion with no residual at all: the block-level
        // decisions above each kept what paid for itself, but dropping
        // everything also drops coded_block_pattern's long codes and
        // mb_qp_delta.
        if self.effort >= 1 && (t.mb.info.cbp_luma != 0 || t.mb.info.cbp_chroma != 0) {
            let mut z = Trial::new(chain_qp);
            z.mb.info = t.mb.info;
            z.mb.info.cbp_luma = 0;
            z.mb.info.cbp_chroma = 0;
            z.mb.info.nz = [0; 16];
            z.mb.info.nzc = [[0; 4]; 2];
            z.mb.info.dc_cbf = 0;
            z.y = py;
            z.u = pu;
            z.v = pv;
            self.finish(at, q, chain_qp, true, &mut z);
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
            t.mb.info.mv = [pskip; 16];
            let (mut py, mut pu, mut pv) = ([0u8; 256], [0u8; 64], [0u8; 64]);
            self.predict_inter(at, &t.mb.info, &mut py, &mut pu, &mut pv);
            // Would the residual vanish anyway? Then nothing can beat
            // the one-bit macroblock by more than its distortion.
            let mut probe = Trial::new(chain_qp);
            probe.mb.info.class = Class::Inter;
            probe.mb.info.mv = [pskip; 16];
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
            push(m.mv[3], m.refi[1]);
        }
        if let Some(m) = at.nb.top {
            push(m.mv[12], m.refi[2]);
        }
        if let Some(m) = at.nb.topright {
            push(m.mv[12], m.refi[2]);
        }
        if let Some(m) = at.nb.topleft {
            push(m.mv[15], m.refi[3]);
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
            let mvp = predict_mv(&at.nb, &blank, 0, 0, 0, 4, super::MvpRule::Median, r as i8);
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
            cur.refi = [rr; 4];
            let mut done = 0u16;
            let mut mv8 = [f16.mv; 4];
            let mut cost8 = lam(5 + 4 + 4 * ref_bits(r16));
            for (i, &(bx, by, bw, bh, rule)) in partitions(Part::P8x8).iter().enumerate() {
                let mvp = predict_mv(&at.nb, &cur, done, bx, by, bw, rule, rr);
                let f = search.run(x + bx * 4, y + by * 4, 8, 8, mvp, &[f16.mv]);
                mv8[i] = f.mv;
                cost8 += f.cost;
                for yy in by..by + bh {
                    for xx in bx..bx + bw {
                        cur.mv[yy * 4 + xx] = f.mv;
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
                cur.refi = [rr; 4];
                let mut done = 0u16;
                let mut cost = lam(3 + 2 * ref_bits(r16));
                let mut mvs = [f16.mv; 4];
                for (i, &(bx, by, bw, bh, rule)) in partitions(part).iter().enumerate() {
                    let mvp = predict_mv(&at.nb, &cur, done, bx, by, bw, rule, rr);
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
                            cur.mv[yy * 4 + xx] = f.mv;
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
            info.refi = [rr; 4];
            for k in 0..16 {
                info.mv[k] = mv8[(k / 8) * 2 + (k % 4) / 2];
            }
            // Vector differences against the predictors, in coding
            // order.
            let mut done = 0u16;
            for &(bx, by, bw, bh, rule) in partitions(part) {
                let mvp = predict_mv(&at.nb, info, done, bx, by, bw, rule, rr);
                let mv = info.mv[by * 4 + bx];
                let d = (mv.0 - mvp.0, mv.1 - mvp.1);
                for yy in by..by + bh {
                    for xx in bx..bx + bw {
                        info.mvd[yy * 4 + xx] = d;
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
                && t.mb.info.mv[0] == pskip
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
