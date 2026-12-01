//! Picture drivers of the shared core: IDR and P pictures of the
//! 8-bit 4:2:0 frame encoder, CAVLC or CABAC.

use super::cabac::CabacSlice;
use super::decide::Pic;
use super::resid::Quant;
use super::search::RefPic;
use super::{BLK_X, BLK_Y, Class, MbInfo, Mv, Nb, Syntax, cabac, cavlc};
use crate::encoder::bitstream::BitWriter;
use crate::encoder::deblock::{MbDeblockInfo, deblock_recon_with_chroma_array_type};
use crate::encoder::halfpel::HalfPel;
use crate::encoder::nal::build_nal_unit;
use crate::encoder::slice::{
    CabacSliceParams, FieldPicSignal, IdrSliceHeaderConfig, PSliceHeaderConfig,
    write_idr_i_slice_header, write_p_slice_header,
};
use crate::encoder::{
    EncodedFrameRef, EncodedIdr, EncodedP, Encoder, FrameRefPartitionMv, ScalingMatrixMode,
    YuvFrame,
};
use crate::nal::NalUnitType;
use crate::transform::qp_y_to_qp_c;

/// What the slice-data loop returns.
struct Coded {
    /// Slice data appended to the header bytes (RBSP, trailing bits
    /// included).
    rbsp: Vec<u8>,
    rec_y: Vec<u8>,
    rec_u: Vec<u8>,
    rec_v: Vec<u8>,
    grid: Vec<MbInfo>,
}

impl Encoder {
    /// Whether the shared core codes this configuration: 8-bit 4:2:0
    /// or 4:0:0 frames, flat scaling, 4x4 transform, default
    /// prediction weights.
    pub(crate) fn uni_supported(&self) -> bool {
        let c = &self.cfg;
        c.chroma_format_idc <= 1
            && c.colour_plane_id.is_none()
            && matches!(c.scaling_matrix, ScalingMatrixMode::Flat)
            && !c.transform_8x8
            && !c.explicit_weighted_pred
            && c.table_8_10_cy_offset == 0
            && c.bit_depth_chroma_minus8 == 0
    }

    /// Table A-1 `MaxVmvR` (and the §A.3.1 horizontal range) for the
    /// configured level, in quarter samples, kept one sample inside.
    fn uni_mv_limit(&self) -> (i32, i32) {
        let v = match self.cfg.level_idc {
            0..=10 => 63,
            11..=20 => 127,
            21..=30 => 255,
            _ => 511,
        };
        (4 * 2047, 4 * v)
    }

    /// Slice data of one picture. `sw` holds the slice header.
    #[allow(clippy::too_many_arguments)]
    fn uni_slice(
        &self,
        frame: &YuvFrame<'_>,
        refs: &[RefPic<'_>],
        prev_src_y: &[u8],
        temporal: &[Mv],
        mut sw: BitWriter,
        frame_qp: i32,
        row_budget_bits: Option<u64>,
        cabac_on: bool,
        effort: u8,
    ) -> Coded {
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        let (w_mbs, h_mbs) = (w / 16, h / 16);
        // What the decisions treat as visible: the cropped picture,
        // except that a last macroblock column / row showing fewer
        // than 8 samples counts 8 (replicated ones included). The
        // distortion of a macroblock is summed over its visible
        // samples and weighed against whole bits; a sliver of one or
        // two samples would otherwise never be worth a coefficient.
        let counted = |coded: usize, crop: usize| {
            let vis = coded - crop;
            if (1..8).contains(&(vis % 16)) {
                vis - vis % 16 + 8
            } else {
                vis
            }
        };
        let (vis_w, vis_h) = (
            counted(w, self.cfg.crop_right as usize),
            counted(h, self.cfg.crop_bottom as usize),
        );
        // Per-macroblock quantiser offsets (adaptive quantisation).
        let aq = (self.cfg.aq_strength > 0.0).then(|| {
            super::adapt::offsets(
                &super::adapt::activity(frame.y, w, h, vis_w, vis_h),
                self.cfg.aq_strength,
            )
        });
        let mono = self.cfg.chroma_format_idc == 0;
        let sx = Syntax {
            is_p: !refs.is_empty(),
            nrefs: refs.len(),
            mono,
        };
        let is_p = sx.is_p;
        let chroma_len = if mono { 0 } else { w * h / 4 };
        let mut pic = Pic {
            src_y: frame.y,
            src_u: frame.u,
            src_v: frame.v,
            w,
            h,
            w_mbs,
            vis_w,
            vis_h,
            rec_y: vec![0u8; w * h],
            rec_u: vec![0u8; chroma_len],
            rec_v: vec![0u8; chroma_len],
            refs,
            prev_src_y,
            temporal,
            effort,
            mv_limit: self.uni_mv_limit(),
            mono,
        };
        let mut grid = vec![MbInfo::blank(frame_qp as u8); w_mbs * h_mbs];
        let mut cab = cabac_on.then(|| {
            // §7.3.4 — cabac_alignment_one_bit.
            while !sw.byte_aligned() {
                sw.u(1, 1);
            }
            CabacSlice::new(is_p, frame_qp)
        });
        let mut chain_qp = frame_qp as u8;
        let mut want_qp = frame_qp;
        let mut pending_skip = 0u32;
        for mb_y in 0..h_mbs {
            // Row-level QP modulation against the slice budget (rate
            // controlled sessions): compare the bits spent with the
            // pro-rata share, react by up to +2 / −1 per row inside
            // frame_qp −2..+6; undershoot is trusted only once 60 % of
            // the slice proved cheap.
            if let Some(budget) = row_budget_bits
                && mb_y > 0
                && budget > 0
            {
                let frac = mb_y as f64 / h_mbs as f64;
                let spent = sw.bits_emitted() + cab.as_ref().map_or(0, |c| c.enc.bits_emitted());
                let ratio = (spent as f64).max(1.0) / (budget as f64 * frac).max(1.0);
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
            let row_q = (Quant::new(want_qp), Quant::new(qp_y_to_qp_c(want_qp, 0)));
            for mb_x in 0..w_mbs {
                let i = mb_y * w_mbs + mb_x;
                // §7.4.5 — mb_qp_delta reaches −26..=25 from QP_Y,PRED.
                let mb_q = aq.as_ref().and_then(|aq| {
                    let chain = i32::from(chain_qp);
                    let qp = (want_qp + i32::from(aq[i]))
                        .clamp(0, 51)
                        .clamp(chain - 26, chain + 25);
                    (qp != want_qp).then(|| (Quant::new(qp), Quant::new(qp_y_to_qp_c(qp, 0))))
                });
                let (q, qc) = mb_q.as_ref().map_or((&row_q.0, &row_q.1), |p| (&p.0, &p.1));
                let mb = pic.analyse(&grid, mb_x, mb_y, q, qc, chain_qp, is_p);
                let nb = Nb::at(&grid, w_mbs, mb_x, mb_y);
                let last = i + 1 == w_mbs * h_mbs;
                match &mut cab {
                    Some(st) => cabac::write_mb(st, &mb, &nb, sx, last),
                    None => {
                        if mb.info.class == Class::Skip {
                            pending_skip += 1;
                        } else {
                            if is_p {
                                sw.ue(pending_skip);
                                pending_skip = 0;
                            }
                            cavlc::write_mb(&mut sw, &mb, &nb, sx);
                        }
                    }
                }
                chain_qp = mb.info.qp;
                grid[i] = mb.info;
            }
        }
        let rbsp = match cab {
            Some(st) => {
                let mut bytes = sw.into_bytes();
                bytes.extend_from_slice(&st.enc.finish());
                bytes
            }
            None => {
                if pending_skip > 0 {
                    sw.ue(pending_skip);
                }
                sw.rbsp_trailing_bits();
                sw.into_bytes()
            }
        };
        let Pic {
            mut rec_y,
            mut rec_u,
            mut rec_v,
            ..
        } = pic;
        // §8.7 — deblock the finished picture.
        let ids: Vec<i32> = refs.iter().map(|r| r.id).collect();
        let dbl: Vec<MbDeblockInfo> = grid.iter().map(|m| deblock_info(m, &ids)).collect();
        let (cw, ch) = if mono { (0, 0) } else { (w / 2, h / 2) };
        deblock_recon_with_chroma_array_type(
            w as u32,
            h as u32,
            cw as u32,
            ch as u32,
            &mut rec_y,
            &mut rec_u,
            &mut rec_v,
            &dbl,
            0,
            w_mbs as u32,
            h_mbs as u32,
            self.cfg.chroma_format_idc,
        );
        Coded {
            rbsp,
            rec_y,
            rec_u,
            rec_v,
            grid,
        }
    }

    /// IDR picture through the shared core (SPS + PPS + slice).
    pub(crate) fn uni_idr(
        &self,
        frame: &YuvFrame<'_>,
        frame_qp: i32,
        row_budget_bits: Option<u64>,
        cabac_on: bool,
        effort: u8,
    ) -> EncodedIdr {
        assert!((0..=51).contains(&frame_qp), "frame_qp out of 0..=51");
        assert_eq!(
            (frame.width, frame.height),
            (self.cfg.width, self.cfg.height)
        );
        let (sps, pps) = self.parameter_sets(cabac_on);
        let mut stream = build_nal_unit(3, NalUnitType::Sps, &sps);
        stream.extend_from_slice(&build_nal_unit(3, NalUnitType::Pps, &pps));
        let mut sw = BitWriter::new();
        write_idr_i_slice_header(
            &mut sw,
            &IdrSliceHeaderConfig {
                first_mb_in_slice: 0,
                slice_type_raw: 7,
                pic_parameter_set_id: 0,
                colour_plane_id: None,
                frame_num: 0,
                frame_num_bits: 8,
                idr_pic_id: self.idr_pic_id,
                pic_order_cnt_lsb: 0,
                poc_lsb_bits: 8,
                slice_qp_delta: frame_qp - self.cfg.qp,
                disable_deblocking_filter_idc: 0,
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
        let c = self.uni_slice(
            frame,
            &[],
            &[],
            &[],
            sw,
            frame_qp,
            row_budget_bits,
            cabac_on,
            effort,
        );
        stream.extend_from_slice(&build_nal_unit(3, NalUnitType::SliceIdr, &c.rbsp));
        let i4x4 = c.grid.iter().filter(|m| m.class == Class::I4).count() as u32;
        EncodedIdr::new(
            stream,
            c.rec_y,
            c.rec_u,
            c.rec_v,
            self.cfg.width,
            self.cfg.height,
            partition_mvs(&c.grid),
            0,
            i4x4,
        )
    }

    /// P picture through the shared core (slice NAL only). `refs` is
    /// RefPicList0: the reference pictures, most recent first
    /// (§8.2.4.2.1), with their interpolated luma planes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn uni_p(
        &self,
        frame: &YuvFrame<'_>,
        refs: &[(EncodedFrameRef<'_>, &HalfPel)],
        prev_src_y: &[u8],
        frame_num: u32,
        pic_order_cnt_lsb: u32,
        frame_qp: i32,
        row_budget_bits: Option<u64>,
        cabac_on: bool,
        effort: u8,
    ) -> EncodedP {
        assert!((0..=51).contains(&frame_qp), "frame_qp out of 0..=51");
        assert_eq!(
            (frame.width, frame.height),
            (self.cfg.width, self.cfg.height)
        );
        assert!(!refs.is_empty() && refs.len() <= 16);
        let prev = &refs[0].0;
        assert_eq!((prev.width, prev.height), (self.cfg.width, self.cfg.height));
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        let mut sw = BitWriter::new();
        write_p_slice_header(
            &mut sw,
            &PSliceHeaderConfig {
                first_mb_in_slice: 0,
                slice_type_raw: 5,
                pic_parameter_set_id: 0,
                colour_plane_id: None,
                frame_num,
                frame_num_bits: 8,
                pic_order_cnt_lsb,
                poc_lsb_bits: 8,
                slice_qp_delta: frame_qp - self.cfg.qp,
                disable_deblocking_filter_idc: 0,
                slice_alpha_c0_offset_div2: 0,
                slice_beta_offset_div2: 0,
                nal_ref_idc: 2,
                cabac: cabac_on.then_some(CabacSliceParams { cabac_init_idc: 0 }),
                field: FieldPicSignal::FrameMbsOnly,
                rplm_l0: &[],
                mmco: &[],
                pred_weight_table: None,
                // The PPS default is one active reference.
                num_ref_idx_l0_active_minus1: (refs.len() > 1).then_some(refs.len() as u32 - 1),
                redundant_pic_cnt: None,
                slice_group_change_cycle: None,
            },
        );
        let list: Vec<RefPic<'_>> = refs
            .iter()
            .map(|(f, hp)| RefPic {
                hp,
                u: f.recon_u,
                v: f.recon_v,
                w,
                h,
                id: f.pic_order_cnt,
            })
            .collect();
        let temporal: Vec<Mv> = prev.partition_mvs.iter().map(|p| p.mv_l0).collect();
        let c = self.uni_slice(
            frame,
            &list,
            prev_src_y,
            &temporal,
            sw,
            frame_qp,
            row_budget_bits,
            cabac_on,
            effort,
        );
        let mut out = EncodedP::new(
            build_nal_unit(2, NalUnitType::SliceNonIdr, &c.rbsp),
            c.rec_y,
            c.rec_u,
            c.rec_v,
            self.cfg.width,
            self.cfg.height,
            frame_num,
            pic_order_cnt_lsb,
            partition_mvs(&c.grid),
            0,
            None,
        );
        out.skipped_mb_count = c.grid.iter().filter(|m| m.class == Class::Skip).count() as u32;
        out
    }
}

/// Per-8x8 motion of a coded picture, as later B pictures read it
/// for §8.4.1.2 direct prediction (corner blocks, as under
/// `direct_8x8_inference_flag`).
fn partition_mvs(grid: &[MbInfo]) -> Vec<FrameRefPartitionMv> {
    let mut out = Vec::with_capacity(grid.len() * 4);
    for m in grid {
        for (part, corner) in [0usize, 3, 12, 15].into_iter().enumerate() {
            out.push(if m.is_intra() {
                FrameRefPartitionMv {
                    mv_l0: (0, 0),
                    ref_idx_l0: -1,
                    is_intra: true,
                }
            } else {
                FrameRefPartitionMv {
                    mv_l0: m.mv[corner],
                    ref_idx_l0: m.refi[part],
                    is_intra: false,
                }
            });
        }
    }
    out
}

/// §8.7 inputs of one macroblock.
fn deblock_info(m: &MbInfo, ref_ids: &[i32]) -> MbDeblockInfo {
    let mut d = MbDeblockInfo {
        is_intra: m.is_intra(),
        qp_y: i32::from(m.qp),
        is_intra_4x4: m.class == Class::I4,
        ..Default::default()
    };
    for blk in 0..16 {
        let r = BLK_Y[blk] * 4 + BLK_X[blk];
        if m.nz[r] != 0 {
            d.luma_nonzero_4x4 |= 1 << blk;
        }
        d.mv_l0[blk] = m.mv[r];
    }
    for plane in 0..2 {
        for blk in 0..4 {
            if m.nzc[plane][blk] != 0 {
                d.chroma_nonzero_4x4 |= 1 << (plane * 8 + blk);
            }
        }
    }
    if !m.is_intra() {
        d.ref_idx_l0 = m.refi;
        for k in 0..4 {
            d.ref_poc_l0[k] = ref_ids[m.refi[k] as usize];
        }
    }
    d
}

/// Interpolated luma planes of a reference picture for
/// [`Encoder::uni_p`].
pub(crate) fn interpolate(recon_y: &[u8], w: usize, h: usize, threads: usize) -> HalfPel {
    HalfPel::new(recon_y, w, w, h, super::search::REF_PAD, threads.max(1))
}
