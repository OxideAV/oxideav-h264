//! Picture drivers of the shared core: IDR, P and B pictures of the
//! 8-bit 4:2:0 / 4:0:0 frame encoder, CAVLC or CABAC.

use super::cabac::CabacSlice;
use super::decide::Pic;
use super::resid::Quant;
use super::search::RefPic;
use super::{BLK_X, BLK_Y, Class, Kind, MbCode, MbInfo, Mv, Nb, Syntax, cabac, cavlc};
use crate::encoder::bitstream::BitWriter;
use crate::encoder::deblock::{MbDeblockInfo, deblock_recon_with_chroma_array_type};
use crate::encoder::halfpel::HalfPel;
use crate::encoder::nal::build_nal_unit;
use crate::encoder::slice::{
    BSliceHeaderConfig, CabacSliceParams, FieldPicSignal, IdrSliceHeaderConfig, PSliceHeaderConfig,
    write_b_slice_header, write_idr_i_slice_header, write_p_slice_header,
};
use crate::encoder::{
    EncodedB, EncodedFrameRef, EncodedIdr, EncodedP, Encoder, FrameRefPartitionMv,
    ScalingMatrixMode, YuvFrame,
};
use crate::nal::NalUnitType;
use crate::transform::qp_y_to_qp_c;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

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

/// One analysed macroblock row.
struct RowOut {
    mbs: Vec<MbCode>,
    /// Its unfiltered reconstruction: 16 luma lines, 8 chroma lines.
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

/// What a macroblock row publishes for the row below while it is
/// analysed: its macroblock records and its bottom sample line, and
/// how many macroblocks of both are there.
struct RowShared {
    done: Mutex<usize>,
    more: Condvar,
    infos: Vec<OnceLock<MbInfo>>,
    bottom_y: Vec<AtomicU8>,
    bottom_u: Vec<AtomicU8>,
    bottom_v: Vec<AtomicU8>,
}

impl RowShared {
    fn new(w_mbs: usize, w: usize, cw: usize) -> Self {
        Self {
            done: Mutex::new(0),
            more: Condvar::new(),
            infos: (0..w_mbs).map(|_| OnceLock::new()).collect(),
            bottom_y: (0..w).map(|_| AtomicU8::new(0)).collect(),
            bottom_u: (0..cw).map(|_| AtomicU8::new(0)).collect(),
            bottom_v: (0..cw).map(|_| AtomicU8::new(0)).collect(),
        }
    }

    /// Block until at least `need` macroblocks are published; returns
    /// how many are.
    fn wait_for(&self, need: usize) -> usize {
        let mut done = self.done.lock().expect("row state");
        while *done < need {
            done = self.more.wait(done).expect("row state");
        }
        *done
    }

    /// Announce that `count` macroblocks are published.
    fn advance(&self, count: usize) {
        *self.done.lock().expect("row state") = count;
        self.more.notify_all();
    }
}

/// What a slice is coded from.
#[derive(Clone, Copy)]
struct Job<'a> {
    frame: &'a YuvFrame<'a>,
    kind: Kind,
    /// RefPicList0 / RefPicList1.
    refs: &'a [RefPic<'a>],
    refs1: &'a [RefPic<'a>],
    /// Source luma of the picture `refs[0]` was coded from (P; may be
    /// empty).
    prev_src_y: &'a [u8],
    /// Start vectors: four per macroblock.
    temporal: &'a [Mv],
    /// B: `colZeroFlag` per 8x8 quadrant.
    col_zero: &'a [bool],
    /// B: display distances to the two reference pictures.
    dist: (i32, i32),
    frame_qp: i32,
    row_budget_bits: Option<u64>,
    cabac_on: bool,
    effort: u8,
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
    fn uni_slice(&self, job: &Job<'_>, mut sw: BitWriter) -> Coded {
        let Job {
            frame,
            kind,
            refs,
            refs1,
            prev_src_y,
            temporal,
            col_zero,
            dist,
            frame_qp,
            row_budget_bits,
            cabac_on,
            effort,
        } = *job;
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
            kind,
            nrefs: refs.len(),
            mono,
            t8: self.cfg.transform_8x8,
        };
        let (cw, ch) = if mono { (0, 0) } else { (w / 2, h / 2) };
        let transform_8x8 = self.cfg.transform_8x8;
        let mv_limit = self.uni_mv_limit();
        let shared: Vec<RowShared> = (0..h_mbs).map(|_| RowShared::new(w_mbs, w, cw)).collect();

        // Analysis of one macroblock row at the row quantiser
        // `want_qp`; `start_chain` is QP_Y,PRED of its first macroblock
        // as the decisions see it. The row reads the row above — its
        // macroblock records and its bottom sample line — as that row
        // publishes them, and publishes its own.
        let analyse_row = |mb_y: usize, want_qp: i32, start_chain: u8| -> RowOut {
            let top = mb_y > 0;
            let lines = if top { 32 } else { 16 };
            let mut pic = Pic {
                src_y: frame.y,
                src_u: frame.u,
                src_v: frame.v,
                w,
                h,
                w_mbs,
                vis_w,
                vis_h,
                rec_y: vec![0u8; lines * w],
                rec_u: vec![0u8; lines / 2 * cw],
                rec_v: vec![0u8; lines / 2 * cw],
                kind,
                refs,
                refs1,
                col_zero,
                dist,
                prev_src_y,
                temporal,
                effort,
                t8: transform_8x8,
                mv_limit,
                mono,
            };
            let row_q = (Quant::new(want_qp), Quant::new(qp_y_to_qp_c(want_qp, 0)));
            let mut above = vec![MbInfo::blank(0); if top { w_mbs } else { 0 }];
            // Macroblocks of the row above taken over so far.
            let mut have = 0usize;
            let mut cur: Vec<MbInfo> = Vec::with_capacity(w_mbs);
            let mut mbs: Vec<MbCode> = Vec::with_capacity(w_mbs);
            let mut chain_qp = start_chain;
            let me = &shared[mb_y];
            for mb_x in 0..w_mbs {
                // The neighbours above reach one macroblock to the
                // right (§6.4.9 mbAddrC).
                let need = (mb_x + 2).min(w_mbs);
                if top && have < need {
                    let up = &shared[mb_y - 1];
                    let avail = up.wait_for(need);
                    for (x, slot) in above.iter_mut().enumerate().take(avail).skip(have) {
                        *slot = *up.infos[x].get().expect("published macroblock");
                    }
                    for c in have * 16..avail * 16 {
                        pic.rec_y[15 * w + c] = up.bottom_y[c].load(Ordering::Relaxed);
                    }
                    if !mono {
                        for c in have * 8..avail * 8 {
                            pic.rec_u[7 * cw + c] = up.bottom_u[c].load(Ordering::Relaxed);
                            pic.rec_v[7 * cw + c] = up.bottom_v[c].load(Ordering::Relaxed);
                        }
                    }
                    have = avail;
                }
                // §7.4.5 — mb_qp_delta reaches −26..=25 from QP_Y,PRED.
                let mb_q = aq.as_ref().and_then(|aq| {
                    let chain = i32::from(chain_qp);
                    let qp = (want_qp + i32::from(aq[mb_y * w_mbs + mb_x]))
                        .clamp(0, 51)
                        .clamp(chain - 26, chain + 25);
                    (qp != want_qp).then(|| (Quant::new(qp), Quant::new(qp_y_to_qp_c(qp, 0))))
                });
                let (q, qc) = mb_q.as_ref().map_or((&row_q.0, &row_q.1), |p| (&p.0, &p.1));
                let nb = Nb::rows(top.then_some(&above[..]), &cur, mb_x);
                let mb = pic.analyse(nb, mb_x, mb_y, q, qc, chain_qp);
                chain_qp = mb.info.qp;
                cur.push(mb.info);
                // Publish the macroblock for the row below.
                let _ = me.infos[mb_x].set(mb.info);
                let line = (lines - 1) * w + mb_x * 16;
                for c in 0..16 {
                    me.bottom_y[mb_x * 16 + c].store(pic.rec_y[line + c], Ordering::Relaxed);
                }
                if !mono {
                    let line = (lines / 2 - 1) * cw + mb_x * 8;
                    for c in 0..8 {
                        me.bottom_u[mb_x * 8 + c].store(pic.rec_u[line + c], Ordering::Relaxed);
                        me.bottom_v[mb_x * 8 + c].store(pic.rec_v[line + c], Ordering::Relaxed);
                    }
                }
                me.advance(mb_x + 1);
                mbs.push(mb);
            }
            let own = lines - 16;
            RowOut {
                mbs,
                y: pic.rec_y[own * w..].to_vec(),
                u: pic.rec_u[own / 2 * cw..].to_vec(),
                v: pic.rec_v[own / 2 * cw..].to_vec(),
            }
        };

        let mut rec_y = vec![0u8; w * h];
        let mut rec_u = vec![0u8; cw * ch];
        let mut rec_v = vec![0u8; cw * ch];
        let mut grid = vec![MbInfo::blank(frame_qp as u8); w_mbs * h_mbs];
        let mut cab = cabac_on.then(|| {
            // §7.3.4 — cabac_alignment_one_bit.
            while !sw.byte_aligned() {
                sw.u(1, 1);
            }
            CabacSlice::new(kind, frame_qp)
        });
        let mut chain_qp = frame_qp as u8;
        let mut pending_skip = 0u32;
        // Take a finished row: the true QP_Y,PRED chain (§7.4.5) —
        // a macroblock without mb_qp_delta has the QP of the one
        // before it in decoding order, the others code their distance
        // to it —, the reconstruction, the syntax.
        let mut commit_row =
            |mb_y: usize, mut row: RowOut, sw: &mut BitWriter, cab: &mut Option<CabacSlice>| {
                rec_y[mb_y * 16 * w..][..16 * w].copy_from_slice(&row.y);
                if !mono {
                    rec_u[mb_y * 8 * cw..][..8 * cw].copy_from_slice(&row.u);
                    rec_v[mb_y * 8 * cw..][..8 * cw].copy_from_slice(&row.v);
                }
                for (mb_x, mb) in row.mbs.iter_mut().enumerate() {
                    let i = mb_y * w_mbs + mb_x;
                    let info = &mut mb.info;
                    if info.has_qp_delta() {
                        info.qp_delta = (i32::from(info.qp) - i32::from(chain_qp)) as i8;
                    } else {
                        info.qp = chain_qp;
                        info.qp_delta = 0;
                    }
                    chain_qp = info.qp;
                    let nb = Nb::at(&grid, w_mbs, mb_x, mb_y);
                    let last = i + 1 == w_mbs * h_mbs;
                    match cab {
                        Some(st) => cabac::write_mb(st, mb, &nb, sx, last),
                        None => {
                            if mb.info.class == Class::Skip {
                                pending_skip += 1;
                            } else {
                                if kind != Kind::I {
                                    sw.ue(pending_skip);
                                    pending_skip = 0;
                                }
                                cavlc::write_mb(sw, mb, &nb, sx);
                            }
                        }
                    }
                    grid[i] = mb.info;
                }
                chain_qp
            };

        match row_budget_bits.filter(|&b| b > 0) {
            // Rate-controlled picture: the rows in sequence, each at
            // a quantiser chosen from the bits spent on those before.
            Some(budget) => {
                let mut want_qp = frame_qp;
                let mut chain = frame_qp as u8;
                for mb_y in 0..h_mbs {
                    // Row-level QP modulation against the slice
                    // budget: compare the bits spent with the pro-rata
                    // share, react by up to +2 / −1 per row inside
                    // frame_qp −2..+6; undershoot is trusted only once
                    // 60 % of the slice proved cheap.
                    if mb_y > 0 {
                        let frac = mb_y as f64 / h_mbs as f64;
                        let spent =
                            sw.bits_emitted() + cab.as_ref().map_or(0, |c| c.enc.bits_emitted());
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
                    let row = analyse_row(mb_y, want_qp, chain);
                    chain = commit_row(mb_y, row, &mut sw, &mut cab);
                }
            }
            // Otherwise the rows are analysed as a wavefront on the
            // worker budget — a row needs the row above only up to one
            // macroblock to its right — and written afterwards. Every
            // row starts its decisions from the picture QP as
            // QP_Y,PRED, whatever the budget, so the stream does not
            // depend on it.
            None => {
                let start = frame_qp as u8;
                let workers = self.cfg.threads.clamp(1, h_mbs.max(1));
                let mut rows: Vec<Option<RowOut>> = (0..h_mbs).map(|_| None).collect();
                if workers <= 1 {
                    for (mb_y, slot) in rows.iter_mut().enumerate() {
                        *slot = Some(analyse_row(mb_y, frame_qp, start));
                    }
                } else {
                    // Rows are claimed in order, so the row above a
                    // claimed row is always in progress or finished.
                    let next = AtomicUsize::new(0);
                    let work = || {
                        let mut done = Vec::new();
                        loop {
                            let mb_y = next.fetch_add(1, Ordering::Relaxed);
                            if mb_y >= h_mbs {
                                break;
                            }
                            done.push((mb_y, analyse_row(mb_y, frame_qp, start)));
                        }
                        done
                    };
                    let done: Vec<(usize, RowOut)> = std::thread::scope(|s| {
                        let handles: Vec<_> = (1..workers).map(|_| s.spawn(work)).collect();
                        let mut all = work();
                        for h in handles {
                            all.extend(h.join().expect("row worker"));
                        }
                        all
                    });
                    for (mb_y, row) in done {
                        rows[mb_y] = Some(row);
                    }
                }
                for (mb_y, row) in rows.into_iter().enumerate() {
                    commit_row(mb_y, row.expect("every row analysed"), &mut sw, &mut cab);
                }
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
        // §8.7 — deblock the finished picture.
        let ids: [Vec<i32>; 2] = [
            refs.iter().map(|r| r.id).collect(),
            refs1.iter().map(|r| r.id).collect(),
        ];
        let dbl: Vec<MbDeblockInfo> = grid.iter().map(|m| deblock_info(m, &ids)).collect();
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
            &Job {
                frame,
                kind: Kind::I,
                refs: &[],
                refs1: &[],
                prev_src_y: &[],
                temporal: &[],
                col_zero: &[],
                dist: (0, 0),
                frame_qp,
                row_budget_bits,
                cabac_on,
                effort,
            },
            sw,
        );
        stream.extend_from_slice(&build_nal_unit(3, NalUnitType::SliceIdr, &c.rbsp));
        let i4x4 = c.grid.iter().filter(|m| m.class == Class::I4).count() as u32;
        let t8 = c.grid.iter().filter(|m| m.t8).count() as u32;
        EncodedIdr::new(
            stream,
            c.rec_y,
            c.rec_u,
            c.rec_v,
            self.cfg.width,
            self.cfg.height,
            partition_mvs(&c.grid),
            t8,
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
        let list: Vec<RefPic<'_>> = refs.iter().map(|(f, hp)| ref_pic(f, hp, w, h)).collect();
        let temporal: Vec<Mv> = prev.partition_mvs.iter().map(|p| p.mv_l0).collect();
        let c = self.uni_slice(
            &Job {
                frame,
                kind: Kind::P,
                refs: &list,
                refs1: &[],
                prev_src_y,
                temporal: &temporal,
                col_zero: &[],
                dist: (0, 0),
                frame_qp,
                row_budget_bits,
                cabac_on,
                effort,
            },
            sw,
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
            c.grid.iter().filter(|m| m.t8).count() as u32,
            None,
        );
        out.skipped_mb_count = c.grid.iter().filter(|m| m.class == Class::Skip).count() as u32;
        out
    }
}

impl Encoder {
    /// Non-reference B picture through the shared core (slice NAL
    /// only): `l0` is RefPicList0[0] (the anchor before it in display
    /// order), `l1` RefPicList1[0] (the anchor after it), each with
    /// its interpolated luma planes; `dist` the display distances
    /// (pictures) from `l0` to this picture and from it to `l1`.
    /// Direct prediction is spatial (§8.4.1.2.2), bi-prediction the
    /// default mean (§8.4.2.3.1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn uni_b(
        &self,
        frame: &YuvFrame<'_>,
        l0: (EncodedFrameRef<'_>, &HalfPel),
        l1: (EncodedFrameRef<'_>, &HalfPel),
        dist: (i32, i32),
        frame_num: u32,
        pic_order_cnt_lsb: u32,
        frame_qp: i32,
        row_budget_bits: Option<u64>,
        cabac_on: bool,
        effort: u8,
    ) -> EncodedB {
        assert!((0..=51).contains(&frame_qp), "frame_qp out of 0..=51");
        assert_eq!(
            (frame.width, frame.height),
            (self.cfg.width, self.cfg.height)
        );
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        let mut sw = BitWriter::new();
        write_b_slice_header(
            &mut sw,
            &BSliceHeaderConfig {
                first_mb_in_slice: 0,
                slice_type_raw: 6,
                pic_parameter_set_id: 0,
                colour_plane_id: None,
                frame_num,
                frame_num_bits: 8,
                pic_order_cnt_lsb,
                poc_lsb_bits: 8,
                direct_spatial_mv_pred_flag: true,
                slice_qp_delta: frame_qp - self.cfg.qp,
                disable_deblocking_filter_idc: 0,
                slice_alpha_c0_offset_div2: 0,
                slice_beta_offset_div2: 0,
                nal_ref_idc: 0,
                pred_weight_table: None,
                cabac: cabac_on.then_some(CabacSliceParams { cabac_init_idc: 0 }),
                field: FieldPicSignal::FrameMbsOnly,
            },
        );
        let (list0, list1) = ([ref_pic(&l0.0, l0.1, w, h)], [ref_pic(&l1.0, l1.1, w, h)]);
        // §8.4.1.2.2 — colZeroFlag: the co-located block of the
        // list-1 picture (a short-term reference) refers to its
        // reference index 0 with a vector within ±1.
        let col = l1.0.partition_mvs;
        let col_zero: Vec<bool> = col
            .iter()
            .map(|p| {
                !p.is_intra && p.ref_idx_l0 == 0 && p.mv_l0.0.abs() <= 1 && p.mv_l0.1.abs() <= 1
            })
            .collect();
        // Start vectors: the co-located motion where it spans the two
        // anchors.
        let temporal: Vec<Mv> = col
            .iter()
            .map(|p| {
                if !p.is_intra && p.ref_idx_l0 == 0 {
                    p.mv_l0
                } else {
                    (0, 0)
                }
            })
            .collect();
        let c = self.uni_slice(
            &Job {
                frame,
                kind: Kind::B,
                refs: &list0,
                refs1: &list1,
                prev_src_y: &[],
                temporal: &temporal,
                col_zero: &col_zero,
                dist,
                frame_qp,
                row_budget_bits,
                cabac_on,
                effort,
            },
            sw,
        );
        EncodedB::new(
            build_nal_unit(0, NalUnitType::SliceNonIdr, &c.rbsp),
            c.rec_y,
            c.rec_u,
            c.rec_v,
            self.cfg.width,
            self.cfg.height,
            frame_num,
            pic_order_cnt_lsb,
            partition_mvs(&c.grid),
            c.grid.iter().filter(|m| m.t8).count() as u32,
        )
    }
}

/// A coded picture as a reference of the motion search.
fn ref_pic<'a>(f: &EncodedFrameRef<'a>, hp: &'a HalfPel, w: usize, h: usize) -> RefPic<'a> {
    RefPic {
        hp,
        u: f.recon_u,
        v: f.recon_v,
        w,
        h,
        id: f.pic_order_cnt,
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
                    mv_l0: m.mv[0][corner],
                    ref_idx_l0: m.refi[0][part],
                    is_intra: false,
                }
            });
        }
    }
    out
}

/// §8.7 inputs of one macroblock.
fn deblock_info(m: &MbInfo, ref_ids: &[Vec<i32>; 2]) -> MbDeblockInfo {
    let mut d = MbDeblockInfo {
        is_intra: m.is_intra(),
        qp_y: i32::from(m.qp),
        is_intra_4x4: m.class == Class::I4,
        transform_size_8x8_flag: m.t8,
        ..Default::default()
    };
    for blk in 0..16 {
        let r = BLK_Y[blk] * 4 + BLK_X[blk];
        // §8.7.2.1 — with the 8x8 transform the coefficients of a
        // sample's block are those of its 8x8 block.
        let coded = if m.t8 {
            (blk / 4 * 4..blk / 4 * 4 + 4).any(|b| m.nz[BLK_Y[b] * 4 + BLK_X[b]] != 0)
        } else {
            m.nz[r] != 0
        };
        if coded {
            d.luma_nonzero_4x4 |= 1 << blk;
        }
        d.mv_l0[blk] = m.mv[0][r];
        d.mv_l1[blk] = m.mv[1][r];
    }
    for plane in 0..2 {
        for blk in 0..4 {
            if m.nzc[plane][blk] != 0 {
                d.chroma_nonzero_4x4 |= 1 << (plane * 8 + blk);
            }
        }
    }
    if !m.is_intra() {
        d.ref_idx_l0 = m.refi[0];
        d.ref_idx_l1 = m.refi[1];
        for k in 0..4 {
            if m.refi[0][k] >= 0 {
                d.ref_poc_l0[k] = ref_ids[0][m.refi[0][k] as usize];
            }
            if m.refi[1][k] >= 0 {
                d.ref_poc_l1[k] = ref_ids[1][m.refi[1][k] as usize];
            }
        }
    }
    d
}

/// Interpolated luma planes of a reference picture for
/// [`Encoder::uni_p`].
pub(crate) fn interpolate(recon_y: &[u8], w: usize, h: usize, threads: usize) -> HalfPel {
    HalfPel::new(recon_y, w, w, h, super::search::REF_PAD, threads.max(1))
}
