//! CABAC macroblock layer (§7.3.5 with the §9.3 binarisations) for a
//! decided [`MbCode`].

use super::cavlc::i16_mb_type;
use super::{
    BLK_X, BLK_Y, Class, DIR_DIRECT, DIR_L0, DIR_L1, Kind, MbCode, MbInfo, Nb, Part, Syntax,
    b_mb_type, b_sub_mb_type, partitions, predicted_i4_mode,
};
use crate::cabac_ctx::{BlockType, CabacContexts, MvdComponent, NeighbourCtx, SliceKind};
use crate::encoder::cabac_engine::CabacEncoder;
use crate::encoder::cabac_syntax::{
    encode_coded_block_pattern, encode_end_of_slice_flag, encode_intra_chroma_pred_mode,
    encode_mb_qp_delta, encode_mb_skip_flag, encode_mb_type_b, encode_mb_type_i, encode_mb_type_p,
    encode_mvd_lx, encode_prev_intra_pred_mode_flag, encode_ref_idx_lx, encode_rem_intra_pred_mode,
    encode_residual_block_cabac, encode_sub_mb_type_b, encode_sub_mb_type_p,
    encode_transform_size_8x8_flag,
};

/// Arithmetic coder state of one slice.
pub(crate) struct CabacSlice {
    pub enc: CabacEncoder,
    pub ctxs: CabacContexts,
    /// §9.3.3.1.1.5 — the previous macroblock in decoding order coded
    /// a non-zero `mb_qp_delta`.
    prev_qp_delta_nonzero: bool,
}

impl CabacSlice {
    pub(crate) fn new(kind: Kind, slice_qp: i32) -> Self {
        let ctxs = match kind {
            Kind::I => CabacContexts::init(SliceKind::I, None, slice_qp),
            Kind::P => CabacContexts::init(SliceKind::P, Some(0), slice_qp),
            Kind::B => CabacContexts::init(SliceKind::B, Some(0), slice_qp),
        }
        .expect("slice QP in range");
        Self {
            enc: CabacEncoder::new(),
            ctxs,
            prev_qp_delta_nonzero: false,
        }
    }
}

/// The macroblock-level neighbour facts of §9.3.3.1.1.
fn neighbour_ctx(nb: &Nb<'_>) -> NeighbourCtx {
    let mut n = NeighbourCtx::default();
    if let Some(m) = nb.left {
        n.available_left = true;
        n.mb_skip_flag_left = m.class == Class::Skip;
        n.left_is_p_or_b_skip = m.class == Class::Skip;
        n.left_is_i_nxn = matches!(m.class, Class::I4 | Class::I8);
        n.left_transform_8x8 = m.t8;
        n.left_is_b_skip_or_direct = matches!(m.class, Class::Skip | Class::Direct);
        n.left_inter = !m.is_intra();
        n.left_intra_chroma_pred_mode_nonzero = m.is_intra() && m.chroma_mode != 0;
        n.left_cbp_luma = m.cbp_luma;
        n.left_cbp_chroma = m.cbp_chroma;
    }
    if let Some(m) = nb.top {
        n.available_above = true;
        n.mb_skip_flag_above = m.class == Class::Skip;
        n.above_is_p_or_b_skip = m.class == Class::Skip;
        n.above_is_i_nxn = matches!(m.class, Class::I4 | Class::I8);
        n.above_transform_8x8 = m.t8;
        n.above_is_b_skip_or_direct = matches!(m.class, Class::Skip | Class::Direct);
        n.above_inter = !m.is_intra();
        n.above_intra_chroma_pred_mode_nonzero = m.is_intra() && m.chroma_mode != 0;
        n.above_cbp_luma = m.cbp_luma;
        n.above_cbp_chroma = m.cbp_chroma;
    }
    n
}

/// §9.3.3.1.1.9 — `coded_block_flag` of a block in a neighbouring
/// macroblock that does not exist: 1 for an intra current macroblock,
/// else 0.
#[inline]
fn cbf_of(n: Option<&MbInfo>, cur_intra: bool, f: impl Fn(&MbInfo) -> bool) -> Option<bool> {
    Some(match n {
        Some(m) => f(m),
        None => cur_intra,
    })
}

/// Write one macroblock, `end_of_slice_flag` included.
pub(crate) fn write_mb(st: &mut CabacSlice, mb: &MbCode, nb: &Nb<'_>, sx: Syntax, last: bool) {
    let Syntax {
        kind,
        nrefs,
        mono,
        t8,
    } = sx;
    let is_p = kind == Kind::P;
    let info = &mb.info;
    let n = neighbour_ctx(nb);
    let (enc, ctxs) = (&mut st.enc, &mut st.ctxs);
    // Vector differences of one list with the §9.3.3.1.1.7 neighbour
    // sums (a neighbouring block that codes none counts as zero).
    let write_mvd =
        |enc: &mut CabacEncoder, ctxs: &mut CabacContexts, list: usize, bx: usize, by: usize| {
            let a = if bx > 0 {
                info.mvd[list][by * 4 + bx - 1]
            } else {
                nb.left.map_or((0, 0), |m| m.mvd[list][by * 4 + 3])
            };
            let b = if by > 0 {
                info.mvd[list][(by - 1) * 4 + bx]
            } else {
                nb.top.map_or((0, 0), |m| m.mvd[list][12 + bx])
            };
            let d = info.mvd[list][by * 4 + bx];
            let sum_x = u32::from(a.0.unsigned_abs()) + u32::from(b.0.unsigned_abs());
            let sum_y = u32::from(a.1.unsigned_abs()) + u32::from(b.1.unsigned_abs());
            encode_mvd_lx(enc, ctxs, MvdComponent::X, sum_x, i32::from(d.0));
            encode_mvd_lx(enc, ctxs, MvdComponent::Y, sum_y, i32::from(d.1));
        };
    if kind != Kind::I {
        let slice = if is_p { SliceKind::P } else { SliceKind::B };
        encode_mb_skip_flag(enc, ctxs, slice, &n, info.class == Class::Skip);
        if info.class == Class::Skip {
            st.prev_qp_delta_nonzero = false;
            encode_end_of_slice_flag(enc, last);
            return;
        }
    }
    let cur_intra = info.is_intra();
    // Table 7-14: the intra types of a B slice start at 23.
    let write_intra_type = |enc: &mut CabacEncoder, ctxs: &mut CabacContexts, v: u32| match kind {
        Kind::I => encode_mb_type_i(enc, ctxs, &n, v),
        Kind::P => encode_mb_type_p(enc, ctxs, &n, 5 + v),
        Kind::B => encode_mb_type_b(enc, ctxs, &n, 23 + v),
    };
    match info.class {
        Class::Skip => unreachable!("skipped macroblock in an I slice"),
        Class::Direct => encode_mb_type_b(enc, ctxs, &n, 0),
        Class::Inter if kind == Kind::B => {
            encode_mb_type_b(enc, ctxs, &n, b_mb_type(info.part, &info.dir));
            if info.part == Part::P8x8 {
                for q in 0..4 {
                    encode_sub_mb_type_b(enc, ctxs, b_sub_mb_type(info.dir[q]));
                }
            }
            // One active reference picture per list: no ref_idx_lX.
            for (list, skip_dir) in [(0usize, DIR_L1), (1, DIR_L0)] {
                for &(bx, by, _, _, _) in partitions(info.part) {
                    let dir = info.dir[(by / 2) * 2 + bx / 2];
                    if dir != DIR_DIRECT && dir != skip_dir {
                        write_mvd(enc, ctxs, list, bx, by);
                    }
                }
            }
        }
        Class::Inter => {
            encode_mb_type_p(
                enc,
                ctxs,
                &n,
                match info.part {
                    Part::P16x16 => 0,
                    Part::P16x8 => 1,
                    Part::P8x16 => 2,
                    Part::P8x8 => 3,
                },
            );
            if info.part == Part::P8x8 {
                for _ in 0..4 {
                    encode_sub_mb_type_p(enc, ctxs, 0);
                }
            }
            // ref_idx_l0 with the §9.3.3.1.1.6 neighbour terms (a
            // neighbouring partition counts when it is inter, not
            // skipped, and refers beyond index 0).
            if nrefs > 1 {
                for &(bx, by, _, _, _) in partitions(info.part) {
                    let gt0 = |m: &MbInfo, x: usize, y: usize| m.refi[0][(y / 2) * 2 + x / 2] > 0;
                    let a = if bx > 0 {
                        gt0(info, bx - 1, by)
                    } else {
                        nb.left.is_some_and(|m| gt0(m, 3, by))
                    };
                    let b = if by > 0 {
                        gt0(info, bx, by - 1)
                    } else {
                        nb.top.is_some_and(|m| gt0(m, bx, 3))
                    };
                    encode_ref_idx_lx(enc, ctxs, a, b, info.refi[0][(by / 2) * 2 + bx / 2] as u32);
                }
            }
            for &(bx, by, _, _, _) in partitions(info.part) {
                write_mvd(enc, ctxs, 0, bx, by);
            }
        }
        Class::I8 => {
            write_intra_type(enc, ctxs, 0);
            encode_transform_size_8x8_flag(enc, ctxs, &n, true);
            for b8 in 0..4 {
                let (bx, by) = ((b8 % 2) * 2, (b8 / 2) * 2);
                let pred = predicted_i4_mode(nb, info, bx, by);
                let mode = info.i4[by * 4 + bx];
                encode_prev_intra_pred_mode_flag(enc, ctxs, mode == pred);
                if mode != pred {
                    encode_rem_intra_pred_mode(
                        enc,
                        ctxs,
                        u32::from(if mode < pred { mode } else { mode - 1 }),
                    );
                }
            }
            if !mono {
                encode_intra_chroma_pred_mode(enc, ctxs, &n, u32::from(info.chroma_mode));
            }
        }
        Class::I4 => {
            write_intra_type(enc, ctxs, 0);
            if t8 {
                encode_transform_size_8x8_flag(enc, ctxs, &n, false);
            }
            for blk in 0..16 {
                let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
                let pred = predicted_i4_mode(nb, info, bx, by);
                let mode = info.i4[by * 4 + bx];
                encode_prev_intra_pred_mode_flag(enc, ctxs, mode == pred);
                if mode != pred {
                    encode_rem_intra_pred_mode(
                        enc,
                        ctxs,
                        u32::from(if mode < pred { mode } else { mode - 1 }),
                    );
                }
            }
            if !mono {
                encode_intra_chroma_pred_mode(enc, ctxs, &n, u32::from(info.chroma_mode));
            }
        }
        Class::I16 => {
            let v = i16_mb_type(info.i16_mode, info.cbp_luma, info.cbp_chroma);
            write_intra_type(enc, ctxs, v);
            if !mono {
                encode_intra_chroma_pred_mode(enc, ctxs, &n, u32::from(info.chroma_mode));
            }
        }
    }
    if info.class != Class::I16 {
        encode_coded_block_pattern(
            enc,
            ctxs,
            &n,
            u32::from(!mono),
            info.cbp_luma,
            info.cbp_chroma,
        );
    }
    // §7.3.5 — transform_size_8x8_flag of an inter macroblock.
    if t8 && !cur_intra && info.cbp_luma != 0 {
        encode_transform_size_8x8_flag(enc, ctxs, &n, info.t8);
    }
    if !info.has_qp_delta() {
        st.prev_qp_delta_nonzero = false;
        encode_end_of_slice_flag(enc, last);
        return;
    }
    encode_mb_qp_delta(
        enc,
        ctxs,
        st.prev_qp_delta_nonzero,
        i32::from(info.qp_delta),
    );
    st.prev_qp_delta_nonzero = info.qp_delta != 0;

    // §7.3.5.3 residual().
    let i16 = info.class == Class::I16;
    if i16 {
        let dc = |m: &MbInfo| m.class == Class::I16 && m.dc_cbf & 1 != 0;
        encode_residual_block_cabac(
            enc,
            ctxs,
            BlockType::Luma16x16Dc,
            &mb.luma_dc,
            16,
            cbf_of(nb.left, cur_intra, dc),
            cbf_of(nb.top, cur_intra, dc),
            false,
            1,
        );
    }
    let (luma_type, luma_len) = if i16 {
        (BlockType::Luma16x16Ac, 15usize)
    } else {
        (BlockType::Luma4x4, 16)
    };
    if info.t8 {
        // residual_block_cabac of the 64 levels of each coded 8x8
        // block (ctxBlockCat 5; no coded_block_flag outside 4:4:4).
        for b8 in 0..4 {
            if info.cbp_luma & (1 << b8) == 0 {
                continue;
            }
            let mut scan = [0i32; 64];
            for (k, v) in scan.iter_mut().enumerate() {
                *v = mb.luma[b8 * 4 + k % 4][k / 4];
            }
            encode_residual_block_cabac(
                enc,
                ctxs,
                BlockType::Luma8x8,
                &scan,
                64,
                None,
                None,
                true,
                1,
            );
        }
    }
    for blk in 0..16 {
        if info.t8 || info.cbp_luma & (1 << (blk / 4)) == 0 {
            continue;
        }
        let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
        let left = if bx > 0 {
            Some(info.nz[by * 4 + bx - 1] != 0)
        } else {
            cbf_of(nb.left, cur_intra, |m| m.luma_cbf(3, by))
        };
        let above = if by > 0 {
            Some(info.nz[(by - 1) * 4 + bx] != 0)
        } else {
            cbf_of(nb.top, cur_intra, |m| m.luma_cbf(bx, 3))
        };
        encode_residual_block_cabac(
            enc,
            ctxs,
            luma_type,
            &mb.luma[blk][..luma_len],
            luma_len as u32,
            left,
            above,
            false,
            1,
        );
    }
    if info.cbp_chroma != 0 {
        for plane in 0..2usize {
            let dc = |m: &MbInfo| m.dc_cbf & (2 << plane) != 0;
            encode_residual_block_cabac(
                enc,
                ctxs,
                BlockType::ChromaDc,
                &mb.cdc[plane],
                4,
                cbf_of(nb.left, cur_intra, dc),
                cbf_of(nb.top, cur_intra, dc),
                false,
                1,
            );
        }
    }
    if info.cbp_chroma == 2 {
        for plane in 0..2usize {
            for blk in 0..4usize {
                let (cx, cy) = (blk % 2, blk / 2);
                let left = if cx > 0 {
                    Some(info.nzc[plane][cy * 2] != 0)
                } else {
                    cbf_of(nb.left, cur_intra, |m| m.nzc[plane][cy * 2 + 1] != 0)
                };
                let above = if cy > 0 {
                    Some(info.nzc[plane][cx] != 0)
                } else {
                    cbf_of(nb.top, cur_intra, |m| m.nzc[plane][2 + cx] != 0)
                };
                encode_residual_block_cabac(
                    enc,
                    ctxs,
                    BlockType::ChromaAc,
                    &mb.cac[plane][blk][..15],
                    15,
                    left,
                    above,
                    false,
                    1,
                );
            }
        }
    }
    encode_end_of_slice_flag(enc, last);
}
