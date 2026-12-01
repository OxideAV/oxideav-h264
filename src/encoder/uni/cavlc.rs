//! CAVLC macroblock layer (§7.3.5) for a decided [`MbCode`], generic
//! over the bit sink so the same code measures and writes.

use super::bits::Sink;
use super::{
    BLK_X, BLK_Y, Class, DIR_DIRECT, DIR_L0, DIR_L1, Kind, MbCode, Nb, Part, Syntax, b_mb_type,
    b_sub_mb_type, nc_chroma, nc_luma, predicted_i4_mode,
};
use crate::encoder::macroblock::{
    inter_cbp_to_codenum_0_3, inter_cbp_to_codenum_420_422, intra_cbp_to_codenum_0_3,
    intra_cbp_to_codenum_420_422,
};

/// Table 7-11 — `mb_type` of an Intra_16x16 macroblock in an I slice.
#[inline]
pub(crate) fn i16_mb_type(mode: u8, cbp_luma: u8, cbp_chroma: u8) -> u32 {
    1 + u32::from(mode) + 4 * u32::from(cbp_chroma) + if cbp_luma != 0 { 12 } else { 0 }
}

/// Write the macroblock layer of `mb` (not P_Skip / B_Skip — skipped
/// macroblocks are runs in the slice data).
pub(crate) fn write_mb<S: Sink>(s: &mut S, mb: &MbCode, nb: &Nb<'_>, sx: Syntax) {
    let Syntax {
        kind,
        nrefs,
        mono,
        t8,
    } = sx;
    // §7.3.5 coded_block_pattern me(v): Table 9-4 column by
    // ChromaArrayType.
    let cbp_code = |intra: bool, luma: u8, chroma: u8| match (mono, intra) {
        (false, true) => intra_cbp_to_codenum_420_422(luma, chroma),
        (false, false) => inter_cbp_to_codenum_420_422(luma, chroma),
        (true, true) => intra_cbp_to_codenum_0_3(luma),
        (true, false) => inter_cbp_to_codenum_0_3(luma),
    };
    let info = &mb.info;
    // §7.3.5 — transform_size_8x8_flag of an inter macroblock follows
    // coded_block_pattern when there is luma residual (the sub-
    // macroblocks are never smaller than 8x8 and
    // direct_8x8_inference_flag is 1).
    let flag_after_cbp = |s: &mut S| {
        if t8 && info.cbp_luma != 0 {
            s.u(1, u32::from(info.t8));
        }
    };
    // prev_intra{4x4,8x8}_pred_mode_flag / rem_intra{4x4,8x8}_pred_mode.
    let write_mode = |s: &mut S, pred: u8, mode: u8| {
        if mode == pred {
            s.u(1, 1);
        } else {
            s.u(1, 0);
            s.u(3, u32::from(if mode < pred { mode } else { mode - 1 }));
        }
    };
    // Tables 7-13 / 7-14: the intra types follow the inter ones.
    let intra_offset = match kind {
        Kind::I => 0,
        Kind::P => 5,
        Kind::B => 23,
    };
    match info.class {
        Class::Skip => unreachable!("a skipped macroblock has no macroblock layer"),
        Class::Direct => {
            // B_Direct_16x16: no prediction syntax.
            s.ue(0);
            s.ue(cbp_code(false, info.cbp_luma, info.cbp_chroma));
            flag_after_cbp(s);
        }
        Class::Inter if kind == Kind::B => {
            s.ue(b_mb_type(info.part, &info.dir));
            if info.part == Part::P8x8 {
                for q in 0..4 {
                    s.ue(b_sub_mb_type(info.dir[q]));
                }
            }
            // One active reference picture per list: no ref_idx_lX.
            // §7.3.5.1 / §7.3.5.2 — every mvd_l0, then every mvd_l1.
            for (list, skip_dir) in [(0usize, DIR_L1), (1, DIR_L0)] {
                for &(bx, by, _, _, _) in super::partitions(info.part) {
                    let dir = info.dir[(by / 2) * 2 + bx / 2];
                    if dir == DIR_DIRECT || dir == skip_dir {
                        continue;
                    }
                    let d = info.mvd[list][by * 4 + bx];
                    s.se(i32::from(d.0));
                    s.se(i32::from(d.1));
                }
            }
            s.ue(cbp_code(false, info.cbp_luma, info.cbp_chroma));
            flag_after_cbp(s);
        }
        Class::Inter => {
            s.ue(match info.part {
                Part::P16x16 => 0,
                Part::P16x8 => 1,
                Part::P8x16 => 2,
                Part::P8x8 => 3,
            });
            if info.part == Part::P8x8 {
                // Four P_L0_8x8 sub-macroblocks.
                for _ in 0..4 {
                    s.ue(0);
                }
            }
            // ref_idx_l0, te(v) with range num_ref_idx_l0_active − 1
            // (§7.3.5.1 / §7.3.5.2; absent with one active reference).
            if nrefs > 1 {
                for &(bx, by, _, _, _) in super::partitions(info.part) {
                    let r = info.refi[0][(by / 2) * 2 + bx / 2] as u32;
                    if nrefs == 2 {
                        s.u(1, 1 - r);
                    } else {
                        s.ue(r);
                    }
                }
            }
            for &(bx, by, _, _, _) in super::partitions(info.part) {
                let d = info.mvd[0][by * 4 + bx];
                s.se(i32::from(d.0));
                s.se(i32::from(d.1));
            }
            s.ue(cbp_code(false, info.cbp_luma, info.cbp_chroma));
            flag_after_cbp(s);
        }
        Class::I8 => {
            s.ue(intra_offset);
            s.u(1, 1);
            for b8 in 0..4 {
                let (bx, by) = ((b8 % 2) * 2, (b8 / 2) * 2);
                write_mode(s, predicted_i4_mode(nb, info, bx, by), info.i4[by * 4 + bx]);
            }
            if !mono {
                s.ue(u32::from(info.chroma_mode));
            }
            s.ue(cbp_code(true, info.cbp_luma, info.cbp_chroma));
        }
        Class::I4 => {
            s.ue(intra_offset);
            if t8 {
                s.u(1, 0);
            }
            for blk in 0..16 {
                let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
                write_mode(s, predicted_i4_mode(nb, info, bx, by), info.i4[by * 4 + bx]);
            }
            if !mono {
                s.ue(u32::from(info.chroma_mode));
            }
            s.ue(cbp_code(true, info.cbp_luma, info.cbp_chroma));
        }
        Class::I16 => {
            s.ue(intra_offset + i16_mb_type(info.i16_mode, info.cbp_luma, info.cbp_chroma));
            if !mono {
                s.ue(u32::from(info.chroma_mode));
            }
        }
    }
    if !info.has_qp_delta() {
        return;
    }
    s.se(i32::from(info.qp_delta));
    // §7.3.5.3 residual().
    if info.class == Class::I16 {
        s.residual(nc_luma(nb, info, 0, 0), &mb.luma_dc);
    }
    let luma_len = if info.class == Class::I16 { 15 } else { 16 };
    for blk in 0..16 {
        if info.cbp_luma & (1 << (blk / 4)) == 0 {
            continue;
        }
        let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
        s.residual(nc_luma(nb, info, bx, by), &mb.luma[blk][..luma_len]);
    }
    if info.cbp_chroma != 0 {
        for plane in 0..2 {
            s.residual(-1, &mb.cdc[plane]);
        }
    }
    if info.cbp_chroma == 2 {
        for plane in 0..2 {
            for blk in 0..4 {
                s.residual(
                    nc_chroma(nb, info, plane, blk % 2, blk / 2),
                    &mb.cac[plane][blk][..15],
                );
            }
        }
    }
}
