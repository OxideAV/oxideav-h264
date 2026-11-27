//! CAVLC macroblock layer (§7.3.5) for a decided [`MbCode`], generic
//! over the bit sink so the same code measures and writes.

use super::bits::Sink;
use super::{BLK_X, BLK_Y, Class, MbCode, Nb, Part, Syntax, nc_chroma, nc_luma, predicted_i4_mode};
use crate::encoder::macroblock::{
    inter_cbp_to_codenum_0_3, inter_cbp_to_codenum_420_422, intra_cbp_to_codenum_0_3,
    intra_cbp_to_codenum_420_422,
};

/// Table 7-11 — `mb_type` of an Intra_16x16 macroblock in an I slice.
#[inline]
pub(crate) fn i16_mb_type(mode: u8, cbp_luma: u8, cbp_chroma: u8) -> u32 {
    1 + u32::from(mode) + 4 * u32::from(cbp_chroma) + if cbp_luma != 0 { 12 } else { 0 }
}

/// Write the macroblock layer of `mb` (not P_Skip — skipped
/// macroblocks are runs in the slice data).
pub(crate) fn write_mb<S: Sink>(s: &mut S, mb: &MbCode, nb: &Nb<'_>, sx: Syntax) {
    let Syntax { is_p, nrefs, mono } = sx;
    // §7.3.5 coded_block_pattern me(v): Table 9-4 column by
    // ChromaArrayType.
    let cbp_code = |intra: bool, luma: u8, chroma: u8| match (mono, intra) {
        (false, true) => intra_cbp_to_codenum_420_422(luma, chroma),
        (false, false) => inter_cbp_to_codenum_420_422(luma, chroma),
        (true, true) => intra_cbp_to_codenum_0_3(luma),
        (true, false) => inter_cbp_to_codenum_0_3(luma),
    };
    let info = &mb.info;
    let intra_offset = if is_p { 5 } else { 0 };
    match info.class {
        Class::Skip => unreachable!("P_Skip has no macroblock layer"),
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
                    let r = info.refi[(by / 2) * 2 + bx / 2] as u32;
                    if nrefs == 2 {
                        s.u(1, 1 - r);
                    } else {
                        s.ue(r);
                    }
                }
            }
            for &(bx, by, _, _, _) in super::partitions(info.part) {
                let d = info.mvd[by * 4 + bx];
                s.se(i32::from(d.0));
                s.se(i32::from(d.1));
            }
            s.ue(cbp_code(false, info.cbp_luma, info.cbp_chroma));
        }
        Class::I4 => {
            s.ue(intra_offset);
            for blk in 0..16 {
                let (bx, by) = (BLK_X[blk], BLK_Y[blk]);
                let pred = predicted_i4_mode(nb, info, bx, by);
                let mode = info.i4[by * 4 + bx];
                if mode == pred {
                    s.u(1, 1);
                } else {
                    s.u(1, 0);
                    s.u(3, u32::from(if mode < pred { mode } else { mode - 1 }));
                }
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
