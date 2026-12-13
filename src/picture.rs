//! Picture sample buffer for a decoded frame/field.
//!
//! Holds luma + chroma sample planes sized from the active SPS.
//! Samples are stored narrow ([`Samples`]: `u8` for an 8-bit component,
//! `u16` for BitDepth 9..=14); the value range is `0..(1 << bit_depth)`.
//!
//! Spec references:
//! * §6.2 — ChromaArrayType and sample-array layout.
//! * §7.4.2.1.1 — picture-size derivations (PicWidthInSamplesL,
//!   PicHeightInSamplesL, MbWidthC, MbHeightC).
//! * §5.7 — Clip3 / Clip1 used when sampling outside the picture
//!   (returns the nearest edge sample, per §8.4.2.2.1).
//!
//! Clean-room: derived only from ITU-T Rec. H.264 (08/2024).

pub use crate::sample_plane::Samples;

/// §8.4.1.2.1 Table 8-7 — `PicCodingStruct( X )` of a decoded picture:
/// FLD (coded with `field_pic_flag` = 1), FRM (frame,
/// `mb_adaptive_frame_field_flag` = 0) or AFRM (MBAFF frame).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PicCodingStruct {
    #[default]
    Frm,
    Fld,
    Afrm,
}

/// A decoded picture sample buffer.
///
/// `luma` is a row-major sample [`Samples`] of size
/// `width_in_samples * height_in_samples`. Chroma planes `cb` / `cr`
/// are sized from `chroma_array_type` (and are empty for monochrome).
///
/// POC and frame_num are set by the caller after reconstruction.
#[derive(Debug, Clone)]
pub struct Picture {
    pub width_in_samples: u32,
    pub height_in_samples: u32,
    /// §6.2 — 0 = monochrome (or separate_colour_plane_flag),
    /// 1 = 4:2:0, 2 = 4:2:2, 3 = 4:4:4.
    pub chroma_array_type: u32,
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    pub luma: Samples,
    pub cb: Samples,
    pub cr: Samples,
    /// §8.2.5.2 — set on the placeholder pictures synthesised to fill a
    /// gap in `frame_num`. Their samples are "not available for
    /// prediction of other pictures": a conforming bitstream never
    /// samples a non-existing frame, so motion compensation refuses to
    /// (reconstructing from invented placeholder samples would silently
    /// fabricate picture content).
    pub non_existing: bool,
    /// Set by caller after reconstruction.
    pub pic_order_cnt: i32,
    pub frame_num: u32,
    /// §8.4.1.2.3 — co-located motion data for temporal-direct
    /// derivation. When populated, `mv_l0_grid[mb_addr * 16 + blk4]`
    /// holds the list-0 MV (in 1/4-pel units) of the 4x4 block, and
    /// `ref_idx_l0_grid[mb_addr * 4 + blk8]` holds the list-0 refIdx
    /// (−1 when the list is not used). `is_intra_grid[mb_addr]` flags
    /// intra-coded macroblocks (colZeroFlag wants to treat intra as
    /// "L0 unavailable").
    ///
    /// The grids are sized as:
    ///   - `mv_*_grid`: `width_in_mbs * height_in_mbs * 16`
    ///   - `ref_idx_*_grid`: `width_in_mbs * height_in_mbs * 4`
    ///   - `is_intra_grid`: `width_in_mbs * height_in_mbs`
    ///
    /// Absent for I-only pictures or for pictures whose motion data is
    /// not needed by later B slices.
    pub mb_width_in_picture: u32,
    pub mv_l0_grid: Vec<(i16, i16)>,
    pub mv_l1_grid: Vec<(i16, i16)>,
    pub ref_idx_l0_grid: Vec<i8>,
    pub ref_idx_l1_grid: Vec<i8>,
    pub is_intra_grid: Vec<bool>,
    /// §8.4.1.2.3 — per-slice snapshot of POCs in the slice's
    /// RefPicList0 that was used when this picture was decoded.
    /// Needed by a later B-slice's temporal-direct derivation to map
    /// this picture's colocated block's refIdxL0 back to a concrete
    /// picture identity (its POC), which is then matched against the
    /// current slice's RefPicList0 to produce refIdxL0 for the current
    /// block (MapColToList0 of eq. 8-191).
    ///
    /// Snapshotted at reconstruction time per slice; if the picture
    /// comprises multiple slices we keep the first non-empty value
    /// (all slices of a coded picture share reference pictures modulo
    /// RPLM — near-enough for I/P pictures used as colocated).
    pub ref_list_0_pocs: Vec<i32>,
    pub ref_list_1_pocs: Vec<i32>,
    /// §8.4.1.2.3 — whether the picture at position `k` in
    /// `ref_list_0_pocs` / `ref_list_1_pocs` is a long-term reference.
    /// Parallel arrays to the `_pocs` arrays above. Needed for the
    /// eq. 8-195 short-circuit.
    pub ref_list_0_longterm: Vec<bool>,
    pub ref_list_1_longterm: Vec<bool>,
    /// §8.4.1.2.1 Table 8-7 — how this picture was coded (FLD / FRM /
    /// AFRM). Drives the Table 8-8 mbAddrCol / yM / vertMvScale rows
    /// when this picture serves as `colPic`.
    pub coding_struct: PicCodingStruct,
    /// §7.4.3 — for a coded FIELD picture, its parity (`true` =
    /// bottom). Meaningless for frames.
    pub is_bottom_field: bool,
    /// §8.2.1 — TopFieldOrderCnt / BottomFieldOrderCnt of the coded
    /// picture (for a coded field only its own parity is meaningful).
    /// Needed for the §8.4.1.2.3 per-field tb/td distances when the
    /// current macroblock is a field macroblock of an MBAFF frame.
    pub top_field_order_cnt: i32,
    pub bottom_field_order_cnt: i32,
    /// §6.4.12.2 / Table 8-8 — per-MB `mb_field_decoding_flag`
    /// snapshot for AFRM pictures (`fieldDecodingFlagX` of the
    /// co-located macroblock). Empty for FLD / FRM pictures.
    pub mb_field_flags: Vec<bool>,
    /// §8.4.1.2.1 Table 8-6 — set on a [`Picture::field_view`] of a
    /// stored FRAME (the view's parity). When `RefPicList1[ 0 ]` of a
    /// field slice resolves to such a view, colPic is "the frame
    /// containing `RefPicList1[ 0 ]`": the view carries the FRAME's
    /// motion grids / coding struct / reference-list snapshots so the
    /// temporal-direct derivation can address it in frame coordinates.
    pub view_of_frame_parity: Option<u8>,
    /// §8.4.1.2.3 MapColToList0 — picture-identity snapshot of the
    /// reference lists active when this picture was decoded: per-entry
    /// DPB storage key, field parity (`None` for frame/pair units) and
    /// the frame-level UNIT key containing the entry (for a coded
    /// field of a complementary pair: the pair's unit key; for frame
    /// units: the entry's own key). Parallel to `ref_list_*_pocs`.
    pub ref_list_0_keys: Vec<u32>,
    pub ref_list_0_parities: Vec<Option<u8>>,
    pub ref_list_0_unit_keys: Vec<u32>,
    pub ref_list_1_keys: Vec<u32>,
    pub ref_list_1_parities: Vec<Option<u8>>,
    pub ref_list_1_unit_keys: Vec<u32>,
}

impl Picture {
    /// Allocate a zero-filled picture of the requested geometry.
    pub fn new(
        width_in_samples: u32,
        height_in_samples: u32,
        chroma_array_type: u32,
        bit_depth_luma: u32,
        bit_depth_chroma: u32,
    ) -> Self {
        let luma_len = (width_in_samples as usize) * (height_in_samples as usize);
        // §6.2 / Table 6-1 — MbWidthC / MbHeightC.
        //   ChromaArrayType == 0: no chroma.
        //   ChromaArrayType == 1 (4:2:0): MbWidthC=8, MbHeightC=8 → half W/H.
        //   ChromaArrayType == 2 (4:2:2): MbWidthC=8, MbHeightC=16 → half W, full H.
        //   ChromaArrayType == 3 (4:4:4): MbWidthC=16, MbHeightC=16 → full W, full H.
        let (cw, ch) = chroma_dims(chroma_array_type, width_in_samples, height_in_samples);
        let chroma_len = (cw as usize) * (ch as usize);
        Self {
            width_in_samples,
            height_in_samples,
            chroma_array_type,
            bit_depth_luma,
            bit_depth_chroma,
            luma: Samples::zeroed(luma_len, bit_depth_luma),
            cb: Samples::zeroed(chroma_len, bit_depth_chroma),
            cr: Samples::zeroed(chroma_len, bit_depth_chroma),
            non_existing: false,
            pic_order_cnt: 0,
            frame_num: 0,
            mb_width_in_picture: 0,
            mv_l0_grid: Vec::new(),
            mv_l1_grid: Vec::new(),
            ref_idx_l0_grid: Vec::new(),
            ref_idx_l1_grid: Vec::new(),
            is_intra_grid: Vec::new(),
            ref_list_0_pocs: Vec::new(),
            ref_list_1_pocs: Vec::new(),
            ref_list_0_longterm: Vec::new(),
            ref_list_1_longterm: Vec::new(),
            coding_struct: PicCodingStruct::default(),
            is_bottom_field: false,
            top_field_order_cnt: 0,
            bottom_field_order_cnt: 0,
            mb_field_flags: Vec::new(),
            view_of_frame_parity: None,
            ref_list_0_keys: Vec::new(),
            ref_list_0_parities: Vec::new(),
            ref_list_0_unit_keys: Vec::new(),
            ref_list_1_keys: Vec::new(),
            ref_list_1_parities: Vec::new(),
            ref_list_1_unit_keys: Vec::new(),
        }
    }

    /// §8.4.2.1 / §8.2.4.2.5 — extract one parity field of this FRAME
    /// picture as a standalone half-height picture (top field = even
    /// sample rows of every plane, bottom = odd rows; the chroma planes
    /// of every interlace-capable format have even height and split by
    /// the same row parity). Used when a coded FIELD picture references
    /// a field of a picture that was stored as a frame. The FRAME's
    /// motion / colocated grids, per-MB field flags, coding struct and
    /// reference-list identity snapshots are carried on the view (in
    /// FRAME addressing) with `view_of_frame_parity` marking it, so
    /// the §8.4.1.2.1 Table 8-6 "colPic = the frame containing
    /// RefPicList1[ 0 ]" row can address the containing frame. The
    /// caller stamps `pic_order_cnt` with the FIELD's own order count.
    pub fn field_view(&self, bottom: bool) -> Picture {
        let mut out = Picture::new(
            self.width_in_samples,
            self.height_in_samples / 2,
            self.chroma_array_type,
            self.bit_depth_luma,
            self.bit_depth_chroma,
        );
        let take_rows = |src: &Samples, width: usize, height: usize| -> Samples {
            let mut v = src.empty_like();
            for row in (usize::from(bottom)..height).step_by(2) {
                v.extend_from(src.slice(row * width..(row + 1) * width));
            }
            v
        };
        out.luma = take_rows(
            &self.luma,
            self.width_in_samples as usize,
            self.height_in_samples as usize,
        );
        let cw = self.chroma_width() as usize;
        let ch = self.chroma_height() as usize;
        if ch > 0 {
            out.cb = take_rows(&self.cb, cw, ch);
            out.cr = take_rows(&self.cr, cw, ch);
        }
        out.non_existing = self.non_existing;
        out.frame_num = self.frame_num;
        out.pic_order_cnt = self.pic_order_cnt;
        // §8.4.1.2.1 — carry the FRAME's colocated-motion state so the
        // view can serve as "the frame containing RefPicList1[ 0 ]"
        // (Table 8-6, field_pic_flag == 1 row 1).
        out.coding_struct = self.coding_struct;
        out.top_field_order_cnt = self.top_field_order_cnt;
        out.bottom_field_order_cnt = self.bottom_field_order_cnt;
        out.mb_width_in_picture = self.mb_width_in_picture;
        out.mv_l0_grid = self.mv_l0_grid.clone();
        out.mv_l1_grid = self.mv_l1_grid.clone();
        out.ref_idx_l0_grid = self.ref_idx_l0_grid.clone();
        out.ref_idx_l1_grid = self.ref_idx_l1_grid.clone();
        out.is_intra_grid = self.is_intra_grid.clone();
        out.mb_field_flags = self.mb_field_flags.clone();
        out.ref_list_0_pocs = self.ref_list_0_pocs.clone();
        out.ref_list_1_pocs = self.ref_list_1_pocs.clone();
        out.ref_list_0_longterm = self.ref_list_0_longterm.clone();
        out.ref_list_1_longterm = self.ref_list_1_longterm.clone();
        out.ref_list_0_keys = self.ref_list_0_keys.clone();
        out.ref_list_0_parities = self.ref_list_0_parities.clone();
        out.ref_list_0_unit_keys = self.ref_list_0_unit_keys.clone();
        out.ref_list_1_keys = self.ref_list_1_keys.clone();
        out.ref_list_1_parities = self.ref_list_1_parities.clone();
        out.ref_list_1_unit_keys = self.ref_list_1_unit_keys.clone();
        out.view_of_frame_parity = Some(u8::from(bottom));
        out
    }

    /// §6.2 — chroma plane width in samples.
    pub fn chroma_width(&self) -> u32 {
        chroma_dims(
            self.chroma_array_type,
            self.width_in_samples,
            self.height_in_samples,
        )
        .0
    }

    /// §6.2 — chroma plane height in samples.
    pub fn chroma_height(&self) -> u32 {
        chroma_dims(
            self.chroma_array_type,
            self.width_in_samples,
            self.height_in_samples,
        )
        .1
    }

    /// Clamped luma sample access — coordinates outside the picture are
    /// clipped to the picture edge per §8.4.2.2.1 / Clip3 of §5.7. This
    /// matches the neighbour-sampling rule used by intra prediction when
    /// a neighbour is available but the sample index goes off-picture.
    #[inline]
    pub fn luma_at(&self, x: i32, y: i32) -> i32 {
        // A picture without samples (zero size, or a geometry-only
        // shell) reads 0.
        if self.luma.is_empty() {
            return 0;
        }
        let xi = clip3_i32(0, self.width_in_samples as i32 - 1, x) as usize;
        let yi = clip3_i32(0, self.height_in_samples as i32 - 1, y) as usize;
        self.luma.get(yi * (self.width_in_samples as usize) + xi)
    }

    /// Clamped chroma Cb access (§6.2).
    #[inline]
    pub fn cb_at(&self, x: i32, y: i32) -> i32 {
        let cw = self.chroma_width();
        let ch = self.chroma_height();
        if cw == 0 || ch == 0 || self.cb.is_empty() {
            return 0;
        }
        let xi = clip3_i32(0, cw as i32 - 1, x) as usize;
        let yi = clip3_i32(0, ch as i32 - 1, y) as usize;
        self.cb.get(yi * (cw as usize) + xi)
    }

    /// Clamped chroma Cr access.
    #[inline]
    pub fn cr_at(&self, x: i32, y: i32) -> i32 {
        let cw = self.chroma_width();
        let ch = self.chroma_height();
        if cw == 0 || ch == 0 || self.cr.is_empty() {
            return 0;
        }
        let xi = clip3_i32(0, cw as i32 - 1, x) as usize;
        let yi = clip3_i32(0, ch as i32 - 1, y) as usize;
        self.cr.get(yi * (cw as usize) + xi)
    }

    /// Write a luma sample. Out-of-bounds writes are silently ignored
    /// (callers should not produce such writes — this is a hard guard
    /// for robustness during reconstruction edge handling).
    #[inline]
    pub fn set_luma(&mut self, x: i32, y: i32, v: i32) {
        if x < 0 || y < 0 {
            return;
        }
        let xi = x as u32;
        let yi = y as u32;
        if xi >= self.width_in_samples || yi >= self.height_in_samples {
            return;
        }
        let idx = (yi as usize) * (self.width_in_samples as usize) + (xi as usize);
        self.luma.set(idx, v);
    }

    /// Write a Cb sample.
    #[inline]
    pub fn set_cb(&mut self, x: i32, y: i32, v: i32) {
        if x < 0 || y < 0 {
            return;
        }
        let cw = self.chroma_width();
        let ch = self.chroma_height();
        let xi = x as u32;
        let yi = y as u32;
        if xi >= cw || yi >= ch {
            return;
        }
        let idx = (yi as usize) * (cw as usize) + (xi as usize);
        self.cb.set(idx, v);
    }

    /// Write a Cr sample.
    #[inline]
    pub fn set_cr(&mut self, x: i32, y: i32, v: i32) {
        if x < 0 || y < 0 {
            return;
        }
        let cw = self.chroma_width();
        let ch = self.chroma_height();
        let xi = x as u32;
        let yi = y as u32;
        if xi >= cw || yi >= ch {
            return;
        }
        let idx = (yi as usize) * (cw as usize) + (xi as usize);
        self.cr.set(idx, v);
    }

    /// Fetch the colocated L0 MV + refIdx for the 4x4 block at
    /// (`mb_addr`, `blk4`). Returns `None` if motion data was not
    /// populated for this picture (e.g. I-only pic) or `mb_addr` /
    /// `blk4` is out of range.
    ///
    /// `blk4` uses the Figure 6-10 raster index (0..=15).
    pub fn colocated_l0(&self, mb_addr: u32, blk4: usize) -> Option<((i16, i16), i8, bool)> {
        if self.mv_l0_grid.is_empty() {
            return None;
        }
        let mv_idx = (mb_addr as usize).checked_mul(16)?.checked_add(blk4)?;
        let mv = *self.mv_l0_grid.get(mv_idx)?;
        let ref_idx = *self
            .ref_idx_l0_grid
            .get((mb_addr as usize) * 4 + (blk4 / 4))?;
        let is_intra = self
            .is_intra_grid
            .get(mb_addr as usize)
            .copied()
            .unwrap_or(false);
        Some((mv, ref_idx, is_intra))
    }

    /// Fetch the colocated L1 MV + refIdx. Used when the colocated
    /// block has predFlagL0 == 0 and the caller needs to fall back on
    /// its L1 MV per §8.4.1.2.3.
    pub fn colocated_l1(&self, mb_addr: u32, blk4: usize) -> Option<((i16, i16), i8, bool)> {
        if self.mv_l1_grid.is_empty() {
            return None;
        }
        let mv_idx = (mb_addr as usize).checked_mul(16)?.checked_add(blk4)?;
        let mv = *self.mv_l1_grid.get(mv_idx)?;
        let ref_idx = *self
            .ref_idx_l1_grid
            .get((mb_addr as usize) * 4 + (blk4 / 4))?;
        let is_intra = self
            .is_intra_grid
            .get(mb_addr as usize)
            .copied()
            .unwrap_or(false);
        Some((mv, ref_idx, is_intra))
    }
}

/// §8.4.1.2 — the per-macroblock motion of a decoded picture that a
/// later B slice's direct prediction reads when the picture is its
/// co-located picture: the [`Picture`] fields of the same names.
#[derive(Debug, Clone, Default)]
pub struct MotionGrids {
    pub mb_width_in_picture: u32,
    pub mv_l0_grid: Vec<(i16, i16)>,
    pub mv_l1_grid: Vec<(i16, i16)>,
    pub ref_idx_l0_grid: Vec<i8>,
    pub ref_idx_l1_grid: Vec<i8>,
    pub is_intra_grid: Vec<bool>,
    pub mb_field_flags: Vec<bool>,
}

impl MotionGrids {
    /// Snapshot the motion a picture's macroblock grid holds.
    pub fn from_grid(grid: &crate::mb_grid::MbGrid) -> Self {
        let nmb = grid.info.len();
        let mut m = MotionGrids {
            mb_width_in_picture: grid.width_in_mbs,
            mv_l0_grid: Vec::with_capacity(nmb * 16),
            mv_l1_grid: Vec::with_capacity(nmb * 16),
            ref_idx_l0_grid: Vec::with_capacity(nmb * 4),
            ref_idx_l1_grid: Vec::with_capacity(nmb * 4),
            is_intra_grid: Vec::with_capacity(nmb),
            mb_field_flags: Vec::with_capacity(nmb),
        };
        for info in &grid.info {
            m.mv_l0_grid.extend_from_slice(&info.mv_l0);
            m.mv_l1_grid.extend_from_slice(&info.mv_l1);
            m.ref_idx_l0_grid.extend_from_slice(&info.ref_idx_l0);
            m.ref_idx_l1_grid.extend_from_slice(&info.ref_idx_l1);
            m.is_intra_grid.push(info.is_intra);
            // §6.4.12.2 / Table 8-8 — `fieldDecodingFlagX` of every MB,
            // for AFRM pictures serving as colPic.
            m.mb_field_flags.push(info.mb_field_decoding_flag);
        }
        m
    }
}

impl Picture {
    /// Install a motion snapshot (see [`MotionGrids`]).
    pub fn set_motion(&mut self, m: &MotionGrids) {
        self.mb_width_in_picture = m.mb_width_in_picture;
        self.mv_l0_grid.clone_from(&m.mv_l0_grid);
        self.mv_l1_grid.clone_from(&m.mv_l1_grid);
        self.ref_idx_l0_grid.clone_from(&m.ref_idx_l0_grid);
        self.ref_idx_l1_grid.clone_from(&m.ref_idx_l1_grid);
        self.is_intra_grid.clone_from(&m.is_intra_grid);
        self.mb_field_flags.clone_from(&m.mb_field_flags);
    }
}

/// §6.2 / Table 6-1 — chroma plane (width, height) given
/// `chroma_array_type` and the luma frame dimensions.
fn chroma_dims(chroma_array_type: u32, w: u32, h: u32) -> (u32, u32) {
    match chroma_array_type {
        0 => (0, 0),
        1 => (w / 2, h / 2),
        2 => (w / 2, h),
        3 => (w, h),
        _ => (0, 0),
    }
}

/// §5.7 — `Clip3(x, y, z) = min(y, max(x, z))`. Inlined here so that
/// Picture stays a self-contained module.
#[inline]
fn clip3_i32(x: i32, y: i32, z: i32) -> i32 {
    if z < x {
        x
    } else if z > y {
        y
    } else {
        z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_monochrome() {
        let p = Picture::new(32, 16, 0, 8, 8);
        assert_eq!(p.luma.len(), 32 * 16);
        assert!(p.cb.is_empty());
        assert!(p.cr.is_empty());
        assert_eq!(p.chroma_width(), 0);
        assert_eq!(p.chroma_height(), 0);
    }

    #[test]
    fn allocation_yuv420() {
        let p = Picture::new(32, 16, 1, 8, 8);
        assert_eq!(p.luma.len(), 32 * 16);
        assert_eq!(p.cb.len(), 16 * 8);
        assert_eq!(p.cr.len(), 16 * 8);
        assert_eq!(p.chroma_width(), 16);
        assert_eq!(p.chroma_height(), 8);
    }

    #[test]
    fn allocation_yuv422() {
        let p = Picture::new(32, 16, 2, 8, 8);
        assert_eq!(p.luma.len(), 32 * 16);
        assert_eq!(p.cb.len(), 16 * 16);
        assert_eq!(p.cr.len(), 16 * 16);
        assert_eq!(p.chroma_width(), 16);
        assert_eq!(p.chroma_height(), 16);
    }

    #[test]
    fn allocation_yuv444() {
        let p = Picture::new(32, 16, 3, 10, 10);
        assert_eq!(p.luma.len(), 32 * 16);
        assert_eq!(p.cb.len(), 32 * 16);
        assert_eq!(p.cr.len(), 32 * 16);
        assert_eq!(p.chroma_width(), 32);
        assert_eq!(p.chroma_height(), 16);
    }

    #[test]
    fn luma_set_and_get() {
        let mut p = Picture::new(16, 16, 1, 8, 8);
        p.set_luma(3, 4, 123);
        assert_eq!(p.luma_at(3, 4), 123);
        // Other samples untouched.
        assert_eq!(p.luma_at(0, 0), 0);
    }

    #[test]
    fn luma_edge_clamp() {
        let mut p = Picture::new(4, 4, 1, 8, 8);
        // Corner plant so we can detect the clamp.
        p.set_luma(0, 0, 42);
        p.set_luma(3, 3, 77);
        // Off the top-left clamps to (0, 0).
        assert_eq!(p.luma_at(-1, -1), 42);
        // Off the bottom-right clamps to (3, 3).
        assert_eq!(p.luma_at(10, 10), 77);
        // Off the top clamps to row 0.
        p.set_luma(2, 0, 55);
        assert_eq!(p.luma_at(2, -3), 55);
    }

    #[test]
    fn chroma_set_and_get() {
        let mut p = Picture::new(16, 16, 1, 8, 8);
        p.set_cb(2, 3, 10);
        p.set_cr(4, 5, 20);
        assert_eq!(p.cb_at(2, 3), 10);
        assert_eq!(p.cr_at(4, 5), 20);
    }

    #[test]
    fn chroma_edge_clamp() {
        let mut p = Picture::new(8, 8, 1, 8, 8);
        p.set_cb(0, 0, 1);
        p.set_cb(3, 3, 2);
        assert_eq!(p.cb_at(-1, -1), 1);
        assert_eq!(p.cb_at(5, 5), 2);
    }

    #[test]
    fn set_out_of_bounds_silently_ignored() {
        let mut p = Picture::new(4, 4, 1, 8, 8);
        // Should not panic.
        p.set_luma(100, 100, 42);
        p.set_luma(-1, -1, 42);
        assert_eq!(p.luma.to_i32_vec(), vec![0; 16]);
    }
}
