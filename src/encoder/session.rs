//! Multi-frame GOP encode session with optional rate control.
//!
//! [`Encoder`] is deliberately stateless — each `encode_*` call takes
//! its reference picture explicitly and returns the bitstream plus
//! the local reconstruction. This module layers the state a caller
//! otherwise hand-rolls: IDR cadence, `frame_num` / POC counters,
//! reference-picture carry, and (optionally) a [`RateController`]
//! feedback loop that picks a per-frame QP, re-encodes a picture at a
//! higher QP when it would underflow the Annex C CPB (the stateless
//! entry points make retry a pure function call), and appends
//! §7.3.2.7 filler NAL units in CBR mode when a picture underspends
//! its channel slot.
//!
//! Scope: 4:2:0, frame pictures; IDR + linear P chain, or — with
//! [`SessionConfig::b_frames`] > 0 — IDR/P anchors with runs of
//! non-reference B pictures between them (display order `I B..B P
//! B..B P …`, coded anchor-first). CAVLC by default; CABAC via
//! [`SessionConfig::cabac`].
//!
//! With B pictures the session buffers up to `b_frames` input
//! pictures (display order) until the next anchor arrives, then
//! emits the whole mini-GOP in decode order: the anchor P first
//! (predicting from the previous anchor), then each B predicting
//! from the two enclosing anchors (`RefPicList0` = previous,
//! `RefPicList1` = next). Push input through
//! [`EncoderSession::push_frame`] (0..=`b_frames`+1 access units
//! out per call) and drain the tail with
//! [`EncoderSession::finish`]; the 0-lookahead
//! [`EncoderSession::encode_frame`] remains for `b_frames == 0`
//! sessions.

use crate::encoder::halfpel::HalfPel;
use crate::encoder::nal::build_filler_nal;
use crate::encoder::pad::CodedGeometry;
use crate::encoder::quality::{QualityControl, picture_quality_db};
use crate::encoder::rate_control::{
    RateControlConfig, RateControlMode, RateController, RcFrameKind,
};
use crate::encoder::sei::{
    build_buffering_period_payload, build_pic_timing_payload, build_recovery_point_payload,
    build_sei_nal,
};
use crate::encoder::{
    EncodedB, EncodedFrameRef, EncodedIdr, EncodedP, Encoder, EncoderConfig, YuvFrame,
};
use crate::vui::{HrdParameters, TimingInfo, VuiParameters};
use std::collections::VecDeque;
use std::sync::OnceLock;

/// Rate-control selection for a session.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum SessionRateControl {
    /// Fixed QP for every picture — the historical behaviour.
    ConstantQp(i32),
    /// Feedback rate control per [`RateControlConfig`].
    Controlled(RateControlConfig),
    /// Constant quality target without a bit budget (the registry
    /// encoder's `rc=crf`): the value is the `crf` number, 0..=51,
    /// lower = better. Each picture's quantiser follows from the
    /// target and from what the pictures coded so far measured at
    /// their quantisers; pictures of middling complexity land near QP
    /// `crf + 5`. See the crate README, "Quality-targeted rate mode".
    ConstantQuality(f32),
}

/// Session configuration.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct SessionConfig {
    /// Picture width in luma samples (even — 4:2:0). A width that is
    /// not a multiple of 16 is coded on a padded grid with the
    /// §7.4.2.1.1 SPS cropping rectangle restoring it at the decoder.
    pub width: u32,
    /// Picture height in luma samples (even; padded + cropped like
    /// the width).
    pub height: u32,
    /// IDR period in frames: frame `n` is an IDR iff
    /// `n % gop_length == 0`. Must be >= 1 (1 = all-intra).
    pub gop_length: u32,
    /// Entropy coding: `false` = CAVLC (Baseline signalling), `true`
    /// = CABAC (Main signalling).
    pub cabac: bool,
    /// Number of consecutive non-reference B pictures coded between
    /// anchor pictures (0 = the historical IDR + linear P chain).
    /// B slices require Main profile, so any `b_frames > 0` promotes
    /// a CAVLC session's signalling from Baseline to Main
    /// (`profile_idc = 77`). The mini-GOP before an IDR (and at
    /// [`EncoderSession::finish`]) is truncated so every B always has
    /// a following anchor in the same coded video sequence: the
    /// session never predicts across an IDR.
    pub b_frames: u32,
    /// QP policy.
    pub rate_control: SessionRateControl,
    /// Round-453 — attach a §D.1.8 `recovery_point` SEI
    /// (`recovery_frame_cnt = 0`, `exact_match_flag = 1`) to every IDR
    /// access unit, marking it as an exact random-access point.
    pub recovery_point_sei: bool,
    /// Code luma only: `chroma_format_idc = 0` (4:0:0) under High
    /// profile (100, §A.2.4 — Baseline / Main have no monochrome
    /// format). The Cb / Cr planes passed to the session are empty
    /// slices, and width / height may be odd (`CropUnitX = CropUnitY =
    /// 1`). Default `false` (4:2:0).
    pub monochrome: bool,
    /// Search / decision effort for I and P pictures, see
    /// [`EncoderConfig::effort`]. Default 1.
    pub effort: u8,
    /// Reference pictures a P picture may predict from (1..=16),
    /// 8-bit 4:2:0 only. The session lowers it to what the stream's
    /// level allows (Table A-1 `MaxDpbMbs`). Default 1.
    pub refs: u32,
    /// Constant-QP sessions, 8-bit 4:2:0: quantiser offset of IDR
    /// pictures relative to the session QP (negative = finer). `None`
    /// (default) derives it per GOP from the previous GOP: the smaller
    /// its P / B pictures were relative to its IDR picture, the more
    /// of the IDR's quality they inherited and the finer the next IDR
    /// is coded (−6..=−2; −5 for the first GOP; smaller magnitudes for
    /// GOPs under 12 pictures and none for an all-intra stream).
    /// `Some(0)` codes every picture at the session QP.
    pub i_qp_offset: Option<i32>,
    /// Adaptive quantisation strength, see
    /// [`EncoderConfig::aq_strength`]. Default 0 (off).
    pub aq_strength: f32,
    /// High profile (100) with the 8x8 transform: per macroblock the
    /// 4x4 or the 8x8 luma transform for inter residuals, and
    /// Intra_8x8 next to Intra_4x4 / Intra_16x16, each chosen by cost.
    /// Default `false`.
    pub transform_8x8: bool,
    /// Quantiser offset of B pictures relative to the P pictures
    /// (constant-QP and quality-targeted sessions, 8-bit 4:2:0 /
    /// 4:0:0): nothing is predicted from a B picture, so its
    /// distortion is paid once. Default 2.
    pub b_qp_offset: i32,
}

impl SessionConfig {
    /// Set [`SessionConfig::transform_8x8`].
    #[must_use]
    pub fn with_transform_8x8(mut self, v: bool) -> Self {
        self.transform_8x8 = v;
        self
    }

    /// Set [`SessionConfig::b_qp_offset`].
    #[must_use]
    pub fn with_b_qp_offset(mut self, v: i32) -> Self {
        self.b_qp_offset = v;
        self
    }

    /// Set [`SessionConfig::aq_strength`].
    #[must_use]
    pub fn with_aq_strength(mut self, v: f32) -> Self {
        self.aq_strength = v;
        self
    }

    /// Set [`SessionConfig::i_qp_offset`].
    #[must_use]
    pub fn with_i_qp_offset(mut self, v: Option<i32>) -> Self {
        self.i_qp_offset = v;
        self
    }

    /// Set [`SessionConfig::refs`].
    #[must_use]
    pub fn with_refs(mut self, v: u32) -> Self {
        self.refs = v;
        self
    }

    /// Set [`SessionConfig::effort`].
    #[must_use]
    pub fn with_effort(mut self, v: u8) -> Self {
        self.effort = v;
        self
    }

    /// Set [`SessionConfig::monochrome`].
    #[must_use]
    pub fn with_monochrome(mut self, v: bool) -> Self {
        self.monochrome = v;
        self
    }

    /// Fixed-QP session, CAVLC, one-second GOP at 30 fps.
    pub fn constant_qp(width: u32, height: u32, qp: i32) -> Self {
        Self {
            width,
            height,
            gop_length: 30,
            cabac: false,
            b_frames: 0,
            rate_control: SessionRateControl::ConstantQp(qp),
            recovery_point_sei: false,
            monochrome: false,
            effort: 1,
            refs: 1,
            i_qp_offset: None,
            aq_strength: 0.0,
            b_qp_offset: 2,
            transform_8x8: false,
        }
    }

    /// Quality-targeted session ([`SessionRateControl::ConstantQuality`]),
    /// CAVLC, one-second GOP at 30 fps.
    pub fn constant_quality(width: u32, height: u32, crf: f32) -> Self {
        Self {
            rate_control: SessionRateControl::ConstantQuality(crf),
            ..Self::constant_qp(width, height, 26)
        }
    }

    /// Rate-controlled session, CAVLC.
    pub fn rate_controlled(width: u32, height: u32, rc: RateControlConfig) -> Self {
        Self {
            width,
            height,
            gop_length: 30,
            cabac: false,
            b_frames: 0,
            rate_control: SessionRateControl::Controlled(rc),
            recovery_point_sei: false,
            monochrome: false,
            effort: 1,
            refs: 1,
            i_qp_offset: None,
            aq_strength: 0.0,
            b_qp_offset: 2,
            transform_8x8: false,
        }
    }
}

/// Coding kind of one session access unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionFrameKind {
    /// IDR anchor (stream random-access point).
    Idr,
    /// P anchor (reference picture predicting from the previous
    /// anchor).
    P,
    /// Non-reference B picture between two anchors.
    B,
}

/// One encoded picture as returned by [`EncoderSession::encode_frame`]
/// / [`EncoderSession::push_frame`] (in decode order).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SessionFrame {
    /// Annex B bytes for this access unit: SPS + PPS + IDR slice on
    /// IDR frames, the P or B slice otherwise, plus any CBR filler
    /// NAL.
    pub annex_b: Vec<u8>,
    /// Whether this picture is an IDR (stream random-access point).
    pub is_idr: bool,
    /// Coding kind of this access unit.
    pub kind: SessionFrameKind,
    /// 0-based display index of the source picture this access unit
    /// codes. Equals the decode position for `b_frames == 0`
    /// sessions; with B pictures the anchor of each mini-GOP is
    /// emitted before the Bs that precede it in display order.
    pub display_index: u64,
    /// QP the picture was finally encoded at (after any VBV retry).
    pub qp: i32,
    /// Access-unit payload size in bits (excluding filler). Includes
    /// the HRD annotation SEI of rate-controlled sessions — those
    /// bits ride the same channel and the CPB model accounts for
    /// them.
    pub payload_bits: u64,
    /// Round-430 — bits of the HRD annotation SEI included in
    /// `payload_bits` (0 for constant-QP sessions). Lets quality-per-
    /// coding-bit comparisons (RD curves vs unannotated fixed-QP
    /// anchors) separate picture coding from metadata overhead.
    pub sei_bits: u64,
    /// Filler bits appended after the picture (CBR underspend), 0
    /// otherwise.
    pub filler_bits: u64,
}

impl SessionFrame {
    /// Build a [`SessionFrame`] from all of its fields.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        annex_b: Vec<u8>,
        is_idr: bool,
        kind: SessionFrameKind,
        display_index: u64,
        qp: i32,
        payload_bits: u64,
        sei_bits: u64,
        filler_bits: u64,
    ) -> Self {
        Self {
            annex_b,
            is_idr,
            kind,
            display_index,
            qp,
            payload_bits,
            sei_bits,
            filler_bits,
        }
    }
}

/// Largest magnitude of the automatic IDR quantiser offset for a GOP
/// of `gop_length` pictures: the fewer pictures inherit the IDR's
/// quality, the less a finer IDR pays (none at all for an all-intra
/// stream).
fn auto_i_qp_offset_cap(gop_length: u32) -> i32 {
    match gop_length {
        0 | 1 => 0,
        2..=3 => 2,
        4..=6 => 3,
        7..=11 => 4,
        _ => 6,
    }
}

/// Automatic IDR quantiser offset before any GOP has been measured.
fn auto_i_qp_offset_start(gop_length: u32) -> i32 {
    -auto_i_qp_offset_cap(gop_length).min(5)
}

/// Automatic IDR quantiser offset from the size of an average later
/// picture of the previous GOP relative to its IDR picture.
fn auto_i_qp_offset(later_over_idr: f64, gop_length: u32) -> i32 {
    let magnitude = match later_over_idr {
        r if r < 0.12 => 6,
        r if r < 0.30 => 5,
        r if r < 0.45 => 4,
        r if r < 0.60 => 3,
        _ => 2,
    };
    -magnitude.min(auto_i_qp_offset_cap(gop_length))
}

/// Retained state of the most recent reference picture.
enum PrevPic {
    Idr(EncodedIdr),
    P(EncodedP),
}

impl PrevPic {
    fn as_ref(&self) -> EncodedFrameRef<'_> {
        match self {
            PrevPic::Idr(e) => EncodedFrameRef::from(e),
            PrevPic::P(e) => EncodedFrameRef::from(e),
        }
    }
}

/// The anchor that follows a B picture in display order
/// (`RefPicList1[0]`), coded just before it.
struct NextAnchor<'a> {
    pic: &'a PrevPic,
    /// Its interpolated luma planes, built on first use.
    hp: &'a OnceLock<HalfPel>,
    display_idx: u64,
}

/// One buffered display-order input picture (owned copy of the
/// tightly packed 4:2:0 planes) awaiting its mini-GOP anchor.
struct PendingFrame {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    /// Absolute 0-based display index.
    display_idx: u64,
}

impl PendingFrame {
    fn as_yuv(&self, width: u32, height: u32) -> YuvFrame<'_> {
        YuvFrame {
            width,
            height,
            y: &self.y,
            u: &self.u,
            v: &self.v,
        }
    }
}

/// Stateful GOP driver over the stateless [`Encoder`]. See the module
/// docs.
pub struct EncoderSession {
    enc: Encoder,
    cfg: SessionConfig,
    /// Coded grid (`cfg.width` x `cfg.height` rounded up to whole
    /// macroblocks) and the SPS cropping that restores the picture.
    geom: CodedGeometry,
    rc: Option<RateController>,
    /// The quality loop of a [`SessionRateControl::ConstantQuality`]
    /// session.
    quality: Option<QualityControl>,
    /// Round-430 — §E.1.2 NAL HRD block emitted in the SPS VUI of
    /// rate-controlled sessions; also supplies the §D.1.2 / §D.1.3
    /// field widths for the buffering_period / pic_timing SEI. `None`
    /// for constant-QP sessions (no HRD annotation).
    hrd: Option<HrdParameters>,
    /// Absolute display index of the next input picture (0-based;
    /// counts pictures ACCEPTED, which may still sit in `pending`).
    idx: u64,
    /// Access units emitted so far (decode order).
    encoded: u64,
    /// Display index of the current GOP's IDR picture.
    gop_start: u64,
    /// Decode-order access-unit counter within the current GOP
    /// (drives the §D.1.3 `cpb_removal_delay`, 2 clock ticks per AU).
    dec_in_gop: u64,
    /// §7.4.3 `frame_num` the NEXT reference picture will carry
    /// (modulo MaxFrameNum; resets to 0 at each IDR). A non-reference
    /// B carries the same value (§7.4.3: never PrevRefFrameNum itself).
    next_ref_frame_num: u32,
    /// Most recent anchor reference picture (None before the first
    /// frame and right after construction).
    prev: Option<PrevPic>,
    /// Interpolated luma planes of `prev`, built on first use.
    prev_hp: OnceLock<HalfPel>,
    /// Display index of `prev`.
    prev_display_idx: u64,
    /// Source luma of `prev` (coded size): macroblocks whose source
    /// did not change since are skipped without analysis.
    prev_src_y: Vec<u8>,
    /// Current automatic IDR quantiser offset and the statistics of
    /// the running GOP it is re-derived from.
    auto_i_offset: i32,
    gop_idr_bits: u64,
    gop_later_bits: u64,
    gop_later_count: u64,
    /// Earlier anchors still in the §8.2.5.3 sliding window, most
    /// recent first, with their interpolated planes.
    older: VecDeque<(PrevPic, OnceLock<HalfPel>)>,
    /// Active reference pictures for P pictures (level-capped).
    refs: usize,
    /// Display-order pictures buffered since the last anchor
    /// (`b_frames > 0` only; at most `b_frames` entries).
    pending: Vec<PendingFrame>,
    /// §7.4.3 `idr_pic_id` the next IDR access unit carries. Starts at
    /// 0 and advances by one per IDR (modulo 65536), so two consecutive
    /// IDR access units of one session never share the value — the
    /// rule that keeps an all-IDR stream (`gop_length == 1`) from
    /// collapsing into redundant slices of one picture at the decoder
    /// (§7.4.1.2.4 first-VCL-NAL detection compares `idr_pic_id`).
    next_idr_pic_id: u32,
    /// Worker budget ([`EncoderSession::set_threads`]); 1 = serial.
    threads: usize,
}

/// Round-430 — derive the §E.1.2 NAL HRD block from the rate-control
/// config. One CPB schedule (SchedSelIdx 0): BitRate is the Annex C
/// arrival (channel) rate, CpbSize the VBV size, `cbr_flag` set in CBR
/// mode. Values are coded at scale 0 (64-bit-per-second / 16-bit
/// granularity), rounded UP so the declared bucket never understates
/// the model.
fn session_hrd_parameters(rcfg: &RateControlConfig) -> HrdParameters {
    let arrival = match rcfg.mode {
        RateControlMode::Cbr => rcfg.target_bitrate,
        RateControlMode::CappedVbr => rcfg.max_bitrate.max(rcfg.target_bitrate),
    };
    HrdParameters {
        cpb_cnt_minus1: 0,
        bit_rate_scale: 0,
        cpb_size_scale: 0,
        // §E.2.2 — BitRate[0] = (bit_rate_value_minus1 + 1) << (6 + 0).
        bit_rate_value_minus1: vec![arrival.div_ceil(64) - 1],
        // §E.2.2 — CpbSize[0] = (cpb_size_value_minus1 + 1) << (4 + 0).
        cpb_size_value_minus1: vec![rcfg.vbv_buffer_bits.div_ceil(16) - 1],
        cbr_flag: vec![rcfg.mode == RateControlMode::Cbr],
        // 24-bit delay fields (90 kHz units) + 24-bit time_offset —
        // ample for any buffer this controller models.
        initial_cpb_removal_delay_length_minus1: 23,
        cpb_removal_delay_length_minus1: 23,
        dpb_output_delay_length_minus1: 23,
        time_offset_length: 24,
    }
}

/// Insert `sei` (a complete Annex B SEI NAL) immediately before the
/// first VCL NAL (type 1..=5) of `annex_b`. §7.4.1.2.3 — SEI NALs
/// must precede the slices of the access unit they describe; the
/// encoder entry points return `[SPS, PPS,] slice`, so the SEI slots
/// in right before the slice. Every NAL our encoder emits uses the
/// 4-byte start code.
fn insert_sei_before_first_vcl(annex_b: &[u8], sei: &[u8]) -> Vec<u8> {
    let mut insert_at = annex_b.len();
    let mut i = 0usize;
    while i + 4 < annex_b.len() {
        if annex_b[i..i + 4] == [0, 0, 0, 1] {
            let nal_type = annex_b[i + 4] & 0x1F;
            if (1..=5).contains(&nal_type) {
                insert_at = i;
                break;
            }
            i += 4;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(annex_b.len() + sei.len());
    out.extend_from_slice(&annex_b[..insert_at]);
    out.extend_from_slice(sei);
    out.extend_from_slice(&annex_b[insert_at..]);
    out
}

/// Maximum VBV re-encode attempts per picture. Each retry raises QP
/// by 2; 6 retries span +12 QP (4 quantiser-step doublings), which
/// caps any realistic overshoot.
const MAX_VBV_RETRIES: u32 = 6;

impl EncoderSession {
    /// Create a session. Panics on inconsistent config (zero or odd
    /// dimensions, `gop_length == 0`, invalid QP / rate parameters).
    pub fn new(cfg: SessionConfig) -> Self {
        assert!(cfg.gop_length >= 1, "gop_length must be >= 1");
        // The §8.2.1 POC lsb of our SPS spans 256 values at 2 per
        // picture; keep a whole mini-GOP well inside half that range
        // so the decoder's wrap heuristic never mis-orders it.
        assert!(cfg.b_frames <= 16, "b_frames must be <= 16");
        match cfg.rate_control {
            SessionRateControl::ConstantQp(qp) => {
                assert!((0..=51).contains(&qp), "constant QP out of 0..=51");
            }
            SessionRateControl::ConstantQuality(crf) => {
                assert!((0.0..=51.0).contains(&crf), "crf out of 0..=51");
            }
            SessionRateControl::Controlled(_) => {}
        }
        let chroma_format_idc = if cfg.monochrome { 0 } else { 1 };
        let geom = CodedGeometry::new(cfg.width, cfg.height, chroma_format_idc, true)
            .unwrap_or_else(|e| panic!("session picture size {}x{}: {e}", cfg.width, cfg.height));
        let mut ecfg = EncoderConfig::new(geom.coded_width, geom.coded_height);
        ecfg.crop_right = geom.coded_width - cfg.width;
        ecfg.crop_bottom = geom.coded_height - cfg.height;
        if cfg.monochrome {
            // §A.2.4 — High is the lowest profile with a 4:0:0 format.
            ecfg.chroma_format_idc = 0;
            ecfg.profile_idc = 100;
        }
        if cfg.transform_8x8 {
            // §A.2.4 — the 8x8 transform is a High-profile tool.
            ecfg.transform_8x8 = true;
            ecfg.profile_idc = 100;
        }
        ecfg.effort = cfg.effort;
        ecfg.aq_strength = cfg.aq_strength;
        // §A.3.1 — the decoded picture buffer the level grants.
        let pic_mbs = (geom.coded_width / 16) * (geom.coded_height / 16);
        let dpb_frames = (crate::h264_decoder::max_dpb_mbs_for_level(ecfg.level_idc, false)
            / pic_mbs)
            .clamp(1, 16);
        let refs = cfg.refs.clamp(1, dpb_frames);
        ecfg.max_num_ref_frames = ecfg.max_num_ref_frames.max(refs);
        let refs = refs as usize;
        if cfg.cabac {
            ecfg.cabac = true;
            ecfg.profile_idc = ecfg.profile_idc.max(77);
        }
        if cfg.b_frames > 0 {
            // §A.2.2 — Baseline forbids B slices: promote CAVLC
            // sessions to Main signalling. Both mini-GOP anchors must
            // survive the §8.2.5.3 sliding window for the Bs'
            // RefPicList0/RefPicList1.
            ecfg.profile_idc = ecfg.profile_idc.max(77);
            ecfg.max_num_ref_frames = ecfg.max_num_ref_frames.max(2);
        }
        // The PPS anchor QP. Per-frame QPs ride slice_qp_delta, so any
        // mid-range anchor works; the EncoderConfig default (26) keeps
        // fixed-QP streams byte-identical to the historical output
        // when the caller asks for QP 26.
        if let SessionRateControl::ConstantQp(qp) = cfg.rate_control {
            ecfg.qp = qp;
        }
        let quality = match cfg.rate_control {
            SessionRateControl::ConstantQuality(crf) => {
                let q = QualityControl::new(f64::from(crf));
                ecfg.qp = q.qp(0);
                Some(q)
            }
            _ => None,
        };
        let (rc, hrd) = match cfg.rate_control {
            SessionRateControl::ConstantQp(_) | SessionRateControl::ConstantQuality(_) => {
                (None, None)
            }
            SessionRateControl::Controlled(rcfg) => {
                // Round-430 — HRD/VUI signalling: annotate the stream
                // with §E.1.1 timing info + a §E.1.2 NAL HRD block
                // matching the Annex C leaky-bucket model the
                // controller runs, so the CBR contract is declared
                // in-band (buffering_period / pic_timing SEI carry the
                // per-AU schedule below).
                let hrd = session_hrd_parameters(&rcfg);
                ecfg.vui = Some(VuiParameters {
                    timing_info: Some(TimingInfo {
                        // §E.2.1 — frame duration = 2 clock ticks under
                        // fixed_frame_rate_flag (field-based ticks):
                        // fps = time_scale / (2 * num_units_in_tick).
                        num_units_in_tick: rcfg.fps_den,
                        time_scale: 2 * rcfg.fps_num,
                        fixed_frame_rate_flag: true,
                    }),
                    nal_hrd_parameters: Some(hrd.clone()),
                    low_delay_hrd_flag: Some(false),
                    ..VuiParameters::default()
                });
                (
                    Some(RateController::new(
                        rcfg,
                        geom.coded_width,
                        geom.coded_height,
                    )),
                    Some(hrd),
                )
            }
        };
        let quality_mode = quality.is_some();
        Self {
            enc: Encoder::new(ecfg),
            cfg,
            geom,
            rc,
            quality,
            hrd,
            idx: 0,
            encoded: 0,
            gop_start: 0,
            dec_in_gop: 0,
            next_ref_frame_num: 0,
            prev: None,
            prev_hp: OnceLock::new(),
            prev_display_idx: 0,
            prev_src_y: Vec::new(),
            // A quality-targeted stream may well be a single picture,
            // with nothing depending on it: its first IDR is coded only
            // two finer than the level; later ones take the offset
            // measured on the GOP before them.
            auto_i_offset: if quality_mode {
                auto_i_qp_offset_start(cfg.gop_length).max(-2)
            } else {
                auto_i_qp_offset_start(cfg.gop_length)
            },
            gop_idr_bits: 0,
            gop_later_bits: 0,
            gop_later_count: 0,
            older: VecDeque::new(),
            refs,
            pending: Vec::new(),
            next_idr_pic_id: 0,
            threads: 1,
        }
    }

    /// Set the worker budget. `1` (the default) encodes on the calling
    /// thread only. Above one:
    ///
    /// * the motion search of every macroblock of a P / B picture runs
    ///   ahead of the macroblock loop on the budget's threads;
    /// * the B pictures of a mini-GOP — which reference only the two
    ///   anchors around them, never each other — are coded side by
    ///   side (constant-QP sessions; under rate control each picture's
    ///   quantiser depends on the size of the one before it).
    ///
    /// The access units are byte-identical for every budget. `0` is
    /// treated as `1`.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
        self.enc.set_threads(self.threads);
    }

    /// The worker budget in force.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// §7.4.3 `idr_pic_id` the next IDR access unit of this session
    /// will carry (0..=65535). Advances by one per IDR picture.
    pub fn next_idr_pic_id(&self) -> u32 {
        self.next_idr_pic_id
    }

    /// Continue the §7.4.3 `idr_pic_id` sequence of an earlier session
    /// (a mid-stream re-configuration), so the IDR opening this one
    /// never repeats the value of the IDR just before it.
    pub(crate) fn set_next_idr_pic_id(&mut self, id: u32) {
        self.next_idr_pic_id = id & 0xFFFF;
    }

    /// The SPS + PPS every IDR access unit of this session carries, as
    /// Annex B NAL units — available before the first picture so an
    /// out-of-band `avcC` record ([`crate::avcc`]) can be built up
    /// front.
    pub fn parameter_sets_annex_b(&self) -> Vec<u8> {
        self.enc.parameter_sets_annex_b(self.cfg.cabac)
    }

    /// Access the rate controller (diagnostics: average bitrate, CPB
    /// fullness). `None` for constant-QP sessions.
    pub fn rate_controller(&self) -> Option<&RateController> {
        self.rc.as_ref()
    }

    /// Number of access units emitted so far. With `b_frames > 0`
    /// this can trail the number of pictures pushed by up to
    /// `b_frames` until [`finish`](Self::finish) drains the tail.
    pub fn frames_encoded(&self) -> u64 {
        self.encoded
    }

    fn encode_at(
        &self,
        frame: &YuvFrame<'_>,
        is_idr: bool,
        frame_num: u32,
        poc_lsb: u32,
        qp: i32,
        row_budget_bits: Option<u64>,
    ) -> PrevPic {
        // 8-bit 4:2:0: both entropy coders share one mode-decision
        // core, so the reconstruction does not depend on the coder.
        if self.enc.uni_supported() {
            let (cabac, effort) = (self.cfg.cabac, self.cfg.effort.min(2));
            return if is_idr {
                PrevPic::Idr(self.enc.uni_idr(frame, qp, row_budget_bits, cabac, effort))
            } else {
                let prev = self.prev.as_ref().expect("P frame requires a reference");
                // RefPicList0: the retained anchors, most recent first.
                let (w, h) = (
                    self.geom.coded_width as usize,
                    self.geom.coded_height as usize,
                );
                let threads = self.enc.config().threads;
                let mut refs = Vec::with_capacity(1 + self.older.len());
                for (pic, hp) in std::iter::once((prev, &self.prev_hp))
                    .chain(self.older.iter().map(|(p, hp)| (p, hp)))
                {
                    let r = pic.as_ref();
                    let hp = hp.get_or_init(|| {
                        crate::encoder::uni::picture::interpolate(r.recon_y, w, h, threads)
                    });
                    refs.push((r, hp));
                }
                PrevPic::P(self.enc.uni_p(
                    frame,
                    &refs,
                    &self.prev_src_y,
                    frame_num,
                    poc_lsb,
                    qp,
                    row_budget_bits,
                    cabac,
                    effort,
                ))
            };
        }
        if is_idr {
            // Round 430 — rate-controlled sessions row-modulate IDR
            // pictures too (they are the largest of a CBR GOP; a
            // mid-frame overshoot used to cost a whole VBV re-encode).
            let e = match (self.cfg.cabac, row_budget_bits) {
                (true, Some(budget)) => self.enc.encode_idr_cabac_rate_adaptive(frame, qp, budget),
                (true, None) => self.enc.encode_idr_cabac_with_qp(frame, qp),
                (false, Some(budget)) => self.enc.encode_idr_rate_adaptive(frame, qp, budget),
                (false, None) => self.enc.encode_idr_with_qp(frame, qp),
            };
            PrevPic::Idr(e)
        } else {
            let prev = self.prev.as_ref().expect("P frame requires a reference");
            let r = prev.as_ref();
            // Rate control: MB-row QP modulation toward the
            // controller's per-frame target (round 420 CAVLC, round
            // 430 CABAC).
            let e = match (self.cfg.cabac, row_budget_bits) {
                (true, Some(budget)) => self
                    .enc
                    .encode_p_cabac_rate_adaptive(frame, &r, frame_num, poc_lsb, qp, budget),
                (true, None) => self
                    .enc
                    .encode_p_cabac_with_qp(frame, &r, frame_num, poc_lsb, qp),
                (false, Some(budget)) => self
                    .enc
                    .encode_p_rate_adaptive(frame, &r, frame_num, poc_lsb, qp, budget),
                (false, None) => self.enc.encode_p_with_qp(frame, &r, frame_num, poc_lsb, qp),
            };
            PrevPic::P(e)
        }
    }

    /// Encode a non-reference B picture between the retained previous
    /// anchor (`RefPicList0[0]`) and `next` (the mini-GOP's just-coded
    /// anchor, `RefPicList1[0]`). Rate-controlled sessions row-
    /// modulate B pictures like the anchors (round 443).
    #[allow(clippy::too_many_arguments)]
    fn encode_b_at(
        &self,
        enc: &Encoder,
        frame: &YuvFrame<'_>,
        next: &NextAnchor<'_>,
        display_idx: u64,
        frame_num: u32,
        poc_lsb: u32,
        qp: i32,
        row_budget_bits: Option<u64>,
    ) -> EncodedB {
        let l0 = self
            .prev
            .as_ref()
            .expect("B frame requires a previous anchor");
        let r0 = l0.as_ref();
        let r1 = next.pic.as_ref();
        // 8-bit 4:2:0 / 4:0:0: the shared mode-decision core.
        if enc.uni_supported() {
            let (w, h) = (
                self.geom.coded_width as usize,
                self.geom.coded_height as usize,
            );
            let threads = enc.config().threads;
            let hp0 = self.prev_hp.get_or_init(|| {
                crate::encoder::uni::picture::interpolate(r0.recon_y, w, h, threads)
            });
            let hp1 = next.hp.get_or_init(|| {
                crate::encoder::uni::picture::interpolate(r1.recon_y, w, h, threads)
            });
            let dist = (
                (display_idx - self.prev_display_idx) as i32,
                (next.display_idx - display_idx) as i32,
            );
            return enc.uni_b(
                frame,
                (r0, hp0),
                (r1, hp1),
                dist,
                frame_num,
                poc_lsb,
                qp,
                row_budget_bits,
                self.cfg.cabac,
                self.cfg.effort.min(2),
            );
        }
        match (self.cfg.cabac, row_budget_bits) {
            (true, Some(budget)) => {
                enc.encode_b_cabac_rate_adaptive(frame, &r0, &r1, frame_num, poc_lsb, qp, budget)
            }
            (true, None) => enc.encode_b_cabac_with_qp(frame, &r0, &r1, frame_num, poc_lsb, qp),
            (false, Some(budget)) => {
                enc.encode_b_rate_adaptive(frame, &r0, &r1, frame_num, poc_lsb, qp, budget)
            }
            (false, None) => enc.encode_b_with_qp(frame, &r0, &r1, frame_num, poc_lsb, qp),
        }
    }

    /// Encode the next frame in display order — `b_frames == 0`
    /// sessions only (exactly one access unit out per picture in).
    /// Plane layouts are tightly packed 4:2:0 (`y.len() == w*h`,
    /// `u/v.len() == w*h/4`).
    pub fn encode_frame(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> SessionFrame {
        assert_eq!(
            self.cfg.b_frames, 0,
            "encode_frame has no lookahead; use push_frame/finish with b_frames > 0"
        );
        let mut out = self.push_frame(y, u, v);
        debug_assert_eq!(out.len(), 1);
        out.pop().expect("b_frames == 0 emits one AU per picture")
    }

    /// Push the next frame in display order; returns the access units
    /// (decode order) this picture completed — empty while a mini-GOP
    /// is still buffering, the whole mini-GOP (anchor first, then its
    /// Bs) when this picture is an anchor. Call
    /// [`finish`](Self::finish) after the last picture to drain the
    /// buffered tail. Plane layouts are tightly packed 4:2:0.
    pub fn push_frame(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<SessionFrame> {
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        assert_eq!(y.len(), w * h, "luma plane size");
        let chroma_len = if self.cfg.monochrome { 0 } else { w * h / 4 };
        assert_eq!(u.len(), chroma_len, "cb plane size");
        assert_eq!(v.len(), chroma_len, "cr plane size");
        if self.geom.is_padded() {
            // §7.4.2.1.1 — code the padded grid; the SPS crops it back.
            let (cw, ch) = (
                self.geom.coded_width as usize,
                self.geom.coded_height as usize,
            );
            let py = self.geom.pad_plane(y, w, h, cw, ch);
            let pad_c = |p: &[u8]| {
                if p.is_empty() {
                    Vec::new()
                } else {
                    self.geom.pad_plane(p, w / 2, h / 2, cw / 2, ch / 2)
                }
            };
            let (pu, pv) = (pad_c(u), pad_c(v));
            return self.push_coded_frame(&py, &pu, &pv);
        }
        self.push_coded_frame(y, u, v)
    }

    /// [`push_frame`](Self::push_frame) on planes of the coded grid.
    fn push_coded_frame(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<SessionFrame> {
        let d = self.idx;
        self.idx += 1;
        let mut out = Vec::new();
        if d.is_multiple_of(u64::from(self.cfg.gop_length)) {
            // IDR slot. Any buffered pictures belong to the CLOSING
            // GOP: emit them first as a truncated mini-GOP (their
            // anchor is the last buffered picture — a B may never
            // predict from across the IDR).
            out.extend(self.flush_pending());
            self.gop_start = d;
            self.dec_in_gop = 0;
            self.next_ref_frame_num = 0;
            let frame = YuvFrame {
                width: self.geom.coded_width,
                height: self.geom.coded_height,
                y,
                u,
                v,
            };
            let (sf, pic) = self.encode_au(&frame, SessionFrameKind::Idr, d, None, None);
            self.set_prev(pic, true, y, d, OnceLock::new());
            out.push(sf);
        } else if self.cfg.b_frames == 0 {
            let frame = YuvFrame {
                width: self.geom.coded_width,
                height: self.geom.coded_height,
                y,
                u,
                v,
            };
            let (sf, pic) = self.encode_au(&frame, SessionFrameKind::P, d, None, None);
            self.set_prev(pic, false, y, d, OnceLock::new());
            out.push(sf);
        } else {
            self.pending.push(PendingFrame {
                y: y.to_vec(),
                u: u.to_vec(),
                v: v.to_vec(),
                display_idx: d,
            });
            if self.pending.len() as u32 == self.cfg.b_frames + 1 {
                out.extend(self.encode_minigop());
            }
        }
        out
    }

    /// Drain the buffered mini-GOP tail (if any) at end of stream.
    /// The last buffered picture anchors the tail as a P; the rest
    /// code as Bs between the two anchors, exactly like a truncated
    /// pre-IDR mini-GOP.
    pub fn finish(&mut self) -> Vec<SessionFrame> {
        self.flush_pending()
    }

    fn flush_pending(&mut self) -> Vec<SessionFrame> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        self.encode_minigop()
    }

    /// Encode the buffered mini-GOP in decode order: the LAST
    /// buffered picture is the P anchor (predicting from the previous
    /// anchor), the earlier ones are non-reference Bs between the two
    /// anchors. Clears the buffer and promotes the new anchor.
    fn encode_minigop(&mut self) -> Vec<SessionFrame> {
        let mut pend = std::mem::take(&mut self.pending);
        let anchor = pend.pop().expect("encode_minigop needs pending frames");
        let mut out = Vec::with_capacity(pend.len() + 1);

        let frame = anchor.as_yuv(self.geom.coded_width, self.geom.coded_height);
        let (sf, pic) = self.encode_au(&frame, SessionFrameKind::P, anchor.display_idx, None, None);
        out.push(sf);
        let anchor_pic = pic.expect("anchor encode returns a reference picture");
        let anchor_hp = OnceLock::new();
        let next = NextAnchor {
            pic: &anchor_pic,
            hp: &anchor_hp,
            display_idx: anchor.display_idx,
        };

        // The B pictures reference the two anchors only, so under a
        // thread budget a constant-QP session codes them side by side
        // (each one's own motion analysis shares what is left of the
        // budget); the access units come out in the same order with
        // the same bytes.
        let mut coded: Vec<Option<AuPic>> = pend.iter().map(|_| None).collect();
        if let (SessionRateControl::ConstantQp(qp), true) =
            (self.cfg.rate_control, self.threads > 1 && pend.len() > 1)
        {
            let side_by_side = self.threads.min(pend.len());
            let enc = self.enc.with_thread_budget(self.threads / side_by_side);
            let this = &*self;
            let (enc, anchor) = (&enc, &next);
            let cursor = std::sync::atomic::AtomicUsize::new(0);
            let work = || {
                let mut done = Vec::new();
                loop {
                    let k = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(b) = pend.get(k) else { break };
                    let frame = b.as_yuv(this.geom.coded_width, this.geom.coded_height);
                    let (frame_num, poc_lsb) = this.au_numbers(SessionFrameKind::B, b.display_idx);
                    let pic = this.encode_b_at(
                        enc,
                        &frame,
                        anchor,
                        b.display_idx,
                        frame_num,
                        poc_lsb,
                        this.b_qp(qp),
                        None,
                    );
                    done.push((k, AuPic::B(pic)));
                }
                done
            };
            let done: Vec<(usize, AuPic)> = std::thread::scope(|s| {
                let handles: Vec<_> = (1..side_by_side).map(|_| s.spawn(work)).collect();
                let mut all = work();
                for h in handles {
                    all.extend(h.join().expect("B picture worker"));
                }
                all
            });
            for (k, pic) in done {
                coded[k] = Some(pic);
            }
        }
        for (b, pre) in pend.iter().zip(coded) {
            let frame = b.as_yuv(self.geom.coded_width, self.geom.coded_height);
            let (sf, _) =
                self.encode_au(&frame, SessionFrameKind::B, b.display_idx, Some(&next), pre);
            out.push(sf);
        }
        let idr = matches!(anchor_pic, PrevPic::Idr(_));
        self.set_prev(
            Some(anchor_pic),
            idr,
            &anchor.y,
            anchor.display_idx,
            anchor_hp,
        );
        out
    }

    /// Install the anchor just coded as the most recent reference;
    /// the previous one moves into the sliding window (an IDR empties
    /// it, §8.2.1).
    fn set_prev(
        &mut self,
        pic: Option<PrevPic>,
        is_idr: bool,
        src_y: &[u8],
        display_idx: u64,
        hp: OnceLock<HalfPel>,
    ) {
        let Some(pic) = pic else {
            return;
        };
        self.prev_display_idx = display_idx;
        self.prev_src_y.clear();
        self.prev_src_y.extend_from_slice(src_y);
        let old = self.prev.replace(pic);
        let old_hp = std::mem::replace(&mut self.prev_hp, hp);
        if is_idr {
            self.older.clear();
        } else if let Some(old) = old
            && self.refs > 1
        {
            self.older.push_front((old, old_hp));
            self.older.truncate(self.refs - 1);
        }
    }

    /// Encode ONE access unit (any kind) with the session's SEI
    /// annotation, rate-control plan / VBV-retry / commit loop and
    /// CBR filler. Advances the decode-order counters; the caller
    /// stores the returned reference picture (anchors only) once the
    /// mini-GOP's Bs — which predict from the PREVIOUS anchor — are
    /// done.
    fn encode_au(
        &mut self,
        frame: &YuvFrame<'_>,
        kind: SessionFrameKind,
        display_idx: u64,
        l1: Option<&NextAnchor<'_>>,
        precoded: Option<AuPic>,
    ) -> (SessionFrame, Option<PrevPic>) {
        let is_idr = kind == SessionFrameKind::Idr;
        let disp_in_gop = display_idx - self.gop_start;
        if is_idr {
            // §7.4.3 — every IDR access unit of the session takes the
            // next idr_pic_id; the VBV retry loop below re-encodes the
            // SAME picture, so the value is fixed before the loop and
            // advanced once the access unit is committed.
            let id = self.next_idr_pic_id;
            self.enc.set_idr_pic_id(id);
        }
        let (frame_num, poc_lsb) = self.au_numbers(kind, display_idx);

        let rc_kind = match kind {
            SessionFrameKind::Idr => RcFrameKind::Idr,
            SessionFrameKind::P => RcFrameKind::P,
            SessionFrameKind::B => RcFrameKind::B,
        };

        // Round-430 — HRD annotation SEI: every rate-controlled AU
        // carries a §D.1.3 pic_timing (cpb_removal_delay in §E.2.1
        // clock ticks since the last buffering-period AU — 2 per
        // DECODE-ORDER access unit under the field-based tick — and
        // dpb_output_delay covering the B-reorder latency: with
        // `b_frames > 0` every picture is output one frame interval
        // after its display slot's removal time, so the delay is
        // `2 * (disp_in_gop + 1 - dec_in_gop)` ticks — 0 for each B
        // (decoded one AU after its display predecessor, output
        // immediately), `2 * (b_count + 1)` for the anchor decoded
        // ahead of its display slot; 0 for the reorder-free b_frames
        // == 0 sessions); IDR AUs additionally lead with a §D.1.2
        // buffering_period whose initial_cpb_removal_delay is the
        // controller's modelled CPB fill converted to 90 kHz units.
        // Round-453 — §D.1.8 recovery_point on IDR access units.
        let mut msgs: Vec<(u32, Vec<u8>)> = Vec::new();
        if self.cfg.recovery_point_sei && is_idr {
            msgs.push((6u32, build_recovery_point_payload(0, true, false, 0)));
        }
        let sei_nal: Option<Vec<u8>> = match (&self.hrd, &self.rc) {
            (Some(hrd), Some(rc)) => {
                if is_idr {
                    let rcfg = rc.config();
                    let arrival = match rcfg.mode {
                        RateControlMode::Cbr => f64::from(rcfg.target_bitrate),
                        RateControlMode::CappedVbr => {
                            f64::from(rcfg.max_bitrate.max(rcfg.target_bitrate))
                        }
                    };
                    // §D.2.2 — 90 kHz units; delay > 0 mandated.
                    let delay = ((90_000.0 * rc.cpb_fullness() / arrival).round() as u32).max(1);
                    let full =
                        (90_000.0 * f64::from(rcfg.vbv_buffer_bits) / arrival).round() as u32;
                    let offset = full.saturating_sub(delay);
                    msgs.push((
                        0u32,
                        build_buffering_period_payload(0, hrd, &[(delay, offset)]),
                    ));
                }
                let cpb_removal_delay = (2 * self.dec_in_gop) as u32;
                let dpb_output_delay = if self.cfg.b_frames > 0 {
                    let d = 2 * (disp_in_gop as i64 + 1 - self.dec_in_gop as i64);
                    debug_assert!(d >= 0, "negative dpb_output_delay");
                    d.max(0) as u32
                } else {
                    0
                };
                msgs.push((
                    1u32,
                    build_pic_timing_payload(hrd, cpb_removal_delay, dpb_output_delay),
                ));
                Some(build_sei_nal(&msgs))
            }
            _ if !msgs.is_empty() => Some(build_sei_nal(&msgs)),
            _ => None,
        };
        let sei_bits = sei_nal.as_ref().map_or(0, |s| 8 * s.len() as u64);

        let rc_plan = self
            .rc
            .as_ref()
            .map(|rc| (rc.plan_frame(rc_kind), rc.config().max_qp));
        let (pic, qp_used, filler_bits) = match rc_plan {
            None if self.quality.is_some() => {
                let mut qc = self.quality.take().expect("checked");
                let (stride, vw, vh) = (
                    self.geom.coded_width as usize,
                    self.cfg.width as usize,
                    self.cfg.height as usize,
                );
                let measure = |pic: &AuPic| match pic {
                    AuPic::Anchor(p) => {
                        picture_quality_db(frame.y, p.as_ref().recon_y, stride, vw, vh)
                    }
                    AuPic::B(_) => 0.0,
                };
                let out = match kind {
                    SessionFrameKind::Idr => {
                        // Finer than the level by the I offset; coded
                        // again while the measurement moves the level.
                        let off = self.cfg.i_qp_offset.unwrap_or(self.auto_i_offset);
                        let mut qp = qc.qp(off);
                        let mut pic = self.encode_pic(
                            frame,
                            kind,
                            display_idx,
                            frame_num,
                            poc_lsb,
                            qp,
                            None,
                            l1,
                        );
                        let mut db = measure(&pic);
                        for _ in 0..2 {
                            let moved = qc.correct_from_intra(off, db);
                            let next = qc.qp(off);
                            if !moved || next == qp {
                                break;
                            }
                            let again = self.encode_pic(
                                frame,
                                kind,
                                display_idx,
                                frame_num,
                                poc_lsb,
                                next,
                                None,
                                l1,
                            );
                            let db_again = measure(&again);
                            qc.observe_slope(qp, db, next, db_again);
                            (qp, pic, db) = (next, again, db_again);
                        }
                        (pic, qp, 0)
                    }
                    SessionFrameKind::P => {
                        let qp = qc.qp(0);
                        let pic = self.encode_pic(
                            frame,
                            kind,
                            display_idx,
                            frame_num,
                            poc_lsb,
                            qp,
                            None,
                            l1,
                        );
                        let skipped = match &pic {
                            AuPic::Anchor(PrevPic::P(e)) => e.skipped_mb_count,
                            _ => 0,
                        };
                        let mbs = (self.geom.coded_width / 16) * (self.geom.coded_height / 16);
                        qc.correct_from_inter(
                            measure(&pic),
                            1.0 - f64::from(skipped) / f64::from(mbs.max(1)),
                        );
                        (pic, qp, 0)
                    }
                    SessionFrameKind::B => {
                        // Nothing predicts from a B picture.
                        let qp = qc.qp(self.cfg.b_qp_offset);
                        let pic = self.encode_pic(
                            frame,
                            kind,
                            display_idx,
                            frame_num,
                            poc_lsb,
                            qp,
                            None,
                            l1,
                        );
                        (pic, qp, 0)
                    }
                };
                self.quality = Some(qc);
                out
            }
            None => {
                let mut qp = match self.cfg.rate_control {
                    SessionRateControl::ConstantQp(q) => q,
                    _ => unreachable!("handled above"),
                };
                // The IDR picture is the root of every prediction
                // chain of its GOP: it is coded finer than the P
                // pictures (see `SessionConfig::i_qp_offset`).
                if is_idr && self.enc.uni_supported() {
                    qp = (qp + self.cfg.i_qp_offset.unwrap_or(self.auto_i_offset)).clamp(0, 51);
                }
                if kind == SessionFrameKind::B {
                    qp = self.b_qp(qp);
                }
                // A constant-QP picture may have been coded already
                // (the B pictures of a mini-GOP under a thread budget).
                let pic = precoded.unwrap_or_else(|| {
                    self.encode_pic(frame, kind, display_idx, frame_num, poc_lsb, qp, None, l1)
                });
                (pic, qp, 0)
            }
            Some((plan, max_qp)) => {
                // MB-row modulation toward the controller's soft
                // target: anchors since rounds 420/430, B pictures
                // since round 443.
                // The macroblock-row QP modulation is a 4:2:0 path; a
                // monochrome session steers by the per-picture QP and
                // the VBV retry alone.
                let row_budget = (!self.cfg.monochrome).then_some(plan.target_bits.max(1.0) as u64);
                let mut qp = plan.qp;
                let mut pic = self.encode_pic(
                    frame,
                    kind,
                    display_idx,
                    frame_num,
                    poc_lsb,
                    qp,
                    row_budget,
                    l1,
                );
                // VBV hard-cap retry: the stateless encoder makes
                // re-encoding at a higher QP a pure call.
                for _ in 0..MAX_VBV_RETRIES {
                    let bits = sei_bits + 8 * au_annex_b(&pic).len() as u64;
                    if bits <= plan.max_bits || qp >= max_qp {
                        break;
                    }
                    qp = (qp + 2).min(max_qp);
                    pic = self.encode_pic(
                        frame,
                        kind,
                        display_idx,
                        frame_num,
                        poc_lsb,
                        qp,
                        row_budget,
                        l1,
                    );
                }
                // The SEI annotation rides the same channel — count it
                // in the committed AU size so the CPB model stays honest.
                let bits = sei_bits + 8 * au_annex_b(&pic).len() as u64;
                let outcome = self
                    .rc
                    .as_mut()
                    .expect("rc_plan is Some")
                    .commit_frame(rc_kind, qp, bits);
                (pic, qp, outcome.filler_bits)
            }
        };

        let payload_bits = sei_bits + 8 * au_annex_b(&pic).len() as u64;
        // GOP statistics for the automatic I / P quantiser offset: how
        // large an average later picture is relative to the IDR tells
        // how much of the IDR's quality the GOP inherits.
        if is_idr {
            if self.gop_later_count >= 4 && self.gop_idr_bits > 0 {
                let ratio = self.gop_later_bits as f64
                    / (self.gop_later_count as f64 * self.gop_idr_bits as f64);
                self.auto_i_offset = auto_i_qp_offset(ratio, self.cfg.gop_length);
            }
            self.gop_idr_bits = payload_bits;
            self.gop_later_bits = 0;
            self.gop_later_count = 0;
        } else {
            self.gop_later_bits += payload_bits;
            self.gop_later_count += 1;
        }
        let mut annex_b = match &sei_nal {
            // §7.4.1.2.3 — the SEI precedes the slices of its AU
            // (after SPS/PPS on IDR frames).
            Some(sei) => insert_sei_before_first_vcl(au_annex_b(&pic), sei),
            None => au_annex_b(&pic).to_vec(),
        };
        let mut emitted_filler = 0u64;
        if filler_bits > 0 {
            // Whole-NAL rounding: 6 fixed bytes (start code + header +
            // trailing) plus N ff_bytes. Emit only when the request
            // covers at least the fixed cost; the model absorbs the
            // sub-NAL remainder.
            let total_bytes = filler_bits.div_ceil(8);
            if total_bytes >= 6 {
                let ff = (total_bytes - 6) as usize;
                let nal = build_filler_nal(ff);
                emitted_filler = 8 * nal.len() as u64;
                annex_b.extend_from_slice(&nal);
            }
        }

        self.dec_in_gop += 1;
        self.encoded += 1;
        if is_idr {
            self.next_idr_pic_id = (self.next_idr_pic_id + 1) & 0xFFFF;
        }
        let anchor_pic = match pic {
            AuPic::Anchor(p) => {
                self.next_ref_frame_num = (frame_num + 1) & 0xFF;
                Some(p)
            }
            AuPic::B(_) => None,
        };

        (
            SessionFrame {
                annex_b,
                is_idr,
                kind,
                display_index: display_idx,
                qp: qp_used,
                payload_bits,
                sei_bits,
                filler_bits: emitted_filler,
            },
            anchor_pic,
        )
    }

    /// §7.4.3 `frame_num` and §8.2.1 POC lsb of the access unit of
    /// `kind` at display index `display_idx`, given the session state
    /// at the point the access unit is coded.
    fn au_numbers(&self, kind: SessionFrameKind, display_idx: u64) -> (u32, u32) {
        let disp_in_gop = display_idx - self.gop_start;
        // §7.4.3 — frame_num counts reference pictures modulo
        // MaxFrameNum (our SPS: log2_max_frame_num = 8) and resets at
        // IDR. "The value of frame_num for the current picture shall
        // not be equal to PrevRefFrameNum" (the exceptions concern
        // field pairs): a non-reference B carries the frame_num of the
        // reference picture preceding it in decode order (its
        // mini-GOP's anchor) plus one — the value the next reference
        // picture carries as well.
        let frame_num = match kind {
            SessionFrameKind::Idr => 0,
            SessionFrameKind::P => self.next_ref_frame_num & 0xFF,
            SessionFrameKind::B => self.next_ref_frame_num & 0xFF,
        };
        // §8.2.1 — POC lsb (8 bits in our SPS), display step 2 per
        // frame, resets at IDR.
        let poc_lsb = ((2 * disp_in_gop) & 0xFF) as u32;
        (frame_num, poc_lsb)
    }

    /// QP of a B picture in a constant-QP session whose P pictures
    /// are coded at `qp`.
    fn b_qp(&self, qp: i32) -> i32 {
        if self.enc.uni_supported() {
            (qp + self.cfg.b_qp_offset).clamp(0, 51)
        } else {
            qp
        }
    }

    /// Dispatch one picture encode by kind (pure — no session-state
    /// mutation, so the VBV retry loop can re-invoke it).
    #[allow(clippy::too_many_arguments)]
    fn encode_pic(
        &self,
        frame: &YuvFrame<'_>,
        kind: SessionFrameKind,
        display_idx: u64,
        frame_num: u32,
        poc_lsb: u32,
        qp: i32,
        row_budget_bits: Option<u64>,
        l1: Option<&NextAnchor<'_>>,
    ) -> AuPic {
        match kind {
            SessionFrameKind::Idr | SessionFrameKind::P => AuPic::Anchor(self.encode_at(
                frame,
                kind == SessionFrameKind::Idr,
                frame_num,
                poc_lsb,
                qp,
                row_budget_bits,
            )),
            SessionFrameKind::B => AuPic::B(self.encode_b_at(
                &self.enc,
                frame,
                l1.expect("B encode requires the mini-GOP anchor"),
                display_idx,
                frame_num,
                poc_lsb,
                qp,
                row_budget_bits,
            )),
        }
    }
}

/// One encoded access unit before session packaging.
enum AuPic {
    Anchor(PrevPic),
    B(EncodedB),
}

fn au_annex_b(p: &AuPic) -> &[u8] {
    match p {
        AuPic::Anchor(PrevPic::Idr(e)) => &e.annex_b,
        AuPic::Anchor(PrevPic::P(e)) => &e.annex_b,
        AuPic::B(e) => &e.annex_b,
    }
}
