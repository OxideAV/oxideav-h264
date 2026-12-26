//! H.264 decoder scaffold exposed through the `oxideav_core::Decoder`
//! trait so containers + players can route packets at us.
//!
//! What this scaffold currently does:
//! 1. Accepts Annex B byte-stream packets or AVCC-framed packets
//!    (length prefix size taken from `extradata` when present — an
//!    `AVCDecoderConfigurationRecord` per ISO/IEC 14496-15).
//! 2. Walks NAL units through [`crate::decoder::Decoder`] which
//!    captures SPS/PPS and emits parsed slice headers.
//! 3. Maintains a decoded picture store ([`crate::ref_store::RefPicStore`])
//!    across pictures so P/B slices have reference pictures for
//!    motion compensation (§8.2.4 / §8.2.5).
//! 4. For every slice it parses, the decoder derives POC (§8.2.1),
//!    builds the RefPicList0 / RefPicList1 that §8.4.2 inter
//!    prediction consumes, runs `reconstruct::reconstruct_slice`, and
//!    queues the reconstructed Picture as a `VideoFrame` for
//!    `receive_frame`.
//!
//! Known simplifications (see inline comments for details):
//! - **Access unit assembly**: §7.4.1.2.4 multi-slice assembly IS
//!   implemented — continuation slices land in the same Picture +
//!   MbGrid as the first slice, and we finalize the picture (push to
//!   DPB + output queue) when a slice opens a new primary coded picture
//!   or on AUD / EndOfSequence / flush. Caveat: the deblocking pass in
//!   `reconstruct::reconstruct_slice` runs per-slice and walks the
//!   whole grid, so continuation slices may re-filter earlier slices'
//!   interior edges. See the comment on `handle_slice` for details.
//! - **Output ordering**: frames are emitted in display (POC) order
//!   via [`crate::dpb_output::DpbOutput`] per Annex C §C.2.2 / §C.4
//!   bumping process.
//! - **Field pictures (PAFF) / MBAFF**: PAFF field pictures
//!   (`field_pic_flag == 1`) decode as half-height pictures and the
//!   §C.4.4 driver pairs complementary opposite-parity fields into one
//!   full-height output frame. MBAFF (`mb_adaptive_frame_field_flag ==
//!   1`, `field_pic_flag == 0`) intra reconstructs; MBAFF inter (P/B)
//!   field-coded pairs are still deferred.
//! - **Reference picture list modification (RPLM)**: the ops are
//!   applied via `ref_list::modify_ref_pic_list`, but the underlying
//!   short-term / long-term derivation is a first pass and may not
//!   be fully spec-accurate for all streams.
//!
//! The trait is what oxideplay/oxideav-pipeline consumes; registering
//! this decoder (via [`crate::register`]) stops the "codec not found"
//! error on the first h264 packet.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use oxideav_core::Decoder;
use oxideav_core::{
    CodecId, CodecParameters, Error, Frame, Packet, Result, TimeBase, VideoFrame, VideoPlane,
};

use crate::decoder::{Decoder as H264Driver, Event};
use crate::dpb_output::{DpbOutput, OutputEntry, max_dpb_mbs_for_level};
use crate::frame_thread::{Deferred, FtProvider, FtRef, FtSliceWork, Pool, SharedPlanes};
use crate::mb_grid::MbGrid;
use crate::nal::{AnnexBSplitter, NalUnitType};
use crate::out_shape::{OutShape, ShapeTraits};
use crate::picture::Picture;
use crate::poc::{PocResult, PocSlice, PocSps, PocState, derive_poc};
use crate::ref_list::{self, DpbEntry, MmcoOp as RefMmcoOp, PicStructure, RefMarking, RplmOp};
use crate::ref_store::{RefPicProvider, RefPicStore};
use crate::sample_plane::{Samples, SamplesRef};
use crate::slice_header::{
    MmcoOp as SliceMmcoOp, RefPicListModificationOp as SliceRplmOp, SliceHeader, SliceType,
};
use crate::sps::{FrameCropMargins, Sps};
use crate::{reconstruct, slice_data};

/// A decoded picture on its way to `receive_frame`: ready, or still
/// being reconstructed on the frame-threading pool.
enum OutPic {
    Ready(VideoFrame),
    Pending(Arc<SharedPlanes>),
}

/// A picture queued for output together with the stream-level
/// description of its frame (what `output_params` answers once
/// `receive_frame` has returned it).
struct OutFrame {
    pic: OutPic,
    shape: OutShape,
}

/// The inputs of one §7.3.4 slice-data parse.
struct SdInput {
    rbsp: Vec<u8>,
    cursor: (usize, u8),
    header: SliceHeader,
    sps: Sps,
    pps: crate::pps::Pps,
}

/// The parsed slice data, with the slice's decoding-order checks when
/// it may decode under frame threading ([`reconstruct::FtPrecheck`]).
type SdResult =
    std::result::Result<(slice_data::SliceData, Option<reconstruct::FtPrecheck>), String>;

/// A slice-data parse queued on the pool when its NAL unit arrived.
type SdTask = Deferred<SdInput, SdResult>;

fn parse_sd(i: SdInput) -> SdResult {
    let sd =
        slice_data::parse_slice_data(&i.rbsp, i.cursor.0, i.cursor.1, &i.header, &i.sps, &i.pps)
            .map_err(|e| e.to_string())?;
    let pre = reconstruct::ft_precheck_applies(&i.header, &i.sps, &i.pps)
        .then(|| reconstruct::ft_precheck(&sd, &i.header, &i.sps, &i.pps));
    Ok((sd, pre))
}

/// An input event held back so the slice-data parses of the next few
/// slices run ahead on the pool. Replayed in arrival order.
enum Queued {
    /// `send_packet` of a packet with this pts / time base.
    Packet(Option<i64>, TimeBase),
    Event(Box<Event>, Option<Arc<SdTask>>),
}

/// Frame-threading state (worker budget above one).
struct FtState {
    pool: Pool,
    queue: VecDeque<Queued>,
    queued_slices: usize,
    /// The planes of reference pictures (by DPB key) reconstructed on
    /// the pool; their `ref_store` entries carry no samples.
    slots: HashMap<u32, Arc<SharedPlanes>>,
    /// Pictures whose sample stage is queued or running, oldest first.
    inflight: VecDeque<Arc<SharedPlanes>>,
    /// Bumped as each picture job ends.
    finished: Arc<crate::frame_thread::JobsFinished>,
}

/// A picture decoded under frame threading: the slices whose decoding
/// order part ran on the decoder thread, awaiting the sample stage.
#[derive(Default)]
struct FtPicture {
    works: Vec<FtSliceWork>,
    /// Per-macroblock refIdxL0 / refIdxL1 (per 8x8) the decoding-order
    /// checks of deferred inter macroblocks track.
    refs: Vec<[[i8; 4]; 2]>,
}

/// §7.4.1.2 / §7.4.1.2.4 — state carried forward across slices that
/// belong to the *same* primary coded picture.
///
/// Once a slice with first_mb_in_slice == 0 (and/or an AUD) opens a new
/// primary coded picture, a `PictureInProgress` is allocated. Each
/// subsequent slice that passes the §7.4.1.2.4 "same picture" test is
/// reconstructed into the *same* `pic` / `grid` so its macroblocks are
/// laid down alongside the earlier slices'. When a slice fails the test
/// (new primary coded picture) or an AUD / flush fires, the in-progress
/// picture is finalized (pushed into the DPB and output queue) and a
/// fresh one is started from the triggering slice.
struct PictureInProgress {
    /// Reconstructed samples.
    pic: Picture,
    /// MB metadata for the assembled picture. Carries §6.4.11 availability
    /// plus per-MB QP/CBP/etc. across slice boundaries so continuation
    /// slices see prior slices' MBs as neighbours during intra prediction
    /// and deblocking.
    grid: MbGrid,
    /// The `(nal_unit_type, nal_ref_idc, header)` of the *first* slice of
    /// this picture — the identity used for §7.4.1.2.4 comparisons against
    /// subsequent slices.
    first_nal_unit_type: u8,
    first_nal_ref_idc: u8,
    first_header: SliceHeader,
    /// True if any slice in the picture so far was a reference slice. A
    /// picture is a reference picture if *any* of its VCL NALs carries
    /// nal_ref_idc != 0 — §7.4.1.2.1 / §7.4.1.2.4 require all slices to
    /// share the zero-ness of nal_ref_idc, so this is effectively the
    /// first slice's is_reference bit, but we OR it to be defensive.
    is_reference: bool,
    /// True if this is an IDR picture (any slice has nal_unit_type == 5).
    is_idr: bool,
    /// §8.2.1 POC result derived at the first slice. All slices of the
    /// same picture share the same POC per §7.4.1.2.4.
    poc: PocResult,
    /// §7.4.3 picture structure for DPB bookkeeping.
    structure: PicStructure,
    /// Packet pts to stamp onto the finalized VideoFrame.
    pts: Option<i64>,
    /// Packet time_base for rescaling downstream.
    time_base: TimeBase,
    /// §8.7 deblocking state from the *first* slice of the picture.
    /// Multi-slice pictures that vary deblocking_filter_idc / alpha_off /
    /// beta_off per slice are a known simplification — the JVT
    /// conformance streams we target encode uniform per-picture
    /// deblock offsets. Kept so `finalize_in_progress_picture` can run
    /// the §8.7 pass exactly once, after every slice has populated the
    /// shared Picture + MbGrid.
    deblock_enabled: bool,
    deblock_alpha_off: i32,
    deblock_beta_off: i32,
    /// §7.4.4 — per-MB `mb_field_decoding_flag` aggregated across every
    /// slice of the picture, indexed by picture-level macroblock
    /// address. `slice_data.mb_field_decoding_flags` is slice-local so
    /// we copy it into this picture-wide vector using the raw
    /// CurrMbAddr walk the slice data parser produced.
    mb_field_flags: Vec<bool>,
    /// §7.4.1.2.1 — SPS + PPS snapshots captured at the first slice's
    /// header-parse time. Used by `finalize_in_progress_picture` for
    /// deblocking instead of reading the driver's current "active"
    /// parameter sets, which may have been overwritten by a later PPS
    /// NAL carrying the same id but different scaling / qp-offset
    /// values (JVT CACQP3 exercises this path).
    sps: Sps,
    pps: crate::pps::Pps,
    /// True iff at least one slice of this picture has been
    /// successfully reconstructed. When `false` at finalize time the
    /// picture is dropped instead of being pushed into the DPB +
    /// output queue: emitting a never-painted picture (zeroed luma /
    /// chroma plus garbage residue from neighbour MBs) is a
    /// strictness divergence from common H.264 decoders, which reject the
    /// access unit outright when every slice fails CABAC / CAVLC
    /// parse. Caught by fuzz target `ffmpeg_oracle_decode` on
    /// crash-2ad9589f… (3 slices, all fail "read past end of
    /// bitstream") — see commit message for details.
    any_slice_succeeded: bool,
    /// Frame threading — `Some` when the picture's samples are
    /// reconstructed on the worker pool.
    ft: Option<FtPicture>,
}

/// §C.4.4 — a decoded PAFF field awaiting its complementary field so the
/// pair can be re-interleaved into a full-height output frame. Held
/// between the finalization of the first field of a complementary pair
/// and the arrival of the second field (opposite parity, same
/// access-unit `frame_num`).
struct PendingField {
    /// Reconstructed half-height field samples (field rows only).
    pic: Picture,
    /// `true` for a bottom field (the field occupies the odd output
    /// rows), `false` for a top field (even output rows).
    is_bottom: bool,
    /// `frame_num` of the field — a complementary pair shares it.
    frame_num: u32,
    /// The field's own PicOrderCnt (Top/BottomFieldOrderCnt). The frame's
    /// output POC is the minimum of the pair's two field POCs.
    field_poc: i32,
    /// Packet pts carried by whichever field opened the access unit.
    pts: Option<i64>,
    /// §7.4.2.1.1 — the frame cropping margins of the field's SPS,
    /// applied when the pair (or the lone field) is output.
    crop: FrameCropMargins,
    /// What the field's SPS fixes about the output frame.
    traits: ShapeTraits,
}

/// §8.1 — separate-colour-plane decode state (round 448). When the
/// active SPS carries `separate_colour_plane_flag == 1`, "the decoding
/// process is invoked three times: … the decoding process of NAL units
/// with a particular value of colour_plane_id is specified as if only
/// a coded video sequence with monochrome colour format with that
/// particular value of colour_plane_id would be present in the
/// bitstream" — so the driver literally keeps three monochrome
/// sub-decoders and routes every coded slice to the one selected by
/// its §7.4.3 `colour_plane_id`. Each sub-decoder runs the complete
/// monochrome pipeline (POC, reference marking, DPB, reconstruction,
/// §8.7 deblocking, §C.4 output ordering) on its own plane; the
/// outputs are re-assembled into one three-plane picture per access
/// unit (plane 0 → S_L, 1 → S_Cb, 2 → S_Cr).
struct ScpState {
    subs: [Box<H264CodecDecoder>; 3],
    /// Per-plane decoded (monochrome) frames awaiting their two
    /// siblings. The three sub-decoders run identical §8.2.1 / §C.4
    /// machinery on identical slice-header fields, so their output
    /// streams pair 1:1 in emission order.
    queues: [VecDeque<(VideoFrame, OutShape)>; 3],
}

impl ScpState {
    fn new(codec_id: &CodecId) -> Self {
        let mk = || {
            let mut d = H264CodecDecoder::new(codec_id.clone());
            d.scp_plane_mode = true;
            Box::new(d)
        };
        Self {
            subs: [mk(), mk(), mk()],
            queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
        }
    }
}

/// Registry factory — called by the codec registry when a container
/// wants a decoder for H.264.
pub fn make_decoder(params: &CodecParameters) -> Result<Box<dyn Decoder>> {
    let mut dec = H264CodecDecoder::new(params.codec_id.clone());
    if !params.extradata.is_empty() {
        dec.consume_extradata(&params.extradata)?;
    }
    Ok(Box::new(dec))
}

/// Full per-slice decoder with DPB wiring.
/// §7.3.2.9 — a partition-A slice held while its partition-B/C
/// payloads arrive (the partitions of one slice are consecutive in
/// the NAL stream, §7.4.1.2.3). Flushed — parsed + reconstructed —
/// when any non-partition-B/C event follows, or at stream end.
struct PendingDpSlice {
    nal_ref_idc: u8,
    header: SliceHeader,
    rbsp_a: Vec<u8>,
    cursor_a: (usize, u8),
    slice_id: u32,
    sps: Sps,
    pps: crate::pps::Pps,
    part_b: Option<(Vec<u8>, (usize, u8))>,
    part_c: Option<(Vec<u8>, (usize, u8))>,
}

pub struct H264CodecDecoder {
    codec_id: CodecId,
    /// NAL unit length-prefix size from `avcC`, when present. `None`
    /// means the input is treated as Annex B byte-stream.
    length_size: Option<u8>,
    driver: H264Driver,
    /// Last slice header we parsed — useful for probes / asserts.
    #[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
    pub last_slice: Option<SliceHeader>,
    /// Count of per-slice / per-picture reconstruction errors that were
    /// swallowed to keep the stream alive (skipped
    /// slices and a final picture that failed to finish). Zero means every slice fed so far decoded cleanly; any
    /// frame emitted while this is non-zero may be partial/concealed
    /// output. Diagnostic only — see [`Self::decode_error_count`].
    decode_errors: u64,
    eof: bool,
    /// §C.2.2 / §C.4 — POC-ordered output DPB. Entries live here until
    /// the bumping process releases them to `receive_frame`. Created
    /// lazily (or recreated on SPS change) from the active SPS's VUI
    /// bitstream restriction (§E.2.1), with an Annex A Table A-1
    /// fallback when the VUI block is absent.
    output_dpb: DpbOutput<OutFrame>,
    /// Pictures that have already been "bumped" from the DPB and are
    /// waiting for `receive_frame`. This covers both:
    /// 1. entries evicted by `DpbOutput::push` when the queue is full,
    ///    and
    /// 2. entries drained from the queue at an IDR / MMCO-5 so the
    ///    previous sequence's pictures are delivered in POC order
    ///    *before* the new sequence's first frames (§C.4).
    ///
    /// Also used to carry the `flush()` drain at EOF.
    ready: VecDeque<OutFrame>,
    /// Packet-level pts passed on the most recent `send_packet`. We
    /// stamp the first frame produced from that packet with it.
    pending_pts: Option<i64>,
    /// §7.3.2.9 — in-flight data-partitioned slice (partition A held
    /// until its B/C payloads arrive).
    pending_dp: Option<PendingDpSlice>,
    /// Packet time_base so downstream consumers can rescale.
    pending_time_base: TimeBase,

    // ---- DPB / cross-picture state (§8.2.1 / §8.2.4 / §8.2.5) -------
    /// Long-lived decoded picture store. Holds reconstructed Pictures
    /// by DPB slot key. The per-slice ref_pic_list_0 / _1 arrays are
    /// repopulated for every slice via `set_list_0` / `set_list_1`.
    ref_store: RefPicStore,
    /// DPB entry metadata (marking, POC, frame_num, …) in decode
    /// order. Parallel to the keys held in `ref_store`. §8.2.4 /
    /// §8.2.5 state-machine ops live on this vector.
    dpb_entries: Vec<DpbEntry>,
    /// §8.2.1 POC derivation state (prev_pic_order_cnt_msb, etc.).
    poc_state: PocState,
    /// Monotonic counter used to mint fresh DPB slot keys. Never
    /// reused within a stream so `RefPicStore` keys never alias — if
    /// this wraps we recycle (stream length in the billions of frames
    /// is not something we need to worry about). Store memory stays
    /// bounded despite the monotonic keys because every marking pass
    /// prunes pictures whose keys left `dpb_entries`
    /// (`prune_ref_store`).
    next_dpb_key: u32,
    /// Set when the previous *reference* picture's
    /// `dec_ref_pic_marking()` contained MMCO-5. Consumed by the next
    /// call to `derive_poc`. §8.2.1 NOTE 1.
    prev_had_mmco5: bool,
    /// For the §8.2.1.1 MMCO-5 hint — the previous reference
    /// picture's `TopFieldOrderCnt`, used only when `prev_had_mmco5`.
    prev_reference_top_foc: i32,
    /// §8.2.5.2 — `PrevRefFrameNum` kept for the gap-in-frame_num
    /// detection / non-existing reference-frame synthesis. Holds the
    /// `frame_num` of the most recent *reference* picture decoded in
    /// the current coded video sequence. Reset on IDR.
    ///
    /// When the next picture arrives with `frame_num` not equal to
    /// `(prev_ref_frame_num + 1) mod MaxFrameNum`, the spec §8.2.5.2
    /// procedure inserts synthetic "non-existing" short-term reference
    /// frames for each missing `frame_num` value.
    prev_ref_frame_num: Option<u32>,

    /// §7.4.1.2.1 — the picture geometry of the SPS active for the current
    /// coded video sequence (width and frame height in macroblocks, chroma
    /// format, luma and chroma bit depth), set by its IDR picture (or by the
    /// stream's first picture when it does not open on one). A non-IDR
    /// picture whose SPS gives another is refused: the active SPS changes
    /// only at an IDR access unit. Reset with the decoder.
    sequence_geometry: Option<(u32, u32, u32, u32, u32)>,

    /// D.2.8 — how decoding entered the current coded video sequence:
    /// `None` until the first picture since construction / `reset()`,
    /// `Some(false)` from an IDR picture, `Some(true)` from a non-IDR
    /// picture (random access, e.g. at a recovery point SEI message —
    /// broadcast streams carry no IDR at all). While `Some(true)`,
    /// references to pictures not available in the DPB (they precede
    /// the entry point) are inferred as references to all-intra
    /// mid-grey pictures (D.2.8 NOTE 3) instead of failing the slice.
    random_access_entry: Option<bool>,
    /// D.2.8 — `recovery_frame_cnt` of a recovery point SEI message
    /// that arrived since the last picture started; consumed by the
    /// next picture.
    recovery_point_pending: Option<u32>,
    /// D.2.8 — output gate after random access: pictures preceding the
    /// recovery point in output order are decoded (they may be
    /// references) but not output. `None` once decoding entered at an
    /// IDR picture or the gate was lifted (IDR, MMCO 5).
    recovery_gate: Option<RecoveryGate>,

    /// §7.4.1.2 / §7.4.1.2.4 — picture currently being assembled across
    /// one-or-more slice NAL units. `None` means no slice of the current
    /// access unit has been processed yet (either we haven't started, or
    /// the last picture was just finalized). Populated by the first
    /// slice of a primary coded picture and consumed by `finalize_picture`
    /// when the picture boundary is detected.
    in_progress: Option<PictureInProgress>,

    /// §C.4.4 — the first decoded field of an as-yet-incomplete
    /// complementary field pair (PAFF). `None` when the decoder is not
    /// mid-pair. When the second field of the pair is finalized the two
    /// half-height field pictures are re-interleaved into one full-height
    /// output frame.
    pending_field: Option<PendingField>,

    /// §8.1 / §7.4.2.1.1 — separate-colour-plane routing state,
    /// created lazily at the first coded slice whose SPS carries
    /// `separate_colour_plane_flag == 1`. See [`ScpState`].
    scp: Option<Box<ScpState>>,
    /// True on the three [`ScpState`] sub-decoders: this instance
    /// decodes ONE colour plane of a `separate_colour_plane_flag == 1`
    /// stream as a monochrome picture (ChromaArrayType == 0) instead
    /// of routing — the recursion stop for the §8.1 three-invocation
    /// process.
    scp_plane_mode: bool,

    // ---- ISO/IEC 14496-15 §5.2.4.1.1 avcC diagnostic snapshot --------
    /// `AVCProfileIndication` from the last `consume_extradata` call.
    /// Optional because Annex B streams have no avcC.
    avcc_profile_idc: Option<u8>,
    /// `AVCLevelIndication` from the last `consume_extradata` call.
    avcc_level_idc: Option<u8>,
    /// `chroma_format` from the §5.2.4.1.1 High-profile extension
    /// (`0` = monochrome, `1` = 4:2:0, `2` = 4:2:2, `3` = 4:4:4).
    avcc_chroma_format: Option<u8>,
    /// `bit_depth_luma_minus8 + 8` — only populated when the avcC
    /// record carries the §5.2.4.1.1 High-profile extension.
    avcc_bit_depth_luma: Option<u8>,
    /// `bit_depth_chroma_minus8 + 8` — only populated when the avcC
    /// record carries the §5.2.4.1.1 High-profile extension.
    avcc_bit_depth_chroma: Option<u8>,

    /// Worker budget from [`Decoder::set_execution_context`]. `1`
    /// (the default) decodes on the calling thread only; more spreads
    /// reconstruction and deblocking over worker threads. The output is
    /// identical for every value.
    threads: usize,
    /// Frame-threading state, created with the first packet decoded
    /// under a budget above one.
    ft: Option<FtState>,
    /// The queued slice-data parse of the slice event being handled.
    pending_sd: Option<Arc<SdTask>>,
    /// The parameter-set NAL units of the `avcC` record, replayed into
    /// the fresh NAL driver of a `reset` (a seek keeps the stream's
    /// out-of-band SPS / PPS).
    extradata_nals: Vec<Vec<u8>>,
    /// The description of the frame `receive_frame` returned last.
    emitted_shape: Option<OutShape>,
    /// `Decoder::output_params_generation` — bumped when a returned
    /// frame's description differs from the previous frame's.
    params_generation: u64,
    /// The first frame of a new shape, held back for one
    /// `receive_frame` call while the `Frame::StreamParams` event
    /// announcing its shape is returned in front of it.
    held_frame: Option<VideoFrame>,
}

/// Whether pictures decode without this NAL unit: §7.4.1 has decoders
/// ignore reserved and unspecified types, SEI is not required by the
/// decoding process (Annex D), and the delimiter / filler types carry no
/// picture data. A length prefix of 0 holds no unit at all.
fn nal_is_dispensable(nal: &[u8]) -> bool {
    nal.first().is_none_or(|&header| {
        matches!(
            NalUnitType::from_u8(header),
            NalUnitType::Sei
                | NalUnitType::AccessUnitDelimiter
                | NalUnitType::EndOfSequence
                | NalUnitType::EndOfStream
                | NalUnitType::FillerData
                | NalUnitType::PrefixNalUnit
                | NalUnitType::DepthParameterSet
                | NalUnitType::Reserved(_)
                | NalUnitType::Unspecified(_)
        )
    })
}

impl H264CodecDecoder {
    pub fn new(codec_id: CodecId) -> Self {
        // Start with a "generous" placeholder sizing (16 frames, the
        // Annex A upper bound from §A.3.1 item h, `Min(…, 16)`). The
        // first slice updates the sizing in `ensure_output_dpb_sized`
        // from the active SPS.
        Self {
            codec_id,
            length_size: None,
            driver: H264Driver::new(),
            last_slice: None,
            decode_errors: 0,
            eof: false,
            output_dpb: DpbOutput::<OutFrame>::new(16, 16),
            ready: VecDeque::new(),
            pending_pts: None,
            pending_dp: None,
            pending_time_base: TimeBase::new(1, 1),
            ref_store: RefPicStore::new(),
            dpb_entries: Vec::new(),
            poc_state: PocState::default(),
            next_dpb_key: 0,
            prev_had_mmco5: false,
            prev_reference_top_foc: 0,
            prev_ref_frame_num: None,
            sequence_geometry: None,
            random_access_entry: None,
            recovery_point_pending: None,
            recovery_gate: None,
            in_progress: None,
            pending_field: None,
            scp: None,
            scp_plane_mode: false,
            avcc_profile_idc: None,
            avcc_level_idc: None,
            avcc_chroma_format: None,
            avcc_bit_depth_luma: None,
            avcc_bit_depth_chroma: None,
            threads: 1,
            ft: None,
            pending_sd: None,
            extradata_nals: Vec::new(),
            emitted_shape: None,
            params_generation: 0,
            held_frame: None,
        }
    }

    /// Set the worker budget (see [`Decoder::set_execution_context`]).
    /// `0` is treated as `1`.
    ///
    /// With a budget above one, frame pictures (neither PAFF fields nor
    /// MBAFF, ChromaArrayType 0 / 1 / 2, no SP / SI slices or slice
    /// groups) are frame-threaded: slice data is parsed on a pool of
    /// `threads` workers as it arrives, the decoding-order work (§8.2
    /// POC, reference lists and marking, §8.4.1 motion) runs on the
    /// calling thread, and each picture's samples are reconstructed and
    /// deblocked on the pool while later pictures start, row by row as
    /// their references' rows complete. Frames come out in the same
    /// order with identical samples; `receive_frame` reports
    /// `NeedMore` while the next frame is still being reconstructed
    /// (and waits for it after `flush`), and the per-NAL bookkeeping
    /// ([`Self::decode_error_count`], `last_slice`) trails the input by
    /// up to a budget's worth of slices until `flush`.
    pub fn set_threads(&mut self, threads: usize) {
        let threads = threads.max(1);
        if threads != self.threads {
            // Finish the work of the old budget first: replay held-back
            // events and let in-flight pictures complete.
            self.ft_pump(true);
            self.ft_shutdown();
        }
        self.threads = threads;
    }

    /// §5.2.4.1.1 ISO/IEC 14496-15 — `AVCDecoderConfigurationRecord`.
    /// Picks up `lengthSizeMinusOne` and feeds the stored SPS + PPS NAL
    /// units through the driver. When `AVCProfileIndication` matches one
    /// of the High-family profiles whose §5.2.4.1.1 grammar extends the
    /// record (100 / 110 / 122 / 144), the trailing
    /// `chroma_format`/`bit_depth_luma_minus8`/`bit_depth_chroma_minus8`
    /// fields plus the `sequenceParameterSetExt` NAL list are also
    /// consumed (driver currently ignores SPS-Ext, but the parse must
    /// not silently leave bytes behind for downstream readers).
    ///
    /// Layout:
    /// ```text
    ///   u8  configurationVersion (= 1)
    ///   u8  AVCProfileIndication                 // §A.2 profile_idc
    ///   u8  profile_compatibility                // constraint set flags
    ///   u8  AVCLevelIndication                   // §A.3 level_idc
    ///   u8  reserved (6 bits, 111111) + lengthSizeMinusOne (2 bits)
    ///   u8  reserved (3 bits, 111) + numOfSequenceParameterSets (5 bits)
    ///     repeated numOfSequenceParameterSets times:
    ///       u16 sequenceParameterSetLength
    ///       <that many> sequenceParameterSetNALUnit
    ///   u8  numOfPictureParameterSets
    ///     repeated:
    ///       u16 pictureParameterSetLength
    ///       <that many> pictureParameterSetNALUnit
    ///   --- ISO/IEC 14496-15 §5.2.4.1.1 extension (profiles 100/110/122/144) ---
    ///   u8  reserved (6 bits, 111111) + chroma_format (2 bits)
    ///   u8  reserved (5 bits, 11111)  + bit_depth_luma_minus8 (3 bits)
    ///   u8  reserved (5 bits, 11111)  + bit_depth_chroma_minus8 (3 bits)
    ///   u8  numOfSequenceParameterSetExt
    ///     repeated:
    ///       u16 sequenceParameterSetExtLength
    ///       <that many> sequenceParameterSetExtNALUnit
    /// ```
    ///
    /// Per §5.2.4.1.1 `lengthSizeMinusOne` shall take the values 0, 1,
    /// or 3 (mapping to 1-, 2-, or 4-byte length prefixes). The value 2
    /// (3-byte prefix) is forbidden — reject it before storing.
    pub fn consume_extradata(&mut self, extra: &[u8]) -> Result<()> {
        if extra.len() < 7 {
            return Err(Error::invalid("h264: extradata shorter than avcC header"));
        }
        if extra[0] != 1 {
            return Err(Error::invalid("h264: avcC configurationVersion must be 1"));
        }
        self.extradata_nals.clear();
        let profile_idc = extra[1];
        // Capture, even though the driver picks them up again from the
        // SPS NAL — useful for diagnostics on streams where the avcC
        // header and in-band SPS disagree (the SPS wins).
        self.avcc_profile_idc = Some(profile_idc);
        self.avcc_level_idc = Some(extra[3]);
        let length_size_minus_one = extra[4] & 0x03;
        // §5.2.4.1.1 — lengthSizeMinusOne ∈ {0, 1, 3}. Value 2 (i.e. a
        // 3-byte length prefix) is forbidden by the spec; reject up
        // front so the AVCC framer never has to construct an illegal
        // splitter.
        if length_size_minus_one == 2 {
            return Err(Error::invalid(
                "h264: avcC lengthSizeMinusOne == 2 (3-byte prefix) forbidden by ISO/IEC 14496-15 §5.2.4.1.1",
            ));
        }
        self.length_size = Some(length_size_minus_one + 1);
        let num_sps = (extra[5] & 0x1f) as usize;
        let mut pos = 6;
        for _ in 0..num_sps {
            if pos + 2 > extra.len() {
                return Err(Error::invalid("h264: avcC truncated at SPS length"));
            }
            let len = u16::from_be_bytes([extra[pos], extra[pos + 1]]) as usize;
            pos += 2;
            if pos + len > extra.len() {
                return Err(Error::invalid("h264: avcC truncated at SPS body"));
            }
            let _ = self
                .driver
                .process_nal(&extra[pos..pos + len])
                .map_err(|e| Error::invalid(format!("h264 avcC SPS: {e}")))?;
            self.extradata_nals.push(extra[pos..pos + len].to_vec());
            pos += len;
        }
        if pos >= extra.len() {
            return Err(Error::invalid("h264: avcC truncated at PPS count"));
        }
        let num_pps = extra[pos] as usize;
        pos += 1;
        for _ in 0..num_pps {
            if pos + 2 > extra.len() {
                return Err(Error::invalid("h264: avcC truncated at PPS length"));
            }
            let len = u16::from_be_bytes([extra[pos], extra[pos + 1]]) as usize;
            pos += 2;
            if pos + len > extra.len() {
                return Err(Error::invalid("h264: avcC truncated at PPS body"));
            }
            let _ = self
                .driver
                .process_nal(&extra[pos..pos + len])
                .map_err(|e| Error::invalid(format!("h264 avcC PPS: {e}")))?;
            self.extradata_nals.push(extra[pos..pos + len].to_vec());
            pos += len;
        }

        // ISO/IEC 14496-15:2024 §5.3.2.1.2 — the chroma-format /
        // bit-depth / SPS-extension trailer follows the PPS array for
        // every AVCProfileIndication other than 66 / 77 / 88 (Baseline
        // / Main / Extended records never append these bytes, so their
        // parse cleanly ends with the PPS list above). Round 475 widened
        // the earlier 100 / 110 / 122 / 144 / 244 enumeration to the
        // 2024 rule (`avcc::AvcDecoderConfigurationRecord` mirrors it).
        if crate::avcc::AvcDecoderConfigurationRecord::has_extension_trailer(profile_idc) {
            // Some real-world MP4 muxers truncate the extension entirely
            // even for these profiles; if we're already past the end,
            // accept the record as-is rather than hard-fail.
            if pos >= extra.len() {
                return Ok(());
            }
            if pos + 4 > extra.len() {
                return Err(Error::invalid(
                    "h264: avcC truncated at High-profile extension header",
                ));
            }
            let chroma_format = extra[pos] & 0x03;
            let bit_depth_luma_minus8 = extra[pos + 1] & 0x07;
            let bit_depth_chroma_minus8 = extra[pos + 2] & 0x07;
            let num_sps_ext = extra[pos + 3] as usize;
            // §7.4.2.1.1 caps both bit_depth fields at 6 (i.e. 14-bit
            // pixel samples). Treat values outside 0..=6 as malformed:
            // an unbounded value here would mislead any downstream code
            // that picks the bit-depth out of the avcC header before
            // the SPS is parsed.
            if bit_depth_luma_minus8 > 6 {
                return Err(Error::invalid(format!(
                    "h264: avcC bit_depth_luma_minus8 = {bit_depth_luma_minus8} exceeds §7.4.2.1.1 cap"
                )));
            }
            if bit_depth_chroma_minus8 > 6 {
                return Err(Error::invalid(format!(
                    "h264: avcC bit_depth_chroma_minus8 = {bit_depth_chroma_minus8} exceeds §7.4.2.1.1 cap"
                )));
            }
            // §7.4.2.1.1 — chroma_format_idc ∈ {0, 1, 2, 3}. The 2-bit
            // field already saturates at 3 so any value is grammatically
            // valid; record it for diagnostic exposure.
            self.avcc_chroma_format = Some(chroma_format);
            self.avcc_bit_depth_luma = Some(8 + bit_depth_luma_minus8);
            self.avcc_bit_depth_chroma = Some(8 + bit_depth_chroma_minus8);
            pos += 4;
            for _ in 0..num_sps_ext {
                if pos + 2 > extra.len() {
                    return Err(Error::invalid("h264: avcC truncated at SPS-Ext length"));
                }
                let len = u16::from_be_bytes([extra[pos], extra[pos + 1]]) as usize;
                pos += 2;
                if pos + len > extra.len() {
                    return Err(Error::invalid("h264: avcC truncated at SPS-Ext body"));
                }
                // Drive the SPS-Ext NAL through the same parse path; the
                // driver may or may not have an SPS-Ext handler today,
                // but it MUST NOT panic, and a parse failure here means
                // the avcC is corrupt.
                let _ = self
                    .driver
                    .process_nal(&extra[pos..pos + len])
                    .map_err(|e| Error::invalid(format!("h264 avcC SPS-Ext: {e}")))?;
                self.extradata_nals.push(extra[pos..pos + len].to_vec());
                pos += len;
            }
        }
        Ok(())
    }

    /// `AVCProfileIndication` byte from the most recently consumed
    /// `avcC` record (ISO/IEC 14496-15 §5.2.4.1.1), if any.
    /// Returns `None` when this decoder was driven Annex B (no
    /// `consume_extradata` call) or before extradata is supplied.
    pub fn avcc_profile_idc(&self) -> Option<u8> {
        self.avcc_profile_idc
    }

    /// `AVCLevelIndication` byte from the most recently consumed `avcC`
    /// record, if any.
    pub fn avcc_level_idc(&self) -> Option<u8> {
        self.avcc_level_idc
    }

    /// `chroma_format` from the `avcC` High-profile extension
    /// (§5.2.4.1.1), if the record carried one. `0` = monochrome,
    /// `1` = 4:2:0, `2` = 4:2:2, `3` = 4:4:4.
    pub fn avcc_chroma_format(&self) -> Option<u8> {
        self.avcc_chroma_format
    }

    /// Luma bit depth from the `avcC` High-profile extension. The
    /// returned value is `bit_depth_luma_minus8 + 8` (so 8 ≤ x ≤ 14).
    pub fn avcc_bit_depth_luma(&self) -> Option<u8> {
        self.avcc_bit_depth_luma
    }

    /// Chroma bit depth from the `avcC` High-profile extension. The
    /// returned value is `bit_depth_chroma_minus8 + 8` (so 8 ≤ x ≤ 14).
    pub fn avcc_bit_depth_chroma(&self) -> Option<u8> {
        self.avcc_bit_depth_chroma
    }

    /// Number of per-slice / per-picture reconstruction errors that were
    /// swallowed so the stream could keep decoding (skipped
    /// slices; nothing is printed, reporting is left to the caller). Zero means every slice fed so far
    /// decoded cleanly; when non-zero, frames produced by this decoder
    /// instance may be partial (missing slices) rather than a faithful
    /// reconstruction. Resets with [`Decoder::reset`].
    #[doc(hidden)] // internal diagnostic — exposed for tests/fuzz; not part of the stable API
    pub fn decode_error_count(&self) -> u64 {
        self.decode_errors
    }

    /// §7.4.1.2.1 — the currently active SPS, or `None` before any slice
    /// has been processed.
    #[doc(hidden)] // internal diagnostic — exposed for tests/fuzz; not part of the stable API
    pub fn active_sps(&self) -> Option<&Sps> {
        self.driver.active_sps()
    }

    /// Look up a stored SPS by `seq_parameter_set_id` (§7.4.1.2.1,
    /// 0..=31).
    #[doc(hidden)] // internal diagnostic — exposed for tests/fuzz; not part of the stable API
    pub fn stored_sps(&self, id: u32) -> Option<&Sps> {
        self.driver.sps(id)
    }

    /// Number of reference pictures whose samples the decoder is
    /// currently holding (§8.2.5 DPB contents). Bounded by the DPB
    /// size for the active SPS — regression hook for the round-430
    /// unbounded-store fix.
    #[doc(hidden)] // internal diagnostic — exposed for tests/fuzz; not part of the stable API
    pub fn ref_picture_count(&self) -> usize {
        self.ref_store.stored_count()
    }

    /// Handle a single emitted driver event.
    fn handle_event(&mut self, ev: Event) -> Result<()> {
        // §7.4.1.2.3 — the partitions of a data-partitioned slice are
        // consecutive: any event other than a partition-B/C payload
        // means the pending partitioned slice is complete — decode it
        // before processing the new event.
        if !matches!(ev, Event::SliceDataPartitionBc { .. }) {
            self.flush_pending_dp_slice()?;
        }
        match ev {
            Event::Slice {
                nal_unit_type,
                nal_ref_idc,
                header,
                rbsp,
                slice_data_cursor,
                pps,
                sps,
            } => {
                self.last_slice = Some(header.clone());
                // §8.1 — a coded slice of a separate-colour-plane
                // stream routes to the monochrome sub-decoder of its
                // §7.4.3 colour_plane_id (unless THIS instance already
                // is one of those sub-decoders).
                if sps.separate_colour_plane_flag && !self.scp_plane_mode {
                    return self.route_scp_slice(
                        nal_unit_type,
                        nal_ref_idc,
                        header,
                        rbsp,
                        slice_data_cursor,
                        sps,
                        pps,
                    );
                }
                self.handle_slice(
                    nal_unit_type,
                    nal_ref_idc,
                    header,
                    rbsp,
                    slice_data_cursor,
                    sps,
                    pps,
                )
            }
            // §7.4.1.2.3 — Access Unit Delimiter explicitly marks an
            // access unit boundary. Any picture we've been assembling is
            // finalized here so the next slice opens a fresh one.
            Event::AccessUnitDelimiter(_) => {
                self.forward_event_to_scp_subs(&ev)?;
                self.finalize_in_progress_picture()?;
                Ok(())
            }
            // §7.3.2.5 / §7.3.2.6 — end of sequence / stream close any
            // picture currently being assembled.
            Event::EndOfSequence | Event::EndOfStream => {
                self.forward_event_to_scp_subs(&ev)?;
                self.finalize_in_progress_picture()?;
                Ok(())
            }
            // §7.3.2.9.1 — partition A opens a pending partitioned
            // slice (any previous one was flushed above).
            Event::SliceDataPartitionA {
                nal_ref_idc,
                header,
                slice_id,
                rbsp,
                slice_data_cursor,
                pps,
                sps,
            } => {
                if sps.separate_colour_plane_flag {
                    return Err(Error::invalid(
                        "h264: separate_colour_plane_flag with slice data partitioning is not supported",
                    ));
                }
                self.last_slice = Some(header.clone());
                self.pending_dp = Some(PendingDpSlice {
                    nal_ref_idc,
                    header,
                    rbsp_a: rbsp,
                    cursor_a: slice_data_cursor,
                    slice_id,
                    sps,
                    pps,
                    part_b: None,
                    part_c: None,
                });
                Ok(())
            }
            // §7.3.2.9.2/.3 — partition B/C payloads attach to the
            // pending partition A by slice_id.
            Event::SliceDataPartitionBc {
                is_c,
                slice_id,
                redundant_pic_cnt,
                rbsp,
                slice_data_cursor,
            } => {
                // §7.4.2.9.2 — partitions of redundant coded pictures
                // (redundant_pic_cnt > 0) may be discarded; the
                // primary picture's data is what we decode.
                if redundant_pic_cnt > 0 {
                    return Ok(());
                }
                let Some(pending) = self.pending_dp.as_mut() else {
                    return Err(Error::invalid(format!(
                        "h264: slice data partition {} (slice_id {slice_id}) without a preceding partition A",
                        if is_c { 'C' } else { 'B' },
                    )));
                };
                if pending.slice_id != slice_id {
                    return Err(Error::invalid(format!(
                        "h264: slice data partition {} slice_id {slice_id} does not match partition A slice_id {}",
                        if is_c { 'C' } else { 'B' },
                        pending.slice_id,
                    )));
                }
                let slot = if is_c {
                    &mut pending.part_c
                } else {
                    &mut pending.part_b
                };
                if slot.is_some() {
                    return Err(Error::invalid(format!(
                        "h264: duplicate slice data partition {} for slice_id {slice_id}",
                        if is_c { 'C' } else { 'B' },
                    )));
                }
                *slot = Some((rbsp, slice_data_cursor));
                Ok(())
            }
            // D.1.8 / D.2.8 — a recovery point SEI message marks its
            // access unit as a random-access entry point even when the
            // picture is not intra coded (gradual decoding refresh).
            Event::Sei(ref msgs) => {
                let cnt = msgs
                    .iter()
                    .filter(|m| m.payload_type == 6)
                    .find_map(|m| crate::sei::parse_recovery_point(&m.payload).ok())
                    .map(|rp| rp.recovery_frame_cnt);
                if cnt.is_some() {
                    self.forward_event_to_scp_subs(&ev)?;
                    self.recovery_point_pending = cnt;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Decode a held §7.3.2.9 partitioned slice (no-op when none is
    /// pending). The partition A's slice header runs the ordinary
    /// picture-bookkeeping path; the slice-data parse routes each
    /// macroblock's residual to the partition-B/C payloads.
    fn flush_pending_dp_slice(&mut self) -> Result<()> {
        let Some(pending) = self.pending_dp.take() else {
            return Ok(());
        };
        self.handle_slice_with_dp(
            // §7.4.1 — partition A's NAL type is 2 (never IDR; an IDR
            // picture cannot be data-partitioned, §7.4.3 idr_pic_id
            // presence is keyed on nal_unit_type == 5).
            2,
            pending.nal_ref_idc,
            pending.header,
            pending.rbsp_a,
            pending.cursor_a,
            pending.sps,
            pending.pps,
            Some((pending.part_b, pending.part_c)),
        )
    }

    /// §8.1 — route one coded slice of a `separate_colour_plane_flag
    /// == 1` stream to the monochrome sub-decoder selected by its
    /// §7.4.3 `colour_plane_id`, then re-assemble any completed
    /// plane triples into three-plane output frames.
    #[allow(clippy::too_many_arguments)] // mirrors Event::Slice's flat layout
    fn route_scp_slice(
        &mut self,
        nal_unit_type: u8,
        nal_ref_idc: u8,
        header: SliceHeader,
        rbsp: Vec<u8>,
        slice_data_cursor: (usize, u8),
        sps: Sps,
        pps: crate::pps::Pps,
    ) -> Result<()> {
        let plane = header.colour_plane_id as usize;
        if plane > 2 {
            return Err(Error::invalid(format!(
                "h264 slice_header: colour_plane_id {} out of range (§7.4.3 requires 0..=2)",
                header.colour_plane_id
            )));
        }
        let scp = self
            .scp
            .get_or_insert_with(|| Box::new(ScpState::new(&self.codec_id)));
        // The packet pts belongs to the access unit; the plane-0
        // (luma) sub-decoder stamps it and the merged frame reuses it.
        if plane == 0 {
            if let Some(pts) = self.pending_pts.take() {
                scp.subs[0].pending_pts = Some(pts);
            }
            scp.subs[0].pending_time_base = self.pending_time_base;
        }
        scp.subs[plane].handle_event(Event::Slice {
            nal_unit_type,
            nal_ref_idc,
            header,
            rbsp,
            slice_data_cursor,
            pps,
            sps,
        })?;
        self.drain_and_merge_scp();
        Ok(())
    }

    /// Forward a non-slice access-unit-boundary event (AUD /
    /// end-of-sequence / end-of-stream) to the three
    /// separate-colour-plane sub-decoders, when they exist.
    fn forward_event_to_scp_subs(&mut self, ev: &Event) -> Result<()> {
        if let Some(scp) = self.scp.as_mut() {
            for sub in scp.subs.iter_mut() {
                sub.handle_event(ev.clone())?;
            }
            self.drain_and_merge_scp();
        }
        Ok(())
    }

    /// Pull every frame the separate-colour-plane sub-decoders have
    /// released into the per-plane queues, then emit one three-plane
    /// frame per completed (S_L, S_Cb, S_Cr) triple (§8.1: "the output
    /// of each of the three decoding processes is assigned to the 3
    /// sample arrays of the current picture").
    fn drain_and_merge_scp(&mut self) {
        let Some(scp) = self.scp.as_mut() else {
            return;
        };
        for (sub, queue) in scp.subs.iter_mut().zip(scp.queues.iter_mut()) {
            while let Ok(shaped) = sub.receive_shaped() {
                queue.push_back(shaped);
            }
        }
        while scp.queues.iter().all(|q| !q.is_empty()) {
            let (y, y_shape) = scp.queues[0].pop_front().expect("checked non-empty");
            let (cb, _) = scp.queues[1].pop_front().expect("checked non-empty");
            let (cr, _) = scp.queues[2].pop_front().expect("checked non-empty");
            let mut planes = y.planes;
            // Each sub-decoder emitted a single-plane monochrome frame
            // of identical geometry (all three planes share the SPS).
            planes.extend(cb.planes);
            planes.extend(cr.planes);
            self.ready.push_back(OutFrame {
                pic: OutPic::Ready(VideoFrame { pts: y.pts, planes }),
                shape: y_shape.merged_planes(),
            });
        }
        // Anti-OOM guard for NON-conforming streams: §7.4.1.2 requires
        // every access unit to carry all three colour planes, so the
        // per-plane queues stay shallow on legal input. A malformed
        // stream feeding only one colour_plane_id would otherwise grow
        // its queue without bound — drop the oldest unpairable plane
        // pictures past a generous cap and count them as decode
        // errors.
        const SCP_QUEUE_CAP: usize = 64;
        let mut dropped = 0u64;
        for q in scp.queues.iter_mut() {
            while q.len() > SCP_QUEUE_CAP {
                q.pop_front();
                dropped += 1;
            }
        }
        self.decode_errors += dropped;
    }

    /// §7.4.1.2.4 — decide whether `header` opens a new primary coded
    /// picture, by comparing to the first slice of the
    /// `in_progress` picture. Returns true when any of the listed
    /// conditions in §7.4.1.2.4 differs (new picture) or when there is
    /// no picture currently in progress.
    ///
    /// The conditions enumerated in the spec (and used here):
    ///   * `frame_num` differs
    ///   * `pic_parameter_set_id` differs
    ///   * `field_pic_flag` differs
    ///   * `bottom_field_flag` differs (both being field pictures) — the
    ///     two fields of a complementary pair share `frame_num` but are
    ///     separate primary coded pictures
    ///   * `nal_ref_idc` is 0 for one and non-0 for the other
    ///   * `pic_order_cnt_lsb` differs  (pic_order_cnt_type == 0)
    ///   * `delta_pic_order_cnt_bottom` differs (pic_order_cnt_type == 0
    ///     and bottom_field_pic_order_in_frame_present_flag == 1)
    ///   * `delta_pic_order_cnt[0]` differs (pic_order_cnt_type == 1)
    ///   * `delta_pic_order_cnt[1]` differs (pic_order_cnt_type == 1 and
    ///     bottom_field_pic_order_in_frame_present_flag == 1)
    ///   * `IdrPicFlag` differs (one is IDR, the other isn't)
    ///   * `IdrPicFlag == 1` AND `idr_pic_id` differs
    fn is_first_vcl_of_new_picture(
        &self,
        nal_unit_type: u8,
        nal_ref_idc: u8,
        header: &SliceHeader,
    ) -> bool {
        let Some(in_progress) = self.in_progress.as_ref() else {
            return true;
        };
        let prev = &in_progress.first_header;
        let prev_idr = in_progress.first_nal_unit_type == 5;
        let curr_idr = nal_unit_type == 5;
        let prev_is_ref = in_progress.first_nal_ref_idc != 0;
        let curr_is_ref = nal_ref_idc != 0;

        if prev.frame_num != header.frame_num {
            return true;
        }
        if prev.pic_parameter_set_id != header.pic_parameter_set_id {
            return true;
        }
        if prev.field_pic_flag != header.field_pic_flag {
            return true;
        }
        // §7.4.1.2.4 — `bottom_field_flag` differs (when both are field
        // pictures). The top and bottom fields of a complementary pair
        // carry the same `frame_num` + `field_pic_flag` but are distinct
        // primary coded pictures; this is the condition that forces the
        // top field to finalize before the bottom field opens.
        if header.field_pic_flag && prev.bottom_field_flag != header.bottom_field_flag {
            return true;
        }
        if prev_is_ref != curr_is_ref {
            return true;
        }
        if prev.pic_order_cnt_lsb != header.pic_order_cnt_lsb {
            return true;
        }
        if prev.delta_pic_order_cnt_bottom != header.delta_pic_order_cnt_bottom {
            return true;
        }
        if prev.delta_pic_order_cnt[0] != header.delta_pic_order_cnt[0] {
            return true;
        }
        if prev.delta_pic_order_cnt[1] != header.delta_pic_order_cnt[1] {
            return true;
        }
        if prev_idr != curr_idr {
            return true;
        }
        if curr_idr && prev.idr_pic_id != header.idr_pic_id {
            return true;
        }
        false
    }

    /// Drive reconstruction for one slice NAL. Covers both the IDR
    /// and P/B paths.
    ///
    /// §7.4.1.2.4 multi-slice assembly: when this slice is a continuation
    /// of the in-progress picture (same frame_num / POC / IDR status etc.)
    /// we reconstruct straight into the existing Picture + MbGrid so the
    /// slice's macroblocks land alongside the earlier slices'. When this
    /// slice opens a new primary coded picture we first finalize the
    /// previous in-progress one (pushing it into the DPB + output queue)
    /// and then start a fresh Picture + MbGrid.
    ///
    /// Known limitation: reconstruct_slice runs a full-picture deblocking
    /// pass at the end (§8.7). For a continuation slice the earlier
    /// slices' macroblocks are still in the grid with `available == true`,
    /// so the deblocker may re-filter their interior edges — a slight
    /// over-filter. Proper behaviour would defer deblocking until all
    /// slices are in, but the deblocking helper is private to
    /// `reconstruct.rs` and cannot be invoked separately from here.
    /// In practice the artifact is minor compared to the coarse blocking
    /// you get with one-slice-per-picture assembly, which is the bug this
    /// replaces.
    #[allow(clippy::too_many_arguments)] // mirrors Event::Slice's flat layout
    fn handle_slice(
        &mut self,
        nal_unit_type: u8,
        nal_ref_idc: u8,
        header: SliceHeader,
        rbsp: Vec<u8>,
        cursor: (usize, u8),
        sps: Sps,
        pps: crate::pps::Pps,
    ) -> Result<()> {
        self.handle_slice_with_dp(
            nal_unit_type,
            nal_ref_idc,
            header,
            rbsp,
            cursor,
            sps,
            pps,
            None,
        )
    }

    /// [`handle_slice`] with optional §7.3.2.9 data-partition payloads
    /// (`(partition B, partition C)`, each `(rbsp, cursor)`).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn handle_slice_with_dp(
        &mut self,
        nal_unit_type: u8,
        nal_ref_idc: u8,
        header: SliceHeader,
        rbsp: Vec<u8>,
        cursor: (usize, u8),
        sps: Sps,
        pps: crate::pps::Pps,
        dp: Option<(
            Option<(Vec<u8>, (usize, u8))>,
            Option<(Vec<u8>, (usize, u8))>,
        )>,
    ) -> Result<()> {
        // §7.4.2.2 / §7.4.1.2 — a slice with `redundant_pic_cnt > 0`
        // belongs to a REDUNDANT coded picture: an approximation of
        // (part of) the primary picture that a decoder "may" use for
        // error recovery and may otherwise discard. We decode primary
        // data only — letting a redundant slice through here would
        // overwrite the primary picture's already-decoded macroblocks
        // with the approximation (the §7.4.1.2.4 first-VCL detection
        // deliberately keys on the PRIMARY picture's header fields, so
        // a redundant slice never opens a picture of its own).
        if header.redundant_pic_cnt > 0 {
            return Ok(());
        }

        // The SPS and PPS have been snapshotted at slice-header parse
        // time (see [`Event::Slice::pps`] for why — same-id PPS
        // re-transmission at access-unit boundaries, as in JVT CACQP3).
        let is_idr = nal_unit_type == 5;
        let is_reference = nal_ref_idc != 0;

        // §7.4.1.2.4 — first VCL of a primary coded picture?
        let starts_new_picture =
            self.is_first_vcl_of_new_picture(nal_unit_type, nal_ref_idc, &header);

        if starts_new_picture {
            // Finalize whatever was in progress before starting the new
            // picture with this slice.
            self.finalize_in_progress_picture()?;

            // §7.4.1.2.1 — the SPS active for a coded video sequence changes
            // only at an IDR access unit, so a re-sent SPS of another picture
            // size, chroma format or bit depth takes effect at the next IDR
            // picture. A non-IDR picture naming it would decode at the new
            // geometry against references of the old: refuse it.
            if matches!(nal_unit_type, 1 | 5) {
                let geometry = (
                    sps.pic_width_in_mbs(),
                    sps.pic_height_in_mbs(false),
                    sps.chroma_array_type(),
                    sps.bit_depth_luma_minus8,
                    sps.bit_depth_chroma_minus8,
                );
                match self.sequence_geometry {
                    Some(active) if !is_idr && active != geometry => {
                        return Err(Error::invalid(
                            "h264 slice: a non-IDR picture's SPS gives another picture size, chroma format or bit depth than its coded video sequence's (§7.4.1.2.1: a new one takes effect at an IDR picture)",
                        ));
                    }
                    _ => self.sequence_geometry = Some(geometry),
                }
            }

            // Frame threading — reconstruct this picture's samples on
            // the pool when it qualifies; otherwise the serial path
            // below reads reference samples, so the pool's pictures
            // must be complete and stored with their samples.
            let use_ft = self.threads > 1
                && dp.is_none()
                && reconstruct::ft_eligible_slice(&header, &sps, &pps);
            if !use_ft {
                self.ft_materialize();
            }

            // §7.4.3 + Annex A — `first_mb_in_slice` of the first
            // coded slice of a coded picture must be 0 when arbitrary
            // slice order (ASO) is not allowed. §A.2.1 (Baseline) and
            // §A.2.3 (Extended) DO allow ASO — the slices of a coded
            // picture may arrive in any order, so the picture-opening
            // slice may legitimately cover any macroblock range
            // (round 451: previously rejected unconditionally, which
            // blocked every ASO stream). For every other profile the
            // slices form a contiguous raster walk and a non-zero
            // opener is a conformance violation.
            //
            // The hazard this rejection used to guard — a hostile
            // stream whose "first" slices never cover the leading MBs,
            // which would emit a Frame::Video with zero-initialised
            // luma (fuzz oracle `crash-957ac808…`: 440 B, four IDR
            // slices all with `first_mb_in_slice == 2`) — is closed
            // independently by `finalize_in_progress_picture`'s
            // full-coverage check: a picture whose MbGrid still has
            // unavailable entries at finalize time is dropped, never
            // emitted. ASO streams that DO cover the whole picture
            // pass that check whatever order their slices arrived in.
            if header.first_mb_in_slice != 0 && !matches!(sps.profile_idc, 66 | 88) {
                return Err(Error::invalid(format!(
                    "h264 slice_header: first_mb_in_slice = {} for first slice of a coded picture (§7.4.3 / Annex A require 0 when ASO is not allowed — profile_idc {})",
                    header.first_mb_in_slice, sps.profile_idc
                )));
            }

            // D.2.8 — remember whether decoding entered this coded
            // video sequence at an IDR picture or at random access.
            // Random access is entered at an intra-coded picture or at
            // an access unit carrying a recovery point SEI message; a
            // stream cut at any other picture is skipped up to one.
            let recovery_point = self.recovery_point_pending.take();
            if is_idr {
                self.random_access_entry = Some(false);
                self.recovery_gate = None;
            } else if self.random_access_entry.is_none()
                && (recovery_point.is_some()
                    || matches!(header.slice_type, SliceType::I | SliceType::SI))
            {
                self.random_access_entry = Some(true);
                // D.2.8 recovery_frame_cnt — the recovery point is the
                // reference picture whose frame_num is the entry
                // picture's plus recovery_frame_cnt (modulo
                // MaxFrameNum); an intra entry without the message
                // recovers at itself.
                let cnt = recovery_point.unwrap_or(0);
                let max_frame_num = 1u32 << (sps.log2_max_frame_num_minus4 + 4);
                self.recovery_gate = Some(RecoveryGate::Waiting {
                    frame_num: header.frame_num.wrapping_add(cnt) % max_frame_num,
                    at_entry: cnt == 0,
                });
            }

            // §7.4.3 — frame_num discipline. When
            // `gaps_in_frame_num_value_allowed_flag` is 0 and the
            // current picture's `frame_num` differs from
            // `PrevRefFrameNum`, conformance requires `frame_num ==
            // (PrevRefFrameNum + 1) % MaxFrameNum` exactly. (Equality
            // with `PrevRefFrameNum` itself is the
            // second-field / non-reference-following-reference case and
            // is checked by the §7.4.1.2.4 picture-boundary logic.)
            //
            // §8.2.5.2 NOTE 2 — a jump in frame_num that the SPS does
            // not allow means reference pictures were lost (a damaged
            // broadcast, a dropped packet): infer an unintentional loss
            // and run the gap process below with concealment
            // placeholders, instead of rejecting every later picture
            // (a broadcast stream carries no IDR to resynchronise on).
            let mut inferred_loss = false;
            if !is_idr
                && !sps.gaps_in_frame_num_value_allowed_flag
                && let Some(prev) = self.prev_ref_frame_num
            {
                let max_frame_num = 1u32 << (sps.log2_max_frame_num_minus4 + 4);
                let expected = (prev + 1) % max_frame_num;
                inferred_loss = header.frame_num != prev && header.frame_num != expected;
            }

            // §8.2.5.2 — gaps in frame_num. When the stream signals a
            // gap (`frame_num != (PrevRefFrameNum + 1) mod MaxFrameNum`)
            // and the SPS allows gaps, synthesize "non-existing" short-term
            // reference frames for each missing value to keep the
            // sliding window + RPLM picNumX arithmetic aligned with the
            // encoder's view of the DPB.
            if !is_idr && (sps.gaps_in_frame_num_value_allowed_flag || inferred_loss) {
                self.fill_frame_num_gap(&sps, header.frame_num, inferred_loss)?;
            }

            // §8.2.1 — derive POC for this picture. All slices of the
            // same picture will share this value (§7.4.1.2.4).
            let poc_sps = make_poc_sps(&sps);
            let poc_slice = PocSlice {
                is_reference,
                is_idr,
                frame_num: header.frame_num,
                field_pic_flag: header.field_pic_flag,
                bottom_field_flag: header.bottom_field_flag,
                pic_order_cnt_lsb: header.pic_order_cnt_lsb,
                delta_pic_order_cnt_bottom: header.delta_pic_order_cnt_bottom,
                delta_pic_order_cnt: header.delta_pic_order_cnt,
                prev_had_mmco5: self.prev_had_mmco5,
                prev_reference_top_foc_for_mmco5: self.prev_reference_top_foc,
            };
            let poc = derive_poc(&poc_sps, &poc_slice, &mut self.poc_state)
                .map_err(|e| Error::invalid(format!("h264 POC: {e:?}")))?;

            // §7.4.2.1.1 eq. (7-26) — a PAFF field picture
            // (`field_pic_flag == 1`) is decoded as a half-height picture
            // (`PicHeightInMbs = FrameHeightInMbs / 2`). The in-progress
            // `pic` + `grid` are sized to the coded picture's own height;
            // the two complementary fields are re-interleaved into the
            // full-height output frame at picture-pairing time.
            let pic_height_in_mbs = sps.pic_height_in_mbs(header.field_pic_flag);
            let width_samples = sps.pic_width_in_mbs() * 16;
            let height_samples = pic_height_in_mbs * 16;
            let chroma_array_type = sps.chroma_array_type();
            let pic = Picture::new(
                width_samples,
                height_samples,
                chroma_array_type,
                sps.bit_depth_luma_minus8 + 8,
                sps.bit_depth_chroma_minus8 + 8,
            );
            let grid = MbGrid::new(sps.pic_width_in_mbs(), pic_height_in_mbs);
            let structure =
                pic_structure_from_flags(header.field_pic_flag, header.bottom_field_flag);

            // Consume the packet-level pts exactly once per access unit
            // — the first slice to open a picture gets it.
            let pts = self.pending_pts.take();
            let time_base = self.pending_time_base;

            let deblock_enabled = header.disable_deblocking_filter_idc != 1;
            let deblock_alpha_off = header.slice_alpha_c0_offset_div2 * 2;
            let deblock_beta_off = header.slice_beta_offset_div2 * 2;
            let mb_count = (sps.pic_width_in_mbs() * pic_height_in_mbs) as usize;
            let mb_field_flags = vec![false; mb_count];

            self.in_progress = Some(PictureInProgress {
                pic,
                grid,
                first_nal_unit_type: nal_unit_type,
                first_nal_ref_idc: nal_ref_idc,
                first_header: header.clone(),
                is_reference,
                is_idr,
                poc,
                structure,
                pts,
                time_base,
                deblock_enabled,
                deblock_alpha_off,
                deblock_beta_off,
                mb_field_flags,
                sps: sps.clone(),
                pps: pps.clone(),
                any_slice_succeeded: false,
                ft: use_ft.then(FtPicture::default),
            });
        }

        // Reconstruct this slice into the in-progress picture.
        self.reconstruct_slice_into_in_progress(
            nal_ref_idc,
            &header,
            &rbsp,
            cursor,
            &sps,
            &pps,
            dp,
        )?;

        Ok(())
    }

    /// Run `reconstruct::reconstruct_slice` against the currently
    /// in-progress picture's pic + grid. Also picks up any OR of
    /// `is_reference` so a picture is marked a reference picture as
    /// soon as any of its slices carries nal_ref_idc != 0 (§7.4.1.2.4
    /// requires this to be uniform across slices, but we're tolerant).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn reconstruct_slice_into_in_progress(
        &mut self,
        nal_ref_idc: u8,
        header: &SliceHeader,
        rbsp: &[u8],
        cursor: (usize, u8),
        sps: &Sps,
        pps: &crate::pps::Pps,
        dp: Option<(
            Option<(Vec<u8>, (usize, u8))>,
            Option<(Vec<u8>, (usize, u8))>,
        )>,
    ) -> Result<()> {
        // Parse slice_data — common to I / P / B paths. A §7.3.2.9
        // data-partitioned slice routes its residual reads to the
        // partition-B/C payloads.
        // Frame threading — a continuation slice the pool cannot take
        // (§7.3.2.9 partitioned, SP / SI, slice groups) turns the
        // picture serial: reconstruct what the earlier slices planned
        // right here, then carry on with the serial path.
        let ft_picture = self.in_progress.as_ref().is_some_and(|p| p.ft.is_some());
        let ft_slice =
            ft_picture && dp.is_none() && reconstruct::ft_eligible_slice(header, sps, pps);
        if ft_picture && !ft_slice {
            self.ft_convert_in_progress();
        }
        // The slice-data parse queued when the NAL unit arrived (frame
        // threading) is the same §7.3.4 parse of the same inputs.
        let queued = self.pending_sd.take();
        let (sd, precheck) = match (&dp, queued) {
            (None, Some(task)) => task
                .take()
                .unwrap_or_else(|| Err("slice data parser panicked".to_string())),
            (None, None) => {
                slice_data::parse_slice_data(rbsp, cursor.0, cursor.1, header, sps, pps)
                    .map(|sd| (sd, None))
                    .map_err(|e| e.to_string())
            }
            (Some((b, c)), _) => slice_data::parse_slice_data_partitioned(
                rbsp,
                cursor.0,
                cursor.1,
                b.as_ref().map(|(buf, cur)| (&buf[..], cur.0, cur.1)),
                c.as_ref().map(|(buf, cur)| (&buf[..], cur.0, cur.1)),
                header,
                sps,
                pps,
            )
            .map(|sd| (sd, None))
            .map_err(|e| e.to_string()),
        }
        .map_err(|e| Error::invalid(format!("h264 slice_data: {e}")))?;

        let in_progress = self
            .in_progress
            .as_mut()
            .expect("in_progress must have been seeded by handle_slice");

        // Update the reference bit for the whole picture if any slice
        // is a reference slice.
        if nal_ref_idc != 0 {
            in_progress.is_reference = true;
        }

        let current_structure = in_progress.structure;
        let current_bottom = matches!(current_structure, PicStructure::BottomField);
        let current_is_field = header.field_pic_flag;
        let pic_order_cnt = in_progress.poc.pic_order_cnt;
        let is_idr = in_progress.is_idr;
        // D.2.8 NOTE 3 — after random access, a list entry naming a
        // picture that precedes the entry point is inferred as an
        // all-intra mid-grey picture (see below).
        let random_access = self.random_access_entry == Some(true);

        // Build per-slice RefPicList0 / RefPicList1.
        //
        // Round-416 PAFF: a coded FIELD picture (`field_pic_flag == 1`)
        // initialises its lists through the §8.2.4.2.2/.2.4 +
        // §8.2.4.2.5 field process — per-field entries interleaved by
        // alternating parity starting from the current field's own
        // parity — and the §8.2.4.3 field RPLM (eq. 8-30..8-33 PicNum
        // forms). The plain frame init below sorts by per-field PicNum
        // only, which puts the complementary field of the CURRENT frame
        // (highest PicNum but opposite parity) at index 0 for a second
        // field — the §8.2.4.2.5 alternation instead starts with the
        // same-parity field of the previous frame.
        let mut l0_overrides: Vec<Option<Picture>> = Vec::new();
        let mut l1_overrides: Vec<Option<Picture>> = Vec::new();
        let mut l0_parities: Vec<Option<u8>> = Vec::new();
        let mut l1_parities: Vec<Option<u8>> = Vec::new();
        let mut l0_unit_keys: Vec<u32> = Vec::new();
        let mut l1_unit_keys: Vec<u32> = Vec::new();
        // §8.4.1.2.3 — per-entry frame-level (TopFOC, BottomFOC) of
        // FRAME-slice list units (per-field tb/td + eq. 8-182).
        let mut l0_focs: Vec<(i32, i32)> = Vec::new();
        let mut l1_focs: Vec<(i32, i32)> = Vec::new();
        // §8.4.1.2.1 Table 8-6 — the (top, bottom) stored-field keys
        // behind complementary-PAIR units of a FRAME slice's lists.
        let mut l0_pair_keys: Vec<Option<(u32, u32)>> = Vec::new();
        let mut l1_pair_keys: Vec<Option<(u32, u32)>> = Vec::new();
        let mut field_pocs_lt: Option<FieldListPocsLt> = None;
        let (list0, list1) = if is_idr {
            (Vec::new(), Vec::new())
        } else if current_is_field {
            let max_frame_num = 1u32 << (sps.log2_max_frame_num_minus4 + 4);
            let (mut fl0, mut fl1) = match header.slice_type {
                SliceType::P | SliceType::SP => (
                    ref_list::init_ref_pic_list_p_field(
                        &self.dpb_entries,
                        header.frame_num,
                        max_frame_num,
                        current_bottom,
                    ),
                    Vec::new(),
                ),
                SliceType::B => ref_list::init_ref_pic_lists_b_field(
                    &self.dpb_entries,
                    pic_order_cnt,
                    current_bottom,
                ),
                SliceType::I | SliceType::SI => (Vec::new(), Vec::new()),
            };
            // §8.2.4 — same all-'no reference picture' refusal as the
            // frame path below.
            if header.slice_type.has_list_0() && fl0.is_empty() && !random_access {
                return Err(Error::invalid(format!(
                    "h264 slice_header: {:?} field slice but the DPB holds no reference field (§8.2.4 RefPicList0 would be all 'no reference picture')",
                    header.slice_type
                )));
            }
            if header.slice_type.has_list_0() {
                let ops_l0: Vec<RplmOp> = header
                    .ref_pic_list_modification
                    .modifications_l0
                    .iter()
                    .map(slice_rplm_to_ref_rplm)
                    .collect();
                ref_list::modify_ref_pic_list_field(
                    &mut fl0,
                    &ops_l0,
                    &self.dpb_entries,
                    header.num_ref_idx_l0_active_minus1 + 1,
                    header.frame_num,
                    max_frame_num,
                    current_bottom,
                );
            }
            if header.slice_type.has_list_1() {
                let ops_l1: Vec<RplmOp> = header
                    .ref_pic_list_modification
                    .modifications_l1
                    .iter()
                    .map(slice_rplm_to_ref_rplm)
                    .collect();
                ref_list::modify_ref_pic_list_field(
                    &mut fl1,
                    &ops_l1,
                    &self.dpb_entries,
                    header.num_ref_idx_l1_active_minus1 + 1,
                    header.frame_num,
                    max_frame_num,
                    current_bottom,
                );
            }
            let r0 = Self::resolve_field_list(&self.dpb_entries, &self.ref_store, &fl0);
            let r1 = Self::resolve_field_list(&self.dpb_entries, &self.ref_store, &fl1);
            l0_overrides = r0.overrides;
            l1_overrides = r1.overrides;
            l0_parities = r0.parities;
            l1_parities = r1.parities;
            l0_unit_keys = r0.unit_keys;
            l1_unit_keys = r1.unit_keys;
            // Field lists: each entry is itself a field — its tb/td
            // POC is the per-field POC already carried in `pocs`.
            l0_focs = r0.pocs.iter().map(|&p| (p, p)).collect();
            l1_focs = r1.pocs.iter().map(|&p| (p, p)).collect();
            l0_pair_keys = vec![None; r0.keys.len()];
            l1_pair_keys = vec![None; r1.keys.len()];
            field_pocs_lt = Some((r0.pocs, r0.longterm, r1.pocs, r1.longterm));
            (r0.keys, r1.keys)
        } else {
            let max_frame_num = 1u32 << (sps.log2_max_frame_num_minus4 + 4);
            // §8.2.4.1 / §8.2.4.2.1 / §8.2.4.2.3 — a FRAME slice's
            // reference lists range over frame-level UNITS: decoded
            // reference frames and complementary reference field
            // PAIRS (two stored coded-field entries collapse into one
            // unit; non-paired reference fields are excluded).
            let (frame_units, pairings) = ref_list::collapse_field_pairs(&self.dpb_entries);
            let (mut l0, mut l1) = match header.slice_type {
                SliceType::P | SliceType::SP => (
                    ref_list::init_ref_pic_list_p(
                        &frame_units,
                        header.frame_num,
                        max_frame_num,
                        current_structure,
                        current_bottom,
                    ),
                    Vec::new(),
                ),
                SliceType::B => ref_list::init_ref_pic_lists_b(
                    &frame_units,
                    pic_order_cnt,
                    current_structure,
                    current_bottom,
                ),
                SliceType::I | SliceType::SI => (Vec::new(), Vec::new()),
            };

            // §8.2.4 — an inter-predicted (P/SP/B) slice with NO usable
            // reference picture in the DPB at all. §8.2.4.2.1 pads a
            // too-short RefPicList with "no reference picture" entries,
            // and referring to one of those is barred by conformance —
            // so when the initial list is completely empty every
            // ref_idx the slice could code is invalid before a single
            // macroblock is parsed. A stream can only be entered at an
            // IDR (or with the references it needs); decoding such a
            // slice — even one whose macroblocks all happen to be
            // intra-coded — silently fabricates a picture the encoder
            // never meant to exist on its own, so refuse it up front
            // like reference decoders do.
            if header.slice_type.has_list_0() && l0.is_empty() && !random_access {
                return Err(Error::invalid(format!(
                    "h264 slice_header: {:?} slice but the DPB holds no reference picture (§8.2.4 RefPicList0 would be all 'no reference picture')",
                    header.slice_type
                )));
            }

            if header.slice_type.has_list_0() {
                let ops_l0: Vec<RplmOp> = header
                    .ref_pic_list_modification
                    .modifications_l0
                    .iter()
                    .map(slice_rplm_to_ref_rplm)
                    .collect();
                ref_list::modify_ref_pic_list(
                    &mut l0,
                    &ops_l0,
                    &frame_units,
                    header.num_ref_idx_l0_active_minus1 + 1,
                    header.frame_num,
                    max_frame_num,
                    current_is_field,
                    current_bottom,
                );
            }
            if header.slice_type.has_list_1() {
                let ops_l1: Vec<RplmOp> = header
                    .ref_pic_list_modification
                    .modifications_l1
                    .iter()
                    .map(slice_rplm_to_ref_rplm)
                    .collect();
                ref_list::modify_ref_pic_list(
                    &mut l1,
                    &ops_l1,
                    &frame_units,
                    header.num_ref_idx_l1_active_minus1 + 1,
                    header.frame_num,
                    max_frame_num,
                    current_is_field,
                    current_bottom,
                );
            }

            // §8.4.2.1 — resolve each unit key: a complementary-pair
            // unit materialises the full-height reference frame by
            // re-interleaving its two stored half-height fields (top →
            // even rows, bottom → odd rows), stamped with the pair's
            // eq. 8-1 PicOrderCnt. Plain frame units resolve through
            // the store as before. POC / long-term metadata come from
            // the unit entries (a pair's POC is Min of its field POCs
            // — the stored top FIELD picture alone carries only its
            // own field POC).
            type FrameListResolution = (
                Vec<Option<Picture>>,
                Vec<i32>,
                Vec<bool>,
                Vec<(i32, i32)>,
                Vec<Option<(u32, u32)>>,
            );
            let resolve_frame_list = |keys: &[u32]| -> FrameListResolution {
                let mut overrides = Vec::with_capacity(keys.len());
                let mut pocs = Vec::with_capacity(keys.len());
                let mut lts = Vec::with_capacity(keys.len());
                let mut focs = Vec::with_capacity(keys.len());
                let mut pair_keys = Vec::with_capacity(keys.len());
                for &key in keys {
                    let unit = frame_units.iter().find(|u| u.dpb_key == key);
                    let pairing = pairings.iter().find(|p| p.unit_key == key);
                    let ov = pairing.and_then(|p| {
                        let top = self.ref_store.get_by_key(p.top_key)?;
                        let bottom = self.ref_store.get_by_key(p.bottom_key)?;
                        let mut merged = interleave_fields(top, bottom);
                        if let Some(u) = unit {
                            merged.pic_order_cnt = u.pic_order_cnt;
                            merged.frame_num = u.frame_num;
                        }
                        Some(merged)
                    });
                    overrides.push(ov);
                    pocs.push(unit.map(|u| u.pic_order_cnt).unwrap_or_else(|| {
                        self.ref_store
                            .get_by_key(key)
                            .map(|p| p.pic_order_cnt)
                            .unwrap_or(0)
                    }));
                    lts.push(unit.map(|u| u.is_long_term()).unwrap_or(false));
                    focs.push(
                        unit.map(|u| (u.top_field_order_cnt, u.bottom_field_order_cnt))
                            .unwrap_or((0, 0)),
                    );
                    pair_keys.push(pairing.map(|p| (p.top_key, p.bottom_key)));
                }
                (overrides, pocs, lts, focs, pair_keys)
            };
            let (ov0, pocs0, lt0, focs0, pk0) = resolve_frame_list(&l0);
            let (ov1, pocs1, lt1, focs1, pk1) = resolve_frame_list(&l1);
            l0_overrides = ov0;
            l1_overrides = ov1;
            l0_unit_keys = l0.clone();
            l1_unit_keys = l1.clone();
            l0_parities = vec![None; l0.len()];
            l1_parities = vec![None; l1.len()];
            l0_focs = focs0;
            l1_focs = focs1;
            l0_pair_keys = pk0;
            l1_pair_keys = pk1;
            field_pocs_lt = Some((pocs0, lt0, pocs1, lt1));

            (l0, l1)
        };

        // D.2.8 NOTE 3 — after random access, every list entry that
        // names no picture of the DPB refers to a picture preceding
        // the entry point; infer it as a picture of intra macroblocks
        // only (no motion for the §8.4.1.2 co-located derivation) with
        // mid-grey samples, Y = 1 << (BitDepthY - 1) and Cb = Cr =
        // 1 << (BitDepthC - 1), sized like the current picture (a
        // field for a field slice).
        if random_access && (list0.contains(&u32::MAX) || list1.contains(&u32::MAX)) {
            let mut grey = gray_picture(
                in_progress.pic.width_in_samples,
                in_progress.pic.height_in_samples,
                sps.chroma_array_type(),
                sps.bit_depth_luma_minus8 + 8,
                sps.bit_depth_chroma_minus8 + 8,
            );
            grey.non_existing = false;
            for (keys, overrides) in [(&list0, &mut l0_overrides), (&list1, &mut l1_overrides)] {
                overrides.resize(keys.len(), None);
                for (key, ov) in keys.iter().zip(overrides.iter_mut()) {
                    if *key == u32::MAX && ov.is_none() {
                        *ov = Some(grey.clone());
                    }
                }
            }
        }

        // §8.4.* — pixel reconstruction into the in-progress picture.
        // Stamp the current picture's POC + frame_num so §8.4.1.2.3
        // temporal-direct derivation can consult it. Idempotent across
        // the slices of a coded picture (§7.4.1.2.4 requires POC
        // consistency).
        in_progress.pic.pic_order_cnt = in_progress.poc.pic_order_cnt;
        in_progress.pic.frame_num = header.frame_num;
        // §8.4.1.2.1 Table 8-7 + §8.4.1.2.3 — the current picture's
        // coding structure, field parity and per-field order counts
        // feed the temporal-direct co-located derivation.
        in_progress.pic.coding_struct = if header.field_pic_flag {
            crate::picture::PicCodingStruct::Fld
        } else if sps.mb_adaptive_frame_field_flag {
            crate::picture::PicCodingStruct::Afrm
        } else {
            crate::picture::PicCodingStruct::Frm
        };
        in_progress.pic.is_bottom_field = header.bottom_field_flag;
        in_progress.pic.top_field_order_cnt = in_progress.poc.top_field_order_cnt;
        in_progress.pic.bottom_field_order_cnt = in_progress.poc.bottom_field_order_cnt;

        // §8.4.1.2.3 — precompute POCs + long-term flags for the
        // slice's RefPicList0. A later B-slice uses this picture as
        // the colocated picture and invokes MapColToList0 which
        // requires picture-identity lookup (by POC) back into the
        // list that was active when this picture was decoded.
        // Round-416 PAFF: field slices already computed per-FIELD POCs
        // (top/bottom field order counts) during list resolution — a
        // stored frame's two fields share a dpb_key but carry distinct
        // field POCs, so the key-based lookup below would be ambiguous.
        let (list_0_pocs, list_0_longterm, list_1_pocs, list_1_longterm) =
            if let Some(t) = field_pocs_lt {
                t
            } else {
                let list_0_pocs: Vec<i32> = list0
                    .iter()
                    .map(|&key| {
                        self.ref_store
                            .get_by_key(key)
                            .map(|p| p.pic_order_cnt)
                            .unwrap_or(0)
                    })
                    .collect();
                let list_0_longterm: Vec<bool> = list0
                    .iter()
                    .map(|&key| {
                        self.dpb_entries
                            .iter()
                            .find(|e| e.dpb_key == key)
                            .map(|e| e.is_long_term())
                            .unwrap_or(false)
                    })
                    .collect();
                let list_1_pocs: Vec<i32> = list1
                    .iter()
                    .map(|&key| {
                        self.ref_store
                            .get_by_key(key)
                            .map(|p| p.pic_order_cnt)
                            .unwrap_or(0)
                    })
                    .collect();
                let list_1_longterm: Vec<bool> = list1
                    .iter()
                    .map(|&key| {
                        self.dpb_entries
                            .iter()
                            .find(|e| e.dpb_key == key)
                            .map(|e| e.is_long_term())
                            .unwrap_or(false)
                    })
                    .collect();
                (list_0_pocs, list_0_longterm, list_1_pocs, list_1_longterm)
            };
        // Idempotent across slices: once set for a picture, only
        // update if still empty (shared lists across slices of one
        // primary coded picture have the same POCs — but RPLM may
        // differ. Using the first non-empty snapshot matches the
        // common "first slice wins" convention for primary MB 0).
        if in_progress.pic.ref_list_0_pocs.is_empty() {
            in_progress.pic.ref_list_0_pocs = list_0_pocs.clone();
            in_progress.pic.ref_list_0_longterm = list_0_longterm.clone();
            in_progress.pic.ref_list_1_pocs = list_1_pocs.clone();
            in_progress.pic.ref_list_1_longterm = list_1_longterm.clone();
            // §8.4.1.2.3 MapColToList0 — picture-identity snapshot: a
            // later B slice using this picture as colPic resolves the
            // colocated block's refIdxCol to a concrete DPB unit.
            in_progress.pic.ref_list_0_keys = list0.clone();
            in_progress.pic.ref_list_1_keys = list1.clone();
            in_progress.pic.ref_list_0_parities = l0_parities.clone();
            in_progress.pic.ref_list_1_parities = l1_parities.clone();
            in_progress.pic.ref_list_0_unit_keys = l0_unit_keys.clone();
            in_progress.pic.ref_list_1_unit_keys = l1_unit_keys.clone();
        }
        let _ = list_1_pocs;
        // Frame threading — the §8.4.1 motion of P and spatial-direct B
        // slices is derived on the pool; a temporal-direct B slice
        // derives it here, from the co-located picture's motion (which
        // the pool derives for its own pictures).
        let defer_motion =
            ft_slice && (header.slice_type != SliceType::B || header.direct_spatial_mv_pred_flag);
        if ft_slice
            && !defer_motion
            && let (Some(&key), Some(ft)) = (list1.first(), self.ft.as_ref())
            && let Some(planes) = ft.slots.get(&key)
            && let Some(m) = planes.wait_motion()
            && let Some(shell) = self.ref_store.get_by_key(key)
        {
            let mut p = shell.clone();
            p.set_motion(&m);
            self.ref_store.insert(key, p);
        }
        let provider = BorrowedRefProvider {
            store: &self.ref_store,
            list_0: &list0,
            list_1: &list1,
            resolved_0: list0
                .iter()
                .map(|&k| self.ref_store.get_by_key(k))
                .collect(),
            resolved_1: list1
                .iter()
                .map(|&k| self.ref_store.get_by_key(k))
                .collect(),
            list_0_pocs,
            list_0_longterm,
            list_1_longterm,
            list_0_overrides: l0_overrides,
            list_1_overrides: l1_overrides,
            list_0_parities: l0_parities,
            list_1_parities: l1_parities,
            list_0_unit_keys: l0_unit_keys,
            list_1_unit_keys: l1_unit_keys,
            list_0_focs: l0_focs,
            list_1_focs: l1_focs,
            list_0_pair_keys: l0_pair_keys,
            list_1_pair_keys: l1_pair_keys,
        };
        let recon = if ft_slice {
            // Frame threading — the decoding-order part now; the sample
            // stage later, on the pool, with owned reference handles.
            let (plan, res) = match precheck {
                // The checks ran with the parse; complete them here.
                Some(pre) if defer_motion => {
                    pre.finish(header, sps, &provider, &mut in_progress.grid)
                }
                _ => {
                    let ftp = in_progress.ft.as_mut().expect("frame-threaded picture");
                    if ftp.refs.len() != in_progress.grid.info.len() {
                        ftp.refs = vec![[[-1; 4]; 2]; in_progress.grid.info.len()];
                    }
                    let cat = sps.chroma_array_type();
                    let mut check = |list: u8, idx: u32, _mb: usize| {
                        reconstruct::ft_validate_ref(&provider, list, idx, cat)
                    };
                    reconstruct::ft_motion_pass(
                        &sd,
                        header,
                        sps,
                        pps,
                        &provider,
                        &mut in_progress.pic,
                        &mut in_progress.grid,
                        defer_motion.then_some(reconstruct::FtDefer {
                            refs: &mut ftp.refs[..],
                            check_ref: &mut check,
                        }),
                    )
                }
            };
            let ft = self.ft.as_ref().expect("frame threading active");
            let refs = ft_provider(provider, &self.ref_store, &ft.slots);
            let mb_field_decoding_flags = sd.mb_field_decoding_flags.clone();
            in_progress
                .ft
                .as_mut()
                .expect("frame-threaded picture")
                .works
                .push(FtSliceWork {
                    sd,
                    header: header.clone(),
                    sps: sps.clone(),
                    pps: pps.clone(),
                    refs,
                    plan,
                });
            res.map(|()| mb_field_decoding_flags)
        } else {
            reconstruct::reconstruct_slice_no_deblock_threaded(
                &sd,
                header,
                sps,
                pps,
                &provider,
                &mut in_progress.pic,
                &mut in_progress.grid,
                self.threads,
            )
            .map(|()| sd.mb_field_decoding_flags)
        };
        let mb_field_decoding_flags =
            recon.map_err(|e| Error::invalid(format!("h264 reconstruct: {e}")))?;

        // §7.4.4 — copy this slice's per-MB mb_field_decoding_flag
        // values into the picture-wide array so `finalize_in_progress_picture`
        // can hand the whole picture's flags to the deblocker in one shot.
        // `sd.macroblocks[i]` corresponds to macroblock address
        // `first_mb_in_slice * (1 + MbaffFrameFlag) + i` in the raster /
        // slice-group-0 walk.
        let mbaff_frame_flag = sps.mb_adaptive_frame_field_flag && !header.field_pic_flag;
        let mut curr_addr = header.first_mb_in_slice * (1 + u32::from(mbaff_frame_flag));
        // §8.2.2 — FMO slice group map (round-453).
        let mb_map = crate::mb_address::slice_mb_to_slice_group_map(sps, pps, header);
        for flag in mb_field_decoding_flags.iter().copied() {
            if let Some(slot) = in_progress.mb_field_flags.get_mut(curr_addr as usize) {
                *slot = flag;
            }
            curr_addr = crate::mb_address::advance_mb_addr(curr_addr, mb_map.as_deref());
        }

        // §7.4.1.2.4 — record that this slice fully reconstructed.
        // `finalize_in_progress_picture` consults this flag and
        // discards pictures whose every slice failed parse /
        // reconstruction (rather than emitting a never-painted
        // frame). Reaching this line means `parse_slice_data` and
        // `reconstruct_slice_no_deblock` both returned Ok.
        in_progress.any_slice_succeeded = true;

        Ok(())
    }

    /// Round-416 PAFF — resolve a §8.2.4.2.5 per-field reference list
    /// into the provider's shape: parallel vectors of (dpb_key,
    /// optional field-view override, per-FIELD POC, long-term flag).
    ///
    /// * an entry naming a stored coded field maps to that field's own
    ///   dpb_key (the stored picture already IS the half-height field);
    /// * an entry naming one parity field of a picture stored as a
    ///   FRAME materialises a [`Picture::field_view`] override stamped
    ///   with the field's own order count (top/bottom FOC);
    /// * the §8.2.4.2 "no reference picture" sentinel (`u32::MAX`)
    ///   stays unresolvable — the provider returns `None` and motion
    ///   compensation refuses the reference, per conformance.
    fn resolve_field_list(
        dpb_entries: &[DpbEntry],
        ref_store: &RefPicStore,
        entries: &[ref_list::RefFieldEntry],
    ) -> ResolvedFieldList {
        let mut keys = Vec::with_capacity(entries.len());
        let mut overrides = Vec::with_capacity(entries.len());
        let mut pocs = Vec::with_capacity(entries.len());
        let mut lts = Vec::with_capacity(entries.len());
        let mut parities = Vec::with_capacity(entries.len());
        let mut unit_keys = Vec::with_capacity(entries.len());
        // §8.2.4.1 — frame-level unit key of a coded-field entry: the
        // complementary pair's key (top field's storage key) when the
        // opposite-parity partner exists, else the entry's own key.
        let unit_key_of = |dpb: &DpbEntry| -> u32 {
            if dpb.structure.is_field() {
                let partner = dpb_entries.iter().find(|d| {
                    d.structure.is_field()
                        && d.frame_num == dpb.frame_num
                        && d.structure.is_bottom() != dpb.structure.is_bottom()
                });
                match partner {
                    Some(p) => {
                        if dpb.structure.is_bottom() {
                            p.dpb_key
                        } else {
                            dpb.dpb_key
                        }
                    }
                    None => dpb.dpb_key,
                }
            } else {
                dpb.dpb_key
            }
        };
        for e in entries {
            let Some(dpb) = dpb_entries.iter().find(|d| d.dpb_key == e.dpb_key) else {
                keys.push(u32::MAX);
                overrides.push(None);
                pocs.push(0);
                lts.push(false);
                parities.push(None);
                unit_keys.push(u32::MAX);
                continue;
            };
            unit_keys.push(unit_key_of(dpb));
            let bottom = e.parity == ref_list::FieldParity::Bottom;
            let field_poc = if bottom {
                dpb.bottom_field_order_cnt
            } else {
                dpb.top_field_order_cnt
            };
            match dpb.structure {
                PicStructure::TopField | PicStructure::BottomField => {
                    keys.push(e.dpb_key);
                    overrides.push(None);
                }
                PicStructure::Frame | PicStructure::FieldPair => {
                    let ov = ref_store.get_by_key(e.dpb_key).map(|p| {
                        let mut v = p.field_view(bottom);
                        v.pic_order_cnt = field_poc;
                        v
                    });
                    keys.push(e.dpb_key);
                    overrides.push(ov);
                }
            }
            pocs.push(field_poc);
            lts.push(dpb.is_long_term());
            parities.push(Some(u8::from(bottom)));
        }
        ResolvedFieldList {
            keys,
            overrides,
            pocs,
            longterm: lts,
            parities,
            unit_keys,
        }
    }

    /// Complete the picture currently held in `self.in_progress`: run the
    /// §8.2.5 decoded reference picture marking, insert the picture into
    /// the DPB if it's a reference, and push the finalized `VideoFrame`
    /// through the §C.4 output bumping process. Clears `in_progress`.
    ///
    /// No-op when no picture is in progress.
    fn finalize_in_progress_picture(&mut self) -> Result<()> {
        let Some(in_progress) = self.in_progress.take() else {
            return Ok(());
        };
        // §7.4.1.2.4 — a primary coded picture whose every slice
        // failed parse / reconstruction is dropped here, with no DPB
        // update and no `VideoFrame` emitted. Pushing the
        // never-painted picture (zeroed planes plus stale neighbour
        // residue) would diverge from common H.264 decoders, which reject the
        // access unit outright when every slice fails. Caught by
        // fuzz oracle on `crash-2ad9589f…` (3 non-IDR slices, all
        // fail "CABAC read past end of bitstream").
        if !in_progress.any_slice_succeeded {
            return Ok(());
        }
        // §7.4.2.1 / Annex A — a coded picture must cover every
        // macroblock 0..PicSizeInMbs in decoding order. Each
        // successful slice marks its walked MBs as
        // `MbInfo::available = true`; an in-progress picture whose
        // MbGrid still has unavailable entries at finalize time means
        // the slice walk stopped short (CABAC end_of_slice_flag fired
        // before reaching the picture's last MB, or no later slice
        // resumed the walk) and the picture is incomplete. common H.264 decoders
        // refuses to emit such pictures (it either conceals or returns
        // Invalid Data from `avcodec_send_packet`); we mirror that by
        // dropping the in-progress picture here rather than emitting a
        // `Frame::Video` with the missing-MB remainder still
        // zero-initialised. Caught by the `ffmpeg_oracle_decode` fuzz
        // target on `crash-b20f4127…` (round 91): a 48x2048
        // (3×128 = 384-MB) picture whose two non-IDR slices each
        // walked ~4 MBs before CABAC-end then handed off to the next
        // slice — total coverage ≪ PicSizeInMbs, leaving most of the
        // luma + chroma planes zero on output.
        if in_progress.grid.info.iter().any(|m| !m.available) {
            return Ok(());
        }
        let PictureInProgress {
            mut pic,
            grid,
            first_nal_unit_type: _,
            first_nal_ref_idc: _,
            first_header,
            is_reference,
            is_idr,
            poc,
            structure,
            pts,
            time_base,
            deblock_enabled,
            deblock_alpha_off,
            deblock_beta_off,
            mb_field_flags,
            sps,
            pps,
            any_slice_succeeded: _,
            ft,
        } = in_progress;

        // §8.4.1.2.3 temporal direct needs the colocated block's MVs
        // of any B slice that references this picture. Snapshot the
        // decoded MV grid into the Picture so `ref_store` carries it
        // forward. Idempotent: overwrites whatever was in the Picture
        // before.
        // (A frame-threaded picture's motion is derived and published
        // by its pool job.)
        if ft.is_none() {
            snapshot_grid_into_picture(&mut pic, &grid);
        }

        // Frame threading — the decoder keeps the picture's metadata and
        // motion (`pic`, now without samples: its reference-store entry
        // and the co-located picture of later B slices) while the
        // samples, with the grid, go to the pool job that reconstructs
        // and deblocks them.
        let mut grid = Some(grid);
        let ft_job = match ft {
            Some(ftp) => {
                let mut samples = Picture::new(
                    0,
                    0,
                    pic.chroma_array_type,
                    pic.bit_depth_luma,
                    pic.bit_depth_chroma,
                );
                samples.width_in_samples = pic.width_in_samples;
                samples.height_in_samples = pic.height_in_samples;
                samples.pic_order_cnt = pic.pic_order_cnt;
                samples.frame_num = pic.frame_num;
                // What the §8.4.1 derivation reads of the current picture.
                samples.coding_struct = pic.coding_struct;
                samples.is_bottom_field = pic.is_bottom_field;
                samples.top_field_order_cnt = pic.top_field_order_cnt;
                samples.bottom_field_order_cnt = pic.bottom_field_order_cnt;
                samples.luma = std::mem::take(&mut pic.luma);
                samples.cb = std::mem::take(&mut pic.cb);
                samples.cr = std::mem::take(&mut pic.cr);
                let planes = Arc::new(SharedPlanes::new(
                    samples.width_in_samples as usize,
                    samples.height_in_samples as usize,
                    samples.chroma_width() as usize,
                    samples.chroma_height() as usize,
                    match samples.chroma_array_type {
                        1 => 8,
                        2 => 16,
                        _ => 0,
                    },
                ));
                Some((ftp, samples, grid.take().expect("grid"), planes))
            }
            None => None,
        };
        let ft_planes = ft_job.as_ref().map(|j| j.3.clone());

        // SPS and PPS were snapshotted at the first slice's header-parse
        // time (via [`Event::Slice`]). Using the driver's current
        // `active_pps()` here would be wrong whenever a later NAL
        // overwrites `pps_by_id[id]` before the picture is finalized
        // — as happens in JVT CACQP3 where every access unit re-sends
        // PPS id 0 with a different `chroma_qp_index_offset`.

        // §8.7 — one picture-level deblocking pass, AFTER every slice of
        // this primary coded picture has populated the shared
        // Picture + MbGrid. Running it per-slice (the old behaviour)
        // would re-filter already-deblocked edges when a later slice's
        // pass revisits them with more MBs marked `available`, corrupting
        // the pixels near slice boundaries. Multi-slice pictures are
        // exercised by the JVT SVA_Base_B (CAVLC IP, 3 slices/pic) and
        // SL1_SVA_B (CAVLC IPB, 3 slices/pic) conformance streams.
        let bit_depth_y = 8 + sps.bit_depth_luma_minus8;
        let bit_depth_c = 8 + sps.bit_depth_chroma_minus8;
        let mbaff_frame_flag = sps.mb_adaptive_frame_field_flag && !first_header.field_pic_flag;
        if deblock_enabled && let Some(grid) = grid.as_ref() {
            reconstruct::deblock_picture_full_threaded(
                &mut pic,
                grid,
                deblock_alpha_off,
                deblock_beta_off,
                bit_depth_y,
                bit_depth_c,
                &pps,
                mbaff_frame_flag,
                first_header.field_pic_flag,
                &mb_field_flags,
                self.threads,
            );
        }

        // The output frame of a serially reconstructed frame picture,
        // converted now so the picture itself can move into the
        // reference store instead of being copied.
        let mut early_vf = if ft_planes.is_none() && !first_header.field_pic_flag {
            Some(picture_to_video_frame(&pic, pts, sps.frame_crop_margins()))
        } else {
            None
        };

        // §8.2.5 — decoded reference picture marking.
        let mut current_entry = DpbEntry {
            frame_num: first_header.frame_num,
            top_field_order_cnt: poc.top_field_order_cnt,
            bottom_field_order_cnt: poc.bottom_field_order_cnt,
            pic_order_cnt: poc.pic_order_cnt,
            structure,
            marking: if is_reference {
                RefMarking::ShortTerm
            } else {
                RefMarking::Unused
            },
            long_term_frame_idx: 0,
            dpb_key: self.mint_dpb_key(),
            field_markings: [RefMarking::Unused; 2],
        };
        current_entry.sync_field_markings();

        let mut mmco5_triggered = false;
        if is_reference {
            let marking = first_header.dec_ref_pic_marking.as_ref();
            let long_term_ref_flag = marking.is_some_and(|m| m.long_term_reference_flag);
            let no_output = marking.is_some_and(|m| m.no_output_of_prior_pics_flag);
            let adaptive_ops_vec: Option<Vec<RefMmcoOp>> = marking
                .and_then(|m| m.adaptive_marking.as_ref())
                .map(|ops| ops.iter().map(slice_mmco_to_ref_mmco).collect());

            mmco5_triggered = ref_list::perform_marking(
                &mut self.dpb_entries,
                &mut current_entry,
                sps.max_num_ref_frames,
                is_idr,
                long_term_ref_flag,
                no_output,
                adaptive_ops_vec.as_deref(),
                first_header.frame_num,
                1u32 << (sps.log2_max_frame_num_minus4 + 4),
            );

            // §8.2.5.4 field forms can leave one field of an entry
            // referenced while the frame-level marking dropped — keep
            // the entry while ANY field is still a reference.
            self.dpb_entries.retain(|e| e.is_any_field_ref());

            // §7.4.1.2.4 / §8.2.1 NOTE 1 — when the current picture
            // carries MMCO 5, its frame_num is inferred to 0 and its
            // Top/BottomFieldOrderCnt (hence PicOrderCnt) are reset
            // to post-subtraction values for *all* subsequent uses —
            // reference-picture-list construction included. Store the
            // post-reset values in the DPB so §8.2.4.1 PicNum /
            // FrameNumWrap arithmetic on later slices sees the
            // spec-sanctioned zeroed identity. The same reset must be
            // applied to the Picture that is inserted into `ref_store`
            // so that downstream POC-based queries (ref_pic_poc /
            // weighted bipred / temporal-direct) see the post-reset
            // identity too — otherwise later slices referencing this
            // picture compare against its pre-reset POC and mis-identify
            // picture identity at deblock-time.
            if mmco5_triggered {
                let temp = current_entry.pic_order_cnt;
                current_entry.frame_num = 0;
                current_entry.top_field_order_cnt -= temp;
                current_entry.bottom_field_order_cnt -= temp;
                current_entry.pic_order_cnt = current_entry
                    .top_field_order_cnt
                    .min(current_entry.bottom_field_order_cnt);
                pic.pic_order_cnt = current_entry.pic_order_cnt;
                pic.frame_num = 0;
            }

            let stored = if early_vf.is_some() {
                std::mem::replace(&mut pic, Picture::new(0, 0, 0, 8, 8))
            } else {
                pic.clone()
            };
            self.ref_store.insert(current_entry.dpb_key, stored);
            if let (Some(planes), Some(ft)) = (&ft_planes, self.ft.as_mut()) {
                ft.slots.insert(current_entry.dpb_key, planes.clone());
            }
            self.dpb_entries.push(current_entry);
            // §8.2.5 — pictures the marking pass just evicted can never
            // be referenced again; release their samples so store
            // memory stays bounded by the DPB size (round 430: the
            // store previously retained every reference picture of the
            // session — unbounded growth, surfaced by the 2026-07-25
            // scheduled-fuzz OOM triage).
            self.prune_ref_store();
        }

        if is_reference {
            self.prev_had_mmco5 = mmco5_triggered;
            // §8.2.1.1 — prevPicOrderCntLsb after an MMCO-5 picture is
            // the post-reset TopFieldOrderCnt (§8.2.1 NOTE 1 subtracts
            // tempPicOrderCnt from Top/BottomFieldOrderCnt after decode).
            self.prev_reference_top_foc = if mmco5_triggered {
                poc.top_field_order_cnt - poc.pic_order_cnt
            } else {
                0
            };
            // §8.2.5.2 — remember this reference picture's `frame_num`
            // so the next access unit can detect (and fill) any gap.
            // MMCO-5 resets the CVS, so `prev_ref_frame_num` is cleared
            // per §8.2.1 NOTE 1 / §8.2.5.4.5.
            self.prev_ref_frame_num = if mmco5_triggered {
                // Per §8.2.5.4.5 the picture that carried MMCO 5 is
                // renumbered to frame_num 0; treat its successor as if
                // it were the frame after frame_num 0.
                Some(0)
            } else {
                Some(first_header.frame_num)
            };
        }

        // `time_base` was previously stamped onto the VideoFrame for
        // downstream rescaling; the slim VideoFrame shape only carries
        // pts + planes now, so the time base lives on the stream's
        // CodecParameters instead. Bind to `_` to keep the destructure
        // total and document the intent.
        let _ = time_base;

        // §C.4 — at IDR / MMCO-5 drain the prior sequence. A leftover
        // unpaired field from the previous sequence can never be paired
        // now, so emit it as a half-height frame before the drain.
        if is_idr || mmco5_triggered {
            self.flush_pending_field();
            for drained in self.output_dpb.flush() {
                self.ready.push_back(drained.picture);
            }
            self.output_dpb.reset();
        }

        self.ensure_output_dpb_sized(&sps);

        // §8.2.1 NOTE 1 — after decoding of the MMCO-5 picture:
        //   tempPicOrderCnt = PicOrderCnt(CurrPic);
        //   TopFieldOrderCnt -= tempPicOrderCnt;
        //   BottomFieldOrderCnt -= tempPicOrderCnt;
        // For a frame (field_pic_flag == 0 and TopFOC == BotFOC) this
        // zeros both, so PicOrderCnt(CurrPic) for output ordering
        // becomes 0. Downstream POC-ordered bumping MUST see the
        // post-reset POC — otherwise the MMCO-5 picture is sorted by
        // its pre-reset POC (ordinarily the largest in the outgoing
        // CVS) and later CVS pictures, which use POC starting from 0
        // again, are bumped ahead of it.
        let output_poc = if mmco5_triggered {
            let temp = poc.pic_order_cnt;
            let top_after = poc.top_field_order_cnt - temp;
            let bot_after = poc.bottom_field_order_cnt - temp;
            if first_header.field_pic_flag && first_header.bottom_field_flag {
                bot_after
            } else if first_header.field_pic_flag {
                top_after
            } else {
                top_after.min(bot_after)
            }
        } else {
            poc.pic_order_cnt
        };

        // D.2.8 — after random access, pictures preceding the
        // recovery point in output order are not output. MMCO 5
        // restarts picture order counts, so it lifts the gate.
        let withheld = if mmco5_triggered {
            self.recovery_gate = None;
            false
        } else {
            match self.recovery_gate {
                None => false,
                Some(RecoveryGate::Waiting {
                    frame_num,
                    at_entry,
                }) => {
                    if first_header.frame_num == frame_num && (is_reference || at_entry) {
                        self.recovery_gate = Some(RecoveryGate::From { poc: output_poc });
                        false
                    } else {
                        true
                    }
                }
                Some(RecoveryGate::From { poc }) => output_poc < poc,
            }
        };

        if let Some((ftp, samples, grid, planes)) = ft_job {
            self.ft_spawn(
                planes,
                ftp,
                samples,
                grid,
                deblock_enabled.then_some((deblock_alpha_off, deblock_beta_off)),
                sps.clone(),
                pps.clone(),
                mb_field_flags,
                pts,
                sps.frame_crop_margins(),
            );
        }

        // §C.4.4 — PAFF field pairing. A field picture is not pushed to
        // the output DPB on its own; it waits for its complementary field
        // (opposite parity) and the pair is re-interleaved into a single
        // full-height output frame whose POC is the minimum of the two
        // field POCs (§8.2.1 eq. 8-1).
        if withheld {
            return Ok(());
        }
        let traits = ShapeTraits::of_sps(&sps, self.scp_plane_mode);
        if first_header.field_pic_flag {
            self.handle_field_output(
                pic,
                first_header.bottom_field_flag,
                first_header.frame_num,
                output_poc,
                pts,
                sps.frame_crop_margins(),
                traits,
            );
            return Ok(());
        }

        // The picture's sample arrays may already have moved on (into
        // the reference store, or to the frame-threading pool): its
        // size is the SPS frame size (§7.4.2.1.1).
        let shape = OutShape::of_sps(&sps, self.scp_plane_mode);
        let pic = match (&ft_planes, early_vf.take()) {
            (Some(planes), _) => OutPic::Pending(planes.clone()),
            (None, Some(vf)) => OutPic::Ready(vf),
            (None, None) => {
                OutPic::Ready(picture_to_video_frame(&pic, pts, sps.frame_crop_margins()))
            }
        };
        let out = OutFrame { pic, shape };
        let entry = OutputEntry {
            picture: out,
            pic_order_cnt: output_poc,
            frame_num: first_header.frame_num,
            needed_for_output: true,
        };
        if let Some(bumped) = self.output_dpb.push(entry) {
            self.ready.push_back(bumped.picture);
        }

        Ok(())
    }

    /// §C.4.4 — accept a finalized PAFF field. If it completes a
    /// complementary pair with a previously-held field (same `frame_num`,
    /// opposite parity), interleave the two half-height field pictures
    /// into one full-height output frame and push it to the §C.4 output
    /// DPB. Otherwise hold the field as the pending half of a pair.
    #[allow(clippy::too_many_arguments)]
    fn handle_field_output(
        &mut self,
        pic: Picture,
        is_bottom: bool,
        frame_num: u32,
        field_poc: i32,
        pts: Option<i64>,
        crop: FrameCropMargins,
        traits: ShapeTraits,
    ) {
        if let Some(prev) = self.pending_field.take() {
            // Complete the pair only when the two fields are genuinely
            // complementary (opposite parity, same frame_num). A second
            // same-parity field, or a field with a different frame_num,
            // means the first field was unpaired — emit it on its own and
            // start a fresh pending pair with the current field.
            if prev.is_bottom != is_bottom && prev.frame_num == frame_num {
                let (top, bottom) = if prev.is_bottom {
                    (&pic, &prev.pic)
                } else {
                    (&prev.pic, &pic)
                };
                let frame = interleave_fields(top, bottom);
                // §8.2.1 eq. 8-1 — PicOrderCnt(frame) =
                // Min(TopFieldOrderCnt, BottomFieldOrderCnt).
                let frame_poc = prev.field_poc.min(field_poc);
                let frame_pts = prev.pts.or(pts);
                let vf = picture_to_video_frame(&frame, frame_pts, crop);
                let shape = traits.shape(frame.width_in_samples, frame.height_in_samples, crop);
                let entry = OutputEntry {
                    picture: OutFrame {
                        pic: OutPic::Ready(vf),
                        shape,
                    },
                    pic_order_cnt: frame_poc,
                    frame_num,
                    needed_for_output: true,
                };
                if let Some(bumped) = self.output_dpb.push(entry) {
                    self.ready.push_back(bumped.picture);
                }
                return;
            }
            // Not complementary — flush the orphaned previous field.
            self.emit_unpaired_field(prev);
        }
        self.pending_field = Some(PendingField {
            pic,
            is_bottom,
            frame_num,
            field_poc,
            pts,
            crop,
            traits,
        });
    }

    /// Emit a leftover (unpaired) field as a standalone half-height frame,
    /// pushed through the §C.4 output DPB in POC order. Used when a field
    /// cannot be paired (sequence boundary, or a non-complementary
    /// successor field).
    fn emit_unpaired_field(&mut self, field: PendingField) {
        // A lone field is half the frame's height: the vertical
        // cropping margins shrink with it.
        let vf = picture_to_video_frame(&field.pic, field.pts, field.crop.for_field());
        let shape = field.traits.shape(
            field.pic.width_in_samples,
            field.pic.height_in_samples,
            field.crop.for_field(),
        );
        let entry = OutputEntry {
            picture: OutFrame {
                pic: OutPic::Ready(vf),
                shape,
            },
            pic_order_cnt: field.field_poc,
            frame_num: field.frame_num,
            needed_for_output: true,
        };
        if let Some(bumped) = self.output_dpb.push(entry) {
            self.ready.push_back(bumped.picture);
        }
    }

    /// §C.4.4 — flush any pending unpaired field (e.g. at IDR / EOF). The
    /// field is emitted as a standalone half-height frame.
    fn flush_pending_field(&mut self) {
        if let Some(field) = self.pending_field.take() {
            self.emit_unpaired_field(field);
        }
    }

    /// Resize the output DPB capacity from the active SPS's VUI
    /// `bitstream_restriction` (§E.2.1) when present, else fall back
    /// to the Annex A Table A-1 per-level default derived from
    /// `MaxDpbMbs` (§A.3.1 item h). Only rebuilds the internal queue
    /// when the capacity would actually change — the common case of a
    /// steady SPS is a cheap no-op.
    fn ensure_output_dpb_sized(&mut self, sps: &Sps) {
        let (reorder, buffering) = output_dpb_sizing(sps);
        if self.output_dpb.max_num_reorder_frames != reorder
            || self.output_dpb.max_dec_frame_buffering != buffering
        {
            // The DpbOutput has no "resize" primitive, so move any
            // entries currently queued into a fresh DpbOutput with the
            // new capacity. Using push() on the new queue preserves
            // §C.4 bumping semantics — if the new cap is smaller, the
            // excess is pushed to `ready` in POC order.
            let pending = self.output_dpb.flush();
            let mut new_dpb = DpbOutput::<OutFrame>::new(reorder, buffering);
            // Iterate in the POC-ascending order flush() produced.
            for e in pending {
                if let Some(bumped) = new_dpb.push(e) {
                    self.ready.push_back(bumped.picture);
                }
            }
            self.output_dpb = new_dpb;
        }
    }

    fn mint_dpb_key(&mut self) -> u32 {
        let k = self.next_dpb_key;
        self.next_dpb_key = self.next_dpb_key.wrapping_add(1);
        k
    }

    /// Release stored reference pictures whose DPB entries are gone.
    ///
    /// §8.2.5 — a picture marked "unused for reference" can never
    /// appear in a later slice's reference picture list, so once its
    /// metadata entry leaves `dpb_entries` its samples are
    /// unreachable. Called after every marking pass; keeps
    /// `ref_store` memory bounded by the DPB size instead of growing
    /// with each reference picture decoded in the session.
    fn prune_ref_store(&mut self) {
        let live: Vec<u32> = self.dpb_entries.iter().map(|e| e.dpb_key).collect();
        self.ref_store.retain_keys(&live);
        if let Some(ft) = self.ft.as_mut() {
            ft.slots.retain(|k, _| live.contains(k));
        }
    }

    /// §8.2.5.2 — synthesise "non-existing" short-term reference frames
    /// to fill a gap between `PrevRefFrameNum` and the current picture's
    /// `frame_num`. Each synthetic frame advances the sliding-window
    /// eviction state (§8.2.5.3) and the POC-state `prev_frame_num` for
    /// `pic_order_cnt_type` 1/2, matching the encoder's assumption that
    /// those references exist in the DPB when it emits RPLM / MMCO ops
    /// targeting their PicNum values.
    ///
    /// The synthetic picture's pixel samples are marked "not available
    /// for prediction of other pictures" per §8.2.5.2; we still insert
    /// a placeholder [`Picture`] in the ref store so any erroneous
    /// motion-compensation reference produces neutral (gray) output
    /// rather than a crash. Conformant streams do not actually sample
    /// a non-existing reference's pixels.
    ///
    /// `conceal` — the gap is an inferred unintentional loss (§8.2.5.2
    /// NOTE 2) rather than a signalled one: later pictures do predict
    /// from the lost frame_num values, so each placeholder is a
    /// sampleable concealment picture — a copy of the last reference
    /// frame decoded before the loss, else mid-grey.
    fn fill_frame_num_gap(
        &mut self,
        sps: &Sps,
        current_frame_num: u32,
        conceal: bool,
    ) -> Result<()> {
        let max_frame_num: u32 = 1u32 << (sps.log2_max_frame_num_minus4 + 4);
        // §8.2.5.2 is a no-op when the previous reference picture is
        // the immediate predecessor (or when no reference has yet been
        // seen — we let the first non-IDR reference picture seed
        // `prev_ref_frame_num`).
        let Some(prev) = self.prev_ref_frame_num else {
            return Ok(());
        };
        let mut expected = (prev + 1) % max_frame_num;
        if expected == current_frame_num {
            return Ok(());
        }

        // Guard against a runaway loop from a bogus `current_frame_num`;
        // the spec allows up to MaxFrameNum iterations.
        //
        // Round 430 (2026-07-25 scheduled-fuzz OOM triage): the loop
        // used to allocate a full placeholder picture for EVERY missing
        // frame_num — up to MaxFrameNum (2^16) sample buffers per gap,
        // even though the §8.2.5.3 sliding window immediately evicts
        // all but the newest `max_num_ref_frames` of them. Now the loop
        // only maintains the metadata state (DPB entries, POC
        // stepping); sample buffers are materialised afterwards for the
        // few gap entries that actually survived the window.
        // Concealment source: the reference frame decoded last, taken
        // before the gap's sliding window can evict it.
        let conceal_src = if conceal {
            self.ft_materialize();
            let frame_w = sps.pic_width_in_mbs() * 16;
            let frame_h = sps.frame_height_in_mbs() * 16;
            self.dpb_entries
                .iter()
                .filter(|e| e.frame_num == prev && e.marking == RefMarking::ShortTerm)
                .find_map(|e| self.ref_store.get_by_key(e.dpb_key))
                .filter(|p| {
                    p.width_in_samples == frame_w
                        && p.height_in_samples == frame_h
                        && !p.luma.is_empty()
                        && !p.non_existing
                })
                .cloned()
        } else {
            None
        };
        let first_gap_key = self.next_dpb_key;
        let mut iterations: u32 = 0;
        while expected != current_frame_num && iterations < max_frame_num {
            // §8.2.1.3 POC type 2 (and also §8.2.1.2 type 1) treat each
            // non-existing frame as a reference picture with its own
            // `frame_num`, so step the POC state's `prev_frame_num` and
            // `prev_frame_num_offset` exactly as a real reference would.
            if matches!(sps.pic_order_cnt_type, 1 | 2) {
                let prev_fnum_offset = self.poc_state.prev_frame_num_offset;
                let new_offset = if self.poc_state.prev_frame_num > expected {
                    prev_fnum_offset + max_frame_num as i64
                } else {
                    prev_fnum_offset
                };
                self.poc_state.prev_frame_num_offset = new_offset;
            }
            self.poc_state.prev_frame_num = expected;

            // Derive a POC for the non-existing frame so RefPicList
            // construction for B slices (unused here but kept correct
            // in general) has a consistent ordering key.
            let (top_foc, bot_foc, poc_value) = non_existing_poc(sps, &self.poc_state, expected);

            // §8.2.5.2 — apply the sliding window before adding, so the
            // DPB never exceeds `max_num_ref_frames` short+long refs.
            ref_list::sliding_window_marking(
                &mut self.dpb_entries,
                sps.max_num_ref_frames,
                expected,
                max_frame_num,
                None,
            );
            // §8.2.5.4 field forms can leave one field of an entry
            // referenced while the frame-level marking dropped — keep
            // the entry while ANY field is still a reference.
            self.dpb_entries.retain(|e| e.is_any_field_ref());

            let key = self.mint_dpb_key();
            let mut entry = DpbEntry {
                frame_num: expected,
                top_field_order_cnt: top_foc,
                bottom_field_order_cnt: bot_foc,
                pic_order_cnt: poc_value,
                structure: PicStructure::Frame,
                marking: RefMarking::ShortTerm,
                long_term_frame_idx: 0,
                dpb_key: key,
                field_markings: [RefMarking::Unused; 2],
            };
            entry.sync_field_markings();
            self.dpb_entries.push(entry);

            self.prev_ref_frame_num = Some(expected);
            expected = (expected + 1) % max_frame_num;
            iterations += 1;
        }

        if iterations > 0 {
            // §8.2.5.2 — a neutral placeholder picture for each gap
            // entry that survived the sliding window. Samples are
            // mid-grey (2^(bit_depth-1)) because the spec only
            // guarantees "not available for prediction"; mid-grey keeps
            // any accidental reference from producing wildly
            // out-of-range residuals. Only the surviving entries (at
            // most `max_num_ref_frames`) get sample buffers — the
            // evicted majority were never observable by later slices.
            let gray = match conceal_src {
                Some(p) => p,
                None => {
                    let mut g = gray_picture(
                        sps.pic_width_in_mbs() * 16,
                        sps.frame_height_in_mbs() * 16,
                        sps.chroma_array_type(),
                        sps.bit_depth_luma_minus8 + 8,
                        sps.bit_depth_chroma_minus8 + 8,
                    );
                    g.non_existing = !conceal;
                    g
                }
            };
            let gap_keys = first_gap_key..self.next_dpb_key;
            for entry in &self.dpb_entries {
                if gap_keys.contains(&entry.dpb_key) {
                    let mut p = gray.clone();
                    if conceal {
                        p.frame_num = entry.frame_num;
                        p.pic_order_cnt = entry.pic_order_cnt;
                        p.top_field_order_cnt = entry.top_field_order_cnt;
                        p.bottom_field_order_cnt = entry.bottom_field_order_cnt;
                    }
                    self.ref_store.insert(entry.dpb_key, p);
                }
            }
            // Real reference pictures evicted by the gap's sliding
            // window are dead now — release their samples too.
            self.prune_ref_store();
        }

        Ok(())
    }
}

/// §8.2.1 — compute `(TopFieldOrderCnt, BottomFieldOrderCnt, PicOrderCnt)`
/// for a synthetic non-existing reference frame. Only type 2 and type 1
/// need real values; type 0 is left at (0, 0, 0) since non-existing
/// frames with type 0 are never used to predict other pictures' POCs.
fn non_existing_poc(sps: &Sps, state: &PocState, frame_num: u32) -> (i32, i32, i32) {
    match sps.pic_order_cnt_type {
        2 => {
            // §8.2.1.3 treats a reference picture as
            // `2 * (FrameNumOffset + frame_num)`. We use the already-
            // updated `prev_frame_num_offset` because the caller has
            // stepped it for this non-existing frame.
            let poc = 2 * (state.prev_frame_num_offset + frame_num as i64);
            let poc = poc.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            (poc, poc, poc)
        }
        1 => {
            // A conservative stand-in — type-1 streams rarely hit the
            // gap path and we do not need pixel-exact reproduction of
            // the expectedPicOrderCnt arithmetic here.
            (0, 0, 0)
        }
        _ => (0, 0, 0),
    }
}

/// §8.2.5.2 — mid-grey placeholder picture for a synthetic non-existing
/// reference frame. Samples are set to `2^(bit_depth - 1)` per plane so
/// that accidental motion-compensation references produce neutral
/// output instead of zeroes (which would bias the residual).
fn gray_picture(
    width_samples: u32,
    height_samples: u32,
    chroma_array_type: u32,
    bit_depth_y: u32,
    bit_depth_c: u32,
) -> Picture {
    let mut p = Picture::new(
        width_samples,
        height_samples,
        chroma_array_type,
        bit_depth_y,
        bit_depth_c,
    );
    p.non_existing = true;
    let grey_y: i32 = 1 << (bit_depth_y.saturating_sub(1));
    let grey_c: i32 = 1 << (bit_depth_c.saturating_sub(1));
    p.luma.fill(grey_y);
    p.cb.fill(grey_c);
    p.cr.fill(grey_c);
    p
}

/// Per-slice [`RefPicProvider`] that borrows pictures from a long-running
/// [`RefPicStore`] but carries its own RefPicList0 / RefPicList1 key
/// arrays. Avoids cloning every DPB Picture on every slice.
/// Round-416 PAFF — per-field-list POC / long-term metadata:
/// (list0 per-FIELD POCs, list0 long-term flags, list1 POCs, list1
/// long-term flags), produced by `resolve_field_list`.
type FieldListPocsLt = (Vec<i32>, Vec<bool>, Vec<i32>, Vec<bool>);

/// D.2.8 — where output resumes after random access.
#[derive(Debug, Clone, Copy)]
enum RecoveryGate {
    /// Nothing is output until the reference picture with this
    /// `frame_num` (or, `at_entry`, the entry picture itself) is
    /// decoded: it is the recovery point.
    Waiting { frame_num: u32, at_entry: bool },
    /// Pictures at or after the recovery point (`poc`) in output order
    /// are output.
    From { poc: i32 },
}

/// Round-416 PAFF — one resolved §8.2.4.2.5 field reference list:
/// parallel per-index vectors (see `resolve_field_list`).
struct ResolvedFieldList {
    keys: Vec<u32>,
    overrides: Vec<Option<Picture>>,
    pocs: Vec<i32>,
    longterm: Vec<bool>,
    /// Parity of each reference FIELD (0 = top, 1 = bottom) for the
    /// §8.4.1.4 Table 8-10 chroma-MV adjustment.
    parities: Vec<Option<u8>>,
    /// §8.4.1.2.3 MapColToList0 — the frame-level UNIT key containing
    /// each field entry (a coded field of a complementary pair maps to
    /// the pair's unit key = the top field's storage key; a field of a
    /// stored frame maps to the frame's key).
    unit_keys: Vec<u32>,
}

struct BorrowedRefProvider<'a> {
    store: &'a RefPicStore,
    list_0: &'a [u32],
    list_1: &'a [u32],
    /// `list_0` / `list_1` resolved through `store` once at slice
    /// setup (motion compensation looks references up per partition).
    resolved_0: Vec<Option<&'a Picture>>,
    resolved_1: Vec<Option<&'a Picture>>,
    /// §8.4.1.2.3 — precomputed POCs of the pictures in `list_0`,
    /// supplied to the temporal-direct MapColToList0 derivation.
    list_0_pocs: Vec<i32>,
    /// §8.4.1.2.3 — long-term flag parallel to `list_0_pocs`.
    list_0_longterm: Vec<bool>,
    /// §8.4.1.2.2 — long-term flag for RefPicList1. Spatial-direct
    /// mode suppresses colZeroFlag when `RefPicList1[0]` is long-term.
    list_1_longterm: Vec<bool>,
    /// Round-416 PAFF — per-index owned field-view pictures for field
    /// slices whose §8.2.4.2.5 list entry names one parity field of a
    /// picture stored as a FRAME (`Picture::field_view` materialised at
    /// slice setup, stamped with the field's own POC). `Some` entries
    /// shadow the key-based `ref_store` lookup at that index; entries
    /// resolving to stored coded fields stay `None` and read the
    /// half-height stored picture directly.
    list_0_overrides: Vec<Option<Picture>>,
    list_1_overrides: Vec<Option<Picture>>,
    /// Round-416 PAFF — §8.4.1.4 Table 8-10: per-index parity of the
    /// reference FIELD (0 = top, 1 = bottom) for field slices; empty
    /// for frame slices.
    list_0_parities: Vec<Option<u8>>,
    list_1_parities: Vec<Option<u8>>,
    /// §8.4.1.2.3 MapColToList0 — frame-level unit key per entry.
    list_0_unit_keys: Vec<u32>,
    list_1_unit_keys: Vec<u32>,
    /// §8.4.1.2.3 — per-entry (TopFOC, BottomFOC) of the entry's unit
    /// for FRAME slices (per-field pocs duplicated for field slices).
    list_0_focs: Vec<(i32, i32)>,
    list_1_focs: Vec<(i32, i32)>,
    /// §8.4.1.2.1 Table 8-6 — (top, bottom) stored-field keys of
    /// complementary-PAIR units in a FRAME slice's lists.
    list_0_pair_keys: Vec<Option<(u32, u32)>>,
    list_1_pair_keys: Vec<Option<(u32, u32)>>,
}

impl RefPicProvider for BorrowedRefProvider<'_> {
    fn ref_pic(&self, list: u8, idx: u32) -> Option<&Picture> {
        let (resolved, overrides) = match list {
            0 => (&self.resolved_0, &self.list_0_overrides),
            1 => (&self.resolved_1, &self.list_1_overrides),
            _ => return None,
        };
        if let Some(Some(p)) = overrides.get(idx as usize) {
            return Some(p);
        }
        resolved.get(idx as usize).copied().flatten()
    }

    fn ref_field_parity(&self, list: u8, idx: u32) -> Option<u8> {
        let parities = match list {
            0 => &self.list_0_parities,
            1 => &self.list_1_parities,
            _ => return None,
        };
        parities.get(idx as usize).copied().flatten()
    }

    fn ref_list_0_pocs(&self) -> &[i32] {
        &self.list_0_pocs
    }

    fn ref_list_0_longterm(&self) -> &[bool] {
        &self.list_0_longterm
    }

    fn ref_list_1_longterm(&self) -> &[bool] {
        &self.list_1_longterm
    }

    fn ref_list_0_keys(&self) -> &[u32] {
        self.list_0
    }

    fn ref_list_0_unit_keys(&self) -> &[u32] {
        &self.list_0_unit_keys
    }

    fn ref_list_0_parities(&self) -> &[Option<u8>] {
        &self.list_0_parities
    }

    fn ref_entry_identity(&self, list: u8, idx: u32) -> Option<(u32, Option<u8>, u32)> {
        let (keys, parities, unit_keys) = match list {
            0 => (self.list_0, &self.list_0_parities, &self.list_0_unit_keys),
            1 => (self.list_1, &self.list_1_parities, &self.list_1_unit_keys),
            _ => return None,
        };
        let key = *keys.get(idx as usize)?;
        let parity = parities.get(idx as usize).copied().flatten();
        let unit = unit_keys.get(idx as usize).copied().unwrap_or(key);
        Some((key, parity, unit))
    }

    fn ref_entry_unit_focs(&self, list: u8, idx: u32) -> Option<(i32, i32)> {
        let focs = match list {
            0 => &self.list_0_focs,
            1 => &self.list_1_focs,
            _ => return None,
        };
        focs.get(idx as usize).copied()
    }

    fn ref_pair_field(&self, list: u8, idx: u32, bottom: bool) -> Option<&Picture> {
        let pair_keys = match list {
            0 => &self.list_0_pair_keys,
            1 => &self.list_1_pair_keys,
            _ => return None,
        };
        let (top_key, bottom_key) = (*pair_keys.get(idx as usize)?)?;
        self.store
            .get_by_key(if bottom { bottom_key } else { top_key })
    }
}

/// Frame threading — the owned reference lists of a slice for its
/// sample stage on the pool: each entry's stored picture (sample-less
/// for a picture of the pool, whose planes come along) or the
/// slice-setup override (a re-interleaved field pair).
fn ft_provider(
    p: BorrowedRefProvider<'_>,
    store: &RefPicStore,
    slots: &HashMap<u32, Arc<SharedPlanes>>,
) -> FtProvider {
    let BorrowedRefProvider {
        list_0,
        list_1,
        list_0_overrides,
        list_1_overrides,
        list_0_parities,
        list_1_parities,
        list_0_focs,
        list_1_focs,
        list_0_pocs,
        list_0_longterm,
        list_1_longterm,
        list_0_unit_keys,
        list_1_unit_keys,
        list_0_pair_keys,
        list_1_pair_keys,
        ..
    } = p;
    let pairs = |keys: &[Option<(u32, u32)>]| -> Vec<Option<crate::frame_thread::FieldPair>> {
        keys.iter()
            .map(|k| {
                let (t, b) = (*k)?;
                Some((store.get_arc(t)?, store.get_arc(b)?))
            })
            .collect()
    };
    let resolve = |keys: &[u32], overrides: Vec<Option<Picture>>| -> Vec<Option<FtRef>> {
        let mut overrides = overrides.into_iter();
        keys.iter()
            .map(|&key| match overrides.next().flatten() {
                Some(o) => Some(FtRef {
                    pic: Arc::new(o),
                    planes: None,
                }),
                None => store.get_arc(key).map(|pic| FtRef {
                    pic,
                    planes: slots.get(&key).cloned(),
                }),
            })
            .collect()
    };
    FtProvider {
        refs: [
            resolve(list_0, list_0_overrides),
            resolve(list_1, list_1_overrides),
        ],
        parities: [list_0_parities, list_1_parities],
        focs: [list_0_focs, list_1_focs],
        pocs_0: list_0_pocs,
        longterm: [list_0_longterm, list_1_longterm],
        keys: [list_0.to_vec(), list_1.to_vec()],
        unit_keys: [list_0_unit_keys, list_1_unit_keys],
        pair_fields: [pairs(&list_0_pair_keys), pairs(&list_1_pair_keys)],
    }
}

/// Derive the `(max_num_reorder_frames, max_dec_frame_buffering)`
/// pair for sizing [`DpbOutput`] from the active SPS.
///
/// Two sources of sizing information:
///   * **VUI `bitstream_restriction`** (§E.2.1) — encoder's explicit
///     claim about how many pictures the decoder must hold.
///   * **Level-derived cap** (§A.3.1 item h, Table A-1) —
///     `Min(MaxDpbMbs / (PicWidthInMbs * FrameHeightInMbs), 16)`,
///     the upper bound the decoder is *capable* of holding for the
///     declared profile/level + picture size.
///
/// Selection policy
/// ----------------
/// Real-world encoders routinely emit `max_num_reorder_frames`
/// values smaller than the actual reorder depth their stream uses
/// — solana-ad's High@L3.1 720p run is a textbook case (claims
/// reorder=2 in VUI, decodes a 4-frame B-pyramid that needs
/// reorder=4 to bump in POC order). Honoring the encoder's
/// undersized claim forces §C.4 to bump pictures before later POCs
/// arrive, emitting frames in something close to *decode* order
/// rather than display order.
///
/// Per §A.3.1 the level-derived cap is always a valid decoder
/// commitment — the spec lets a decoder hold up to that many
/// pictures regardless of what `bitstream_restriction` claims. We
/// therefore use it as a *floor* on the reorder window: trust the
/// VUI when it asks us to hold *more*, but raise to the level cap
/// when it asks for *fewer*. This is exactly the common-decoder
/// "max_num_reorder_frames is a lower bound on what we can buffer"
/// real-world reading and what makes B-pyramid streams from
/// permissive encoders decode in display order.
///
/// `max_dec_frame_buffering` follows the same logic: it must be at
/// least as large as the reorder window we settle on, and never
/// below the level-derived buffering cap.
///
/// Both values floor at 1 so [`DpbOutput::push`] can always bump
/// when the queue is full (cap of 0 would deadlock the queue).
fn output_dpb_sizing(sps: &Sps) -> (u32, u32) {
    // Level-derived cap (§A.3.1 item h, Annex A Table A-1).
    // §A.3.4.1 — bit 3 of `constraint_set_flags` is constraint_set3_flag,
    // which in combination with `level_idc == 11` signals Level 1b
    // (MaxDpbMbs = 396, same as Level 1) rather than Level 1.1
    // (MaxDpbMbs = 900). For all other level_idc values the flag is
    // ignored.
    let constraint_set3_flag = (sps.constraint_set_flags & 0b0000_1000) != 0;
    let max_dpb_mbs = max_dpb_mbs_for_level(sps.level_idc, constraint_set3_flag);
    let pic_size_mbs = sps
        .pic_width_in_mbs()
        .saturating_mul(sps.frame_height_in_mbs())
        .max(1);
    let level_cap = (max_dpb_mbs / pic_size_mbs).clamp(1, 16);

    if let Some(br) = sps
        .vui
        .as_ref()
        .and_then(|v| v.bitstream_restriction.as_ref())
    {
        // §E.2.1 — encoder claim, but raise to the level cap when
        // it's smaller. See doc-comment for the rationale.
        let reorder = br.max_num_reorder_frames.max(level_cap);
        let buffering = br
            .max_dec_frame_buffering
            .max(reorder)
            .max(level_cap)
            .max(1);
        return (reorder, buffering);
    }

    // §A.3.1 item j — bitstream_restriction absent → both default
    // to the level-derived buffering cap.
    (level_cap, level_cap)
}

/// §7.4.3 — map `(field_pic_flag, bottom_field_flag)` into the
/// [`PicStructure`] that `ref_list` / DPB bookkeeping consumes.
fn pic_structure_from_flags(field_pic_flag: bool, bottom_field_flag: bool) -> PicStructure {
    match (field_pic_flag, bottom_field_flag) {
        (false, _) => PicStructure::Frame,
        (true, false) => PicStructure::TopField,
        (true, true) => PicStructure::BottomField,
    }
}

/// Project an [`Sps`] into the subset of fields [`derive_poc`] needs.
fn make_poc_sps(sps: &Sps) -> PocSps {
    PocSps {
        pic_order_cnt_type: sps.pic_order_cnt_type,
        log2_max_frame_num_minus4: sps.log2_max_frame_num_minus4,
        log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
        delta_pic_order_always_zero_flag: sps.delta_pic_order_always_zero_flag,
        offset_for_non_ref_pic: sps.offset_for_non_ref_pic,
        offset_for_top_to_bottom_field: sps.offset_for_top_to_bottom_field,
        num_ref_frames_in_pic_order_cnt_cycle: sps.num_ref_frames_in_pic_order_cnt_cycle,
        offset_for_ref_frame: sps.offset_for_ref_frame.clone(),
        frame_mbs_only_flag: sps.frame_mbs_only_flag,
    }
}

/// Convert §7.3.3.1 RPLM op to the §8.2.4.3 ref_list equivalent.
fn slice_rplm_to_ref_rplm(op: &SliceRplmOp) -> RplmOp {
    match *op {
        SliceRplmOp::Subtract(v) => RplmOp::Subtract(v),
        SliceRplmOp::Add(v) => RplmOp::Add(v),
        SliceRplmOp::LongTerm(v) => RplmOp::LongTerm(v),
    }
}

/// Convert §7.3.3.3 MMCO op to the §8.2.5.4 ref_list equivalent.
fn slice_mmco_to_ref_mmco(op: &SliceMmcoOp) -> RefMmcoOp {
    match *op {
        SliceMmcoOp::MarkShortTermUnused(v) => RefMmcoOp::MarkShortTermUnused(v),
        SliceMmcoOp::MarkLongTermUnused(v) => RefMmcoOp::MarkLongTermUnused(v),
        SliceMmcoOp::AssignLongTerm(d, ltfi) => RefMmcoOp::AssignLongTerm(d, ltfi),
        SliceMmcoOp::SetMaxLongTermIdx(v) => RefMmcoOp::SetMaxLongTermIdx(v),
        SliceMmcoOp::MarkAllUnused => RefMmcoOp::MarkAllUnused,
        SliceMmcoOp::AssignCurrentLongTerm(v) => RefMmcoOp::AssignCurrentLongTerm(v),
    }
}

impl Decoder for H264CodecDecoder {
    fn codec_id(&self) -> &CodecId {
        &self.codec_id
    }

    fn set_execution_context(&mut self, ctx: &oxideav_core::ExecutionContext) {
        self.set_threads(ctx.threads);
    }

    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if self.threads > 1 {
            self.ft_ensure();
            if let Some(ft) = self.ft.as_mut() {
                ft.queue
                    .push_back(Queued::Packet(packet.pts, packet.time_base));
            }
        } else {
            self.pending_pts = packet.pts;
            self.pending_time_base = packet.time_base;
        }
        let res = self.send_packet_nals(packet);
        self.ft_pump(false);
        res
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(vf) = self.held_frame.take() {
            return Ok(Frame::Video(vf));
        }
        let (vf, shape) = self.receive_shaped()?;
        // The description changes together with the first frame of a
        // new shape (never at the header announcing it: pictures of
        // the old shape may still have been queued for output). Every
        // picture carries the shape of the SPS it was decoded with, so
        // the old-shape pictures still in the §C.4 reorder queue have
        // all come out before this point, whatever the worker budget.
        let changed = self.emitted_shape.is_some_and(|prev| prev != shape);
        self.emitted_shape = Some(shape);
        if changed {
            // Counter, answer and in-band event move together: the
            // event is returned immediately before the frame, which is
            // held for the next call.
            self.params_generation = self.params_generation.wrapping_add(1);
            self.held_frame = Some(vf);
            return Ok(Frame::StreamParams(Box::new(
                shape.to_params(&self.codec_id),
            )));
        }
        Ok(Frame::Video(vf))
    }

    fn output_params(&self) -> Option<CodecParameters> {
        let shape = self.emitted_shape.or_else(|| self.announced_shape())?;
        Some(shape.to_params(&self.codec_id))
    }

    fn output_pixel_format(&self) -> Option<oxideav_core::PixelFormat> {
        self.output_params().and_then(|p| p.pixel_format)
    }

    fn output_params_generation(&self) -> u64 {
        self.params_generation
    }

    fn flush(&mut self) -> Result<()> {
        // Frame threading — replay every held-back event first.
        self.ft_pump(true);
        self.flush_inner()
    }

    fn reset(&mut self) -> Result<()> {
        // Frame threading — drop held-back input, let in-flight
        // pictures finish (nothing reads them any more).
        if let Some(ft) = self.ft.as_mut() {
            ft.queue.clear();
            ft.queued_slices = 0;
        }
        self.pending_sd = None;
        self.in_progress = None;
        self.ft_shutdown();
        self.reset_inner()
    }
}

impl H264CodecDecoder {
    /// The description of the output before the first frame: the
    /// next picture already released for output, else the active SPS,
    /// else the lowest-id SPS stored (an `avcC` record's, or one
    /// received in band ahead of the first slice).
    fn announced_shape(&self) -> Option<OutShape> {
        if let Some(front) = self.ready.front() {
            return Some(front.shape);
        }
        let sps = self
            .driver
            .active_sps()
            .or_else(|| (0..32).find_map(|id| self.driver.sps(id)))?;
        Some(OutShape::of_sps(sps, self.scp_plane_mode))
    }

    /// The next output frame (§C.4 order) with its description.
    fn receive_shaped(&mut self) -> Result<(VideoFrame, OutShape)> {
        loop {
            // §C.4 — bumped / already-released pictures come out first
            // in the order the bumping process produced them. A picture
            // still being reconstructed on the pool holds the queue
            // until it is done (waited for at end of stream).
            if let Some(front) = self.ready.front() {
                if let OutPic::Pending(planes) = &front.pic {
                    if planes.is_done().is_none() && !self.eof {
                        return Err(Error::NeedMore);
                    }
                    let ok = planes.wait_done();
                    let frame = if ok { planes.take_output() } else { None };
                    let shape = front.shape;
                    self.ready.pop_front();
                    return match frame {
                        Some(vf) => Ok((vf, shape)),
                        None => Err(Error::invalid(
                            "h264: frame-threaded reconstruction of a picture failed",
                        )),
                    };
                }
                if let Some(OutFrame {
                    pic: OutPic::Ready(vf),
                    shape,
                }) = self.ready.pop_front()
                {
                    return Ok((vf, shape));
                }
            }
            // Try a conservative bump on the output DPB. Per §C.4 / the
            // `pop_ready` semantics, this only yields a picture when the
            // queue is genuinely over capacity (mid-stream backpressure).
            if let Some(bumped) = self.output_dpb.pop_ready() {
                self.ready.push_back(bumped.picture);
                continue;
            }
            // EOF: drain everything remaining in POC-ascending order
            // (§C.4 "no_output_of_prior_pics_flag == 0" / end-of-stream).
            if self.eof {
                let drained = self.output_dpb.flush();
                if drained.is_empty() {
                    return Err(Error::Eof);
                }
                for e in drained {
                    self.ready.push_back(e.picture);
                }
                continue;
            }
            return Err(Error::NeedMore);
        }
    }
}

impl H264CodecDecoder {
    /// Handle one parsed NAL event — directly, or (frame threading)
    /// queued behind the slice-data parses running ahead on the pool.
    fn dispatch_event(&mut self, ev: Event) {
        if let Some(ft) = self.ft.as_mut() {
            let task = match &ev {
                Event::Slice {
                    header,
                    rbsp,
                    slice_data_cursor,
                    pps,
                    sps,
                    ..
                } if !sps.separate_colour_plane_flag && header.redundant_pic_cnt == 0 => {
                    ft.queued_slices += 1;
                    Some(Deferred::spawn(
                        &ft.pool,
                        SdInput {
                            rbsp: rbsp.clone(),
                            cursor: *slice_data_cursor,
                            header: header.clone(),
                            sps: sps.clone(),
                            pps: pps.clone(),
                        },
                        parse_sd as fn(SdInput) -> SdResult,
                    ))
                }
                _ => None,
            };
            ft.queue.push_back(Queued::Event(Box::new(ev), task));
            return;
        }
        self.handle_event_logged(ev);
    }

    fn handle_event_logged(&mut self, ev: Event) {
        // Counted for decode_error_count() rather than printed: a library
        // leaves reporting to its caller.
        if self.handle_event(ev).is_err() {
            self.decode_errors += 1;
        }
        self.pending_sd = None;
    }

    /// Frame threading — create the worker pool for the budget.
    fn ft_ensure(&mut self) {
        if self.ft.is_none() && self.threads > 1 {
            self.ft = Some(FtState {
                pool: Pool::new(self.threads),
                queue: VecDeque::new(),
                queued_slices: 0,
                slots: HashMap::new(),
                inflight: VecDeque::new(),
                finished: Arc::default(),
            });
        }
    }

    /// Frame threading — replay held-back events in arrival order until
    /// at most a budget's worth of slices is held back (`all`: every
    /// one).
    fn ft_pump(&mut self, all: bool) {
        loop {
            let Some(ft) = self.ft.as_mut() else {
                return;
            };
            if !all && ft.queued_slices <= ft.pool.threads() {
                return;
            }
            let Some(q) = ft.queue.pop_front() else {
                return;
            };
            match q {
                Queued::Packet(pts, tb) => {
                    self.pending_pts = pts;
                    self.pending_time_base = tb;
                }
                Queued::Event(ev, task) => {
                    if task.is_some() {
                        ft.queued_slices -= 1;
                    }
                    self.pending_sd = task;
                    self.handle_event_logged(*ev);
                }
            }
        }
    }

    /// Frame threading — wait for every in-flight picture, store the
    /// pool's reference pictures with their samples and drop the pool.
    fn ft_shutdown(&mut self) {
        // A picture in progress continues serially.
        self.ft_convert_in_progress();
        self.ft_materialize();
        if let Some(ft) = self.ft.as_mut() {
            for p in ft.inflight.drain(..) {
                p.wait_done();
            }
        }
        // Pictures still queued for output keep their planes alive.
        self.ft = None;
    }

    /// Frame threading — before a picture decodes serially: replace the
    /// sample-less reference-store entries of the pool's pictures by
    /// complete pictures.
    fn ft_materialize(&mut self) {
        let Some(ft) = self.ft.as_mut() else {
            return;
        };
        for (key, planes) in ft.slots.drain() {
            let ok = planes.wait_done();
            let Some(shell) = self.ref_store.get_by_key(key) else {
                continue;
            };
            let mut full = shell.clone();
            if let Some(m) = planes.wait_motion() {
                full.set_motion(&m);
            }
            let (luma, cb, cr) = planes.assemble();
            let n_l = (full.width_in_samples * full.height_in_samples) as usize;
            let n_c = (full.chroma_width() * full.chroma_height()) as usize;
            let len_ok =
                |p: &Option<Samples>, n: usize| p.as_ref().map_or(n == 0, |p| p.len() == n);
            let (bd_y, bd_c) = (full.bit_depth_luma, full.bit_depth_chroma);
            if ok && len_ok(&luma, n_l) && len_ok(&cb, n_c) && len_ok(&cr, n_c) {
                full.luma = luma.unwrap_or_else(|| Samples::zeroed(0, bd_y));
                full.cb = cb.unwrap_or_else(|| Samples::zeroed(0, bd_c));
                full.cr = cr.unwrap_or_else(|| Samples::zeroed(0, bd_c));
            } else {
                full.luma = Samples::zeroed(n_l, bd_y);
                full.cb = Samples::zeroed(n_c, bd_c);
                full.cr = Samples::zeroed(n_c, bd_c);
            }
            self.ref_store.insert(key, full);
        }
    }

    /// Frame threading — turn the frame-threaded picture in progress
    /// into a serially decoded one: reconstruct the samples its slices
    /// planned so far into its picture (deblocking stays with
    /// finalization, as for any serial picture).
    fn ft_convert_in_progress(&mut self) {
        let Some(ip) = self.in_progress.as_mut() else {
            return;
        };
        let Some(mut ftp) = ip.ft.take() else {
            return;
        };
        for w in ftp.works.iter_mut() {
            w.refs.resolve_colocated_motion();
        }
        reconstruct::ft_motion_stage(&mut ftp.works, &ip.pic, &mut ip.grid);
        crate::frame_thread::run_pixels(&mut ip.pic, &mut ip.grid, &ftp.works, None, None);
        self.ft_materialize();
    }

    /// Frame threading — queue the sample stage of a finalized picture.
    #[allow(clippy::too_many_arguments)]
    fn ft_spawn(
        &mut self,
        planes: Arc<SharedPlanes>,
        ftp: FtPicture,
        mut samples: Picture,
        mut grid: MbGrid,
        deblock: Option<(i32, i32)>,
        sps: Sps,
        pps: crate::pps::Pps,
        mb_field_flags: Vec<bool>,
        pts: Option<i64>,
        crop: FrameCropMargins,
    ) {
        let Some(ft) = self.ft.as_mut() else {
            planes.abort();
            return;
        };
        // Bound the pictures in flight by the budget (plus two queued,
        // so a worker that finishes finds the next picture ready): wait
        // for any of them to finish, helping with queued parses
        // meanwhile.
        loop {
            let seen = ft.finished.get();
            ft.inflight.retain(|p| p.is_done().is_none());
            if ft.inflight.len() < ft.pool.threads() + 2 {
                break;
            }
            if !ft.pool.help_one() {
                ft.finished.wait_past(seen);
            }
        }
        ft.inflight.push_back(planes.clone());
        let finished = ft.finished.clone();
        ft.pool.spawn_low(move || {
            let job_planes = planes.clone();
            let mut ftp = ftp;
            // However the job ends, it frees its slot.
            struct Done(Arc<crate::frame_thread::JobsFinished>);
            impl Drop for Done {
                fn drop(&mut self) {
                    self.0.bump();
                }
            }
            let _done = Done(finished);
            crate::frame_thread::run_job(&job_planes, move || {
                // §8.4.1 — the deferred motion, published for the B
                // slices that take this picture as co-located picture.
                for w in ftp.works.iter_mut() {
                    if !w.refs.resolve_colocated_motion() {
                        planes.abort();
                        return;
                    }
                }
                reconstruct::ft_motion_stage(&mut ftp.works, &samples, &mut grid);
                planes.set_motion(crate::picture::MotionGrids::from_grid(&grid));
                let db = deblock.map(|(alpha_off, beta_off)| crate::frame_thread::FtDeblock {
                    alpha_off,
                    beta_off,
                    sps: &sps,
                    pps: &pps,
                    mb_field_flags: &mb_field_flags,
                });
                if crate::frame_thread::run_pixels(
                    &mut samples,
                    &mut grid,
                    &ftp.works,
                    db,
                    Some(&planes),
                ) {
                    drop(ftp);
                    drop(grid);
                    let vf = picture_to_video_frame(&samples, pts, crop);
                    planes.finish(Some(vf));
                } else {
                    planes.abort();
                }
            });
        });
    }

    fn send_packet_nals(&mut self, packet: &Packet) -> Result<()> {
        let data = packet.data.clone();
        match self.length_size {
            Some(n) => {
                // AVCC framing — walk length-prefixed NAL units and
                // hand each to the driver.
                let mut i = 0usize;
                let n = n as usize;
                while i < data.len() {
                    if i + n > data.len() {
                        // Zero bytes too few to be a prefix are padding
                        // some writers leave; every unit was read.
                        if data[i..].iter().all(|&b| b == 0) {
                            break;
                        }
                        return Err(Error::invalid("h264: AVCC length prefix truncated"));
                    }
                    let mut len = 0usize;
                    for k in 0..n {
                        len = (len << 8) | data[i + k] as usize;
                    }
                    i += n;
                    if i + len > data.len() {
                        return Err(Error::invalid("h264: AVCC NAL payload truncated"));
                    }
                    // Ignore per-slice errors so the stream can keep
                    // feeding. Real errors in parse step 1 (NAL parse)
                    // already aborted above; these are reconstruction
                    // errors the caller may want to log, but we drop
                    // them for now to avoid killing the stream on one
                    // broken slice (e.g. unsupported MB type).
                    if let Some(ev) = self.parse_nal(&data[i..i + len])? {
                        self.dispatch_event(ev);
                    }
                    i += len;
                }
                Ok(())
            }
            None => {
                // Annex B framing. Collect events first so the driver
                // borrow ends before we recurse into handle_event
                // (which re-borrows self.driver to read active_sps /
                // pps).
                let events: Vec<_> = AnnexBSplitter::new(&data)
                    .map(|nal| self.parse_nal(nal))
                    .collect();
                for ev in events {
                    if let Some(ev) = ev? {
                        self.dispatch_event(ev);
                    }
                }
                Ok(())
            }
        }
    }

    /// Parse one NAL unit into its event. A unit the decoding process
    /// does not need is no reason to give up the picture it travels
    /// with: when such a unit is malformed it is counted in
    /// [`Self::decode_error_count`] and skipped (`Ok(None)`), and the
    /// slices around it still decode. An error in a parameter set or a
    /// slice is the caller's to see.
    fn parse_nal(&mut self, nal: &[u8]) -> Result<Option<Event>> {
        match self.driver.process_nal(nal) {
            Ok(ev) => Ok(Some(ev)),
            Err(_) if nal_is_dispensable(nal) => {
                self.decode_errors += 1;
                Ok(None)
            }
            Err(e) => Err(Error::invalid(format!("h264 NAL parse: {e}"))),
        }
    }

    fn flush_inner(&mut self) -> Result<()> {
        // §7.3.2.9 — decode any partitioned slice still waiting for
        // (possibly absent) partition-B/C payloads at EOF.
        self.flush_pending_dp_slice()?;
        // §7.4.1.2 — close any picture we've been assembling so it reaches
        // the DPB + output queue before the caller drains at EOF.
        if self.finalize_in_progress_picture().is_err() {
            self.decode_errors += 1;
        }
        // §C.4.4 — a trailing unpaired PAFF field at EOF can never gain a
        // complementary partner; emit it as a standalone half-height
        // frame so it is not silently dropped.
        self.flush_pending_field();
        // §8.1 — flush the three separate-colour-plane sub-decoders and
        // merge their drained plane pictures into three-plane frames.
        if let Some(scp) = self.scp.as_mut() {
            for sub in scp.subs.iter_mut() {
                sub.flush()?;
            }
            self.drain_and_merge_scp();
        }
        self.eof = true;
        Ok(())
    }

    fn reset_inner(&mut self) -> Result<()> {
        self.driver = H264Driver::new();
        // The out-of-band parameter sets stay in force across a seek.
        for nal in &self.extradata_nals {
            let _ = self.driver.process_nal(nal);
        }
        self.last_slice = None;
        self.decode_errors = 0;
        self.eof = false;
        // §C.4 — wipe the output queue and any picture that was
        // already bumped but not yet consumed.
        self.output_dpb.reset();
        self.ready.clear();
        // A new-shape frame held behind its already-returned event is
        // stale too; the event's shape stays the reference the next
        // frame is compared with (counter and answer already moved).
        self.held_frame = None;
        self.pending_pts = None;
        self.ref_store = RefPicStore::new();
        self.dpb_entries.clear();
        self.poc_state = PocState::default();
        self.next_dpb_key = 0;
        self.prev_had_mmco5 = false;
        self.prev_reference_top_foc = 0;
        self.prev_ref_frame_num = None;
        self.sequence_geometry = None;
        self.random_access_entry = None;
        self.recovery_point_pending = None;
        self.recovery_gate = None;
        // Drop any picture currently being assembled — reset implies we
        // discard in-flight state, not deliver it.
        self.in_progress = None;
        self.pending_field = None;
        // §8.1 — drop the separate-colour-plane sub-decoders wholesale;
        // a post-reset stream re-creates them at its first SCP slice.
        self.scp = None;
        Ok(())
    }
}

/// §8.4.1.2.3 — snapshot the per-4x4-block motion data from the
/// freshly-decoded picture's [`MbGrid`] into its [`Picture`] so
/// subsequent B slices can consult the colocated block for temporal
/// direct mode.
///
/// The `Picture`'s sample buffer already contains the decoded samples;
/// this only populates the optional mv / refIdx / intra grids. Called
/// by `finalize_in_progress_picture` whether the picture is a
/// reference or not — non-reference pictures never feed a later B
/// slice, but the per-picture cost of the copy is tiny and it keeps
/// the code path uniform.
fn snapshot_grid_into_picture(pic: &mut Picture, grid: &MbGrid) {
    pic.set_motion(&crate::picture::MotionGrids::from_grid(grid));
}

/// §C.4.4 / §8.4.2 — re-interleave a complementary pair of half-height
/// field pictures into a single full-height frame.
///
/// The `top` field's row `r` becomes the frame's even row `2*r`; the
/// `bottom` field's row `r` becomes the frame's odd row `2*r + 1`. The
/// two fields are decoded independently (each as a half-height picture)
/// so their luma + chroma plane geometries are identical apart from
/// occupying alternate output lines. The frame inherits the fields' bit
/// depth, chroma format and width.
fn interleave_fields(top: &Picture, bottom: &Picture) -> Picture {
    let w = top.width_in_samples;
    let field_h = top.height_in_samples;
    let frame_h = field_h * 2;
    let mut frame = Picture::new(
        w,
        frame_h,
        top.chroma_array_type,
        top.bit_depth_luma,
        top.bit_depth_chroma,
    );

    // Luma: copy each field row into its parity-selected frame row.
    let wl = w as usize;
    for r in 0..field_h as usize {
        let dst_row = 2 * r;
        frame
            .luma
            .copy_from(dst_row * wl, top.luma.slice(r * wl..r * wl + wl));
        let dst_row_b = 2 * r + 1;
        frame
            .luma
            .copy_from(dst_row_b * wl, bottom.luma.slice(r * wl..r * wl + wl));
    }

    // Chroma: same interleave on each chroma plane.
    if top.chroma_array_type != 0 {
        let cw = top.chroma_width() as usize;
        let cfh = top.chroma_height() as usize;
        for r in 0..cfh {
            let dst_row = 2 * r;
            let dst_row_b = 2 * r + 1;
            let row = r * cw..r * cw + cw;
            frame.cb.copy_from(dst_row * cw, top.cb.slice(row.clone()));
            frame
                .cb
                .copy_from(dst_row_b * cw, bottom.cb.slice(row.clone()));
            frame.cr.copy_from(dst_row * cw, top.cr.slice(row.clone()));
            frame.cr.copy_from(dst_row_b * cw, bottom.cr.slice(row));
        }
    }

    frame.pic_order_cnt = top.pic_order_cnt.min(bottom.pic_order_cnt);
    frame.frame_num = top.frame_num;
    frame
}

/// Convert a reconstructed [`Picture`] to a [`VideoFrame`].
///
/// Samples are emitted at the picture's native bit depth:
/// * 8-bit luma/chroma → one byte per sample, clamped to `0..=255`.
///   Stride is `width_in_samples` for luma and `chroma_width()` for
///   each chroma plane (matches `PixelFormat::Yuv420P` / `Yuv422P` /
///   `Yuv444P` layout).
/// * 9..=14-bit luma/chroma (High10 / High 4:2:2 / High 4:4:4
///   Predictive) → two bytes per sample, little-endian, clamped to
///   `0..=(1 << bit_depth) - 1`. Stride is `width * 2` for luma and
///   `chroma_width * 2` for chroma. This matches the `Yuv420P10Le` /
///   `Yuv422P10Le` / `Yuv444P10Le` (and 12-bit) layouts documented on
///   `oxideav_core::PixelFormat`: little-endian u16 packed two bytes
///   per sample.
///
/// The slim `VideoFrame` shape only carries `pts` + `planes`; the pixel
/// format / resolution / time_base live on the stream's
/// [`CodecParameters`] (set by the decoder from the SPS).
fn picture_to_video_frame(pic: &Picture, pts: Option<i64>, crop: FrameCropMargins) -> VideoFrame {
    let w = pic.width_in_samples as usize;
    let h = pic.height_in_samples as usize;
    let cw = pic.chroma_width() as usize;

    // §7.4.2.1.1 — the output is the cropping rectangle of the decoded
    // picture. The margins are luma samples; the chroma margins follow
    // from SubWidthC / SubHeightC (Table 6-1). `CropUnitX` /
    // `CropUnitY` are multiples of the subsampling factors, so the
    // divisions are exact. Margins are clamped so a malformed SPS can
    // never index past the picture (the parser rejects such SPSs).
    let left = (crop.left as usize).min(w);
    let top = (crop.top as usize).min(h);
    let out_w = w - left - (crop.right as usize).min(w - left);
    let out_h = h - top - (crop.bottom as usize).min(h - top);
    let (sub_w, sub_h) = match pic.chroma_array_type {
        1 => (2, 2),
        2 => (2, 1),
        _ => (1, 1),
    };

    // Samples wider than 8-bit are stored as little-endian u16 (two
    // bytes per sample) — matches the `Yuv*P10Le` / `Yuv*P12Le` layouts
    // documented on `PixelFormat`. Both High10 (bit_depth=10) and
    // High444 / High422 12-bit use the same 16-bit container, so a
    // single ">8 bit" branch covers every >8-bit case the H.264 spec
    // exposes (§7.4.2.1.1 caps `bit_depth_luma_minus8` at 6).
    let luma_wide = pic.bit_depth_luma > 8;
    let chroma_wide = pic.bit_depth_chroma > 8;

    let luma_max: i32 = (1i32 << pic.bit_depth_luma) - 1;
    let chroma_max: i32 = (1i32 << pic.bit_depth_chroma) - 1;

    // Pack the `rect_w` x `rect_h` window at (`x0`, `y0`) of a plane
    // whose row stride is `src_stride` samples.
    #[allow(clippy::too_many_arguments)]
    fn pack(
        src: &Samples,
        src_stride: usize,
        x0: usize,
        y0: usize,
        rect_w: usize,
        rect_h: usize,
        wide: bool,
        max: i32,
    ) -> Vec<u8> {
        let stride = src_stride.max(1);
        let rows = src.len() / stride;
        let x1 = (x0 + rect_w).min(stride);
        let x0 = x0.min(x1);
        let row_range = |r: usize| r * stride + x0..r * stride + x1;
        let rows_out = rows.saturating_sub(y0).min(rect_h);
        let mut out = Vec::with_capacity(rect_w * rect_h * if wide { 2 } else { 1 });
        match src.as_ref() {
            // An 8-bit plane stores its output bytes already: whole
            // rows when the window spans the stride.
            SamplesRef::U8(v) if !wide => {
                if x0 == 0 && x1 == stride {
                    out.extend_from_slice(&v[y0 * stride..(y0 + rows_out) * stride]);
                } else {
                    for r in y0..y0 + rows_out {
                        out.extend_from_slice(&v[row_range(r)]);
                    }
                }
            }
            SamplesRef::U8(v) => {
                for r in y0..y0 + rows_out {
                    for &s in &v[row_range(r)] {
                        out.extend_from_slice(&((s as i32).min(max) as u16).to_le_bytes());
                    }
                }
            }
            SamplesRef::U16(v) => {
                for r in y0..y0 + rows_out {
                    let row = &v[row_range(r)];
                    if wide {
                        for &s in row {
                            out.extend_from_slice(&((s as i32).min(max) as u16).to_le_bytes());
                        }
                    } else {
                        out.extend(row.iter().map(|&s| s.min(255) as u8));
                    }
                }
            }
        }
        out
    }

    let luma_data = pack(&pic.luma, w, left, top, out_w, out_h, luma_wide, luma_max);
    let luma_stride = if luma_wide { out_w * 2 } else { out_w };
    let mut planes = vec![VideoPlane {
        stride: luma_stride,
        data: luma_data,
    }];
    if pic.chroma_array_type != 0 {
        let (cx, cy) = (left / sub_w, top / sub_h);
        let (ow, oh) = (out_w / sub_w, out_h / sub_h);
        let chroma_stride = if chroma_wide { ow * 2 } else { ow };
        for src in [&pic.cb, &pic.cr] {
            planes.push(VideoPlane {
                stride: chroma_stride,
                data: pack(src, cw, cx, cy, ow, oh, chroma_wide, chroma_max),
            });
        }
    }

    VideoFrame { pts, planes }
}

#[cfg(test)]
mod tests {
    //! Unit tests for the §C.2.2 / §C.4 wiring through
    //! [`H264CodecDecoder`]. These tests bypass `handle_slice` and push
    //! fabricated [`VideoFrame`] + POC pairs straight into the output
    //! path so we exercise only the DPB-output plumbing without
    //! needing a real H.264 bitstream with B-frames in the samples
    //! dir. The bumping-logic correctness itself is already covered by
    //! `crate::dpb_output::tests`; what we assert here is that the
    //! wrapper delivers entries in POC order through `receive_frame`,
    //! honours IDR resets (§C.4), and flushes at EOF.
    //!
    //! Spec references:
    //! * §C.2.2 — "Storage and output of decoded pictures"
    //! * §C.4   — "Bumping process"
    //! * §8.2.5.4 — MMCO op 5 resets the DPB
    //! * Annex A Table A-1 — level-derived MaxDpbMbs defaults
    use super::*;
    use crate::dpb_output::OutputEntry;

    /// Build a tiny VideoFrame so tests can track individual pictures
    /// without carrying real pixel data.
    fn vf(tag: u8) -> VideoFrame {
        VideoFrame {
            pts: None,
            planes: vec![VideoPlane {
                stride: 1,
                data: vec![tag],
            }],
        }
    }

    /// Test access: pull the single-byte "tag" out of a VideoFrame
    /// planted by `vf`.
    fn vf_tag(f: &Frame) -> u8 {
        match f {
            Frame::Video(v) => v.planes[0].data[0],
            _ => panic!("non-video frame"),
        }
    }

    fn push_entry(dec: &mut H264CodecDecoder, tag: u8, poc: i32, frame_num: u32) {
        let entry = OutputEntry {
            picture: OutFrame {
                pic: OutPic::Ready(vf(tag)),
                shape: ShapeTraits::default().shape(1, 1, FrameCropMargins::default()),
            },
            pic_order_cnt: poc,
            frame_num,
            needed_for_output: true,
        };
        if let Some(bumped) = dec.output_dpb.push(entry) {
            dec.ready.push_back(bumped.picture);
        }
    }

    /// §C.4 — with `max_num_reorder_frames == 2`, feeding a decode
    /// order that reorders POC mid-stream must eventually deliver
    /// every picture in POC-ascending order. Mid-stream order depends
    /// on when the bumping process fires (queue-full threshold); the
    /// end-of-stream flush cleans up the tail.
    ///
    /// Trace (cap = 2, bump runs BEFORE each insertion when len == cap):
    ///   push (POC 0, tag 10): queue=[0]
    ///   push (POC 4, tag 11): queue=[0,4]
    ///   push (POC 2, tag 12): bump lowest POC 0 (tag 10) → ready;
    ///                         queue=[4,2]
    ///   push (POC 1, tag 13): bump lowest POC 2 (tag 12) → ready;
    ///                         queue=[4,1]
    ///   push (POC 3, tag 14): bump lowest POC 1 (tag 13) → ready;
    ///                         queue=[4,3]
    ///   flush: sorted ascending → [POC 3 (tag 14), POC 4 (tag 11)]
    ///
    /// Ready drain: 10, 12, 13. Flush: 14, 11. Total: 10, 12, 13, 14, 11.
    /// This is NOT strictly POC-ascending because the bumping process
    /// is conservative — it emits the lowest-POC entry *currently
    /// queued* when capacity is reached, not the lowest POC across
    /// the whole stream. That matches §C.4's real-decoder behaviour.
    /// For a genuinely ascending output the bitstream must give the
    /// decoder enough slack (i.e. a `max_num_reorder_frames` large
    /// enough to hold every picture that could reorder past the one
    /// being bumped).
    #[test]
    fn reorder_with_small_dpb_matches_conservative_bumping() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        dec.output_dpb = DpbOutput::<OutFrame>::new(2, 3);

        push_entry(&mut dec, 10, 0, 0); // IDR
        push_entry(&mut dec, 11, 4, 1); // P
        push_entry(&mut dec, 12, 2, 2); // B
        push_entry(&mut dec, 13, 1, 3); // B
        push_entry(&mut dec, 14, 3, 4); // B

        dec.flush().expect("flush");

        let mut tags = Vec::new();
        while let Ok(f) = dec.receive_frame() {
            tags.push(vf_tag(&f));
        }

        assert_eq!(tags, vec![10, 12, 13, 14, 11]);
    }

    /// §C.4 — with a reorder window that *is* large enough to hold
    /// every out-of-order picture, the flush at EOF produces the
    /// fully POC-ascending output order expected for display.
    #[test]
    fn reorder_with_sufficient_dpb_yields_strictly_ascending_poc() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        // Cap = 5 ≥ number of pictures → nothing bumps mid-stream,
        // every picture goes through the end-of-stream flush in POC
        // order.
        dec.output_dpb = DpbOutput::<OutFrame>::new(5, 5);

        // Same IPBBB decode order as above.
        push_entry(&mut dec, 10, 0, 0); // IDR
        push_entry(&mut dec, 11, 4, 1); // P
        push_entry(&mut dec, 12, 2, 2); // B
        push_entry(&mut dec, 13, 1, 3); // B
        push_entry(&mut dec, 14, 3, 4); // B

        dec.flush().expect("flush");

        let mut tags = Vec::new();
        let mut pocs = Vec::new();
        while let Ok(f) = dec.receive_frame() {
            tags.push(vf_tag(&f));
            // Reconstruct POC from our tagging scheme (tag -> poc):
            // 10->0, 11->4, 12->2, 13->1, 14->3.
            let poc = match vf_tag(&f) {
                10 => 0,
                11 => 4,
                12 => 2,
                13 => 1,
                14 => 3,
                _ => unreachable!(),
            };
            pocs.push(poc);
        }

        // Expected POC-ascending order: 0, 1, 2, 3, 4 → tags 10, 13, 12, 14, 11.
        assert_eq!(tags, vec![10, 13, 12, 14, 11]);
        assert_eq!(pocs, vec![0, 1, 2, 3, 4]);
    }

    /// §C.4 — a full flush drains the DPB in POC order at EOF.
    #[test]
    fn flush_at_eof_drains_in_poc_order() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        dec.output_dpb = DpbOutput::<OutFrame>::new(8, 8);

        // Decode order: [POC 3, POC 1, POC 2] — nothing bumped mid-stream
        // because we stay below capacity.
        push_entry(&mut dec, 0xA0, 3, 0);
        push_entry(&mut dec, 0xA1, 1, 1);
        push_entry(&mut dec, 0xA2, 2, 2);

        // Before flush(), nothing is over capacity → receive_frame gets
        // NeedMore.
        assert!(matches!(dec.receive_frame(), Err(Error::NeedMore)));

        dec.flush().expect("flush");

        let tags: Vec<u8> =
            std::iter::from_fn(|| dec.receive_frame().ok().map(|f| vf_tag(&f))).collect();
        // POC ascending: 1, 2, 3 → tags 0xA1, 0xA2, 0xA0.
        assert_eq!(tags, vec![0xA1, 0xA2, 0xA0]);
    }

    /// §C.4 — at EOF with an empty queue, `receive_frame` returns
    /// `Error::Eof` not `NeedMore`.
    #[test]
    fn eof_on_empty_queue_after_flush() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        dec.flush().expect("flush");
        assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
    }

    /// §C.4 — `receive_frame` returns `NeedMore` mid-stream when the
    /// queue is under capacity.
    #[test]
    fn need_more_before_any_push() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        assert!(matches!(dec.receive_frame(), Err(Error::NeedMore)));
    }

    /// §C.4 — the pre-IDR drain: when a new IDR lands, any pictures
    /// still pending from the previous coded video sequence must be
    /// delivered in POC order before the IDR itself.
    ///
    /// We simulate this by pushing a few entries, then doing the same
    /// flush-into-ready + reset dance `handle_slice` does on an IDR
    /// boundary, then pushing the new IDR. The POC counter restarts
    /// from 0 on IDR, but the old sequence's pictures still need to
    /// come out first.
    #[test]
    fn idr_drains_pending_pictures_in_poc_order() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        dec.output_dpb = DpbOutput::<OutFrame>::new(4, 4);

        // Sequence 1: POCs 0, 4, 2, 1 — four frames queued, none bumped.
        push_entry(&mut dec, 1, 0, 0);
        push_entry(&mut dec, 2, 4, 1);
        push_entry(&mut dec, 3, 2, 2);
        push_entry(&mut dec, 4, 1, 3);

        // Mimic `handle_slice`'s IDR branch: drain pending into `ready`
        // then reset the output DPB.
        for drained in dec.output_dpb.flush() {
            dec.ready.push_back(drained.picture);
        }
        dec.output_dpb.reset();

        // IDR at POC 0 kicks off sequence 2.
        push_entry(&mut dec, 100, 0, 0);

        // EOF drains the IDR itself too.
        dec.flush().expect("flush");

        let tags: Vec<u8> =
            std::iter::from_fn(|| dec.receive_frame().ok().map(|f| vf_tag(&f))).collect();
        // Sequence 1 in POC order (0, 1, 2, 4) → tags [1, 4, 3, 2]
        // followed by sequence 2's IDR (100).
        assert_eq!(tags, vec![1, 4, 3, 2, 100]);
    }

    /// §C.4 — `reset()` wipes both the output DPB and the "already
    /// bumped" queue.
    #[test]
    fn reset_clears_output_dpb_and_ready() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        dec.output_dpb = DpbOutput::<OutFrame>::new(2, 2);
        // Fill + overflow so one entry lands in `ready`.
        push_entry(&mut dec, 1, 0, 0);
        push_entry(&mut dec, 2, 1, 1);
        push_entry(&mut dec, 3, 2, 2); // bumps lowest POC (0) → ready.
        assert_eq!(dec.ready.len(), 1);
        assert_eq!(dec.output_dpb.len(), 2);

        dec.reset().expect("reset");
        assert_eq!(dec.output_dpb.len(), 0);
        assert!(dec.ready.is_empty());
        assert!(matches!(dec.receive_frame(), Err(Error::NeedMore)));
    }

    /// VUI policy: when the encoder claims a `max_num_reorder_frames`
    /// at-or-above the level-derived cap we honour it (the encoder
    /// has correctly characterised its stream); when it's below
    /// the level cap we raise to the cap. solana-ad's High@L3.1 720p
    /// run is the textbook case for the floor — the VUI claims 2
    /// but the stream uses a 4-frame B-pyramid that needs 4. See
    /// `output_dpb_sizing` doc-comment.
    #[test]
    fn dpb_sizing_honours_vui_when_at_or_above_level_cap() {
        use crate::sps::Sps;
        use crate::vui::{BitstreamRestriction, VuiParameters};

        // 176x144 (PicSize=99 mb) at level 3.0 → MaxDpbMbs/PicSize =
        // 8100/99 = 81 → clamp to 16. VUI claims reorder=16, buffer=16
        // → both honoured exactly because they match the cap.
        let sps = Sps {
            profile_idc: 66,
            constraint_set_flags: 0,
            level_idc: 30,
            seq_parameter_set_id: 0,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: false,
            seq_scaling_matrix_present_flag: false,
            seq_scaling_lists: None,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 4,
            gaps_in_frame_num_value_allowed_flag: false,
            pic_width_in_mbs_minus1: 10,
            pic_height_in_map_units_minus1: 8,
            frame_mbs_only_flag: true,
            mb_adaptive_frame_field_flag: false,
            direct_8x8_inference_flag: true,
            frame_cropping: None,
            vui_parameters_present_flag: true,
            vui: Some(VuiParameters {
                bitstream_restriction: Some(BitstreamRestriction {
                    motion_vectors_over_pic_boundaries_flag: true,
                    max_bytes_per_pic_denom: 0,
                    max_bits_per_mb_denom: 0,
                    log2_max_mv_length_horizontal: 0,
                    log2_max_mv_length_vertical: 0,
                    max_num_reorder_frames: 16,
                    max_dec_frame_buffering: 16,
                }),
                ..Default::default()
            }),
        };
        assert_eq!(output_dpb_sizing(&sps), (16, 16));
    }

    /// Real-world encoder quirk: VUI claims reorder=2 but the level
    /// cap is 5 (level 3.1, 720p, PicSize=3600 mb → MaxDpbMbs/PicSize
    /// = 18000/3600 = 5). The fix raises the reorder window to the
    /// level cap so a 4-deep B-pyramid (which `max_num_reorder_frames=2`
    /// would prematurely bump out of order) decodes in display order.
    #[test]
    fn dpb_sizing_raises_undersized_vui_to_level_cap() {
        use crate::sps::Sps;
        use crate::vui::{BitstreamRestriction, VuiParameters};

        let sps = Sps {
            profile_idc: 100, // High
            constraint_set_flags: 0,
            level_idc: 31, // 3.1 → MaxDpbMbs 18000
            seq_parameter_set_id: 0,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: false,
            seq_scaling_matrix_present_flag: false,
            seq_scaling_lists: None,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 5,
            gaps_in_frame_num_value_allowed_flag: false,
            // 1280x720 → 80x45 mbs → PicSize = 3600.
            pic_width_in_mbs_minus1: 79,
            pic_height_in_map_units_minus1: 44,
            frame_mbs_only_flag: true,
            mb_adaptive_frame_field_flag: false,
            direct_8x8_inference_flag: true,
            frame_cropping: None,
            vui_parameters_present_flag: true,
            vui: Some(VuiParameters {
                bitstream_restriction: Some(BitstreamRestriction {
                    motion_vectors_over_pic_boundaries_flag: true,
                    max_bytes_per_pic_denom: 0,
                    max_bits_per_mb_denom: 0,
                    log2_max_mv_length_horizontal: 0,
                    log2_max_mv_length_vertical: 0,
                    max_num_reorder_frames: 2, // encoder's undersized claim
                    max_dec_frame_buffering: 5,
                }),
                ..Default::default()
            }),
        };
        // level_cap = 18000/3600 = 5; reorder raised from 2 → 5,
        // buffering = max(5, 5, 5) = 5.
        assert_eq!(output_dpb_sizing(&sps), (5, 5));
    }

    /// §C.4 regression — B-pyramid output ordering on a stream
    /// matching solana-ad's High@L3.1 720p shape.
    ///
    /// Decode order for a 4-deep B-pyramid following an IDR is
    /// `I0, P8, P4, B2, B6, P16, P12, B10, B14, ...` — POC values
    /// in parentheses; the encoder feeds the decoder anchor
    /// references first then fills the in-between B-frames. Before
    /// the fix, `output_dpb_sizing` honoured the encoder's
    /// `max_num_reorder_frames = 2` which forced §C.4 bumps before
    /// the in-between Bs arrived, scrambling the output. With the
    /// reorder window sized to the level-derived 5 (level 3.1 720p
    /// MaxDpbMbs/PicSize = 5), the bumping process emits frames in
    /// strict POC-ascending order.
    ///
    /// `tag` here is `display_index + 1` (1..=9) so `vf_tag` can
    /// recover monotonic display indices; the POC scheme uses the
    /// usual ×2 spacing.
    #[test]
    fn b_pyramid_emits_in_poc_order_at_level_31_720p() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        // Mirror what the production fix derives for level 3.1 720p.
        dec.output_dpb = DpbOutput::<OutFrame>::new(5, 5);

        // Decode order, with (tag = display_index + 1, POC).
        push_entry(&mut dec, 1, 0, 0); // I0   display 0
        push_entry(&mut dec, 5, 8, 1); // P8   display 4
        push_entry(&mut dec, 3, 4, 2); // P4   display 2 (ref-B / pyramid anchor)
        push_entry(&mut dec, 2, 2, 3); // B2   display 1
        push_entry(&mut dec, 4, 6, 3); // B6   display 3
        push_entry(&mut dec, 9, 16, 4); // P16  display 8
        push_entry(&mut dec, 7, 12, 5); // P12  display 6 (ref-B)
        push_entry(&mut dec, 6, 10, 5); // B10  display 5
        push_entry(&mut dec, 8, 14, 5); // B14  display 7

        dec.flush().expect("flush");

        let mut tags = Vec::new();
        while let Ok(f) = dec.receive_frame() {
            tags.push(vf_tag(&f));
        }

        // Must emerge in display order — i.e. tags monotonically 1..=9.
        assert_eq!(tags, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    /// Annex A Table A-1 fallback — when VUI is absent, use the
    /// level-derived MaxDpbMbs cap as `max_dec_frame_buffering`, and
    /// (per §A.3.1 item j) infer `max_num_reorder_frames` equal to
    /// that cap (maximum reorder window). Level 3.0 (level_idc == 30)
    /// has MaxDpbMbs = 8100; for a 176x144 (11x9 MB) picture that's
    /// Min(8100/99, 16) = 16 on both values.
    #[test]
    fn dpb_sizing_falls_back_to_level_default() {
        use crate::sps::Sps;

        let sps = Sps {
            profile_idc: 66,
            constraint_set_flags: 0,
            level_idc: 30, // Level 3.0 → MaxDpbMbs 8100.
            seq_parameter_set_id: 0,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: false,
            seq_scaling_matrix_present_flag: false,
            seq_scaling_lists: None,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 4,
            gaps_in_frame_num_value_allowed_flag: false,
            pic_width_in_mbs_minus1: 10, // width_in_mbs = 11 (176 px)
            pic_height_in_map_units_minus1: 8, // height_in_mbs = 9 (144 px)
            frame_mbs_only_flag: true,
            mb_adaptive_frame_field_flag: false,
            direct_8x8_inference_flag: true,
            frame_cropping: None,
            vui_parameters_present_flag: false,
            vui: None,
        };
        // PicSize = 11 * 9 = 99; 8100 / 99 = 81 → capped at 16
        // (max_dec_frame_buffering). Reorder inferred to match
        // buffering per §A.3.1 item j.
        assert_eq!(output_dpb_sizing(&sps), (16, 16));
    }

    /// Annex A Table A-1 — per-level MaxDpbMbs sanity. Levels that
    /// share the same MaxDpbMbs row in Table A-1 must yield the same
    /// value.
    #[test]
    fn max_dpb_mbs_per_level_table() {
        // For all level_idc values except 11, constraint_set3_flag is
        // ignored — pass `false` for the typical case.
        assert_eq!(max_dpb_mbs_for_level(10, false), 396);
        assert_eq!(max_dpb_mbs_for_level(12, false), 2_376);
        assert_eq!(max_dpb_mbs_for_level(21, false), 4_752);
        assert_eq!(max_dpb_mbs_for_level(30, false), 8_100);
        assert_eq!(max_dpb_mbs_for_level(31, false), 18_000);
        assert_eq!(max_dpb_mbs_for_level(40, false), 32_768);
        assert_eq!(max_dpb_mbs_for_level(42, false), 34_816);
        assert_eq!(max_dpb_mbs_for_level(50, false), 110_400);
        assert_eq!(max_dpb_mbs_for_level(51, false), 184_320);
        assert_eq!(max_dpb_mbs_for_level(60, false), 696_320);
        // Unknown level → conservative fallback.
        assert_eq!(max_dpb_mbs_for_level(200, false), 396);
    }

    /// §A.3.4.1 + Annex A Table A-1 — Level 1b vs Level 1.1.
    ///
    /// Both share `level_idc == 11`; `constraint_set3_flag` is the
    /// disambiguator. Level 1b's MaxDpbMbs (396) matches Level 1, NOT
    /// Level 1.1 (900). The shorthand `level_idc == 9` (Baseline /
    /// Constrained Baseline) also signals Level 1b directly.
    #[test]
    fn max_dpb_mbs_level_1b_versus_level_1_1() {
        // level_idc == 11 alone → Level 1.1 (the historical default
        // when constraint_set3_flag is unset).
        assert_eq!(max_dpb_mbs_for_level(11, false), 900);
        // level_idc == 11 with constraint_set3_flag → Level 1b.
        assert_eq!(max_dpb_mbs_for_level(11, true), 396);
        // level_idc == 9 → Level 1b shorthand (Baseline path).
        assert_eq!(max_dpb_mbs_for_level(9, false), 396);
        assert_eq!(max_dpb_mbs_for_level(9, true), 396);
    }

    /// §A.3.1 / §C.4 — sizing a Level 1b QCIF stream must use the
    /// Level 1b MaxDpbMbs (396), not the Level 1.1 value (900). For a
    /// 176x144 frame (PicSize = 11x9 = 99 MBs) that gives a
    /// level-derived reorder cap of 4, not 9.
    ///
    /// This is the textbook bug-fix case: a real Level 1b encoder
    /// signals `level_idc=11`, `constraint_set3_flag=1`, and our
    /// previous code over-buffered by treating the stream as Level 1.1.
    #[test]
    fn level_1b_qcif_stream_sized_at_level_1b_cap_not_level_1_1() {
        let mut sps = Sps {
            profile_idc: 66,
            constraint_set_flags: 0b0000_1000, // constraint_set3_flag = 1
            level_idc: 11,
            seq_parameter_set_id: 0,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: false,
            seq_scaling_matrix_present_flag: false,
            seq_scaling_lists: None,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 1,
            gaps_in_frame_num_value_allowed_flag: false,
            pic_width_in_mbs_minus1: 10,       // 11 MBs wide → 176 px
            pic_height_in_map_units_minus1: 8, // 9 map units high
            frame_mbs_only_flag: true,
            mb_adaptive_frame_field_flag: false,
            direct_8x8_inference_flag: true,
            frame_cropping: None,
            vui_parameters_present_flag: false,
            vui: None,
        };
        // Level 1b → reorder cap = min(396 / 99, 16) = 4.
        let (reorder, buffering) = output_dpb_sizing(&sps);
        assert_eq!(reorder, 4);
        assert_eq!(buffering, 4);

        // Same SPS, but clear constraint_set3_flag → Level 1.1 →
        // reorder cap = min(900 / 99, 16) = 9.
        sps.constraint_set_flags = 0;
        let (reorder, buffering) = output_dpb_sizing(&sps);
        assert_eq!(reorder, 9);
        assert_eq!(buffering, 9);
    }

    // -- §7.4.1.2.4 first-VCL-of-primary-coded-picture detection -------
    //
    // These tests seed an `in_progress` PictureInProgress by hand and
    // then probe `is_first_vcl_of_new_picture` with different trailing
    // slice headers. The assembly code itself is exercised end-to-end
    // by `tests/integration_multislice_assembly.rs`; these tests cover
    // the boundary-condition matrix without needing a real bitstream.

    use crate::poc::PocResult;
    use crate::ref_list::PicStructure;
    use crate::slice_header::{RefPicListModification, SliceHeader as Hdr, SliceType as ST};

    /// Minimal SPS for the seed helpers — exact field values do not
    /// matter since the seeded in-progress picture is never actually
    /// reconstructed; these tests only exercise
    /// `is_first_vcl_of_new_picture` which consults the slice header.
    fn test_sps() -> crate::sps::Sps {
        crate::sps::Sps {
            profile_idc: 66,
            constraint_set_flags: 0,
            level_idc: 10,
            seq_parameter_set_id: 0,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: false,
            seq_scaling_matrix_present_flag: false,
            seq_scaling_lists: None,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 1,
            gaps_in_frame_num_value_allowed_flag: false,
            pic_width_in_mbs_minus1: 0,
            pic_height_in_map_units_minus1: 0,
            frame_mbs_only_flag: true,
            mb_adaptive_frame_field_flag: false,
            direct_8x8_inference_flag: false,
            frame_cropping: None,
            vui_parameters_present_flag: false,
            vui: None,
        }
    }

    fn test_pps() -> crate::pps::Pps {
        crate::pps::Pps {
            pic_parameter_set_id: 0,
            seq_parameter_set_id: 0,
            entropy_coding_mode_flag: false,
            bottom_field_pic_order_in_frame_present_flag: false,
            num_slice_groups_minus1: 0,
            slice_group_map: None,
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_pred_flag: false,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: 0,
            deblocking_filter_control_present_flag: false,
            constrained_intra_pred_flag: false,
            redundant_pic_cnt_present_flag: false,
            extension: None,
        }
    }

    /// Build a minimal SliceHeader for boundary-detection testing. All
    /// fields default to "non-IDR P frame at frame_num=0, POC lsb=0" —
    /// tests tweak the specific fields they want to compare.
    fn hdr_base() -> Hdr {
        Hdr {
            first_mb_in_slice: 0,
            slice_type_raw: 0,
            slice_type: ST::P,
            all_slices_same_type: false,
            pic_parameter_set_id: 0,
            colour_plane_id: 0,
            frame_num: 0,
            field_pic_flag: false,
            bottom_field_flag: false,
            idr_pic_id: 0,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0, 0],
            redundant_pic_cnt: 0,
            direct_spatial_mv_pred_flag: false,
            num_ref_idx_active_override_flag: false,
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            ref_pic_list_modification: RefPicListModification::default(),
            pred_weight_table: None,
            dec_ref_pic_marking: None,
            cabac_init_idc: 0,
            slice_qp_delta: 0,
            sp_for_switch_flag: false,
            slice_qs_delta: 0,
            disable_deblocking_filter_idc: 0,
            slice_alpha_c0_offset_div2: 0,
            slice_beta_offset_div2: 0,
            slice_group_change_cycle: 0,
        }
    }

    /// Seed a dummy PictureInProgress on a decoder so
    /// `is_first_vcl_of_new_picture` has something to compare against.
    fn seed_in_progress(dec: &mut H264CodecDecoder, nut: u8, nri: u8, header: Hdr) {
        let pic = Picture::new(16, 16, 1, 8, 8);
        let grid = MbGrid::new(1, 1);
        dec.in_progress = Some(PictureInProgress {
            pic,
            grid,
            first_nal_unit_type: nut,
            first_nal_ref_idc: nri,
            first_header: header,
            is_reference: nri != 0,
            is_idr: nut == 5,
            poc: PocResult {
                top_field_order_cnt: 0,
                bottom_field_order_cnt: 0,
                pic_order_cnt: 0,
            },
            structure: PicStructure::Frame,
            pts: None,
            time_base: TimeBase::new(1, 1),
            deblock_enabled: false,
            deblock_alpha_off: 0,
            deblock_beta_off: 0,
            mb_field_flags: Vec::new(),
            sps: test_sps(),
            pps: test_pps(),
            any_slice_succeeded: true,
            ft: None,
        });
    }

    /// §7.4.1.2.4 — no picture in progress ⇒ any slice starts a new
    /// primary coded picture.
    #[test]
    fn first_vcl_when_no_picture_in_progress() {
        let dec = H264CodecDecoder::new(CodecId::new("h264"));
        assert!(dec.is_first_vcl_of_new_picture(1, 2, &hdr_base()));
    }

    /// §7.4.1.2.4 — identical header + nal_unit_type + nal_ref_idc ⇒
    /// SAME primary coded picture (continuation slice).
    #[test]
    fn same_picture_when_all_conditions_match() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        // Same everything except first_mb_in_slice (which is NOT in
        // the §7.4.1.2.4 list of differing conditions).
        let mut h = hdr_base();
        h.first_mb_in_slice = 384;
        assert!(!dec.is_first_vcl_of_new_picture(1, 2, &h));
    }

    /// §7.4.1.2.4 — `frame_num` differs ⇒ new picture.
    #[test]
    fn different_frame_num_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        let mut h = hdr_base();
        h.frame_num = 1;
        assert!(dec.is_first_vcl_of_new_picture(1, 2, &h));
    }

    /// §7.4.1.2.4 — `pic_parameter_set_id` differs ⇒ new picture.
    #[test]
    fn different_pps_id_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        let mut h = hdr_base();
        h.pic_parameter_set_id = 3;
        assert!(dec.is_first_vcl_of_new_picture(1, 2, &h));
    }

    /// §7.4.1.2.4 — `field_pic_flag` differs ⇒ new picture.
    #[test]
    fn different_field_pic_flag_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        let mut h = hdr_base();
        h.field_pic_flag = true;
        assert!(dec.is_first_vcl_of_new_picture(1, 2, &h));
    }

    /// §7.4.1.2.4 — the two fields of a complementary pair share
    /// `frame_num` + `field_pic_flag` but differ in `bottom_field_flag`,
    /// so the bottom field opens a new primary coded picture (forcing
    /// the top field to finalize first). With matching `pic_order_cnt_lsb`
    /// only the `bottom_field_flag` condition distinguishes them.
    #[test]
    fn different_bottom_field_flag_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let mut top = hdr_base();
        top.field_pic_flag = true;
        top.bottom_field_flag = false;
        seed_in_progress(&mut dec, 1, 2, top);
        let mut bottom = hdr_base();
        bottom.field_pic_flag = true;
        bottom.bottom_field_flag = true;
        assert!(dec.is_first_vcl_of_new_picture(1, 2, &bottom));
    }

    /// §7.4.1.2.4 — `bottom_field_flag` is ignored for frame pictures
    /// (`field_pic_flag == 0`): a stale `bottom_field_flag` difference on
    /// two frame slices must NOT be read as a picture boundary.
    #[test]
    fn bottom_field_flag_ignored_for_frame_pictures() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let mut a = hdr_base();
        a.field_pic_flag = false;
        a.bottom_field_flag = false;
        seed_in_progress(&mut dec, 1, 2, a);
        let mut b = hdr_base();
        b.field_pic_flag = false;
        b.bottom_field_flag = true; // ignored when field_pic_flag == 0
        assert!(!dec.is_first_vcl_of_new_picture(1, 2, &b));
    }

    /// §7.4.1.2.4 — nal_ref_idc zero-ness differs (prev ref, new
    /// non-ref) ⇒ new picture.
    #[test]
    fn different_nal_ref_idc_zero_ness_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        // Old nal_ref_idc = 2 (non-zero), new = 0.
        assert!(dec.is_first_vcl_of_new_picture(1, 0, &hdr_base()));
    }

    /// §7.4.1.2.4 — both nal_ref_idc non-zero but different value
    /// (e.g. 1 vs 2) is NOT a new picture — only the *zero-ness*
    /// matters.
    #[test]
    fn same_nal_ref_idc_nonzero_is_same_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        assert!(!dec.is_first_vcl_of_new_picture(1, 1, &hdr_base()));
    }

    /// §7.4.1.2.4 — `pic_order_cnt_lsb` differs ⇒ new picture.
    #[test]
    fn different_poc_lsb_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        let mut h = hdr_base();
        h.pic_order_cnt_lsb = 4;
        assert!(dec.is_first_vcl_of_new_picture(1, 2, &h));
    }

    /// §7.4.1.2.4 — `delta_pic_order_cnt_bottom` differs ⇒ new picture.
    #[test]
    fn different_delta_poc_bottom_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        let mut h = hdr_base();
        h.delta_pic_order_cnt_bottom = 1;
        assert!(dec.is_first_vcl_of_new_picture(1, 2, &h));
    }

    /// §7.4.1.2.4 — `delta_pic_order_cnt[0]` differs ⇒ new picture.
    #[test]
    fn different_delta_poc_0_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        let mut h = hdr_base();
        h.delta_pic_order_cnt[0] = 2;
        assert!(dec.is_first_vcl_of_new_picture(1, 2, &h));
    }

    /// §7.4.1.2.4 — `delta_pic_order_cnt[1]` differs ⇒ new picture.
    #[test]
    fn different_delta_poc_1_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        let mut h = hdr_base();
        h.delta_pic_order_cnt[1] = 3;
        assert!(dec.is_first_vcl_of_new_picture(1, 2, &h));
    }

    /// §7.4.1.2.4 — IdrPicFlag differs (one IDR, other not) ⇒ new.
    #[test]
    fn different_idr_flag_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        seed_in_progress(&mut dec, 1, 2, hdr_base());
        // IDR is nal_unit_type == 5. The new slice type 5 differs from
        // prev type 1.
        let mut h = hdr_base();
        h.slice_type_raw = 2;
        h.slice_type = ST::I;
        assert!(dec.is_first_vcl_of_new_picture(5, 2, &h));
    }

    /// §7.4.1.2.4 — both IDR but `idr_pic_id` differs ⇒ new.
    #[test]
    fn different_idr_pic_id_is_new_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let mut prev = hdr_base();
        prev.idr_pic_id = 0;
        prev.slice_type_raw = 2;
        prev.slice_type = ST::I;
        seed_in_progress(&mut dec, 5, 3, prev);
        let mut h = hdr_base();
        h.idr_pic_id = 1;
        h.slice_type_raw = 2;
        h.slice_type = ST::I;
        assert!(dec.is_first_vcl_of_new_picture(5, 3, &h));
    }

    /// §7.4.1.2.4 — both IDR with SAME idr_pic_id and all other fields
    /// match ⇒ SAME picture.
    #[test]
    fn same_idr_pic_id_is_same_picture() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let mut prev = hdr_base();
        prev.idr_pic_id = 7;
        prev.slice_type_raw = 2;
        prev.slice_type = ST::I;
        seed_in_progress(&mut dec, 5, 3, prev.clone());
        // Continuation slice in a multi-slice IDR picture.
        let mut h = prev;
        h.first_mb_in_slice = 384;
        assert!(!dec.is_first_vcl_of_new_picture(5, 3, &h));
    }

    // ====== ISO/IEC 14496-15 §5.2.4.1.1 — avcC parser tests =========

    /// Minimal Baseline avcC: configurationVersion=1, profile_idc=66,
    /// profile_compat=0, level_idc=30, lengthSizeMinusOne=3 (=> 4-byte
    /// prefix), 0 SPS, 0 PPS. No High-profile extension. Smallest
    /// legal record that `consume_extradata` should accept.
    fn baseline_avcc_zero_sps_zero_pps(length_size_minus_one: u8) -> Vec<u8> {
        vec![
            0x01,                               // configurationVersion
            66,                                 // AVCProfileIndication = Baseline
            0x00,                               // profile_compatibility
            30,                                 // AVCLevelIndication = 3.0
            0xfc | (length_size_minus_one & 3), // reserved (6 bits = 111111) | lengthSizeMinusOne
            0xe0, // reserved (3 bits = 111) | numOfSequenceParameterSets = 0
            0x00, // numOfPictureParameterSets = 0
        ]
    }

    /// §5.2.4.1.1 — `consume_extradata` accepts the minimal 7-byte
    /// header and stores `length_size = 4` for `lengthSizeMinusOne = 3`.
    #[test]
    fn avcc_minimal_baseline_record_accepted() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let extra = baseline_avcc_zero_sps_zero_pps(3);
        dec.consume_extradata(&extra).expect("minimal avcC ok");
        assert_eq!(dec.length_size, Some(4));
        assert_eq!(dec.avcc_profile_idc(), Some(66));
        assert_eq!(dec.avcc_level_idc(), Some(30));
        // Baseline doesn't have the High-profile extension.
        assert_eq!(dec.avcc_chroma_format(), None);
        assert_eq!(dec.avcc_bit_depth_luma(), None);
        assert_eq!(dec.avcc_bit_depth_chroma(), None);
    }

    /// §5.2.4.1.1 — `lengthSizeMinusOne = 0` (1-byte prefix) is
    /// legal and yields `length_size = 1`.
    #[test]
    fn avcc_length_size_minus_one_0_means_1_byte_prefix() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        dec.consume_extradata(&baseline_avcc_zero_sps_zero_pps(0))
            .expect("lengthSize = 1 ok");
        assert_eq!(dec.length_size, Some(1));
    }

    /// §5.2.4.1.1 — `lengthSizeMinusOne = 1` (2-byte prefix) is
    /// legal and yields `length_size = 2`.
    #[test]
    fn avcc_length_size_minus_one_1_means_2_byte_prefix() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        dec.consume_extradata(&baseline_avcc_zero_sps_zero_pps(1))
            .expect("lengthSize = 2 ok");
        assert_eq!(dec.length_size, Some(2));
    }

    /// §5.2.4.1.1 — `lengthSizeMinusOne = 2` is forbidden by the spec
    /// (3-byte length prefix is not a legal AVCC framing). Verify the
    /// parser rejects up front rather than silently building an
    /// illegal splitter.
    #[test]
    fn avcc_length_size_minus_one_2_is_rejected() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let err = dec
            .consume_extradata(&baseline_avcc_zero_sps_zero_pps(2))
            .expect_err("lengthSize == 3 must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("lengthSizeMinusOne"),
            "error message should name the forbidden field: {msg}"
        );
        // Even though we rejected, `length_size` must NOT be populated
        // with the illegal value — the decoder stays in Annex B mode.
        assert_eq!(dec.length_size, None);
    }

    /// §5.2.4.1.1 — configurationVersion ≠ 1 is rejected.
    #[test]
    fn avcc_wrong_version_is_rejected() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let mut extra = baseline_avcc_zero_sps_zero_pps(3);
        extra[0] = 2;
        let err = dec
            .consume_extradata(&extra)
            .expect_err("version 2 must be rejected");
        assert!(format!("{err}").contains("configurationVersion"));
    }

    /// §5.2.4.1.1 — 6-byte header is short of the 7-byte minimum.
    #[test]
    fn avcc_short_header_is_rejected() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let err = dec
            .consume_extradata(&[0x01, 0x42, 0x00, 0x1e, 0xff, 0xe0])
            .expect_err("6-byte avcC must be rejected");
        assert!(format!("{err}").contains("shorter than avcC header"));
    }

    /// §5.2.4.1.1 — High-profile (profile_idc=100) extension: the
    /// chroma_format / bit_depth_*_minus8 / numOfSequenceParameterSetExt
    /// trailer is parsed and surfaced through the accessor methods.
    #[test]
    fn avcc_high_profile_extension_parsed() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let extra = vec![
            0x01, // configurationVersion
            100,  // AVCProfileIndication = High
            0x00, // profile_compatibility
            30,   // AVCLevelIndication
            0xff, // reserved | lengthSizeMinusOne = 3
            0xe0, // reserved | numOfSequenceParameterSets = 0
            0x00, // numOfPictureParameterSets = 0
            // §5.2.4.1.1 extension begins here:
            0xfc | 0x01, // reserved | chroma_format = 1 (4:2:0)
            0xf8 | 0x02, // reserved | bit_depth_luma_minus8 = 2 (10-bit)
            0xf8 | 0x02, // reserved | bit_depth_chroma_minus8 = 2 (10-bit)
            0x00,        // numOfSequenceParameterSetExt = 0
        ];
        dec.consume_extradata(&extra).expect("High avcC ext ok");
        assert_eq!(dec.avcc_profile_idc(), Some(100));
        assert_eq!(dec.avcc_chroma_format(), Some(1));
        assert_eq!(dec.avcc_bit_depth_luma(), Some(10));
        assert_eq!(dec.avcc_bit_depth_chroma(), Some(10));
    }

    /// §5.2.4.1.1 — the High-profile extension trailer is sometimes
    /// elided by real-world muxers even on profile_idc=100. Accept
    /// the truncated record (length_size still picked up) rather
    /// than hard-fail; the accessors remain `None`.
    #[test]
    fn avcc_high_profile_missing_extension_tolerated() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let mut extra = baseline_avcc_zero_sps_zero_pps(3);
        extra[1] = 100; // promote to High
        dec.consume_extradata(&extra)
            .expect("missing High ext tolerated");
        assert_eq!(dec.avcc_profile_idc(), Some(100));
        assert_eq!(dec.length_size, Some(4));
        // No High extension bytes → no surfaced extension fields.
        assert_eq!(dec.avcc_chroma_format(), None);
        assert_eq!(dec.avcc_bit_depth_luma(), None);
        assert_eq!(dec.avcc_bit_depth_chroma(), None);
    }

    /// §5.2.4.1.1 — profile_idc=244 (High 4:4:4 Predictive) extends
    /// the §5.2.4.1.1 enumeration. Accept the chroma_format / bit depth
    /// trailer for it too.
    #[test]
    fn avcc_high_444_profile_extension_parsed() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let extra = vec![
            0x01,
            244,
            0x00,
            30,          // header
            0xff,        // lengthSizeMinusOne = 3
            0xe0,        // 0 SPS
            0x00,        // 0 PPS
            0xfc | 0x03, // chroma_format = 3 (4:4:4)
            0xf8 | 0x04, // bit_depth_luma_minus8 = 4 (12-bit)
            0xf8 | 0x04, // bit_depth_chroma_minus8 = 4
            0x00,        // 0 SPS-Ext
        ];
        dec.consume_extradata(&extra).expect("4:4:4 avcC ok");
        assert_eq!(dec.avcc_chroma_format(), Some(3));
        assert_eq!(dec.avcc_bit_depth_luma(), Some(12));
        assert_eq!(dec.avcc_bit_depth_chroma(), Some(12));
    }

    /// §5.2.4.1.1 + §7.4.2.1.1 — `bit_depth_*_minus8` is capped at 6
    /// (i.e. 14-bit pixel samples) by the spec; reject values 7 even
    /// though the 3-bit field can carry it.
    #[test]
    fn avcc_bit_depth_minus8_overflow_is_rejected() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let extra = vec![
            0x01,
            100,
            0x00,
            30,
            0xff,
            0xe0,
            0x00,
            0xfc | 0x01, // chroma_format = 1
            0xf8 | 0x07, // bit_depth_luma_minus8 = 7  ← invalid
            0xf8,        // bit_depth_chroma_minus8 = 0
            0x00,        // 0 SPS-Ext
        ];
        let err = dec
            .consume_extradata(&extra)
            .expect_err("bit_depth = 7 must be rejected");
        assert!(format!("{err}").contains("bit_depth_luma_minus8"));
    }

    /// §5.2.4.1.1 — SPS body length exceeding the record bound is
    /// rejected (no panic, surfaced as `Error::Invalid`).
    #[test]
    fn avcc_truncated_sps_body_is_rejected() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let extra = vec![
            0x01, 66, 0x00, 30, 0xff, 0xe1, // 1 SPS announced
            0x00, 0x10, // SPS length = 16 …
            0xde, // … but only 1 byte present.
        ];
        let err = dec.consume_extradata(&extra).expect_err("truncated SPS");
        assert!(format!("{err}").contains("avcC truncated at SPS body"));
    }

    /// §5.2.4.1.1 — the PPS count byte is mandatory; a record that
    /// runs out of bytes after the SPS list is rejected.
    #[test]
    fn avcc_truncated_at_pps_count_is_rejected() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        let extra = vec![0x01, 66, 0x00, 30, 0xff, 0xe0];
        let err = dec
            .consume_extradata(&extra)
            .expect_err("missing PPS count");
        assert!(format!("{err}").contains("avcC"));
    }

    // ---- §C.4.4 PAFF field pairing + interleave ---------------------

    /// Build a small half-height field [`Picture`] whose every luma
    /// sample equals `fill` and chroma samples equal `cfill`, with the
    /// given POC + frame_num stamped on.
    fn field_pic(w: u32, field_h: u32, fill: i32, cfill: i32, poc: i32, frame_num: u32) -> Picture {
        let mut p = Picture::new(w, field_h, 1, 8, 8);
        p.luma.fill(fill);
        p.cb.fill(cfill);
        p.cr.fill(cfill);
        p.pic_order_cnt = poc;
        p.frame_num = frame_num;
        p
    }

    #[test]
    fn interleave_fields_places_top_on_even_bottom_on_odd_rows() {
        // 16-wide, 2-MB-tall field → 32 field rows each, 64 frame rows.
        let w = 16u32;
        let field_h = 4u32; // small enough to enumerate
        let top = field_pic(w, field_h, 10, 110, 4, 7);
        let bottom = field_pic(w, field_h, 20, 120, 6, 7);
        let frame = interleave_fields(&top, &bottom);

        assert_eq!(frame.width_in_samples, w);
        assert_eq!(frame.height_in_samples, field_h * 2);
        // Even luma rows come from the top field (10), odd from the
        // bottom field (20).
        let wl = w as usize;
        for r in 0..(field_h * 2) as usize {
            let expect = if r % 2 == 0 { 10 } else { 20 };
            for c in 0..wl {
                assert_eq!(frame.luma.get(r * wl + c), expect, "luma row {r}");
            }
        }
        // Chroma: 4:2:0 → half-width, half field height; interleave on
        // the chroma plane height too.
        let cw = frame.chroma_width() as usize;
        let cfh = top.chroma_height() as usize;
        for r in 0..(cfh * 2) {
            let expect = if r % 2 == 0 { 110 } else { 120 };
            for c in 0..cw {
                assert_eq!(frame.cb.get(r * cw + c), expect, "cb row {r}");
                assert_eq!(frame.cr.get(r * cw + c), expect, "cr row {r}");
            }
        }
        // §8.2.1 eq. 8-1 — frame POC = min(top, bottom) field POC.
        assert_eq!(frame.pic_order_cnt, 4);
        assert_eq!(frame.frame_num, 7);
    }

    #[test]
    fn complementary_field_pair_outputs_single_full_height_frame() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        // Top field then bottom field of the same frame_num.
        let top = field_pic(16, 4, 30, 128, 8, 3);
        dec.handle_field_output(
            top,
            false,
            3,
            8,
            Some(99),
            FrameCropMargins::default(),
            ShapeTraits::default(),
        );
        // The first field alone produces no output (held pending).
        assert!(dec.ready.is_empty());
        assert!(dec.pending_field.is_some());

        let bottom = field_pic(16, 4, 40, 128, 10, 3);
        dec.handle_field_output(
            bottom,
            true,
            3,
            10,
            None,
            FrameCropMargins::default(),
            ShapeTraits::default(),
        );
        // Pair completed → pending cleared, one frame queued (possibly
        // still inside the output DPB until bumped). Force a drain.
        assert!(dec.pending_field.is_none());
        dec.eof = true;
        let f = dec.receive_frame().expect("paired frame must drain");
        let vf = match f {
            Frame::Video(v) => v,
            other => panic!("expected video, got {other:?}"),
        };
        // Full-height (8 rows) 16-wide luma; pts inherited from the
        // first (top) field.
        assert_eq!(vf.pts, Some(99));
        assert_eq!(vf.planes[0].stride, 16);
        assert_eq!(vf.planes[0].data.len(), 16 * 8);
        // Even rows = top field (30), odd rows = bottom (40).
        for r in 0..8 {
            let expect = if r % 2 == 0 { 30u8 } else { 40u8 };
            for c in 0..16 {
                assert_eq!(vf.planes[0].data[r * 16 + c], expect);
            }
        }
    }

    #[test]
    fn non_complementary_second_field_flushes_orphan() {
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        // Two consecutive TOP fields (same parity) → not a pair. The
        // first must be emitted on its own, the second held pending.
        let top1 = field_pic(16, 4, 30, 128, 8, 3);
        dec.handle_field_output(
            top1,
            false,
            3,
            8,
            None,
            FrameCropMargins::default(),
            ShapeTraits::default(),
        );
        let top2 = field_pic(16, 4, 50, 128, 12, 4);
        dec.handle_field_output(
            top2,
            false,
            4,
            12,
            None,
            FrameCropMargins::default(),
            ShapeTraits::default(),
        );
        // First top field orphaned → one half-height frame queued; the
        // second top field is now pending.
        assert!(dec.pending_field.is_some());
        dec.eof = true;
        let f = dec.receive_frame().expect("orphan field drains");
        let vf = match f {
            Frame::Video(v) => v,
            other => panic!("expected video, got {other:?}"),
        };
        // Half-height (4 rows) — an unpaired field is emitted as-is.
        assert_eq!(vf.planes[0].data.len(), 16 * 4);
        assert_eq!(vf.planes[0].data[0], 30);
    }

    /// §7.4.2.1.1 — the output frame is the cropping rectangle of the
    /// decoded picture, on every plane (4:2:0: chroma margins are half
    /// the luma margins).
    #[test]
    fn output_frame_is_the_cropping_rectangle() {
        let mut pic = Picture::new(32, 32, 1, 8, 8);
        pic.luma.fill_with(|i| ((i % 32) + 4 * (i / 32)) as i32);
        pic.cb.fill_with(|i| ((i % 16) + 16 * (i / 16)) as i32);
        pic.cr
            .fill_with(|i| 255 - ((i % 16) + 16 * (i / 16)) as i32);
        let crop = FrameCropMargins {
            left: 2,
            right: 4,
            top: 2,
            bottom: 6,
        };
        let vf = picture_to_video_frame(&pic, Some(1), crop);
        assert_eq!(vf.planes.len(), 3);
        let (w, h) = (26usize, 24usize);
        assert_eq!(vf.planes[0].stride, w);
        assert_eq!(vf.planes[0].data.len(), w * h);
        for y in 0..h {
            for x in 0..w {
                let want = ((x + 2) + 4 * (y + 2)) as u8;
                assert_eq!(vf.planes[0].data[y * w + x], want, "luma ({x},{y})");
            }
        }
        let (cw, ch) = (13usize, 12usize);
        for (plane, flip) in [(1usize, false), (2, true)] {
            assert_eq!(vf.planes[plane].stride, cw);
            assert_eq!(vf.planes[plane].data.len(), cw * ch);
            for y in 0..ch {
                for x in 0..cw {
                    let v = (x + 1) + 16 * (y + 1);
                    let want = if flip { 255 - v } else { v } as u8;
                    assert_eq!(vf.planes[plane].data[y * cw + x], want, "plane {plane}");
                }
            }
        }
    }

    /// A 10-bit picture keeps its two-byte samples inside the window.
    #[test]
    fn cropping_keeps_wide_samples_little_endian() {
        let mut pic = Picture::new(16, 16, 0, 10, 10);
        pic.luma.fill_with(|i| (i as i32) * 4);
        let crop = FrameCropMargins {
            left: 0,
            right: 6,
            top: 0,
            bottom: 2,
        };
        let vf = picture_to_video_frame(&pic, None, crop);
        assert_eq!(vf.planes.len(), 1);
        assert_eq!(vf.planes[0].stride, 20);
        assert_eq!(vf.planes[0].data.len(), 20 * 14);
        let row1 = &vf.planes[0].data[20..22];
        assert_eq!(u16::from_le_bytes([row1[0], row1[1]]), 16 * 4);
    }

    /// A field pair is cropped with the frame margins; a lone field
    /// with half the vertical margins.
    #[test]
    fn field_output_applies_frame_and_field_cropping() {
        let crop = FrameCropMargins {
            left: 0,
            right: 2,
            top: 0,
            bottom: 4,
        };
        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        dec.handle_field_output(
            field_pic(16, 4, 30, 128, 8, 3),
            false,
            3,
            8,
            None,
            crop,
            ShapeTraits::default(),
        );
        dec.handle_field_output(
            field_pic(16, 4, 40, 128, 10, 3),
            true,
            3,
            10,
            None,
            crop,
            ShapeTraits::default(),
        );
        // An orphan top field (next frame_num), flushed at EOF.
        dec.handle_field_output(
            field_pic(16, 4, 50, 128, 12, 4),
            false,
            4,
            12,
            None,
            crop,
            ShapeTraits::default(),
        );
        dec.flush_pending_field();
        dec.eof = true;
        let mut sizes = Vec::new();
        let mut events = Vec::new();
        while let Ok(f) = dec.receive_frame() {
            match f {
                Frame::Video(vf) => {
                    sizes.push((
                        vf.planes[0].stride,
                        vf.planes[0].data.len() / vf.planes[0].stride,
                    ));
                    assert_eq!(vf.planes[1].stride, 7);
                }
                Frame::StreamParams(p) => {
                    events.push((p.width, p.height, sizes.len()));
                    let now = dec.output_params().expect("answer");
                    assert_eq!(
                        (p.width, p.height, p.pixel_format),
                        (now.width, now.height, now.pixel_format)
                    );
                }
                _ => panic!("unexpected frame kind"),
            }
        }
        // Pair: 8 rows − 4; lone field: 4 rows − 2 — a new output
        // shape, announced in band right before the lone field.
        assert_eq!(sizes, vec![(14, 4), (14, 2)]);
        assert_eq!(events, vec![(Some(14), Some(2), 1)]);
        assert_eq!(dec.output_params_generation(), 1);
    }

    /// Round 430 (2026-07-25 scheduled-fuzz OOM triage) — §8.2.5.2
    /// frame_num gap fill must stay memory-bounded. A hostile stream
    /// can declare `gaps_in_frame_num_value_allowed_flag = 1` with
    /// MaxFrameNum = 2^16 and jump `frame_num` by tens of thousands;
    /// the gap loop used to allocate a full placeholder picture per
    /// missing frame_num (and the store never released ANY picture),
    /// which is an unbounded allocation driven by a few input bytes.
    /// Post-fix: only the gap entries that survive the §8.2.5.3
    /// sliding window carry sample buffers, and the store holds
    /// exactly the DPB's pictures.
    #[test]
    fn frame_num_gap_fill_is_memory_bounded() {
        use crate::sps::Sps;

        let sps = Sps {
            profile_idc: 66,
            constraint_set_flags: 0,
            level_idc: 30,
            seq_parameter_set_id: 0,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: false,
            seq_scaling_matrix_present_flag: false,
            seq_scaling_lists: None,
            log2_max_frame_num_minus4: 12, // MaxFrameNum = 65536
            pic_order_cnt_type: 2,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 3,
            gaps_in_frame_num_value_allowed_flag: true,
            pic_width_in_mbs_minus1: 3, // 64x64 — sample buffers exist but stay small
            pic_height_in_map_units_minus1: 3,
            frame_mbs_only_flag: true,
            mb_adaptive_frame_field_flag: false,
            direct_8x8_inference_flag: true,
            frame_cropping: None,
            vui_parameters_present_flag: false,
            vui: None,
        };

        let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
        dec.prev_ref_frame_num = Some(0);
        dec.fill_frame_num_gap(&sps, 40_000, false)
            .expect("gap fill must succeed");

        // §8.2.5.3 sliding window: only the newest
        // `max_num_ref_frames` synthetic references survive.
        assert_eq!(dec.dpb_entries.len(), 3);
        let frame_nums: Vec<u32> = dec.dpb_entries.iter().map(|e| e.frame_num).collect();
        assert_eq!(frame_nums, vec![39_997, 39_998, 39_999]);

        // The store holds sample buffers for exactly the surviving
        // entries — not one per skipped frame_num.
        assert_eq!(dec.ref_picture_count(), 3);
        for e in &dec.dpb_entries {
            let pic = dec.ref_store.get_by_key(e.dpb_key).expect("stored");
            assert!(pic.non_existing, "gap placeholders are non-existing");
        }

        // §8.2.5.2 stepped the POC state across every gap frame.
        assert_eq!(dec.poc_state.prev_frame_num, 39_999);
        assert_eq!(dec.prev_ref_frame_num, Some(39_999));

        // A second, small gap right after must keep the bound.
        dec.fill_frame_num_gap(&sps, 40_010, false)
            .expect("second gap");
        assert_eq!(dec.dpb_entries.len(), 3);
        assert_eq!(dec.ref_picture_count(), 3);
    }
}
