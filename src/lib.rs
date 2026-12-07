//! Pure-Rust **H.264 / AVC** (ITU-T Rec. H.264 | ISO/IEC 14496-10)
//! decoder and encoder for [`oxideav`](https://github.com/OxideAV/oxideav-workspace).
//!
//! * [`encoder`] encodes pictures to an Annex B stream: per-picture
//!   [`encoder::Encoder`], GOP-level [`encoder::session`], high bit depth
//!   [`encoder::deep`], [`encoder::rate_control`].
//! * [`avcc`] handles `avcC` records and length-prefixed framing, and
//!   [`sei`] parses SEI payloads.
//! * With the `registry` feature (default): `register` /
//!   `register_codecs` install the decoder, encoder and elementary-stream
//!   demuxer into an oxideav registry under id [`CODEC_ID_STR`];
//!   `h264_decoder::H264CodecDecoder` and `h264_encoder::H264CodecEncoder`
//!   are the registry codecs and `es_demux` reads raw Annex B files.
//!
//! # Features
//!
//! * `registry` (default) — the `oxideav-core` integration listed above.
//!   Disable it (`default-features = false`) to use the standalone
//!   encoder, `avcc` and `sei` APIs without depending on `oxideav-core`.
//! * `nightly` — `std::simd` code paths; needs a nightly toolchain.
//!
//! The implementation follows the ITU-T Rec. H.264 specification
//! (2024-08 edition) only; no external codec source is consulted.
//!
//! # Stability
//!
//! The stable API is what this documentation shows. Modules and items
//! marked `#[doc(hidden)]` (the bitstream parsers, reconstruction,
//! deblocking, …) are exposed for this crate's own tests, benches and
//! fuzz targets and may change in any release.
//!
//! Expected to grow without a breaking change:
//!
//! * Fields on the `#[non_exhaustive]` structs: configuration
//!   ([`encoder::EncoderConfig`], [`encoder::session::SessionConfig`],
//!   …), encoder outputs, the [`sei`] payloads, and the borrowed inputs
//!   [`encoder::YuvFrame`] / [`encoder::EncodedFrameRef`]. Build those
//!   with their constructors (`new`, `with_*`), not struct literals.
//! * Variants on every error enum and every `#[non_exhaustive]` enum.
//!
//! Deliberately closed: [`sei::MvcViewRefCounts`] mirrors the four
//! fixed per-view counts of the MVC subset SPS and stays a plain struct
//! literal. The fixed-layout scalar SEI syntax structures and
//! [`encoder::FrameRefPartitionMv`] are `Copy`. Every public type is
//! `Send + Sync + Unpin + UnwindSafe + RefUnwindSafe`; `tests/api.rs`
//! pins these promises.
//!
//! Public dependency (with `registry`): `oxideav_core` (registry, codec
//! traits, `Packet` / `Frame`, options). It is re-exported as
//! `oxideav_h264::oxideav_core` so callers can name the exact version
//! this crate uses.

// Without `registry` the decoder front-end (`h264_decoder`) is compiled
// out, which leaves its frame-threading plumbing in `frame_thread` /
// `reconstruct` unused. Suppress crate-wide rather than gating each
// helper individually (same approach as oxideav-png).
#![cfg_attr(not(feature = "registry"), allow(dead_code))]

pub(crate) mod bitstream;
pub(crate) mod cabac;
pub(crate) mod cabac_ctx;
pub(crate) mod cavlc;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod deblock;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod decoder;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod dpb_output;
#[doc(hidden)] // internal — frame-threading plumbing
pub mod frame_thread;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod inter_pred;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod intra_pred;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod macroblock_layer;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod mb_address;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod mb_grid;
pub(crate) mod mc;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod mv_deriv;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod nal;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod non_vcl;
#[cfg(feature = "registry")]
pub(crate) mod out_shape;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod picture;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod poc;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod pps;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod reconstruct;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod ref_list;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod ref_store;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod sample_plane;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod scaling_list;
pub mod sei;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod simd;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod slice_data;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod slice_header;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod sp_transform;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod sps;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod sps_extension;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod subset_sps;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod transform;
#[doc(hidden)] // internal — exposed for tests/fuzz; not part of the stable API
pub mod vui;

pub mod avcc;

#[cfg(feature = "registry")]
pub mod h264_decoder;

#[cfg(feature = "registry")]
pub mod h264_encoder;

pub mod encoder;

#[cfg(feature = "registry")]
pub mod es_demux;

#[cfg(feature = "registry")]
use oxideav_core::{CodecCapabilities, CodecId, CodecTag};
#[cfg(feature = "registry")]
use oxideav_core::{CodecInfo, CodecRegistry, RuntimeContext};

#[cfg(feature = "registry")]
pub use oxideav_core;

/// Codec id constant — matches the historical `"h264"` id used by
/// containers (MKV `V_MPEG4/ISO/AVC`, MP4 `avc1`, AVI `H264`/`X264`).
pub const CODEC_ID_STR: &str = "h264";

/// Register the H.264 decoder with a codec registry.
///
/// Claims the historical FourCCs used by MKV (`V_MPEG4/ISO/AVC` maps
/// to `AVC1`), MP4 (`avc1`, `avc3`), and AVI (`H264`, `X264`, `h264`).
#[cfg(feature = "registry")]
pub fn register_codecs(reg: &mut CodecRegistry) {
    let caps = CodecCapabilities::video("h264_sw")
        .with_lossy(true)
        // Round-475 — `lossless=true` (High 4:4:4 Predictive transform
        // bypass) on the High-family encoder path.
        .with_lossless(true)
        .with_intra_only(false)
        .with_max_size(8192, 8192)
        // Round-475 — the encoder input layouts (8 / 10 / 12-bit 4:2:0 /
        // 4:2:2 / 4:4:4 and grey); the gateway ladder reads this list.
        .with_pixel_formats(h264_encoder::accepted_pixel_formats().to_vec());
    reg.register(
        CodecInfo::new(CodecId::new(CODEC_ID_STR))
            .capabilities(caps)
            .decoder(h264_decoder::make_decoder)
            .encoder(h264_encoder::make_encoder)
            .encoder_options::<h264_encoder::H264EncoderOptions>()
            .tags([
                CodecTag::fourcc(b"H264"),
                CodecTag::fourcc(b"h264"),
                CodecTag::fourcc(b"AVC1"),
                CodecTag::fourcc(b"avc1"),
                CodecTag::fourcc(b"avc3"),
                CodecTag::fourcc(b"X264"),
                CodecTag::fourcc(b"x264"),
            ]),
    );
}

/// Unified registration entry point: install the H.264 codec factories
/// into the codec sub-registry of a [`RuntimeContext`], plus the raw
/// Annex-B byte-stream demuxer ([`es_demux`], `.h264` / `.264`).
///
/// This is the preferred entry point for new code — it matches the
/// convention every sibling crate now follows. Direct callers that need
/// only the codec sub-registry can keep using [`register_codecs`].
///
/// Also wired into [`oxideav_meta::register_all`] via the
/// [`oxideav_core::register!`] macro below.
#[cfg(feature = "registry")]
pub fn register(ctx: &mut RuntimeContext) {
    register_codecs(&mut ctx.codecs);
    es_demux::register(&mut ctx.containers);
}

#[cfg(feature = "registry")]
oxideav_core::register!("h264", register);

#[cfg(all(test, feature = "registry"))]
mod tests {
    use super::*;
    use oxideav_core::{CodecId, CodecParameters, RuntimeContext};

    #[test]
    fn register_via_runtime_context_installs_codec_factory() {
        let mut ctx = RuntimeContext::new();
        register(&mut ctx);
        let params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
        let dec = ctx
            .codecs
            .first_decoder(&params)
            .expect("h264 decoder factory");
        assert_eq!(dec.codec_id().as_str(), CODEC_ID_STR);
    }
}
