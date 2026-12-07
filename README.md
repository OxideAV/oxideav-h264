# oxideav-h264

[![CI](https://github.com/OxideAV/oxideav-h264/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-h264/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-h264.svg)](https://crates.io/crates/oxideav-h264) [![docs.rs](https://docs.rs/oxideav-h264/badge.svg)](https://docs.rs/oxideav-h264) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust **H.264 / AVC** (ITU-T Rec. H.264 | ISO/IEC 14496-10) decoder
and encoder for the [`oxideav`](https://github.com/OxideAV/oxideav-workspace)
framework.

- **Decoder**: every profile from Baseline to High 4:4:4 Predictive,
  plus Extended. Frame, PAFF and MBAFF pictures. 8 to 14 bit. 4:0:0,
  4:2:0, 4:2:2 and 4:4:4. Frame-level multithreading.
- **Encoder**: CAVLC and CABAC. I / P / B pictures. Rate control (CQP,
  CBR, capped VBR, constant quality). 8 to 14 bit, lossless, and every
  chroma format. Interlaced coding.
- No `unsafe` code and no C dependencies.

## Clean-room policy

The ITU-T Rec. H.264 specification (2024-08 edition) is the **single
authoritative source**. No external codec source is consulted, and code
comments cite the clause they implement. Conformance is checked by
behaviour, never by reading other code. Decoded output is compared
byte-for-byte against an independent reference decoder run separately.
Encoder output must decode identically in this crate's decoder and in
that reference decoder.

The spec can't be redistributed (ITU-T copyright). It is freely
downloadable from <https://www.itu.int/rec/T-REC-H.264> (pick the
2024-08 edition). Internal contributors can find it in the private
OxideAV/docs repo at `video/h264/T-REC-H.264-202408-I.pdf`.

## Conformance

- **Fixture corpus** (`tests/docs_corpus.rs`): 36 fixtures decode
  byte-exact over their full frame counts. They span Baseline to High
  4:4:4, 8 and 10 bit, 4:2:0 / 4:2:2 / 4:4:4, CAVLC and CABAC, and I/P/B
  with spatial and temporal direct. They also cover weighted
  prediction, multiple references, multiple slices, scaling matrices,
  the 8x8 transform, MBAFF frame- and field-coded pairs, PAFF fields,
  lossless transform bypass, and Annex B + `avcC` framing.
- **JVT conformance bitstreams**: `camp_mot_picaff0_full`,
  `CAPA1_TOSHIBA_B`, `CVPA1_TOSHIBA_B` and `CAPAMA3_Sand_F` (PAFF +
  MBAFF) decode byte-exact.
- **Real-world streams**: interlaced 1080i MBAFF broadcast streams and
  1080p libx264 clips decode MD5-identical to the reference decoder.
- **Fuzzing**: cargo-fuzz targets (`fuzz/`) cover panic-free decoding,
  an oracle diff against libavcodec, SEI parsing, and encoder
  round-trips.

## Decoder

| Area | Status |
| ---- | ------ |
| NAL units, Annex B + `avcC` (incl. High-family extension) | done; SVC / MVC / 3D-AVC extension headers parsed |
| SPS, PPS, VUI / HRD, scaling lists, SPS extension | done |
| Subset SPS (SVC / MVC / MVCD) | parsed; Annex F / G / H reconstruction not implemented |
| Slice header, RPLM, weighted-prediction tables, ref pic marking | done |
| Intra prediction 4x4 / 8x8 / 16x16 / chroma | done |
| Inter prediction (MV derivation, spatial + temporal direct, fractional interpolation, default / explicit / implicit weights) | done at every chroma format |
| Transform, scaling matrices, lossless transform bypass | done |
| Deblocking | done, frame / field / MBAFF |
| CAVLC, CABAC | done |
| Interlaced: PAFF field pictures, MBAFF frames, field pairing | done |
| POC types 0 / 1 / 2, DPB, §C.4 output order, MMCO (frame + field) | done |
| FMO, arbitrary slice order, redundant pictures | done |
| Extended profile: SP / SI slices, data partitioning | done (CAVLC, 4:2:0, 8-bit) |
| 4:0:0, `separate_colour_plane_flag = 1` | done |
| 10 / 12 / 14 bit | done |
| Random access without an IDR (recovery point SEI, open GOP), lost-reference concealment | done |
| SEI | 53+ payload types parsed (timing, HDR, 360°, film grain, frame packing, ATSC captions, multiview / 3D, …); others surface as `Unknown` |

**Output shape.** `Decoder::output_params()` reports size, pixel format,
frame rate and colour signal from the `avcC` record or the first SPS.
Sometimes a new SPS changes that shape mid-stream (size, cropping,
chroma format or bit depth). When it does, `receive_frame` returns one
`Frame::StreamParams` event right before the first frame of the new
shape, and `output_params_generation()` changes. Every frame of the old
shape comes out before the event.

**Threading.** `Decoder::set_execution_context` with a budget above one
turns on frame-level threading for frame pictures. Slices are parsed on
the worker pool, and each picture reconstructs row by row while later
pictures wait only on the reference rows they need. MBAFF pictures
deblock in a wavefront instead. Output is identical at every budget.
10 s 1080p30 libx264 clips, seconds, on an 18-core machine:

| clip | 1 thread | 4 | 8 | 16 |
| ---- | -------: | -: | -: | -: |
| High, CABAC, B-frames | 2.62 | 0.65 | 0.41 | 0.27 |
| Constrained Baseline, CAVLC | 2.18 | 0.61 | 0.39 | 0.28 |
| High 10 | 3.46 | 0.89 | 0.54 | 0.34 |
| 1080i25 MBAFF (High, CABAC, B), fps | 61 fps | 123 fps | 125 fps | — |

## Encoder

Three entry points:

- the **registry encoder** (`h264_encoder`, options below);
- `encoder::session::EncoderSession` for GOP-level 8-bit coding, and
  `encoder::deep::DeepSession` for 10 to 14 bit, 4:2:2 / 4:4:4 and
  lossless;
- the stateless per-picture `encoder::Encoder`
  (`encode_idr` / `encode_p` / `encode_b` and `*_cabac`).

| Area | Coverage |
| ---- | -------- |
| Mode decision (8-bit 4:2:0 / 4:0:0 sessions) | One core decides by `SSD + λ·bits` for both entropy coders. CAVLC and CABAC reconstruct identical pictures. |
| P pictures | P_Skip, 16x16 / 16x8 / 8x16 / 8x8 partitions, quarter-sample search, up to 16 references, Intra_4x4 / 8x8 / 16x16 alternatives |
| B pictures | every Table 7-14 `mb_type`, B_8x8 with direct / L0 / L1 / Bi sub-blocks, B_Skip / spatial + temporal direct, default / explicit / implicit weights |
| High profile | 8x8 transform and Intra_8x8, scaling matrices (default or custom lists) |
| Rate control | `cqp`, `cbr`, capped `vbr` (Annex C CPB model, filler, MB-row QP), `crf` (constant structural similarity) |
| Adaptive quantisation | per-macroblock QP from block variance (`aq_strength`) |
| Formats | 4:0:0 / 4:2:0 / 4:2:2 / 4:4:4, 8 to 14 bit, lossless, separate colour planes, any picture size (frame cropping) |
| Interlaced | PAFF field pictures, MBAFF frames (CAVLC + CABAC) |
| Error resilience / Extended | multiple slices, FMO, arbitrary slice order, redundant slices, constrained intra, SP / SI switching pictures, data partitioning |
| Other | explicit weighted P prediction with fade detection, long-term references + MMCO + RPLM, trellis quantisation, `buffering_period` / `pic_timing` / `recovery_point` SEI, Annex B or `avcC` output |

**Registry options**: `rc` (`auto` / `cqp` / `cbr` / `vbr` / `crf`),
`qp`, `crf`, `bitrate`, `max_bitrate`, `buffer_size`, `gop`, `bframes`,
`refs`, `cabac`, `effort` (0..=2), `profile` (`auto`, `baseline`,
`main`, `high`, `high10`, `high422`, `high444`), `transform_8x8`,
`intra_4x4`, `intra_8x8`, `deblock`, `lossless`, `aq_strength`,
`i_qp_offset`, `b_qp_offset`, `format` (`annexb` / `avcc`). The
registry accepts `Yuv420P`, `Yuv422P`, `Yuv444P` and `Gray8`, plus the
10- and 12-bit variants. It treats a `Frame::StreamParams` event as a
request to start a new coded video sequence at the new shape.

**Efficiency.** BD-rate against libx264 `-preset medium` at equal PSNR,
one thread, QP 16 to 36, mean over six clips (negative means fewer
bytes):

| pictures, coder | default | `transform_8x8` |
| ---- | ---: | ---: |
| I + P, CABAC | +4.9 % | +3.5 % |
| I + P + B (`bframes=2`), CABAC | +2.3 % | +0.6 % |
| I + P + B, CAVLC | +11.0 % | +9.4 % |

Against libx264's own CAVLC output, the CAVLC streams land within ±2 %.
Measured by luma SSIM instead, the CABAC streams use 9 % to 13 % fewer
bytes than libx264.

**Speed.** Macroblock rows are decided as a wavefront under the thread
budget, and streams are byte-identical at every budget. Frames per
second, QP 26, CABAC, `effort=1`:

| clip | 1 thread | 2 | 4 | 8 |
| ---- | -------: | -: | -: | -: |
| 1280x720 pan | 18.2 | 34.0 | 60.6 | 91.1 |
| 1280x720 pan, `bframes=2` | 32.9 | 60.1 | 97.2 | 136.3 |
| 1920x1080 `testsrc2` | 21.8 | 34.9 | 43.0 | 52.2 |

[`docs/encoder.md`](docs/encoder.md) has the decision process, the
`crf` and adaptive-quantisation models, the measurement method, the
per-clip tables and the speed history.

## Development

```sh
cargo test                                              # unit + integration tests
cargo bench --bench decode -- --quick                   # decoder smoke bench
cargo bench --bench encode -- --quick                   # encoder smoke bench
cargo run --release --example decode_bench -- clip.h264 8 [out.yuv]
cargo run --release --example encode_bench -- clip.yuv 1920 1080 qp=26 cabac=true
cargo run --release --example rd_compare -- clip.yuv W H --ref
```

- Criterion benches (`benches/`): `decode` and `encode` run end to end
  on streams generated in process, so no fixture files are needed.
  `inter_pred_bench` and `transform_bench` time single kernels.
- Examples (`examples/`): `decode_bench` / `encode_bench` time real
  files at a given thread budget. `rd_compare` produces rate-distortion
  curves against a reference encoder. `size_sweep` covers the
  picture-size matrix. `dump_headers`, `dump_mbs`, `dump_yuv` and
  `decode_cmp` are for debugging.

## Roadmap

The goal is the complete specification. Annexes F (SVC), G (MVC), H
(MVC + depth) and I (3D-AVC) are the main gaps: their parameter sets,
headers and SEI messages parse, but their pictures don't reconstruct
yet. Smaller encoder gaps: partitions below 8x8, and B pictures and
rate control on the 10 to 14 bit path.

## Stability

The stable API is what `cargo doc` shows: registration, the decoder and
encoder, and the `avcc` / `es_demux` / `sei` modules. Structs and enums
that may grow are `#[non_exhaustive]`, so new options, outputs and SEI
syntax can land in minor releases. Build input types with their
constructors. `#[doc(hidden)]` modules are internal and may change at
any time. `oxideav-core` is a public dependency, re-exported as
`oxideav_h264::oxideav_core`.

## Cargo features

- `registry` (default): the decoder, encoder and Annex B demuxer, wired
  into the `oxideav` registry through `oxideav-core`. Turn it off
  (`default-features = false`) to use the standalone encoder, `avcc`
  and `sei` APIs without `oxideav-core`.
- `nightly`: `std::simd` code paths. Needs a nightly toolchain.

## License

MIT — see [`LICENSE`](LICENSE).
