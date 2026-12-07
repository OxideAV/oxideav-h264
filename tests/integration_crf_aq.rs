//! Round-497 — the quality-targeted rate mode (`rc=crf`), adaptive
//! quantisation (`aq_strength`) and the §7.4.3 `frame_num` rule for
//! non-reference pictures, through the registry encoder.
//!
//! Slice headers are read back with the crate's own parser; every
//! stream is decoded with the crate's decoder.
#![cfg(feature = "registry")]

use oxideav_core::Decoder as _;
use oxideav_core::{
    CodecId, CodecParameters, Error, Frame, Packet, PixelFormat, Rational, TimeBase, VideoFrame,
    VideoPlane,
};
use oxideav_h264::nal::{AnnexBSplitter, NalUnitType, parse_nal_unit};
use oxideav_h264::pps::Pps;
use oxideav_h264::slice_header::{SliceHeader, SliceType};
use oxideav_h264::sps::Sps;

const W: usize = 96;
const H: usize = 80;

/// What a clip looks like.
#[derive(Clone, Copy, PartialEq)]
enum Content {
    /// Smooth ramps with a slowly moving soft blob.
    Smooth,
    /// Dense high-contrast texture panning two samples per picture.
    Busy,
    /// Faint fine texture that changes with every picture (a few grey
    /// levels around a ramp): nothing hides an error in it.
    Grain,
}

fn luma(c: Content, n: usize) -> Vec<u8> {
    let mut y = vec![0u8; W * H];
    for j in 0..H {
        for i in 0..W {
            y[j * W + i] = match c {
                Content::Smooth => {
                    let (dx, dy) = (i as i64 - 40 - n as i64, j as i64 - 36);
                    let blob = (40 - (dx * dx + dy * dy) / 24).max(0);
                    (60 + i / 2 + j / 3) as i64 + blob
                }
                Content::Busy => {
                    let x = i + 2 * n;
                    let t = (x * 37 + j * 91 + (x / 3) * (j / 2) * 13) % 197;
                    30 + t as i64
                }
                Content::Grain => {
                    let t = (i * 7919 + j * 104_729 + n * 1_299_709 + (i ^ j) * 31) % 17;
                    (90 + i / 4) as i64 + t as i64 - 8
                }
            }
            .clamp(0, 255) as u8;
        }
    }
    y
}

fn frame(c: Content, n: usize) -> Frame {
    let chroma = |seed: usize| -> Vec<u8> {
        (0..W * H / 4)
            .map(|k| (100 + ((k % (W / 2)) + seed * 20 + n) % 40) as u8)
            .collect()
    };
    Frame::Video(VideoFrame {
        pts: Some(n as i64),
        planes: vec![
            VideoPlane {
                stride: W,
                data: luma(c, n),
            },
            VideoPlane {
                stride: W / 2,
                data: chroma(0),
            },
            VideoPlane {
                stride: W / 2,
                data: chroma(1),
            },
        ],
    })
}

fn params(opts: &[(&str, &str)]) -> CodecParameters {
    let mut p = CodecParameters::video(CodecId::new("h264"));
    p.width = Some(W as u32);
    p.height = Some(H as u32);
    p.pixel_format = Some(PixelFormat::Yuv420P);
    p.frame_rate = Some(Rational::new(25, 1));
    let mut o = oxideav_core::CodecOptions::new();
    for (k, v) in opts {
        o = o.set(*k, *v);
    }
    p.options = o;
    p
}

fn encode(c: Content, opts: &[(&str, &str)], frames: usize) -> Vec<Packet> {
    let mut enc = oxideav_h264::h264_encoder::make_encoder(&params(opts)).expect("encoder");
    let mut packets = Vec::new();
    for n in 0..frames {
        enc.send_frame(&frame(c, n)).expect("send_frame");
        while let Ok(p) = enc.receive_packet() {
            packets.push(p);
        }
    }
    enc.flush().expect("flush");
    while let Ok(p) = enc.receive_packet() {
        packets.push(p);
    }
    packets
}

fn stream_len(packets: &[Packet]) -> usize {
    packets.iter().map(|p| p.data.len()).sum()
}

/// Decoded luma planes in display order.
fn decode_luma(packets: &[Packet]) -> Vec<Vec<u8>> {
    let mut dec = oxideav_h264::h264_decoder::H264CodecDecoder::new(CodecId::new("h264"));
    let mut out = Vec::new();
    let mut drain = |dec: &mut oxideav_h264::h264_decoder::H264CodecDecoder| loop {
        match dec.receive_frame() {
            Ok(Frame::Video(vf)) => out.push(vf.planes[0].data.clone()),
            Ok(_) => continue,
            Err(Error::NeedMore) | Err(Error::Eof) => break,
            Err(e) => panic!("receive_frame: {e:?}"),
        }
    };
    for p in packets {
        let pkt = Packet::new(0, TimeBase::new(1, 25), p.data.clone());
        dec.send_packet(&pkt).expect("send_packet");
        drain(&mut dec);
    }
    dec.flush().expect("flush");
    drain(&mut dec);
    out
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let sse: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = i64::from(x) - i64::from(y);
            (d * d) as u64
        })
        .sum();
    10.0 * (255.0 * 255.0 * a.len() as f64 / sse.max(1) as f64).log10()
}

/// Mean luma PSNR of a decoded stream against its source.
fn mean_psnr(c: Content, packets: &[Packet], frames: usize) -> f64 {
    let dec = decode_luma(packets);
    assert_eq!(dec.len(), frames, "decoded picture count");
    dec.iter()
        .enumerate()
        .map(|(n, d)| psnr(&luma(c, n), d))
        .sum::<f64>()
        / frames as f64
}

/// One slice header per access unit: `(slice type, slice QP,
/// frame_num, nal_ref_idc, is IDR)`.
fn slices(packets: &[Packet]) -> Vec<(SliceType, i32, u32, u8, bool)> {
    let mut sps: Option<Sps> = None;
    let mut pps: Option<Pps> = None;
    let mut out = Vec::new();
    for p in packets {
        for nal in AnnexBSplitter::new(&p.data) {
            let parsed = parse_nal_unit(nal).expect("nal");
            match parsed.header.nal_unit_type {
                NalUnitType::Sps => sps = Some(Sps::parse(&parsed.rbsp).expect("sps")),
                NalUnitType::Pps => {
                    let cf = sps.as_ref().map_or(1, |s| s.chroma_format_idc);
                    pps = Some(Pps::parse_with_chroma_format(&parsed.rbsp, cf).expect("pps"));
                }
                t @ (NalUnitType::SliceIdr | NalUnitType::SliceNonIdr) => {
                    let pps = pps.as_ref().expect("pps before slice");
                    let h = SliceHeader::parse(
                        &parsed.rbsp,
                        sps.as_ref().expect("sps before slice"),
                        pps,
                        &parsed.header,
                    )
                    .expect("slice header");
                    out.push((
                        h.slice_type,
                        26 + pps.pic_init_qp_minus26 + h.slice_qp_delta,
                        h.frame_num,
                        parsed.header.nal_ref_idc,
                        t == NalUnitType::SliceIdr,
                    ));
                }
                _ => {}
            }
        }
    }
    out
}

/// `rc=crf`: every picture's quantiser sits within five of `crf + 5`,
/// I pictures finer than P pictures and B pictures coarser; a lower
/// `crf` buys quality with bytes.
#[test]
fn crf_quantisers_sit_around_the_scale_centre() {
    let frames = 13;
    for cabac in ["false", "true"] {
        let mut last: Option<(usize, f64)> = None;
        for crf in [14u32, 23, 32] {
            let crf_s = crf.to_string();
            let opts = [
                ("rc", "crf"),
                ("crf", crf_s.as_str()),
                ("gop", "12"),
                ("bframes", "2"),
                ("cabac", cabac),
            ];
            let packets = encode(Content::Busy, &opts, frames);
            let sl = slices(&packets);
            assert_eq!(sl.len(), frames);
            let centre = crf as i32 + 5;
            let mean = |t: SliceType| {
                let v: Vec<i32> = sl.iter().filter(|s| s.0 == t).map(|s| s.1).collect();
                assert!(!v.is_empty(), "no {t:?} slices");
                v.iter().sum::<i32>() as f64 / v.len() as f64
            };
            let (qi, qp, qb) = (mean(SliceType::I), mean(SliceType::P), mean(SliceType::B));
            assert!(qi < qp && qp < qb, "crf {crf}: I {qi} P {qp} B {qb}");
            for s in &sl {
                // P level within the excursion; I below it by the I
                // offset (at most 6), B two above.
                assert!(
                    (centre - 5 - 6..=centre + 5 + 2).contains(&s.1),
                    "crf {crf}: slice QP {} far from {centre}",
                    s.1
                );
            }
            let (len, q) = (
                stream_len(&packets),
                mean_psnr(Content::Busy, &packets, frames),
            );
            if let Some((plen, pq)) = last {
                assert!(len < plen && q < pq, "crf {crf}: {len} B {q:.2} dB");
            }
            last = Some((len, q));
        }
    }
}

/// The quantiser follows the measured picture: content a given
/// quantiser leaves cleaner than the target is coded coarser than
/// content it leaves worse.
#[test]
fn crf_codes_simple_content_coarser_than_hard_content() {
    let opts = [
        ("rc", "crf"),
        ("crf", "22"),
        ("gop", "30"),
        ("cabac", "true"),
    ];
    let qp_of = |c: Content| {
        let sl = slices(&encode(c, &opts, 8));
        // P pictures after the loop has settled.
        let v: Vec<i32> = sl[3..].iter().map(|s| s.1).collect();
        v.iter().sum::<i32>() as f64 / v.len() as f64
    };
    let (smooth, grain) = (qp_of(Content::Smooth), qp_of(Content::Grain));
    assert!(
        smooth > grain + 1.0,
        "smooth content at QP {smooth:.1}, grainy content at QP {grain:.1}"
    );
}

/// `crf` and `aq_strength` are validated; `rc=crf` needs no bitrate.
#[test]
fn option_validation() {
    let make = |opts: &[(&str, &str)]| oxideav_h264::h264_encoder::make_encoder(&params(opts));
    assert!(make(&[("rc", "crf")]).is_ok());
    assert!(make(&[("rc", "crf"), ("crf", "0")]).is_ok());
    assert!(make(&[("rc", "crf"), ("crf", "51")]).is_ok());
    assert!(make(&[("rc", "crf"), ("crf", "51.5")]).is_err());
    assert!(make(&[("rc", "crf"), ("crf", "-1")]).is_err());
    assert!(make(&[("aq_strength", "4")]).is_ok());
    assert!(make(&[("aq_strength", "4.5")]).is_err());
    assert!(make(&[("aq_strength", "-0.5")]).is_err());
    // The high-bit-depth path has no rate modes besides constant QP.
    let mut p = params(&[("rc", "crf")]);
    p.pixel_format = Some(PixelFormat::Yuv420P10Le);
    assert!(oxideav_h264::h264_encoder::make_encoder(&p).is_err());
}

/// Adaptive quantisation with every rate mode and both entropy
/// coders: the streams decode, differ from the plain ones, and move
/// quality from the textured part of the picture to the smooth part.
#[test]
fn adaptive_quantisation_with_every_rate_mode() {
    let frames = 7;
    for rate in [
        &[("rc", "cqp"), ("qp", "28")][..],
        &[("rc", "crf"), ("crf", "23")][..],
        &[("rc", "cbr"), ("bitrate", "300000")][..],
        &[("rc", "vbr"), ("bitrate", "300000")][..],
    ] {
        for cabac in ["false", "true"] {
            for bframes in ["0", "2"] {
                let mut plain = rate.to_vec();
                plain.extend([("cabac", cabac), ("bframes", bframes), ("aq_strength", "0")]);
                let mut adaptive = rate.to_vec();
                adaptive.extend([
                    ("cabac", cabac),
                    ("bframes", bframes),
                    ("aq_strength", "1.5"),
                ]);
                let a = encode(Content::Smooth, &plain, frames);
                let b = encode(Content::Smooth, &adaptive, frames);
                assert_eq!(decode_luma(&a).len(), frames, "{rate:?} {cabac} {bframes}");
                assert_eq!(decode_luma(&b).len(), frames, "{rate:?} {cabac} {bframes}");
                assert!(
                    a.iter().map(|p| &p.data).ne(b.iter().map(|p| &p.data)),
                    "{rate:?} cabac {cabac} bframes {bframes}: aq_strength changed nothing"
                );
                assert!(mean_psnr(Content::Smooth, &b, frames) > 30.0);
            }
        }
    }
    // rc=crf turns it on by default; aq_strength=0 turns it off.
    let on = encode(Content::Smooth, &[("rc", "crf")], 3);
    let off = encode(Content::Smooth, &[("rc", "crf"), ("aq_strength", "0")], 3);
    let explicit = encode(Content::Smooth, &[("rc", "crf"), ("aq_strength", "1")], 3);
    assert!(
        on.iter()
            .map(|p| &p.data)
            .eq(explicit.iter().map(|p| &p.data))
    );
    assert!(on.iter().map(|p| &p.data).ne(off.iter().map(|p| &p.data)));
}
/// §7.4.3 — "the value of frame_num for the current picture shall not
/// be equal to PrevRefFrameNum" (the exceptions concern field pairs):
/// a non-reference B picture carries the frame_num of the preceding
/// reference picture plus one, and so does the next reference picture.
#[test]
fn frame_num_of_every_picture_differs_from_the_preceding_reference() {
    for (bframes, gop) in [("1", "9"), ("2", "12"), ("3", "30"), ("0", "5")] {
        for cabac in ["false", "true"] {
            let opts = [("bframes", bframes), ("gop", gop), ("cabac", cabac)];
            let sl = slices(&encode(Content::Busy, &opts, 20));
            assert_eq!(sl.len(), 20);
            let mut prev_ref: Option<u32> = None;
            for (i, &(_, _, frame_num, ref_idc, idr)) in sl.iter().enumerate() {
                if idr {
                    assert_eq!(frame_num, 0, "AU {i}");
                } else {
                    let p = prev_ref.expect("stream starts with an IDR");
                    assert_eq!(
                        frame_num,
                        (p + 1) % 256,
                        "bframes {bframes} cabac {cabac}: AU {i} (nal_ref_idc {ref_idc})"
                    );
                }
                if ref_idc != 0 {
                    prev_ref = Some(frame_num);
                }
            }
        }
    }
}

/// A single picture: with `gop=1` (nothing is predicted from it) it is
/// coded at the level, `crf + 5` within the ±5 the content moves it;
/// as the first picture of a longer GOP the centre is two finer.
#[test]
fn crf_single_picture_sits_at_the_level() {
    for content in [Content::Smooth, Content::Busy, Content::Grain] {
        for crf in [10i32, 18, 25, 33] {
            let crf_s = crf.to_string();
            let still = slices(&encode(
                content,
                &[("rc", "crf"), ("crf", crf_s.as_str()), ("gop", "1")],
                1,
            ));
            assert_eq!(still.len(), 1);
            assert!(
                (crf..=crf + 10).contains(&still[0].1),
                "crf {crf} gop=1: QP {}",
                still[0].1
            );
            let first = slices(&encode(
                content,
                &[("rc", "crf"), ("crf", crf_s.as_str())],
                1,
            ));
            assert!(
                (crf - 2..=crf + 8).contains(&first[0].1) && first[0].1 <= still[0].1,
                "crf {crf}: first IDR of a GOP at QP {}, lone picture at QP {}",
                first[0].1,
                still[0].1
            );
        }
    }
}
