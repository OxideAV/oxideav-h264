//! Round 495 — the registry encoder's 8-bit 4:2:0 I / P pictures come
//! from one mode-decision core shared by both entropy coders:
//!
//! * `cabac=true` and `cabac=false` reconstruct the SAME pictures for
//!   every option combination (the entropy coder takes no part in the
//!   decisions) — only the stream size differs;
//! * the options that steer the core (`effort`, `refs`,
//!   `i_qp_offset`) are validated;
//! * option keys of a foreign namespace (container track records a
//!   pipeline forwards) are not an error, unknown keys of our own are.
#![cfg(feature = "registry")]

use oxideav_core::Decoder as _;
use oxideav_core::{
    CodecId, CodecParameters, Error, Frame, Packet, PixelFormat, Rational, TimeBase, VideoFrame,
    VideoPlane,
};

const W: usize = 112;
const H: usize = 80;

/// Texture panning 0.75 samples per frame (quarter-sample motion), a
/// block moving against it, flat stripes, chroma ramps.
fn frame(n: usize) -> Frame {
    let tex = |x: i64, y: i64| 110 + ((x * 5 + y * 11) % 47) + 3 * (((x / 4) * (y / 3)) % 13);
    let mut y = vec![0u8; W * H];
    for j in 0..H {
        for i in 0..W {
            let s4 = 4 * i as i64 - 3 * n as i64;
            let (a, f) = (s4.div_euclid(4), s4.rem_euclid(4));
            let v = if j % 40 < 6 {
                70
            } else {
                ((4 - f) * tex(a, j as i64) + f * tex(a + 1, j as i64) + 2) / 4
            };
            y[j * W + i] = v.clamp(0, 255) as u8;
        }
    }
    let (ox, oy) = (60 - 2 * n as i64, 30 + n as i64);
    for j in 0..20i64 {
        for i in 0..20i64 {
            let (x, yy) = ((ox + i) as usize, (oy + j) as usize);
            if x < W && yy < H {
                y[yy * W + x] = (30 + ((i * 7 + j * 13) % 180)) as u8;
            }
        }
    }
    let mut u = vec![0u8; W * H / 4];
    let mut v = vec![0u8; W * H / 4];
    for j in 0..H / 2 {
        for i in 0..W / 2 {
            u[j * (W / 2) + i] = (100 + ((i + n) % 40)) as u8;
            v[j * (W / 2) + i] = (140 - ((j + 2 * n) % 50)) as u8;
        }
    }
    Frame::Video(VideoFrame {
        pts: Some(n as i64),
        planes: vec![
            VideoPlane { stride: W, data: y },
            VideoPlane {
                stride: W / 2,
                data: u,
            },
            VideoPlane {
                stride: W / 2,
                data: v,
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

fn encode(opts: &[(&str, &str)], frames: usize) -> Vec<u8> {
    let mut enc = oxideav_h264::h264_encoder::make_encoder(&params(opts)).expect("encoder");
    let mut stream = Vec::new();
    let mut drain = |enc: &mut dyn oxideav_core::Encoder| loop {
        match enc.receive_packet() {
            Ok(p) => stream.extend_from_slice(&p.data),
            Err(Error::NeedMore) | Err(Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    };
    for n in 0..frames {
        enc.send_frame(&frame(n)).unwrap();
        drain(&mut *enc);
    }
    enc.flush().unwrap();
    drain(&mut *enc);
    stream
}

fn decode(stream: &[u8]) -> Vec<Vec<u8>> {
    let mut dec = oxideav_h264::h264_decoder::H264CodecDecoder::new(CodecId::new("h264"));
    let pkt = Packet::new(0, TimeBase::new(1, 25), stream.to_vec()).with_pts(0);
    dec.send_packet(&pkt).expect("send_packet");
    dec.flush().expect("flush");
    let mut out = Vec::new();
    loop {
        match dec.receive_frame() {
            Ok(Frame::Video(vf)) => out.push(
                vf.planes
                    .iter()
                    .flat_map(|p| p.data.iter().copied())
                    .collect(),
            ),
            Ok(_) => continue,
            Err(Error::NeedMore) | Err(Error::Eof) => break,
            Err(e) => panic!("receive_frame: {e:?}"),
        }
    }
    out
}

fn psnr(frames: &[Vec<u8>]) -> f64 {
    let (mut sse, mut count) = (0u64, 0u64);
    for (n, d) in frames.iter().enumerate() {
        let Frame::Video(src) = frame(n) else {
            unreachable!()
        };
        let s: Vec<u8> = src
            .planes
            .iter()
            .flat_map(|p| p.data.iter().copied())
            .collect();
        assert_eq!(s.len(), d.len());
        sse += s
            .iter()
            .zip(d)
            .map(|(&a, &b)| ((i64::from(a) - i64::from(b)).pow(2)) as u64)
            .sum::<u64>();
        count += s.len() as u64;
    }
    10.0 * (255.0 * 255.0 * count as f64 / sse.max(1) as f64).log10()
}

#[test]
fn cavlc_and_cabac_reconstruct_identically() {
    let frames = 9;
    let mut combos = 0;
    for qp in ["16", "27", "38"] {
        for effort in ["0", "1", "2"] {
            for refs in ["1", "3"] {
                for (gop, offset) in [("30", "auto"), ("4", "auto"), ("30", "0"), ("1", "auto")] {
                    let base = [
                        ("qp", qp),
                        ("effort", effort),
                        ("refs", refs),
                        ("gop", gop),
                        ("i_qp_offset", offset),
                    ];
                    let mut cavlc = base.to_vec();
                    cavlc.push(("cabac", "false"));
                    let mut cabac = base.to_vec();
                    cabac.push(("cabac", "true"));
                    let (a, b) = (encode(&cavlc, frames), encode(&cabac, frames));
                    let (da, db) = (decode(&a), decode(&b));
                    assert_eq!(da.len(), frames, "{base:?}");
                    assert!(da == db, "{base:?}: CAVLC and CABAC decode differently");
                    assert!(
                        b.len() < a.len(),
                        "{base:?}: CABAC {} B, CAVLC {} B",
                        b.len(),
                        a.len()
                    );
                    combos += 1;
                }
            }
        }
    }
    assert_eq!(combos, 72);
}

/// What the efficiency tools buy on this clip at QP 27 (CABAC): each
/// line is a measured relation, pinned so a regression shows.
#[test]
fn decision_tools_pay_on_the_test_clip() {
    let frames = 12;
    let run = |extra: &[(&str, &str)]| {
        let mut o = vec![("qp", "27"), ("cabac", "true"), ("gop", "30")];
        o.extend_from_slice(extra);
        let s = encode(&o, frames);
        let p = psnr(&decode(&s));
        (s.len(), p)
    };
    let default = run(&[]);
    let one_ref = run(&[("refs", "1")]);
    let fast = run(&[("effort", "0")]);
    let flat = run(&[("i_qp_offset", "0")]);
    eprintln!("default {default:?} one_ref {one_ref:?} fast {fast:?} flat-I {flat:?}");
    // Quarter-sample pan: an older reference picture lines up on
    // whole samples, so three references beat one in both size and
    // quality.
    assert!(default.0 < one_ref.0 && default.1 > one_ref.1 - 0.05);
    // Effort 0 (one vector per macroblock, SAD refinement, plain
    // quantiser) is the larger stream at no better quality.
    assert!(default.0 < fast.0 && default.1 > fast.1 - 0.1);
    // The finer IDR is paid back: better quality than the flat-QP
    // stream for less than the IDR's extra bytes.
    assert!(default.1 > flat.1 + 0.3);
}

#[test]
fn core_options_are_validated() {
    let ok = |o: &[(&str, &str)]| oxideav_h264::h264_encoder::make_encoder(&params(o)).is_ok();
    assert!(ok(&[("effort", "0")]) && ok(&[("effort", "2")]));
    assert!(ok(&[("refs", "1")]) && ok(&[("refs", "16")]));
    assert!(ok(&[("i_qp_offset", "auto")]) && ok(&[("i_qp_offset", "-4")]));
    assert!(ok(&[("i_qp_offset", "3")]));
    assert!(!ok(&[("i_qp_offset", "13")]));
    assert!(!ok(&[("i_qp_offset", "fine")]));
    assert!(!ok(&[("effort", "x")]));
}

/// A pipeline forwards the container's track record to the encoder:
/// keys of another namespace are ignored, our own namespace (bare or
/// `h264.`) is checked.
#[test]
fn foreign_namespaced_option_keys_are_ignored() {
    let make = |o: &[(&str, &str)]| oxideav_h264::h264_encoder::make_encoder(&params(o));
    let plain = encode(&[("qp", "30")], 3);
    let with_foreign = encode(
        &[
            ("qp", "30"),
            ("mkv.codec_private", "01640028"),
            ("mp4.handler_name", "VideoHandler"),
            ("avi.fourcc", "H264"),
        ],
        3,
    );
    assert_eq!(plain, with_foreign);
    assert_eq!(plain, encode(&[("h264.qp", "30")], 3));
    assert!(make(&[("bogus", "1")]).is_err());
    assert!(make(&[("h264.bogus", "1")]).is_err());
    assert!(make(&[("mkv.bogus", "1")]).is_ok());
}
