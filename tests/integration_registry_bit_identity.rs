//! Round-475 — 8-bit 4:2:0 registry streams stay **byte-identical**
//! across the round's encoder changes (the §7.4.3 `idr_pic_id`
//! rotation, the deep-layout widening, the `avcC` option). Digests
//! were pinned from the pre-r475 encoder (0.1.8 + master) over the
//! option matrix below; a change here is a change to what every
//! existing consumer receives. Single-IDR streams (the HEIF `avc1`
//! item / `avcs` sequence shape with `gop >= frames`) match in full;
//! streams with several IDRs match on every access unit up to and
//! including the second IDR's predecessor (the second IDR carries
//! `idr_pic_id = 1` by design — see `integration_idr_pic_id`).
//!
//! Round 495 re-pinned the CABAC streams: the CABAC intra chroma
//! prediction mode was being chosen against the wrong source block
//! (macroblock coordinates used as sample coordinates).
//!
//! Round 490 re-pinned the P / B access units of the CABAC streams: the
//! CABAC P coder gained P_8x8 (four vectors per macroblock), a mode
//! decision this content takes on many macroblocks — the seven P
//! pictures of `cqp30_cabac` went from 3226 to 2751 bytes. IDR access
//! units and every CAVLC stream are unchanged.

use oxideav_core::{
    CodecId, CodecParameters, Error, Frame, Packet, Rational, VideoFrame, VideoPlane,
};

const W: u32 = 80;
const H: u32 = 64;

fn frame(n: usize) -> Frame {
    let (w, h) = (W as usize, H as usize);
    let mut y = vec![0u8; w * h];
    let mut u = vec![0u8; w * h / 4];
    let mut v = vec![0u8; w * h / 4];
    for j in 0..h {
        for i in 0..w {
            let m = if (i / 8 + j / 8 + n).is_multiple_of(3) {
                60
            } else {
                0
            };
            y[j * w + i] = (30 + m + ((i * 3 + j * 2 + n * 7) % 150)) as u8;
        }
    }
    for j in 0..h / 2 {
        for i in 0..w / 2 {
            u[j * (w / 2) + i] = (100 + ((i + n) % 50)) as u8;
            v[j * (w / 2) + i] = (130 + ((j + n * 2) % 40)) as u8;
        }
    }
    Frame::Video(VideoFrame {
        pts: Some(n as i64),
        planes: vec![
            VideoPlane { stride: w, data: y },
            VideoPlane {
                stride: w / 2,
                data: u,
            },
            VideoPlane {
                stride: w / 2,
                data: v,
            },
        ],
    })
}

/// FNV-1a 64 over the packet bytes.
fn fnv(d: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in d {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn encode(opts: &[(&str, &str)], frames: usize) -> Vec<Packet> {
    let mut p = CodecParameters::video(CodecId::new("h264"));
    p.width = Some(W);
    p.height = Some(H);
    p.pixel_format = Some(oxideav_core::PixelFormat::Yuv420P);
    p.frame_rate = Some(Rational::new(30, 1));
    let mut o = oxideav_core::CodecOptions::new();
    for (k, v) in opts {
        o = o.set(*k, *v);
    }
    p.options = o;
    let mut enc = oxideav_h264::h264_encoder::make_encoder(&p).unwrap();
    let mut packets: Vec<Packet> = Vec::new();
    for n in 0..frames {
        enc.send_frame(&frame(n)).unwrap();
        loop {
            match enc.receive_packet() {
                Ok(p) => packets.push(p),
                Err(Error::NeedMore) => break,
                Err(e) => panic!("{e}"),
            }
        }
    }
    enc.flush().unwrap();
    while let Ok(p) = enc.receive_packet() {
        packets.push(p);
    }
    packets
}

fn check(name: &str, opts: &[(&str, &str)], frames: usize, pins: &[(usize, u64)]) {
    let packets = encode(opts, frames);
    // `H264_PRINT_PINS=1 cargo test --test integration_registry_bit_identity
    // -- --nocapture` lists the current streams in pin form.
    if std::env::var_os("H264_PRINT_PINS").is_some() {
        for pk in &packets {
            eprintln!("{name}: ({}, {:#018x}),", pk.data.len(), fnv(&pk.data));
        }
    }
    assert_eq!(packets.len(), pins.len(), "{name}: access-unit count");
    for (i, (pk, &(len, digest))) in packets.iter().zip(pins.iter()).enumerate() {
        assert_eq!(pk.data.len(), len, "{name}: AU {i} length");
        assert_eq!(
            fnv(&pk.data),
            digest,
            "{name}: AU {i} bytes differ from the pinned stream"
        );
    }
}

#[test]
fn cqp_cavlc_single_idr() {
    check(
        "cqp26_cavlc",
        &[("rc", "cqp"), ("qp", "26")],
        8,
        &[
            (1013, 0xf2a3eaf286320517),
            (491, 0xd5c9c43a5f2a8cf1),
            (515, 0xbb1d01c8aa3a80a7),
            (490, 0x3b95b5c75aa45fe4),
            (448, 0x2e222d0d7fa2a021),
            (530, 0x8b248a748504097a),
            (471, 0x302409ddb11a6097),
            (493, 0x9cec0c38fbf8f539),
        ],
    );
}

#[test]
fn cqp_cabac_single_idr() {
    check(
        "cqp30_cabac",
        &[("rc", "cqp"), ("qp", "30"), ("cabac", "true")],
        8,
        &[
            (674, 0xf7bc486bb972ea59),
            (337, 0xcea1f3307aac5053),
            (321, 0xa46e9b3903a3f308),
            (288, 0x3429bac0dafeb5bf),
            (309, 0x0ef2bf1a9b43d739),
            (358, 0x1327f40e9acdbf28),
            (290, 0xe0906aad80b8353d),
            (343, 0xf457b17e40c5c6c8),
        ],
    );
}

#[test]
fn cqp_cabac_b_frames_single_idr() {
    check(
        "cqp28_cabac_b2",
        &[
            ("rc", "cqp"),
            ("qp", "28"),
            ("cabac", "true"),
            ("bframes", "2"),
        ],
        9,
        &[
            (690, 0xf82937715b62d35f),
            (464, 0xada2e9b3462b5a3e),
            (407, 0x7da78c04b1996bdf),
            (425, 0x23e16f53de50ca18),
            (358, 0x8cfc04d653812c50),
            (438, 0xd7793dc82abcc326),
            (510, 0xc3c394bbf60e6ede),
            (256, 0xee573c2489c32266),
            (367, 0x6aa53147817e2bb1),
        ],
    );
}

#[test]
fn cbr_cavlc_single_idr() {
    check(
        "cbr_cavlc",
        &[("rc", "cbr"), ("bitrate", "400000")],
        10,
        &[
            (1414, 0xa89e330888e9503e),
            (848, 0x2f00dcc3e259d1c7),
            (982, 0xac38ddfcdf8bb241),
            (1203, 0x47f7e17a17339f83),
            (1214, 0x5fff7d7fc0cf633a),
            (1329, 0x7841c9556143a836),
            (1165, 0x271f032289b8b552),
            (1293, 0x9094227c7d7d0070),
            (1320, 0x07e4983f94d26a35),
            (1294, 0xd0b6a60d7b881f39),
        ],
    );
}

#[test]
fn vbr_cabac_b_frames_single_idr() {
    check(
        "vbr_cabac_b1",
        &[
            ("rc", "vbr"),
            ("bitrate", "300000"),
            ("cabac", "true"),
            ("bframes", "1"),
        ],
        10,
        &[
            (1156, 0x8011528864829740),
            (662, 0x07ff6a6840199ba4),
            (481, 0x6e837d452930d188),
            (564, 0xcc298911347b451a),
            (619, 0xa866e50def528d52),
            (889, 0x1d11185d3fa22548),
            (690, 0xa3ea6a85c2550fa9),
            (818, 0x69a055fa619ffdc4),
            (924, 0x3265d7b50af6e507),
            (1069, 0x95123addf1716ef0),
        ],
    );
}

/// Multi-IDR streams: the first IDR access unit of an all-intra CAVLC
/// stream, and the first IDR + P of a CABAC stream, as (length,
/// digest) pairs. The second IDR onwards carries the rotated
/// `idr_pic_id` (§7.4.3) and is covered by `integration_idr_pic_id`.
const MULTI_PINS: [(usize, u64); 3] = [
    (721, 0xafe18a1f05f3b2a5),
    (685, 0x52adaec447532a7b),
    (431, 0x86e48b2ee02672c7),
];

#[test]
fn multi_idr_streams_first_access_units() {
    let intra = encode(&[("rc", "cqp"), ("qp", "26"), ("gop", "1")], 4);
    let cabac = encode(
        &[("rc", "cqp"), ("qp", "26"), ("cabac", "true"), ("gop", "2")],
        5,
    );
    let got = [
        (intra[0].data.len(), fnv(&intra[0].data)),
        (cabac[0].data.len(), fnv(&cabac[0].data)),
        (cabac[1].data.len(), fnv(&cabac[1].data)),
    ];
    if std::env::var_os("H264_PRINT_PINS").is_some() {
        eprintln!(
            "multi_idr AU: {} {:#018x} {} {:#018x} {} {:#018x}",
            got[0].0, got[0].1, got[1].0, got[1].1, got[2].0, got[2].1
        );
    }
    assert_eq!(got, MULTI_PINS);
    // Same input, different `idr_pic_id`: the IDR access units of the
    // all-intra stream are not byte-identical.
    assert_ne!(intra[0].data, intra[1].data);
}
