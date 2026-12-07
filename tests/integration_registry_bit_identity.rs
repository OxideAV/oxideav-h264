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
//! Round 497 re-pinned the B access units of the two B-picture
//! streams: B pictures are now decided by the shared mode-decision
//! core (and coded two QP coarser than P pictures under `rc=cqp`, with
//! `frame_num` one above the preceding reference picture's, §7.4.3) —
//! the five B pictures of `cqp28_cabac_b2` went from 2156 to 1623
//! bytes. IDR and P access units are unchanged.
//!
//! Round 490 re-pinned the P / B access units of the CABAC streams: the
//! CABAC P coder gained P_8x8 (four vectors per macroblock), a mode
//! decision this content takes on many macroblocks — the seven P
//! pictures of `cqp30_cabac` went from 3226 to 2751 bytes. IDR access
//! units and every CAVLC stream are unchanged.
#![cfg(feature = "registry")]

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
            (491, 0x4f5a540a3f65a6e0),
            (519, 0x6ac0cbca8bcc7d6a),
            (460, 0x85f32120f01af6df),
            (411, 0xdc7e0f3a98bdbf29),
            (529, 0x8286d84b106ccd5b),
            (488, 0xa509032061064d73),
            (516, 0xd4553bbb03dc3d8d),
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
            (337, 0x2285e8c60b6a63b9),
            (315, 0xd457f300d8cb5af8),
            (305, 0x74bc952ca3cd77d2),
            (329, 0x2420238b4e2cb6c4),
            (362, 0x388f655c74e4b747),
            (318, 0xb77f294c8eb187a8),
            (375, 0x63d736b4700091b3),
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
            (504, 0x48ee050c97315cf2),
            (300, 0x0dad7f40da57cdd9),
            (339, 0x4a8db16c7ea92b97),
            (349, 0x49f407b08548b7b5),
            (348, 0x7988f201be297853),
            (366, 0x9f58235d72fd12e7),
            (266, 0xf7927cab1d3b6e9b),
            (270, 0x53d699249d5ac658),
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
            (848, 0x7be59a6d668e07a6),
            (912, 0xcec59751b521e528),
            (1170, 0xf113d79a02555503),
            (1180, 0xe21d6ac7df27605d),
            (1417, 0xf1c05a9c72c70084),
            (1201, 0x515c7e392ae38ff9),
            (1298, 0xae4e95880c3fd657),
            (1236, 0x5bc94eba0cc0897c),
            (1326, 0x5662c0cc284bc845),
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
            (769, 0xf570ab2aa64f6b30),
            (506, 0x2f0381dfb758ffa9),
            (544, 0xa7d13554874fe6d7),
            (566, 0xdea7e2acf803b308),
            (979, 0x5c10e07a01b4bff5),
            (676, 0x4a3a1dd020a95a77),
            (958, 0x1e8f5e31f67903ef),
            (692, 0xe5a65f01375b6f56),
            (1031, 0xd05f6d6f4ebcf4fe),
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
    (429, 0x5431a63d64d35f4f),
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
