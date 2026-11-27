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
            (760, 0x35a5a528bea68dc7),
            (389, 0xad5e3bccc027dc0a),
            (490, 0xeb987d439adb8fc0),
            (501, 0x7b88b5992e47de46),
            (482, 0x916f7c555c4e5fa3),
            (522, 0x27d0a5968ac2dfd6),
            (503, 0x816f159daa42b4f2),
            (506, 0xf8bded85dd1821c1),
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
            (487, 0xd5258717e8d0c609),
            (336, 0xc125b360fc84b539),
            (356, 0xe7ab93e04c28256d),
            (412, 0xa45caf984b060cc0),
            (369, 0x3572038d7e1b19f4),
            (401, 0xb656725339080fe4),
            (411, 0x2a53e5df23556dae),
            (471, 0xff459ebcc61a0f3a),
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
            (577, 0x1906db5b6bf26316),
            (551, 0x85bc1ad9f95f45b4),
            (412, 0x0d3733d167a4dfcf),
            (433, 0x019d8aec8fe5c44f),
            (603, 0xde909f8e713a8773),
            (415, 0xe3f458deb76d1342),
            (482, 0x425f411ee02eff4a),
            (616, 0x9a89c6c496a2cb1f),
            (366, 0xd8bfe0df3424bc4f),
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
            (1355, 0x2e7e32c79c4e78b7),
            (653, 0x050a908f58028a6d),
            (1009, 0xb77130bbff51a0df),
            (1226, 0x88defac6e55fc547),
            (1243, 0xcfcde3e2af7ccb28),
            (1298, 0xa7336b6defdb6bd1),
            (1392, 0x51b46195a33eecd7),
            (1326, 0x0e62d707c5037d53),
            (1373, 0xf25ef670b1cb226b),
            (1340, 0x116a415878da3551),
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
            (1139, 0x450571cd817304bb),
            (930, 0x0d7dd118c54f8117),
            (491, 0xb5005ab680eb7673),
            (1252, 0x7f9cad4c0b99b1a8),
            (649, 0x38c809a701564ca5),
            (1205, 0x9c57b8bc3a92b972),
            (659, 0x4f2d6ba933dcf312),
            (1273, 0x1854344b36bc623f),
            (733, 0xa9485d73ec34e854),
            (951, 0x4166f6430991a254),
        ],
    );
}

/// Multi-IDR streams: the first IDR access unit of an all-intra CAVLC
/// stream, and the first IDR + P of a CABAC stream, as (length,
/// digest) pairs. The second IDR onwards carries the rotated
/// `idr_pic_id` (§7.4.3) and is covered by `integration_idr_pic_id`.
const MULTI_PINS: [(usize, u64); 3] = [
    (760, 0x35a5a528bea68dc7),
    (658, 0x575f8149fb119709),
    (358, 0x4ce51d28fb64e39b),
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
