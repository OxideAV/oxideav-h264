//! The shared core against the crate's decoder: the encoder's own
//! reconstruction must be what a decoder produces, for both entropy
//! coders, and the two coders must reconstruct identically.

use crate::encoder::uni::picture::interpolate;
use crate::encoder::{EncodedFrameRef, EncodedIdr, EncodedP, Encoder, EncoderConfig, YuvFrame};
use crate::h264_decoder::H264CodecDecoder;
use oxideav_core::Decoder as _;
use oxideav_core::{CodecId, Error, Frame, Packet, TimeBase};

/// A picture of the test clip: textured background panning by a
/// fractional amount per frame, a block moving the other way, a flat
/// area, and chroma gradients.
fn picture(w: usize, h: usize, n: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let tex = |x: i64, y: i64| -> i64 {
        let a = ((x * 7 + y * 13) % 61) - 30;
        let b = ((x / 3) * (y / 5) % 23) - 11;
        120 + a + 2 * b
    };
    let mut y = vec![0u8; w * h];
    for j in 0..h {
        for i in 0..w {
            // Background: 1.5 samples per frame to the right (the
            // odd frames need half-sample prediction).
            let s2 = 2 * i as i64 - 3 * n as i64;
            let v = if j < h / 4 {
                64
            } else if s2 & 1 == 0 {
                tex(s2 / 2, j as i64)
            } else {
                (tex(s2 >> 1, j as i64) + tex((s2 >> 1) + 1, j as i64) + 1) / 2
            };
            y[j * w + i] = v.clamp(0, 255) as u8;
        }
    }
    // A 24x24 object moving 3 samples left, 2 down per frame.
    let (ox, oy) = (w as i64 - 30 - 3 * n as i64, 20 + 2 * n as i64);
    for j in 0..24i64 {
        for i in 0..24i64 {
            let (x, yy) = (ox + i, oy + j);
            if x >= 0 && yy >= 0 && (x as usize) < w && (yy as usize) < h {
                y[yy as usize * w + x as usize] = (40 + ((i * 9 + j * 5) % 150)) as u8;
            }
        }
    }
    let (cw, ch) = (w / 2, h / 2);
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for j in 0..ch {
        for i in 0..cw {
            u[j * cw + i] = (90 + ((i + 2 * n) % 70)) as u8;
            v[j * cw + i] = (110 + ((j * 2 + i / 3 + n) % 60)) as u8;
        }
    }
    (y, u, v)
}

enum Coded {
    Idr(EncodedIdr),
    P(EncodedP),
}

impl Coded {
    fn frame_ref(&self) -> EncodedFrameRef<'_> {
        match self {
            Coded::Idr(e) => EncodedFrameRef::from(e),
            Coded::P(e) => EncodedFrameRef::from(e),
        }
    }
    fn planes(&self) -> (&[u8], &[u8], &[u8], &[u8]) {
        match self {
            Coded::Idr(e) => (&e.annex_b, &e.recon_y, &e.recon_u, &e.recon_v),
            Coded::P(e) => (&e.annex_b, &e.recon_y, &e.recon_u, &e.recon_v),
        }
    }
}

/// Encode `frames` pictures (IDR + P chain); returns the stream and
/// every picture's reconstruction (Y, U, V concatenated).
#[allow(clippy::too_many_arguments)]
fn encode(
    w: usize,
    h: usize,
    frames: usize,
    qp: i32,
    cabac: bool,
    effort: u8,
    nrefs: usize,
    mono: bool,
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut cfg = EncoderConfig::new(w as u32, h as u32);
    cfg.qp = qp;
    cfg.cabac = cabac;
    cfg.profile_idc = if cabac { 77 } else { 66 };
    if mono {
        // §A.2.4 — High is the lowest profile with a 4:0:0 format.
        cfg.chroma_format_idc = 0;
        cfg.profile_idc = 100;
    }
    cfg.max_num_ref_frames = nrefs as u32;
    let enc = Encoder::new(cfg);
    assert!(enc.uni_supported());
    let mut stream = Vec::new();
    let mut recons = Vec::new();
    // Most recent first.
    let mut dpb: Vec<Coded> = Vec::new();
    for n in 0..frames {
        let (y, mut u, mut v) = picture(w, h, n);
        if mono {
            u.clear();
            v.clear();
        }
        let frame = YuvFrame {
            width: w as u32,
            height: h as u32,
            y: &y,
            u: &u,
            v: &v,
        };
        let coded = if n == 0 {
            Coded::Idr(enc.uni_idr(&frame, (qp - 3).max(0), None, cabac, effort))
        } else {
            let planes: Vec<_> = dpb
                .iter()
                .map(|c| interpolate(c.frame_ref().recon_y, w, h, 1))
                .collect();
            let refs: Vec<_> = dpb.iter().map(|c| c.frame_ref()).zip(&planes).collect();
            let (prev_y, _, _) = picture(w, h, n - 1);
            Coded::P(enc.uni_p(
                &frame,
                &refs,
                &prev_y,
                n as u32,
                2 * n as u32,
                qp,
                None,
                cabac,
                effort,
            ))
        };
        let (bytes, ry, ru, rv) = coded.planes();
        stream.extend_from_slice(bytes);
        recons.push([ry, ru, rv].concat());
        dpb.insert(0, coded);
        dpb.truncate(nrefs);
    }
    (stream, recons)
}

fn decode(stream: &[u8]) -> Vec<Vec<u8>> {
    let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
    let pkt = Packet::new(0, TimeBase::new(1, 25), stream.to_vec()).with_pts(0);
    dec.send_packet(&pkt).expect("send_packet");
    dec.flush().expect("flush");
    let mut out = Vec::new();
    loop {
        match dec.receive_frame() {
            Ok(Frame::Video(vf)) => {
                out.push(
                    vf.planes
                        .iter()
                        .flat_map(|p| p.data.iter().copied())
                        .collect(),
                );
            }
            Ok(_) => continue,
            Err(Error::NeedMore) | Err(Error::Eof) => break,
            Err(e) => panic!("receive_frame: {e:?}"),
        }
    }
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

/// Every option combination: the decoder reproduces the encoder's
/// reconstruction of every picture, and CAVLC and CABAC reconstruct
/// the same pictures (the entropy coder takes no part in the
/// decisions).
#[test]
fn reconstruction_is_decoder_exact_and_entropy_independent() {
    let (w, h, frames) = (96usize, 80usize, 6usize);
    for qp in [14, 26, 38] {
        for effort in 0..=2u8 {
            for nrefs in [1usize, 2, 4] {
                let mut by_coder = Vec::new();
                for cabac in [false, true] {
                    let (stream, recons) = encode(w, h, frames, qp, cabac, effort, nrefs, false);
                    let decoded = decode(&stream);
                    assert_eq!(
                        decoded.len(),
                        frames,
                        "qp {qp} effort {effort} refs {nrefs}"
                    );
                    for (n, (d, r)) in decoded.iter().zip(&recons).enumerate() {
                        assert!(
                            d == r,
                            "qp {qp} effort {effort} refs {nrefs} cabac {cabac}: picture {n} \
                             decodes differently from the encoder's reconstruction"
                        );
                    }
                    by_coder.push((stream.len(), recons));
                }
                assert!(
                    by_coder[0].1 == by_coder[1].1,
                    "qp {qp} effort {effort} refs {nrefs}: CAVLC and CABAC reconstructions differ"
                );
                assert!(
                    by_coder[1].0 < by_coder[0].0,
                    "qp {qp} effort {effort} refs {nrefs}: CABAC {} B not below CAVLC {} B",
                    by_coder[1].0,
                    by_coder[0].0
                );
            }
        }
    }
}

/// 4:0:0 (High profile): luma-only macroblock syntax under both
/// entropy coders.
#[test]
fn monochrome_reconstruction_is_decoder_exact() {
    let (w, h, frames) = (96usize, 80usize, 5usize);
    for qp in [18, 30] {
        let mut recon_sets = Vec::new();
        for cabac in [false, true] {
            let (stream, recons) = encode(w, h, frames, qp, cabac, 1, 2, true);
            let decoded = decode(&stream);
            assert_eq!(decoded.len(), frames);
            for (n, (d, r)) in decoded.iter().zip(&recons).enumerate() {
                assert_eq!(r.len(), w * h);
                assert!(d == r, "qp {qp} cabac {cabac}: picture {n}");
            }
            recon_sets.push(recons);
        }
        assert!(recon_sets[0] == recon_sets[1]);
    }
}

/// Efficiency pins on the test clip at QP 26 (default effort, three
/// references, CABAC): quality and size may only move in the good
/// direction without the pin being revisited.
#[test]
fn efficiency_does_not_regress() {
    let (w, h, frames) = (96usize, 80usize, 6usize);
    let (stream, recons) = encode(w, h, frames, 26, true, 1, 3, false);
    let mut worst = f64::INFINITY;
    for (n, r) in recons.iter().enumerate() {
        let (y, u, v) = picture(w, h, n);
        worst = worst.min(psnr(&[y, u, v].concat(), r));
    }
    // Measured: 38.40 dB, 4964 bytes.
    assert!(worst > 38.0, "worst picture PSNR {worst:.2} dB");
    assert!(stream.len() < 5100, "stream of {} bytes", stream.len());
    // More effort and more references never cost quality-per-byte on
    // this clip: the thorough encode is not larger at equal QP.
    let (thorough, _) = encode(w, h, frames, 26, true, 2, 3, false);
    assert!(
        thorough.len() <= stream.len() + stream.len() / 20,
        "effort 2: {} B against {} B",
        thorough.len(),
        stream.len()
    );
    // The fractional pan and the returning background make older
    // reference pictures useful: one reference costs more.
    let (single, _) = encode(w, h, frames, 26, true, 1, 1, false);
    assert!(
        stream.len() < single.len(),
        "three references {} B, one reference {} B",
        stream.len(),
        single.len()
    );
}
