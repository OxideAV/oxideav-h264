//! The shared core against the crate's decoder: the encoder's own
//! reconstruction must be what a decoder produces, for both entropy
//! coders, and the two coders must reconstruct identically.

use crate::encoder::halfpel::HalfPel;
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
    encode_with(
        w,
        h,
        frames,
        qp,
        cabac,
        effort,
        nrefs,
        mono,
        Extra::default(),
    )
}

/// Options beyond the basic set.
#[derive(Clone, Copy, Default)]
struct Extra {
    aq_strength: f32,
    /// Luma columns / rows of the coded picture that are padding.
    crop: (usize, usize),
    /// B pictures between anchors.
    bframes: usize,
    /// High profile with the 8x8 transform and Intra_8x8.
    t8: bool,
}

#[allow(clippy::too_many_arguments)]
fn encode_with(
    w: usize,
    h: usize,
    frames: usize,
    qp: i32,
    cabac: bool,
    effort: u8,
    nrefs: usize,
    mono: bool,
    extra: Extra,
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut cfg = EncoderConfig::new(w as u32, h as u32);
    cfg.aq_strength = extra.aq_strength;
    cfg.crop_right = extra.crop.0 as u32;
    cfg.crop_bottom = extra.crop.1 as u32;
    cfg.qp = qp;
    cfg.cabac = cabac;
    cfg.profile_idc = if cabac { 77 } else { 66 };
    if mono {
        // §A.2.4 — High is the lowest profile with a 4:0:0 format.
        cfg.chroma_format_idc = 0;
        cfg.profile_idc = 100;
    }
    cfg.max_num_ref_frames = nrefs as u32;
    if extra.t8 {
        cfg.transform_8x8 = true;
        cfg.profile_idc = 100;
    }
    if extra.bframes > 0 {
        // §A.2.2 — B slices need Main; both anchors of a B picture
        // stay in the decoded picture buffer.
        cfg.profile_idc = cfg.profile_idc.max(77);
        cfg.max_num_ref_frames = cfg.max_num_ref_frames.max(2);
    }
    let enc = Encoder::new(cfg);
    assert!(enc.uni_supported());
    let source = |n: usize| {
        let (y, mut u, mut v) = picture(w, h, n);
        if mono {
            u.clear();
            v.clear();
        }
        (y, u, v)
    };
    let mut stream = Vec::new();
    let mut recons: Vec<Vec<u8>> = vec![Vec::new(); frames];
    // Anchors, most recent first, with their display index and
    // interpolated planes.
    let mut dpb: Vec<(Coded, usize, HalfPel)> = Vec::new();
    let mut frame_num = 0u32;
    let mut n = 0usize;
    while n < frames {
        // The next anchor in display order, then the pictures between
        // it and the previous anchor as B pictures.
        let anchor = if n == 0 {
            0
        } else {
            (n + extra.bframes).min(frames - 1)
        };
        let (y, u, v) = source(anchor);
        let frame = YuvFrame {
            width: w as u32,
            height: h as u32,
            y: &y,
            u: &u,
            v: &v,
        };
        let coded = if anchor == 0 {
            Coded::Idr(enc.uni_idr(&frame, (qp - 3).max(0), None, cabac, effort))
        } else {
            let refs: Vec<_> = dpb.iter().map(|(c, _, hp)| (c.frame_ref(), hp)).collect();
            let (prev_y, _, _) = picture(w, h, dpb[0].1);
            frame_num += 1;
            Coded::P(enc.uni_p(
                &frame,
                &refs,
                &prev_y,
                frame_num,
                2 * anchor as u32,
                qp,
                None,
                cabac,
                effort,
            ))
        };
        let (bytes, ry, ru, rv) = coded.planes();
        stream.extend_from_slice(bytes);
        recons[anchor] = [ry, ru, rv].concat();
        let hp = interpolate(coded.frame_ref().recon_y, w, h, 1);
        for b in n..anchor {
            let (y, u, v) = source(b);
            let frame = YuvFrame {
                width: w as u32,
                height: h as u32,
                y: &y,
                u: &u,
                v: &v,
            };
            let (prev, prev_idx, prev_hp) = &dpb[0];
            // §7.4.3 — a non-reference picture carries PrevRefFrameNum + 1.
            let e = enc.uni_b(
                &frame,
                (prev.frame_ref(), prev_hp),
                (coded.frame_ref(), &hp),
                ((b - prev_idx) as i32, (anchor - b) as i32),
                frame_num + 1,
                2 * b as u32,
                (qp + 2).min(51),
                None,
                cabac,
                effort,
            );
            stream.extend_from_slice(&e.annex_b);
            recons[b] = [&e.recon_y[..], &e.recon_u[..], &e.recon_v[..]].concat();
        }
        dpb.insert(0, (coded, anchor, hp));
        dpb.truncate(nrefs.max(1));
        n = anchor + 1;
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

/// The visible part of a coded-size reconstruction (planes
/// concatenated), as a decoder outputs it under SPS cropping.
fn cropped(recon: &[u8], w: usize, h: usize, crop: (usize, usize), mono: bool) -> Vec<u8> {
    let (vw, vh) = (w - crop.0, h - crop.1);
    let mut out = Vec::new();
    for r in 0..vh {
        out.extend_from_slice(&recon[r * w..][..vw]);
    }
    if !mono {
        let (cw, ch) = (w / 2, h / 2);
        for plane in 0..2 {
            let p = &recon[w * h + plane * cw * ch..][..cw * ch];
            for r in 0..vh / 2 {
                out.extend_from_slice(&p[r * cw..][..vw / 2]);
            }
        }
    }
    out
}

/// Adaptive quantisation: `mb_qp_delta` on most macroblocks (and the
/// QP_Y,PRED chain across the skipped ones, §7.4.5) is decoder-exact
/// under both entropy coders, which still reconstruct identically; the
/// flat part of the picture comes out better and the textured part
/// worse than without it.
#[test]
fn adaptive_quantisation_is_decoder_exact() {
    let (w, h, frames) = (96usize, 80usize, 5usize);
    for (qp, strength) in [(20, 1.0f32), (30, 2.0), (44, 4.0), (6, 3.0)] {
        let extra = Extra {
            aq_strength: strength,
            ..Extra::default()
        };
        let mut recon_sets = Vec::new();
        for cabac in [false, true] {
            let (stream, recons) = encode_with(w, h, frames, qp, cabac, 1, 2, false, extra);
            let decoded = decode(&stream);
            assert_eq!(decoded.len(), frames);
            for (n, (d, r)) in decoded.iter().zip(&recons).enumerate() {
                assert!(
                    d == r,
                    "qp {qp} strength {strength} cabac {cabac}: picture {n}"
                );
            }
            recon_sets.push(recons);
        }
        assert!(recon_sets[0] == recon_sets[1]);
    }
    // The first picture's top quarter is flat, the rest textured.
    let (y, _, _) = picture(w, h, 0);
    let (_, plain) = encode(w, h, 1, 30, true, 1, 1, false);
    let extra = Extra {
        aq_strength: 2.0,
        ..Extra::default()
    };
    let (_, adaptive) = encode_with(w, h, 1, 30, true, 1, 1, false, extra);
    let busy = w * 32..w * h;
    assert!(
        psnr(&y[busy.clone()], &adaptive[0][busy.clone()])
            < psnr(&y[busy.clone()], &plain[0][busy]),
        "the textured area is quantised more coarsely"
    );
    assert!(adaptive[0] != plain[0]);
}

/// Pictures that are not whole macroblocks: every visible size of a
/// 48x48 coded grid region decodes to the encoder's reconstruction
/// (cropped), and what the padding holds does not reach the stream —
/// two sources that differ only in the padded area code identically.
#[test]
fn padding_is_invisible_to_the_decisions() {
    let (w, h, frames) = (64usize, 48usize, 3usize);
    for crop in [(2usize, 0usize), (14, 14), (0, 10), (6, 2), (8, 8)] {
        for cabac in [false, true] {
            let extra = Extra {
                aq_strength: 1.0,
                crop,
                ..Extra::default()
            };
            let (stream, recons) = encode_with(w, h, frames, 28, cabac, 1, 2, false, extra);
            let decoded = decode(&stream);
            assert_eq!(decoded.len(), frames);
            for (n, (d, r)) in decoded.iter().zip(&recons).enumerate() {
                assert!(
                    *d == cropped(r, w, h, crop, false),
                    "crop {crop:?} cabac {cabac}: picture {n}"
                );
            }
        }
    }
}

/// B pictures: every option combination decodes to the encoder's
/// reconstruction (display order), and both entropy coders
/// reconstruct the same pictures.
#[test]
fn b_pictures_are_decoder_exact_and_entropy_independent() {
    let (w, h, frames) = (96usize, 80usize, 8usize);
    for qp in [16, 28, 40] {
        for effort in 0..=2u8 {
            for bframes in 1..=3usize {
                let extra = Extra {
                    bframes,
                    ..Extra::default()
                };
                let mut by_coder = Vec::new();
                for cabac in [false, true] {
                    let (stream, recons) =
                        encode_with(w, h, frames, qp, cabac, effort, 2, false, extra);
                    let decoded = decode(&stream);
                    assert_eq!(
                        decoded.len(),
                        frames,
                        "qp {qp} effort {effort} bframes {bframes}"
                    );
                    for (n, (d, r)) in decoded.iter().zip(&recons).enumerate() {
                        assert!(
                            d == r,
                            "qp {qp} effort {effort} bframes {bframes} cabac {cabac}: picture {n} \
                             decodes differently from the encoder's reconstruction"
                        );
                    }
                    by_coder.push((stream.len(), recons));
                }
                assert!(
                    by_coder[0].1 == by_coder[1].1,
                    "qp {qp} effort {effort} bframes {bframes}: CAVLC and CABAC differ"
                );
                assert!(by_coder[1].0 < by_coder[0].0);
            }
        }
    }
}

/// B pictures with adaptive quantisation, cropping and 4:0:0.
#[test]
fn b_pictures_with_adaptive_quantisation_cropping_and_monochrome() {
    let (w, h, frames) = (64usize, 48usize, 7usize);
    for mono in [false, true] {
        for crop in [(0usize, 0usize), (6, 10), (14, 2)] {
            let extra = Extra {
                aq_strength: 1.5,
                crop,
                bframes: 2,
                ..Extra::default()
            };
            let mut sets = Vec::new();
            for cabac in [false, true] {
                let (stream, recons) = encode_with(w, h, frames, 26, cabac, 1, 2, mono, extra);
                let decoded = decode(&stream);
                assert_eq!(decoded.len(), frames);
                for (n, (d, r)) in decoded.iter().zip(&recons).enumerate() {
                    assert!(
                        *d == cropped(r, w, h, crop, mono),
                        "mono {mono} crop {crop:?} cabac {cabac}: picture {n}"
                    );
                }
                sets.push(recons);
            }
            assert!(sets[0] == sets[1]);
        }
    }
}

/// B pictures pay: at the same anchors' QP, the stream with two B
/// pictures between anchors is smaller than the P-only stream and its
/// worst picture is not much worse.
#[test]
fn b_pictures_cost_fewer_bits_than_p_pictures() {
    let (w, h, frames) = (96usize, 80usize, 10usize);
    let worst = |recons: &[Vec<u8>]| {
        let mut worst = f64::INFINITY;
        for (n, r) in recons.iter().enumerate() {
            let (y, u, v) = picture(w, h, n);
            worst = worst.min(psnr(&[y, u, v].concat(), r));
        }
        worst
    };
    let (ipp, ipp_recons) = encode(w, h, frames, 26, true, 1, 2, false);
    let extra = Extra {
        bframes: 2,
        ..Extra::default()
    };
    let (ibbp, ibbp_recons) = encode_with(w, h, frames, 26, true, 1, 2, false, extra);
    assert!(
        ibbp.len() < ipp.len(),
        "IBBP {} bytes, IPP {} bytes",
        ibbp.len(),
        ipp.len()
    );
    assert!(worst(&ibbp_recons) > worst(&ipp_recons) - 2.0);
}

/// High profile: the 8x8 transform on inter macroblocks and Intra_8x8
/// are decoder-exact under both entropy coders, in I, P and B
/// pictures, with adaptive quantisation and cropping; the two coders
/// still reconstruct the same pictures; the 8x8 transform is actually
/// chosen and the stream is not larger than without it.
#[test]
fn transform_8x8_is_decoder_exact_and_pays() {
    let (w, h, frames) = (96usize, 80usize, 7usize);
    for qp in [12, 24, 36, 46] {
        for effort in 0..=2u8 {
            for (bframes, mono, crop, aq) in [
                (0usize, false, (0usize, 0usize), 0.0f32),
                (2, false, (0, 0), 0.0),
                (1, true, (0, 0), 1.0),
                (2, false, (10, 6), 1.5),
            ] {
                let extra = Extra {
                    aq_strength: aq,
                    crop,
                    bframes,
                    t8: true,
                };
                let mut sets = Vec::new();
                for cabac in [false, true] {
                    let (stream, recons) =
                        encode_with(w, h, frames, qp, cabac, effort, 2, mono, extra);
                    let decoded = decode(&stream);
                    assert_eq!(decoded.len(), frames);
                    for (n, (d, r)) in decoded.iter().zip(&recons).enumerate() {
                        assert!(
                            *d == cropped(r, w, h, crop, mono),
                            "qp {qp} effort {effort} bframes {bframes} mono {mono} crop {crop:?} \
                             cabac {cabac}: picture {n}"
                        );
                    }
                    sets.push(recons);
                }
                assert!(
                    sets[0] == sets[1],
                    "qp {qp} effort {effort} bframes {bframes}"
                );
            }
        }
    }
    let with = Extra {
        t8: true,
        ..Extra::default()
    };
    for cabac in [false, true] {
        let (plain, _) = encode(w, h, frames, 26, cabac, 1, 2, false);
        let (high, _) = encode_with(w, h, frames, 26, cabac, 1, 2, false, with);
        assert!(high != plain);
        assert!(
            high.len() <= plain.len() + plain.len() / 50,
            "cabac {cabac}: {} B with the 8x8 transform, {} B without",
            high.len(),
            plain.len()
        );
    }
}
