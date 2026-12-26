//! A NAL unit the decoding process does not need must not take the
//! slices of its access unit down with it when it is malformed
//! (§7.4.1, Annex D): players meet broken SEI messages, empty units and
//! padded samples in files that otherwise decode.
#![cfg(feature = "registry")]

use oxideav_core::Decoder as _;
use oxideav_core::{CodecId, CodecParameters, Frame, Packet, TimeBase};
use oxideav_h264::encoder::{Encoder, EncoderConfig, YuvFrame};
use oxideav_h264::h264_decoder::{H264CodecDecoder, make_decoder};
use oxideav_h264::nal::AnnexBSplitter;

const W: u32 = 32;
const H: u32 = 32;

/// One IDR picture as NAL units (SPS, PPS, slice).
fn idr_nals() -> Vec<Vec<u8>> {
    let y: Vec<u8> = (0..W * H).map(|i| (i * 7 % 200) as u8 + 20).collect();
    let c = vec![128u8; (W * H / 4) as usize];
    let frame = YuvFrame::new(W, H, &y, &c, &c);
    let stream = Encoder::new(EncoderConfig::new(W, H))
        .encode_idr(&frame)
        .annex_b;
    AnnexBSplitter::new(&stream).map(<[u8]>::to_vec).collect()
}

/// Decode `nals` sent as one packet and return the pictures' samples.
fn decode(nals: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut stream = Vec::new();
    for nal in nals {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(nal);
    }
    let mut dec = H264CodecDecoder::new(CodecId::new("h264"));
    dec.send_packet(&Packet::new(0, TimeBase::new(1, 25), stream))
        .expect("the slices are intact");
    dec.flush().expect("flush");
    let mut out = Vec::new();
    while let Ok(Frame::Video(v)) = dec.receive_frame() {
        out.push(
            v.image_planes()
                .iter()
                .flat_map(|p| p.data.clone())
                .collect(),
        );
    }
    out
}

#[test]
fn malformed_dispensable_units_do_not_cost_the_picture() {
    let nals = idr_nals();
    let clean = decode(&nals);
    assert_eq!(clean.len(), 1);
    let broken: [(&str, &[u8]); 4] = [
        // payloadType 4, payloadSize 200, three bytes of it present.
        ("SEI running past its end", &[0x06, 4, 200, 1, 2, 3]),
        // No 0xFF run / stop bit at all.
        ("filler with a stray byte", &[0x0C, 0x12, 0x34]),
        // forbidden_zero_bit set on an SEI.
        ("SEI with a damaged header", &[0x86, 5, 1, 0, 0x80]),
        ("empty delimiter", &[0x09]),
    ];
    for (what, nal) in broken {
        let mut damaged = nals.clone();
        // Between the parameter sets and the slice.
        damaged.insert(nals.len() - 1, nal.to_vec());
        assert_eq!(decode(&damaged), clean, "{what}");
    }
}

/// The same through `avcC` framing, where a broken writer can also
/// leave a unit of length 0 or zero bytes after the last unit.
#[test]
fn empty_units_and_padding_in_length_prefixed_samples_are_skipped() {
    let nals = idr_nals();
    let clean = decode(&nals);
    let (sps, pps, slice) = (&nals[0], &nals[1], &nals[2]);
    let mut avcc = vec![1, sps[1], sps[2], sps[3], 0xFF, 0xE1];
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(pps);

    let mut params = CodecParameters::video(CodecId::new("h264"));
    params.extradata = avcc;
    let mut unit = (slice.len() as u32).to_be_bytes().to_vec();
    unit.extend_from_slice(slice);
    let samples = [
        ("plain", unit.clone()),
        ("empty unit first", [&[0u8; 4][..], &unit].concat()),
        ("three bytes of padding", [&unit[..], &[0u8; 3]].concat()),
        ("eight bytes of padding", [&unit[..], &[0u8; 8]].concat()),
    ];
    for (what, sample) in samples {
        let mut dec = make_decoder(&params).expect("avcC");
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 25), sample))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        dec.flush().expect("flush");
        let mut out: Vec<Vec<u8>> = Vec::new();
        while let Ok(Frame::Video(v)) = dec.receive_frame() {
            out.push(
                v.image_planes()
                    .iter()
                    .flat_map(|p| p.data.clone())
                    .collect(),
            );
        }
        assert_eq!(out, clean, "{what}");
    }
    // Padding is zero; anything else there is still reported.
    let mut dec = make_decoder(&params).expect("avcC");
    let torn = [&unit[..], &[1, 2]].concat();
    assert!(
        dec.send_packet(&Packet::new(0, TimeBase::new(1, 25), torn))
            .is_err()
    );
}
