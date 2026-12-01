// Picture-size sweep of the registry encoder (local measurement tool).
//
// For every size in a list and every pixel format / option set it
// encodes a few synthetic pictures, decodes the stream with this
// crate's decoder and with a black-box decoder
// (`ffmpeg -i s.h264 -f rawvideo -pix_fmt <native> out.yuv`), and
// requires: the decoded size is the visible size, both decodes are
// byte-identical, and the luma PSNR against the source is sane.
//
// Usage: size_sweep <work dir> [--max N] [--extra WxH,WxH..] [--no-tools]
//                   [--fmt name,..] [key=value ...]
use oxideav_core::Decoder as _;
use oxideav_core::{
    CodecId, CodecParameters, Error, Frame, Packet, PixelFormat, Rational, TimeBase, VideoFrame,
    VideoPlane,
};
use std::path::Path;
use std::process::Command;

#[derive(Clone, Copy)]
struct Fmt {
    name: &'static str,
    pf: PixelFormat,
    tool: &'static str,
    cf: u32,
    bd: u32,
}

const FORMATS: &[Fmt] = &[
    Fmt {
        name: "420p8",
        pf: PixelFormat::Yuv420P,
        tool: "yuv420p",
        cf: 1,
        bd: 8,
    },
    Fmt {
        name: "gray8",
        pf: PixelFormat::Gray8,
        tool: "yuv420p",
        cf: 0,
        bd: 8,
    },
    Fmt {
        name: "422p8",
        pf: PixelFormat::Yuv422P,
        tool: "yuv422p",
        cf: 2,
        bd: 8,
    },
    Fmt {
        name: "444p8",
        pf: PixelFormat::Yuv444P,
        tool: "yuv444p",
        cf: 3,
        bd: 8,
    },
    Fmt {
        name: "420p10",
        pf: PixelFormat::Yuv420P10Le,
        tool: "yuv420p10le",
        cf: 1,
        bd: 10,
    },
    Fmt {
        name: "422p10",
        pf: PixelFormat::Yuv422P10Le,
        tool: "yuv422p10le",
        cf: 2,
        bd: 10,
    },
    Fmt {
        name: "444p10",
        pf: PixelFormat::Yuv444P10Le,
        tool: "yuv444p10le",
        cf: 3,
        bd: 10,
    },
    Fmt {
        name: "gray10",
        pf: PixelFormat::Gray10Le,
        tool: "yuv420p10le",
        cf: 0,
        bd: 10,
    },
    Fmt {
        name: "420p12",
        pf: PixelFormat::Yuv420P12Le,
        tool: "yuv420p12le",
        cf: 1,
        bd: 12,
    },
    Fmt {
        name: "444p12",
        pf: PixelFormat::Yuv444P12Le,
        tool: "yuv444p12le",
        cf: 3,
        bd: 12,
    },
];

fn chroma_dims(cf: u32, w: usize, h: usize) -> (usize, usize) {
    match cf {
        0 => (0, 0),
        1 => (w / 2, h / 2),
        2 => (w / 2, h),
        _ => (w, h),
    }
}

/// Moving synthetic picture: gradient + texture + a moving square.
fn planes(f: Fmt, w: usize, h: usize, n: usize) -> Vec<Vec<u16>> {
    let max = (1u32 << f.bd) - 1;
    let gen_plane = |pw: usize, ph: usize, seed: usize, scale: usize| -> Vec<u16> {
        let mut p = Vec::with_capacity(pw * ph);
        for y in 0..ph {
            for x in 0..pw {
                let (xs, ys) = (x * scale + 2 * n, y * scale + n);
                let mut v = (xs * 3 + ys * 2 + seed * 40) % 256;
                v = (v + ((xs / 5) ^ (ys / 3)) * 7 % 48) % 256;
                if (xs / 8 + ys / 8) % 5 == 0 {
                    v = 255 - v;
                }
                p.push((v as u32 * max / 255) as u16);
            }
        }
        p
    };
    let (cw, ch) = chroma_dims(f.cf, w, h);
    let mut out = vec![gen_plane(w, h, 0, 1)];
    if f.cf != 0 {
        let sc = if f.cf == 3 { 1 } else { 2 };
        out.push(gen_plane(cw, ch, 1, sc));
        out.push(gen_plane(cw, ch, 2, sc));
    }
    out
}

fn to_bytes(p: &[u16], wide: bool) -> Vec<u8> {
    if wide {
        p.iter().flat_map(|s| s.to_le_bytes()).collect()
    } else {
        p.iter().map(|&s| s as u8).collect()
    }
}

fn encode(
    f: Fmt,
    w: usize,
    h: usize,
    frames: usize,
    opts: &[(String, String)],
) -> Result<(Vec<u8>, CodecParameters), Error> {
    let mut params = CodecParameters::video(CodecId::new("h264"));
    params.width = Some(w as u32);
    params.height = Some(h as u32);
    params.pixel_format = Some(f.pf);
    params.frame_rate = Some(Rational::new(25, 1));
    let mut options = oxideav_core::CodecOptions::new();
    for (k, v) in opts {
        options = options.set(k, v);
    }
    params.options = options;
    let mut enc = oxideav_h264::h264_encoder::make_encoder(&params)?;
    let out_params = enc.output_params().clone();
    let mut stream = Vec::new();
    let drain = |enc: &mut dyn oxideav_core::Encoder, stream: &mut Vec<u8>| {
        while let Ok(p) = enc.receive_packet() {
            stream.extend_from_slice(&p.data);
        }
    };
    let wide = f.bd > 8;
    let (cw, _) = chroma_dims(f.cf, w, h);
    for n in 0..frames {
        let ps = planes(f, w, h, n);
        let bpp = if wide { 2 } else { 1 };
        let mut vp = vec![VideoPlane {
            stride: w * bpp,
            data: to_bytes(&ps[0], wide),
        }];
        for p in &ps[1..] {
            vp.push(VideoPlane {
                stride: cw * bpp,
                data: to_bytes(p, wide),
            });
        }
        enc.send_frame(&Frame::Video(VideoFrame {
            pts: Some(n as i64),
            planes: vp,
        }))?;
        drain(&mut *enc, &mut stream);
    }
    enc.flush()?;
    drain(&mut *enc, &mut stream);
    Ok((stream, out_params))
}

fn decode_ours(stream: &[u8]) -> Result<Vec<u8>, String> {
    let mut dec = oxideav_h264::h264_decoder::H264CodecDecoder::new(CodecId::new("h264"));
    let pkt = Packet::new(0, TimeBase::new(1, 25), stream.to_vec()).with_pts(0);
    dec.send_packet(&pkt).map_err(|e| format!("{e:?}"))?;
    dec.flush().map_err(|e| format!("{e:?}"))?;
    let mut out = Vec::new();
    loop {
        match dec.receive_frame() {
            Ok(Frame::Video(vf)) => {
                for plane in &vf.planes {
                    out.extend_from_slice(&plane.data);
                }
            }
            Ok(_) => continue,
            Err(Error::NeedMore) | Err(Error::Eof) => break,
            Err(e) => return Err(format!("{e:?}")),
        }
    }
    Ok(out)
}

fn decode_tool(stream: &Path, yuv: &Path, pix: &str) -> Result<Vec<u8>, String> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(stream)
        .args(["-f", "rawvideo", "-pix_fmt", pix])
        .arg(yuv)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() || !out.stderr.is_empty() {
        return Err(String::from_utf8_lossy(&out.stderr).to_string());
    }
    std::fs::read(yuv).map_err(|e| e.to_string())
}

fn main() {
    let mut it = std::env::args().skip(1);
    let work = std::path::PathBuf::from(it.next().expect("work dir"));
    let mut max = 33usize;
    let mut extra: Vec<(usize, usize)> = Vec::new();
    let mut tools = true;
    let mut fmts: Option<Vec<String>> = None;
    let mut opts: Vec<(String, String)> = Vec::new();
    let mut frames = 4usize;
    while let Some(a) = it.next() {
        match a.as_str() {
            "--max" => max = it.next().unwrap().parse().unwrap(),
            "--frames" => frames = it.next().unwrap().parse().unwrap(),
            "--no-tools" => tools = false,
            "--fmt" => fmts = Some(it.next().unwrap().split(',').map(String::from).collect()),
            "--extra" => {
                for s in it.next().unwrap().split(',') {
                    let (w, h) = s.split_once('x').unwrap();
                    extra.push((w.parse().unwrap(), h.parse().unwrap()));
                }
            }
            kv => {
                let (k, v) = kv.split_once('=').expect("key=value");
                opts.push((k.to_string(), v.to_string()));
            }
        }
    }
    let mut sizes: Vec<(usize, usize)> = Vec::new();
    for h in 1..=max {
        for w in 1..=max {
            sizes.push((w, h));
        }
    }
    sizes.extend(extra);
    let tag: String = opts.iter().map(|(k, v)| format!("_{k}{v}")).collect();
    for f in FORMATS {
        if let Some(l) = &fmts
            && !l.iter().any(|n| n == f.name)
        {
            continue;
        }
        let (mut pass, mut fail, mut refused) = (0usize, 0usize, 0usize);
        let mut min_psnr = f64::INFINITY;
        for &(w, h) in &sizes {
            let (cw, ch) = chroma_dims(f.cf, w, h);
            let bpp = if f.bd > 8 { 2 } else { 1 };
            let on_grid = match f.cf {
                1 => w % 2 == 0 && h % 2 == 0,
                2 => w % 2 == 0,
                _ => true,
            };
            let (stream, op) = match encode(*f, w, h, frames, &opts) {
                Ok(s) => s,
                Err(e) => {
                    if on_grid {
                        fail += 1;
                        println!("FAIL {} {w}x{h}{tag}: encoder refused: {e}", f.name);
                    } else {
                        refused += 1;
                    }
                    continue;
                }
            };
            let mut why = Vec::new();
            if (op.width, op.height) != (Some(w as u32), Some(h as u32)) {
                why.push(format!("output_params {:?} x {:?}", op.width, op.height));
            }
            let frame_len = (w * h + 2 * cw * ch) * bpp;
            let ours = match decode_ours(&stream) {
                Ok(o) => o,
                Err(e) => {
                    why.push(format!("own decode: {e}"));
                    Vec::new()
                }
            };
            if ours.len() != frame_len * frames {
                why.push(format!(
                    "own decode {} bytes, want {}",
                    ours.len(),
                    frame_len * frames
                ));
            } else {
                // Luma PSNR over all frames.
                let mut sse = 0f64;
                for n in 0..frames {
                    let src = to_bytes(&planes(*f, w, h, n)[0], f.bd > 8);
                    let d = &ours[n * frame_len..][..w * h * bpp];
                    if bpp == 1 {
                        sse += src
                            .iter()
                            .zip(d)
                            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                            .sum::<f64>();
                    } else {
                        for (a, b) in src.as_chunks::<2>().0.iter().zip(d.as_chunks::<2>().0) {
                            let a = u16::from_le_bytes([a[0], a[1]]);
                            let b = u16::from_le_bytes([b[0], b[1]]);
                            sse += (f64::from(a) - f64::from(b)).powi(2);
                        }
                    }
                }
                let peak = f64::from((1u32 << f.bd) - 1);
                let psnr = if sse == 0.0 {
                    99.0
                } else {
                    10.0 * (peak * peak * (frames * w * h) as f64 / sse).log10()
                };
                min_psnr = min_psnr.min(psnr);
                if psnr < 26.0 {
                    why.push(format!("luma PSNR {psnr:.2}"));
                }
            }
            if tools {
                let sp = work.join("sweep.h264");
                std::fs::write(&sp, &stream).unwrap();
                match decode_tool(&sp, &work.join("sweep.yuv"), f.tool) {
                    Ok(mut t) => {
                        if f.cf == 0 {
                            // The tool hands 4:0:0 out with grey chroma
                            // planes: keep the luma of each frame.
                            let cl = w.div_ceil(2) * h.div_ceil(2) * bpp;
                            let fl = w * h * bpp + 2 * cl;
                            t = t
                                .chunks(fl)
                                .flat_map(|c| c[..(w * h * bpp).min(c.len())].to_vec())
                                .collect();
                        }
                        if t != ours {
                            why.push(format!(
                                "tool decode differs ({} vs {} bytes)",
                                t.len(),
                                ours.len()
                            ));
                        }
                    }
                    Err(e) => why.push(format!("tool decode: {}", e.trim())),
                }
            }
            if why.is_empty() {
                pass += 1;
            } else {
                fail += 1;
                println!("FAIL {} {w}x{h}{tag}: {}", f.name, why.join("; "));
            }
        }
        println!(
            "{}{tag}: pass {pass} fail {fail} refused-off-grid {refused} min-luma-psnr {min_psnr:.2}",
            f.name
        );
    }
}
