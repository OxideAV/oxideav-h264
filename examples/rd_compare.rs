// Rate-distortion comparison harness (8-bit 4:2:0).
//
// For every QP in a list it encodes a raw clip with this crate's
// registry encoder, decodes the stream with this crate's decoder AND
// with a black-box decoder (`ffmpeg`), requires the two decodes to be
// byte-identical, and measures PSNR against the source. With `--ref`
// it also encodes the clip with a black-box encoder at the same QPs
// (`ffmpeg -c:v libx264 -preset medium -threads 1 -bf <ref-bf> -g <gop> -qp N`,
// or with `--ref-standalone` the stand-alone binary: `x264 --preset medium
// --threads 1 --bframes <ref-bf> --keyint <gop> --min-keyint <gop> --qp N`);
// `--ref-cavlc` adds `-coder 0` / `--no-cabac` to the reference.
// and reports, per QP, the size ratio at equal PSNR plus the
// Bjontegaard delta-rate over the whole QP range.
//
// Usage:
//   rd_compare <clip.yuv> <width> <height> [--qps 16,20,24,28,32,36]
//              [--gop 24] [--fps 24] [--ref | --ref-standalone] [--ref-bf N] [--ref-cavlc] [--work <dir>]
//              [--threads N] [key=value ...]
//
// `key=value` pairs are encoder options (`cabac=true`, `effort=2`, ...).
// PSNR is computed here from the summed squared error of each plane
// over the whole clip; the "avg" column weights the planes by their
// sample counts (4:1:1 for 4:2:0), which is what the black-box tool's
// own `psnr` filter reports as its average.
//
// Luma SSIM (8x8 windows every 4 samples, mean over the clip) is
// reported as `−10·log10(1 − SSIM)`.
//
// Output: one line per QP
//   qp bytes psnr_y psnr_u psnr_v psnr_avg ssim_db sec_per_frame [ref: same columns | ratio]
// then the BD-rate line. External tools are only needed for the
// cross-decode check and `--ref`; with `--no-tools` the harness runs
// tool-free (own decoder only).
use oxideav_core::Decoder as _;
use oxideav_core::{
    CodecId, CodecParameters, Error, Frame, Packet, PixelFormat, Rational, TimeBase, VideoFrame,
    VideoPlane,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

struct Args {
    clip: PathBuf,
    w: usize,
    h: usize,
    qps: Vec<u32>,
    gop: u32,
    fps: u32,
    reference: bool,
    /// Reference encoder run as the stand-alone binary (second
    /// command of the header) instead of the first.
    ref_standalone: bool,
    /// B pictures of the reference encoder.
    ref_bf: u32,
    /// Reference encoder with CAVLC entropy coding.
    ref_cavlc: bool,
    tools: bool,
    work: PathBuf,
    threads: usize,
    options: Vec<(String, String)>,
}

fn parse_args() -> Args {
    let usage = "usage: rd_compare <clip.yuv> <width> <height> [--qps a,b,..] [--gop N] [--fps N] [--ref] [--no-tools] [--work dir] [--threads N] [key=value ...]";
    let mut it = std::env::args().skip(1);
    let clip = PathBuf::from(it.next().expect(usage));
    let w = it.next().expect(usage).parse().expect("width");
    let h = it.next().expect(usage).parse().expect("height");
    let mut a = Args {
        clip,
        w,
        h,
        qps: vec![16, 20, 24, 28, 32, 36],
        gop: 24,
        fps: 24,
        reference: false,
        ref_standalone: false,
        ref_bf: 0,
        ref_cavlc: false,
        tools: true,
        work: std::env::temp_dir(),
        threads: 1,
        options: Vec::new(),
    };
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--qps" => {
                a.qps = it
                    .next()
                    .expect("--qps list")
                    .split(',')
                    .map(|q| q.parse().expect("qp"))
                    .collect();
            }
            "--gop" => a.gop = it.next().expect("--gop N").parse().expect("gop"),
            "--fps" => a.fps = it.next().expect("--fps N").parse().expect("fps"),
            "--ref" => a.reference = true,
            "--ref-standalone" => {
                a.reference = true;
                a.ref_standalone = true;
            }
            "--ref-cavlc" => a.ref_cavlc = true,
            "--ref-bf" => a.ref_bf = it.next().expect("--ref-bf N").parse().expect("bf"),
            "--no-tools" => a.tools = false,
            "--work" => a.work = PathBuf::from(it.next().expect("--work dir")),
            "--threads" => a.threads = it.next().expect("--threads N").parse().expect("threads"),
            kv => {
                let (k, v) = kv.split_once('=').expect(usage);
                a.options.push((k.to_string(), v.to_string()));
            }
        }
    }
    a
}

/// Encode the clip; returns (stream, seconds).
fn encode_ours(a: &Args, src: &[u8], qp: u32) -> (Vec<u8>, f64) {
    let (w, h) = (a.w, a.h);
    let mut params = CodecParameters::video(CodecId::new("h264"));
    params.width = Some(w as u32);
    params.height = Some(h as u32);
    params.pixel_format = Some(PixelFormat::Yuv420P);
    params.frame_rate = Some(Rational::new(i64::from(a.fps), 1));
    let mut options = oxideav_core::CodecOptions::new()
        .set("qp", qp.to_string())
        .set("gop", a.gop.to_string());
    for (k, v) in &a.options {
        options = options.set(k, v);
    }
    params.options = options;
    let mut enc = oxideav_h264::h264_encoder::make_encoder(&params).expect("encoder");
    enc.set_execution_context(&oxideav_core::ExecutionContext::with_threads(a.threads));
    let mut stream = Vec::new();
    let drain = |enc: &mut dyn oxideav_core::Encoder, stream: &mut Vec<u8>| {
        loop {
            match enc.receive_packet() {
                Ok(p) => stream.extend_from_slice(&p.data),
                Err(Error::NeedMore) | Err(Error::Eof) => break,
                Err(e) => panic!("receive_packet: {e}"),
            }
        }
    };
    let frame_len = w * h * 3 / 2;
    let t0 = Instant::now();
    for (n, f) in src.chunks_exact(frame_len).enumerate() {
        let (y, c) = f.split_at(w * h);
        let (u, v) = c.split_at(w * h / 4);
        let plane = |d: &[u8], stride: usize| VideoPlane {
            stride,
            data: d.to_vec(),
        };
        enc.send_frame(&Frame::Video(VideoFrame {
            pts: Some(n as i64),
            planes: vec![plane(y, w), plane(u, w / 2), plane(v, w / 2)],
        }))
        .expect("send_frame");
        drain(&mut *enc, &mut stream);
    }
    enc.flush().expect("flush");
    drain(&mut *enc, &mut stream);
    (stream, t0.elapsed().as_secs_f64())
}

/// Decode an Annex B stream with this crate's decoder into packed
/// planar 4:2:0 bytes.
fn decode_ours(stream: &[u8]) -> Vec<u8> {
    let mut dec = oxideav_h264::h264_decoder::H264CodecDecoder::new(CodecId::new("h264"));
    let pkt = Packet::new(0, TimeBase::new(1, 25), stream.to_vec()).with_pts(0);
    dec.send_packet(&pkt).expect("send_packet");
    dec.flush().expect("flush");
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
            Err(e) => panic!("receive_frame: {e:?}"),
        }
    }
    out
}

fn run(cmd: &mut Command) {
    let out = cmd.output().expect("spawn tool");
    assert!(
        out.status.success(),
        "{cmd:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Decode with the black-box decoder to packed planar 4:2:0.
fn decode_tool(stream_path: &Path, yuv_path: &Path) -> Vec<u8> {
    run(Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(stream_path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
        .arg(yuv_path));
    std::fs::read(yuv_path).expect("read tool decode")
}

fn encode_reference(a: &Args, qp: u32, out: &Path) -> f64 {
    let t0 = Instant::now();
    if a.ref_standalone {
        run(Command::new("x264")
            .args(["--quiet", "--input-res", &format!("{}x{}", a.w, a.h)])
            .args(["--fps", &a.fps.to_string(), "--preset", "medium"])
            .args(["--threads", "1", "--bframes", &a.ref_bf.to_string()])
            .args([
                "--keyint",
                &a.gop.to_string(),
                "--min-keyint",
                &a.gop.to_string(),
            ])
            .args(if a.ref_cavlc {
                &["--no-cabac"][..]
            } else {
                &[]
            })
            .args(["--qp", &qp.to_string(), "-o"])
            .arg(out)
            .arg(&a.clip));
        return t0.elapsed().as_secs_f64();
    }
    run(Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p"])
        .args(["-s", &format!("{}x{}", a.w, a.h), "-r", &a.fps.to_string()])
        .arg("-i")
        .arg(&a.clip)
        .args(["-c:v", "libx264", "-preset", "medium", "-threads", "1"])
        .args(["-bf", &a.ref_bf.to_string(), "-g", &a.gop.to_string()])
        .args(if a.ref_cavlc {
            &["-coder", "0"][..]
        } else {
            &[]
        })
        .args(["-qp", &qp.to_string()])
        .args(["-f", "h264"])
        .arg(out));
    t0.elapsed().as_secs_f64()
}

/// PSNR (Y, U, V, sample-weighted average) of `dec` against `src`.
fn psnr(src: &[u8], dec: &[u8], w: usize, h: usize) -> [f64; 4] {
    let frame_len = w * h * 3 / 2;
    let frames = src.len().min(dec.len()) / frame_len;
    let mut sse = [0u64; 3];
    for f in 0..frames {
        let s = &src[f * frame_len..(f + 1) * frame_len];
        let d = &dec[f * frame_len..(f + 1) * frame_len];
        let bounds = [0, w * h, w * h * 5 / 4, frame_len];
        for p in 0..3 {
            sse[p] += s[bounds[p]..bounds[p + 1]]
                .iter()
                .zip(&d[bounds[p]..bounds[p + 1]])
                .map(|(&x, &y)| {
                    let e = i64::from(x) - i64::from(y);
                    (e * e) as u64
                })
                .sum::<u64>();
        }
    }
    let n_y = (frames * w * h) as f64;
    let db = |sse: f64, n: f64| {
        if sse == 0.0 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 * n / sse).log10()
        }
    };
    [
        db(sse[0] as f64, n_y),
        db(sse[1] as f64, n_y / 4.0),
        db(sse[2] as f64, n_y / 4.0),
        db((sse[0] + sse[1] + sse[2]) as f64, n_y * 1.5),
    ]
}

/// Mean structural similarity of the luma planes of `dec` against
/// `src`: 8x8 windows every 4 samples, uniform weights, the usual
/// constants `C1 = (0.01·255)²`, `C2 = (0.03·255)²`; the mean over all
/// windows of all frames.
fn ssim_luma(src: &[u8], dec: &[u8], w: usize, h: usize) -> f64 {
    let frame_len = w * h * 3 / 2;
    let frames = src.len().min(dec.len()) / frame_len;
    let (c1, c2) = (6.5025f64, 58.5225f64);
    let (mut sum, mut n) = (0f64, 0u64);
    for f in 0..frames {
        let s = &src[f * frame_len..][..w * h];
        let d = &dec[f * frame_len..][..w * h];
        let mut y = 0;
        while y + 8 <= h {
            let mut x = 0;
            while x + 8 <= w {
                let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0u32, 0u32, 0u32, 0u32, 0u32);
                for r in 0..8 {
                    let a = &s[(y + r) * w + x..][..8];
                    let b = &d[(y + r) * w + x..][..8];
                    for c in 0..8 {
                        let (p, q) = (u32::from(a[c]), u32::from(b[c]));
                        sa += p;
                        sb += q;
                        saa += p * p;
                        sbb += q * q;
                        sab += p * q;
                    }
                }
                let (ma, mb) = (f64::from(sa) / 64.0, f64::from(sb) / 64.0);
                let va = f64::from(saa) / 64.0 - ma * ma;
                let vb = f64::from(sbb) / 64.0 - mb * mb;
                let cov = f64::from(sab) / 64.0 - ma * mb;
                sum += ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
                    / ((ma * ma + mb * mb + c1) * (va + vb + c2));
                n += 1;
                x += 4;
            }
            y += 4;
        }
    }
    sum / n.max(1) as f64
}

/// SSIM on a decibel scale: `−10·log10(1 − ssim)`.
fn ssim_db(ssim: f64) -> f64 {
    -10.0 * (1.0 - ssim).max(1e-10).log10()
}

/// Least-squares cubic `y = c0 + c1 x + c2 x^2 + c3 x^3` (falls back
/// to a lower degree when there are fewer than four points).
fn polyfit(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let deg = xs.len().min(4);
    // Normal equations, solved by Gaussian elimination with pivoting.
    let mut m = vec![vec![0.0f64; deg + 1]; deg];
    for (r, row) in m.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate().take(deg) {
            *cell = xs.iter().map(|x| x.powi((r + c) as i32)).sum();
        }
        row[deg] = xs.iter().zip(ys).map(|(x, y)| x.powi(r as i32) * y).sum();
    }
    for i in 0..deg {
        let p = (i..deg)
            .max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))
            .unwrap();
        m.swap(i, p);
        let pivot_row = m[i].clone();
        for (r, row) in m.iter_mut().enumerate() {
            if r != i {
                let f = row[i] / pivot_row[i];
                for (cell, &pv) in row.iter_mut().zip(&pivot_row).skip(i) {
                    *cell -= f * pv;
                }
            }
        }
    }
    (0..deg).map(|i| m[i][deg] / m[i][i]).collect()
}

fn poly_integral(c: &[f64], lo: f64, hi: f64) -> f64 {
    let anti = |x: f64| {
        c.iter()
            .enumerate()
            .map(|(i, &k)| k * x.powi(i as i32 + 1) / (i as f64 + 1.0))
            .sum::<f64>()
    };
    anti(hi) - anti(lo)
}

/// Bjontegaard delta-rate of `test` against `anchor` in percent:
/// the mean log-rate difference over the shared PSNR interval, each
/// curve fitted as a cubic of log-rate in PSNR. PSNR is centred
/// before fitting to keep the normal equations well conditioned.
fn bd_rate(anchor: &[(f64, f64)], test: &[(f64, f64)]) -> f64 {
    let lo = anchor
        .iter()
        .map(|p| p.1)
        .fold(f64::INFINITY, f64::min)
        .max(test.iter().map(|p| p.1).fold(f64::INFINITY, f64::min));
    let hi = anchor
        .iter()
        .map(|p| p.1)
        .fold(f64::NEG_INFINITY, f64::max)
        .min(test.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max));
    if hi <= lo {
        return f64::NAN;
    }
    let mid = 0.5 * (lo + hi);
    let fit = |pts: &[(f64, f64)]| {
        let xs: Vec<f64> = pts.iter().map(|p| p.1 - mid).collect();
        let ys: Vec<f64> = pts.iter().map(|p| p.0.ln()).collect();
        polyfit(&xs, &ys)
    };
    let (ca, ct) = (fit(anchor), fit(test));
    let avg = (poly_integral(&ct, lo - mid, hi - mid) - poly_integral(&ca, lo - mid, hi - mid))
        / (hi - lo);
    (avg.exp() - 1.0) * 100.0
}

/// Anchor bytes at the PSNR `target`, by piecewise-linear
/// interpolation of log-bytes over PSNR (extrapolating the end
/// segments).
fn bytes_at_psnr(curve: &[(f64, f64)], target: f64) -> f64 {
    let mut pts: Vec<(f64, f64)> = curve.iter().map(|&(b, p)| (p, b.ln())).collect();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    if pts.len() < 2 {
        return pts[0].1.exp();
    }
    let mut i = 0;
    while i + 2 < pts.len() && pts[i + 1].0 < target {
        i += 1;
    }
    let (p0, l0) = pts[i];
    let (p1, l1) = pts[i + 1];
    (l0 + (l1 - l0) * (target - p0) / (p1 - p0)).exp()
}

fn main() {
    let a = parse_args();
    let src = std::fs::read(&a.clip).expect("read clip");
    let frames = src.len() / (a.w * a.h * 3 / 2);
    let stem = a.clip.file_stem().unwrap().to_string_lossy().to_string();
    let tag: String = a.options.iter().map(|(k, v)| format!("_{k}{v}")).collect();
    let mut ours = Vec::new();
    let mut anchor = Vec::new();
    let mut ours_ssim = Vec::new();
    let mut anchor_ssim = Vec::new();
    let mut rows = Vec::new();
    for &qp in &a.qps {
        let (stream, secs) = encode_ours(&a, &src, qp);
        let own = decode_ours(&stream);
        assert_eq!(
            own.len(),
            frames * a.w * a.h * 3 / 2,
            "qp {qp}: own decoder returned a different frame count"
        );
        if a.tools {
            let sp = a.work.join(format!("{stem}{tag}_q{qp}.h264"));
            std::fs::write(&sp, &stream).expect("write stream");
            let tool = decode_tool(&sp, &a.work.join(format!("{stem}{tag}_q{qp}.dec.yuv")));
            assert!(
                tool == own,
                "qp {qp}: black-box decode differs from our decode ({})",
                sp.display()
            );
            let _ = std::fs::remove_file(a.work.join(format!("{stem}{tag}_q{qp}.dec.yuv")));
        }
        let p = psnr(&src, &own, a.w, a.h);
        let sdb = ssim_db(ssim_luma(&src, &own, a.w, a.h));
        ours.push((stream.len() as f64, p[3]));
        ours_ssim.push((stream.len() as f64, sdb));
        let mut row = format!(
            "{qp:2} {:8} {:6.2} {:6.2} {:6.2} {:6.2} {:6.2} {:.4}",
            stream.len(),
            p[0],
            p[1],
            p[2],
            p[3],
            sdb,
            secs / frames as f64
        );
        if a.reference {
            let rp = a.work.join(format!("{stem}{tag}_ref_q{qp}.h264"));
            let rsecs = encode_reference(&a, qp, &rp);
            let rdec = decode_tool(&rp, &a.work.join(format!("{stem}{tag}_ref_q{qp}.dec.yuv")));
            let _ = std::fs::remove_file(a.work.join(format!("{stem}{tag}_ref_q{qp}.dec.yuv")));
            let rb = std::fs::metadata(&rp).expect("stat").len();
            let rpsnr = psnr(&src, &rdec, a.w, a.h);
            let rsdb = ssim_db(ssim_luma(&src, &rdec, a.w, a.h));
            anchor.push((rb as f64, rpsnr[3]));
            anchor_ssim.push((rb as f64, rsdb));
            row.push_str(&format!(
                " | {rb:8} {:6.2} {:6.2} {:6.2} {:6.2} {:6.2} {:.4}",
                rpsnr[0],
                rpsnr[1],
                rpsnr[2],
                rpsnr[3],
                rsdb,
                rsecs / frames as f64
            ));
        }
        rows.push(row);
    }
    println!(
        "# {stem} {}x{} {frames} frames gop {} options [{}]",
        a.w,
        a.h,
        a.gop,
        tag.trim_start_matches('_')
    );
    println!(
        "# qp bytes Y U V avg ssim_dB s/frame [| ref_bytes Y U V avg ssim_dB s/frame(incl. process start)]"
    );
    for (i, row) in rows.iter().enumerate() {
        if a.reference {
            let eq = bytes_at_psnr(&anchor, ours[i].1);
            println!("{row} | x{:.3}", ours[i].0 / eq);
        } else {
            println!("{row}");
        }
    }
    if a.reference {
        println!(
            "BD-rate (luma SSIM dB) vs reference: {:+.1} %",
            bd_rate(&anchor_ssim, &ours_ssim)
        );
        println!("BD-rate vs reference: {:+.1} %", bd_rate(&anchor, &ours));
    }
}
