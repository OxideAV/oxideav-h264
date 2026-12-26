//! §8.4.2.2 — fractional-sample interpolation on a clipped sample
//! window.
//!
//! The motion-compensation kernels used by the reconstruction path.
//! Each kernel first gathers the integer samples a block can touch —
//! for a `w`x`h` luma block the `(w + 5)`x`(h + 5)` neighbourhood of
//! eqs. 8-239 / 8-240 (Table 8-11 reaches 2 samples left / above and 3
//! right / below), for chroma the `(w + 1)`x`(h + 1)` neighbourhood of
//! eqs. 8-262..8-269 — with the spec's `Clip3` coordinate clamping
//! applied while gathering. The filters (eqs. 8-241..8-261 and 8-270)
//! then run on the window without any further bounds handling, so the
//! result equals the per-sample clamped derivation for every block
//! position, including blocks reaching outside the picture.
//!
//! The source plane is read through [`PlaneSrc`], either one flat
//! row-major plane or a plane published as per-macroblock-row bands by
//! a picture still being decoded on another thread (frame threading);
//! both give the same samples.
//!
//! Clean-room: derived only from ITU-T Rec. H.264 (08/2024) §8.4.2.2.

use std::sync::OnceLock;

use crate::sample_plane::{Sample, Samples, SamplesRef};

/// Largest window a kernel gathers: a 16x16 luma block plus the
/// 6-tap filter margins (2 before, 3 after) in each direction.
const WIN: usize = 21;

/// A reference sample plane, addressed by row.
#[derive(Clone, Copy)]
pub(crate) enum PlaneSrc<'a> {
    /// A flat row-major plane: row `y` starts at `data[y * stride]`.
    /// A field of a frame is a flat plane with a doubled stride.
    Flat {
        data: SamplesRef<'a>,
        stride: usize,
        width: usize,
        height: usize,
    },
    /// A plane published in bands of `band_rows` rows (each band a
    /// tightly packed `band_rows * width` buffer). Every band a block
    /// reads must already be published.
    #[cfg_attr(not(test), allow(dead_code))]
    Banded {
        bands: &'a [OnceLock<Samples>],
        band_rows: usize,
        width: usize,
        height: usize,
    },
}

impl<'a> PlaneSrc<'a> {
    #[inline]
    pub(crate) fn width(&self) -> usize {
        match *self {
            PlaneSrc::Flat { width, .. } | PlaneSrc::Banded { width, .. } => width,
        }
    }

    #[inline]
    pub(crate) fn height(&self) -> usize {
        match *self {
            PlaneSrc::Flat { height, .. } | PlaneSrc::Banded { height, .. } => height,
        }
    }

    /// Row `y` (`y < height`), `width` samples long.
    #[inline]
    fn row(&self, y: usize) -> SamplesRef<'a> {
        match *self {
            PlaneSrc::Flat {
                data,
                stride,
                width,
                ..
            } => data.slice(y * stride..y * stride + width),
            PlaneSrc::Banded {
                bands,
                band_rows,
                width,
                ..
            } => {
                let band = bands[y / band_rows]
                    .get()
                    .expect("reference band read before it was published");
                let o = (y % band_rows) * width;
                band.slice(o..o + width)
            }
        }
    }
}

/// The working type of a kernel: `i32` for any bit depth, `i16` / `u16`
/// where the intermediates of an equation fit them, for twice as many
/// samples per vector operation.
pub(crate) trait Lane: Copy + Default {
    fn of<S: Sample>(s: S) -> Self;
    fn get(self) -> i32;
}

macro_rules! lane {
    ($t:ty) => {
        impl Lane for $t {
            #[inline(always)]
            fn of<S: Sample>(s: S) -> Self {
                s.get() as $t
            }
            #[inline(always)]
            fn get(self) -> i32 {
                i32::from(self)
            }
        }
    };
}
lane!(i16);
lane!(u16);
lane!(i32);

/// Gather the `ww`x`wh` window whose top-left integer sample is
/// `(x0, y0)` into `out` (row stride `ostride`), clamping every
/// coordinate into the plane (eqs. 8-239 / 8-240, 8-262..8-269).
#[inline]
#[allow(clippy::too_many_arguments)]
fn gather<T: Lane>(
    src: &PlaneSrc<'_>,
    x0: i32,
    y0: i32,
    ww: usize,
    wh: usize,
    out: &mut [T],
    ostride: usize,
) {
    let width = src.width() as i32;
    let ymax = src.height() as i32 - 1;
    let inside_x = x0 >= 0 && x0 + ww as i32 <= width;
    match *src {
        PlaneSrc::Flat {
            data: SamplesRef::U8(d),
            stride,
            ..
        } => gather_flat(
            d, stride, x0, y0, ww, wh, width, ymax, inside_x, out, ostride,
        ),
        PlaneSrc::Flat {
            data: SamplesRef::U16(d),
            stride,
            ..
        } => gather_flat(
            d, stride, x0, y0, ww, wh, width, ymax, inside_x, out, ostride,
        ),
        PlaneSrc::Banded { .. } => {
            for r in 0..wh {
                let y = (y0 + r as i32).clamp(0, ymax) as usize;
                let o = &mut out[r * ostride..r * ostride + ww];
                match src.row(y) {
                    SamplesRef::U8(row) => gather_row(row, x0, width, inside_x, o),
                    SamplesRef::U16(row) => gather_row(row, x0, width, inside_x, o),
                }
            }
        }
    }
}

/// [`gather`] from a flat plane (`d`, rows `stride` apart).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gather_flat<S: Sample, T: Lane>(
    d: &[S],
    stride: usize,
    x0: i32,
    y0: i32,
    ww: usize,
    wh: usize,
    width: i32,
    ymax: i32,
    inside_x: bool,
    out: &mut [T],
    ostride: usize,
) {
    if inside_x && y0 >= 0 && y0 + wh as i32 - 1 <= ymax {
        let base = y0 as usize * stride + x0 as usize;
        // Rows of the block lengths the kernels use as fixed-size
        // widening copies (the row length dispatched once).
        #[inline(always)]
        fn rows<const N: usize, S: Sample, T: Lane>(
            d: &[S],
            base: usize,
            stride: usize,
            wh: usize,
            out: &mut [T],
            ostride: usize,
        ) {
            for r in 0..wh {
                let src: &[S; N] = d[base + r * stride..][..N].try_into().expect("row");
                let dst: &mut [T; N] = (&mut out[r * ostride..][..N]).try_into().expect("row");
                for (o, v) in dst.iter_mut().zip(src) {
                    *o = T::of(*v);
                }
            }
        }
        match ww {
            2 => rows::<2, S, T>(d, base, stride, wh, out, ostride),
            4 => rows::<4, S, T>(d, base, stride, wh, out, ostride),
            8 => rows::<8, S, T>(d, base, stride, wh, out, ostride),
            9 => rows::<9, S, T>(d, base, stride, wh, out, ostride),
            16 => rows::<16, S, T>(d, base, stride, wh, out, ostride),
            17 => rows::<17, S, T>(d, base, stride, wh, out, ostride),
            21 => rows::<21, S, T>(d, base, stride, wh, out, ostride),
            _ => {
                for r in 0..wh {
                    copy_short(
                        &mut out[r * ostride..r * ostride + ww],
                        &d[base + r * stride..],
                    );
                }
            }
        }
        return;
    }
    for r in 0..wh {
        let y = (y0 + r as i32).clamp(0, ymax) as usize;
        let row = &d[y * stride..y * stride + width as usize];
        gather_row(
            row,
            x0,
            width,
            inside_x,
            &mut out[r * ostride..r * ostride + ww],
        );
    }
}

/// One row of [`gather`]: samples `x0..x0 + o.len()` of `row`, each
/// coordinate clamped into `0..width` when the run leaves the row.
#[inline(always)]
fn gather_row<S: Sample, T: Lane>(row: &[S], x0: i32, width: i32, inside_x: bool, o: &mut [T]) {
    if inside_x {
        copy_short(o, &row[x0 as usize..x0 as usize + o.len()]);
    } else {
        for (c, slot) in o.iter_mut().enumerate() {
            *slot = T::of(row[(x0 + c as i32).clamp(0, width - 1) as usize]);
        }
    }
}

/// Widen `src` into `dst` for the short rows of a block window.
/// The row lengths a kernel uses are dispatched to fixed-size copies,
/// which compile to a few loads and stores (a library `memcpy` call per
/// row costs more than the copy itself at these lengths).
#[inline(always)]
fn copy_short<S: Sample, T: Lane>(dst: &mut [T], src: &[S]) {
    #[inline(always)]
    fn fixed<const N: usize, S: Sample, T: Lane>(dst: &mut [T], src: &[S]) {
        let d: &mut [T; N] = (&mut dst[..N]).try_into().expect("row length");
        let s: &[S; N] = (&src[..N]).try_into().expect("row length");
        for (d, s) in d.iter_mut().zip(s) {
            *d = T::of(*s);
        }
    }
    match dst.len() {
        2 => fixed::<2, S, T>(dst, src),
        3 => fixed::<3, S, T>(dst, src),
        4 => fixed::<4, S, T>(dst, src),
        5 => fixed::<5, S, T>(dst, src),
        8 => fixed::<8, S, T>(dst, src),
        9 => fixed::<9, S, T>(dst, src),
        13 => fixed::<13, S, T>(dst, src),
        16 => fixed::<16, S, T>(dst, src),
        17 => fixed::<17, S, T>(dst, src),
        21 => fixed::<21, S, T>(dst, src),
        n => {
            for (d, s) in dst.iter_mut().zip(&src[..n]) {
                *d = T::of(*s);
            }
        }
    }
}

/// The arithmetic of the §8.4.2.2.1 luma filters in one lane type.
trait LumaLane: Lane {
    /// `a − 5b + 20c + 20d − 5e + f` on integer samples (eqs. 8-241 /
    /// 8-242: b1, h1).
    fn tap6(v: [Self; 6]) -> Self;
    /// `Clip1( ( v + 16 ) >> 5 )` of such a sum (eqs. 8-243 / 8-244).
    fn half(self, max_v: i32) -> Self;
    /// `Clip1( ( j1 + 512 ) >> 10 )`, `j1` the six taps applied to six
    /// such sums (eqs. 8-245 .. 8-247).
    fn centre(v: [Self; 6], max_v: i32) -> Self;
    /// `( a + b + 1 ) >> 1` of two samples (eqs. 8-250 .. 8-261).
    fn average(a: Self, b: Self) -> Self;
}

// (min / max rather than `clamp` throughout: no bound-order check, so
// the kernels vectorise.)

impl LumaLane for i32 {
    #[inline(always)]
    fn tap6([a, b, c, d, e, f]: [i32; 6]) -> i32 {
        a - 5 * b + 20 * c + 20 * d - 5 * e + f
    }
    #[inline(always)]
    fn half(self, max_v: i32) -> i32 {
        ((self + 16) >> 5).max(0).min(max_v)
    }
    #[inline(always)]
    fn centre(v: [i32; 6], max_v: i32) -> i32 {
        ((Self::tap6(v) + 512) >> 10).max(0).min(max_v)
    }
    #[inline(always)]
    fn average(a: i32, b: i32) -> i32 {
        (a + b + 1) >> 1
    }
}

/// For 8-bit samples only: a six-tap sum lies in `−10 · 255 ..= 42 ·
/// 255` and the sum of two of them in `−5100 ..= 21420`, so everything
/// but the second pass of `centre` fits 16 bits.
impl LumaLane for i16 {
    #[inline(always)]
    fn tap6([a, b, c, d, e, f]: [i16; 6]) -> i16 {
        let outer = a.wrapping_add(f);
        let inner = c.wrapping_add(d).wrapping_mul(20);
        outer
            .wrapping_add(inner)
            .wrapping_sub(b.wrapping_add(e).wrapping_mul(5))
    }
    #[inline(always)]
    fn half(self, max_v: i32) -> i16 {
        (self.wrapping_add(16) >> 5).max(0).min(max_v as i16)
    }
    #[inline(always)]
    fn centre([a, b, c, d, e, f]: [i16; 6], max_v: i32) -> i16 {
        let j1 = i32::from(a.wrapping_add(f)) - 5 * i32::from(b.wrapping_add(e))
            + 20 * i32::from(c.wrapping_add(d));
        ((j1 + 512) >> 10).max(0).min(max_v) as i16
    }
    #[inline(always)]
    fn average(a: i16, b: i16) -> i16 {
        a.wrapping_add(b).wrapping_add(1) >> 1
    }
}

/// §8.4.2.2.1 — predict a `w`x`h` luma block (`w`, `h` ≤ 16, `w` a
/// multiple of 4) at the integer position `(int_x, int_y)` with
/// quarter-sample offset `(x_frac, y_frac)` (each 0..=3), writing
/// `dst[y * dst_stride + x]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn luma(
    src: &PlaneSrc<'_>,
    int_x: i32,
    int_y: i32,
    x_frac: u8,
    y_frac: u8,
    w: usize,
    h: usize,
    max_v: i32,
    dst: &mut [i32],
    dst_stride: usize,
) {
    debug_assert!(w <= 16 && h <= 16 && w.is_multiple_of(4) && x_frac < 4 && y_frac < 4);
    if x_frac == 0 && y_frac == 0 {
        // Table 8-12 — G: the integer samples themselves.
        gather(src, int_x, int_y, w, h, dst, dst_stride);
        return;
    }
    let frac = (x_frac, y_frac);
    let mut x0 = 0;
    while x0 < w {
        let at = (int_x + x0 as i32, int_y);
        let dst = &mut dst[x0..];
        let narrow = max_v <= 255;
        x0 += match (w - x0, narrow) {
            (16.., true) => luma_block::<i16, 16>(src, at, frac, h, max_v, dst, dst_stride),
            (16.., false) => luma_block::<i32, 16>(src, at, frac, h, max_v, dst, dst_stride),
            (8.., true) => luma_block::<i16, 8>(src, at, frac, h, max_v, dst, dst_stride),
            (8.., false) => luma_block::<i32, 8>(src, at, frac, h, max_v, dst, dst_stride),
            (_, true) => luma_block::<i16, 4>(src, at, frac, h, max_v, dst, dst_stride),
            (_, false) => luma_block::<i32, 4>(src, at, frac, h, max_v, dst, dst_stride),
        };
    }
}

/// Widen the predicted `rows` into `dst`.
#[inline(always)]
fn store_rows<T: Lane, const W: usize>(rows: &[[T; W]], dst: &mut [i32], dst_stride: usize) {
    for (y, row) in rows.iter().enumerate() {
        for (d, v) in dst[y * dst_stride..][..W].iter_mut().zip(row) {
            *d = v.get();
        }
    }
}

/// [`luma`] for a block `W` samples wide at a fractional position;
/// returns `W`.
fn luma_block<T: LumaLane, const W: usize>(
    src: &PlaneSrc<'_>,
    (int_x, int_y): (i32, i32),
    frac: (u8, u8),
    h: usize,
    max_v: i32,
    dst: &mut [i32],
    dst_stride: usize,
) -> usize {
    // G at (x, y) of the block is win[y + 2][x + 2].
    let mut win = [[T::default(); WIN]; WIN];
    gather(
        src,
        int_x - 2,
        int_y - 2,
        W + 5,
        h + 5,
        win.as_flattened_mut(),
        WIN,
    );
    // A row of samples at window column `dx`.
    let samples = |row: &[T; WIN], dx: usize| -> [T; W] { core::array::from_fn(|x| row[x + dx]) };
    // eq. 8-241 — b1 along window row `row`.
    let across = |row: &[T; WIN]| -> [T; W] {
        core::array::from_fn(|x| {
            T::tap6([
                row[x],
                row[x + 1],
                row[x + 2],
                row[x + 3],
                row[x + 4],
                row[x + 5],
            ])
        })
    };
    // eq. 8-242 — h1 over the six window rows `r` at column `dx`.
    let down = |r: &[[T; WIN]; 6], dx: usize| -> [T; W] {
        core::array::from_fn(|x| {
            let x = x + dx;
            T::tap6([r[0][x], r[1][x], r[2][x], r[3][x], r[4][x], r[5][x]])
        })
    };
    let half = |v: [T; W]| -> [T; W] { v.map(|v| v.half(max_v)) };
    let average =
        |a: [T; W], b: [T; W]| -> [T; W] { core::array::from_fn(|x| T::average(a[x], b[x])) };
    let six = |y: usize| -> &[[T; WIN]; 6] { win[y..].first_chunk().expect("window rows") };
    // The rows in lane type first: widening each one straight into `dst`
    // would hold the arithmetic itself to four lanes.
    let mut out = [[T::default(); W]; 16];
    let mut store = |y: usize, v: [T; W]| out[y] = v;
    match frac {
        // a / b / c — horizontal half sample, averaged with G or H.
        (xf, 0) => {
            for y in 0..h {
                let row = &win[y + 2];
                let b = half(across(row));
                store(
                    y,
                    match xf {
                        1 => average(samples(row, 2), b),
                        2 => b,
                        _ => average(samples(row, 3), b),
                    },
                );
            }
        }
        // d / h / n — vertical half sample, averaged with G or M.
        (0, yf) => {
            for y in 0..h {
                let hh = half(down(six(y), 2));
                store(
                    y,
                    match yf {
                        1 => average(samples(&win[y + 2], 2), hh),
                        2 => hh,
                        _ => average(samples(&win[y + 3], 2), hh),
                    },
                );
            }
        }
        // f / j / q — j from the b1 intermediates (eq. 8-246),
        // averaged with b or s.
        (2, yf) => {
            let mut mid = [[T::default(); W]; WIN];
            for (m, row) in mid.iter_mut().zip(&win).take(h + 5) {
                *m = across(row);
            }
            for y in 0..h {
                let r: &[[T; W]; 6] = mid[y..].first_chunk().expect("window rows");
                let j: [T; W] = core::array::from_fn(|x| {
                    T::centre(
                        [r[0][x], r[1][x], r[2][x], r[3][x], r[4][x], r[5][x]],
                        max_v,
                    )
                });
                store(
                    y,
                    match yf {
                        1 => average(half(r[2]), j),
                        2 => j,
                        _ => average(half(r[3]), j),
                    },
                );
            }
        }
        // i / k — j from the h1 intermediates (eq. 8-245), averaged
        // with h or m.
        (xf, 2) => {
            let side = if xf == 1 { 2 } else { 3 };
            for y in 0..h {
                let r = six(y);
                let row: [T; WIN] = core::array::from_fn(|x| {
                    T::tap6([r[0][x], r[1][x], r[2][x], r[3][x], r[4][x], r[5][x]])
                });
                let j: [T; W] = core::array::from_fn(|x| {
                    T::centre(
                        [
                            row[x],
                            row[x + 1],
                            row[x + 2],
                            row[x + 3],
                            row[x + 4],
                            row[x + 5],
                        ],
                        max_v,
                    )
                });
                store(y, average(half(samples(&row, side)), j));
            }
        }
        // e / g / p / r — diagonal averages of b or s with h or m.
        (xf, yf) => {
            let by = if yf == 1 { 2 } else { 3 };
            let hx = if xf == 1 { 2 } else { 3 };
            for y in 0..h {
                store(
                    y,
                    average(half(across(&win[y + by])), half(down(six(y), hx))),
                );
            }
        }
    }
    store_rows(&out[..h], dst, dst_stride);
    W
}

/// §8.4.2.2.2 — predict a `w`x`h` chroma block (`w`, `h` ≤ 16) at the
/// integer position `(int_x, int_y)` with eighth-sample offset
/// `(x_frac, y_frac)` (each 0..=7), eq. 8-270, for samples up to
/// `max_v`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chroma(
    src: &PlaneSrc<'_>,
    int_x: i32,
    int_y: i32,
    x_frac: u8,
    y_frac: u8,
    w: usize,
    h: usize,
    max_v: i32,
    dst: &mut [i32],
    dst_stride: usize,
) {
    debug_assert!(w <= 16 && h <= 16 && x_frac < 8 && y_frac < 8);
    if x_frac == 0 && y_frac == 0 {
        gather(src, int_x, int_y, w, h, dst, dst_stride);
        return;
    }
    let (xf, yf) = (u16::from(x_frac), u16::from(y_frac));
    let weights = [(8 - xf) * (8 - yf), xf * (8 - yf), (8 - xf) * yf, xf * yf];
    // eq. 8-270. The weights total 64: up to 10 bits the sum is at most
    // `64 · 1023 + 32 = 65504`.
    let sum16 = |v: [u16; 4]| {
        let terms = v.into_iter().zip(weights);
        terms.fold(32, |acc: u16, (v, w)| acc.wrapping_add(v.wrapping_mul(w))) >> 6
    };
    let sum32 = |v: [i32; 4]| {
        let terms = v.into_iter().zip(weights);
        terms.fold(32, |acc, (v, w)| acc + v * i32::from(w)) >> 6
    };
    let mut x0 = 0;
    while x0 < w {
        let at = (int_x + x0 as i32, int_y);
        let dst = &mut dst[x0..];
        let narrow = max_v <= 1023;
        x0 += match (w - x0, narrow) {
            (8.., true) => chroma_block::<u16, 8>(src, at, h, sum16, dst, dst_stride),
            (8.., false) => chroma_block::<i32, 8>(src, at, h, sum32, dst, dst_stride),
            (4.., true) => chroma_block::<u16, 4>(src, at, h, sum16, dst, dst_stride),
            (4.., false) => chroma_block::<i32, 4>(src, at, h, sum32, dst, dst_stride),
            (2.., true) => chroma_block::<u16, 2>(src, at, h, sum16, dst, dst_stride),
            _ => chroma_block::<i32, 1>(src, at, h, sum32, dst, dst_stride),
        };
    }
}

/// [`chroma`] for a block `W` samples wide, `sum` being eq. 8-270 on the
/// samples A, B, C, D; returns `W`.
#[inline(always)]
fn chroma_block<T: Lane, const W: usize>(
    src: &PlaneSrc<'_>,
    (int_x, int_y): (i32, i32),
    h: usize,
    sum: impl Fn([T; 4]) -> T,
    dst: &mut [i32],
    dst_stride: usize,
) -> usize {
    let mut win = [[T::default(); 9]; 17];
    gather(src, int_x, int_y, W + 1, h + 1, win.as_flattened_mut(), 9);
    let mut out = [[T::default(); W]; 16];
    for (o, rows) in out.iter_mut().zip(win.windows(2)).take(h) {
        let (r0, r1) = (&rows[0], &rows[1]);
        *o = core::array::from_fn(|x| sum([r0[x], r0[x + 1], r1[x], r1[x + 1]]));
    }
    store_rows(&out[..h], dst, dst_stride);
    W
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(w: usize, h: usize, seed: u32) -> Vec<i32> {
        let mut s = seed;
        (0..w * h)
            .map(|_| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                ((s >> 16) & 0xFF) as i32
            })
            .collect()
    }

    /// The same at the extremes of every lane choice: planes of the
    /// smallest and largest sample only (the largest filter sums), at
    /// each bit depth around the 16-bit bounds.
    #[test]
    fn lanes_hold_the_extreme_sums_at_every_bit_depth() {
        let (pw, ph) = (32usize, 32usize);
        for bit_depth in [8u32, 9, 10, 11, 14] {
            let max_v = (1i32 << bit_depth) - 1;
            for seed in 1..6 {
                let data: Vec<i32> = plane(pw, ph, seed)
                    .iter()
                    .map(|v| if v & 4 == 0 { 0 } else { max_v })
                    .collect();
                let stored = Samples::from_i32(&data, bit_depth);
                let src = PlaneSrc::Flat {
                    data: stored.as_ref(),
                    stride: pw,
                    width: pw,
                    height: ph,
                };
                for (w, h) in [(4usize, 4usize), (8, 8), (12, 8), (16, 16)] {
                    for frac in 0..64u8 {
                        let (xf, yf) = (frac & 7, frac >> 3);
                        let (mut a, mut b) = (vec![0i32; w * h], vec![0i32; w * h]);
                        if xf < 4 && yf < 4 {
                            luma(&src, 6, 7, xf, yf, w, h, max_v, &mut a, w);
                            crate::simd::scalar::interpolate_luma(
                                &data, pw, pw, ph, 6, 7, xf, yf, w as u32, h as u32, bit_depth,
                                &mut b, w,
                            )
                            .unwrap();
                            assert_eq!(a, b, "luma {w}x{h} depth {bit_depth} ({xf},{yf})");
                        }
                        let cw = w / 2;
                        chroma(&src, 6, 7, xf, yf, cw, h, max_v, &mut a, cw);
                        crate::simd::scalar::interpolate_chroma(
                            &data, pw, pw, ph, 6, 7, xf, yf, cw as u32, h as u32, bit_depth,
                            &mut b, cw,
                        )
                        .unwrap();
                        assert_eq!(a, b, "chroma {cw}x{h} depth {bit_depth} ({xf},{yf})");
                    }
                }
            }
        }
    }

    /// The window kernels equal the reference per-sample clamped
    /// interpolators for every fractional position, block size and a
    /// sweep of positions straddling every picture edge — through both
    /// the flat and the banded plane views.
    #[test]
    fn luma_and_chroma_match_reference_interpolators() {
        let (pw, ph) = (40usize, 36usize);
        let data = plane(pw, ph, 7);
        let stored = Samples::from_i32(&data, 8);
        let bands: Vec<OnceLock<Samples>> = data
            .chunks(pw * 4)
            .map(|c| {
                let l = OnceLock::new();
                let _ = l.set(Samples::from_i32(c, 8));
                l
            })
            .collect();
        let srcs = [
            PlaneSrc::Flat {
                data: stored.as_ref(),
                stride: pw,
                width: pw,
                height: ph,
            },
            PlaneSrc::Banded {
                bands: &bands,
                band_rows: 4,
                width: pw,
                height: ph,
            },
        ];
        let sizes = [
            (4usize, 4usize),
            (8, 4),
            (4, 8),
            (8, 8),
            (16, 8),
            (8, 16),
            (16, 16),
        ];
        for src in &srcs {
            for &(w, h) in &sizes {
                for int_y in [-25i32, -3, 0, 5, 20, 33, 50] {
                    for int_x in [-30i32, -2, 0, 7, 24, 37, 60] {
                        for xf in 0..4u8 {
                            for yf in 0..4u8 {
                                let mut a = vec![0i32; w * h];
                                let mut b = vec![0i32; w * h];
                                luma(src, int_x, int_y, xf, yf, w, h, 255, &mut a, w);
                                crate::simd::scalar::interpolate_luma(
                                    &data, pw, pw, ph, int_x, int_y, xf, yf, w as u32, h as u32, 8,
                                    &mut b, w,
                                )
                                .unwrap();
                                assert_eq!(
                                    a, b,
                                    "luma {w}x{h} at ({int_x},{int_y}) frac ({xf},{yf})"
                                );
                            }
                        }
                        for xf in 0..8u8 {
                            for yf in 0..8u8 {
                                let (cw, chh) = (w / 2, h / 2);
                                let mut a = vec![0i32; cw * chh];
                                let mut b = vec![0i32; cw * chh];
                                chroma(src, int_x, int_y, xf, yf, cw, chh, 255, &mut a, cw);
                                crate::simd::scalar::interpolate_chroma(
                                    &data, pw, pw, ph, int_x, int_y, xf, yf, cw as u32, chh as u32,
                                    8, &mut b, cw,
                                )
                                .unwrap();
                                assert_eq!(
                                    a, b,
                                    "chroma {cw}x{chh} at ({int_x},{int_y}) frac ({xf},{yf})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
