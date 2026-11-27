//! Intra sample prediction (§8.3.1.2, §8.3.3, §8.3.4) from the
//! unfiltered reconstruction of the current picture.

/// Neighbouring samples of a 4x4 luma block.
pub(crate) struct Edge4 {
    /// `t[0] = p[-1, -1]`, `t[1 + x] = p[x, -1]` for `x` in 0..8.
    t: [i32; 9],
    /// `l[0] = p[-1, -1]`, `l[1 + y] = p[-1, y]` for `y` in 0..4.
    l: [i32; 5],
    pub top: bool,
    pub left: bool,
    pub topleft: bool,
}

impl Edge4 {
    /// Gather the neighbours of the block at 4x4 position `(bx, by)`
    /// of macroblock `(mb_x, mb_y)`; `w_mbs` is the picture width in
    /// macroblocks. Samples to the upper right that are not available
    /// are replaced by `p[3, -1]` (§8.3.1.2).
    pub(crate) fn gather(
        recon: &[u8],
        stride: usize,
        w_mbs: usize,
        mb_x: usize,
        mb_y: usize,
        bx: usize,
        by: usize,
    ) -> Self {
        let x0 = mb_x * 16 + bx * 4;
        let y0 = mb_y * 16 + by * 4;
        let top = by > 0 || mb_y > 0;
        let left = bx > 0 || mb_x > 0;
        let topleft = (bx > 0 || mb_x > 0) && (by > 0 || mb_y > 0);
        // §6.4.11.4 — the upper-right block: in the row above the
        // macroblock it belongs to the macroblock above (or above
        // right); inside the macroblock it is available only when it
        // precedes the current block in decoding order.
        let topright = if by == 0 {
            mb_y > 0 && (bx < 3 || mb_x + 1 < w_mbs)
        } else {
            bx < 3 && !(bx == 1 && (by == 1 || by == 3))
        };
        let mut e = Self {
            t: [128; 9],
            l: [128; 5],
            top,
            left,
            topleft,
        };
        if top {
            let row = &recon[(y0 - 1) * stride..];
            for x in 0..4 {
                e.t[1 + x] = i32::from(row[x0 + x]);
            }
            for x in 4..8 {
                e.t[1 + x] = if topright {
                    i32::from(row[x0 + x])
                } else {
                    e.t[4]
                };
            }
        }
        if left {
            for y in 0..4 {
                e.l[1 + y] = i32::from(recon[(y0 + y) * stride + x0 - 1]);
            }
        }
        if topleft {
            let v = i32::from(recon[(y0 - 1) * stride + x0 - 1]);
            e.t[0] = v;
            e.l[0] = v;
        }
        e
    }

    /// Whether Intra4x4PredMode `mode` can be used with these
    /// neighbours.
    #[inline]
    pub(crate) fn allows(&self, mode: u8) -> bool {
        match mode {
            0 | 3 | 7 => self.top,
            1 | 8 => self.left,
            2 => true,
            _ => self.top && self.left && self.topleft,
        }
    }

    /// Predict the block with Intra4x4PredMode `mode` (which must be
    /// allowed) into `out` (raster).
    pub(crate) fn predict(&self, mode: u8, out: &mut [u8; 16]) {
        // `p(x, -1)` for x in -1..8 and `p(-1, y)` for y in -1..4.
        let t = |x: i32| self.t[(x + 1) as usize];
        let l = |y: i32| self.l[(y + 1) as usize];
        let f3 = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
        let f2 = |a: i32, b: i32| (a + b + 1) >> 1;
        match mode {
            0 => {
                for y in 0..4 {
                    for x in 0..4 {
                        out[y * 4 + x] = self.t[1 + x] as u8;
                    }
                }
            }
            1 => {
                for y in 0..4 {
                    for x in 0..4 {
                        out[y * 4 + x] = self.l[1 + y] as u8;
                    }
                }
            }
            2 => {
                let st: i32 = self.t[1..5].iter().sum();
                let sl: i32 = self.l[1..5].iter().sum();
                let dc = match (self.top, self.left) {
                    (true, true) => (st + sl + 4) >> 3,
                    (true, false) => (st + 2) >> 2,
                    (false, true) => (sl + 2) >> 2,
                    _ => 128,
                };
                *out = [dc as u8; 16];
            }
            3 => {
                for y in 0..4i32 {
                    for x in 0..4i32 {
                        let v = if x == 3 && y == 3 {
                            (t(6) + 3 * t(7) + 2) >> 2
                        } else {
                            f3(t(x + y), t(x + y + 1), t(x + y + 2))
                        };
                        out[(y * 4 + x) as usize] = v as u8;
                    }
                }
            }
            4 => {
                for y in 0..4i32 {
                    for x in 0..4i32 {
                        let v = if x > y {
                            f3(t(x - y - 2), t(x - y - 1), t(x - y))
                        } else if x < y {
                            f3(l(y - x - 2), l(y - x - 1), l(y - x))
                        } else {
                            f3(t(0), t(-1), l(0))
                        };
                        out[(y * 4 + x) as usize] = v as u8;
                    }
                }
            }
            5 => {
                for y in 0..4i32 {
                    for x in 0..4i32 {
                        let z = 2 * x - y;
                        let v = if z >= 0 && z & 1 == 0 {
                            f2(t(x - (y >> 1) - 1), t(x - (y >> 1)))
                        } else if z >= 0 {
                            f3(t(x - (y >> 1) - 2), t(x - (y >> 1) - 1), t(x - (y >> 1)))
                        } else if z == -1 {
                            f3(l(0), t(-1), t(0))
                        } else {
                            f3(l(y - 1), l(y - 2), l(y - 3))
                        };
                        out[(y * 4 + x) as usize] = v as u8;
                    }
                }
            }
            6 => {
                for y in 0..4i32 {
                    for x in 0..4i32 {
                        let z = 2 * y - x;
                        let v = if z >= 0 && z & 1 == 0 {
                            f2(l(y - (x >> 1) - 1), l(y - (x >> 1)))
                        } else if z >= 0 {
                            f3(l(y - (x >> 1) - 2), l(y - (x >> 1) - 1), l(y - (x >> 1)))
                        } else if z == -1 {
                            f3(l(0), t(-1), t(0))
                        } else {
                            f3(t(x - 1), t(x - 2), t(x - 3))
                        };
                        out[(y * 4 + x) as usize] = v as u8;
                    }
                }
            }
            7 => {
                for y in 0..4i32 {
                    for x in 0..4i32 {
                        let k = x + (y >> 1);
                        let v = if y & 1 == 0 {
                            f2(t(k), t(k + 1))
                        } else {
                            f3(t(k), t(k + 1), t(k + 2))
                        };
                        out[(y * 4 + x) as usize] = v as u8;
                    }
                }
            }
            _ => {
                for y in 0..4i32 {
                    for x in 0..4i32 {
                        let z = x + 2 * y;
                        let k = y + (x >> 1);
                        let v = if z > 5 {
                            l(3)
                        } else if z == 5 {
                            (l(2) + 3 * l(3) + 2) >> 2
                        } else if z & 1 == 0 {
                            f2(l(k), l(k + 1))
                        } else {
                            f3(l(k), l(k + 1), l(k + 2))
                        };
                        out[(y * 4 + x) as usize] = v as u8;
                    }
                }
            }
        }
    }
}

/// Neighbouring samples of an `N` x `N` block that is predicted as a
/// whole (Intra_16x16 luma: `N` = 16; chroma: `N` = 8).
pub(crate) struct EdgeN<const N: usize> {
    t: [i32; N],
    l: [i32; N],
    tl: i32,
    pub top: bool,
    pub left: bool,
}

impl<const N: usize> EdgeN<N> {
    pub(crate) fn gather(recon: &[u8], stride: usize, mb_x: usize, mb_y: usize) -> Self {
        let (x0, y0) = (mb_x * N, mb_y * N);
        let mut e = Self {
            t: [128; N],
            l: [128; N],
            tl: 128,
            top: mb_y > 0,
            left: mb_x > 0,
        };
        if e.top {
            for x in 0..N {
                e.t[x] = i32::from(recon[(y0 - 1) * stride + x0 + x]);
            }
        }
        if e.left {
            for y in 0..N {
                e.l[y] = i32::from(recon[(y0 + y) * stride + x0 - 1]);
            }
        }
        if e.top && e.left {
            e.tl = i32::from(recon[(y0 - 1) * stride + x0 - 1]);
        }
        e
    }

    fn fill_v(&self, out: &mut [u8]) {
        for y in 0..N {
            for x in 0..N {
                out[y * N + x] = self.t[x] as u8;
            }
        }
    }

    fn fill_h(&self, out: &mut [u8]) {
        for y in 0..N {
            for x in 0..N {
                out[y * N + x] = self.l[y] as u8;
            }
        }
    }

    /// Plane prediction (eq. 8-121..8-126 for luma, 8-144..8-149 for
    /// 4:2:0 chroma): `scale` is 5 for 16x16 and 34 for 8x8.
    fn fill_plane(&self, out: &mut [u8], scale: i32) {
        let half = N / 2;
        // p[-1, -1] is the sample "before" index 0 of both edges.
        let t = |i: isize| if i < 0 { self.tl } else { self.t[i as usize] };
        let l = |i: isize| if i < 0 { self.tl } else { self.l[i as usize] };
        let mut h = 0i32;
        let mut v = 0i32;
        for k in 0..half as isize {
            let w = k as i32 + 1;
            h += w * (t(half as isize + k) - t(half as isize - 2 - k));
            v += w * (l(half as isize + k) - l(half as isize - 2 - k));
        }
        let a = 16 * (self.l[N - 1] + self.t[N - 1]);
        let b = (scale * h + 32) >> 6;
        let c = (scale * v + 32) >> 6;
        let off = half as i32 - 1;
        for y in 0..N {
            for x in 0..N {
                let p = (a + b * (x as i32 - off) + c * (y as i32 - off) + 16) >> 5;
                out[y * N + x] = p.clamp(0, 255) as u8;
            }
        }
    }
}

impl EdgeN<16> {
    /// Whether Intra16x16PredMode `mode` is usable.
    #[inline]
    pub(crate) fn allows(&self, mode: u8) -> bool {
        match mode {
            0 => self.top,
            1 => self.left,
            2 => true,
            _ => self.top && self.left,
        }
    }

    /// §8.3.3 — Intra_16x16 prediction (0 vertical, 1 horizontal,
    /// 2 DC, 3 plane).
    pub(crate) fn predict(&self, mode: u8, out: &mut [u8; 256]) {
        match mode {
            0 => self.fill_v(out),
            1 => self.fill_h(out),
            2 => {
                let st: i32 = self.t.iter().sum();
                let sl: i32 = self.l.iter().sum();
                let dc = match (self.top, self.left) {
                    (true, true) => (st + sl + 16) >> 5,
                    (true, false) => (st + 8) >> 4,
                    (false, true) => (sl + 8) >> 4,
                    _ => 128,
                };
                *out = [dc as u8; 256];
            }
            _ => self.fill_plane(out, 5),
        }
    }
}

impl EdgeN<8> {
    /// Whether intra_chroma_pred_mode `mode` is usable.
    #[inline]
    pub(crate) fn allows(&self, mode: u8) -> bool {
        match mode {
            0 => true,
            1 => self.left,
            2 => self.top,
            _ => self.top && self.left,
        }
    }

    /// §8.3.4 — chroma prediction at 4:2:0 (0 DC, 1 horizontal,
    /// 2 vertical, 3 plane).
    pub(crate) fn predict(&self, mode: u8, out: &mut [u8; 64]) {
        match mode {
            0 => {
                for (blk, (xo, yo)) in [(0usize, 0usize), (4, 0), (0, 4), (4, 4)]
                    .into_iter()
                    .enumerate()
                {
                    let st: i32 = self.t[xo..xo + 4].iter().sum();
                    let sl: i32 = self.l[yo..yo + 4].iter().sum();
                    let top_only = (st + 2) >> 2;
                    let left_only = (sl + 2) >> 2;
                    // §8.3.4.1..3 — the two off-diagonal blocks prefer
                    // the edge they touch alone.
                    let dc = match (blk, self.top, self.left) {
                        (_, false, false) => 128,
                        (1, true, _) => top_only,
                        (1, false, true) => left_only,
                        (2, _, true) => left_only,
                        (2, true, false) => top_only,
                        (_, true, true) => (st + sl + 4) >> 3,
                        (_, true, false) => top_only,
                        (_, false, true) => left_only,
                    };
                    for y in 0..4 {
                        for x in 0..4 {
                            out[(yo + y) * 8 + xo + x] = dc as u8;
                        }
                    }
                }
            }
            1 => self.fill_h(out),
            2 => self.fill_v(out),
            _ => self.fill_plane(out, 34),
        }
    }
}
