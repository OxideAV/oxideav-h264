//! Bit sinks: the real [`BitWriter`] and a length-only counter.
//!
//! The CAVLC macroblock writer is generic over [`Sink`], so the rate
//! term of every mode decision is the length of exactly the syntax
//! the writer would emit. The counter gets its lengths from tables
//! built once out of the crate's own §9.2 element encoders.

use crate::cavlc::CoeffTokenContext;
use crate::encoder::bitstream::BitWriter;
use crate::encoder::cavlc::{
    encode_coeff_token, encode_residual_block_cavlc, encode_run_before, encode_total_zeros,
};
use std::sync::OnceLock;

/// Destination of macroblock-layer syntax.
pub(crate) trait Sink {
    fn u(&mut self, bits: u32, value: u32);
    fn ue(&mut self, value: u32);
    fn se(&mut self, value: i32);
    /// §7.3.5.3.2 `residual_block_cavlc` for `levels` (scan order;
    /// `levels.len()` is `maxNumCoeff`). `nc` is the §9.2.1.1 context,
    /// -1 for the 4:2:0 chroma DC block.
    fn residual(&mut self, nc: i32, levels: &[i32]);
}

impl Sink for BitWriter {
    #[inline]
    fn u(&mut self, bits: u32, value: u32) {
        BitWriter::u(self, bits, value);
    }
    #[inline]
    fn ue(&mut self, value: u32) {
        BitWriter::ue(self, value);
    }
    #[inline]
    fn se(&mut self, value: i32) {
        BitWriter::se(self, value);
    }
    fn residual(&mut self, nc: i32, levels: &[i32]) {
        let ctx = if nc < 0 {
            CoeffTokenContext::ChromaDc420
        } else {
            CoeffTokenContext::Numeric(nc)
        };
        encode_residual_block_cavlc(self, ctx, levels.len() as u32, levels)
            .expect("levels within the CAVLC range");
    }
}

/// Length of `ue(v)` (§9.1).
#[inline]
pub(crate) fn ue_len(value: u32) -> u32 {
    2 * (31 - (value + 1).leading_zeros()) + 1
}

/// Length of `se(v)`.
#[inline]
pub(crate) fn se_len(value: i32) -> u32 {
    let code = if value > 0 {
        2 * value as u32 - 1
    } else {
        2 * value.unsigned_abs()
    };
    ue_len(code)
}

/// Counts bits instead of writing them.
#[derive(Default)]
pub(crate) struct Counter {
    pub bits: u32,
}

impl Sink for Counter {
    #[inline]
    fn u(&mut self, bits: u32, _value: u32) {
        self.bits += bits;
    }
    #[inline]
    fn ue(&mut self, value: u32) {
        self.bits += ue_len(value);
    }
    #[inline]
    fn se(&mut self, value: i32) {
        self.bits += se_len(value);
    }
    #[inline]
    fn residual(&mut self, nc: i32, levels: &[i32]) {
        self.bits += residual_len(nc, levels);
    }
}

/// Code lengths of the §9.2 tables.
struct Lengths {
    /// `coeff_token`: [table][TotalCoeff][TrailingOnes]; tables are
    /// nC 0..2, 2..4, 4..8, 8.., and chroma DC (nC = -1).
    token: [[[u8; 4]; 17]; 5],
    /// `total_zeros` for 4x4 blocks: [TotalCoeff][total_zeros].
    tz: [[u8; 16]; 16],
    /// `total_zeros` for the 2x2 chroma DC block.
    tz_dc: [[u8; 4]; 4],
    /// `run_before`: [min(zerosLeft, 7)][run_before].
    run: [[u8; 15]; 8],
}

fn lengths() -> &'static Lengths {
    static L: OnceLock<Lengths> = OnceLock::new();
    L.get_or_init(|| {
        use crate::cavlc::TotalZerosTable;
        let measure = |f: &dyn Fn(&mut BitWriter) -> bool| -> u8 {
            let mut w = BitWriter::new();
            if f(&mut w) { w.bits_emitted() as u8 } else { 0 }
        };
        let mut l = Lengths {
            token: [[[0; 4]; 17]; 5],
            tz: [[0; 16]; 16],
            tz_dc: [[0; 4]; 4],
            run: [[0; 15]; 8],
        };
        let ctxs = [
            CoeffTokenContext::Numeric(0),
            CoeffTokenContext::Numeric(2),
            CoeffTokenContext::Numeric(4),
            CoeffTokenContext::Numeric(8),
            CoeffTokenContext::ChromaDc420,
        ];
        for (t, &ctx) in ctxs.iter().enumerate() {
            let max_tc = if t == 4 { 4 } else { 16 };
            for tc in 0..=max_tc {
                for t1 in 0..=tc.min(3) {
                    l.token[t][tc][t1] =
                        measure(&|w| encode_coeff_token(w, ctx, tc as u32, t1 as u32).is_ok());
                }
            }
        }
        for tc in 1..16usize {
            for tz in 0..=(16 - tc) {
                l.tz[tc][tz] = measure(&|w| {
                    encode_total_zeros(w, tc as u32, TotalZerosTable::Luma, tz as u32).is_ok()
                });
            }
        }
        for tc in 1..4usize {
            for tz in 0..=(4 - tc) {
                l.tz_dc[tc][tz] = measure(&|w| {
                    encode_total_zeros(w, tc as u32, TotalZerosTable::ChromaDc420, tz as u32)
                        .is_ok()
                });
            }
        }
        for zl in 1..8usize {
            let max_run = if zl < 7 { zl } else { 14 };
            for run in 0..=max_run {
                l.run[zl][run] = measure(&|w| encode_run_before(w, zl as u32, run as u32).is_ok());
            }
        }
        l
    })
}

/// Length in bits of `residual_block_cavlc` for `levels` (§9.2).
pub(crate) fn residual_len(nc: i32, levels: &[i32]) -> u32 {
    let l = lengths();
    let table = match nc {
        i32::MIN..=-1 => 4,
        0..=1 => 0,
        2..=3 => 1,
        4..=7 => 2,
        _ => 3,
    };
    // Non-zero levels from the highest scan position down, with the
    // run of zeros before each.
    let mut vals = [0i32; 16];
    let mut runs = [0u8; 16];
    let mut total = 0usize;
    let mut last = levels.len();
    for (k, &v) in levels.iter().enumerate().rev() {
        if v != 0 {
            if total > 0 {
                runs[total - 1] = (last - k - 1) as u8;
            }
            vals[total] = v;
            total += 1;
            last = k;
        }
    }
    if total == 0 {
        return u32::from(l.token[table][0][0]);
    }
    runs[total - 1] = last as u8;
    let total_zeros: usize = runs[..total].iter().map(|&r| r as usize).sum();
    let mut t1 = 0usize;
    while t1 < total.min(3) && vals[t1].abs() == 1 {
        t1 += 1;
    }
    let mut bits = u32::from(l.token[table][total][t1]) + t1 as u32;
    // §9.2.2.1 — level_prefix / level_suffix.
    let mut suffix_len: u32 = if total > 10 && t1 < 3 { 1 } else { 0 };
    for (i, &v) in vals[..total].iter().enumerate().skip(t1) {
        let mut code = 2 * v.unsigned_abs() - if v > 0 { 2 } else { 1 };
        if i == t1 && t1 < 3 {
            code -= 2;
        }
        bits += if suffix_len == 0 {
            if code < 14 {
                code + 1
            } else if code < 30 {
                19
            } else {
                28
            }
        } else if code < (15 << suffix_len) {
            (code >> suffix_len) + 1 + suffix_len
        } else {
            28
        };
        if suffix_len == 0 {
            suffix_len = 1;
        }
        if v.unsigned_abs() > (3 << (suffix_len - 1)) && suffix_len < 6 {
            suffix_len += 1;
        }
    }
    if total < levels.len() {
        bits += if table == 4 {
            u32::from(l.tz_dc[total][total_zeros])
        } else {
            u32::from(l.tz[total][total_zeros])
        };
    }
    let mut zeros_left = total_zeros;
    for &run in &runs[..total - 1] {
        if zeros_left == 0 {
            break;
        }
        bits += u32::from(l.run[zeros_left.min(7)][run as usize]);
        zeros_left -= run as usize;
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counter and the writer agree on every block of a
    /// pseudo-random sweep over sizes, densities and magnitudes.
    #[test]
    fn counted_length_equals_written_length() {
        let mut seed = 0x1234_5678u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for n in 0..40_000u32 {
            let (len, nc) = match n % 4 {
                0 => (16usize, (rnd() % 17) as i32),
                1 => (15, (rnd() % 17) as i32),
                2 => (4, -1),
                _ => (16, (rnd() % 4) as i32),
            };
            let density = 1 + rnd() % 8;
            let mag = [1, 1, 2, 3, 8, 40, 300, 2000][(rnd() % 8) as usize];
            let mut levels = [0i32; 16];
            for v in levels[..len].iter_mut() {
                if rnd() % 8 < density {
                    let a = 1 + (rnd() % mag) as i32;
                    *v = if rnd() & 1 == 0 { a } else { -a };
                }
            }
            let mut w = BitWriter::new();
            Sink::residual(&mut w, nc, &levels[..len]);
            assert_eq!(
                residual_len(nc, &levels[..len]),
                w.bits_emitted() as u32,
                "nc {nc} levels {:?}",
                &levels[..len]
            );
        }
    }

    #[test]
    fn exp_golomb_lengths() {
        for v in 0..2000u32 {
            let mut w = BitWriter::new();
            w.ue(v);
            assert_eq!(ue_len(v), w.bits_emitted() as u32);
        }
        for v in -1000..1000i32 {
            let mut w = BitWriter::new();
            w.se(v);
            assert_eq!(se_len(v), w.bits_emitted() as u32);
        }
    }
}
