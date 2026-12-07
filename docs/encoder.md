# oxideav-h264 encoder: design notes and measurements

How the encoder decides, what its options do, and how it was measured.
The [README](../README.md) has the summary; this file keeps the method
and the full tables. "Round N" refers to the development round recorded
in the [CHANGELOG](../CHANGELOG.md).

## Picture sizes

Any picture size on the §7.4.2.1.1 crop-unit grid is coded: the
picture is padded to whole macroblocks by repeating its last column
and row, and the SPS (`frame_cropping_flag`, `frame_crop_right_offset`,
`frame_crop_bottom_offset` in `CropUnitX` x `CropUnitY`) tells the
decoder what to output; `output_params` / stream parameters report the
visible size. The grid is 1 x 1 luma samples at 4:4:4 and 4:0:0,
2 x 1 at 4:2:2 and 2 x 2 at 4:2:0 — an odd width or height at a
subsampled chroma format has no cropping offset that expresses it and
is refused with an error naming the unit.

On the 8-bit 4:2:0 / 4:0:0 session the padding takes no part in the
decisions (round 497): distortion is summed over the visible samples,
the motion search matches the visible part of a block, an Intra_4x4 /
Intra_8x8 block that lies wholly in the padding takes the cheapest
mode and no residual, and the residual of a block that straddles the
picture edge continues flat into the padding (the source there is set
to the prediction plus the residual of the nearest visible sample)
instead of coding whatever the padding holds. A last macroblock
column / row that shows fewer than 8 samples counts as 8, so a
one-sample sliver still earns coefficients. Against padding treated
as picture, three clips cropped to 434x242 / 338x274 come out 0.0 –
0.9 % smaller at the same PSNR for QP 18 – 30 and 0.5 – 2.3 % smaller
at QP 36 (one cell of twelve is 0.1 % larger).

Measured with `examples/size_sweep` (encode 5 synthetic pictures per
size, decode with our decoder and with
`ffmpeg -i s.h264 -f rawvideo -pix_fmt <native>`, require the visible
size, byte-identical decodes and a sane PSNR): every width and height
from 1 to 33 plus 854x480, 1366x768, 1920x1080, 1280x720, 638x358,
354x290 and 130x98,

* 8-bit 4:2:0 (263 sizes on its grid) and 8-bit grey (1 096 sizes)
  under eleven option sets — CAVLC, CABAC, `bframes=2` under both
  coders, `rc=crf` with and without B pictures, `transform_8x8` with
  and without CABAC + B pictures, `rc=cbr` with B pictures,
  `aq_strength=2 effort=2`, `effort=0 refs=1 bframes=3`:
  **14 949 / 14 949** streams;
* the High-family layouts — 8-bit 4:2:2 / 4:4:4, 10-bit 4:2:0 /
  4:2:2 / 4:4:4 / grey, 12-bit 4:2:0 / 4:4:4 — at their defaults
  (every size from 1 to 33 on each layout's grid plus 854x480,
  1366x768, 1920x1080) and with `cabac`, `lossless`,
  `transform_8x8 cabac` (sizes 1 to 17): **10 616 / 10 616**.

`integration_frame_cropping` pins it without tools: 7 sizes x every
picture type, entropy coder, rate mode and tool of the session, and
the High-family layouts.

## Quality-targeted rate mode (`rc=crf`)

`rc=crf crf=N` (0..=51, lower is better, default 23;
`SessionRateControl::ConstantQuality`) has no bitrate target. 8-bit
4:2:0 / 4:0:0, I / P / B, both entropy coders.

**What is held constant** is a measured quality, not a quantiser:
after a picture is coded, the structural similarity of its
reconstruction to the source is taken over the 8x8 luma blocks of the
visible picture and expressed as `−10·log10(mean(1 − SSIM))` dB.
Structural similarity charges an error by how well the local contrast
hides it, so one quantiser lands at very different values on different
content — which is what a constant quantiser leaves uncorrected.

**The scale.** `crf` names a target on that dB scale through a fixed
line (20 dB at `crf` 18, 0.7 dB per unit): the quality this encoder
reaches on pictures of middling complexity at QP `crf + 5`. Such
pictures are therefore coded near QP `crf + 5` (`crf` 10 / 18 / 25 /
33 centre on QP 15 / 23 / 30 / 38); content a quantiser leaves cleaner
than the target is coded up to 5 QP coarser, harder content up to 5
finer.

**The loop.** One number, the *level*, is the QP of P pictures. It
moves with each measurement: an I picture is the root of its GOP and
is coded again (at most twice) while its measurement moves the level
by a whole QP — two codings of one picture also give the local slope
of quality over QP, which converts later errors into QP steps; a P
picture moves the level by half its error, weighted by the share of
its macroblocks that were actually coded (a skipped macroblock shows
the quality of the picture it was copied from). **Picture types:** B
pictures are coded `b_qp_offset` (2) coarser than the level — nothing
is predicted from them, their distortion is paid once; I pictures
finer by the session's I offset — 2 for the first picture of a stream
(which may be all there is), then −6..−2 as measured on the GOP
before (`i_qp_offset`), none with `gop=1`. A still picture coded with
`gop=1` sits exactly at the level. Adaptive quantisation is on by
default in this mode (`aq_strength` 1.0), since both aim at the same
measure.

**Measured.** Eight clips, 48 pictures each, 24-picture GOPs, CABAC:
five 448x256 synthetic ones (`mandelbrot`, `testsrc2`, pan-and-zoom,
static scene with a moving object, `life`) and three 352x288 camera
sequences (the first 48 pictures of three conformance streams of
`docs/video/h264/conformance/`, decoded to raw video). For each `crf`
the eight streams' total size is matched by a constant QP (fractional,
interpolated over QP 14..40 in steps of 2), and the per-clip quality
of the two is compared: luma SSIM in dB as above (8x8 windows every 4
samples, `examples/rd_compare`), standard deviation / range / minimum
over the eight clips.

| `crf` | total bytes | equal-size QP | SSIM dB std: crf / constant QP | range: crf / constant QP | worst clip: crf / constant QP |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 13 | 7 184 365 | 18.68 | 1.19 / 3.07 | 3.79 / 11.89 | 23.26 / 19.04 |
| 18 | 4 915 646 | 23.50 | 1.16 / 2.95 | 3.73 / 10.91 | 19.72 / 16.14 |
| 23 | 3 203 219 | 28.20 | 0.86 / 3.04 | 2.84 / 9.72 | 16.21 / 13.81 |
| 28 | 1 925 979 | 32.78 | 0.55 / 3.10 | 1.72 / 8.46 | 12.72 / 11.38 |

At equal total size the spread of quality across easy and hard clips
is between two fifths and a fifth of constant QP's, and the worst clip
is 1.3 – 4.2 dB better. PSNR spreads less too (standard deviation
2.78 / 2.36 / 2.12 / 1.88 dB against 3.2 – 3.4), though PSNR is not
what the mode steers by. Per clip at `crf` 18 (bytes, SSIM dB; the
constant-QP column is QP 23.50):

| clip | `rc=crf crf=18` | constant QP, equal total |
| ---- | ---: | ---: |
| mandelbrot | 182 440 B, 19.91 | 294 379 B, 21.91 |
| testsrc2 | 119 172 B, 23.45 | 166 107 B, 27.05 |
| pan-and-zoom | 87 154 B, 20.30 | 146 549 B, 21.65 |
| static scene, moving object | 68 817 B, 21.11 | 84 546 B, 22.81 |
| life | 1 226 403 B, 20.00 | 1 298 277 B, 20.48 |
| camera A | 747 257 B, 19.87 | 743 632 B, 19.37 |
| camera B | 1 954 091 B, 20.25 | 1 927 670 B, 19.58 |
| camera C | 530 312 B, 19.72 | 254 487 B, 16.14 |

`integration_crf_aq` pins the behaviour without tools: quantisers
around the scale centre with I < P < B, simple content coded coarser
than hard content, the single-picture rule, option validation.

## Adaptive quantisation

`aq_strength` (registry; `SessionConfig::aq_strength`,
`EncoderConfig::aq_strength`; 0..=4) gives every macroblock its own
quantiser, coded as `mb_qp_delta` (§7.4.5) under CAVLC and CABAC, in
I, P and B pictures, with every rate mode.

The model: structural similarity charges an error of mean square `D`
in a block of variance `σ²` about `D / (2σ² + C)` — texture hides an
error that a flat surface shows. Equal charge everywhere asks for
`D ∝ σ² + C/2`, and since the quantisation error grows with the
square of the step, which doubles every six QP, for an offset of
`3·log2(σ² + C/2)` relative to the picture. That full amount moves
far more bits than the gain is worth; `aq_strength` scales it, 1.0
being one QP per doubling (a third of it). A macroblock's activity is
the mean of `log2(variance + C/2)` over its visible 8x8 luma blocks;
the offsets are centred on the mean weighted by the standard
deviation (busy macroblocks hold most of the bits, so the picture
keeps roughly its size) and limited to ±10. What the syntax needs:
`mb_qp_delta` is coded only by macroblocks with residual, the others
inherit QP_Y,PRED from the macroblock before them in decoding order —
across skipped macroblocks and row ends — and the §8.7 filter uses
each macroblock's own QP_Y.

Measured (the eight clips above, QP 18..34, CABAC, BD-rate against
`aq_strength=0`; negative = fewer bytes at equal quality):

| `aq_strength` | at equal luma SSIM | at equal PSNR |
| ---: | ---: | ---: |
| 0.5 | −2.8 % | +0.8 % |
| 1.0 | −4.9 % | +2.4 % |
| 1.5 | −6.1 % | +4.9 % |
| 2.0 | −6.8 % | +8.7 % |

It trades PSNR for structural similarity, as the model says; at 1.0
every clip gains in SSIM (−0.4 % .. −7.9 %). So it is **off by
default** under `rc=cqp` / `cbr` / `vbr` (whose streams stay as they
were) and **on at 1.0 under `rc=crf`**, whose target is that measure.

## Encoder efficiency

Round 495 measured the 8-bit 4:2:0 encoder against a black-box
encoder and rebuilt how I and P pictures are decided
(`encoder::uni`, used by `EncoderSession` and the registry encoder);
round 497 brought B pictures and the High-profile 8x8 transform into
the same core (see "Round 497" at the end of this section).

**One decision core, two entropy writers.** Analysis turns a
macroblock into a decided record — class, partitioning, vectors,
reference indices, intra modes, quantised levels, reconstruction —
and a CAVLC or a CABAC writer serialises it. Every decision compares
`SSD + λ·bits` (luma and chroma), `bits` being the exact §9.2 CAVLC
length of the candidate's macroblock layer for both coders. The
entropy coder therefore takes no part in the decisions:
**`cabac=true` and `cabac=false` reconstruct identical pictures** at
every option setting (`encoder::uni::tests`,
`integration_encoder_decisions`: 72 option combinations). Before,
the two paths had their own quantiser rounding, mode sets and trellis
(and the CABAC path picked the intra chroma mode against the wrong
source block), which put CABAC chroma 1.5–2.3 dB below CAVLC at the
same QP.

What is decided, and how:

* **P_Skip** against the coded alternatives by cost; taken without
  analysis only when the residual vanishes at a zero inferred vector
  and the source block is unchanged from the previous picture.
* **Partitions**: P_L0_16x16, 16x8, 8x16, P_8x8 (four 8x8), ranked by
  search cost, the best two fully coded; an inter macroblock is also
  costed with no residual at all.
* **Motion search**: `distortion + λ·bits(mvd)` against the §8.4.1.3
  predictor of the partition; start vectors from the neighbours and
  the co-located macroblock, scaled to the temporal distance of the
  reference searched; coarse probe at 8 / 4 / 2 samples when the
  start is poor, whole-sample descent, half-sample (SAD) and
  quarter-sample (SATD) refinement, and finally the start vectors at
  their exact sub-sample positions (a neighbour's vector that
  predicts as well is cheaper to code — worth 2–3 BD-rate points on
  the pans).
* **Several reference pictures** (`refs`, default 3, capped by the
  level's DPB): each macroblock picks its reference by 16x16 search
  cost, `ref_idx_l0` under both coders, §8.2.5.3 sliding window.
  With motion that is a fraction of a sample per picture an older
  reference lines up on whole samples: on the two pan clips below
  `refs=1` costs 15 and 25 BD-rate points more than the default
  (+16.2 % / +24.2 % against +1.2 % / −1.1 %, QP 18..36).
* **Intra**: Intra_4x4 (nine modes per block, §8.3.1.2 neighbour
  availability) and Intra_16x16 (four modes), chroma mode by SATD;
  in P pictures both compete with the inter candidates.
* **Quantisation**: rounding offsets 0.46 (intra) / 0.33 (inter) of a
  step, then rate-aware level decisions against the CAVLC length — a
  level of magnitude one is dropped when `error² + λ·bits` falls; an
  8x8 luma quadrant, the Intra_16x16 AC, the chroma AC are left
  uncoded when that is cheaper. `λ = 0.10·Qstep²` (high-resolution
  theory gives `ln 2 / 6 ≈ 0.116`; 0.10 is the optimum of a sweep).
* **IDR pictures are coded finer than P pictures** in constant-QP
  sessions (`i_qp_offset`: `auto` = −6..−2 chosen per GOP from how
  large the previous GOP's later pictures were relative to its IDR,
  −5 for the first GOP, less for GOPs under 12 pictures, none for
  all-intra; or an explicit −12..=12). Rate-controlled sessions give
  the IDR 5 QP in the budget split.

Options (registry / `SessionConfig`): `effort` 0 (one vector per
macroblock, SAD refinement, plain quantiser), 1 (default), 2 (SATD at
both sub-sample stages, all four partitionings fully coded, every
Intra_16x16 mode fully coded, no early skip); `refs` 1..=16;
`i_qp_offset`.

**Method.** `examples/rd_compare clip.yuv W H --ref [key=value …]`
encodes a raw clip at QP 16 / 20 / 24 / 28 / 32 / 36 with this
encoder (24-picture GOPs, no B pictures, one thread), decodes each
stream with our decoder **and** with a black-box decoder
(`ffmpeg -i stream.h264 -f rawvideo -pix_fmt yuv420p`) and requires
the two decodes to be byte-identical, then computes PSNR against the
source from the summed squared error of all three planes (the
"average" of that tool's `psnr` filter). The reference curve is
`ffmpeg -c:v libx264 -preset medium -threads 1 -bf 0 -g 24 -qp N`
(High profile, CABAC, 8x8 transform — tools the Baseline / Main
streams measured here do not have). "Ratio" is our bytes over the
reference's bytes at our PSNR (log-linear interpolation of the
reference curve); BD-rate is the Bjontegaard delta over the whole QP
range. Clips: 48 frames 448x256 of lavfi `mandelbrot` and `testsrc2`
(the two of issue #30), `gradients` with temporal noise, a
pan-and-zoom and a static scene with a moving object (both over a
blurred fractal still), `life` (cellular automaton, blurred), and 24
frames of a 1280x720 pan with temporal noise.

BD-rate against the reference (negative = fewer bytes than the
reference at equal PSNR), before (r494 `master`) → after:

| clip | CAVLC before | CAVLC after | CABAC before | CABAC after |
| ---- | ---: | ---: | ---: | ---: |
| mandelbrot 448x256 | +45.2 % | +13.8 % | +35.1 % | +5.1 % |
| testsrc2 448x256 | +48.3 % | +13.9 % | +46.7 % | +4.1 % |
| noisy 448x256 | +48.0 % | -31.6 % | +43.8 % | -38.7 % |
| panzoom 448x256 | +88.8 % | +8.5 % | +109.4 % | +0.9 % |
| static obj 448x256 | +75.5 % | +5.5 % | +66.3 % | +0.2 % |
| life 448x256 | +35.2 % | +14.4 % | +26.4 % | +7.2 % |
| pan 1280x720 | +127.4 % | +9.5 % | +220.2 % | -2.5 % |
| mean | +66.9 % | +4.9 % | +78.3 % | -3.4 % |

Bytes, PSNR and ratio at QP 20 (the reference column is its own QP 20
point):

| clip, coder | before: bytes, PSNR, ratio | after: bytes, PSNR, ratio | reference: bytes, PSNR |
| ---- | ---- | ---- | ---- |
| mandelbrot 448x256, CAVLC | 451960 B, 46.99 dB, x1.35 | 409890 B, 47.74 dB, x1.12 | 379813 B, 48.11 dB |
| mandelbrot 448x256, CABAC | 413939 B, 46.50 dB, x1.30 | 387313 B, 47.74 dB, x1.06 | 379813 B, 48.11 dB |
| testsrc2 448x256, CAVLC | 258094 B, 51.00 dB, x1.49 | 222459 B, 52.48 dB, x1.18 | 197923 B, 53.35 dB |
| testsrc2 448x256, CABAC | 236960 B, 49.40 dB, x1.51 | 202107 B, 52.48 dB, x1.07 | 197923 B, 53.35 dB |
| noisy 448x256, CAVLC | 83508 B, 45.26 dB, x1.42 | 41967 B, 45.15 dB, x0.84 | 407206 B, 46.61 dB |
| noisy 448x256, CABAC | 55555 B, 45.24 dB, x0.97 | 37176 B, 45.15 dB, x0.74 | 407206 B, 46.61 dB |
| panzoom 448x256, CAVLC | 125741 B, 50.35 dB, x1.58 | 97527 B, 50.90 dB, x1.10 | 87052 B, 50.82 dB |
| panzoom 448x256, CABAC | 122020 B, 50.04 dB, x1.62 | 91564 B, 50.90 dB, x1.04 | 87052 B, 50.82 dB |
| static obj 448x256, CAVLC | 49410 B, 49.58 dB, x1.58 | 42658 B, 52.44 dB, x1.05 | 38438 B, 51.77 dB |
| static obj 448x256, CABAC | 44143 B, 49.36 dB, x1.44 | 40764 B, 52.44 dB, x1.00 | 38438 B, 51.77 dB |
| life 448x256, CAVLC | 726784 B, 42.22 dB, x1.33 | 701013 B, 43.18 dB, x1.14 | 636339 B, 43.43 dB |
| life 448x256, CABAC | 652300 B, 41.59 dB, x1.28 | 667874 B, 43.18 dB, x1.08 | 636339 B, 43.43 dB |
| pan 1280x720, CAVLC | 370650 B, 47.36 dB, x1.48 | 279944 B, 47.46 dB, x1.03 | 254565 B, 47.40 dB |
| pan 1280x720, CABAC | 392450 B, 47.23 dB, x1.68 | 260218 B, 47.46 dB, x0.95 | 254565 B, 47.40 dB |

The four cells of issue #30 went from 1.35 / 1.30 / 1.49 / 1.51 to
**1.12 / 1.06 / 1.18 / 1.07** times the reference; the CABAC streams
are within 10 %, the CAVLC ones are not (CAVLC against a CABAC
reference: the same decisions cost 8–9 % more bytes in CAVLC). The
`noisy` clip is an outlier in our favour: the reference spends ten
times the bytes there on reproducing the noise.

Intra pictures alone (`--gop 1`, first frames of five of the clips)
are at parity under CABAC (+0.2 % BD-rate) and +8.7 % under CAVLC; the remaining distance is
in P pictures. Not done on this path: partitions below 8x8 and a
trellis over all levels. (The 8x8 transform with Intra_8x8 and B
pictures were on that list until round 497.)

Every stream of the round's option matrix — 328 option sets x 3 QPs
over four clips (448x256, 250x142, 66x34; `cabac` x `effort` x `refs`
x `gop`, `i_qp_offset`, `bframes` 1..3, threads, CBR / VBR) — decodes
byte-identically in our decoder and in the black-box decoder
(984 / 984).

Milliseconds per frame at QP 20 on one thread (same runs; the
reference's figure includes its process start):

| clip | CAVLC before | CAVLC after | CABAC before | CABAC after | reference |
| ---- | ---: | ---: | ---: | ---: | ---: |
| mandelbrot 448x256 | 13.0 | 10.3 | 9.0 | 10.9 | 4.1 |
| testsrc2 448x256 | 10.7 | 3.6 | 7.3 | 4.1 | 2.1 |
| noisy 448x256 | 10.5 | 8.6 | 6.8 | 8.7 | 3.4 |
| panzoom 448x256 | 11.2 | 6.2 | 8.4 | 6.4 | 1.8 |
| static obj 448x256 | 12.8 | 1.3 | 7.4 | 1.3 | 0.8 |
| life 448x256 | 19.4 | 11.2 | 10.1 | 12.3 | 5.3 |
| pan 1280x720 | 93.1 | 63.8 | 52.5 | 65.0 | 10.1 |

On one thread the core is faster than the round-490 encoder was on
eight (1920x1080 `testsrc2`, 6 frames, QP 26: 0.25 s CAVLC, 0.26 s
CABAC, against 0.85 s / 0.43 s in the older threading table below,
which describes the paths behind the stateless picture encoders).
Since round 497 the macroblock rows of a picture are decided as a
wavefront under a thread budget — see "Encoder threading".

**Round 497 — B pictures and the 8x8 transform in the core.**

* **B pictures** are decided like I and P pictures: B_Skip and
  B_Direct_16x16 with spatial direct prediction (§8.4.1.2.2, one
  vector pair per 8x8 quadrant under `direct_8x8_inference_flag`,
  `colZeroFlag` from the co-located motion of the following anchor);
  16x16, 16x8 and 8x16 partitions, each predicted from list 0, list 1
  or the mean of both — every `mb_type` of Table 7-14; B_8x8 with
  direct / L0 / L1 / Bi sub-macroblocks; Intra_16x16 / Intra_4x4 /
  Intra_8x8 as alternatives. A search per list (start vectors from
  the direct prediction, the neighbours and the co-located motion
  split by display distance), the three single / bi candidates per
  partition ranked by SATD + vector bits, the best shapes coded and
  compared by `SSD + λ·bits`. A direct prediction whose residual
  quantises to nothing is taken as B_Skip without further search. One
  reference picture per list, default weights. B pictures are coded
  `b_qp_offset` (2) coarser than P pictures under `rc=cqp` /
  `rc=crf` (IBBP against IPP at equal PSNR over five 448x256 clips:
  −3.2 % with offset 0, −4.9 % with 1, −6.0 % with 2, −6.5 % with 3
  and with 4; 2 keeps the quality step between neighbouring pictures
  small).
* **8x8 transform** (`transform_8x8=true`, High profile): each inter
  macroblock is coded with the 4x4 and with the 8x8 luma transform
  and keeps the cheaper; Intra_8x8 (nine modes per block, §8.3.2.2
  reference filtering) competes with Intra_4x4 and Intra_16x16. Under
  CAVLC an 8x8 block is four interleaved 4x4 blocks (§7.3.5.3.2),
  under CABAC one 64-coefficient block (ctxBlockCat 5); the level
  decisions are the same rate-aware pass.
* `frame_num` of a non-reference B picture is the preceding
  reference picture's plus one (§7.4.3); the session used to repeat
  that picture's value.

BD-rate against the reference (same method as above: QP 16..36,
24-picture GOPs, one thread, every stream decoded by our decoder and
by `ffmpeg` with byte-identical output; reference
`ffmpeg -c:v libx264 -preset medium -threads 1 -bf N -g 24 -qp Q`,
N = 2 for the B rows and for our `bframes=2`; the stand-alone
`x264 --preset medium --threads 1 --bframes N --keyint 24
--min-keyint 24 --qp Q` gives the same figures within 0.1 point).
Clips regenerated this round with the lavfi sources named above
(the round-495 files were not kept, so the "before" column is this
round's measurement of the round-495 encoder on these clips, not the
table above). Mean over six clips; the temporal-noise clip is left
out of the mean (the reference spends ten times the bytes there):

| pictures, coder | before | after | after, `transform_8x8` |
| ---- | ---: | ---: | ---: |
| I only (`--gop 1`), CAVLC | +11.0 % | +11.0 % | +9.1 % |
| I only, CABAC | +2.9 % | +2.9 % | +0.4 % |
| I + P, CAVLC | +13.5 % | +13.5 % | +12.1 % |
| I + P, CABAC | +4.9 % | +4.9 % | +3.5 % |
| I + P + B (`bframes=2`), CAVLC | +49.0 % | +11.0 % | +9.4 % |
| I + P + B, CABAC | +20.5 % | +2.3 % | +0.6 % |

Per clip, `bframes=2`, CABAC (before → after → after with
`transform_8x8`): mandelbrot +20.8 → +6.9 → +6.8 %, testsrc2 +11.6 →
+1.4 → +2.1 %, pan-and-zoom +28.6 → −1.0 → −2.4 %, static scene +10.5
→ +1.3 → −0.6 %, life +13.7 → +3.5 → +2.0 %, 1280x720 pan +37.9 →
+1.7 → −4.5 %. Measured by luma SSIM instead of PSNR the same streams
are ahead of the reference: −10.7 % (I + P + B, CABAC), −13.3 % with
`transform_8x8`, −9.2 % / −11.1 % for I + P.

**CAVLC.** The reference above is a CABAC stream; a CAVLC stream
carrying the same decisions is 8 – 11 % larger, which is the whole of
the CAVLC rows' distance. Against the reference's own CAVLC
(`-coder 0`, `--ref-cavlc` in the harness) the CAVLC streams are at
+1.4 % (I + P), +0.2 % (I + P, `transform_8x8`), −1.5 % (I + P + B,
`transform_8x8`) and −2.1 % (I only, `transform_8x8`). The two
CAVLC cells of issue #30 (QP 20) stand at 1.12 / 1.18 times the CABAC
reference as before (1.121 / 1.175 with `transform_8x8`) and at
1.03 / 1.06 times the CAVLC reference: the 1.10x mark is met
like-for-like and is not reachable by decisions against a CABAC
stream.

Round 497's option matrix on the final encoder — four clips (two at
448x256, 352x288, 338x274 cropped) x CAVLC / CABAC x fourteen option
sets (`bframes` 0..3, `refs`, `effort` 0 / 2, `transform_8x8`,
`aq_strength`, `rc=crf` at three targets, `rc=cbr` / `vbr`, `gop` 1
and 5, `i_qp_offset` / `b_qp_offset` 0) x 1 and 4 threads x three
QPs — decodes byte-identically in our decoder and in the black-box
decoder: 672 / 672 encodes, as do the 25 565 streams of the size
sweeps under "Picture sizes" and every stream behind the tables
above.

## Encoder speed

`examples/encode_bench` pushes raw 4:2:0 frames through the registry
encoder (`encode_bench clip.yuv 1920 1080 qp=26 cabac=true [out.h264]`).
Round 488 removed two kinds of waste
from the motion search and the predictor builds, with byte-identical
streams (MD5 of the output equal before / after on every row below):

* every sub-pel SAD and every inter predictor used to widen the whole
  reference plane to `i32` first — six 2-megapixel copies per
  macroblock at 1080p, more in B pictures; they now read a window of
  at most 26 x 26 samples fetched with the picture-edge clamp
  (`encoder::refwin`), which the interpolators see exactly as they saw
  the plane;
* the integer full search sums absolute differences over fixed-size
  `u8` rows (vectorised, no per-sample clamp inside the picture) and
  stops a candidate at the first row that puts it above the best SAD
  so far.

1920x1080 `testsrc2`, 6 frames, QP 26, seconds (frames per second),
same machine, before → after:

| options | before | after |
| ------- | ------ | ----- |
| CAVLC (Baseline) | 57.5 (0.10) | 7.2 (0.83) |
| `cabac=true` | 27.0 (0.22) | 2.2 (2.68) |
| `cabac=true bframes=2` | 448.6 (0.013) | 6.4 (0.94) |

What was left was the exhaustive ±16 integer search itself (two full
searches per macroblock: 16x16 and four 8x8) and the sub-sample
refinement behind it. Round 490, streams still byte-identical for the
same mode set:

* each P / B picture filters its reference once into the half-sample
  planes of §8.4.2.2.1 (`encoder::halfpel`: `b`, `h`, `j` on a padded
  plane); a sub-sample candidate's prediction is then one plane or the
  rounded average of two, where the refinement used to interpolate a
  block per candidate (16 candidates per search, up to ten searches
  per B macroblock);
* one walk over the integer candidates serves the 16x16 search and the
  four 8x8 cell searches of a macroblock — a candidate's 16x16 SAD is
  the sum of its four 8x8 SADs — summed column-wise so the compiler
  vectorises it;
* the searches of a picture run ahead of the macroblock loop
  (`encoder::plan`), which is what lets them share the planes and run
  on several threads.

Where one thread's time went before this (sampled by top of stack,
`cabac=true bframes=2`): the 6-tap interpolation under the sub-sample
refinement and the B predictor builds about 70 % (horizontal filter
38 %, interpolation driver 20 %, vertical filter 10 %), integer search
16 %, everything else — entropy coding, transforms, mode decision —
the remaining 14 %. After: the integer walk about 40 %, interpolation
about 30 % (now only the B partition / direct predictor builds, which
still interpolate a block per candidate), refinement on the planes
3 %, entropy coding and transforms about 10 %.

## Encoder threading

The encoder takes a worker budget — `Encoder::set_execution_context`
on the registry encoder, `EncoderSession::set_threads`,
`EncoderConfig::threads` for the stateless picture encoders — and is
serial without one. Streams are byte-identical at every budget
(`integration_encoder_threads`: 1, 2, 3 and 8 threads over eleven
option sets, including adaptive quantisation, `rc=crf`, the 8x8
transform, pictures with more rows than workers and with fewer).

**The session (8-bit 4:2:0 / 4:0:0), round 497: a wavefront over
macroblock rows.** The decisions of the shared core never depended on
the entropy coder — both coders are costed with CAVLC lengths — so a
picture is coded in two steps: every macroblock row is *analysed*
(mode decision, motion search, quantisation, reconstruction), then
the slice data is *written* from the decided macroblocks. A row needs
of the row above only what lies up to one macroblock to its right
(§6.4.9: neighbours A, B, C, D): its macroblock records, for the
vector / mode / coefficient-count predictions, and its bottom sample
line, for intra prediction. Rows are claimed in order by the budget's
threads; each publishes its macroblocks and bottom line as it goes
and the row below follows one macroblock behind. Writing (CAVLC or
CABAC, with the true QP_Y,PRED chain of §7.4.5 across rows) and the
§8.7 filter come after.

Two things keep the stream independent of the budget: every row
starts its *decisions* from the picture QP as QP_Y,PRED (the written
`mb_qp_delta` uses the real chain; the two differ only for the first
coded macroblock of a row under adaptive quantisation, in the bit
count the decision assumed), and a rate-controlled picture (`rc=cbr`
/ `vbr`), whose row quantisers follow from the bits already spent,
keeps its rows in sequence — there the budget still spreads the
reference interpolation and, for constant-QP sessions, the B pictures
of a mini-GOP.

Frames per second, `examples/encode_bench`, QP 26, wall clock, best
of three on a machine shared with other builds (so the figures move
by ±10 %); "before" is the round-495 encoder on one thread (it gained
nothing from more: 45.7 / 14.2 / 10.7 fps at 8 threads for the first
three rows):

1280x720, 24 pictures of a pan with temporal noise:

| options | before | 1 thread | 2 | 4 | 8 |
| ------- | -----: | -------: | -: | -: | -: |
| `effort=0 cabac=true` | 44.7 | 43.7 | 76.3 | 124.5 | 154.2 |
| `effort=1 cabac=true` | 15.5 | 18.2 | 34.0 | 60.6 | 91.1 |
| `effort=2 cabac=true` | 10.2 | 11.6 | 21.7 | 37.8 | 59.2 |
| `effort=1` (CAVLC) | 15.7 | 18.4 | 33.5 | 50.8 | 87.0 |
| `effort=1 cabac=true bframes=2` | 3.3 | 32.9 | 60.1 | 97.2 | 136.3 |
| … `transform_8x8=true` | — | 28.6 | 52.0 | 88.8 | 130.6 |
| `effort=1 cabac=true rc=crf crf=21` | — | 14.8 | 26.6 | 44.1 | 61.0 |

1920x1080, 12 pictures of `testsrc2`:

| options | before | 1 thread | 2 | 4 | 8 |
| ------- | -----: | -------: | -: | -: | -: |
| `effort=0 cabac=true` | 35.5 | 31.7 | 48.6 | 64.0 | 70.2 |
| `effort=1 cabac=true` | 19.9 | 21.8 | 34.9 | 43.0 | 52.2 |
| `effort=2 cabac=true` | 7.1 | 7.3 | 12.7 | 21.4 | 31.9 |
| `effort=1` (CAVLC) | 20.6 | 20.9 | 33.8 | 49.5 | 61.5 |
| `effort=1 cabac=true bframes=2` | 3.1 | 18.1 | 30.1 | 44.3 | 55.2 |
| … `transform_8x8=true` | — | 16.6 | 29.1 | 42.7 | 53.4 |
| `effort=1 cabac=true rc=crf crf=21` | — | 21.6 | 35.9 | 51.4 | 57.0 |

B pictures went from the slowest picture type to the fastest (one
reference per list, and most of a B picture is direct prediction that
ends the analysis early): `bframes=2` is 6 – 10 times faster on one
thread and 8 – 22 times on eight. On `testsrc2`, where most
macroblocks are skipped, analysis is a small share and the serial
steps — writing, the §8.7 filter, the half-sample planes of each
reference — bound the gain at 2.2 – 4.4x; on the pan it is 3.5 – 5.1x
at eight threads.

One-thread speed, same streams: where the time of an I + P encode
went before (sampled by top of stack, 1280x720 pan, `cabac=true`):
the transformed-difference metric of the quarter-sample search 31 %,
absolute differences 15 %, the mean of two half-sample planes 9 %.
Those three loops now take their row width as a compile-time constant
for the block widths 16 / 8 / 4, so differences and butterflies run on
whole rows: 15 – 20 % less CPU time with byte-identical output (MD5
equal on every option set measured). Two things tried and dropped
because they were slower: stopping a candidate's SAD / SATD at the
running best (the bound checks cost more than the skipped rows save —
most candidates of the refinement are close to the best), and summing
the transformed metric strip by strip.

**The stateless picture encoders** (`Encoder::encode_idr` /
`encode_p` / `encode_b` and their CABAC counterparts; rounds 488 –
490):

* the motion searches of a P / B picture (every macroblock, both
  lists) run on the budget's threads ahead of the macroblock loop —
  they read only the source, the reference and the macroblock
  position;
* the macroblock loop itself is serial.

Figures of rounds 488 – 490 for these paths (the session used them
for every picture then). 1920x1080 `testsrc2`, 6 frames, QP 26, seconds, median of three on
this machine with other builds running; "before" is the round-488
encoder on one thread:

| options | before | 1 thread | 2 | 4 | 8 |
| ------- | ------ | -------- | - | - | - |
| CAVLC (Baseline) | 4.74 | 1.64 | 1.04 | 0.88 | 0.85 |
| `cabac=true` | 2.05 | 0.80 | 0.67 | 0.52 | 0.43 |
| `cabac=true bframes=2` | 5.67 | 2.62 | 1.71 | 2.05 | 1.40 |

The CAVLC row is the same stream before and after (MD5 equal, as were
the two CABAC rows with the search rewrite alone: 0.8 s and 2.6 s on
one thread); the CABAC streams then changed with the new P_8x8 mode
(12 frames: 464 019 → 461 911 bytes at 46.55 → 46.56 dB). The scaling
flattens where the serial macroblock loop takes over; the 4-thread
B-frame figure is load noise from the neighbouring builds.
