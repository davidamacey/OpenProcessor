# Sharpness thresholds on the 1024 px scale

Question: after the signals picture moved from a long edge of 2048 px to 1024 px (so film grain and
sensor noise no longer score as detail, `engine/crates/frame_engine/tests/signals_grain.rs`), where do the three
constants that read `photo_signals.sharpness` belong?

Decision: the default blur limit (`DEFAULT_BLUR_MAX`, was 30) is **60**; `SHARP_SPAN` stays **4.0**
(full marks at 4 x 60 = 240); the print neutral quality (`NEUTRAL_SHARPNESS`) stays **0.5** (a sharpness of
120). Libraries stored at the old scale are re-analysed (see the end).

## Why the old numbers have no fit to reuse

The three constants were set by design (the culling card, the memories card) and never fitted: the commits
that add them (`df3fc0959`, `d755d8125`, `216608405`) state no data. The only recorded behaviour is what
they do to a library: the blur limit of 30 suggested a reject for about 1 photo in 70, and the memories
note (`photo_look.py`) records that sharpness is "far above the blur limit for 90 percent of a real
library". The method here keeps that behaviour: each new constant is the value of the new-scale
distribution at the quantile the old constant sat at on the old-scale distribution.

## Data

Sharpness was measured on the CPU with the engine's definitions
(`scripts/research/photo_quality/sharpness_scales.py`: integer grey, mirrored 4-neighbour Laplacian,
Lanczos fit) at both edges for the same photos.

| Set | Photos | Long edge | Parity of the CPU value with the engine's stored value (2048 px) |
|---|---|---|---|
| A real phone and camera library (private, read in place, aggregates only) | 4,289 (3,953 HEIC, 336 JPEG and PNG) | all above 2048 px | p5 0.990, p50 0.998, p95 1.006 |
| Wikimedia Commons event and face photos (public, `artifacts_local/datasets/commons_*`), seeded sample | 1,500 | 93 % above 1024 px | not stored; same code path |

Percentiles of sharpness (variance of the Laplacian):

| Set, scale | p1 | p5 | p10 | p25 | p50 | p75 | p95 |
|---|---|---|---|---|---|---|---|
| library, 2048 px | 24 | 95 | 206 | 457 | 1,008 | 2,009 | 5,439 |
| library, 1024 px | 48 | 216 | 406 | 856 | 1,614 | 2,906 | 6,869 |
| public, 2048 px | 33 | 84 | 135 | 346 | 892 | 2,305 | 7,620 |
| public, 1024 px | 56 | 139 | 209 | 466 | 1,044 | 2,435 | 6,836 |

The new scale reads higher for large photos (a downscaled edge is steeper per pixel; the median ratio
new/old is 1.59 for the library) and lower for the softest, grainy ones (p1 of the ratio 0.82), the effect
the change was made for. Photos at or below 1024 px are unchanged (ratio 1.00).

## Fit

| Constant | Old (2048 px) | Share of photos it flagged (library / public) | Same quantile at 1024 px (library / public) | New |
|---|---|---|---|---|
| `blur_max` | 30 | 1.5 % / 0.9 % below | 64 / 53 | **60** |
| full marks (`SHARP_SPAN x blur_max`) | 120 | 94.3 % / 92.0 % at or above | 246 / 179 | **240** (4.0 x 60) |
| print neutral (`0.5 x SPAN x blur_max`) | 60 | 3.8 % / 3.2 % below | 151 / 108 | **120** (0.5 stays) |

At the new constants: below 60, 1.5 % of the library (as before) and 1.3 % of the public set; at or above
240, 94.4 % and 87.8 %; below 120, 3.1 % and 3.9 %. The library is the real use, so its quantile leads;
the public set (mostly smaller, already-edited photos) pulls each value down a little, and each new value
sits between the two fits. An unmeasured photo keeps the quality 0.5, so the neutral stays `UNMEASURED`.

## What this does not show

A known-blur ladder (public photos blurred by a Gaussian of 0.03 %, 0.06 %, 0.1 % and 0.2 % of the long
edge, 300 photos) shows that the old limit was not a fixed blur severity either: a blur of 0.06 % of the
long edge fell below 30 for 25 % of photos at 2048 px and below 60 for 9 % at 1024 px; at 0.1 % it was
70 % and 54 %; at 0.2 % and above, 100 % for both. The new limit is therefore a little more tolerant of
mild blur than the old one on blurred test photos while flagging the same share of real photos. A judged
blur set would fix the limit by blur severity; none exists in the repo, so the operating point on real
photos is kept.

## Re-analysis

Stored values are on the scale of their analyser row (`long_edge` is part of the analyser identity).
On the running stack: the library project holds 4,289 photos under the 2048 px row (the 1024 px row
holds only its 200 videos), so these photos need the re-analysis; the thresholds above apply only to rows
of the 1024 px analyser. Every other project that carries 2048 px rows is test data from earlier waves.
