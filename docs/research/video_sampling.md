# Video frame sampling for moment search (run RV2)

Snapshot of 2 December 2026, measured at `int/ch14` 4de8b60c6 plus the lane's scripts. Stack: the research compose
project on GPU 0 serving the PE core encoder, later MobileCLIP2-S2 (images 0.6.0-c10-911759420), one library (`rv-sampling-pe`), frames
extracted by the product ffmpeg (Jellyfin 8.1.3). Host load was 18 to 58 during the runs (other sessions' builds and
tests); the numbers are retrieval scores, not timings, so load does not touch them. Both legs are done: PE first,
then the same library re-embedded with MobileCLIP2-S2 after the deployment-wide switch.

## Bars (fixed before any score is read)

Data: set V's 162 judged clips (the 158 Commons clips and the four long films, 181 minutes at 4 fps) and the 63 moment
queries of `truth/moment_truth.json`. Eight queries have no judged span and are listed, not scored; 55 queries are
scored.

Metrics, per query, averaged over the scored queries (the gate's own row, `INTERFACE.md` D7):

- Hits are videos, ranked by the score of each video's best sampled frame; the moment of a hit is that frame's time.
- A hit is correct when its video holds a judged span for the query and the moment lies inside that span with 2 s
  slack on both sides (time-in-span with 2 s slack).
- Recall at 10 = correct hits among the top 10 divided by the smaller of 10 and the number of relevant videos.
  Precision at 10 = correct hits divided by the hits returned. Time-in-span = correct hits divided by the hits that
  are on a relevant video.
- Span coverage (encoder-free) = share of judged spans that hold at least one sampled frame, within the slack.

Reference: the same frames as photos with every frame (4 fps, the densest grid). Every arm is a subset of those frames
and is scored from the one library's ranked lists; a frame's score does not depend on the other frames.

Bars:

1. Adopted arm = the cheapest (frames per video minute) whose recall at 10 is within 0.02 of the best arm on both
   encoders. The best arm is the best of the arms below (the 4 fps reference is excluded from "best"; it is the
   ratio's denominator).
2. Stop and report if no arm reaches 0.95 of the reference's recall at 10 on either encoder: the moment bar of the
   gate then needs the owner.
   The 8 s, 16 s and offset arms and the cap base (4 s instead of 2 s) were added after the first PE scores were
   seen, to locate the knee and test grid bias; they are marked "extra" and never count as the best arm, and the
   card's arms and bars were not changed.
3. Differences are also given with a paired bootstrap interval over queries (2,000 resamples, seed 14); a difference
   inside the interval is noise and the cheaper arm wins the tie.

Arms: uniform every 0.5, 1, 2 and 4 s (plus, beyond the card, 8 s and 16 s, and 2 s and 4 s sampled 1 s late to test
that the judged 2 s grid does not favour aligned samples); key frames only (key frame times from `ffprobe -skip_frame nokey`, snapped to
the 4 fps grid); uniform 2 s plus one extra frame after each scene change, where a change is a consecutive-sample
distance (1 - cosine of the library encoder's vectors) above a threshold, at three thresholds (the distance exceeded
by the top 5%, 10% and 20% of intervals, so the three arms cost about +5%, +10%, +20% frames; thresholds are in
distance units per encoder and are written into the Decision); both an `mid` variant (the extra frame is the middle of
the interval, all that two samples can say) and a `first` variant (the first frame past the threshold, which needs a
cheap per-frame signal; reported as an upper bound); TransNetV2 shots (`transnetv2-pytorch` 1.0.5, MIT, threshold
0.5) with the middle frame of every shot plus uniform 4 s. The cap on frames per video (`MAX_FRAMES_PER_VIDEO`) is
scored on the uniform 4 s arm (the arm the bar picks) by widening the interval of a long video so it holds at most 50,
100, 200 and 400 frames. The poster rule (best quality in the first third against the first frame, 40 clips) is judged blind on
side-by-side pairs.

## Method

The frames are extracted by the product ffmpeg (`fps=4`, long side at most 448 px, never upscaled), ingested as photos
into one library per encoder (`rv-` projects), and searched by the library's own text search with stacks not
collapsed. No picture is opened in Python.

Reproduce (the script is `scripts/research/video/sampling_eval.py`; set `RV2_SET_V`, `RV2_WORK`, `RV2_FFMPEG` and
`RV2_STAGE_HOST` first, see the script header; the run folder is on bulk storage, not the NVMe):

    extract    -> frames, durations, key frame times
    shots      -> TransNetV2 shots (CPU, own venv)
    stage      -> copy frames to the API source root; ingest -> library + frame table (--table-only after the run)
    collect    -> per-clip query lists (--part queries) and similarity rows (--part rows)
    score      -> arms table;  poster-prepare / poster-score -> the poster rule

The stack mounts only the NVMe `op-data` as a source root, so a staged copy of the frames (about 0.7 GB) has to sit
there during ingest; `unstage` removes it.

## PE results

Library: 162 videos (181 minutes), 43,319 frames at 4 fps; 42,778 became photos and 541 were stored as duplicates of a
byte-identical frame (static scenes); a duplicate takes the score of the frame before it. 55 queries scored (q006,
q007, q012, q015, q018, q022, q030 and q032 have no judged span). The library search answers at most 500 frames per
query with no cursor, so every query was run once per clip (folder filter), which gives each video's best frame
exactly. The scores are the library's cosine (no floor applied, so the product's floor is not part of these numbers).

Frames per video minute count every sampled frame; R@10, P@10 and time-in-span (tis) are the means over the 55
queries; "cover" is the share of judged spans holding a sampled frame within the slack; "vs ref" is R@10 over the 4 fps
reference; the last column is the paired bootstrap interval of the difference to the best card arm.

| Arm | frames / min | R@10 | P@10 | tis | cover | vs ref | diff to best, 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|
| 4 fps, every frame (reference) | 239.2 | 0.627 | 0.325 | 0.768 | 1.000 | 1.000 | [-0.134, -0.022] |
| uniform 0.5 s | 119.8 | 0.649 | 0.340 | 0.795 | 1.000 | 1.035 | [-0.109, -0.003] |
| uniform 1 s | 60.2 | 0.673 | 0.358 | 0.825 | 1.000 | 1.073 | [-0.081, +0.018] |
| uniform 2 s | 30.3 | 0.681 | 0.365 | 0.822 | 1.000 | 1.085 | [-0.076, +0.025] |
| **uniform 4 s** | **15.4** | **0.687** | 0.367 | 0.855 | 1.000 | 1.095 | [-0.045, +0.011] |
| uniform 8 s (extra) | 7.9 | 0.681 | 0.376 | 0.839 | 0.996 | 1.086 | [-0.078, +0.027] |
| uniform 16 s (extra) | 4.2 | 0.685 | 0.362 | 0.845 | 0.821 | 1.092 | [-0.061, +0.028] |
| uniform 2 s, offset 1 s (extra) | 29.8 | 0.660 | 0.349 | 0.795 | 1.000 | 1.052 | [-0.100, +0.012] |
| uniform 4 s, offset 1 s (extra) | 15.2 | 0.670 | 0.355 | 0.810 | 1.000 | 1.069 | [-0.089, +0.018] |
| key frames only | 34.4 | 0.646 | 0.342 | 0.782 | 1.000 | 1.030 | [-0.115, -0.002] |
| uniform 2 s + scene, top 5% (mid) | 31.8 | 0.679 | 0.364 | 0.826 | 1.000 | 1.083 | [-0.078, +0.023] |
| uniform 2 s + scene, top 5% (first) | 31.8 | 0.675 | 0.362 | 0.819 | 1.000 | 1.077 | [-0.082, +0.020] |
| uniform 2 s + scene, top 10% (mid) | 33.2 | 0.672 | 0.362 | 0.802 | 1.000 | 1.072 | [-0.085, +0.018] |
| uniform 2 s + scene, top 10% (first) | 33.2 | 0.675 | 0.362 | 0.819 | 1.000 | 1.077 | [-0.082, +0.021] |
| uniform 2 s + scene, top 20% (mid) | 36.2 | 0.663 | 0.356 | 0.794 | 1.000 | 1.057 | [-0.096, +0.010] |
| uniform 2 s + scene, top 20% (first) | 36.2 | 0.668 | 0.358 | 0.812 | 1.000 | 1.065 | [-0.092, +0.016] |
| TransNetV2 shots + uniform 4 s (best card arm) | 21.6 | 0.702 | 0.367 | 0.859 | 1.000 | 1.120 | best |
| uniform 4 s, cap 50 | 12.7 | 0.683 | 0.364 | 0.837 | 0.974 | 1.089 | [-0.048, +0.008] |
| uniform 4 s, cap 100 | 13.8 | 0.685 | 0.365 | 0.856 | 0.993 | 1.092 | [-0.047, +0.010] |
| uniform 4 s, cap 200 | 15.2 | 0.681 | 0.362 | 0.848 | 1.000 | 1.086 | [-0.049, +0.004] |
| uniform 4 s, cap 400 (no effect) | 15.4 | 0.687 | 0.367 | 0.855 | 1.000 | 1.095 | [-0.045, +0.011] |

Scene thresholds (1 - cosine of consecutive 2 s samples, PE): 0.318, 0.252 and 0.172 for the top 5%, 10% and 20% of
intervals. 252 of 5,325 intervals (4.7%) had no returned score for the next sample (long films, where the 500 nearest
frames of the example search did not reach it); they count as changed, which is certain for thresholds below the
lowest returned score (0.295 at the minimum, 0.65 at the median). The `mid` variant puts the extra frame in the
middle of the interval; `first` needs a per-frame signal the engine would have to compute on every decoded frame.

Poster rule (40 clips drawn with seed 14 among the Commons clips of at least 9 s; the first frame against the frame of
the first third with the best library quality, `sharpness_quality` with the default blur limit): 3 clips keep their
first frame; of the other 37 pairs, judged blind on side-by-side sheets with random sides (the judge is the lane model,
which did not read the key before answering), the quality rule won 13, the first frame 10 and 14 were ties (sign test
p = 0.68). The rule wins mainly where the first frame is black, dark or empty; elsewhere it is a tie.

## MobileCLIP results

Same library, re-embedded with MobileCLIP2-S2 through the library's encoder re-embed (175,979 vectors, no re-ingest;
the photo ids were checked unchanged on a clip before reuse of the PE frame table), the same 55 queries, the same arms.
The scene thresholds are in MobileCLIP's own distance scale: 0.473, 0.366 and 0.230 for the top 5%, 10% and 20% of
intervals. The best card arm here is uniform 1 s.

| Arm | frames / min | R@10 | P@10 | tis | cover | vs ref | diff to best, 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|
| 4 fps, every frame (reference) | 239.2 | 0.645 | 0.347 | 0.806 | 1.000 | 1.000 | [-0.057, -0.004] |
| uniform 0.5 s | 119.8 | 0.663 | 0.360 | 0.814 | 1.000 | 1.028 | [-0.028, +0.004] |
| uniform 1 s | 60.2 | 0.675 | 0.367 | 0.807 | 1.000 | 1.046 | best |
| uniform 2 s | 30.3 | 0.653 | 0.356 | 0.798 | 1.000 | 1.013 | [-0.047, +0.001] |
| uniform 4 s | 15.4 | 0.651 | 0.356 | 0.823 | 1.000 | 1.009 | [-0.056, +0.008] |
| uniform 8 s (extra) | 7.9 | 0.626 | 0.355 | 0.802 | 0.996 | 0.971 | [-0.108, +0.007] |
| uniform 16 s (extra) | 4.2 | 0.631 | 0.355 | 0.818 | 0.821 | 0.978 | [-0.102, +0.008] |
| uniform 2 s, offset 1 s (extra) | 29.8 | 0.654 | 0.367 | 0.786 | 1.000 | 1.013 | [-0.073, +0.015] |
| uniform 4 s, offset 1 s (extra) | 15.2 | 0.668 | 0.380 | 0.802 | 1.000 | 1.036 | [-0.063, +0.037] |
| key frames only | 34.4 | 0.648 | 0.356 | 0.793 | 1.000 | 1.004 | [-0.062, +0.006] |
| uniform 2 s + scene, top 5% (mid) | 31.8 | 0.655 | 0.358 | 0.800 | 1.000 | 1.015 | [-0.046, +0.005] |
| uniform 2 s + scene, top 5% (first) | 31.8 | 0.653 | 0.356 | 0.798 | 1.000 | 1.013 | [-0.047, +0.001] |
| uniform 2 s + scene, top 10% (mid) | 33.2 | 0.655 | 0.358 | 0.798 | 1.000 | 1.015 | [-0.045, +0.003] |
| uniform 2 s + scene, top 10% (first) | 33.2 | 0.649 | 0.353 | 0.795 | 1.000 | 1.007 | [-0.051, -0.001] |
| uniform 2 s + scene, top 20% (mid) | 36.2 | 0.651 | 0.355 | 0.794 | 1.000 | 1.010 | [-0.048, -0.002] |
| uniform 2 s + scene, top 20% (first) | 36.2 | 0.638 | 0.345 | 0.790 | 1.000 | 0.989 | [-0.064, -0.013] |
| TransNetV2 shots + uniform 4 s | 21.6 | 0.672 | 0.369 | 0.817 | 1.000 | 1.043 | [-0.038, +0.036] |
| uniform 4 s, cap 50 | 12.7 | 0.647 | 0.358 | 0.810 | 0.974 | 1.003 | [-0.064, +0.006] |
| uniform 4 s, cap 100 | 13.8 | 0.647 | 0.358 | 0.811 | 0.993 | 1.003 | [-0.063, +0.005] |
| uniform 4 s, cap 200 | 15.2 | 0.642 | 0.355 | 0.811 | 1.000 | 0.996 | [-0.068, +0.001] |
| uniform 4 s, cap 400 | 15.4 | 0.651 | 0.356 | 0.823 | 1.000 | 1.009 | [-0.056, +0.008] |

## Both encoders against the bar

Best card arm: PE 0.702 (TransNetV2 + 4 s), MobileCLIP 0.675 (uniform 1 s). An arm passes when its R@10 is within 0.02
of that on each encoder.

| Card arm | frames / min | PE R@10 | PE gap | MC R@10 | MC gap | passes both |
|---|---:|---:|---:|---:|---:|---|
| uniform 0.5 s | 119.8 | 0.649 | 0.053 | 0.663 | 0.012 | no |
| uniform 1 s | 60.2 | 0.673 | 0.029 | 0.675 | 0.000 | no |
| uniform 2 s | 30.3 | 0.681 | 0.022 | 0.653 | 0.022 | no (by 0.002) |
| uniform 4 s | 15.4 | 0.687 | 0.016 | 0.651 | 0.024 | no |
| key frames | 34.4 | 0.646 | 0.056 | 0.648 | 0.027 | no |
| 2 s + scene top 5% (mid) | 31.8 | 0.679 | 0.023 | 0.655 | 0.020 | no |
| 2 s + scene top 10% (mid) | 33.2 | 0.672 | 0.030 | 0.655 | 0.020 | no |
| other scene arms | 31.8 to 36.2 | 0.663 to 0.675 | 0.027 to 0.039 | 0.638 to 0.653 | 0.022 to 0.037 | no |
| **TransNetV2 shots + uniform 4 s** | **21.6** | 0.702 | 0.000 | 0.672 | 0.002 | **yes** |

## Findings

1. **Moment recall is nearly flat in density on both encoders.** PE stays between 0.65 and 0.69 from 0.5 s to 16 s;
   MobileCLIP between 0.63 and 0.68 (it does lose a little from 8 s on: 0.626 and 0.631). No arm differs from the
   best by more than the bootstrap interval except the dense reference and a few arms at the bottom of each table. The
   truth resolves 2 s and every span is padded by 2 s, so it cannot reward a finer grid, and more frames per video
   give more chances for an unjudged frame to outrank the judged moment (the 4 fps reference is the worst arm on PE
   and, with key frames, among the worst on MobileCLIP).
2. **The reference is not the ceiling.** Every arm up to 4 s reaches at least 1.00 of the 4 fps reference's recall at
   10 on both encoders and the worst arm 0.97, so the stop condition (no arm reaches 0.95) does not trigger.
3. **No consistent bias from the judged grid.** Sampling 1 s late loses 0.02 on PE (2 s: 0.681 to 0.660; 4 s: 0.687 to
   0.670) and gains on MobileCLIP (4 s: 0.651 to 0.668; 2 s: 0.653 to 0.654): differences of this size are noise at
   55 queries (the intervals are about +-0.04).
4. **Scene changes add frames and no recall.** On PE all six scene arms are at or below plain uniform 2 s; on
   MobileCLIP the best two are equal to it (0.655 against 0.653), for 5 to 20 percent more frames.
5. **Only TransNetV2 shots plus uniform 4 s passes the bar on both encoders** (0.702 and 0.672, both inside the noise
   of simpler arms), at 21.6 frames per minute. Its interval to the best arm contains zero on both encoders and to
   uniform 4 s as well.
6. **The two encoders disagree on the plain cadence**: PE puts uniform 4 s within 0.02 of its best, MobileCLIP puts
   it 0.024 away and prefers 1 s; uniform 2 s misses the bar by 0.0015 on PE and 0.0016 on MobileCLIP.

## Decision (final, with one choice left to the coordinator)

The bars hold on both encoders for exactly one card arm, TransNetV2 shots plus uniform 4 s. They do not hold for any
plain uniform arm, which is a disagreement of two thousandths to a hundredth that the 55 queries cannot resolve (the intervals
are about +-0.04). The coordinator chooses between:

- **A. The bar as written:** `SAMPLE_EVERY_S = 4.0` plus the middle frame of every TransNetV2 shot (a second
  model on every video; 21.6 frames per minute).
- **B. Recommended:** `SAMPLE_EVERY_S = 2.0`, no scene rule (30.3 frames per minute). It misses the bar by 0.0015 on
  PE and 0.0016 on MobileCLIP, has intervals that contain zero on both encoders, needs no second model, and is the
  hedge for per-frame faces and text (D4), which this truth does not test. It costs 40 percent more frames than A and
  is a deviation from the card's mechanical rule, which is why it is not written as final here.

Both options share:

- Scene rule: none besides A's shots. No uniform-plus-scene-change arm beats uniform 2 s on either encoder, so the
  "first frame after each scene change" of `INTERFACE.md` D3 has no support and is dropped.
- `MAX_FRAMES_PER_VIDEO = 900`: on the uniform 4 s arm a cap of 100 frames changes recall by -0.002 (PE) and -0.004
  (MobileCLIP), a cap of 200 by -0.006 and -0.009; only a cap of 50 loses span coverage (0.974). Set V has no video
  over 15 minutes, so a cap above 200 is a cost choice, not a measurement; 900 is one hour at 4 s and longer videos
  widen the step (at 2 s, 900 is 30 minutes).
- Poster rule: the frame with the best library quality in the first third. It removes black and empty first frames;
  its win over the first frame is not significant (13 to 10, 14 ties, p = 0.68, judged by the lane model, blind).
- A video floor is not needed on this evidence: the cosines used here had no floor applied, and the product floor
  was not part of the comparison.

Raw outputs: the run folder's `work/pe/` and `work/mc/` (`queries.json`, `rows.json`, `results.json`,
`score_table.txt`), `work/pe/poster/` (sheets, key, answers) and `work/shots/`.
