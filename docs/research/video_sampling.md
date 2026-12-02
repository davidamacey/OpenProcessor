# Video frame sampling for moment search (run RV2)

Snapshot of 2 December 2026, measured at `int/ch14` 4de8b60c6 plus the lane's scripts. Stack: the research compose
project on GPU 0 serving the PE core encoder (images 0.6.0-c10-911759420), one library (`rv-sampling-pe`), frames
extracted by the product ffmpeg (Jellyfin 8.1.3). Host load was 18 to 58 during the runs (other sessions' builds and
tests); the numbers are retrieval scores, not timings, so load does not touch them. The PE leg is done; the
MobileCLIP column is pending (the encoder switch is deployment-wide and arranged by the coordinator), so the Decision
is provisional.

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

## Findings

1. **Moment recall is flat in density.** From 0.5 s to 16 s between samples the recall at 10 stays between 0.65 and
   0.69; no arm differs from another by more than the bootstrap interval, except that the dense reference and 0.5 s are
   worse. More frames per video give more chances for an unjudged frame to outrank the judged moment, so denser is not
   better here. The truth resolves 2 s and every span is padded by 2 s, so it cannot reward a finer grid.
2. **The reference is not the ceiling.** Every arm reaches at least 1.03 of the 4 fps reference's recall at 10, so the
   stop condition (no arm reaches 0.95 of the reference) does not trigger.
3. **The judged grid favours aligned samples by about 0.02 recall** (uniform 2 s: 0.681 on the grid, 0.660 off it;
   4 s: 0.687 against 0.670), inside the interval; real videos have no such grid, so the off-grid rows are the
   fairer estimate of a plain uniform arm (0.66 to 0.67).
4. **Scene changes add frames and no recall.** All six scene arms are at or below plain uniform 2 s (0.663 to 0.679
   against 0.681) at 5 to 20 percent more frames. Key frames alone are worse (0.646).
5. **TransNetV2 gives the best number, 0.702, and its interval to uniform 4 s contains zero** (+0.015 for 40 percent
   more frames and a second model on the CPU).

## Decision (provisional on PE; final after the MobileCLIP leg)

By the bar (cheapest card arm within 0.02 of the best on both encoders), on PE:

- `SAMPLE_EVERY_S = 4.0`: uniform 4 s is the cheapest card arm within 0.02 of the best (0.687 against 0.702); uniform
  2 s misses the bar by 0.001 (0.681). The data cannot separate 2 s from 4 s; the cost is half the frames at 4 s.
  Frames per video minute: 15.4 (4 s), 30.3 (2 s).
- Scene rule: none. No scene arm beats uniform 2 s; TransNetV2 is not adopted (gain inside the noise, a second model).
  `INTERFACE.md` D3's "first frame after each scene change" has no support in this evidence and should be dropped or
  made a switch that is off.
- `MAX_FRAMES_PER_VIDEO = 900`: on the uniform 4 s arm a cap of 100 frames costs 0.002 recall and 200 costs 0.006
  (cover 0.993 and 1.000); only a cap of 50 loses coverage (0.974). Set V has no video over 15 minutes, so a cap
  above 200 is a cost choice, not a measurement; 900 is one hour at 4 s, longer videos widen the step.
- Poster rule: the best library quality in the first third, kept over the first frame because it removes black and
  empty first frames; its win over the first frame is not significant (13 to 10, p = 0.68).

Cautions for whoever writes the constants: the truth is judged at 2 s and does not test short events, text or faces,
which are per-frame consumers (D4); if the owner wants those found at the gate's resolution, 2.0 s is the hedge and
costs twice the frames. The MobileCLIP leg decides whether the bar holds on both encoders.

## MobileCLIP results

Pending. Needs: the encoder switched on the research stack, then `POST` to the library's `encoder/re_embed` route for
`rv-sampling-pe` (no re-ingest; the PE vectors are no longer usable after the switch, which is why PE was scored
first), then `collect --tag mc --part queries`, `collect --tag mc --part rows` and `score --tag mc`, with
`work/pe/frames.json` copied to `work/mc/` unless the photo ids change.
