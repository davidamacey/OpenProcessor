# Video frame sampling for moment search (run RV2)

Status (1 December 2026): the method, the bars and the script are fixed; the frames are extracted for 161 of 162
clips; no number has been measured yet. Sections "PE results", "MobileCLIP results" and "Decision" are filled when the
legs run. Nothing below the bars is a finding.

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
3. Differences are also given with a paired bootstrap interval over queries (2,000 resamples, seed 14); a difference
   inside the interval is noise and the cheaper arm wins the tie.

Arms: uniform every 0.5, 1, 2 and 4 s; key frames only (key frame times from `ffprobe -skip_frame nokey`, snapped to
the 4 fps grid); uniform 2 s plus one extra frame after each scene change, where a change is a consecutive-sample
distance (1 - cosine of the library encoder's vectors) above a threshold, at three thresholds (the distance exceeded
by the top 5%, 10% and 20% of intervals, so the three arms cost about +5%, +10%, +20% frames; thresholds are in
distance units per encoder and are written into the Decision); both an `mid` variant (the extra frame is the middle of
the interval, all that two samples can say) and a `first` variant (the first frame past the threshold, which needs a
cheap per-frame signal; reported as an upper bound); TransNetV2 shots (`transnetv2-pytorch` 1.0.5, MIT, threshold
0.5) with the middle frame of every shot plus uniform 4 s. The cap on frames per video (`MAX_FRAMES_PER_VIDEO`) is
scored by widening the interval of a long video so it holds at most 100, 200, 400 and 800 frames, on the four long
films. The poster rule (best quality in the first third against the first frame, 40 clips) is judged blind on
side-by-side pairs.

## Method

The frames are extracted by the product ffmpeg (`fps=4`, long side at most 448 px, never upscaled), ingested as photos
into one library per encoder (`rv-` projects), and searched by the library's own text search with stacks not
collapsed. No picture is opened in Python.

Reproduce (the script is `scripts/research/video/sampling_eval.py`; set `RV2_SET_V`, `RV2_WORK`, `RV2_FFMPEG` and
`RV2_STAGE_HOST` first, see the script header; the run folder is on bulk storage, not the NVMe):

    extract    -> frames, durations, key frame times
    shots      -> TransNetV2 shots (CPU, own venv)
    stage      -> copy frames to the API source root; ingest -> library + frame table
    collect    -> query lists and similarity rows;  score -> arms table

The stack mounts only the NVMe `op-data` as a source root, so a staged copy of the frames (about 0.7 GB) has to sit
there during ingest; `unstage` removes it.

## PE results

Pending.

## MobileCLIP results

Pending: the encoder switch is deployment-wide and is arranged by the coordinator.

## Decision

Pending (provisional on PE, final after the MobileCLIP leg): `SAMPLE_EVERY_S`, the scene rule and threshold,
`MAX_FRAMES_PER_VIDEO`, the poster rule.
