# gpu_track

The multi-object tracker of the video path (v0.8.0 plan section 6.7): the NvSORT-equivalent, written from NVIDIA's
Gst-nvtracker documentation and the SORT and DeepSORT papers. The NvDCF-equivalent (visual tracker) adds a `dcf`
module later. The crate has no CUDA dependency yet.

| Module | What it gives |
|---|---|
| `kalman` | `BboxKalman`: the documentation's simple bbox filter, state `{x, y, w, h, dx, dy}`, constant velocity |
| `assoc` | `iou`, `size_similarity`, `ScoreRule` (weighted score with thresholds), `greedy_match`, `match_boxes` |
| `lifecycle` | `Lifecycle` (tentative, active, inactive in shadow tracking, terminated); `ExpiryNet`, the safety-net expiry rule ported from `engine/video_engine/src/core/track_state.cpp` |
| `config` | `TrackerConfig::from_file` reads `tracker_nvdcf_perf.yml` (`BaseConfig`, `TargetManagement`, `DataAssociator`, `StateEstimator`) and refuses unknown keys and options the tracker does not implement |
| `sort` | `SortTracker`: `step(&[Detection])` for a frame the detector ran on, `step_predict_only()` for a skipped one |

## Choices the documentation leaves open

Each is a point for the black-box comparison on captured tracks (plan section 9.3), not a measured fact:

- the initial covariance is the measurement variance on every state, velocity included;
- association is greedy (the documentation: "each stage uses greedy matching"), best score first, ties to the lower index;
  a pair must overlap (IoU above 0) whatever the thresholds;
- a new target comes only from a confirmed detection (confidence at least `tentativeDetectorConfidence`);
- an unmatched target goes to shadow mode at once (no visual tracker, so no tracker confidence);
- a frame the detector skipped only predicts: it does not age targets;
- `enableBboxUnClipping` is read and not applied; state estimators other than the simple one (type 1), the aspect-ratio
  state and height-proportional noise are refused rather than ignored.

## Tests

```bash
cd engine && cargo test -p gpu_track --locked
```

Replay tests (`tests/replay.rs`) play JSON-line records (the `--record-meta` form of the video engine) through the
tracker. `tests/fixtures/crossing.jsonl` is synthetic; its header says how it was made.
