# gpu_track

The multi-object tracker of the video path (v0.8.0 plan section 6.7): the NvSORT-equivalent, written from NVIDIA's
Gst-nvtracker documentation and the SORT and DeepSORT papers, and the NvDCF-equivalent, the same tracker with a
correlation-filter visual tracker (`dcf`) plugged in. The crate builds and tests with no GPU: the visual tracker's host
backend runs the f32 emulation of the `track` kernels (`gpu_nn::reference::track`), which the device is judged against.

| Module | What it gives |
|---|---|
| `kalman` | `BboxKalman`: the documentation's simple (6 states) and regular (8 states) bbox filters, the regular one optionally on the aspect ratio, constant velocity; fixed or height-proportional noise; `gating_distance` |
| `appearance` | `Feature` (unit-length appearance vector), `Gallery` (a target's recent features, the maximum cosine similarity; `GalleryRule::Max`, or BoT-SORT's moving average), `normalize` |
| `ids` | `IdSource`: the one id counter a video's trackers draw from |
| `assoc` | `iou`, `size_similarity`, `ScoreRule` (weighted score with thresholds), `greedy_match`, `match_boxes` |
| `lap` | `assign`: the optimal assignment of targets to detections under a cost limit, over `pathfinding`'s Kuhn-Munkres solver (the `linear_assignment` of ByteTrack), where `assoc`'s matcher is greedy |
| `modes` | Association modes beyond the NvSORT cascade, each a tracker of its own over the shared parts and reporting through `FrameResult`: `deepsort::DeepSort` (the NvDeepSORT-equivalent: cascade, Mahalanobis gate, appearance term, aspect-ratio filter), `bytetrack::ByteTrack` (confident then weak detections, optimal assignment) and `botsort::BotSort` (ByteTrack's passes with a fused overlap and appearance cost); they take the video's `IdSource` |
| `lifecycle` | `Lifecycle` (tentative, active, inactive in shadow tracking, terminated); `ExpiryNet`, the safety-net expiry rule ported from `engine/video_engine/src/core/track_state.cpp` |
| `config` | `TrackerConfig::from_file` reads `tracker_nvdcf_perf.yml` (`BaseConfig`, `TargetManagement`, `DataAssociator`, `StateEstimator`, `VisualTracker`, `ReID`, `TrajectoryManagement`), one file per group under `config/`, and refuses unknown keys and options the tracker does not implement (the served-model keys of the `ReID` group, `reidType: 2` and the re-association keys among them) |
| `profile` | `Profile`: class groups by name, each with its own NVIDIA-format tracker file, from a TOML file (shipped in `engine/crates/frame_engine/configs/tracker/`); refuses a class in two groups, no `default` group, unknown fields and modes, classes given by index |
| `sort` | `SortTracker`: `step(&[Detection])` for a frame the detector ran on, `step_predict_only()` for a skipped one; `step_with` and `step_predict_only_with` take a `Visual`; `step_features(&[Detection], &[Option<Feature>])` also takes one appearance feature per detection (`ReID`: a gallery per target, its maximum cosine similarity a term of the pair score, `outputReidTensor` giving `FrameResult::features` and `ended_appearance`) |
| `classes` | `ClassTrackers`: one `SortTracker` per class group of a `Profile`, all drawing ids from one `IdSource`; routes each detection and its feature by class name to its group, steps every group (one visual tracker per group, or none), refuses a frame no group can take before any moves, merges the reports in id order; `check_expiry` names the group whose shadow age the expiry does not exceed |
| `visual` | `Visual`, the seam of a visual tracker (`localize`, `learn`, `forget`); `Localization` (shift, confidence, response map); `ResponseMap::similarity_at`; `NoVisual` |
| `dcf` | The correlation-filter visual tracker: `DcfParams` from the `VisualTracker` keys, `VisualBackend` and `Dcf`, `CpuBackend` over `gpu_nn::reference::track` on an `RgbFrame`; the device backend over `gpu_nn::kernels::track` is owed with the video engine's frame hand-off |

## Choices the documentation leaves open

Each is a point for the black-box comparison on captured tracks (plan section 9.3), not a measured fact:

- the initial covariance is the measurement variance on every state, velocity included;
- association is greedy (the documentation: "each stage uses greedy matching"), best score first, ties to the lower index;
  a pair must overlap (IoU above 0) whatever the thresholds;
- a new target comes only from a confirmed detection (confidence at least `tentativeDetectorConfidence`);
- without a visual tracker an unmatched target goes to shadow mode at once (no tracker confidence); with one it stays
  active while its confidence is at least `minTrackerConfidence`;
- a frame the detector skipped only predicts: it does not age targets;
- the visual tracker's own choices (the colour-name table, the gradient channels, the feature side as the nearest power of
  two to the documented 12 to 36, the confidence as the clamped response peak, learning only on frames a target was matched
  or tracked with confidence) are listed in the `dcf` module documentation;
- a pair a visual tracker did not score (the target has no filter yet, or its search region left the frame) is scored on
  overlap and size alone;
- `enableBboxUnClipping` is read and not applied; the dummy (0) and simple-location (3) state estimators are refused
  rather than ignored (no shipped NVIDIA sample sets them);
- the height-proportional noise form (`noiseWeightVar4Loc`, `noiseWeightVar4Vel`) and the aspect-ratio state are
  DeepSORT's, because the documentation names the keys and gives no formula; both weights are set together, above 0,
  and `useAspectRatio` needs them and `stateEstimatorType: 2`.

## Tests

```bash
cd engine && cargo test -p gpu_track --locked
```

Replay tests (`tests/replay.rs`) play JSON-line records (the `--record-meta` form of the video engine) through the
tracker. `tests/fixtures/crossing.jsonl` is synthetic; its header says how it was made. The visual-tracker replays draw
frames from the records' ground truth (`tests/common`: a noisy background and one smooth texture per object id); replay on
real DeepStream captures (plan section 9.3) is owed until the video engine's capture lane has produced them.
