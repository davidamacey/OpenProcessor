# Plan 37a: the `op.vision.v1beta1` draft, line by line

> **Status:** 28 Dec 2026. The text moved into the contract crate (card P0-1 of
> [plan 37](37_shared_service_phase0_cards.md)), which is now its one source:
> [vision.proto](../../../engine/crates/op_vision_proto/proto/op/vision/v1beta1/vision.proto). It was renamed
> from `v1alpha1` to the name that ships, `op.vision.v1beta1` (plan 38, section C2). It carries out section C of
> [plan 35](35_shared_engine_service_plan.md). Rules, error model, bounds and the differences from today's
> internal contract are in plan 37, sections B and C. This file holds only the notes on the text.

**Two names changed from the draft**, for the standard lint rules of `buf`
([rules](https://buf.build/docs/lint/rules/)): the service is `VisionService`, and the response of
`AnalyzeVideo` is `AnalyzeVideoResponse`. Angle brackets in the comments were written out, because the
generated documentation reads them as HTML.

**At the freeze** the package becomes `op.vision.v1` and the folder `v1` (plan 37, B1).

**The last change of the draft** (plan 38, section C2):

- The dense face mesh is gone, because the engine has no such output. Field 5 of `FacesSpec`, field 7 of `Face`
  and their names are reserved.
- A clip takes a `PlatesSpec` and each sampled frame answers a `PlatesResult`. Its `vehicle_classes` work as in
  `Analyze`: the rows of `detect` of the same frame.
- Tracks follow objects only. No face track is made.
- The engine shrinks a page to 1920 pixels on its long side to find lines. Tiling in the engine is not
  promised: the caller cuts a large page and sends the parts as one batch.
- `EmbedText` and `Score` are no longer marked as not built.

**How to read the bounds.** `max N` in a comment is the hard ceiling of the contract: an engine refuses more
with `INVALID_ARGUMENT`. The live limit of an install is lower or equal and is stated in the capabilities
answer. A ceiling should not rise once the package is `v1` ([AIP-180](https://google.aip.dev/180) says to
avoid raising the upper bound of an input string; this contract applies it to every input). So the ceilings are
generous and the live limits are low.

## Notes on the text

- **Request and response per method.** Each method has its own request and response message, so a method can
  grow without touching another. The `…Spec` and `…Result` messages are shared between a single-task method and
  `Analyze`, so the two can never drift apart.
- **`optional`.** Used wherever "not set" must differ from zero (a threshold of 0.0 is a real value). The
  protobuf guide recommends `optional` over implicit presence for this
  ([proto3 guide, field presence](https://protobuf.dev/programming-guides/proto3/)).
- **`Box` in Rust.** A user who writes `use v1beta1::*` shadows the standard `Box` with the message. The
  generated code uses full paths and is safe. The crate README says so.
- **Enums.** Every enum starts with `*_UNSPECIFIED = 0` and every value carries the enum's name as prefix
  ([AIP-126](https://google.aip.dev/126)). Enums that appear in answers say that they may grow
  ([AIP-180](https://google.aip.dev/180)).
- **Units in names.** `_bytes`, `_px`, `_rad`, `_count`, `_cells`, and `Duration` for every time
  ([AIP-141](https://google.aip.dev/141), [AIP-142](https://google.aip.dev/142)). No unsigned integer field
  (AIP-141).
- **Geometry, read in the code on 25 Dec 2026** (the review found the first draft wrong on all four):
  - *Text quad.* `mini_box` in `engine/crates/frame_engine/src/branches/ocr/min_rect.rs` sorts the four
    corners by x and takes the upper of the two leftmost as the first. A tall line is turned only when it is
    cut for the reader (`is_tall` in `branches/ocr/lines.rs`). The answered quad is not turned.
  - *Oriented box.* `canonical` and `corners` in `engine/crates/frame_engine/src/branches/obb.rs` and the
    comment on `OBB_CORNERS` and `OBB_BOXES` in `src/domain/frame_engine_outputs.py`, both on the lane
    `fam-route-obb` (uncommitted there, so they may still change). The engine answers Ultralytics' corner
    order, no angle, corners not clamped, and upright bounds clamped.
  - *Mask grid.* "The mask form" in [plan 34](34_engine_families_and_kernels_plan.md): 160 by 160 bits over
    the row's box, least significant bit first, 3,200 bytes. The reference is
    `grid[point / 8] |= 1 << (point % 8)` with `point = i * MASK_GRID + j` in
    `engine/crates/gpu_nn/src/reference/segpose.rs` on the lane `fam-masks-kernel`.
  - *Faces.* `to_source` in `engine/crates/frame_engine/src/branches/faces/scrfd.rs` maps boxes and landmarks
    with no clamp. `src/services/engine_faces.py` clips the box, drops a face with no area left and leaves the
    landmarks. `_quality` there is size share, edge margin and aspect.
- **Checked by the review, no longer open:** the pure-Rust protobuf compiler resolves
  `google/protobuf/duration.proto` itself. The side-car takes 32 prompts (`MAX_PROMPTS` in
  `engine/crates/op_segmenter/src/wire.rs`).
- **After the first outside review** (December 2026). Nothing was served yet, so one field could still be renamed.
  - *Times.* Presentation time minus the container's start time, with edit lists applied. That is what the
    engine counts from today: the module comment of `engine/crates/gpu_video/src/demux.rs`.
  - *Sampling.* New `Sampling.end_offset`. `every` set to zero is every frame, unset is the engine's default.
  - *`VideoDone`.* New `next_offset`, `media_duration` and `cut_short`.
  - *`SegmentedObject.mask`* is now `mask_grid`: it is a grid of bits, not a picture.
  - *`Limits`.* New `video_containers` and `video_codecs`, beside `image_formats`.
  - *Content hash.* The proto spells out the algorithm. The product (`src/domain/content_ref.py`, the package
    `imohash`) and the engine (`engine/crates/op_local_file/src/imohash.rs`) compute the same value: goldens
    in `engine/crates/op_media/tests/goldens/imohash.json`.
  - *Pixels that are not square* are not corrected. No code of the engine uses the ratio that `gpu_video` reads.
  - *Track numbers.* An object has 0 until the tracker confirms it (`engine/crates/gpu_track/src/lifecycle.rs`).
  - *Upload once, refer later* was asked for and is not in the contract. The storage rule leaves room for it.
- **Still not verified:** where `Face.sharpness` is computed for a caller of layer 2 (the product computes it
  outside the engine today).
