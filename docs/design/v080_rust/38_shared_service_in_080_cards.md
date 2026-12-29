# Plan 38: the shared engine service in 0.8.0

> **Status:** plan and lane cards, 28 Dec 2026, second version, after an independent review. **No card has been
> started. Nothing was built, compiled, run or measured for this plan.** Code was read at `e2e06f7114`
> (`int/engine-speed`) and in the uncommitted lanes `svc-phase0` and `fix-release-engine-stop`.
> **Owner's decision, 28 Dec 2026:** the shared engine service is in 0.8.0. His other apps use the image engine
> the way apps use his audio engine. This reverses two sentences: "none starts before 0.8.0 is tagged"
> ([plan 35](35_shared_engine_service_plan.md), section M) and "no lane of plan 35 starts before these rows"
> ([plan 36](36_stage_b_runbook.md), section 8). They are reversed for the slice in section B only.

Short paths: `FE/` = `engine/crates/frame_engine/src/`, `GS/` = `engine/crates/gpu_sched/src/`,
`PROTO/` = `engine/crates/op_vision_proto/`, `FAKE/` = `engine/crates/op_vision_fake/src/`,
`KITC/` = `engine/crates/op_vision_conformance/`. The last three exist only in the worktree `svc-phase0` today.
Marks: **(read)** = read in code or in an official page, **[WD]** = a working decision of this plan,
**not verified** is said where something was not checked.

## A. The user's job, and what works when this is done

**The job.** An existing detector finds the objects in a photo. The user labels them in his own classes, then
trains a model. The engine decodes each photo once on the card and runs every model from that frame.

**What this adds.** Another app on the home lab sends the same engine an image or a text, and gets typed answers:
boxes with class names, faces, text lines, vectors. It signs in with its own name and secret. It cannot starve
the product, read the product's files or load models. The engine can also be installed alone, with no database
and no web app.

**Acceptance list, first step.** Each line is a test or a command named in section D.

1. `op-vision-conformance` passes on the stub pipeline on a host with no card, and on the real engine on a card.
   The only skips are the checks of methods that `Capabilities` answers `served: false`. The list of those
   methods is fixed in the test.
2. A call without a secret, with a wrong secret or with another client's name gets `UNAUTHENTICATED`, on every
   method of every gRPC port of the engine. `ServerLive` is the only exception.
3. A client that is not an operator reads no file of the product: it cannot call `ModelInfer`, the video
   service's `Analyse`, or load or unload a model. A file key outside its mounts is refused.
4. Each served method answers what the product route answers for the same photo, within the tolerances of
   section E3.
5. `EmbedText` gives the same token numbers as the product for every line of the test corpus, except the lines
   marked as a known difference. `Score` equals the cosine of the two product vectors.
6. With a bulk client holding 32 calls in flight, an interactive client's p95 for one photo is at most its idle
   p95 plus twice the p95 of one bulk photo.
7. The reverse: while an interactive client never pauses, every product photo still ends inside its deadline.
8. The product's own rows are not slower than before the service, beyond the spread of the baseline.
9. An upgrade from the last release with no clients file needs no hand step, with compose and with the Helm
   chart. Ingest, detect, search and training work straight after it.
10. `setup-openprocessor.sh --tiers engine` starts the engine alone.
11. A gRPC port published beyond loopback without TLS files refuses to start and says why.
12. `Capabilities` lists each method as served or not, with the reason. A method that is not served answers
    `UNIMPLEMENTED` with `TASK_NOT_BUILT`, or `FAILED_PRECONDITION` with `MODEL_NOT_INSTALLED`. No method is half
    served.
13. The logs of the kit's run hold no file name, no text that was read, no secret and no client reference.
14. The contract is `op.vision.v1beta1`. `buf breaking` holds it against the copy that was released.
15. One other app has made real calls with the published page's steps only (step S-10 in section E1).

**Second step** (section D3, in 0.8.0 only if it is green in time, else 0.8.1):

16. `Plates` finds the same boxes as the product and reads the same text as the product's line reader.
17. `AnalyzeVideo` answers an uploaded clip frame by frame in order, upright. The clip file is gone after every
    end: normal, refused, cancelled, deadline, engine stop.

## B. The slice

| Piece | First step | Why |
|---|---|---|
| Named clients, sign-in, classes, limits, retry hints, metrics | yes | nothing may be shared without it |
| TLS | yes, on the published port only | inside the compose network the traffic stays plain, so the product's own path stays as it is |
| `Capabilities`, `Detect`, `Pose`, `Faces`, `Text`, `EmbedImage`, `EmbedBoxes`, `Analyze` | yes | the branches exist |
| `EmbedText`, `Score` | yes | both towers exist. The tokenizer is missing |
| `Classify` | yes | the branch is on `int/engine-speed` since `cc0c0e93b9` (`FE/branches/classify.rs`). It costs one mapping |
| `Oriented` | **no**, `served: false` | its branch is on the uncommitted lane `fam-route-obb3`. When that lane is merged, the card `svc-oriented` turns it on (section D2) |
| `Segment` | **no**, `served: false` | its kernel and its branch are not built |
| `Plates`, `AnalyzeVideo` | **second step**, `served: false` until then | `Plates` changes the round order of every photo. `AnalyzeVideo` needs a rotation reader, scratch files and card memory |
| `SegmentPrompt` | **no**, `served: false` | it needs a second service, and its memory is not on the engine's ledger |
| Dense face mesh | removed from the draft | the engine has no such output |
| Tiling of large pages in the engine | removed from the draft's promises | it is not built. The Python client cuts a page (`svc-client`) |
| HTTP form | no | every waiting app is Python or Rust, and both have gRPC with the error details |
| Mask prompts, masks over video | no | they fit later as new fields and one new method |
| The name `op.vision.v1` | no | it is frozen after the first real caller, outside this plan |
| Phases 4 to 6 of plan 35 | no | unchanged |

**Three deviations from plan 35, stated plainly.**

1. The product routes stay on layer 1. Plan 35 phase 2 says "the product routes call layer 2". Moving them would
   change every ingest path days before a release. So two mappings exist, one in Python and one in Rust. Generated
   fixtures (`svc-goldens`) and the live parity test hold them equal. Moving the routes is work for 0.9.0.
2. **Layer 1 is for operators.** Plan 35 puts layer 1 under sign-in for every client. No waiting app uses raw
   tensors, and opening `ModelInfer` needs its own mount check and size limits. `ModelInfer` is `Operator` in 0.8.0.
3. "One client per app" is a list of at most 16. There is no per-user identity in the engine.

**What the waiting apps need, and what they get.**

| App | Language | First step | Later |
|---|---|---|---|
| a documents app | Python | `Text` in batches, with the client's page cutting | |
| a camera-clip detector | Python | `Analyze` on the frames it already chooses, `EmbedText` or `Score`. For a plate: `Detect` with the plate model, then `Text` on the cut-out | `AnalyzeVideo`, `Plates` |
| a video editor app | Rust | `Faces` with five points, `Text`. It sends encoded pictures (JPEG or PNG), so it encodes each frame | masks |
| a search portal | Python | `EmbedText`, interactive | |

So the release ships **one Python client package** and, for Rust, the contract crate to vendor.

## C. What exists, and the gap

### C1. The front

| Need | Today (read) | Gap |
|---|---|---|
| Who calls | `model_infer` has no caller (`FE/front/mod.rs`). `main.rs` binds `0.0.0.0` | a door in front of every service |
| Queue class | `GS/class.rs:14`: three classes. Every photo call is `Class::Ingest` (`FE/models/in_process.rs:99`). `CallTurn{owner, delay}` has no class (`engine/crates/gpu_frame/src/model_calls.rs:36`) | four classes, carried from the request to the queue |
| Fair share | round robin by `FairnessKey` inside a class (`GS/queue.rs`) | the key is never set for a photo |
| Waiting before the models | `GpuBudget::admit` is first come, first served over 16 workers (`FE/photo/budget.rs:246`) | an interactive photo waits behind every queued bulk photo |
| A short deadline | `RUN_MARGIN` is 5 s (`FE/admission.rs:79`). A call with 5 s or less left gets a wait of zero (`:184`) | a person's short call is refused whenever the workers are taken |
| The global cap | 128 calls, then refused (`FE/admission.rs:114`) | one bulk client can fill it |
| Retry hint | the queue gives one (`CallError::Overload{retry_after}`). `call_failure` turns it into text (`FE/pipeline.rs`) | carry it to `RetryInfo` |
| TLS | none. `op_config::tls` installs rustls with ring | `tonic`'s `tls-ring` feature |
| Health check | `FE/health.rs:52` calls `ModelReady` with no secret | must sign in |
| Start back-off | `refused::hold` serves a second front | must have the same door |
| The video port | `Analyse` takes any path under `/data/store`, `/data/source` or `/var/lib/openprocessor` and answers pictures (`FE/video/settings.rs:29`, `FE/video/service.rs:243`) | operators only |

### C2. The contract

The draft has 16 methods in the package `op.vision.v1alpha1`. It changes once, in `svc-contract`:

- The package, folder and modules become `op.vision.v1beta1`. **That is the name 0.8.0 ships.** It is part of every
  gRPC path, so it changes before anything is tested, never after.
- `FacesSpec.mesh`, `Face.mesh_points` and `MeshPoint` go. The numbers 5 and 7 and the names are `reserved`.
- `VideoStart` gains `PlatesSpec plates = 11`. `FrameResult` gains `PlatesResult plates = 8`.
- `VideoStart.tracks` follows objects only. The words "(and faces)" go: no face track is made.
- The rule for large pages says: the engine shrinks a page to 1920 pixels on its long side to find lines. Small
  print on a large page is lost. The caller cuts the page (the Python client does it) and sends the parts as one
  batch.
- The comments "NOT BUILT" on `EmbedText` and `Score` go.

**It changes once more, in `svc-contract2`, after the first outside review** and before any app depends on it:
exact times, `Sampling.end_offset`, `every` set to zero, `VideoDone.{next_offset, media_duration, cut_short}`,
`mask_grid` for `mask`, the video kinds in `Limits`, and the reasons listed in the proto. Plan 37a says what and why.

**Kept out, and why it can be added later.** Upload once and refer to it later: a new method that keeps a clip for a
stated time. Chosen time stamps: a new field in `Sampling`. Words scored per frame:
the app calls `EmbedText` once and compares with the frame vectors itself. Point and box prompts: new fields in
`SegmentPromptRequest`. Masks over video: a new method. New fields and methods pass `buf breaking` at the `FILE`
level **(read: [buf breaking rules][BUF-B])**.

### C3. Per method

Every method except the text ones is the same path: build an `EnginePlan` (`FE/wire/plan.rs`), call
`Pipeline::process`, map `PhotoAnswer` to messages. No second executor and no JSON plan. "Computed outside the
engine today" is what must move into Rust.

| Method | Branch and outputs that answer it | Computed outside the engine today | Card |
|---|---|---|---|
| `Capabilities` | `ModelRepository::index`, settings | the catalogue of spaces (`examples/embedding/catalog.tsv`), default models (`ServedModels`) | `svc-goldens`, `svc-adapter` |
| `Detect` | `detect`: `det_boxes`, `det_scores`, `det_classes`, `letterbox`, `size` | undo the letterbox (`src/services/engine_inference.py:632`), class names from `labels.txt`. The engine uses `class_names` of `model.json`, as `FE/video/models.rs` does | `svc-map` |
| `Pose` | `pose`: boxes, key points, scores, classes | names of the points exist nowhere. A constant list for 17-point models. Another count gives points with empty names, and `Capabilities` lists no names | `svc-map` |
| `Faces` | `faces`, `face_embed`, `expressions` | clip, drop empty boxes, quality, sharpness, unit vectors (`src/services/engine_faces.py:55` and below). The product drops a face that has no vector. Layer 2 answers it with an empty vector | `svc-map` |
| `Text` | `ocr`: quads, texts, two scores | nothing but the filter. One call per image, joined into a batch | `svc-text` |
| `EmbedImage`, `EmbedBoxes` | `embed_frame`, `embed_crops` | unit length, the space's name (`src/services/core_encoder.py`) | `svc-map` |
| `EmbedText`, `Score` | `Pipeline::infer_tensors` on the text towers | the tokenizer (`src/utils/cache.py:166`), unit length | `svc-tokenizer`, `svc-text` |
| `Classify` | `classify_crops`. The whole image is the box 0 to 1 | class names | `svc-map` |
| `Analyze` | several specs on one plan, one decode | conditions exist in the engine for `faces` and `ocr`; one on another task runs it and answers `SKIPPED`. Own boxes beside `detect` or `pose` are `REQUEST_MALFORMED`: the engine cuts crops from one list a photo. A spec of a method that is not served refuses the call, `TASK_NOT_BUILT`, naming the field | `svc-adapter` |
| `Plates` (second step) | none | one or more engine calls on cut-out JPEGs, two readers (`src/config/library_plates.py`) | `svc-plates` |
| `AnalyzeVideo` (second step) | `VideoService::analyse` in process, then each still through the photo path | the same join is Python today (`src/services/library/video/analyse_stills.py`) | `svc-clips` |

## D. Lane cards

### D0. Branch, worktrees, compile rules

**The branch.** `int/svc` starts at `int/engine-speed`, in the worktree `.claude/worktrees/int-svc`. The coordinator
first commits this plan on `int/engine-speed`, so that new worktrees hold it. All cards of this plan go to
`int/svc`, never to `int/engine-speed`. `int/svc` takes `int/engine-speed` in by a merge when that branch moves. It
goes back once, in one `--no-ff` merge, when its host kit, its card kit and its product rows are green (section E1).

**`fam-route-obb3` is not in the base.** Its merge into `int/engine-speed` stays in block 1 of plan 36. It reaches
`int/svc` by the ordinary forward merge. Conflicts then are in `FE/photo/{calls,mod}.rs`, `FE/{stub,metrics}.rs`,
`FE/front/tests.rs`, `src/services/engine_inference.py` and `src/config/env_catalog.toml`.

**Two kinds of cards.**

| Kind | Commits | Base |
|---|---|---|
| Python, shell, compose, chart, docs | **now**. Its files are outside `engine/`, so no whole-workspace hook runs. Its own tests run on the host | a lane branch off `int/svc` |
| Rust, or any file under `engine/` | **not yet.** A commit there runs the whole-workspace hooks. The work stays uncommitted in the card's worktree and is handed on as a patch | a worktree off `int/svc`, plus the patches the card names |

**Patches.** A finished Rust card runs `git add -N .` and `git diff --binary HEAD`, and writes the result to
`.claude/work/svc_patches/<nn>_<card>.patch` in the main checkout. Two patches come from older work and are taken
the same way, read only: `00_release_fix.patch` from `fix-release-engine-stop` and `01_phase0.patch` from
`svc-phase0`, the second one only when its compile has finished. The worktree `svc-rust` collects all patches in the
order of E1 with `git apply --3way`. When engine commits are allowed again, each patch becomes one commit, in that
order.

**Compile rules (28 Dec).** One cargo command at a time on the whole host, 4 jobs, 24 GB, nice 19, single crates, no
card, target under 20 GB. So every card uses the same line, and the lock file makes the queue:

```bash
M=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")  # the main checkout
flock "$M/.claude/tmp/svc-cargo.lock" systemd-run --user --scope -p MemoryMax=24G nice -n 19 \
  env CARGO_BUILD_JOBS=4 CARGO_TARGET_DIR="$M/.claude/tmp/svc-target" \
  scripts/dev/native_cargo.sh cargo check -p <crate> --tests
```

- `check` and `clippy -p` for every crate a card names. `cargo test -p` for the light crates: `gpu_sched`,
  `op_vision_proto`, `op_vision_server`, `op_vision_fake`, `op_vision_conformance`, the probe.
- `cargo check -p frame_engine` also checks the crates below it. Its size under these limits is **not verified**. The
  first card that runs it writes down time, memory and target size. If the target passes 20 GB, `cargo clean` and
  ask.
- Never `--workspace`, never `--release`, never the feature `kernels`. No command in the worktree `svc-phase0` while
  its compile runs.
- Two worktrees share the target folder. Touch the card's own files before a check, or cargo may answer for old code.

**Rules for every card.** One card, one worktree. A file is split when a card would mix concerns. `FE/settings.rs` (986
lines), `FE/metrics.rs` (976) and `FE/stub.rs` (946) do not grow. A catalogue row in `src/config/env_catalog.toml` must be
read by code (`tests/test_env_surface.py`), so each card adds the rows of the settings it reads. A card that finds a
wrong signature in this plan says so and uses the real one.

**Sizes:** S under 400 changed lines, M under 900, L under 1400.

**Start today:**

| Card | Worktree | Base | Model | May compile |
|---|---|---|---|---|
| `svc-probe` | none: `.claude/tmp/svc-probe/`, thrown away | nothing | Sonnet | its own small package, as soon as the `svc-phase0` run has ended |
| `svc-classes` | `svc-classes` | `int/svc` + `00_release_fix` | Opus | `gpu_sched`, `gpu_frame`, `gpu_runtime`, then `frame_engine` |
| `svc-callers-rs` | `svc-callers-rs` | `int/svc` | Sonnet | `op_engine_client`, `frame_engine_loadgen` |
| `svc-goldens` | `svc-goldens` | `int/svc` | Sonnet | no Rust. Commits |
| `svc-callers-py` | `svc-callers-py` | `int/svc` | Sonnet | no Rust. Commits |
| `svc-compose` | `svc-compose` | `int/svc` | Sonnet | no Rust. Commits |
| `svc-chart` | `svc-chart` | `int/svc` | Sonnet | no Rust. Commits |
| `svc-contract` | `svc-contract` | `int/svc` + `01_phase0` | Sonnet | the three `op_vision_*` crates. **Starts when the `svc-phase0` compile has ended** |
| `svc-server-half` | `svc-server-half` | `int/svc` + `01_phase0` | Sonnet | `op_vision_server`. The same start |

**Then:**

| Card | Waits for | Model | May compile |
|---|---|---|---|
| `svc-tier` | `svc-compose` | Sonnet | commits |
| `svc-cli` | `svc-tier` | Sonnet | commits |
| `svc-client` | `svc-contract` written | Sonnet | commits. Its test against the fake needs that crate's binary |
| `svc-tokenizer` | the probe green, `svc-goldens` | Sonnet | `frame_engine` |
| `svc-door` | the probe green, `svc-classes` and `svc-server-half` checked | Opus | `frame_engine` |
| `svc-map` | `svc-contract`, `svc-goldens` | Sonnet | `frame_engine` |
| `svc-adapter` | `svc-door` and `svc-map` checked | Opus | `frame_engine` |
| `svc-text` | `svc-adapter` checked, `svc-tokenizer` | Sonnet | `frame_engine` |
| `svc-host-kit`, `svc-card-tests` | `svc-text` checked | Sonnet | `frame_engine` with `--tests` |
| `svc-docs` | `svc-tier`, `svc-cli`, `svc-client` | Sonnet | commits |
| `svc-guard` | the first engine commit on `int/svc` | Sonnet | none |

"Checked" means its patch passes `cargo check` and `clippy` for its crates in `svc-rust`.

### D1. First step

#### `svc-probe`: three library questions. Size S, about 100 lines, thrown away

- **Where:** `.claude/tmp/svc-probe/`, its own package outside the workspace, with the workspace's exact pins. Its
  service comes from a proto of ten lines, compiled as `engine/crates/frame_engine/build.rs` does (protox).
- **It answers:**
  1. One tonic 0.14.9 server with `tls-ring`, `AsyncRequireAuthorizationLayer` and a second layer whose body wrapper
     holds a slot. Do the body types fit? Does a client with one slot send 1,000 calls one after the other with no
     refusal, for answers and for refusals? Is the slot free after a cancelled stream?
  2. Does `tokenizers` `=1.0.1`, with `default-features = false` and `bpe`, `normalizers`, `regex`, `convert`, load the
     pinned `tokenizer.json`? What are the ids of ten lines of `tests/fixtures/pe_text_ids.json`?
  3. Does `cargo deny check` accept the new crates (`tk-encode`, `tk-serialize`, `tk-convert`) under `engine/deny.toml`?
- **Result:** the three answers and the final code of the two layers, in the report. `svc-door` and `svc-tokenizer`
  copy from it. The folder is then deleted.

#### `svc-contract`: the name that ships and the last change of the draft. Size S. Rust

- **Files:** all of `PROTO/`, `KITC/` and `FAKE/` that name the old package, `FAKE/{answers,analyze,bounds,bounds_tests,video,models}.rs`,
  `KITC/src/checks/video.rs`, `KITC/src/wire.rs`, `tests/test_vision_contract_guard.py`,
  `docs/design/v080_rust/37a_op_vision_v1_draft.md`.
- **Work:** first the rename to `v1beta1`, as one step that changes nothing else. Then the changes of C2. The guard
  test accepts the package `op.vision.v1beta1` and, until `svc-guard`, no breaking hook.
- **Kit:** new check **the clip-plates check**: a clip asked with `plates` answers a `PLATES` outcome on every frame, or the method is not
  served.
- **Tests that fail before:** `the_mesh_numbers_are_reserved` (reads the descriptor), `a_clip_takes_a_plates_spec`.
- **Plant:** `Defect::ClipPlatesDropped` in the fake. The clip-plates check goes red.

#### `svc-server-half`: the rules the door and the adapter need. Size M. Rust

- **Why:** the engine needs refusals, clocks, bounds and clients. **The fake keeps its own.** It holds the planted
  defects that prove the kit (`FAKE/{auth,bounds,validate,service,lib}.rs`), and a judge's test partner must not share
  the engine's code. No file of `FAKE/` changes.
- **Files:** new crate `engine/crates/op_vision_server/` (`Cargo.toml`, `src/{lib,refusal,clock,bounds,clients}.rs`,
  `tests/clients.rs`), `engine/Cargo.toml` (one member, `subtle` as a pin), `scripts/codegen/check_layering.py`
  (only `frame_engine` may use it. It uses `op_vision_proto` only), `scripts/codegen/check_duplication.py` (the folder
  of the fake joins the ignored test code, beside `engine/**/fake.rs`, with this reason).
- **Import** the messages by one line, `use op_vision_proto::v1alpha1 as pb;`. `svc-rust` changes that line when it
  stacks this patch on `svc-contract`.
- **Signatures.** Other cards rely on these:

```rust
/// refusal.rs
pub struct Refusal { /* reason, field, metadata, retry_after */ }
impl Refusal {
    pub fn new(reason: Reason) -> Self;
    pub fn field(self, path: &str) -> Self;
    pub fn fact(self, key: &'static str, value: impl Into<String>) -> Self;
    pub fn retry_after(self, hint: Duration) -> Self;
    pub fn status(self) -> tonic::Status;
}
pub fn item_status(reason: Option<Reason>, retry: Option<Duration>) -> ItemStatus;

/// clock.rs: 50 ms before the caller's own deadline
pub fn budget(metadata: &http::HeaderMap, limits: &Limits) -> Duration;

/// bounds.rs
pub trait Bounded { fn walk(&self, walk: &mut Walk<'_>); }
pub fn check(message: &impl Bounded, limits: &Limits) -> Result<(), Refusal>;

/// clients.rs
pub struct Clients { /* sorted, at most 16 */ }
impl Clients {
    pub fn from_file(path: &Path) -> Result<Self, ClientsError>;
    pub fn of(specs: Vec<ClientSpec>) -> Result<Self, ClientsError>;
    /// The table after a reload. A client whose name stays keeps its slot counter.
    pub fn reloaded(&self, path: &Path) -> Result<Self, ClientsError>;
    /// Every secret is compared, in constant time, whatever the name says.
    pub fn admit(&self, headers: &http::HeaderMap) -> Result<Caller, Reason>;
    pub fn operator_secret(&self) -> Option<(&str, &str)>; // for the health check
}
pub struct ClientSpec { pub name: String, pub secret: String, pub max_class: QueueClass,
    pub max_in_flight: NonZeroU32, pub mounts: Vec<String>, pub operator: bool }
#[derive(Clone)] pub struct Caller { /* Arc<Client>, QueueClass */ }
impl Caller {
    pub fn name(&self) -> &str;
    pub fn class(&self) -> QueueClass;
    pub fn operator(&self) -> bool;
    pub fn fairness(&self) -> [u8; 16];            // first 16 bytes of SHA-256 of the name
    pub fn may_read(&self, key: &str) -> bool;     // it begins with a whole mount. No `.`, `..`, empty part
    pub fn take_slot(&self) -> Result<Slot, Reason>; // CLIENT_IN_FLIGHT_LIMIT
}
```

- **The clients file** is TOML, `deny_unknown_fields`, no defaults, as the audio engine's is:

```toml
[[client]]
name = "openprocessor"            # a-z 0-9 -, at most 64
secret_file = "/run/secrets/op_engine/clients/openprocessor"
max_class = "live"                # live, interactive, bulk, backfill
max_in_flight = 512
mounts = ["landing", "source", "projects"]
operator = true
```

- **Refused at start:** no client, two with one name, two with one secret, a relative, missing or empty secret file, a
  secret under 32 bytes, an unknown field, more than 16 clients, a mount that is not a relative path of plain parts (`source` or, for less, `source/x`).
- **Tests that fail before:** each refusal above. `a_mount_is_whole_path_parts` (`photos` does not open `photos2/x`, `projects/seven` no other of `projects`).
  `a_wrong_name_with_a_right_secret_is_refused`. `a_reload_keeps_the_calls_in_flight`.
- **Plants:** compare the name only. Match a mount as a text prefix. A new counter on reload. Each goes red.

#### `svc-classes`: who and how urgent, down to the queue. Size L. Rust

- **Files:** `GS/{class,queue}.rs`, `engine/crates/gpu_sched/tests/{class,queue,rows,batcher}.rs`,
  `engine/crates/gpu_sched/tests/batcher/idle.rs`, `engine/crates/gpu_runtime/src/unit.rs`,
  `engine/crates/gpu_runtime/tests/common/mod.rs`, `engine/crates/gpu_frame/src/{lib,model_calls}.rs`,
  `FE/{pipeline,admission}.rs`, `FE/colour/mod.rs`, `FE/front/{mod,response,tensor,tests}.rs`,
  `FE/front/tensor/tests.rs`, `FE/models/{in_process,metrics,tests}.rs`, `FE/models/wired/tests.rs`,
  `FE/models/tests/{call_delay,call_limit,slot_release,family}.rs`, `FE/repository/tests.rs`,
  `FE/engine/{gpu,mod,native}.rs`, `FE/photo/{budget,calls,device,mod}.rs`, `FE/photo/tests*.rs`,
  `FE/video/{card,stage}.rs`, `FE/video/stage/tests.rs`, `FE/{stub,stub_tests,self_check}.rs` (literals only).
- **Types:**

```rust
// gpu_sched: the names of the contract. No old name stays.
pub enum Class { Live, Interactive, Bulk, Backfill }        // ALL: [Self; 4]

// gpu_frame
pub enum TurnClass { Live, Interactive, Bulk, Backfill }    // default Bulk
pub struct CallTurn { pub owner: Option<[u8; 16]>, pub class: TurnClass, pub delay: Option<Duration> }

// frame_engine
impl RequestState { pub fn with_turn(self, turn: CallTurn) -> Self; pub fn turn(&self) -> CallTurn; }
impl PhotoCalls<..> { pub fn turned(self, turn: CallTurn) -> Self; }
pub struct ModelCall<'a, ..> { /* today's fields */ pub turn: CallTurn }
pub struct TensorCall { /* today's fields */ pub turn: CallTurn }
pub struct Overload { pub cause: String, pub detail: String, pub retry_after: Duration }
pub trait FrameBudget { fn admit(&self, bytes: u64, wait: AdmissionWait, class: TurnClass) -> ..; }
```

  `gpu_frame` keeps its own small enum because it may not depend on `gpu_sched` (`CRATE_DEPENDENCIES`). One `From` in
  `models/in_process.rs` joins them, written as a full `match`.
- **The budget gate [WD].** `GpuBudget` gets a second `gpu_frame::Admission`, the gate, with the same worker and byte
  limits. `Bulk` and `Backfill` take the gate first, then the shared budget. `Live` and `Interactive` take the shared
  budget only. So an interactive photo stands behind at most one waiting bulk photo, never behind the whole line.
  Nothing is reserved, so the product's ingest keeps all 16 workers. The host decode budget gets the same gate.
- **The gate shrinks with the frame.** `BudgetPermit` holds the gate's permit beside the shared one. `shrink_to` shrinks
  both, and drop frees the shared one first. Without this, a bulk photo would count its decode bytes for its whole
  life, and every product ingest is bulk. Both waits use the one deadline of `AdmissionWait`. The order is always host
  gate, host budget, frame gate, frame budget. Nothing that holds a frame permit waits for a host one, so no two photos
  can wait for each other.
- **The margin follows the deadline.** `RUN_MARGIN` becomes the most, not a constant: the margin is the lesser of 5 s and
  a quarter of the call's whole deadline, held by `RequestClock`. At the product's 60 s it is 5 s, as today. Two tests in
  `FE/photo/tests_admit.rs` (lines 166 and 190) build a clock of `RUN_MARGIN` plus a little. They must build a 60 s clock
  that arrived 55 s ago instead, and keep their expected texts.
- **The global cap [WD].** `InFlightCap::try_admit(class)`: `Bulk` and `Backfill` up to
  `OP_FRAME_ENGINE_MAX_IN_FLIGHT`, the two upper classes up to 16 more.
- **Tests that fail before:** `an_interactive_photo_passes_the_waiting_bulk_photos` (one worker, five bulk waiting, one
  interactive: it is second to run). `the_gate_shrinks_with_the_frame` (after `shrink_to` both counters are equal, and a
  second bulk photo that fits only now is admitted). `a_cancelled_wait_leaves_both_budgets_empty`.
  `sixteen_of_32_bulk_photos_run_at_once` (stub device, 16 workers: 16 are running, and the gate's bytes equal the shared
  budget's at each step). `the_products_wait_is_unchanged` (today's table). `a_two_second_call_may_wait` (1.5 s at the
  start). `the_cap_keeps_room_for_a_person`. `a_photo_call_carries_its_owner_and_class`.
  `a_tensor_call_carries_its_owner_and_class`. `an_overload_keeps_the_queues_hint`. The four labels of `Class`.
- **Plants:** the gate skipped. `shrink_to` on the shared permit only. The constant margin. `CallTurn::default()` left in
  `gpu.rs`. The hint replaced by one second. Each has a red test.
- **Metrics:** the `class` label's values change. No dashboard in `monitoring/` names one (searched).

#### `svc-goldens`: what the product answers, as files. Size M. Python, commits now

- **Files:** `scripts/codegen/{vision_spaces,vision_token_goldens,vision_mapping_goldens}.py`,
  `contracts/json/vision_spaces.json`, `tests/fixtures/vision/{token_ids.json,mapping/*.json}`,
  `tests/codegen/test_vision_{spaces,token_goldens,mapping_goldens}.py`, `.pre-commit-config.yaml` (one drift entry),
  the contracts list in `docker/frame-engine/Dockerfile`. **The fixtures stay outside `engine/`** so that this card can
  commit. The Rust tests read them from the repository root.
- **`vision_spaces.json`:** for each core encoder of `src/services/core_encoder.py`: the space, width, unit length, image
  model, size, frame and crop recipe, fill, text model, context length, padding, cleaning. The face space. The default
  detector, face, text and pose models with input size, fill, floors and line limits (`ocr_spec`, `face_spec`).
- **Token corpus:** at least 300 lines: captions, class names, accents, emoji, Arabic, Japanese, text past the context,
  empty text, HTML entities, control characters, the literal end mark, plus `tests/fixtures/pe_text_ids.json`. **The ids
  come from the product's own `clip_text_tokens`,** which builds its tokenizer from `vocab.json` and `merges.txt`
  (`Dockerfile:168`). Never from `tokenizer.json` and never from the Rust crate. Lines where only `ftfy`'s repair of a
  broken encoding changes the ids are marked `known_difference`.
- **Mapping goldens:** made-up tensors through the product's functions (`detection_result`, `face_result`, `ocr_result`,
  the unit rows), inputs and answers. A faces case holds a face over the edge, one of no area, one under two pixels, one
  without a vector.
- **Tests that fail before:** the drift of each file. **Plant:** one changed number in a fixture goes red.

#### `svc-callers-py`: the product signs in. Size M. Python and shell, commits now

- **Files:** `src/config/engine_client.py` (new), `src/clients/{model_pool,model_client_manager,engine_control,engine_needs,frame_engine,video_engine,pe_encoder,model_residency,model_deadline}.py`,
  `src/services/engine_inference.py`, `src/services/models/engine_build.py`, `src/routers/health.py`,
  `src/services/curation/{ingest_models,ingest_gpu_decode}.py`, `src/domain/phone_processing.py`,
  `docker/trainer/incumbent_compare.py`, `scripts/curation/bakeoff/{sample.py,backends/engine_model.py}`,
  the callers in `scripts/bench/` and `scripts/research/`, `scripts/bench/engine_speed/{engine_up.sh,lib.sh,photo_rows.sh,settings_ab.sh,video_rows.sh,README.md}`,
  `tests/live/{_engine,_ingest_support}.py`, `tests/gpu/conftest.py`, `tests/gpu/test_gpu_*.py`,
  `tests/clients/`, `tests/test_engine_calls_are_signed.py` (new), `src/config/env_catalog.toml` (its three rows).
- **Not `export/export_tasks.py`.** It calls the engine only through `ModelControlService`, which this card signs. And
  the text of every `export/*.py` is part of the engine build key (`_recipe_digest`, `export/onnx_cache.py:51`), so
  one changed line there makes every install build its engines again.
- **Signatures:**

```python
QueueClass = Literal['live', 'interactive', 'bulk', 'backfill']

def engine_headers(queue_class: QueueClass | None = None) -> dict[str, str]:
    """`authorization`, `op-client`, `op-queue-class` for one call. The secret is read again when its file changes."""
```

  Settings (planned): `OP_FRAME_ENGINE_CLIENT` (default `openprocessor`), `OP_FRAME_ENGINE_CLIENT_SECRET_FILE`,
  `OP_FRAME_ENGINE_QUEUE_CLASS` (the process's class). Every tritonclient request method takes `headers=`, sync and
  async (read in the venv), so there is no wrapper around the channel.
- **Classes:** the API process is `interactive`. Celery and stream workers are `bulk`. The ingest call in the API says
  `bulk`. Backfills and re-reads say `backfill`. `run_for_person` says `interactive`.
- **No secret file set:** no header is sent (a developer's engine on loopback). Set but unreadable: the process refuses to
  start.
- **A refused sign-in** is never retried inside a call. In the ingest path the photo ends as `engine_unavailable`, so it
  uses no attempt of a bulk run, and the log names the secret file. Only `/health` and the model routes answer the new
  code `engine_credentials_refused`, 503.
- **Bench:** `engine_up.sh` writes a throw-away clients file with `bench-bulk` and `bench-person`. Both are operators,
  because the load generator calls `ModelInfer`.
- **Tests that fail before:** the guard `test_engine_calls_are_signed.py`: each call of a tritonclient method or a video
  stub in `src/`, `docker/`, `scripts/`, `tests/gpu` and `tests/live` passes `headers=` or `metadata=`. It also reads
  `export/` and expects no direct call there. A local gRPC server that refuses unsigned calls answers each client
  class. An ingest with a wrong secret uses no attempt.
- **Plant:** remove the header from one call. The guard names the line.

#### `svc-callers-rs`: the Rust client and the load generator sign in. Size S. Rust

- **Files:** `engine/crates/op_engine_client/src/{settings,channel}.rs` and its tests,
  `engine/crates/frame_engine_loadgen/src/{commands,client,main}.rs`.
- **Work:** `EngineSettings` gains `credentials: Option<Credentials>`. `Credentials { client, secret, class }`, `Debug`
  prints the name only. A tonic interceptor adds three metadata entries: adding metadata is what it is for **(read:
  [tonic interceptor][T-INT])**. `op-fe-loadgen` gains `--client`, `--secret-file`, `--queue-class`.
- **Tests that fail before:** a local server sees the three entries. `Debug` of the settings holds no secret.
- **Plant:** the class left out. Red.

#### `svc-compose`: secrets, mounts, networks. Size M. Shell and YAML, commits now

- **Files:** `docker-compose.yml`, `deploy/compose/docker-compose.{dev,home}.yml` where they name the engine or a
  caller, new `deploy/compose/docker-compose.engine-published.yml`, `release-manifest.txt`,
  `scripts/lib/{secrets_control_plane,compose_files}.sh`, `Makefile`, `src/config/env_catalog.toml` (two rows), `docker/test/compose.yml`
  (it makes its own secrets folder, line 115) and its overlays that name the engine,
  `docker/bench/three_stacks/up.sh`, `scripts/test/lib/round_stacks.sh`, `tests/compose/test_engine_callers_env.py`,
  `tests/installer/test_control_plane_secrets.py`.
- **Secrets:** `ensure_engine_client_files ROOT [SECRETS_DIR]`, called by `ensure_control_plane_secrets`. It writes
  `clients/openprocessor` (48 random hex characters, mode 600) and `clients.toml` with the product as operator into
  `secrets/engine/`, only when they are missing. It never rewrites either. Install, upgrade, repair, `make` and the bench
  stacks already call that function, so an upgrade needs no hand step.
- **The second argument** is for a worktree stack that uses the main checkout's secrets. `make` and the round scripts pass
  `$OP_SECRETS_DIR`. The function does not read that variable by itself: the installer drops it on purpose
  (`setup-openprocessor.sh:260`), and an exported value would put an install's secret into another folder.
- **Mounts:** the engine gets `${OP_SECRETS_DIR:-./secrets}/engine` read-only at `/run/secrets/op_engine`. Each caller gets
  the one product file, never the folder. All of them use the long form with `create_host_path: false`, as four mounts
  in the file already do. Then `up` stops and names the missing path, and Docker does not make a folder owned by root in
  its place **(read: [Compose containers][DC-SVC])**. The function removes an empty folder at a file's path, as
  `ensure_tls_dir` does, and says so when it may not.
- **Callers:** the eleven services with `OP_FRAME_ENGINE_URL`. The test's list `ENGINE_CALLERS` misses
  `phone-ingest-worker`: add it.
- **Network [WD]:** a second network `engine_net`, with `frame-engine` on it under the alias `openprocessor-engine`. An app
  in another compose project joins `<project>_engine_net` and sees the engine only, not the database.
- **Publishing:** the overlay adds `"${OP_ENGINE_BIND_ADDRESS:-127.0.0.1}:${OP_ENGINE_PORT:-4620}:8003"`, passes the
  address to the engine as `OP_FRAME_ENGINE_PUBLISHED_ON` and mounts `secrets/tls`. Off by default. Ports 4600 to 4619 are
  taken.
- **Rows of the settings catalogue here:** `OP_ENGINE_BIND_ADDRESS`, `OP_ENGINE_PORT`. The rows of settings the engine
  reads come with `svc-door`: a row nothing reads fails `test_every_catalog_row_is_read_by_code`.
- **Tests that fail before:** a second run leaves both files byte for byte equal. A 0.7.0 folder without `secrets/engine`
  gets both. An empty folder at the file's path is replaced. Every service with the engine's address mounts the product
  secret, with `create_host_path: false`. Only `frame-engine` is on `engine_net`. The clients file has the six fields.
- **Plants:** one worker without the mount. A rewrite on the second run.

#### `svc-chart`: the Helm chart keeps its engine. Size S. YAML and Python, commits now

- **Why:** the engine without a clients file listens on `127.0.0.1` only (table in `svc-door`). In Kubernetes no other pod
  would reach it. So an upgraded chart that says nothing about clients would lose its engine.
- **Files:** `deploy/helm/openprocessor/templates/{frame-engine.yaml,_helpers.tpl}`, new
  `templates/engine-clients.yaml`, `values.yaml`, `values.schema.json`, `tests/deploy/test_helm_chart.py`.
- **Work:** a Secret of its own, `<fullname>-engine-clients`, with `clients.toml` and `openprocessor`. An existing one is kept
  (`lookup` and `op.keep`, as `templates/secret.yaml` does). It is made **also when `secrets.existingSecret` is set**:
  a user's own Secret has no such key, and his upgrade would fail. `secrets.engineClientsSecret` names a Secret of his own,
  for GitOps tools that render without a cluster, where `lookup` finds nothing. The comment above
  `secrets.existingSecret` says so.
- The engine mounts both keys and gets `OP_FRAME_ENGINE_CLIENTS_FILE`. `op.commonEnv`, `op.commonVolumes` and `op.commonMounts`
  give every Python pod the one secret and the settings of `svc-callers-py`. The queue class is `interactive` for the API pod and
  `bulk` for the workers.
- **Tests that fail before:** every pod with `OP_FRAME_ENGINE_URL` has the mount, and the engine has the clients file. A
  render with `secrets.existingSecret` set still has the Secret. No pod but the engine mounts `clients.toml`.
- **Plant:** the Secret inside the `if not .Values.secrets.existingSecret` block. Red.

#### `svc-tokenizer`: text to numbers in the engine. Size S. Rust

- **Library:** Hugging Face `tokenizers` `=1.0.1`, Apache-2.0, `default-features = false`, features `bpe`, `normalizers`,
  `regex`, `convert`. The pinned `tokenizer.json` says `"version": "1.0"` (read). The crate's page says that `convert`
  loads the older `1.0` files and that a build without it "only reads `2.0`". Without `regex`, configs with regex
  patterns fail at load, and this file has them **(read: [tokenizers][TOK])**. No `http`, no `serialize`.
- **The file:** `tokenizer.json` of `openai/clip-vit-base-patch32` at the revision the product pins, 2.2 MB, committed as
  `engine/crates/frame_engine/assets/clip/tokenizer.json` and read with `include_bytes!`. No setting, no file that can
  be missing.
- **Files:** `FE/front/vision/words/{mod,clean}.rs`, the asset, `engine/crates/frame_engine/Cargo.toml` (one line),
  `engine/crates/frame_engine/tests/vision_tokens.rs`.
- **Signature:** `pub fn tokens(text: &str, tower: &TextTower) -> Vec<i64>` with
  `TextTower { context: usize, pad: Pad, clean: bool }`: PE at 32 with cleaning, MobileCLIP at 77 with zero padding and
  no cleaning.
- **Cleaning [WD].** The product runs `ftfy.fix_text`, two rounds of HTML unescape and a trim. The engine does the unescape
  and the trim. It does not repair broken encodings: the one Rust port of `ftfy` was last released in January 2025 and
  brings a large Unicode tree. The docs name the difference.
- **Tests that fail before:** the committed bytes load (a missing feature is red at once). Every corpus line without the
  `known_difference` mark has the product's ids.
- **Plants:** trimmed text without the end mark. Wrong padding. Both go red.

#### `svc-door`: sign-in in front of every port. Size M. Rust

- **Files:** new `FE/front/door/{mod,slot,methods,settings,reload,metrics}.rs`, `FE/front/{mod,serve,repository,tests}.rs`,
  `FE/{main,refused,health}.rs`, `FE/refused/tests.rs`, `FE/video/{service,wiring}.rs` (only where the video port is
  served), `engine/crates/frame_engine/Cargo.toml` (`op_vision_proto`, `op_vision_server`, `tower-http` with `auth`, `tonic`
  with `tls-ring`), `engine/crates/frame_engine/tests/door.rs`, `src/config/env_catalog.toml` (its five rows).
- **Settings (planned):** `OP_FRAME_ENGINE_CLIENTS_FILE`, `OP_FRAME_ENGINE_PUBLISHED_PORT`,
  `OP_FRAME_ENGINE_PUBLISHED_ON`, `OP_FRAME_ENGINE_TLS_CERT_FILE`, `OP_FRAME_ENGINE_TLS_KEY_FILE`. **Only the serving command
  and `health` read them.** Else `engines needed`, `self-check` and `host-decode` would fail without a clients file.
- **Two tower layers, not a tonic interceptor.** tonic's own page says "If you need more powerful middleware, tower is the
  recommended approach" **(read: [tonic interceptor][T-INT])**.
  1. The outer one is `tower_http::auth::AsyncRequireAuthorizationLayer`. It sees the whole request and may answer in full
     **(read: [AsyncAuthorizeRequest][TH-AUTH])**. A refusal and an answer must have one body type, `tonic::body::Body`.
  2. The inner one holds the slot. It takes the slot from the request's extensions and wraps the answer's body.
- **When the slot is free again:** when the wrapper hands on the trailers, when the answer carries its status in the headers
  (a refusal has no body), and on drop. `FE/front/mod.rs` gives its own cap back before the answer for the same reason:
  a client that sees the answer and asks again must not be refused.
- **The closed method table** (`methods.rs`):

| Rule | Methods |
|---|---|
| `Open` | `ServerLive` |
| `Client` (signed, not counted) | `ServerReady`, `ModelReady`, `ModelMetadata`, `RepositoryIndex`, `ModelConfig`, `ModelStatistics`, `Capabilities`, the video service's `Status` |
| `Counted` | the 15 other vision methods |
| `Operator` | `ModelInfer` (counted too), `RepositoryModelLoad`, `RepositoryModelUnload`, every other method of the video service. Its `Analyse` takes a container path and answers pictures, so only the product may call it |

  A path that is not in the table is refused, `UNIMPLEMENTED`. A test compares the table with the methods of the three
  service descriptors, so a new method cannot be forgotten.
- **Order:** the table, the secret, the class, the operator rule, the slot, then the body. So an unsigned caller never makes
  the engine read a body, and the buffers of one client are at most its slots times the message limit. The door puts
  `Caller` in the request's extensions. `model_infer` builds the `CallTurn` from it.
- **Ports:**

| Listener | Bound to | Sign-in | TLS | Streams, keepalive |
|---|---|---|---|---|
| 8001, with a clients file | `0.0.0.0` in the container | yes | no | as today: hyper's default of 200 streams per connection, no server keepalive. The product sends up to 128 calls on one channel |
| 8001, no clients file set | `127.0.0.1` only. Callers count as a local operator (a developer, the native tests) | no | no | as today |
| 8003, only when its port is set | `0.0.0.0` in the container | yes, a clients file is required | required, unless `OP_FRAME_ENGINE_PUBLISHED_ON` is a loopback address | 64 streams, HTTP/2 keepalive every 30 s with a 10 s timeout |

  Both listeners share one `Front`, one cap and one drain. TLS is `Server::builder().tls_config` with an `Identity` from two
  files **(read: [ServerTlsConfig][T-TLS])**. `op_config`'s `install_tls_provider` (ring) runs first: tonic uses rustls'
  process default.
- **Message limits:** the vision service decodes at most 16 MiB. The KServe service keeps
  `OP_FRAME_ENGINE_MAX_MESSAGE_MIB`, for operators.
- **A new client without a restart.** SIGHUP reads the clients file again. The handler is installed as the first statement
  of the serving command, before any model loads, because the default action of SIGHUP ends the process and a load takes
  minutes. The held front of a failed start has it too. A signal before the door exists is remembered and applied when it
  opens. A bad file keeps the old table and logs why.
- **Health:** `probe(port, timeout, credentials: Option<(&str, &str)>)`. The command reads the operator from the clients
  file.
- **Metrics** (`door/metrics.rs`): calls by `client`, `method` and `outcome` (`accepted`, `busy`, `refused`), calls in flight
  by `client`. An unknown client is counted under the one label `unknown`, never by the name it sent.
- **Tests that fail before** (`tests/door.rs`, on the stub): every method with no secret. A right secret under another name.
  `Load` and `ModelInfer` by a non-operator. `Analyse` by a non-operator, with a path that exists and one that does not:
  the same refusal. A client with one slot sends 1,000 calls one after the other, half of them refused by bounds, and none
  is busy. A slot is free after a cancelled call. The published port with a public address and no TLS files refuses to
  start. The held front asks for a secret. SIGHUP before the front is up, and on the held front: the process lives. SIGHUP
  with a bad file keeps the table.
- **Plants:** the door missing on the held front. The slot freed only on drop. The handler installed after the models.
  `Analyse` as `Counted`.

#### `svc-map`: names, and tensors to messages. Size M. Rust

- **Files:** `FE/front/vision/{labels,spaces}.rs`,
  `FE/front/vision/map/{mod,boxes,people,faces,text,vectors,classes,status}.rs`,
  `engine/crates/frame_engine/tests/vision_mapping.rs`, `engine/crates/frame_engine/Cargo.toml` (`op_vision_proto`, the same line
  as in `svc-door`).
- **Names:**
  - `Spaces::shipped() -> &'static Spaces` reads `contracts/json/vision_spaces.json`. An empty space name is the first image
    space whose model is on the start list.
  - `Labels::of(root: &Path, model: &str) -> Result<Arc<Labels>, LabelsError>` reads `class_names` of `model.json`
    (`yolors::manifest::Manifest`), keyed by the manifest's content hash so an upload is seen. A model with no names is
    refused, `MODEL_NOT_INSTALLED`. A number never leaves the engine.
  - `COCO_KEYPOINTS: [&str; 17]`.
- **Mapping:** pure functions, one per result:

```rust
pub struct Answered<'a> { pub size: (u32, u32), outputs: &'a [(String, Tensor)] }
impl<'a> Answered<'a> { pub fn f32(&self, name: &str, width: usize) -> Result<&'a [f32], MapFault>; /* .. */ }
pub fn detections(a: &Answered<'_>, labels: &Labels, filter: &Filter) -> Result<DetectResult, MapFault>;
pub fn faces(a: &Answered<'_>, spec: &FacesSpec) -> Result<FacesResult, MapFault>;
pub fn unit(vector: &[f32]) -> Option<Vec<f32>>;
pub fn photo_refusal(status: &str) -> Option<Reason>;             // table C3 of plan 37
pub fn branch_outcome(state: &BranchState) -> Option<Reason>;
```

- **Rules:** a missing tensor or a wrong shape is `ENGINE_FAULT`, never an empty answer. A class number with no name is
  `ENGINE_FAULT`. Results are sorted by score and cut at `max_results`, with `truncated` set.
- **Tests that fail before:** every mapping golden, within 1e-6 for fractions and exact for names and counts.
  `a_replaced_model_gives_its_new_names`. `a_model_without_names_is_refused`.
- **Plants:** quality without the edge factor. The letterbox undone with the wrong pad. A missing tensor read as no rows. The
  label cache keyed by model name only.

#### `svc-adapter`: the service on the real front. Size L. Rust

- **Files:** `FE/front/vision/{mod,service,call,plan,capabilities,source,tests}.rs`, `FE/front/{mod,serve}.rs` (one service
  added), `FE/lib.rs`, `FE/main.rs` (one argument).
- **Shape:**

```rust
pub struct Vision<P> { state: Arc<State<P>>, names: Arc<Names>, limits: Arc<Limits> }
impl<P: Pipeline> VisionService for Vision<P> { /* 16 methods, each at most a few lines */ }

/// One path for every one-image method: bounds, names, model state, cap, process, map.
async fn answer<P, R>(state: &State<P>, caller: &Caller, clock: RequestClock, image: ImageInput,
    plan: EnginePlan, map: impl FnOnce(&Answered<'_>) -> Result<R, MapFault>) -> Result<R, Refusal>;
```

- **Order of the checks** (AIP-193: permission before existence): signed in, bounds, mount, names of models, spaces and
  classes, task on, model installed, cap, load. A file key outside the caller's mounts is refused before the engine looks for
  the file.
- **An on-demand model** is loaded through the repository, as an operator's load is, and waited for up to 10 seconds or the
  deadline. Then `MODEL_LOADING` with a hint. A client cannot name a model that is turned off.
- **This card serves:** `Capabilities`, `Detect`, `Pose`, `Faces`, `EmbedImage`, `EmbedBoxes`, `Classify`, `Analyze`. `Text`,
  `EmbedText` and `Score` come with the next card. `Oriented`, `Segment`, `SegmentPrompt`, `Plates` and `AnalyzeVideo` answer
  `TASK_NOT_BUILT`.
- **`Capabilities`** is built from the same table the methods read, so it cannot claim what a method refuses. A test calls each
  method and compares.
- **Logs:** client, method, reason, times, sizes. Never a key, a text, a name in an answer or `client_ref`.
- **Tests that fail before:** each method on the stub. A cancelled call leaves the cap at 0. The capability test. `a_log_line_holds_no_key`
  captures the log of a refused key. A key outside the mounts, with a file there and with none: the same answer.
- **Plants:** the class number answered as text. The deadline taken from the default only. `Capabilities` with a constant
  `served: true`. The mount check after the file lookup.

#### `svc-text`: batches of pages, and words. Size M. Rust

- **Files:** `FE/front/vision/{batch,words_calls}.rs`, `FE/front/vision/{mod,service,capabilities}.rs`, new `FE/stub_words.rs` for
  the text towers of the stub.
- **`Text`:** each image is one photo with its own status. At most 4 of a batch run at once (`tokio::task::JoinSet`, aborted on
  drop), so one batch cannot take every worker. The whole batch is one slot of the client and one place of the cap per
  running image. Limits: 16 images, 16 MiB per message.
- **`EmbedText`, `Score`:** tokens, then `infer_tensors` in rows of the tower's batch with the caller's turn, then unit length.
  The space must have a text tower, else `SPACE_UNKNOWN`.
- **Tests that fail before:** one broken image in a batch leaves the others whole and in order. A batch of 64 texts equals 64
  single calls. Two clients with batches: calls alternate by client.
- **Plants:** results in completion order. A vector that is not unit length.

#### `svc-tier`: the engine alone. Size M. Shell, commits

- **Files:** `setup-openprocessor.sh` (the tier list and two calls. New functions go in `scripts/lib/engine_tier.sh`. The lane
  `round-upgrade` changes the same file in other lines), `scripts/lib/{model_groups,compose_files}.sh`, new
  `deploy/compose/docker-compose.engine-only.yml`, `release-manifest.txt`, `tests/installer/test_engine_tier.py`,
  `tests/compose/test_engine_only_services.py`.
- **How:** compose has no switch for a service without a profile. The home layout already solves this: an overlay gives such
  services `profiles: !override [split-app]` (`deploy/compose/docker-compose.home.yml:58`). The engine-only overlay does the
  same with the profile `product`. What stays: `volumes-init` and `frame-engine` **(`!override` read: [Compose merge][DC-MERGE])**.
- **The tier:** `engine` implies nothing and excludes every other tier. Model groups: `preflight yolo mobileclip faces ocr pose
  pe`. No database password, no admin account, no web address is made. `status` and `health` ask the engine only.
- **Models without an API:** `models install` runs the one-shot `model-export` container (`scripts/lib/model_setup.sh`) and needs
  no API. Only the step that turns the plate detector on under Models does. This tier leaves that step out.
- **Tests that fail before:** `docker compose config --services` with the overlay gives exactly two names. A dry run of the
  installer writes no database secret. `--tiers engine,core` is refused with the reason.
- **Plant:** a new service in the main file without the profile. The list test goes red.

#### `svc-cli`: clients by command. Size M. Shell, commits

- **Files:** new `scripts/lib/cli_engine_clients.sh`, `openprocessor` (dispatch and help), `release-manifest.txt`,
  `tests/installer/test_cli_engine_clients.py`.
- **Commands:** `engine-clients list`, `add NAME [--class CLASS] [--in-flight N] [--mount source/x]`, `rotate NAME`, `remove NAME`,
  `publish [--address IPV4] | unpublish`, `check NAME`.
- **Defaults of a new client:** `bulk` with 16 in flight. `--class interactive` gives 4 unless `--in-flight` is stated. The lower
  classes get at least one turn in 17 between them (`GS/queue.rs:43`), so a client that never pauses in the interactive class
  could push the product's ingest past its deadline.
- `add` prints the path of the secret file and never the secret. Each change writes the file whole beside the old one, renames
  it, then sends SIGHUP.
- **The product's own client** cannot be removed. `rotate openprocessor` recreates the engine and its callers in one `up -d`,
  with no SIGHUP: a caller mounts one file, and a rename leaves it the old one until it is recreated.
- **`publish`** refuses an address that is not loopback while `secrets/tls` has no files.
- **Tests that fail before:** `add` twice with one name. A name with a slash. A removed client leaves no secret file. The file
  is valid after each step. `rotate openprocessor` sends no signal.

#### `svc-client`: the Python package. Size M. Python, commits

- **Files:** `clients/python/{pyproject.toml,README.md,src/openprocessor_vision/{__init__,client,errors,pages}.py}`, the generated
  `src/openprocessor_vision/_pb/`, `scripts/codegen/vision_client_stubs.py`, `clients/python/tests/`. The drift hook for the stubs
  is added by `svc-guard`: the proto file is under `engine/` and is not committed yet.
- **Shape:** thin. `VisionClient(address, client, secret_file, *, queue_class='bulk', ca_file=None)` and `AsyncVisionClient`. Each
  gives the generated stub with the three metadata entries, the 16 MiB channel options and a deadline on every call.
  `errors.reason_of(exc)` and `errors.retry_after(exc)` read `ErrorInfo` and `RetryInfo`. No second set of message classes.
- **Large pages [WD]:** `pages.py`, about 80 lines, needs Pillow, an extra `openprocessor-vision[pages]`.
  `cut(image) -> list[Strip]` and `join(strips, results) -> list[Line]`. The exact rule:
  1. A page with a long side of at most 1920 pixels is not cut.
  2. A page is cut into strips over its **full width**, so no line is cut in its length. A strip is as high as the page is
     wide, and at least 640 pixels. Neighbours overlap by 192 pixels.
  3. A line whose box touches a cut edge of its strip (within 3 pixels) is dropped. It stands whole in the neighbour, if it is
     lower than the overlap.
  4. Two lines of neighbouring strips are the same line when their upright boxes overlap by at least half (intersection over
     union). The one with the higher score stays.
  5. The lines are given in page coordinates, strips from top to bottom, and inside a strip in the engine's order.

  A strip wider than 1920 pixels is still shrunk: an A4 page at 300 dots per inch by a quarter instead of nearly a half. The
  page says so. A caller that needs more cuts columns itself. If this grows past 100 lines, it leaves the package and the docs
  carry the rule instead.
- **Retries [WD]:** the package retries nothing by itself. It gives the hint. The docs show gRPC's own retry policy **(read:
  [gRPC A6][A6])**.
- **Versions:** stubs are made with the oldest protoc the waiting apps can run. A newer runtime reads older stubs, never the
  other way round **(read: [protobuf cross-version guarantee][PB-X])**.
- **Plain text and secrets:** gRPC's page says most implementations refuse call credentials on a plain channel **(read: [gRPC
  auth][G-AUTH])**. So the package sends ordinary metadata, and refuses a plain channel to an address that is neither loopback
  nor a host name without a dot (a compose service), unless `ca_file` is given.
- **Tests that fail before:** a busy answer gives its hint. A plain channel to a public address is refused. `join` on made-up lines:
  a line in the overlap comes once, a cut line comes whole, order holds. **Plant:** step 3 left out.

#### `svc-host-kit`: the kit against the real front, no card. Size M. Rust and Python

- **Files:** `tests/native/test_native_vision_kit.py`, `tests/native/engines.py`, `FE/{stub_picture,stub_detectors}.rs` where a check
  finds a gap, `.github/workflows/ci.yml` (one step in the job `native`. That job builds the whole workspace already, so the
  kit's binary is there).
- **Work:** start `op-frame-engine --pipeline stub --stub-decode` with a clients file of three clients, run
  `op-vision-conformance` as a program, read its JSON. The expected skips are a list in the test: `Oriented`, `Segment`,
  `SegmentPrompt`, `Plates`, `AnalyzeVideo`. Any other skip is a failure, and so is a listed method that answers.
- **What it proves that nothing else does:** the real door, bounds, errors and mapping, with no card.
- **Plant:** start the engine with the video port open and unsigned. The port sweep of the test goes red.

#### `svc-card-tests`: goldens, parity, fairness. Size M. Rust, Python, shell

- **Files:** `engine/crates/frame_engine/tests/vision_goldens_device.rs`, `tests/live/test_vision_route_parity.py`,
  `tests/live/test_vision_large_page.py`, `scripts/bench/engine_speed/fairness_row.sh`, `scripts/test/gpu_device_tests.sh` (one
  line). The Python and shell parts commit alone.
- **Work:** section E3. The large page: a made A4 sheet of small print at 300 dots per inch, every line known. Each line comes back
  exactly once through `cut` and `join`.

#### `svc-docs`: the page another app's author reads. Size M. Docs, commits

- **Files:** `docs-site/docs/guides/use-the-engine-from-another-app.mdx`, `docs-site/sidebars.ts`,
  `docs-site/docs/operations/frame-engine.mdx` (`fam-roles-tasks` changes it too), `docs-site/docs/reference/vision-methods.mdx`,
  `INSTALLATION.md`, `SECURITY.md`, `README.md`, `CLAUDE.md`, `ATTRIBUTION.md` (the tokenizer file), `docs/design/README.md`,
  `CHANGELOG.md`. Names of settings the engine reads go in after `svc-door` is committed: the docs check looks for them in
  code.
- **The guide, in order:** add a client. Connect from the same host, from another container, from another machine. First call in
  ten lines. **Which models a first app needs:** from the `MODEL_NOT_INSTALLED` answer to the install command. Pictures are
  encoded files, never raw frames. Large pages. What a busy answer means. Classes. Limits. What is not served and why.
- **CHANGELOG, "Breaking changes":** the engine's gRPC port now needs a sign-in. A script that called it directly must send the
  three entries. The `class` label of the queue metrics has new values.

#### `svc-guard`: the released contract cannot drift. Size S. YAML and Python

- **Files:** `.pre-commit-config.yaml` (`buf-breaking`, the drift hook of the client's stubs), `tests/test_vision_contract_guard.py`,
  `PROTO/released/v1beta1.binpb`, `docs/design/v080_rust/37a_op_vision_v1_draft.md` (reduced to a link). **No name changes here,**
  so no image, wheel or stub is built again.
- **Against what:** the copy of the contract that is released, as a buf image file **(read: [buf inputs][BUF-I])**. It needs no tag
  and no network. The release step writes it, once. A guard test compares the copy at the last release tag with the file, so nobody
  refreshes it to hide a break.
- **A beta name is not skipped by accident:** `ignore_unstable_packages` skips packages such as `v1beta1` **(read:
  [buf.yaml][BUF-Y])**. The guard test refuses a `buf.yaml` that sets it.
- **Plant:** a field number changed in the proto. The hook goes red.

### D2. After a merge that is not ours: `svc-oriented`. Size S. Rust

- **Starts when** `fam-route-obb3` is merged and has reached `int/svc`.
- **Files:** `FE/front/vision/map/oriented.rs`, `FE/front/vision/{service,plan,capabilities}.rs`, one mapping golden, the skip list of
  `svc-host-kit`.
- **Rules:** corners are not clamped, the upright bounds are. Class by name. The layer 1 branch is the golden.

### D3. Second step

`Plates` and `AnalyzeVideo`. They start only when the first step has passed its host kit. No card of the first step depends on
them. Until they are merged, both methods answer `served: false`, `TASK_NOT_BUILT`. They ship in 0.8.0 if they are green before
`int/svc` is merged back, else in 0.8.1. Neither may be written before its base has passed `cargo check -p frame_engine`.

#### `svc-plates`: plates found and read from one frame. Size L. Opus. Rust, with a small Python part

- **Files:** new `FE/photo/plates.rs`, `FE/photo/tests_plates.rs`, `FE/branches/{plates,plates_tests}.rs`, `FE/wire/plan/plates.rs`,
  `FE/front/vision/map/plates.rs`. Changed: `FE/wire/plan.rs` (one field), `FE/pipeline.rs`, `FE/branches/mod.rs`,
  `FE/branches/ocr/slots.rs`, `FE/photo/{mod,rounds,phases}.rs`, `FE/front/tests.rs`, `FE/{stub,stub_detectors}.rs`,
  `FE/front/vision/{service,plan,capabilities}.rs`. Python, on its own: `scripts/codegen/vision_spaces.py` and its output.
- **Defaults** come from the product's built-in profile, `src/config/library_plates.py`, through `vision_spaces.json`: detector, floor
  0.5022, input 640, fill 114, reader, margin 0, least cut height 56, text floor 0.6, 2 to 10 characters, `[A-Z0-9]`, refused
  words, plates per vehicle and per photo, the overlap that makes two plates one (0.5).
- **Type:** `EnginePlan.plates: Option<PlatesSpec>`, marked `#[serde(skip)]` and never read from a layer 1 plan. So the JSON contract
  and Python's parser do not change.

```rust
pub struct PlatesSpec { pub detector: RegionDetectorSpec, pub reader: LineReaderSpec,
    pub inside: PlateSearch, pub margin: f64, pub max_plates: u32, pub text: PlateTextRules }
pub enum PlateSearch { WholeFrame, Boxes(Vec<[f64; 4]>), Detected(BTreeSet<u32>) }
pub struct PlatesAnswer { pub rows: Vec<PlateRow>, pub state: BranchState }
```

- **The way out:** `PhotoAnswer` gains `pub plates: Option<PlatesAnswer>`. The photo keeps only tensors named by
  `plan.expected_outputs()` (`FE/photo/mod.rs:746`), which come from the generated contract, so a plate tensor would be dropped
  there. The front of layer 1 does not read the new field. Every literal of `PhotoAnswer` gets `None`.
- **Memory:** the widths written before the round and the bytes kept after the decode count the plate detector's input and the
  reader's. Else a photo is refused for memory in the middle.
- **Stages:** the round is timed under the existing `region` and `ocr_rec` stages. A new name would not be in the contract's list.
- **The reader on a box:** `slots.rs` reads the whole picture today (`read_canvas`, `settle_line`). Both get a box. The whole picture
  becomes the box 0 to 1, so there is one path, and its present goldens must not move.
- **The round** follows `FE/photo/region.rs`: one detector call per search box through `late_round1`, then the line reader on each plate
  box, from the frame that is already decoded. `Detected` waits for the settled detections and takes the 256 best. A reading that
  breaks the text rules gives an empty text, not a guess.
- **No plate detector installed:** `MODEL_NOT_INSTALLED`. The weights are not published. The profile is.
- **Tests that fail before** (fake device): two vehicles, one plate each: four calls in order, two answers in frame coordinates. No
  vehicle: no call, state `Ok`, no rows. A reader failure: the box stays, the text is empty, the state says `MODEL_ERROR`.
- **Plants:** the plate box left in vehicle coordinates. The memory of the reader not counted.

#### `svc-clips`: a clip as bytes. Size L. Opus. Rust

- **Files:** `FE/front/vision/clips/{mod,spool,frames,tracks,settings}.rs`, `FE/video/wiring.rs` (split: `build` makes the
  `VideoService`, `serve_on` gives it a port), `FE/main.rs`, `FE/stub_clips.rs`, `FE/front/vision/{service,capabilities}.rs`,
  `engine/crates/gpu_video/src/{demux,matroska}.rs` and their tests, `src/config/env_catalog.toml` (two rows),
  `docker-compose.yml` (two lines).
- **Path:** read the start message and check it. Write the chunks to a scratch file and hash them. Read the clip's facts. Run
  `VideoService::analyse` in process on that file. Send each still's JPEG through the photo path with a plan for faces, text and the
  frame vector (and plates when they are served). Answer frames in time order, tracks when they end, `done` last.
- **The clip's facts.** The video service does not find rotation, duration or frame rate: they are fields of its request, which Python
  takes from its records. Here duration comes from `demux::open(..).info()` and is checked against the hour. **Rotation is new code:**
  `StreamInfo` (`engine/crates/gpu_video/src/demux.rs:61`) gains `rotation_deg`, from the track header's matrix (ISO/IEC 14496-12
  section 8.3.2, **not verified** here) and from Matroska's projection roll. An angle that is no quarter turn is `VIDEO_UNREADABLE`.
  **So is the mirror flip.** The contract applies it, and the engine turns by quarters only: a mirrored matrix is
  flipped too, never answered unflipped.
- **The contract's sampling rules, which `VideoService` does not meet today:**
  - *The grid.* `StillSchedule` (`FE/video/sampling.rs`) counts its marks from zero and takes the first frame at or
    after a mark. The contract counts from `start_offset` and takes the frame shown then: the last one that starts at
    or before the sample time. A frame that covers several sample times is answered once.
  - *The range.* There is no end. Decode stops at the first frame at or after `end_offset`. A seek lands on a key
    frame, and the frames before the one shown at `start_offset` are decoded and not answered.
  - *Every frame.* `check_request` refuses `sample_every_s` of zero. The clip path needs a way to ask for it.
  - *`next_offset`:* the first sample time whose frame was not answered. `truncated` only when there is one.
  - *`media_duration`:* the end of the last frame. `StreamInfo.duration_s` is the start of it, so its own length
    is missing.
  - *`cut_short`.* A sample that the file does not hold ends the video like its real end (`decode_loop`,
    `FE/video/service.rs`), and only a counter says so. The clip path needs the time of the first missing frame, and
    `VIDEO_UNREADABLE` as the reason. A file with no frame at all stays a refusal.
  - *Track times* cover every frame the tracker looked at, also the ones not answered.
  - *Cancel and deadline* stop the decode and free the slot and the card memory.
- **The request it builds** (`check_request`, `FE/video/service.rs:243`): `sample_every_s` above 0, `tasks_version` 2, a unique
  `video_ref` made by the engine, an object model exactly when objects are asked, and the scratch folder among the media roots of
  this in-process service only.
- **A clip named by a file key** answers `TASK_NOT_BUILT` in this step. Only bytes are served.
- **Settings (planned):** `OP_FRAME_ENGINE_CLIPS`, off in a product install because it takes card memory, on in the engine tier.
  `OP_FRAME_ENGINE_CLIP_DIR`. Off means `served: false`, `TASK_DISABLED`.
- **Seam:** `trait Clips { fn run(&self, clip: &Path, ask: ClipAsk) -> impl Stream<Item = Result<ClipEvent, ClipFault>>; }`.
  `VideoService` fills it on the card, `StubClips` on the host.
- **The scratch file:** a random name with no part from the client, mode 600, removed by `Drop`. The folder is emptied at start and is on
  disk. At most 2 GiB in all, then `MEMORY_BUDGET` with a hint.
- **A slow reader:** the in-process service takes its own idle time (60 s) and queue (4 frames) from `VideoService`'s config. The shared
  constants (600 s, 8 events) do not change: the product's analysis uses them.
- **Limits:** 200 MB, 10,000 frames, one hour of media, one slot per clip, at most the video slots at once. A clip is `Bulk` unless the
  caller says otherwise.
- **Tests that fail before:** one clip, and the same clip with a turned header: the same boxes in display coordinates. Wrong hash,
  missing chunk, too many bytes, a cancel in the middle, a drop of the stream: the folder is empty after each. Frames in order when the
  photo path answers out of order. A clip with a start time that is not zero and an edit list. A mirrored clip. A clip cut off part
  way. The checks M1 to M3 of the kit on a clip with uneven frame times.
- **Plants:** the file removed only on success. Frames sent as they finish. Rotation 0 for every clip.

## E. Merge order, compile order, and the checks owed

### E1. Joined to plan 36

**The service never holds up plan 36.** Blocks 1 to 9 run on `int/engine-speed` without it. The service has its own branch and its own
short round. Until the one merge back, dropping the service costs nothing. After it, dropping means reverting that commit and running
those blocks again, so go or no-go is decided before it.

| Step | What | When |
|---|---|---|
| **S-1** | Python, shell, compose, chart cards. Lanes merge into `int/svc` as they finish | now |
| **S-2** | single-crate checks of the Rust cards, one at a time, patches collected in `svc-rust` | now, in the compile queue |
| **S-3** | engine commits on `int/svc`, one per patch, in this order: the release fix (or its merge from the release branch), `svc-phase0` (`cargo deny` first, for `tonic-types`), `svc-contract`, `svc-server-half`, `svc-classes`, `svc-callers-rs`, `svc-tokenizer`, `svc-door`, `svc-map`, `svc-adapter`, `svc-text`, `svc-host-kit`, `svc-card-tests`, `svc-guard` | when plan 36's block 1 opens the full compiles |
| **S-4** | host gates of `int/svc`: workspace checks, tests, the host kit | after block 3 of plan 36, same build host |
| **S-5** | one set of images and the client's wheel from `int/svc`, plus the release binary of `int/engine-speed` at the merge base: the "before" of E3 | with block 4 |
| **S-6** | on a card: the kit, `vision_goldens_device.rs` | after block 5 |
| **S-7** | fairness row, reverse row, product rows before and after in one window | after block 9 |
| **S-8** | the second step, if its cards are green by now | |
| **S-9** | **go or no-go.** `int/svc` merges into `int/engine-speed`, one `--no-ff` commit. Blocks 3, 4 and 10 run on the merged tree, and the kit once more on its image | after S-7 |
| **S-10** | on a test stack: parity, an upgrade from the last release with compose and with the chart, the engine tier. **The documents app connects** and reads a page with the published guide. The coordinator asks that project's session over the relay. If it has no time, the search portal does it with `EmbedText` | in block 10 |

**Order inside `int/svc`:** callers, compose and chart come before the door. An engine without a door ignores the entries. A door without
signed callers stops the product.

**The release branch.** The service sits on `int/engine-speed`. 0.8.0 ships from `int/v080`. So the whole speed branch must merge into the
release branch before the tag: on 28 Dec it is 166 commits ahead, and `int/v080` is 26 ahead of the merge base. The reviewer found no text
conflict (`git merge-tree`), which says nothing about behaviour. **Decide on that merge first, on its own proof** (blocks 1 to 9). The
service is not the reason for it. This plan adds **no migration**: one Alembic head stays.

**Not in the wave:** the export changes of `fam-roles-tasks` (the cold batch). No card here touches `export/`.

### E2. Conflicts to expect

| File | Who | Rule |
|---|---|---|
| `FE/photo/mod.rs` | `fix-release-engine-stop`, `svc-classes`, later `fam-route-obb3`, `svc-plates` | in this order |
| `engine/Cargo.toml`, `Cargo.lock` | `svc-phase0`, `svc-server-half`, `svc-tokenizer`, `svc-door` | the lock is made in `svc-rust` and lands with each commit |
| `engine/crates/frame_engine/Cargo.toml` | `svc-tokenizer`, `svc-door`, `svc-map` | separate lines. `op_vision_proto` once |
| `.pre-commit-config.yaml` | `svc-phase0`, `svc-goldens`, `svc-guard` | additions only |
| `src/config/env_catalog.toml` | `svc-callers-py`, `svc-compose`, `svc-door`, later `fam-route-obb3` | each its own rows |
| `release-manifest.txt` | `svc-compose`, `svc-tier`, `svc-cli` | stacked |
| `src/clients/engine_needs.py` | `svc-callers-py`, `fam-roles-tasks` | two places |
| `src/services/engine_inference.py` | `svc-callers-py`, later `fam-route-obb3` | two places |
| `CHANGELOG.md` | several older lanes, `svc-docs` | `svc-docs` last |

### E3. What each method owes on a card

"Route" is the product's answer on the same photo, on the live harness. Photos are the public sample set.

| Method | Golden against | Bar |
|---|---|---|
| `Detect` | `POST /detect` | same count and names, boxes within 1e-4, scores within 1e-4 |
| `Pose` | the layer 1 branch of the same run | equal after the mapping. No route exists |
| `Faces` | `POST /faces` | as detect. Quality within 1e-5. Vector cosine at least 0.9999 |
| `Text` | `POST /ocr` | same lines and texts, asked with the product's limit of 128 lines and its two score floors |
| `EmbedImage`, `EmbedBoxes` | `POST /embed/image`, `POST /embed/boxes` | cosine at least 0.9999 |
| `EmbedText` | `POST /embed/text` | cosine at least 0.9999 |
| `Score` | from the two above | within 1e-4 |
| `Classify` | the layer 1 branch | equal after the mapping |
| `Analyze` | `POST /analyze` | as each part. One decode, read from the metric |
| `Plates` (second step) | the product's plate pass | same box count. The text equals the product's when it is set to the line reader alone. The product's default is `pair`: it reads each cut with the line reader **and** the page reader (`src/config/library_plates.py`). Against that, the row reports agreement and is not a gate |
| `AnalyzeVideo` (second step) | the video service plus the photo path, called apart | the same frames, objects and tracks |

The tolerances are working decisions. If the route itself moves more than that between two runs, the measured spread replaces the number,
and the row says so.

Vector bars hold for equal requests: the same boxes, embedded in the same number. The TensorRT FP16 crop encoder picks other kernels for a
batch of exactly 32 than for a smaller one (measured on a card, 64 photos: median 0.99996, least 0.9987 between the two; NVIDIA's own
Python API shows the same from the engine file alone). A check across different numbers of boxes needs 0.998.

- **Fairness row:** `bench-bulk` holds 32 calls in flight. `bench-person` sends one photo at a time, 200 times. The bar: p95 beside the
  bulk client is at most the idle p95 plus twice the p95 of one bulk photo. Plan 36's S9.2 cannot give this bar: it measures two engine
  processes, not two clients of one engine.
- **Reverse row, a gate:** `bench-person` sends without a pause at its limit of 4. Every bulk photo ends inside its 60 s deadline.
- **Product rows:** the photo rows of block 6, before and after, in one window, alternating. The bar is the baseline's spread. This is the
  only proof that the gate and the door cost nothing. Host tests prove only that they are right.
- **Memory:** the engine tier, idle and busy, on the smallest card we support.

## F. Security

| Question | Answer |
|---|---|
| Who may bind where | gRPC stays inside the compose network by default. Publishing is an overlay the user turns on. Beyond loopback it needs TLS files, or the engine does not start |
| Who are you | a name and a secret of at least 32 bytes, from a file. Digests are compared in constant time. The answer to every failure is the same |
| Fail closed | a clients file that is set and missing, unreadable, empty or wrong stops the start. An unknown path or class is refused. No default client |
| Reach | layer 1, model load and the video service's paths are for operators. On layer 2 a file key needs a mount, checked before the file is looked for. A client with no mounts sends bytes |
| Bytes | the slot is taken before the body is read. 16 MiB a message, 15 MiB an image. Second step: 200 MB a clip, 1 MiB a chunk, 2 GiB of scratch in all |
| Pixels | 100 megapixels, read from the header before any decode |
| Time | a deadline on every call: 30 s when none is given, 300 s at most |
| Streams | on the published port 64 per connection, and a keepalive that drops dead peers |
| Decoders | an untrusted image reaches the same decoders as the product's own uploads, in the same process. A decoder crash stops the engine for every app. This is the open risk of sharing one process. The back-off and the restart exist. `SECURITY.md` says it |
| Logs | no key, file name, read text, vector, secret or client reference. A test searches the kit's log for all of them |
| Metrics | `/metrics` on 8002 is not signed and shows client names and call counts |
| Plain traffic | a container on `engine_net` that can read the network's packets can read a secret. Accepted for a home lab, and `SECURITY.md` says it |
| Secrets on disk | mode 600 in a folder of mode 700. The engine sees the folder. Each caller sees its own file |
| Internet | not for the open internet. The page says so in its first lines |

**Not solved in 0.8.0:** two apps with the same class share the card by turns, not by cost. A client that sends large images gets more of the
card than one that sends small ones. Per-client numbers show it.

## G. Upgrade, compose, chart, installer, docs

- **Upgrade.** The upgrade step already calls `ensure_control_plane_secrets`. It now also makes the clients file and the product's secret.
  `up -d` recreates the engine and its callers together. A user who edits compose by hand and skips the installer gets an `up` that stops
  and names the missing file. The docs name the command `./openprocessor repair`.
- **While the containers change over,** a worker with the old settings may be refused for some seconds. The photo ends as
  `engine_unavailable`, which costs no attempt of a bulk run. `svc-callers-py` tests this.
- **Rollback.** The old engine ignores the three entries. The new secrets folder harms nothing.
- **Compose `standard` and `home`, and the Helm chart, get the mounts.** The engine tier uses `standard` only.
- **The DeepStream video engine** ignores the entries. Its port stays internal. It is not part of the shared service.
- **The checks:** `tests/installer`, `tests/compose`, `tests/deploy`, the docs check, the settings catalogue, an install and an upgrade on a
  clean folder in block 10.

## H. Risks to the release, and what to cut

1. **The branch behind it.** The service needs the speed branch in the release. If that merge slips, the service slips with it.
2. **The product's own path changes:** sign-in, classes and the budget gate touch every photo. That is why `svc-classes` and `svc-door` are
   checked first, and why the product rows are a gate before the merge back.
3. **Uncommitted Rust.** Patches can be lost or go stale. They live in `.claude/work/svc_patches/`, are applied in one order in one worktree,
   and become commits as soon as that is allowed.
4. **A contract cannot be taken back.** So 0.8.0 ships a beta name, and `v1` waits for a real caller.
5. **A tier that hides a missing test.** The kit's skips are a fixed list, so a method cannot drop out in silence.

**Cut in this order** when time runs out. A cut method answers `served: false`, `TASK_NOT_BUILT`. Its card is not merged half done.

1. The second step (already apart).
2. `Oriented` (already conditional), then `Classify`.
3. The published port and TLS. Apps on the same host still connect.
4. The engine tier. Apps then use the engine of a product install.
5. The page cutting in the client. The docs then carry its rule.

**Never cut:** sign-in on every port, the classes, `Capabilities`, `Detect`, `Faces`, `Text`, `EmbedImage`, `EmbedText`, `Score`, `Analyze`, the
upgrade with no hand step, the kit on the real engine. Without these the service does not ship, and the release does.

## I. Questions for the owner

1. **May the Python client go to PyPI, and under which name?** Default: no upload. The wheel is attached to the release and the apps install
   it from there. The name is `openprocessor-vision`.
2. **If the release is ready and the service is not, does 0.8.0 wait?** Default: no. The service then comes in 0.8.1, and `int/svc` is not
   merged before.

Decided by the coordinator: the name that ships is `v1beta1`. `Plates` and `AnalyzeVideo` are a second step.

## J. Pages read

| Mark | Page | Used for |
|---|---|---|
| [T-INT] | <https://docs.rs/tonic/0.14.9/tonic/service/trait.Interceptor.html> | a tower layer is the advised middleware. An interceptor is for metadata |
| [T-TLS] | <https://docs.rs/tonic/0.14.9/tonic/transport/server/struct.ServerTlsConfig.html> | the server's TLS. The feature `tls-ring` was read in the crate's manifest |
| [TH-AUTH] | <https://docs.rs/tower-http/0.7.1/tower_http/auth/trait.AsyncAuthorizeRequest.html> | the door |
| [TOK] | <https://docs.rs/tokenizers/1.0.1/tokenizers/> | version, `convert`, `regex`, the loaders |
| [G-AUTH] | <https://grpc.io/docs/guides/auth/> | credentials on a plain channel |
| [A6] | <https://github.com/grpc/proposal/blob/master/A6-client-retries.md> | client retries |
| [PB-X] | <https://protobuf.dev/support/cross-version-runtime-guarantee/> | which protoc makes the stubs |
| [BUF-B], [BUF-I], [BUF-Y] | <https://buf.build/docs/breaking/>, <https://buf.build/docs/reference/inputs/>, <https://buf.build/docs/configuration/v2/buf-yaml/> | the drift guard |
| [DC-MERGE] | <https://docs.docker.com/reference/compose-file/merge/> | `!override` in the engine-only overlay |
| [DC-SVC] | <https://docs.docker.com/reference/compose-file/container-spec/> | `create_host_path` and its default |

Plans this one builds on: [35](35_shared_engine_service_plan.md), [36](36_stage_b_runbook.md), [37](37_shared_service_phase0_cards.md),
[37a](37a_op_vision_v1_draft.md).

[T-INT]: https://docs.rs/tonic/0.14.9/tonic/service/trait.Interceptor.html
[T-TLS]: https://docs.rs/tonic/0.14.9/tonic/transport/server/struct.ServerTlsConfig.html
[TH-AUTH]: https://docs.rs/tower-http/0.7.1/tower_http/auth/trait.AsyncAuthorizeRequest.html
[TOK]: https://docs.rs/tokenizers/1.0.1/tokenizers/
[G-AUTH]: https://grpc.io/docs/guides/auth/
[A6]: https://github.com/grpc/proposal/blob/master/A6-client-retries.md
[PB-X]: https://protobuf.dev/support/cross-version-runtime-guarantee/
[BUF-B]: https://buf.build/docs/breaking/
[BUF-I]: https://buf.build/docs/reference/inputs/
[BUF-Y]: https://buf.build/docs/configuration/v2/buf-yaml/
[DC-MERGE]: https://docs.docker.com/reference/compose-file/merge/
[DC-SVC]: https://docs.docker.com/reference/compose-file/container-spec/
