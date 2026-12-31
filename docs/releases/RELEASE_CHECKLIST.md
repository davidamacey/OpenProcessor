# v0.8.0 release checklist

Every step is manual and owner-run. Run from a clean checkout of the release
commit. Nothing here is automated by CI (images are built locally). Commands use the repository
virtual environment by absolute path, for example `PY=/path/to/OpenProcessor/.venv/bin/python`;
never `source` it.

## images.lock: what is pinned, and what `make release` changes

`images.lock` pins every image an install can pull, one `key=repo:tag@sha256:digest`
line per key. The keys come from `scripts/lib/image_keys.sh`, the one table the release
script and the installer share. After `make release` there are 23 lines:

- Ten images built from this repository and pushed by step 6
  (`davidamacey/...:0.8.0`; `latest` follows at the end): `api` (`openprocessor`), `server`
  (`openprocessor-server`, the Rust front), `export` (`openprocessor-export`), `ml`
  (`openprocessor-ml`), `segmenter` (`openprocessor-segmenter`), `frame_engine` (`openprocessor-frame-engine`), `trainer`
  (`openprocessor-trainer`), `library_render` (`openprocessor-library-render`), `cropwright`
  (`cropwright`, built from `frontend/Dockerfile` with `frontend/` as its build context plus the named
  context `contracts`=`contracts/`) and `postgres` (`openprocessor-postgres`, with VectorChord).
- Thirteen third-party images, resolved from upstream tags by step 6: the two `vlm_*` keys, `mlflow`,
  `prometheus`, `grafana`, `loki`, `alloy`, `node_exporter`, `dcgm_exporter`, `s3_local`, `valkey`,
  `valkey_exporter` and `tusd`. There is no
  OpenSearch key any more. The script pulls each tag itself and records its RepoDigest.

The video-engine image is built on the user's machine after they accept NVIDIA's license; it is not
published and not in `images.lock` (`tests/compose/test_image_policy.py` enforces that).

The committed `images.lock` still holds the 0.7.0 digests until step 6 rewrites it entirely; do not
hand-edit it, and do not bump it ahead of the release. `make release-verify` builds its bundle with
`ALLOW_UNPINNED_LOCK=1` and installs by `--image-tag`. The version-consistency test does not compare
lock tags with `VERSION`, and neither does the bundle builder: it checks that every line is digest-pinned
and not `latest` and that every key of the table has a line. The old 0.7.0 lock passes both checks, so
step 6 checks the tags.

Cropwright is released with the main images from this repository: there is no `cropwright.lock` and no
`frontend/scripts/release/*` step. The `cropwright` tier is a compose profile of the main project and takes
its image from `images.lock`.

## Base image digests: the bump procedure

Every `FROM` in a tracked Dockerfile is `image:tag@sha256:<index digest>`: the tag says what
was meant, the digest is what Docker pulls, so a rebuild never silently changes the base.
`tests/test_dockerfile_hygiene.py` fails on a `FROM` without a digest.

To bump a base (a Dependabot docker PR does the same edit):

1. Look up the multi-arch index digest of the new tag:
   `docker buildx imagetools inspect <image:tag> --format '{{json .Manifest.Digest}}'`
   (or `docker manifest inspect <image:tag>` and hash the index). Use the index digest, not a
   per-platform one, so amd64 and arm64 builds both resolve.
2. Replace the tag and the digest together in every Dockerfile that names the image
   (`rg 'python:3.13-slim-trixie@' --glob '*Dockerfile*'`), keeping the `AS <stage>` suffix.
3. Rebuild the touched images, run `hadolint` and `tests/test_dockerfile_hygiene.py`, then scan the new
   images with Trivy (`make release-dry-run`, step 5) before they are published.

## Release decisions: all DECIDED

- **`:latest` tag.** v0.8.0 is the numbered release and `latest` moves to it for all ten images, last.
  `make release` pushes `:0.8.0` only; `make release-promote`, after the
  [post-release verification](#post-release-verification) passes, points `latest` at the digests of
  `images.lock` in the registry. The release script refuses a non-X.Y.Z version, so `latest` can only ever
  point at a stable release. A backport or an old line is pushed and not promoted. The installer pins digests
  from `images.lock` and never uses `latest`.
- **0.7.0 is upgraded in place** with `./openprocessor upgrade`. The breaking changes are in the
  [release notes](v0.8.0.md), and every change an existing install meets is in the
  [upgrade ledger](upgrade_0.7.0_to_0.8.0.md). The `upgrade` acceptance run below is the gate.
- **0.6.x is not upgraded in place.** The installer refuses it (`tests/installer/test_pre_070_refusal.py`);
  check this on a 0.6.0 install in the post-release verification.
- **Control-plane-only mode is retired.** The flag is refused: every service needs its dependencies and
  the routes that need the frame engine answer 503 without it.
- **Unverified VLM catalog entries.** Kept, marked `unverified/experimental`; never auto-selected
  (explicit `--vlm-model-id` only).
- **Docs hosting.** A public GitHub Pages site built from `docs-site/` by `.github/workflows/docs.yml`
  and a local docs container (`docker compose -f docker-compose.yml -f deploy/compose/docker-compose.docs.yml up -d
  --build docs`) for source checkouts. The workflow deploys only from `main`, so the release must reach
  `main` (step 9) before the site shows it.
- **TensorRT security bulletins.** Trivy cannot see the TensorRT libraries of the frame-engine image (they come from a
  wheel, listed in `docker/frame-engine/vendored-c-libraries.cdx.json`), and NVIDIA's advisories may not reach the
  purl databases. Read NVIDIA's product security bulletins for TensorRT 11.5 (https://www.nvidia.com/en-us/security/)
  and record the result next to the `trivy sbom` scan of that file. Also confirm the open licensing items of
  `docs/design/v080_rust/09_tensorrt_executor_plan.md` section 7.1 are settled before anything is published.
- **Trivy remainder.** A finding the owner accepted is allowlisted per CVE with a reason in
  `scripts/release/trivy-allowlist.txt`; re-check each release and drop entries when a fixed package ships. Findings with no upstream fix do not gate.
- Sign-in is not hardening for the open internet (documented in `SECURITY.md`). Grafana's admin password
  is a random value in `secrets/grafana/admin_password`, never an environment value; an upgrade moves the
  old value there.

## Scripted acceptance run (release gate)

Install the release candidate with the installer into an ISOLATED compose project and
install directory (non-default `--port-base`, GPUs nothing else uses; tests use GPUs 0 and 2),
then run:

```bash
python3 scripts/datasets/fetch_coco_subset.py --out data/samples/coco_va   # public COCO, once
export OP_API_KEY=...   # the owner's key of that install; the run refuses to start without one
scripts/release/acceptance_run.sh \
  --base-url http://localhost:<port> --project-name <compose-project> \
  --install-dir <install-dir> --models-dir <install-dir>/models \
  --installer-args "--release-dir <bundle-dir> --image-tag <tag>" \
  --vlm-switch-id <catalog-id> --vlm-live <catalog-id> \
  --project acc-v080 --images-dir data/samples/coco_va --report acceptance.json --strict
# or: make acceptance ACC_ARGS="<the same flags>"
```

The run covers health, ingest of about 100 COCO images, clustering, labeling, holdout, label operations
with undo, export, a 2-epoch probe train, bake-off, promote, inference with the promoted model, the
library and import phases, metrics and log-noise checks, and the installer lifecycle (`--only
installer_uninstall` and `--upgrade-version vX` are opt-in). `--installer-args` is needed before the
release is published: without it the installer phases download the published release over the install. A
release round also requires the VLM switch and live phases, so pass both VLM flags. A cleanup trap
always deletes the throwaway project and promoted models. `--strict` is part of the gate: without it a
failed optional phase (library, import, loop, bake-off and the other `:0` phases) leaves the exit status
zero; with it any failed phase makes it non-zero. The exit status is non-zero if any required phase
failed. A project slug is retired once deleted, so use a fresh `--project` per run; the JSON report has
per-phase status, seconds and evidence. Attach `acceptance.json` to the go/no-go record. Screenshot
review stays manual: open the full-page desktop and 430 px captures and look at them.

### One acceptance run per layout

0.8.0 ships two layouts, so the single run above becomes one run per layout, each on its own isolated install and
compose project, from the same locally built images (installed with `--image-tag`; build once, scan once at the
end). Pass `--layout home|scale` to `acceptance_run.sh`, which hands it to the installer phases and adds the
`layout` phase (the container set, killing one member, a repeating crash backing off, a retired setting stopping
the container with its log naming the variable, a graceful stop).

| Run | Install | What it proves |
|---|---|---|
| home | fresh, `--layout home --footprint small` (also `tiny` on the constrained host, `standard` once for the throughput note) | every feature works with the front, API, workers and beat in one container; 8 containers |
| scale | fresh, `--layout scale --footprint standard` | the split layout on the same images |
| upgrade, `standard` | a 0.7.0 install (`--footprint standard --profile standard`), then `--upgrade-from v0.7.0` | the layout derived is `scale`, no orphan, data kept; every class A row of the upgrade ledger carried (below) |
| switch | the home install, `layout set scale`, then `layout set home` | both directions with no data step and no leftover container |

A real 0.7.0 install exists only on the `standard` footprint: 0.7.0's `tiny` and `small` never start (its
`docker-compose.home.yml` caps `api-py` at 1g or 1536m under the base file's 2g reservation, and Docker refuses a limit
below a reservation), and `tiny`'s micro TensorRT target fails the faces, PE and identity-text builds (opt batch above
max batch 4). The home-layout upgrade rules are covered by `tests/installer/test_env_upgrade.py`.

The upgrade rows are two steps. `acceptance_run.sh --upgrade-from v0.7.0 --prepare-only --install-dir DIR
--project-name NAME --old-install-args "--footprint standard --profile standard --tiers core,cropwright,curation,vlm,trainer --port-base 4700"` installs
the old release from its published installer (it needs `gh`) and seeds the files 0.7.0 had no API for: three legacy
detector folders holding only `model.plan` (an uploaded one with its source weights, a promoted one, one whose source is
gone) listed in the preload setting of 0.7.0, and the retired `.env` lines. Run this step as
`env -u OP_SECRETS_DIR VLM_REASONING_PARSER= scripts/release/acceptance_run.sh ...`: the old installer must use the
install's own secrets, and the VLM of a 0.7.0 install does not serve while that variable is unset. Make the owner key,
then run the acceptance run with the same `--upgrade-from`, `--install-dir` and `--project-name`, the new release's
`--installer-args` (with `--version v0.8.0`), `--upgrade-version v0.7.0`, `--layout scale` and `--strict`. The `upgrade_seed` phase fills the old
install through its API, `upgrade_layout` upgrades it, and `upgrade_carry` runs one named check each for the renamed and
moved settings, search results, the plate detector and plate reads, the share link, the phone, a paused job, a
raw-detector ingest profile, a renamed class and the legacy models (with `--repair`), and lists every failing check.
These are rows of `docs/releases/upgrade_0.7.0_to_0.8.0.md`.

Record each report with the go/no-go record.

## Speed runs, screenshots and the owner's stack

Not part of the full round. Each runs on the folder (`<out>`) of a green round that was run with
`--keep inst-op-r3-inst`, with the functions of `scripts/test/lib/round_release.sh`. The speed tiers are marked
`on_request` in `scripts/test/tiers.toml`: no full round and no set runs or judges them; the phase's own status is
their result.

| Command | What it does |
|---|---|
| `scripts/test/round.sh --phase speed --out <out>` | tiers `speed-image`, `speed-video`, `leak-check`, `leak-check-small`: the image cells on both executors with their per-stage tables, the video passes at 1, 6 and 16 slots, the repeated-load memory check on the fresh install and on a 12 GB install the phase makes and takes down. Results in `artifacts_local/reports/speed_prelim_<date>/`, never committed. Each speed tier ends red below 90 % of its row in `scripts/bench/speed_bars.toml` (our own times, measured on a quiet host) and is not green while a cell has no row |
| `scripts/test/round.sh --phase shots --out <out>` | the three screenshot scripts and `render_detect_hero.py --check`, into `<out>/shots/`; the states the install cannot render are listed as not captured ([which and why](../../docs-site/docs/developer-guide/screenshots.mdx)); look at every image before one is committed |
| `scripts/test/round.sh --phase owner-stack --out <out>` | `scripts/release/owner_stack.sh` with the round's release bundle and images, one card, its own project and ports; the stack stays up |

The speed runs time a shared host, so they refuse to start until `OP_R3_QUIET_ACK` in the round inputs names the
message in which the other users of the host agreed to the quiet window. They also read `OP_CMP_DATA_ROOT` (the public
comparison sets) and `OP_R3_SPEED_CLIPS` (public clips with their `clips.json`, paths under `/bench-data`). A dry run
of any command (`--dry-run`) prints its steps and runs nothing.

The 0.7.0 upgrade install of a round runs on card `OP_ROUND_UPGRADE_CARD` (2 by default, or 0). On card 2 it takes
turns with the fresh install: the round stops the fresh one for the upgrade and starts it again where it is still
wanted. With a second free 48 GB card, set `OP_ROUND_UPGRADE_CARD=0` and the upgrade runs beside the fresh install's
tiers. The owner's stack takes card `OWNER_GPU` (2 by default).

Tier `py-gpu` runs the real segmenter beside the engine of card 1, on card `OP_ROUND_SEGMENTER_CARD` (2 by default, or
0), with the SAM 3 files of the input `OP_TEST_SAM3_DIR`. On the device card the GPU stack waits for the device tests.

Every install of a round starts with the converted models and the TensorRT engines of its card, copied from the model
repository of the device tests (`OP_TRT_TEST_MODELS` and its `-small` view; it may be on a network disk). The installer
checks them as it checks its own, builds what is missing or does not fit, and the round keeps a new engine beside it (the
folder's name with `-installs`), so no engine is built twice. The plate detector of the 0.7.0 install is the exception: the upgrade converts and builds it. The
last round before a publish runs with `--true-fresh`, so its installs convert and build everything as a new user's do,
and nothing of it is saved; it also downloads one small model from its publisher into an empty folder, since every install
reads the model store. The published model files never
change: the input `OP_R3_MODEL_STORE` names one folder (it may be on a network disk) that every install is given as its
read-only model store (`--model-store`) and the engine builds read their source checkpoints from, so no round downloads
or copies them again. Nothing writes the store and a file it lacks is refused: fill it before the round (a model cache
that an install has filled has the same four folders).

### Hard rule: the model cache does not change during release testing

A full round takes hours, and building the engines is the largest part of an install (the two PE encoder engines
alone take more than 30 minutes). From the first round of a release until the tag:

- Never delete, reset or prune the model cache (downloads, converted weights, prepared graphs, built engines). No
  cleanup step touches it, also when the disk is short: free something else.
- Never change a model, its weights or a pinned library of the export image.
- Never edit `export/**` or the `uint8` input writer between rounds. Each such edit rebuilds every engine in every
  install. A fix that has to is batched with the other export fixes and lands before the next full run, and the
  person cutting the release is told it costs a full engine rebuild.
- `--true-fresh`, whose installs use no converted file or engine of an earlier round, runs once: the last
  round before the publish. Its images are the published ones ([step 5](#steps)).

## Release rehearsal

Everything a release does short of publishing, in this order, on a clean checkout of the candidate commit. Nothing
in it is tagged, pushed or published: no `git tag`, no `git push`, no `--push`, no `gh release`. The
[model cache rule](#hard-rule-the-model-cache-does-not-change-during-release-testing) applies from the first round.

1. The full round: `scripts/test/round.sh --preflight --set release-0.8.0`, then
   `scripts/test/round.sh --set release-0.8.0 --out <out> --keep inst-op-r3-inst` (steps 5 to 7 need the kept
   install). The last round before a publish adds `--scan always --true-fresh`.
   - The set needs the input `OP_R3_VLM_ID`, and its tier `transcript-real` needs a running OpenTranscribe
     (`OP_R3_TRANSCRIBE_URL` and the other inputs the preflight names).
   - Tier `fe-ui-acceptance` needs verdicts: run with `--ui-judge anthropic` (public photos only), or write them and
     run `--out <out> --only fe-ui-acceptance --ui-stage apply`, then `--out <out> --phase 4`.
   - The tiers the set leaves out, with reasons, are in
     [plan 32 section 11.4](../design/v080_rust/32_release_completion_plan.md#114-rr15s-tier-set-release-080).
2. Pre-flight: [step 1](#steps).
3. Release assets: `make release-verify` (step 2).
4. Images under their release names, the round's own: `scripts/release/build_and_publish.sh --retag --record <out>/built-images.tsv` (step 5).
5. `scripts/test/round.sh --phase speed --out <out>`
6. `scripts/test/round.sh --phase shots --out <out>`
7. `scripts/test/round.sh --phase owner-stack --out <out>` (steps 5 to 7:
   [speed runs, screenshots and the owner's stack](#speed-runs-screenshots-and-the-owners-stack)).
8. Install from a built bundle. `ALLOW_UNPINNED_LOCK=1 scripts/release/build_deploy_bundle.sh v0.8.0` writes
   `dist/release-v0.8.0/`. This bundle still carries the 0.7.0 `images.lock`, so it is only for an install by tag
   of the images of step 4; step 8 of [Steps](#steps) builds the one to publish.
   `bash dist/release-v0.8.0/setup-openprocessor.sh --unattended --release-dir "$PWD/dist/release-v0.8.0" --version v0.8.0 --image-tag 0.8.0 --dir <install-dir> --project <compose-project> --port-base <port> --tiers core,cropwright,render,curation,vlm,trainer`,
   then the [scripted acceptance run](#scripted-acceptance-run-release-gate) against it.
9. The two rows of [one acceptance run per layout](#one-acceptance-run-per-layout) that no tier runs: the fresh
   `scale` install and the layout switch.

`scripts/test/round.sh --phase cleanup --out <out>` takes the kept install down. The owner's stack stays up.

## CI parity: every gate, run locally before the release PR

`ci.yml` runs on every pull request and on pushes to `main` and `int/**`; `frontend.yml` and `phone-*.yml` run on pushes to those branches and on pull requests to `main`, with path filters; `security-scan.yml` runs on `main` and its pull requests. Run each gate here first. `scripts/test/round.sh` runs every tier of `scripts/test/tiers.toml` once; the `ci` field of each tier names the job below that runs it, and the `-m` expressions come from `scripts/test/tiers.py`. Take the
shared host lock and cap `-n` when other sessions are running; `uptime` shows the load.

The browser tiers of the round (`fe-live`, `fe-live-writes`, `fe-passkeys`, `fe-ui-acceptance`) need the udev rule `scripts/test/host/99-openprocessor-veth-no-ipv6.rules` on the host (install command in its header): without it every container start fails Chromium's pending requests with `ERR_NETWORK_CHANGED`, and the round's preflight refuses these tiers.

| Workflow and job | Local command |
|---|---|
| `ci.yml` `docs-tests` (docs-only changes) | `$PY scripts/docs/check_docs_vs_code.py`, then the tests that read docs: `mapfile -t f < <(git grep -lE "\.mdx?['\"]\|['\"]docs/\|docs-site\|README\|CHANGELOG\|CLAUDE\.md" -- 'tests/*.py' ':!tests/live/*' ':!*conftest.py'); $PY -m pytest "${f[@]}" -q -n 16 --no-cov -m "$($PY scripts/test/tiers.py marker py-offline)"` |
| `ci.yml` `pytest` (4 shards) | `COVERAGE_FILE=.coverage.shard-offline $PY -m pytest tests/ -q -n 16 -m "$($PY scripts/test/tiers.py marker py-offline)" --cov=src --cov=scripts --cov-report=` with `OP_GATE_STRICT=1` (one full run equals all four shards), then `$PY -c "import src.main"`; needs the pinned ExifTool (`docker/buildlib/install_exiftool.sh`), ffmpeg, helm, packer and `frontend/node_modules`, or those tests fail as skips under strict mode |
| `ci.yml` `db` (8 shards) | `COVERAGE_FILE=.coverage.shard-db $PY -m pytest tests/ -q -n 8 --dist loadfile -m "$($PY scripts/test/tiers.py marker py-db)" --cov=src --cov=scripts --cov-report=`, then `COVERAGE_FILE=.coverage.shard-db-events $PY -m pytest tests/ -q -p no:xdist -m "$($PY scripts/test/tiers.py marker py-db-events)" --cov=src --cov=scripts --cov-report=` (`make test-db` runs both, without coverage); needs Docker (testcontainers builds `docker/postgres`) |
| `ci.yml` `coverage` | `$PY -m coverage combine .coverage.shard*`, then `$PY -m coverage report --fail-under=80` |
| `ci.yml` `families` | `PYTHONPATH=. $PY tests/_ultralytics_weights.py fetch`, the original YOLOv5 ONNX exports as the job makes them, then `$PY -m pytest tests/ -q -m families --no-cov` (network). Not in the set `release-0.8.0` |
| `ci.yml` `native` | in `engine/`: `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets --locked -- -D warnings`; `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked`; `cargo test --workspace --locked`; the `cargo check --features ...` line of the job's "Device tests compile" step; `cargo deny check licenses bans sources`; `cargo shear --deny-warnings --locked`; `cargo deny check advisories` (network); `cargo xtask kernels check`; `cargo build --workspace --release --locked`; then `$PY -m pytest tests/ -q --no-cov -m native` (path-wide). `scripts/dev/native_cargo.sh` is the wrapper the hooks use; take a per-lane `CARGO_TARGET_DIR`. |
| `ci.yml` `rust-s3` | a Silo S3 server from the image of `docker/test/compose.s3.yml` with a bucket, `AWS_*`, `OP_TEST_S3_ENDPOINT` and `OP_TEST_S3_BUCKET` set, then in `engine/`: `cargo nextest run -p op_storage --features op_storage/s3-tests --profile s3-tests --locked` |
| `ci.yml` `pre-commit` | with `SKIP=cargo-fmt,cargo-clippy,cargo-doc,cargo-test,cargo-check-device-tests,cargo-deny,cargo-deny-advisories,cargo-shear,engine-kernels,standards-guard-tests,ktlint-android` exported (the other jobs run those): `.venv/bin/prek run --all-files`, then `.venv/bin/prek run --all-files --hook-stage pre-push`; needs `go`, `golangci-lint`, `hadolint`, `actionlint`, `shellcheck`, `shfmt`, `helm`, `kubeconform`, `packer` and Docker |
| `ci.yml` `changelog` | `CHANGELOG.md` must be in the diff when `src/ scripts/ docker/ export/ models/` change |
| `frontend.yml` `check` | in `frontend/`: `npm ci && npm run check && npm run lint && npx knip && npx knip --production -c knip.production.jsonc && npm test`, then `npm run build 2>&1 \| tee build.log; ! grep -qi deprecated build.log` (ruff, in pre-commit, already parses every `frontend/e2e/**/*.py`) |
| `frontend.yml` `e2e-stubbed` | in `frontend/`, with `OP_GATE_STRICT=1`: `python3 -m venv e2e/.venv && e2e/.venv/bin/pip install -r e2e/requirements.txt && e2e/.venv/bin/playwright install --with-deps chromium && xvfb-run -a npm run test:e2e` (the map needs WebGL2) |
| `frontend.yml` changelog | `frontend/CHANGELOG.md` in the diff when `frontend/src` or `frontend/scripts` change |
| `docs.yml` | in `docs-site/`: `npm ci && npm run typecheck && npm run build` (fails on a broken link) |
| `docs-links.yml` (weekly) | `lychee --no-progress --scheme https --max-retries 2 --timeout 20 README.md INSTALLATION.md SECURITY.md CONTRIBUTING.md docs docs-site/docs` (network) |
| `security-scan.yml` `fs-scan` | `trivy fs --severity CRITICAL,HIGH --ignore-unfixed --ignorefile scripts/release/trivy-allowlist.txt --exit-code 1 .` |
| `security-scan.yml` `advisories` | `scripts/dev/audit_advisories.sh` (needs `pip-audit` and `npm`; network) |
| `security-scan.yml` `vendored-libs-scan` | for `<image>` in `frame-engine` and `segmenter`: `trivy sbom --severity HIGH,CRITICAL --ignore-unfixed --ignorefile scripts/release/trivy-allowlist.txt --exit-code 1 docker/<image>/vendored-c-libraries.cdx.json` |
| `security-scan.yml` `image-scan` x10 | covered by step 5 (the Trivy CRITICAL,HIGH gate on all ten images) |
| `phone-android.yml`, `phone-ios.yml` | `phone/android/scripts/test.sh --device --skip-screens`; `phone/ios/scripts/test.sh` on the Mac (it covers both iOS jobs; not release gates: the apps are not shipped) |

## Steps

1. Pre-flight: run `scripts/release/preflight.sh --version 0.8.0` (also `make release-preflight`). It refuses a
   dirty tree, checks `VERSION` and the two `[0.8.0]` changelog sections, then runs the release ancestry check
   (`scripts/release/check_release_ancestry.py`: the latest `v*` tag is an ancestor of HEAD), pre-commit (skipping the cargo fmt, clippy, doc, test, deny and shear hooks),
   the pre-push stage, the contract check, the naming scan, the version test, the docs check and the Trivy
   fs gate, one log per step, non-zero if any failed. The list below is what those gates cover. Confirm `VERSION` is `0.8.0`; `tests/test_version_consistency.py` guards `pyproject.toml`,
   `docs-site/package.json` and its lock, `frontend/package.json` and its lock, every `OP_IMAGE_TAG`
   default in the compose files, `SCRIPT_VERSION` in `setup-openprocessor.sh`, the CLI default, the
   frontend image default, the native workspace and lock, the Helm chart, the cloud-init files and the
   roadmap. Confirm that both changelogs have nothing left under `[Unreleased]` that the release ships (move
   it into `[0.8.0]`), that the `CHANGELOG.md` and `frontend/CHANGELOG.md` `[0.8.0]` dates are the release
   day (edit if not), that `docs/releases/v0.8.0.md` is current with its `<!-- pending: ... -->` comment
   filled, and that the tree is clean on the branch to release.
   Then run the gates of the CI parity table, `$PY scripts/codegen/generate_contracts.py --check`,
   `python3 scripts/codegen/check_naming_leaks.py`, and the history scan of the final range.
2. Prove the asset set: `make release-verify` (runs `scripts/release/verify_release_assets.sh`; it touches
   no running stack and uses its own project name, `opverify-<pid>`). It builds the assets to a temp dir,
   dry-runs the installer against them and checks that a tampered tarball and installer are refused.
3. Re-render the cloud-init files if `VERSION` changed after the bump commit:
   `$PY scripts/release/render_cloud_init.py` (the `cloud-init-render` hook checks it).
4. The release carries no model weights: an install converts each default model from its publisher's file. Before
   the release, re-check that every pin in `export/model_sources.py` (and the pin tables it reads) still
   resolves, and run `python export/install_weights.py` for the whole default set on a clean model folder in the
   export image: every model `installed`, a second run all `kept`, no network on the second run. The
   points-of-interest file is a separate release set (`scripts/release/publish_points_asset.py`).
5. The images are built once, by the last round, and published as they are: what was tested is what ships.
   Commit everything first, the changelog dates and release notes included: a commit after that round means
   another round, because the push refuses a record of another commit. Run the last round with
   `--scan always --true-fresh` (today's OS packages, every image scanned, installs that start from nothing). Its build step is
   `build_and_publish.sh --dry-run`: it builds all ten images from an archive of the committed revision (the
   first build also makes the local ffmpeg base image, `scripts/release/build_ffmpeg_base.sh`, about 2 h),
   audits each one (`scripts/release/audit_image_files.py`: every file of a directory the image copies from
   the build context must be tracked at the release revision, and no model artifact over 1 MiB may be baked
   in), runs the Cropwright nginx smoke and writes `<out>/built-images.tsv`, one line per image: service,
   image ID, commit. The round then runs the Trivy CRITICAL,HIGH gate (no fixable CRITICAL or HIGH outside
   `scripts/release/trivy-allowlist.txt`) and checks the image-size budgets
   (`scripts/release/image_budgets.tsv`; reports only). **Read `<out>/build-images.log`: it must show ten
   `audit clean: <service>` lines**, one per image, and `<out>/build-scan.log` the Trivy result of all ten.
   The recorded images are also held as `op-local/<image>:0.8.0-tested`, which the round's cleanup leaves.
   `make release-dry-run` builds and scans without recording: a check, not what is published.
6. Push images and pin them: `docker login`, then
   `scripts/release/build_and_publish.sh --push --record <out>/built-images.tsv` (also
   `make release RECORD=<out>/built-images.tsv`). It builds nothing: it tags the recorded image IDs with the
   release names, scans them again and pushes. It refuses before the first push, naming the service, when an
   image has no record, was built from another commit than HEAD, or is no longer the recorded image. A dirty
   tree is refused, and so are `--allow-dirty` and an existing `v0.8.0` tag that is not at HEAD.
   It pushes `davidamacey/{openprocessor,openprocessor-server,openprocessor-export,openprocessor-ml,openprocessor-segmenter,openprocessor-frame-engine,openprocessor-trainer,openprocessor-library-render,openprocessor-postgres,cropwright}:0.8.0`
   (not `latest`), pulls and resolves the third-party digests, and writes `images.lock` (23 lines) and
   `images.lock.sha256`. Check `rg 'dev[0-9a-f]$' images.lock` finds nothing, that `rg -c . images.lock`
   is 23 with a `cropwright=` line, a `tusd=` line and no `opensearch` line, and that
   `rg -c ':0\.8\.0@' images.lock` is 10.
   `tests/compose/test_image_keys_cover_compose.py` fails when a compose service image has no key in the
   table. If a key is added to the table after step 6 has pushed, do not rebuild: run
   `scripts/release/build_and_publish.sh --third-party-only`, which pulls and pins only the keys the lock
   lacks, keeps every other line as released, and rewrites `images.lock.sha256`; then redo step 7 and
   rebuild the bundle (step 8).
7. Commit the lock: `git add images.lock` then `git commit -m "chore(release): pin v0.8.0 image digests"`.
   (`images.lock.sha256` is a local artifact, not committed.)
8. Build the release assets from the committed tree: `scripts/release/build_deploy_bundle.sh v0.8.0`. It
   refuses an unpinned lock. Output: `dist/release-v0.8.0/` holding `openprocessor-deploy-v0.8.0.tar.gz`,
   `SHA256SUMS`, `setup-openprocessor.sh`, `release-manifest.txt`. Check the real assets before
   publishing: `cd dist/release-v0.8.0 && sha256sum --check --ignore-missing SHA256SUMS` (the tarball
   and installer lines; the other lines name files inside the tarball), then the clean-host install and
   `scripts/release/acceptance_run.sh` (the section above).
9. Get the release onto `main`. CI, GitHub Pages and the one-line installer all follow `main`
   (`OP_GH_DEFAULT_REF` in `setup-openprocessor.sh`), so merge the release branch into `main` with a merge
   commit (`--no-ff`, never squash) through a pull request against `main`, so CI runs once on the real
   merge commit, and push it. This is the owner's call: nothing here merges for you.
10. Tag: `git tag -a v0.8.0 -m "OpenProcessor v0.8.0"` then `git push origin v0.8.0`. (`make release`
    refuses a tag that is not at HEAD, so tag after step 7.) Verify the push with `git ls-remote` and
    the CI run, never a piped exit code.
11. Publish (immediately, not a draft):
    `gh release create v0.8.0 --title "OpenProcessor v0.8.0" --notes-file docs/releases/v0.8.0.md dist/release-v0.8.0/openprocessor-deploy-v0.8.0.tar.gz dist/release-v0.8.0/SHA256SUMS dist/release-v0.8.0/setup-openprocessor.sh dist/release-v0.8.0/release-manifest.txt`
    Then run the [post-release verification](#post-release-verification). When it passes, move `latest`:
    `make release-promote` (`scripts/release/build_and_publish.sh --promote`; it builds and pushes no layers,
    and refuses if a `:0.8.0` tag in the registry no longer has the digest of its `images.lock` line), then
    `scripts/release/post_release_verify.sh --version v0.8.0 --promoted`.
12. After the release, the same day: merge `main` into every active integration branch, so no branch builds on a
    tree that lacks the release. For each `int/*` branch: `git merge --no-ff origin/main` (resolve hunk by hunk,
    never `--ours`/`--theirs` for a whole file). A migration of the branch that reused a released revision
    number moves up past the release's head (the release's files stay byte for byte; 0.8.0 moved its 0069..0080
    to 0071..0082 after 0.7.0 shipped 0069 and 0070). Then mark the release's revisions released (for 0.8.0,
    every revision after `0070_transcript_link_key` up to the head):
    append the lines `python3 scripts/db/released_revisions.py <revision> ...` prints to
    `src/db/migrations/released_revisions.txt`, add the tag and its head revision to `RELEASES` in
    `scripts/db/released_revisions.py`, and write the tag's schema dump to
    `tests/db/released_schemas/<tag>.sql` (the `-- alembic revision: <head>` line, then `pg_dump --schema-only
    --no-owner --no-privileges` of a database migrated to the tag's head, run as `op_super`; take it from the tag's `db-migrate`d stack) (`tests/db/test_upgrade_from_release.py` upgrades from it;
    `released_revisions.py --check` pins its SHA-256), and `python3 scripts/codegen/check_migration_safety.py --tighten`
    drops their lines, since a frozen revision is not judged again. Finally run
    `python3 scripts/release/check_release_ancestry.py --rev <branch>` on each branch: it exits 1 while the latest
    `v*` tag is not an ancestor. The `pre-push` hook `release-ancestry` refuses a push to `int/*` that fails it,
    and `scripts/release/preflight.sh` runs it on the release commit.
13. After the release: the repository may move to a GitHub organization. Do this only once the release is
    published, so 0.8.0 ships with the URLs the tag was built with; GitHub redirects the old repository
    URL, but Pages, Docker Hub and the raw installer URL do not all follow. Work through every place that
    carries the owner, in a follow-up change, then re-run `check_docs_vs_code.py` and
    `scripts/codegen/check_naming_leaks.py`:
    - `rg 'davidamacey/OpenProcessor'` for repository URLs: `setup-openprocessor.sh` (the raw installer
      URL and release download URLs), `INSTALLATION.md`, `README.md`, `SECURITY.md`, `CONTRIBUTING.md`,
      `docs-site/site.config.ts`, `docs-site/docs/**`, `docs-site/src/data/roadmap.json` (`repo`),
      `.github/ISSUE_TEMPLATE/config.yml`, the OCI `source` labels in the Dockerfiles,
      `frontend/package.json`, and the tests that assert the URL (`tests/installer/`,
      `tests/test_release_build_and_publish.py`).
    - Docker Hub: the images are named `davidamacey/<name>` (`OP_IMAGE_NAMESPACE` in
      `scripts/release/build_and_publish.sh` and `setup-openprocessor.sh`, the `OP_IMAGE_REPO` defaults in
      the compose files). A new
      namespace needs the ten repositories created, the images re-pushed by a new `make release`, and
      a fresh `images.lock`. Old tags stay pullable under the old name.
    - `CODEOWNERS` and `.github/dependabot.yml` (reviewers, assignees).
    - Repository secrets and variables (Docker Hub token, Actions secrets) and the `github-pages`
      environment, which do not transfer with every setting; re-create them and re-run the docs workflow
      by hand.
14. Cleanup pass: `git worktree list` shows only the main checkout, `git branch --merged` is empty, and
    scratch under `.claude/tmp/` is deleted.

## Post-release verification

`scripts/release/post_release_verify.sh --version v0.8.0` runs the checks below that need no install: the release
and its four assets, the installer checksum and dry run, the `api` and `cropwright` digests against `images.lock`,
and every published image at `0.8.0` (the image list comes from `scripts/lib/image_keys.sh`); with `--promoted`,
after `make release-promote`, also that each `:latest` has the digest of its `images.lock` line. It
prints PASS or FAIL per check and touches no running stack. The real install, the 0.7.0 upgrade and the 0.6.0
refusal stay manual.

- `gh release view v0.8.0` lists the four assets and is not a draft.
- On a scratch directory: `curl -fsSLO` the release `setup-openprocessor.sh` and `SHA256SUMS`,
  `sha256sum --check --ignore-missing`, then
  `bash setup-openprocessor.sh --version v0.8.0 --dry-run --dir /tmp/op-verify`.
- On a scratch host or `--dir`/`--project` pair that does not touch a live stack: a real install with
  `--version v0.8.0`, the health check passes, and Cropwright answers on its port.
- `docker pull davidamacey/openprocessor:0.8.0` digest equals the `api` line in `images.lock`, and
  `docker pull davidamacey/cropwright:0.8.0` equals the `cropwright` line.
- Docker Hub shows the ten repositories at `0.8.0`, and after the promotion at `latest`.
- On a 0.7.0 install, `./openprocessor upgrade` moves it to 0.8.0, the health check passes and the library is
  still there.
- On a 0.6.0 install, `./setup-openprocessor.sh --version v0.8.0` is refused with "this version cannot
  upgrade in place" and the install is left as it was.
