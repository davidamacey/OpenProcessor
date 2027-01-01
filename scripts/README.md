# Scripts

Setup and management scripts, release tooling, dataset fetchers, code
generators and the curation workers and tools.

Run Python scripts with the project venv binary (`.venv/bin/python`), or inside
the `api` container where the script says so.

## Root-level scripts

### `setup-openprocessor.sh` (repo root)

The one-line installer. It installs a pinned release into its own directory
with no git clone and no host Python. Flags and behavior:
[INSTALLATION.md](../INSTALLATION.md#one-line-installer).

### `openprocessor` (repo root) and `openprocessor.sh`

The management CLI. `scripts/openprocessor.sh` is a three-line shim that
`exec`s the root `openprocessor` script, so `./scripts/openprocessor.sh status`
works from a checkout. Every subcommand is listed in
[INSTALLATION.md](../INSTALLATION.md#the-openprocessor-cli); `./openprocessor help` prints the list.

### `setup.sh`

Source-checkout setup: detects the GPU, picks a profile, installs the model
weights and engines, writes `.env`, starts the services and runs smoke tests.
Not for installed directories.

```bash
./scripts/setup.sh                                  # interactive
./scripts/setup.sh --yes                            # defaults, no prompts
./scripts/setup.sh --profile=standard --gpu=0 --yes
```

| Flag | Meaning |
|---|---|
| `--yes`, `-y` | accept defaults |
| `--profile=NAME` | `minimal`, `small`, `standard` or `full` |
| `--gpu=ID` | GPU to use (default 0) |
| `--skip-models` | skip the model install step (keep existing engines and weights) |
| `--skip-start` | configure only |
| `--force` | re-apply the profile and GPU to an existing `.env`, keeping its other values (an existing `.env` is never touched otherwise) |
| `--curation` | print the curation next steps at the end |

### Other root scripts

| Script | Purpose |
|---|---|
| `resize_images.py` | Batch image resizing with multiprocessing: `.venv/bin/python scripts/resize_images.py DIR --size 640` |
| `security-scan.sh` | Trivy image scan helper (`make scan`) |
| `setup_face_test_data.sh` | Fetches the public face test images |
| `generate-architecture-diagrams.sh` | Renders the architecture diagrams |
| `purge_face_data.py`, `purge_plate_text.py`, `purge_text_data.py` | Erase stored face, plate-text and recognised-text data; the CLI `faces purge`, `ocr purge` and `plate-text purge` call them |

## Folders

| Folder | What is there |
|---|---|
| `admin/` | Account and service-key commands behind `openprocessor user ...` |
| `backup/` | The backup, restore and gateway commands behind `openprocessor backup ...` |
| `bench/` | Benchmark and evaluation drivers (see [bench/README.md](bench/README.md)) |
| `codegen/` | Contract generators and the guard checks (below) |
| `curation/` | Worker entry points, ingest and import clients, backfills, `bakeoff/` (below) |
| `datasets/` | Public sample-data fetchers (below) |
| `db/` | Migration runner, the released-revisions check, the VLM pause helper |
| `deploy/` | Validators for the Helm chart and the Packer templates |
| `dev/` | Lane and gate helpers: `lane_check.sh`, scoped cargo wrappers, gate verdict and skip tools |
| `docs/` | Docs checks and screenshot capture (below) |
| `examples/` | `wheel_example_live.py`, the cars and wheels example |
| `flower/` | The Flower configuration |
| `healthcheck/` | Container health checks for the app and the Celery pools |
| `lib/` | Shell and Python libraries sourced by the installer and the CLI (below) |
| `library/` | Photo-library importers (Apple Photos, Immich, Takeout) and the place-data fetchers |
| `native_parity/` | Captures inputs and compares the native engine against the Python and ONNX Runtime oracles |
| `release/` | Release build, publish, audit and acceptance scripts (below) |
| `research/` | Clustering and retrieval research scripts behind [`docs/research/`](../docs/research/README.md) |
| `test/` | The test-tier runner (`tiers.py`, `tiers.toml`) and the GPU device tests |
| `tls/` | `make_self_signed.sh`, a self-signed certificate for the web app |
| `validation/` | The model validation CLI (`validate_models.py`), visual-result rendering and the per-chapter test lists |

## `scripts/lib/`

Libraries sourced by the installer and the CLI: `colors.sh`, `gpu.sh`,
`ports.sh`, `config.sh` (with `config_models.sh`), `model_setup.sh` (tables in
`model_groups.sh`), `host_sizing.sh` (API worker count), `image_keys.sh` (the
`images.lock` key table), `compose_files.sh` (the overlay list), `vlm_catalog.sh`
(reads `examples/vlm/catalog.tsv`) and `vlm_switch.sh` (`openprocessor vlm
use|apply|status|probe`). The CLI loads its command groups on demand from
`cli_core.sh`, `cli_dev.sh` (checkout-only), `cli_gpu.sh` and the other
`cli_*.sh` files. Checkout-only helpers: `setup_prereq.sh` and
`setup_services.sh` (the `setup.sh` steps).

## `scripts/release/`

| Script | Purpose |
|---|---|
| `build_and_publish.sh` | Builds every published image and gates on a Trivy scan (`--dry-run`, `make release-dry-run`; `--record` notes what was built). `--push --record` pushes the version tags of those images, building nothing, and writes `images.lock` (`make release`); `--promote` moves `:latest` to them afterwards (`make release-promote`) |
| `acceptance_run.sh` (with `acceptance_lib.sh` and the `acceptance_phases*.sh` files) | The scripted clean-install-to-uninstall release acceptance run (`make acceptance`) |
| `lost_files_check.sh` | On a running install that is thrown away afterwards: each settings or password file goes missing in turn, and the installer stops or, for `.env`, goes on with `--accept-lost-files` (the round's small install) |
| `verify_release_assets.sh`, `post_release_verify.sh`, `audit_image_files.py` | Check the published release assets, and audit an image's files against git |
| `build_deploy_bundle.sh` | Builds the installer's release assets (`SHA256SUMS`, the file list from `release-manifest.txt`): `build_deploy_bundle.sh vX.Y.Z [SRC] [OUT]` |

## `scripts/codegen/`

| Script | Purpose |
|---|---|
| `generate_contracts.py` | Regenerates (or `--check`s) every file under `contracts/` (`make contracts`, `make contracts-check`) |
| `export_api_contracts.py`, `export_region_status_to_ts.py` | The individual generators |
| `check_naming_leaks.py` | Pre-commit scan for private names and domain vocabulary in the tracked tree; allowlist in `naming_leak_allowlist.txt` |
| `check_file_size.py` | Per-file line-count cap over all first-party code, with a shrink-only baseline |
| `check_layering.py` | Import-direction contracts between routers, services and clients |
| `check_ruff_ratchet.py` | Per-function complexity and per-file broad-except ratchets |
| `check_process_ids.py` | No work-package ids or history names in comments, docstrings or file names |
| `check_cited_paths.py` | Comments and docstrings cite files that exist |
| `check_vulture.py` | No new unused code; reviewed false positives in `vulture_whitelist.py` |

The ratchets read `baselines/*.txt` (see [CONTRIBUTING.md](../CONTRIBUTING.md#guards-and-baselines)).

## `scripts/datasets/`

Public, license-filtered sample data. No dataset ships in the repo.

| Script | Purpose |
|---|---|
| `fetch_coco_subset.py` | Pinned, seeded COCO 2017 subsets (`make sample-coco-readme`, `sample-coco`, `sample-coco-cars`). Manifests in `manifests/` |
| `fetch_openimages_plates.py` | Pinned Open Images V7 region sample (`make sample-plates`) |
| `fetch_test_images.py` | Two public COCO val2017 images for the demo targets and the smoke test (`make download-test-images`) |
| `build_import_fixture.py` | Builds the four dataset-import layouts (`yolo`, `coco`, `yolo_region`, `yolo_region_only`) and `FIXTURE.json` from a COCO subset (`make sample-coco-import`) |

`make sample-clean` removes everything fetched.

## `scripts/examples/`

`wheel_example_live.py` runs the cars and wheels example against a live stack:
creates the project, activates the example region profile and prompt pack,
ingests 200 train photos, exports the wheel boxes, trains and promotes a model,
compares it on 50 held-out photos and calls `/detect`; it writes one results file.
Flags: `--api`, `--project`, `--api-prefix`, `--data-dir`, `--container-dir`, `--results`,
`--gpu`, `--epochs`, `--model-name`, `--fetch-only`, `--drain-timeout`, `--train-timeout`,
`--job-timeout`. See the example in [README.md](../README.md#example-cars-and-wheels).

## `scripts/docs/`

| Script | Purpose |
|---|---|
| `check_docs_vs_code.py` | Checks docs against the code: routes exist, `OP_*` variables are read, links and anchors resolve. `--only FILE...` limits it |
| `capture_backend_screens.py`, `capture_hero_frames.py`, `create-workflow-gif.sh` | Build the docs-site screenshots and walkthrough GIF from public sample data |

## `scripts/curation/`: workers and tooling

The curation subsystem ships behind the `curation` compose profile. See
[`docs/CURATION.md`](../docs/CURATION.md). Scripts that act on a project take
`--project SLUG` (default `$OP_CURATION_PROJECT`, else `default`) and bind it
before touching the database.

### Workers (compose services)

`curation-auto-label-worker`, `curation-assist-loop-worker` and `cluster-worker` are Celery workers (`celery -A src.tasks.app worker -Q ...`); they have no script here.

| Path | Service | What it does |
|---|---|---|
| `worker/` | `curation-detection-worker` | Region cascade over pending items, for every active project in turn |
| `vlm_worker.py` | `curation-vlm-worker` | Long-lived VLM labeling and verification loop |
| `bakeoff/` | `curation-evaluator` | Model-comparison harness: scores models per class on an eval dataset's test split, aggregates comparisons; domain examples under `examples/bakeoff/` |

### Ingest and import

| Path | What it is |
|---|---|
| `bulk_ingest.py` | Bulk ingest of a folder or manifest the API container can see, as a resumable background run (a client of `POST /curation/projects/{project}/ingest/bulk`): live progress and rates, cancel with Ctrl-C, failed images listed. `--folder /data/source/...` or `--manifest FILE`; `--status RUN_ID`, `--cancel RUN_ID`, `--no-wait` |
| `ingest_upload.py` | Byte-upload ingest for storage the API cannot mount: reads files locally and posts them to `POST /curation/projects/{project}/ingest/upload`; resumes with `POST /curation/projects/{project}/ingest/path_lookup` and server-side content-hash dedup |
| `import_labeled_dataset.py` | Client of `POST /curation/projects/{project}/datasets/imports`. Previews a dataset (YOLO, COCO, OpenProcessor export), builds the by-name mapping from `--map CLASS=ID`, `--create CLASS[=NAME]`, `--skip`, `--region`, `--accept-suggestions` (`--images-only` skips every class), starts or resumes (`--resume IMPORT_ID`) and polls. `--dry-run` previews only; `--state-dir` writes the per-split cohort `eval_regions_vs_gt.py` reads |
| `eval_regions_vs_gt.py` | Scores the region cascade against a whole-frame YOLO ground truth of the region class: recall at IoU 0.5 and `--iou`, precision, F1, mean IoU, background false positives, per-detector and per-status breakdowns and a `misses.jsonl`. `--wait-pending` polls until the cascade drains |

### Backfills and repairs

Most are dry-run by default and write only with `--apply`, under OCC; check `--help` for each.

| Path | What it does |
|---|---|
| `backfill_scores.py` | Backfill item-quality scores |
| `run_probe.py` | Probe-inference backfill: writes the `probe_pred_*` fields behind the uncertainty and model-disagreement review tabs; `--resume` skips items already scored by the same `--model-version` |
| `requeue_regions.py` | Re-run the region stage on items parked in a terminal failure status, through the same selection and lock rule as `POST /curation/projects/{project}/reprocess`. `--missing-status` backfills items with no region status. Never touches human- or import-owned boxes |
| `reclassify_after_registry_growth.py` | After adding classes or synonyms, rewrite the unmatched VLM answers whose raw label now resolves to an active class (never validated) |
| `cluster_raw_labels.py` | Cluster the VLM's free-text class labels into candidate sub-classes and write the `raw_label_clusters` rows (one per raw label) read by `GET /curation/projects/{project}/review/raw_label_clusters` (`--dry-run --report` previews) |
| `prune_exports.py`, `prune_training_runs.py` | Keep-last retention for export directories, finished training runs and bake-off output |
| `seed_live_harness.py` | Seeds the throwaway `docker/test/compose.yml` live stack. It refuses to run against an index without a `verify_` prefix. Never point it at a real deployment |

## Makefile operations

```bash
make help           # every target
make up             # core stack
make up-monitoring  # core plus Prometheus, Grafana, Loki
make down
make logs-api
make test           # offline pytest suite
make curation-up    # curation workers
make contracts      # regenerate contracts/
make sample-coco-readme
```

## Related folders

| Folder | Purpose |
|---|---|
| [export/](../export/) | Model export scripts (ONNX, TensorRT) |
| [tests/](../tests/) | Offline test suite and utilities |
| [bench/](bench/README.md) | Benchmark tools; see [PERFORMANCE.md](../docs/PERFORMANCE.md#benchmarking) |
| [docker/test/](../docker/test/) | Live write-path verification harness |

## Port reference

All ports are listed in [Compose profiles](../docs-site/docs/getting-started/compose-profiles.mdx#ports).
