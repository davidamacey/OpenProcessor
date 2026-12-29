# ==================================================================================
# Makefile for OpenProcessor - Visual AI Processing Engine
# ==================================================================================
# This Makefile provides convenient shortcuts for common development tasks
# with unified service management.
# ==================================================================================

# Default shell
SHELL := /bin/bash

# Variables
# Installer plan §1: docker-compose.yml is deploy-safe (no `build:`, no
# source mounts); every `build:` block and source mount lives in
# deploy/compose/docker-compose.dev.yml instead. The Makefile only ever runs from a
# checkout, so compose_file_args adds that overlay (src/main.py exists next to the compose file).
# The -f list is the one the CLI and the installer use (scripts/lib/compose_files.sh, compose_file_args:
# the base file, the dev overlay, the layout, the overlays .env switches on, the user's own
# docker-compose.local.yml), so `make up` recreates a service with the files `./openprocessor start` uses.
# compose_file_args reads .env itself, so the list does not depend on the `-include .env` further down.
COMPOSE_FILE_FLAGS := $(shell bash -c 'source scripts/lib/compose_files.sh && compose_file_args . && printf "%s " "$${COMPOSE_FILE_ARGS[@]}"')
ifeq ($(strip $(COMPOSE_FILE_FLAGS)),)
$(error scripts/lib/compose_files.sh listed no compose files: run make from the repository root)
endif
# The installer's computed values (.install/managed.env) come before .env, so a value a person sets in .env wins:
# the order the services read them in (docs/design/v080_rust/25_env_minimal_plan.md, section 4.3).
ENV_FILE_FLAGS := $(if $(wildcard .install/managed.env),--env-file .install/managed.env) $(if $(wildcard .env),--env-file .env)
COMPOSE = docker compose $(ENV_FILE_FLAGS) $(COMPOSE_FILE_FLAGS)
# The gpu-arbiter overlay goes before the user's own docker-compose.local.yml, which stays last so it wins.
DEV_COMPOSE_FLAGS := $(if $(findstring -f ./docker-compose.local.yml,$(COMPOSE_FILE_FLAGS)),$(subst -f ./docker-compose.local.yml,-f deploy/compose/docker-compose.gpu-arbiter.yml -f ./docker-compose.local.yml,$(COMPOSE_FILE_FLAGS)),$(COMPOSE_FILE_FLAGS) -f deploy/compose/docker-compose.gpu-arbiter.yml)
DEV_COMPOSE = docker compose $(ENV_FILE_FLAGS) $(DEV_COMPOSE_FLAGS) --profile curation --profile segmenter --profile vlm --profile training
# The curation services `curation-up SERVICES=...` accepts (the evaluator is on demand).
CURATION_SERVICES := curation-detection-worker curation-vlm-worker curation-auto-label-worker curation-assist-loop-worker curation-probe-worker curation-evaluator
V := .venv/bin
# Prefer the project venv's interpreter when it exists; fall back to
# system python3 for a fresh checkout that hasn't created .venv yet.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
# The Python API container (shell, profiling, benchmarks, restart after a route change). The Rust
# front in front of it is the service `api`; `make logs-api` follows both.
API_SERVICE := api-py
# One-shot export-image container: the converters and the export scripts are not in the API image.
EXPORT_RUN = $(COMPOSE) run --rm --no-deps -T model-export
# The key goes to curl on stdin as a header file (curl -H @-, https://curl.se/docs/manpage.html#-H), so it never
# shows in the process list; ab has no such option and takes the header on its command line.
API_CURL = printf 'Authorization: Bearer %s\n' "$$OP_API_KEY" | curl -H @-
SCRIPTS_DIR := scripts

# Load ports (and any other overrides) from .env if present, so a shared
# host running a second isolated stack only has to edit one file. Values
# here are still overridden by `make VAR=value ...` on the command line
# (`?=` below never re-overrides an already-set variable, but the .env
# assignment above is a plain `=` and make's command-line vars always win
# regardless — see `man make` VARIABLES/OVERRIDING).
-include .install/managed.env
-include .env

# Faces off (OP_FACES_ENABLED=false): the engine does not preload the face models. Compose reads the
# shell's OP_MODEL_PRELOAD before .env, so the list scripts/lib/compose_files.sh derives is exported
# unless .env or the command line already sets one (the CLI and the installer do the same).
ifndef OP_MODEL_PRELOAD
OP_MODEL_PRELOAD := $(shell bash -c 'source scripts/lib/compose_files.sh && compose_model_preload .' 2>/dev/null)
endif
export OP_MODEL_PRELOAD

# The layout of this install: OP_LAYOUT of .env, else the one its footprint implies (tiny and small are home).
# This Makefile is the scale and checkout path: it lists the split services of docker-compose.yml, which a home
# install does not run (its app is one combined `api` container), so the targets that start, restart or address
# those services stop on home and name ./openprocessor, which follows the layout (scripts/lib/compose_files.sh).
# Both come from .env (or the shell); declared empty here so a make run without one reads them as unset.
OP_LAYOUT ?=
OP_FOOTPRINT ?=
OP_LAYOUT_EFFECTIVE = $(or $(OP_LAYOUT),$(if $(filter tiny small,$(OP_FOOTPRINT)),home,scale))

.PHONY: layout-guard
layout-guard:
	@if [ "$(OP_LAYOUT_EFFECTIVE)" = home ]; then \
		echo "This install runs the home layout (one combined api container): this target would start the split services of the scale layout."; \
		echo "Use ./openprocessor start|stop|restart|logs|reload, or ./openprocessor layout set scale."; \
		exit 1; \
	fi

# Port configurations (G-01/G-03: override via .env or `make API_PORT=...`)
API_PORT ?= 4603
# Curation project the curation make targets act on (every curation route is
# under /curation/projects/<project>/...).
PROJECT ?= default
PROMETHEUS_PORT ?= 4604
GRAFANA_PORT ?= 4605
LOKI_PORT ?= 4606
MLFLOW_PORT ?= 4609
DCGM_PORT ?= 4610
SEGMENTER_PORT ?= 4611
# Default target
.DEFAULT_GOAL := help

# ==================================================================================
# Help
# ==================================================================================

.PHONY: help
help: ## Show this help message
	@echo "==================================================================================="
	@echo "OpenProcessor - Visual AI Processing Engine"
	@echo "==================================================================================="
	@echo ""
	@echo "Available targets:"
	@echo ""
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-25s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "Quick Start:"
	@echo "  make up          # Start the core stack"
	@echo "  make status      # Check service status"
	@echo "  make bench-quick # Run quick benchmark"
	@echo "  make logs        # View all logs"
	@echo ""

# ==================================================================================
# Service Management
# ==================================================================================

.PHONY: ensure-host-bind-mount-dirs
ensure-host-bind-mount-dirs: ## Pre-create bind-mount source dirs as the invoking (host) user, before compose ever runs. Docker auto-creates a missing bind-mount source root-owned on first 'up', which then blocks any host-user write into it (e.g. 'make download-test-images') -- and, if a tracked placeholder file is ever shipped inside one of these, blocks 'git pull' too. Run before every 'up' target instead of shipping a tracked file inside them.
	@mkdir -p test_images data/source cache/huggingface cache/vllm library-backup
	@bash -c 'source scripts/lib/colors.sh && source scripts/lib/bind_dirs.sh && model_cache_move_weights . && model_cache_make_dirs .'
	@(umask 077; mkdir -p secrets/vlm)
	@bash -c 'source scripts/lib/secrets_control_plane.sh && ensure_control_plane_secrets . && ensure_engine_client_files . "$$OP_SECRETS_DIR"'
	@bash -c 'source scripts/lib/colors.sh && source scripts/lib/data_dir.sh && dc() { $(COMPOSE) "$$@"; } && data_dir_prepare . "$(or $(COMPOSE_PROJECT_NAME),$(notdir $(CURDIR)))" && storage_check_data_location .'
	@for d in test_images data/source cache/huggingface cache/vllm cache/pytorch_models library-backup secrets/vlm; do \
		owner="$$(stat -c '%U' "$$d" 2>/dev/null || echo unknown)"; \
		if [ "$$owner" != "$$(id -un)" ] && [ "$$(stat -c '%u' "$$d" 2>/dev/null)" = "0" ]; then \
			echo "WARNING: $$d is root-owned (likely from a Docker auto-create before this fix)."; \
			echo "  Recovery: sudo chown -R \$$(id -u):\$$(id -g) $$d"; \
		fi; \
	done

.PHONY: up
up: layout-guard ensure-host-bind-mount-dirs ## Start the core stack (frame engine + API + PostgreSQL) -- see 'make up-monitoring' for Prometheus/Grafana/Loki/dcgm
	@echo "Starting core services..."
	$(COMPOSE) up -d --remove-orphans
	@echo ""
	@echo "Services starting. Check status with: make status"
	@echo "API available at: http://localhost:$(API_PORT)"
	@echo "Monitoring (Prometheus/Grafana/Loki/dcgm) is opt-in: make up-monitoring"

.PHONY: up-monitoring
up-monitoring: layout-guard ensure-host-bind-mount-dirs ## Start the core stack PLUS monitoring (opt-in on a shared host -- alloy mounts docker.sock and tails every container, dcgm-exporter reserves all GPUs)
	@echo "Starting core + monitoring services..."
	$(COMPOSE) --profile monitoring up -d --remove-orphans
	@echo ""
	@echo "Services starting. Check status with: make status"
	@echo "API available at: http://localhost:$(API_PORT)"
	@echo "Grafana dashboard: http://localhost:$(GRAFANA_PORT) (admin/admin)"

.PHONY: dev-up
dev-up: layout-guard ensure-host-bind-mount-dirs ffmpeg-base ## Single canonical dev deployment: dev overlay + GPU arbiter overlay + curation/segmenter/vlm/training profiles
	$(DEV_COMPOSE) up -d --build --remove-orphans

.PHONY: dev-monitoring-up
dev-monitoring-up: layout-guard ensure-host-bind-mount-dirs ffmpeg-base ## 'make dev-up' PLUS the monitoring profile (Prometheus/Grafana/Loki/Alloy/DCGM); opt-in as in up-monitoring
	$(DEV_COMPOSE) --profile monitoring up -d --build --remove-orphans

.PHONY: dev-down
dev-down: ## Stop the dev deployment started by 'make dev-up' (keeps volumes)
	$(DEV_COMPOSE) down

.PHONY: dev-restart
dev-restart: layout-guard ## Restart the code-mounting containers (api + workers) after pulling/merging code; does not recreate or re-read .env
	$(DEV_COMPOSE) restart api-py curation-detection-worker curation-vlm-worker curation-auto-label-worker curation-assist-loop-worker # layout-ok: scale only, layout-guard refuses a home install

.PHONY: dev-ps
dev-ps: ## Show the dev deployment's containers
	$(DEV_COMPOSE) ps

.PHONY: down
down: ## Stop all services
	@echo "Stopping all services..."
	$(COMPOSE) down

.PHONY: restart
restart: layout-guard ## Restart all services
	@echo "Restarting all services..."
	$(COMPOSE) restart
	@echo "Services restarted. Check status with: make status"

.PHONY: reload-promoted
reload-promoted: require-api-key ## Re-load promoted models that dropped to UNAVAILABLE after an engine restart
	@$(API_CURL) -s -X POST "http://localhost:$(API_PORT)/curation/projects/$(PROJECT)/train/reload_promoted" | jq . 2>/dev/null || \
		echo "API not reachable on port $(API_PORT) (it also runs this once at its own startup and every ~15s on its reconcile tick)"

.PHONY: restart-api
restart-api: layout-guard ## Restart only API service
	@echo "Restarting API service..."
	$(COMPOSE) restart $(API_SERVICE)

.PHONY: ffmpeg-base
ffmpeg-base: ## Build the local ffmpeg image (no libfdk-aac) the main image takes ffmpeg from; once, about 2 h; skipped when present
	scripts/release/build_ffmpeg_base.sh

.PHONY: build
build: ffmpeg-base ## Build all containers
	@echo "Building containers..."
	OP_BUILD_SHA=$$(git rev-parse HEAD) $(COMPOSE) build

.PHONY: video-engine-image
video-engine-image: ## Build the video engine image from this checkout (never pulled or pushed: NVIDIA's DeepStream license)
	$(COMPOSE) --profile video build video-engine-0

.PHONY: rebuild
rebuild: ## Rebuild containers without cache
	@echo "Rebuilding containers (no cache)..."
	OP_BUILD_SHA=$$(git rev-parse HEAD) $(COMPOSE) build --no-cache

# ==================================================================================
# Logs and Monitoring
# ==================================================================================

.PHONY: logs
logs: ## Follow logs from all services
	$(COMPOSE) logs -f

.PHONY: logs-api
logs-api: layout-guard ## Follow the API logs (the Rust front and the Python API)
	$(COMPOSE) logs -f api $(API_SERVICE)

.PHONY: status
status: ## Check health of all services
	@bash $(SCRIPTS_DIR)/openprocessor.sh status

.PHONY: health
health: status ## Alias for status

.PHONY: ps
ps: ## Show running containers
	$(COMPOSE) ps

# ==================================================================================
# Testing
# ==================================================================================

.PHONY: download-test-images
download-test-images: ## Download the two public COCO val2017 sample images into test_images/coco/
	@mkdir -p test_images
	@$(PYTHON) scripts/datasets/fetch_test_images.py

.PHONY: require-api-key
require-api-key:
	@test -n "$$OP_API_KEY" || { echo "set OP_API_KEY to your API key (Cropwright, Account, API keys): every route but the probes needs one"; exit 1; }

.PHONY: test-detect
test-detect: require-api-key ## Test object detection endpoint
	$(API_CURL) -X POST http://localhost:$(API_PORT)/detect -F "image=@test_images/coco/000000001584.jpg" | jq

.PHONY: test-faces-quick
test-faces-quick: require-api-key ## Quick face recognition test (single image)
	$(API_CURL) -X POST http://localhost:$(API_PORT)/faces/recognize -F "image=@test_images/coco/000000011051.jpg" | jq

.PHONY: test-embed
test-embed: require-api-key ## Test embedding endpoints
	$(API_CURL) -X POST http://localhost:$(API_PORT)/embed/image -F "image=@test_images/coco/000000001584.jpg" | jq

.PHONY: test-ocr
test-ocr: require-api-key ## Test OCR endpoint
	$(API_CURL) -X POST http://localhost:$(API_PORT)/ocr/predict -F "image=@test_images/ocr-synthetic/caution_sign.jpg" | jq

.PHONY: test-analyze
test-analyze: require-api-key ## Test combined analysis
	$(API_CURL) -X POST http://localhost:$(API_PORT)/analyze -F "image=@test_images/coco/000000011051.jpg" | jq

.PHONY: test-search
test-search: require-api-key ## Test image search
	$(API_CURL) -X POST http://localhost:$(API_PORT)/search/image -F "image=@test_images/coco/000000001584.jpg" | jq

.PHONY: test-ingest
test-ingest: require-api-key ## Test image ingestion
	$(API_CURL) -X POST http://localhost:$(API_PORT)/ingest -F "image=@test_images/coco/000000001584.jpg" | jq

.PHONY: test-verify
test-verify: require-api-key ## Test face verification (1:1 comparison)
	$(API_CURL) -X POST http://localhost:$(API_PORT)/faces/verify -F "image1=@test_images/coco/000000011051.jpg" -F "image2=@test_images/coco/000000011051.jpg" | jq

.PHONY: test-embed-text
test-embed-text: require-api-key ## Test text embedding
	$(API_CURL) -X POST http://localhost:$(API_PORT)/embed/text -H "Content-Type: application/json" -d '{"text": "a red double-decker bus"}' | jq

.PHONY: test-embed-boxes
test-embed-boxes: require-api-key ## Test bounding box crop embeddings
	$(API_CURL) -X POST http://localhost:$(API_PORT)/embed/boxes -F "image=@test_images/coco/000000011051.jpg" -F 'boxes=[[0.09,0.27,0.87,0.98],[0.57,0.05,0.89,0.98]]' | jq '{num_boxes: .num_boxes, status: .status, embedding_dims: (.boxes[0].embedding | length), total_time_ms: .total_time_ms}'

.PHONY: test-analyze-full
test-analyze-full: require-api-key ## Test combined analysis with all embeddings
	$(API_CURL) -X POST "http://localhost:$(API_PORT)/analyze" -F 'plan={"branches":["detect","embed_frame","embed_crops","faces","face_embed","ocr"]}' -F "image=@test_images/coco/000000011051.jpg" | jq '{status, image, num_detections, num_faces, global_embedding_dims: (.global_embedding | length), embedding_norm, detection_embeddings: [.detections[] | {class_name, confidence, embedding_dims: (.embedding | length)}], face_embeddings: [.faces[] | {score, embedding_dims: (.embedding | length)}], ocr_texts: .ocr.num_texts, total_time_ms}'

.PHONY: test-all
test-all: require-api-key ## Run all endpoint tests
	@echo "Testing all endpoints..."
	$(MAKE) test-detect
	$(MAKE) test-faces
	$(MAKE) test-verify
	$(MAKE) test-embed
	$(MAKE) test-embed-text
	$(MAKE) test-ocr
	$(MAKE) test-analyze
	$(MAKE) test-ingest
	$(MAKE) test-search

.PHONY: test-api-health
test-api-health: ## Test API health
	@echo "Testing API health (port $(API_PORT))..."
	@curl -sf http://localhost:$(API_PORT)/ready && echo " OK" || echo " FAILED"

TEST_WORKERS ?= 16
TEST_FILES ?=
TIERS_ARGS ?=

.PHONY: test
test: ## Run the Docker-free pytest suite: TEST_WORKERS workers (default 16), --dist worksteal (CONTRIBUTING.md, "Parallel runs"); one thread per numeric library per worker; the -m expression is tier py-offline's (scripts/test/tiers.toml)
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(V)/python -m pytest tests/ -q -n $(TEST_WORKERS) --dist worksteal -m "$$($(V)/python scripts/test/tiers.py marker py-offline)"

.PHONY: test-files
test-files: ## The offline suite's tests in the files TEST_FILES lists, one per line (what `make test-changed` runs)
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(V)/python -m pytest tests/ -q --no-cov -n $(TEST_WORKERS) --dist worksteal "--db-files=$(TEST_FILES)" -m "$$($(V)/python scripts/test/tiers.py marker py-offline)"

.PHONY: postgres-image
postgres-image: ## Build the product's PostgreSQL image (docker/postgres) under the tag the db tier and the Rust tests start
	$(V)/python -c "import sys; sys.path.insert(0, 'tests'); from fixtures.postgres import ensure_postgres_image; print(ensure_postgres_image())"

DB_WORKERS ?= 12
SEED_COMPOSE = docker compose -p op-test-seed -f docker/test/compose.seed.yml
# The main checkout's cache folder, shared by every worktree (git-common-dir is the main checkout's .git).
SEED_DATA_DIR := $(abspath $(shell git rev-parse --git-common-dir)/../.claude/cache/test-seed-pg)
SEED_SERVER_CONTAINER := op-test-seed-seed-pg-1

.PHONY: test-db
test-db: postgres-image ## Run the db tier (needs Docker for the test PostgreSQL, no GPU): tiers py-db and py-db-events side by side; uses the seed server when it is up (scripts/test/db_tier.sh)
	OP_TEST_POSTGRES_IMAGE_BUILT=1 scripts/test/db_tier.sh --workers $(DB_WORKERS)

DB_BASE ?= int/v080
GATE_ARGS ?=
DB_AFFECTED := .claude/tmp/db-files.txt

.PHONY: test-db-affected
test-db-affected: postgres-image ## Run the db test files a change since DB_BASE (default int/v080) can affect: what a lane runs before it reports done (scripts/test/affected_db_tests.py says how they are chosen)
	@mkdir -p $(dir $(DB_AFFECTED))
	@$(V)/python scripts/test/affected_db_tests.py --base $(DB_BASE) > $(DB_AFFECTED)
	@if [ ! -s $(DB_AFFECTED) ]; then echo "no db test can be affected"; \
	elif [ "$$(cat $(DB_AFFECTED))" = tests/ ]; then OP_TEST_POSTGRES_IMAGE_BUILT=1 scripts/test/db_tier.sh --workers $(DB_WORKERS); \
	else OP_TEST_POSTGRES_IMAGE_BUILT=1 scripts/test/db_tier.sh --workers $(DB_WORKERS) --files $(DB_AFFECTED); fi

.PHONY: test-seed-server
test-seed-server: postgres-image ## Start the persistent seed server (docker/test/compose.seed.yml, project op-test-seed, port 4620); a data folder whose server stopped without finishing its shutdown is cleared first; then prunes by age (by cap too when no run is live)
	mkdir -p $(SEED_DATA_DIR)
	@if [ "$$(docker inspect --format '{{.State.Running}}' $(SEED_SERVER_CONTAINER) 2>/dev/null)" != true ]; then \
	  PYTHONPATH=tests $(V)/python -m fixtures.seed_server forget-unclean $(SEED_DATA_DIR); \
	fi
	OP_TEST_SEED_DATA_DIR=$(SEED_DATA_DIR) OP_TEST_SEED_UID=$$(id -u) OP_TEST_SEED_GID=$$(id -g) \
	  $(SEED_COMPOSE) up -d --wait --wait-timeout 180 seed-pg
	PYTHONPATH=tests $(V)/python -m fixtures.seed_server prune --on-start
	PYTHONPATH=tests $(V)/python -m fixtures.seed_server status

.PHONY: test-seed-prune
test-seed-prune: ## Clean the seed server between rounds: drop the seeds past the age limit (over the cap also the older base), sweep orphans, checkpoint so the WAL is recycled; SQL only
	PYTHONPATH=tests $(V)/python -m fixtures.seed_server prune

.PHONY: test-seed-warm
test-seed-warm: test-seed-server ## Build every seed of the db tier on the seed server and run no test
	OP_TEST_SEED_SERVER_URL="$$(PYTHONPATH=tests $(V)/python -m fixtures.seed_server url)" \
	  OP_TEST_POSTGRES_IMAGE_BUILT=1 $(V)/python -m pytest tests/ -q -n $(DB_WORKERS) -m db --no-cov --seed-warm

.PHONY: contracts
contracts: ## Regenerate the committed API contracts under contracts/
	$(PYTHON) scripts/codegen/generate_contracts.py

.PHONY: contracts-check
contracts-check: ## Fail if any committed API contract under contracts/ is stale
	$(PYTHON) scripts/codegen/generate_contracts.py --check

.PHONY: gate
gate: ## Check the merged tree: the offline suite, the db tier, Rust, the frontend, the contracts and the hooks side by side (scripts/test/gate.sh --help; GATE_ARGS="--cores 24")
	scripts/test/gate.sh $(GATE_ARGS)

.PHONY: tiers-affected
tiers-affected: ## Print which tiers of the round the change since DB_BASE can affect, and why; runs nothing (TIERS_ARGS="--times <status.tsv>" adds minutes)
	@$(V)/python scripts/test/tier_reuse.py affected --base $(DB_BASE) $(TIERS_ARGS)

.PHONY: test-changed
test-changed: tiers-affected ## The fast loop of a committed change: the gate's tracks, each narrowed to what the change since DB_BASE can affect (GATE_ARGS="--cores 24"); the merged tree still gets `make gate`
	scripts/test/gate.sh --changed --base $(DB_BASE) $(GATE_ARGS)

# ==================================================================================
# Release (local, not CI -- see installer plan §11.1 item 2)
# ==================================================================================

.PHONY: release-preflight
release-preflight: ## Release checklist step 1: clean tree, version, changelogs, pre-commit, contracts, docs, Trivy fs (slow)
	scripts/release/preflight.sh

.PHONY: release-dry-run
release-dry-run: ## Build + Trivy-scan every published image; push nothing
	scripts/release/build_and_publish.sh --dry-run

.PHONY: release-verify
release-verify: ## Build the release assets to a temp dir and dry-run the installer on them (publishes nothing)
	scripts/release/verify_release_assets.sh

.PHONY: acceptance
acceptance: ## Scripted end-to-end acceptance run against an isolated stack (ACC_ARGS="--base-url ... --project-name ..."; see scripts/release/acceptance_run.sh --help)
	scripts/release/acceptance_run.sh $(ACC_ARGS)

# The round folder's record of what was built. build_and_publish.sh refuses an empty one.
RECORD ?=

.PHONY: release
release: ## Scan + push the tested images of RECORD=<round folder>/built-images.tsv; writes images.lock
	scripts/release/build_and_publish.sh --push --record "$(RECORD)"

.PHONY: release-promote
release-promote: ## Point :latest at the released images of images.lock (after post_release_verify.sh passes)
	scripts/release/build_and_publish.sh --promote

# ==================================================================================
# Benchmarking
# ==================================================================================

# Benchmark configuration
BENCH_DURATION := 30s
BENCH_CLIENTS := 32
BENCH_REQUESTS := 1000
TEST_IMAGE := test_images/coco/000000001584.jpg

.PHONY: bench-detect
bench-detect: require-api-key ## Benchmark detection endpoint with wrk
	@echo "Benchmarking /detect ($(BENCH_DURATION), $(BENCH_CLIENTS) clients)..."
	@which wrk > /dev/null 2>&1 || (echo "Install wrk: apt install wrk"; exit 1)
	wrk -t4 -c$(BENCH_CLIENTS) -d$(BENCH_DURATION) -s scripts/bench/wrk/detect.lua http://localhost:$(API_PORT)/detect

.PHONY: bench-faces
bench-faces: require-api-key ## Benchmark face recognition with ab
	@echo "Benchmarking /faces/recognize ($(BENCH_REQUESTS) requests, $(BENCH_CLIENTS) concurrent)..."
	@which ab > /dev/null 2>&1 || (echo "Install ab: apt install apache2-utils"; exit 1)
	ab -n $(BENCH_REQUESTS) -c $(BENCH_CLIENTS) -p $(TEST_IMAGE) -T "image/jpeg" \
		-H "Authorization: Bearer $$OP_API_KEY" \
		http://localhost:$(API_PORT)/faces/recognize

.PHONY: bench-embed
bench-embed: require-api-key ## Benchmark image embedding with ab
	@echo "Benchmarking /embed/image ($(BENCH_REQUESTS) requests, $(BENCH_CLIENTS) concurrent)..."
	ab -n $(BENCH_REQUESTS) -c $(BENCH_CLIENTS) -p $(TEST_IMAGE) -T "image/jpeg" \
		-H "Authorization: Bearer $$OP_API_KEY" \
		http://localhost:$(API_PORT)/embed/image

.PHONY: bench-ingest
bench-ingest: require-api-key ## Benchmark image ingestion with ab
	@echo "Benchmarking /ingest ($(BENCH_REQUESTS) requests, $(BENCH_CLIENTS) concurrent)..."
	ab -n $(BENCH_REQUESTS) -c $(BENCH_CLIENTS) -p $(TEST_IMAGE) -T "image/jpeg" \
		-H "Authorization: Bearer $$OP_API_KEY" \
		http://localhost:$(API_PORT)/ingest

.PHONY: bench-search
bench-search: require-api-key ## Benchmark image search with ab
	@echo "Benchmarking /search/image ($(BENCH_REQUESTS) requests, $(BENCH_CLIENTS) concurrent)..."
	ab -n $(BENCH_REQUESTS) -c $(BENCH_CLIENTS) -p $(TEST_IMAGE) -T "image/jpeg" \
		-H "Authorization: Bearer $$OP_API_KEY" \
		http://localhost:$(API_PORT)/search/image

.PHONY: bench-quick
bench-quick: require-api-key ## Quick benchmark of all endpoints (1000 requests each)
	@echo "==================================================================================="
	@echo "Quick Benchmark - All Endpoints"
	@echo "==================================================================================="
	@echo ""
	@echo "--- /detect ---"
	@$(API_CURL) -s -w "Time: %{time_total}s\n" -o /dev/null -X POST http://localhost:$(API_PORT)/detect -F "image=@$(TEST_IMAGE)"
	@echo ""
	@echo "--- /faces/recognize ---"
	@$(API_CURL) -s -w "Time: %{time_total}s\n" -o /dev/null -X POST http://localhost:$(API_PORT)/faces/recognize -F "image=@$(TEST_IMAGE)"
	@echo ""
	@echo "--- /embed/image ---"
	@$(API_CURL) -s -w "Time: %{time_total}s\n" -o /dev/null -X POST http://localhost:$(API_PORT)/embed/image -F "image=@$(TEST_IMAGE)"
	@echo ""
	@echo "--- /ocr/predict ---"
	@$(API_CURL) -s -w "Time: %{time_total}s\n" -o /dev/null -X POST http://localhost:$(API_PORT)/ocr/predict -F "image=@$(TEST_IMAGE)"
	@echo ""
	@echo "Quick benchmark complete."

# ==================================================================================
# Model Management
# ==================================================================================

.PHONY: models-list
models-list: require-api-key ## List the models the engine serves
	$(API_CURL) -s http://localhost:$(API_PORT)/models | jq

.PHONY: models-status
models-status: ## Check model health
	curl -s http://localhost:$(API_PORT)/ready | jq

# ==================================================================================
# Development and Testing
# ==================================================================================

.PHONY: shell-api
shell-api: layout-guard ## Open shell in API container
	$(COMPOSE) exec $(API_SERVICE) /bin/bash

.PHONY: profile-api
profile-api: layout-guard ## Profile API with py-spy (DURATION=30, OUTPUT=profile.svg)
	@echo "======================================"
	@echo "FastAPI Performance Profiling"
	@echo "======================================"
	@DURATION=$${DURATION:-30}; OUTPUT=$${OUTPUT:-profile.svg}; \
	echo "Duration: $${DURATION} seconds"; \
	echo "Output: $${OUTPUT}"; \
	CONTAINER_PID=$$($(COMPOSE) exec $(API_SERVICE) pgrep -f "uvicorn src.main:app" | head -1 | tr -d '[:space:]'); \
	if [ -z "$$CONTAINER_PID" ]; then \
		echo "ERROR: Could not find uvicorn process"; \
		exit 1; \
	fi; \
	echo "Found process: PID $$CONTAINER_PID"; \
	FORMAT="flamegraph"; \
	case "$$OUTPUT" in *.speedscope) FORMAT="speedscope";; esac; \
	echo "Generating $$FORMAT visualization..."; \
	$(COMPOSE) exec $(API_SERVICE) py-spy record --pid $$CONTAINER_PID --duration $$DURATION --rate 100 --format $$FORMAT --output /tmp/$$OUTPUT --subprocesses; \
	docker cp $$(docker compose ps -q $(API_SERVICE)):/tmp/$$OUTPUT ./$$OUTPUT; \
	echo "Profile saved to: $$OUTPUT"

.PHONY: resize-images
resize-images: ## Resize images for testing (SOURCE_DIR, OUTPUT_DIR, SIZE)
	@echo "Resizing images..."
	@$(PYTHON) scripts/resize_images.py $${SOURCE_DIR:-test_images} \
		--output $${OUTPUT_DIR:-test_images_resized} \
		--size $${SIZE:-640}

.PHONY: test-create-images
test-create-images: ## Generate test images in various sizes (SOURCE required)
	@echo "Creating test images..."
	@if [ -z "$(SOURCE)" ]; then \
		echo "Error: SOURCE parameter required"; \
		echo "Example: make test-create-images SOURCE=/path/to/image.jpg"; \
		exit 1; \
	fi
	python tests/create_test_images.py --source "$(SOURCE)"

# ==================================================================================
# Model Management API (Dynamic Upload & Export)
# ==================================================================================

.PHONY: api-upload-model
api-upload-model: require-api-key ## Upload a model via API (usage: make api-upload-model MODEL=/path/to/model.pt [NAME=custom_name])
	@if [ -z "$(MODEL)" ]; then \
		echo "Error: MODEL parameter required"; \
		echo "Usage: make api-upload-model MODEL=/path/to/model.pt [NAME=custom_name]"; \
		echo ""; \
		echo "Examples:"; \
		echo "  make api-upload-model MODEL=./my_model.pt"; \
		echo "  make api-upload-model MODEL=./my_model.pt NAME=vehicle_detector"; \
		exit 1; \
	fi
	@NAME_ARG=""; \
	if [ -n "$(NAME)" ]; then NAME_ARG="-F served_name=$(NAME)"; fi; \
	echo "Uploading model $(MODEL) via API..."; \
	$(API_CURL) -s -X POST http://localhost:$(API_PORT)/models/upload \
		-F "file=@$(MODEL)" \
		$$NAME_ARG | jq '.'

.PHONY: api-export-status
api-export-status: require-api-key ## Check export task status (usage: make api-export-status ID=task_id)
	@if [ -z "$(ID)" ]; then \
		echo "Error: ID parameter required"; \
		echo "Usage: make api-export-status ID=task_id"; \
		exit 1; \
	fi
	@$(API_CURL) -s http://localhost:$(API_PORT)/models/export/$(ID) | jq '.'

.PHONY: api-exports
api-exports: require-api-key ## List all export tasks
	@echo "Export tasks:"
	@$(API_CURL) -s http://localhost:$(API_PORT)/models/exports | jq '.'

.PHONY: api-models
api-models: require-api-key ## List all models in the model repository
	@echo "Models in the model repository:"
	@$(API_CURL) -s http://localhost:$(API_PORT)/models/ | jq '.'

.PHONY: api-load-model
api-load-model: require-api-key ## Load a model into the engine (usage: make api-load-model NAME=model_name)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME parameter required"; \
		echo "Usage: make api-load-model NAME=model_name"; \
		exit 1; \
	fi
	@echo "Loading model $(NAME) into the engine..."
	@$(API_CURL) -s -X POST http://localhost:$(API_PORT)/models/$(NAME)/load | jq '.'

.PHONY: api-unload-model
api-unload-model: require-api-key ## Unload a model from the engine (usage: make api-unload-model NAME=model_name)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME parameter required"; \
		echo "Usage: make api-unload-model NAME=model_name"; \
		exit 1; \
	fi
	@echo "Unloading model $(NAME) from the engine..."
	@$(API_CURL) -s -X POST http://localhost:$(API_PORT)/models/$(NAME)/unload | jq '.'

.PHONY: api-delete-model
api-delete-model: require-api-key ## Delete a model from repository (usage: make api-delete-model NAME=model_name)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME parameter required"; \
		echo "Usage: make api-delete-model NAME=model_name"; \
		exit 1; \
	fi
	@echo "Deleting model $(NAME)..."
	@$(API_CURL) -s -X DELETE http://localhost:$(API_PORT)/models/$(NAME) | jq '.'

.PHONY: api-health
api-health: ## Check if API is healthy and ready
	@echo "Checking API health..."
	@curl -sf http://localhost:$(API_PORT)/ready > /dev/null && echo "API is healthy" || (echo "API not ready"; exit 1)

.PHONY: api-wait-ready
api-wait-ready: ## Wait for API to be ready (up to 60 seconds)
	@echo "Waiting for API to be ready..."
	@for i in $$(seq 1 12); do \
		if curl -sf http://localhost:$(API_PORT)/ready > /dev/null 2>&1; then \
			echo "API is ready!"; \
			exit 0; \
		fi; \
		echo "  Attempt $$i/12 - waiting 5 seconds..."; \
		sleep 5; \
	done; \
	echo "ERROR: API not ready after 60 seconds"; \
	exit 1

.PHONY: api-test-quick
api-test-quick: require-api-key ## Quick API test (no export, just endpoint verification)
	@echo "==================================================================================="
	@echo "Model Management API - Quick Endpoint Test"
	@echo "==================================================================================="
	@echo ""
	@echo "--- Testing GET /models/ ---"
	@$(API_CURL) -s http://localhost:$(API_PORT)/models/ | jq '.frame_engine_status, .total'
	@echo ""
	@echo "--- Testing GET /models/exports ---"
	@$(API_CURL) -s http://localhost:$(API_PORT)/models/exports | jq 'length'
	@echo ""
	@echo "--- Testing API Health ---"
	@curl -sf http://localhost:$(API_PORT)/ready | jq '.status'
	@echo ""
	@echo "All quick tests passed!"

# ==================================================================================
# Model Export (CLI-based)
# ==================================================================================

.PHONY: download-models
download-models: ## Download every default model's pinned publisher file into the model cache, cache/pytorch_models (or OP_MODEL_CACHE_DIR; no conversion; `models install` converts)
	@echo "Downloading the publishers' files into the model cache, cache/pytorch_models (inside the model-export image)..."
	$(EXPORT_RUN) python /app/export/install_weights.py --sources-only --all

# The video engine's detectors (export/video_models.py): FP32 ONNX that nvinfer builds as FP16, and
# the INT8 Q/DQ graphs, calibrated on public photos listed in a file under VIDEO_CALIBRATION_DIR.
VIDEO_CALIBRATION_DIR ?=
VIDEO_CALIBRATION_LIST ?= manifests/coco2k.txt
.PHONY: export-video-models
export-video-models: ## Export the video engine's detectors (YOLO26 small, SCRFD 10G; FP32 + INT8 Q/DQ ONNX and manifest.json) into the model cache, cache/pytorch_models/video/ (usage: make export-video-models VIDEO_CALIBRATION_DIR=/path/to/public/photos)
	@if [ -z "$(VIDEO_CALIBRATION_DIR)" ]; then \
		echo "Usage: make export-video-models VIDEO_CALIBRATION_DIR=/path/to/public/photos [VIDEO_CALIBRATION_LIST=manifests/coco2k.txt]"; \
		echo "  the list file holds one photo path per line, relative to VIDEO_CALIBRATION_DIR"; \
		exit 1; \
	fi
	$(COMPOSE) run --rm --no-deps -T -v "$(abspath $(VIDEO_CALIBRATION_DIR)):/calibration:ro" model-export \
		python /app/export/video_models.py --models yolo26_small,scrfd_10g --precision fp16,int8 \
		--calibration-root /calibration --calibration-list "/calibration/$(VIDEO_CALIBRATION_LIST)"

# PE-Core-L14-336 (curation embeddings). Walkthrough: export/README.md "PE-Core Encoders".
.PHONY: pe-download
pe-download: ## PE-Core: download + SHA-256 verify the pinned checkpoint into the HF cache
	$(EXPORT_RUN) python /app/export/download_pe_weights.py

.PHONY: pe-text-status
pe-text-status: require-api-key ## PE-Core: which text backend the API is using (GET /health/pe_text; needs OP_API_KEY, an administrator's key with the admin scope)
	@$(API_CURL) -s http://localhost:$(API_PORT)/health/pe_text | jq . 2>/dev/null || \
		echo "API not reachable on port $(API_PORT)"

# ==================================================================================
# Face Detection & Recognition
# ==================================================================================

.PHONY: download-face-test-data
download-face-test-data: ## Download LFW and WIDER Face test datasets
	@echo "Downloading face test datasets..."
	@bash $(SCRIPTS_DIR)/setup_face_test_data.sh --all
	@echo ""
	@echo "Datasets downloaded to test_images/faces/"

# ==================================================================================
# SCRFD (Face Detection with 5-point Landmarks)
# ==================================================================================

# ==================================================================================
# Integration Tests (uses tests/test_endpoints.sh)
# ==================================================================================

.PHONY: test-faces
test-faces: require-api-key ## Test face detection + recognition (SCRFD + ArcFace)
	@./tests/test_endpoints.sh faces

.PHONY: test-endpoints
test-endpoints: require-api-key download-test-images ## Run ALL endpoint integration tests
	@./tests/test_endpoints.sh all

.PHONY: test-models
test-models: require-api-key ## Verify all models are loaded
	@./tests/test_endpoints.sh models

# ==================================================================================
# OCR (PP-OCRv6)
# ==================================================================================

# ==================================================================================
# Monitoring and Metrics
# ==================================================================================

.PHONY: open-grafana
open-grafana: ## Open Grafana dashboard in browser
	@echo "Opening Grafana dashboard..."
	@echo "URL: http://localhost:$(GRAFANA_PORT)"
	@echo "Login: admin/admin"
	@xdg-open http://localhost:$(GRAFANA_PORT) 2>/dev/null || open http://localhost:$(GRAFANA_PORT) 2>/dev/null || echo "Please open http://localhost:$(GRAFANA_PORT) in your browser"

.PHONY: open-prometheus
open-prometheus: ## Open Prometheus UI in browser
	@echo "Opening Prometheus..."
	@xdg-open http://localhost:$(PROMETHEUS_PORT) 2>/dev/null || open http://localhost:$(PROMETHEUS_PORT) 2>/dev/null || echo "Please open http://localhost:$(PROMETHEUS_PORT) in your browser"

.PHONY: gpu
gpu: ## Show GPU status
	@nvidia-smi

.PHONY: gpu-watch
gpu-watch: ## Watch GPU status (updates every second)
	@watch -n 1 nvidia-smi

# ==================================================================================
# Health & Status Checks
# ==================================================================================

.PHONY: check-all
check-all: ## Full system health check (API + frame engine)
	@echo "==================================================================================="
	@echo "System Health Check"
	@echo "==================================================================================="
	@echo ""
	@echo "--- API Service ---"
	@curl -sf http://localhost:$(API_PORT)/ready > /dev/null && echo "API is healthy" || echo "API not responding"
	@echo ""
	@echo "--- Frame engine ---"
	@$(COMPOSE) exec -T frame-engine op-frame-engine health > /dev/null 2>&1 && echo "Engine is ready" || echo "Engine not ready"
	@echo ""
	@echo "--- GPU Status ---"
	@nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "Cannot query GPU"
	@echo ""
	@echo "==================================================================================="

# ==================================================================================
# Security Scanning
# ==================================================================================

.PHONY: scan
scan: ## Scan the Docker image for vulnerabilities (trivy/grype/dockle; FAIL_ON_CRITICAL=true)
	bash $(SCRIPTS_DIR)/security-scan.sh all

.PHONY: scan-api
scan-api: ## Scan only the API image
	bash $(SCRIPTS_DIR)/security-scan.sh api

# ==================================================================================
# Cleanup
# ==================================================================================

.PHONY: clean
clean: ## Stop services and remove containers
	@echo "Stopping and removing containers..."
	$(COMPOSE) down

.PHONY: clean-all
clean-all: ## Stop services, remove containers and volumes (WARNING: deletes all data)
	@echo "WARNING: This will remove all containers, volumes, and data!"
	@echo "Press Ctrl+C to cancel, or Enter to continue..."
	@read
	$(COMPOSE) down -v

.PHONY: clean-logs
clean-logs: ## Clear Docker logs
	@echo "Clearing Docker logs..."
	$(COMPOSE) down
	@docker system prune -f

# ==================================================================================
# Documentation
# ==================================================================================

.PHONY: info
info: ## Show service URLs and ports
	@echo "==================================================================================="
	@echo "OpenProcessor - Visual AI Processing Engine"
	@echo "==================================================================================="
	@echo ""
	@echo "Quick Start:"
	@echo "  make up                    Start the core stack"
	@echo "  make status                Check service health"
	@echo "  make test-all              Test all endpoints"
	@echo ""
	@echo "Services:"
	@echo "  API:                       http://localhost:$(API_PORT)"
	@echo ""
	@echo "Monitoring:"
	@echo "  Grafana:                   http://localhost:$(GRAFANA_PORT) (admin/admin)"
	@echo "  Prometheus:                http://localhost:$(PROMETHEUS_PORT)"
	@echo ""
	@echo "API Endpoints (port $(API_PORT)):"
	@echo "  Detection:                 POST /detect"
	@echo "  Face Recognition:          POST /faces/recognize"
	@echo "  Image Embedding:           POST /embed/image"
	@echo "  Text Embedding:            POST /embed/text"
	@echo "  OCR:                       POST /ocr/predict"
	@echo "  Image Search:              POST /search/image"
	@echo "  Text Search:               POST /search/text"
	@echo "  Ingest:                    POST /ingest"
	@echo "  Analyze:                   POST /analyze"
	@echo ""

.PHONY: docs-build
docs-build: ## Build docs-site (npm ci + docusaurus build; broken links and anchors fail the build)
	cd docs-site && npm ci && npm run build

DOCS_PROJECT ?= coco-bench-2k
DOCS_PUBLIC_PROJECTS ?= $(DOCS_PROJECT)

.PHONY: docs-screenshots
docs-screenshots: ## Capture the Cropwright docs screenshots (OP_CROPWRIGHT_URL=... required; public sample project only)
	@test -n "$(OP_CROPWRIGHT_URL)" || { echo "Set OP_CROPWRIGHT_URL to a Cropwright instance that holds only public sample data."; exit 2; }
	cd frontend && e2e/.venv/bin/python scripts/capture_docs_screenshots.py --base-url $(OP_CROPWRIGHT_URL) --project $(DOCS_PROJECT) --public-projects $(DOCS_PUBLIC_PROJECTS)

.PHONY: docs
docs: info ## Alias for info

# ==================================================================================
# Curation subsystem — EXPERIMENTAL, opt-in compose profile
# ==================================================================================
# The curation worker services (curation-detection-worker, curation-vlm-worker,
# curation-auto-label-worker, curation-assist-loop-worker,) all carry
# `profiles: [curation]` in docker-compose.yml, so `make up`/`make down`
# never touch them. Use the targets below instead.

.PHONY: curation-up
curation-up: layout-guard ## Start the curation workers (all, or SERVICES="curation-vlm-worker ...")
	$(if $(filter-out $(CURATION_SERVICES),$(SERVICES)),$(error Not a curation service: $(filter-out $(CURATION_SERVICES),$(SERVICES)). Choose from: $(CURATION_SERVICES)))
	@echo "Starting curation subsystem (profile: curation)..."
	$(COMPOSE) --profile curation up -d $(SERVICES)
	@echo ""
	@echo "Curation services starting. Check status with: make curation-status"

.PHONY: curation-down
curation-down: layout-guard ## Stop the curation worker services
	@echo "Stopping curation subsystem (profile: curation)..."
	$(COMPOSE) --profile curation down

.PHONY: curation-logs
curation-logs: layout-guard ## Follow logs from the curation worker services
	$(COMPOSE) --profile curation logs -f \
		curation-detection-worker curation-vlm-worker \
		curation-auto-label-worker curation-assist-loop-worker # layout-ok: scale only, layout-guard refuses a home install

.PHONY: curation-status
curation-status: layout-guard ## Show running curation worker containers
	$(COMPOSE) --profile curation ps \
		curation-detection-worker curation-vlm-worker \
		curation-auto-label-worker curation-assist-loop-worker curation-evaluator # layout-ok: scale only, layout-guard refuses a home install

.PHONY: sample-coco
sample-coco: ## Fetch the public COCO sample set (800 images, 10 classes + upload/post_promote side sets)
	$(PYTHON) scripts/datasets/fetch_coco_subset.py --out data/samples/coco_va \
		--per-class 80 --side-sets upload=12,post_promote=24 \
		--manifest scripts/datasets/manifests/coco_va_800.json

.PHONY: sample-coco-readme
sample-coco-readme: ## Fetch the small public COCO sample set for the README quick start (200 images)
	$(PYTHON) scripts/datasets/fetch_coco_subset.py --out data/samples/coco_va_readme \
		--n 200 --manifest scripts/datasets/manifests/coco_va_200.json

.PHONY: sample-coco-cars
sample-coco-cars: ## Fetch the public COCO car subset for the wheel example (60 images; CC BY 2.0 images, CC BY 4.0 annotations)
	$(PYTHON) scripts/datasets/fetch_coco_subset.py --out data/samples/coco_car \
		--classes car --per-class 60 --licenses by --seed 20260925 \
		--manifest scripts/datasets/manifests/coco_car_60.json

.PHONY: sample-coco-cars-train
sample-coco-cars-train: ## Fetch the two pinned COCO car sets of the wheel example (200 train + 50 held-out photos, CC BY 2.0 images)
	$(PYTHON) scripts/examples/wheel_example_live.py --fetch-only --container-dir unused \
		--data-dir data/samples/coco_car_wheel

.PHONY: sample-coco-import
sample-coco-import: ## Fetch the public COCO import fixture (88 val2017 images, CC BY) and build the 4 dataset layouts
	$(PYTHON) scripts/datasets/fetch_coco_subset.py --out data/samples/coco_import \
		--classes car,truck,bus --per-class 28 --negatives 12 --val-only \
		--licenses by --seed 20260925 \
		--manifest scripts/datasets/manifests/coco_import_88.json
	$(PYTHON) scripts/datasets/build_import_fixture.py \
		--src data/samples/coco_import --out data/samples/import_fixture

.PHONY: sample-plates
sample-plates: ## Fetch the public Open Images V7 "Vehicle registration plate" sample set (300 images)
	$(PYTHON) scripts/datasets/fetch_openimages_plates.py --out data/samples/oi_plates \
		--n 300 --manifest scripts/datasets/manifests/oi_plates_300.json

.PHONY: sample-clean
sample-clean: ## Remove fetched public sample datasets (data/samples/, gitignored)
	rm -rf data/samples

.PHONY: curation-seed
curation-seed: sample-coco ## Seed a demo curation dataset from the public COCO sample (alias for sample-coco)
	@echo "curation-seed: fetched the public COCO sample into data/samples/coco_va."
	@echo "Next: follow the curation walkthrough in the docs-site quick start"
	@echo "(docs-site/docs/getting-started/quick-start.mdx): seed the classes from the"
	@echo "detector's labels, set OP_INGEST_PRIMARY_DETECTOR_MODEL, then ingest with"
	@echo "scripts/curation/bulk_ingest.py --folder data/samples/coco_va/images"
	@echo "(or the container-mounted equivalent path)."

# ==================================================================================
# Phony targets (targets that don't create files)
# ==================================================================================

.PHONY: help up down restart restart-api build rebuild \
        logs logs-api status health ps \
        test-detect test-faces test-verify test-embed test-embed-text test-embed-boxes test-ocr test-analyze test-analyze-full test-search test-ingest test-all \
        test-api-health test \
        bench-quick bench-detect bench-faces bench-embed bench-ingest bench-search \
        models-list models-status \
        shell-api profile-api resize-images test-create-images \
        api-upload-model api-export-status api-exports api-models \
        api-load-model api-unload-model api-delete-model \
        api-health api-wait-ready api-test-quick \
        download-face-test-data download-test-images \
        open-grafana open-prometheus gpu gpu-watch \
        check-all \
        clean clean-all clean-logs \
        info docs docs-build \
        dev-up dev-monitoring-up dev-down dev-restart dev-ps curation-up curation-down curation-logs curation-status curation-seed \
        sample-coco sample-coco-readme sample-coco-cars sample-coco-cars-train sample-coco-import sample-plates sample-clean
