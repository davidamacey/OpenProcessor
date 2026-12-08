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
# docker-compose.dev.yml instead. The Makefile only ever runs from a
# checkout, so it always adds that overlay -- detected by src/main.py
# existing next to the compose file (same check scripts/setup.sh and
# scripts/openprocessor.sh use).
# Recursive (=): OP_DATA_DIR comes from the `-include .env` further down.
DEV_COMPOSE = docker compose -f docker-compose.yml -f docker-compose.dev.yml$(if $(OP_DATA_DIR), -f docker-compose.data-dir.yml) -f docker-compose.gpu-arbiter.yml --profile curation --profile segmenter --profile vlm --profile training
# The curation services `curation-up SERVICES=...` accepts (the evaluator is on demand).
CURATION_SERVICES := curation-detection-worker curation-vlm-worker curation-auto-label-worker curation-assist-loop-worker curation-evaluator
# Recursive (=): OP_DATA_DIR comes from the `-include .env` further down.
COMPOSE = docker compose $(if $(wildcard src/main.py),-f docker-compose.yml -f docker-compose.dev.yml,-f docker-compose.yml)$(if $(OP_DATA_DIR), -f docker-compose.data-dir.yml)$(if $(wildcard docker-compose.local.yml), -f docker-compose.local.yml)
V := .venv/bin
# Prefer the project venv's interpreter when it exists; fall back to
# system python3 for a fresh checkout that hasn't created .venv yet.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
# The Python API container (shell, profiling, benchmarks, restart after a route change). The Rust
# front in front of it is the service `api`; `make logs-api` follows both.
API_SERVICE := api-py
# One-shot export-image container: TensorRT, ModelOpt and the export scripts are not in the API image.
EXPORT_RUN = $(COMPOSE) run --rm --no-deps -T model-export
AUTO_LABEL_SERVICE := curation-auto-label-worker
TRITON_SERVICE := triton-server
BENCHMARK_DIR := benchmarks
SCRIPTS_DIR := scripts

# Load ports (and any other overrides) from .env if present, so a shared
# host running a second isolated stack only has to edit one file. Values
# here are still overridden by `make VAR=value ...` on the command line
# (`?=` below never re-overrides an already-set variable, but the .env
# assignment above is a plain `=` and make's command-line vars always win
# regardless — see `man make` VARIABLES/OVERRIDING).
-include .env

# Faces off (OP_FACES_ENABLED=false): Triton does not preload the face models. Compose reads the
# shell's OP_TRITON_PRELOAD before .env, so the list scripts/lib/compose_files.sh derives is exported
# unless .env or the command line already sets one (the CLI and the installer do the same).
ifndef OP_TRITON_PRELOAD
OP_TRITON_PRELOAD := $(shell bash -c 'source scripts/lib/compose_files.sh && compose_triton_preload .' 2>/dev/null)
endif
export OP_TRITON_PRELOAD

# Port configurations (G-01/G-03: override via .env or `make API_PORT=...`)
API_PORT ?= 4603
# Curation project the curation make targets act on (every curation route is
# under /curation/projects/<project>/...).
PROJECT ?= default
TRITON_HTTP_PORT ?= 4600
TRITON_GRPC_PORT ?= 4601
TRITON_METRICS_PORT ?= 4602
PROMETHEUS_PORT ?= 4604
GRAFANA_PORT ?= 4605
LOKI_PORT ?= 4606
MLFLOW_PORT ?= 4609
DCGM_PORT ?= 4610
SEGMENTER_PORT ?= 4611
# Square the crop encoder's engine is built at (224 or 336); empty leaves the export scripts'
# own default (224). Read by pe-export-crop and the crop engine build; set in .env or `make PE_CROP_SIZE=336 ...`.
PE_CROP_SIZE ?=
# The PE plans are built on the card Triton serves from: the build script reads TRITON_GPU_ID, which
# lives in .env, so the targets pass it on.
PE_BUILD_ENV = $(if $(TRITON_GPU_ID),TRITON_GPU_ID=$(TRITON_GPU_ID))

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
	@mkdir -p test_images data/source cache/huggingface cache/vllm library-backup onnx_assets
	@(umask 077; mkdir -p secrets/vlm)
	@bash -c 'source scripts/lib/secrets_control_plane.sh && ensure_control_plane_secrets .'
	@bash -c 'source scripts/lib/colors.sh && source scripts/lib/data_dir.sh && dc() { $(COMPOSE) "$$@"; } && data_dir_prepare . "$(or $(COMPOSE_PROJECT_NAME),$(notdir $(CURDIR)))" && storage_check_data_location .'
	@for d in test_images data/source cache/huggingface cache/vllm library-backup onnx_assets secrets/vlm; do \
		owner="$$(stat -c '%U' "$$d" 2>/dev/null || echo unknown)"; \
		if [ "$$owner" != "$$(id -un)" ] && [ "$$(stat -c '%u' "$$d" 2>/dev/null)" = "0" ]; then \
			echo "WARNING: $$d is root-owned (likely from a Docker auto-create before this fix)."; \
			echo "  Recovery: sudo chown -R \$$(id -u):\$$(id -g) $$d"; \
		fi; \
	done

.PHONY: up
up: ensure-host-bind-mount-dirs ## Start the core stack (Triton + API + PostgreSQL) -- see 'make up-monitoring' for Prometheus/Grafana/Loki/dcgm
	@echo "Starting core services..."
	$(COMPOSE) up -d --remove-orphans
	@echo ""
	@echo "Services starting. Check status with: make status"
	@echo "API available at: http://localhost:$(API_PORT)"
	@echo "Monitoring (Prometheus/Grafana/Loki/dcgm) is opt-in: make up-monitoring"

.PHONY: cluster-gpu
cluster-gpu: ## Recreate the auto-label worker with one GPU (OP_CLUSTER_GPU_DEVICE, default 0) for cuML clustering
	$(COMPOSE) -f docker-compose.gpu-clustering.yml --profile curation up -d --no-deps --force-recreate $(AUTO_LABEL_SERVICE)
	@echo "Worker recreated with GPU passthrough. The next recluster probes free VRAM and reports backend gpu or cpu in the auto-label status."

.PHONY: cluster-cpu
cluster-cpu: ## Recreate the auto-label worker without GPU passthrough (sklearn / umap-learn)
	$(COMPOSE) --profile curation up -d --no-deps --force-recreate $(AUTO_LABEL_SERVICE)
	@echo "Worker recreated without GPU passthrough (clustering runs on CPU)."

.PHONY: up-monitoring
up-monitoring: ensure-host-bind-mount-dirs ## Start the core stack PLUS monitoring (opt-in on a shared host -- alloy mounts docker.sock and tails every container, dcgm-exporter reserves all GPUs)
	@echo "Starting core + monitoring services..."
	$(COMPOSE) --profile monitoring up -d --remove-orphans
	@echo ""
	@echo "Services starting. Check status with: make status"
	@echo "API available at: http://localhost:$(API_PORT)"
	@echo "Grafana dashboard: http://localhost:$(GRAFANA_PORT) (admin/admin)"

.PHONY: dev-up
dev-up: ensure-host-bind-mount-dirs ffmpeg-base ## Single canonical dev deployment: dev overlay + GPU arbiter overlay + curation/segmenter/vlm/training profiles
	$(DEV_COMPOSE) up -d --build --remove-orphans

.PHONY: dev-monitoring-up
dev-monitoring-up: ensure-host-bind-mount-dirs ffmpeg-base ## 'make dev-up' PLUS the monitoring profile (Prometheus/Grafana/Loki/Alloy/DCGM); opt-in as in up-monitoring
	$(DEV_COMPOSE) --profile monitoring up -d --build --remove-orphans

.PHONY: dev-down
dev-down: ## Stop the dev deployment started by 'make dev-up' (keeps volumes)
	$(DEV_COMPOSE) down

.PHONY: dev-restart
dev-restart: ## Restart the code-mounting containers (api + workers) after pulling/merging code; does not recreate or re-read .env
	$(DEV_COMPOSE) restart api-py curation-detection-worker curation-vlm-worker curation-auto-label-worker curation-assist-loop-worker

.PHONY: dev-ps
dev-ps: ## Show the dev deployment's containers
	$(DEV_COMPOSE) ps

.PHONY: down
down: ## Stop all services
	@echo "Stopping all services..."
	$(COMPOSE) down

.PHONY: restart
restart: ## Restart all services
	@echo "Restarting all services..."
	$(COMPOSE) restart
	@echo "Services restarted. Check status with: make status"

.PHONY: restart-triton
restart-triton: ## Restart only Triton server (after model changes)
	@echo "Restarting Triton server..."
	$(COMPOSE) restart $(TRITON_SERVICE)
	@sleep 5
	@echo "Triton restarted. Checking model status..."
	@$(MAKE) status
	@echo "Reloading any promoted models Triton's explicit --load-model list dropped..."
	@$(MAKE) reload-promoted

.PHONY: reload-promoted
reload-promoted: ## Re-load promoted Triton models that dropped to UNAVAILABLE after a Triton restart
	@curl -s -X POST "http://localhost:$(API_PORT)/curation/projects/$(PROJECT)/train/reload_promoted" | jq . 2>/dev/null || \
		echo "API not reachable on port $(API_PORT) (it also runs this once at its own startup and every ~15s on its reconcile tick)"

.PHONY: restart-api
restart-api: ## Restart only API service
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

.PHONY: logs-triton
logs-triton: ## Follow Triton server logs
	$(COMPOSE) logs -f $(TRITON_SERVICE)

.PHONY: logs-api
logs-api: ## Follow the API logs (the Rust front and the Python API)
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

.PHONY: test-detect
test-detect: ## Test object detection endpoint
	curl -X POST http://localhost:$(API_PORT)/detect -F "image=@test_images/coco/000000001584.jpg" | jq

.PHONY: test-faces-quick
test-faces-quick: ## Quick face recognition test (single image)
	curl -X POST http://localhost:$(API_PORT)/v1/faces/recognize -F "image=@test_images/coco/000000011051.jpg" | jq

.PHONY: test-embed
test-embed: ## Test embedding endpoints
	curl -X POST http://localhost:$(API_PORT)/embed/image -F "image=@test_images/coco/000000001584.jpg" | jq

.PHONY: test-ocr
test-ocr: ## Test OCR endpoint
	curl -X POST http://localhost:$(API_PORT)/ocr/predict -F "image=@test_images/ocr-synthetic/caution_sign.jpg" | jq

.PHONY: test-analyze
test-analyze: ## Test combined analysis
	curl -X POST http://localhost:$(API_PORT)/analyze -F "image=@test_images/coco/000000011051.jpg" | jq

.PHONY: test-search
test-search: ## Test image search
	curl -X POST http://localhost:$(API_PORT)/search/image -F "image=@test_images/coco/000000001584.jpg" | jq

.PHONY: test-ingest
test-ingest: ## Test image ingestion
	curl -X POST http://localhost:$(API_PORT)/ingest -F "image=@test_images/coco/000000001584.jpg" | jq

.PHONY: test-verify
test-verify: ## Test face verification (1:1 comparison)
	curl -X POST http://localhost:$(API_PORT)/faces/verify -F "image1=@test_images/coco/000000011051.jpg" -F "image2=@test_images/coco/000000011051.jpg" | jq

.PHONY: test-embed-text
test-embed-text: ## Test text embedding
	curl -X POST http://localhost:$(API_PORT)/embed/text -H "Content-Type: application/json" -d '{"text": "a red double-decker bus"}' | jq

.PHONY: test-embed-boxes
test-embed-boxes: ## Test bounding box crop embeddings
	curl -X POST http://localhost:$(API_PORT)/embed/boxes -F "image=@test_images/coco/000000011051.jpg" -F 'boxes=[[0.09,0.27,0.87,0.98],[0.57,0.05,0.89,0.98]]' | jq '{num_boxes: .num_boxes, status: .status, embedding_dims: (.boxes[0].embedding | length), total_time_ms: .total_time_ms}'

.PHONY: test-analyze-full
test-analyze-full: ## Test combined analysis with all embeddings
	curl -X POST "http://localhost:$(API_PORT)/analyze?include_embedding=true&include_face_embeddings=true" -F "image=@test_images/coco/000000011051.jpg" | jq '{status, image, num_detections, num_faces, global_embedding_dims: (.global_embedding | length), embedding_norm, detection_embeddings: [.detections[] | {class_name, confidence, embedding_dims: (.embedding | length)}], face_embeddings: [.faces[] | {score, embedding_dims: (.embedding | length)}], ocr_texts: .ocr.num_texts, total_time_ms}'

.PHONY: test-all
test-all: ## Run all endpoint tests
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
	@curl -sf http://localhost:$(API_PORT)/health && echo " OK" || echo " FAILED"

.PHONY: test
test: ## Run the Docker-free pytest suite
	$(V)/python -m pytest tests/ -q -m 'not live and not families and not db and not native'

.PHONY: postgres-image
postgres-image: ## Build the product's PostgreSQL image (docker/postgres) under the tag the db tier and the Rust tests start
	$(V)/python -c "import sys; sys.path.insert(0, 'tests'); from fixtures.postgres import ensure_postgres_image; print(ensure_postgres_image())"

.PHONY: test-db
test-db: postgres-image ## Run the db tier (needs Docker for the test PostgreSQL, no GPU)
	$(V)/python -m pytest tests/ -q -n 12 --dist loadfile -m db --no-cov

.PHONY: contracts
contracts: ## Regenerate the committed API contracts under contracts/
	$(PYTHON) scripts/codegen/generate_contracts.py

.PHONY: contracts-check
contracts-check: ## Fail if any committed API contract under contracts/ is stale
	$(PYTHON) scripts/codegen/generate_contracts.py --check

.PHONY: gate
gate: ## Run the local gate: installs, then the py and fe tracks in parallel (scripts/dev/gate.sh)
	scripts/dev/gate.sh all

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

.PHONY: release
release: ## Build + Trivy-scan + push every published image; writes images.lock
	scripts/release/build_and_publish.sh --push

# ==================================================================================
# Benchmarking
# ==================================================================================

# Benchmark configuration
BENCH_DURATION := 30s
BENCH_CLIENTS := 32
BENCH_REQUESTS := 1000
TEST_IMAGE := test_images/coco/000000001584.jpg

.PHONY: bench-detect
bench-detect: ## Benchmark detection endpoint with wrk
	@echo "Benchmarking /detect ($(BENCH_DURATION), $(BENCH_CLIENTS) clients)..."
	@which wrk > /dev/null 2>&1 || (echo "Install wrk: apt install wrk"; exit 1)
	@echo "POST http://localhost:$(API_PORT)/detect" > /tmp/bench_detect.lua
	@echo 'wrk.method = "POST"' >> /tmp/bench_detect.lua
	@echo 'wrk.body = ""' >> /tmp/bench_detect.lua
	@echo 'wrk.headers["Content-Type"] = "multipart/form-data"' >> /tmp/bench_detect.lua
	wrk -t4 -c$(BENCH_CLIENTS) -d$(BENCH_DURATION) -s $(BENCHMARK_DIR)/scripts/detect.lua http://localhost:$(API_PORT)/detect

.PHONY: bench-faces
bench-faces: ## Benchmark face recognition with ab
	@echo "Benchmarking /faces/recognize ($(BENCH_REQUESTS) requests, $(BENCH_CLIENTS) concurrent)..."
	@which ab > /dev/null 2>&1 || (echo "Install ab: apt install apache2-utils"; exit 1)
	ab -n $(BENCH_REQUESTS) -c $(BENCH_CLIENTS) -p $(TEST_IMAGE) -T "image/jpeg" \
		http://localhost:$(API_PORT)/faces/recognize

.PHONY: bench-embed
bench-embed: ## Benchmark image embedding with ab
	@echo "Benchmarking /embed/image ($(BENCH_REQUESTS) requests, $(BENCH_CLIENTS) concurrent)..."
	ab -n $(BENCH_REQUESTS) -c $(BENCH_CLIENTS) -p $(TEST_IMAGE) -T "image/jpeg" \
		http://localhost:$(API_PORT)/embed/image

.PHONY: bench-ingest
bench-ingest: ## Benchmark image ingestion with ab
	@echo "Benchmarking /ingest ($(BENCH_REQUESTS) requests, $(BENCH_CLIENTS) concurrent)..."
	ab -n $(BENCH_REQUESTS) -c $(BENCH_CLIENTS) -p $(TEST_IMAGE) -T "image/jpeg" \
		http://localhost:$(API_PORT)/ingest

.PHONY: bench-search
bench-search: ## Benchmark image search with ab
	@echo "Benchmarking /search/image ($(BENCH_REQUESTS) requests, $(BENCH_CLIENTS) concurrent)..."
	ab -n $(BENCH_REQUESTS) -c $(BENCH_CLIENTS) -p $(TEST_IMAGE) -T "image/jpeg" \
		http://localhost:$(API_PORT)/search/image

.PHONY: bench-quick
bench-quick: ## Quick benchmark of all endpoints (1000 requests each)
	@echo "==================================================================================="
	@echo "Quick Benchmark - All Endpoints"
	@echo "==================================================================================="
	@echo ""
	@echo "--- /detect ---"
	@curl -s -w "Time: %{time_total}s\n" -o /dev/null -X POST http://localhost:$(API_PORT)/detect -F "image=@$(TEST_IMAGE)"
	@echo ""
	@echo "--- /faces/recognize ---"
	@curl -s -w "Time: %{time_total}s\n" -o /dev/null -X POST http://localhost:$(API_PORT)/faces/recognize -F "image=@$(TEST_IMAGE)"
	@echo ""
	@echo "--- /embed/image ---"
	@curl -s -w "Time: %{time_total}s\n" -o /dev/null -X POST http://localhost:$(API_PORT)/embed/image -F "image=@$(TEST_IMAGE)"
	@echo ""
	@echo "--- /ocr/predict ---"
	@curl -s -w "Time: %{time_total}s\n" -o /dev/null -X POST http://localhost:$(API_PORT)/ocr/predict -F "image=@$(TEST_IMAGE)"
	@echo ""
	@echo "Quick benchmark complete."

.PHONY: bench-results
bench-results: ## Show recent benchmark results
	@echo "Recent benchmark results:"
	@ls -lt $(BENCHMARK_DIR)/results/ 2>/dev/null | head -n 10 || echo "No results yet"

.PHONY: bench-python
bench-python: ## Run Python benchmark script with httpx
	@echo "Running Python benchmark..."
	$(COMPOSE) exec $(API_SERVICE) python /app/benchmarks/scripts/benchmark.py

# ==================================================================================
# Model Management
# ==================================================================================

.PHONY: models-list
models-list: ## List loaded Triton models
	curl -s http://localhost:$(API_PORT)/models | jq

.PHONY: models-status
models-status: ## Check model health
	curl -s http://localhost:$(API_PORT)/health | jq

.PHONY: models-reload
models-reload: ## Reload all models
	docker compose exec triton-server tritonserver --model-control-mode=explicit --load-model=*

# ==================================================================================
# Development and Testing
# ==================================================================================

.PHONY: shell-api
shell-api: ## Open shell in API container
	$(COMPOSE) exec $(API_SERVICE) /bin/bash

.PHONY: shell-triton
shell-triton: ## Open shell in Triton container
	$(COMPOSE) exec $(TRITON_SERVICE) /bin/bash

.PHONY: profile-api
profile-api: ## Profile API with py-spy (DURATION=30, OUTPUT=profile.svg)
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
	@. .venv/bin/activate && python scripts/resize_images.py \
		--source $${SOURCE_DIR:-test_images} \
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
api-upload-model: ## Upload a model via API (usage: make api-upload-model MODEL=/path/to/model.pt [NAME=custom_name])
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
	if [ -n "$(NAME)" ]; then NAME_ARG="-F triton_name=$(NAME)"; fi; \
	echo "Uploading model $(MODEL) via API..."; \
	curl -s -X POST http://localhost:$(API_PORT)/models/upload \
		-F "file=@$(MODEL)" \
		$$NAME_ARG | jq '.'

.PHONY: api-export-status
api-export-status: ## Check export task status (usage: make api-export-status ID=task_id)
	@if [ -z "$(ID)" ]; then \
		echo "Error: ID parameter required"; \
		echo "Usage: make api-export-status ID=task_id"; \
		exit 1; \
	fi
	@curl -s http://localhost:$(API_PORT)/models/export/$(ID) | jq '.'

.PHONY: api-exports
api-exports: ## List all export tasks
	@echo "Export tasks:"
	@curl -s http://localhost:$(API_PORT)/models/exports | jq '.'

.PHONY: api-models
api-models: ## List all models in Triton repository
	@echo "Models in Triton repository:"
	@curl -s http://localhost:$(API_PORT)/models/ | jq '.'

.PHONY: api-load-model
api-load-model: ## Load a model into Triton (usage: make api-load-model NAME=model_name)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME parameter required"; \
		echo "Usage: make api-load-model NAME=model_name"; \
		exit 1; \
	fi
	@echo "Loading model $(NAME) into Triton..."
	@curl -s -X POST http://localhost:$(API_PORT)/models/$(NAME)/load | jq '.'

.PHONY: api-unload-model
api-unload-model: ## Unload a model from Triton (usage: make api-unload-model NAME=model_name)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME parameter required"; \
		echo "Usage: make api-unload-model NAME=model_name"; \
		exit 1; \
	fi
	@echo "Unloading model $(NAME) from Triton..."
	@curl -s -X POST http://localhost:$(API_PORT)/models/$(NAME)/unload | jq '.'

.PHONY: api-delete-model
api-delete-model: ## Delete a model from repository (usage: make api-delete-model NAME=model_name)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME parameter required"; \
		echo "Usage: make api-delete-model NAME=model_name"; \
		exit 1; \
	fi
	@echo "Deleting model $(NAME)..."
	@curl -s -X DELETE http://localhost:$(API_PORT)/models/$(NAME) | jq '.'

.PHONY: api-health
api-health: ## Check if API is healthy and ready
	@echo "Checking API health..."
	@curl -sf http://localhost:$(API_PORT)/health > /dev/null && echo "API is healthy" || (echo "API not ready"; exit 1)

.PHONY: api-wait-ready
api-wait-ready: ## Wait for API to be ready (up to 60 seconds)
	@echo "Waiting for API to be ready..."
	@for i in $$(seq 1 12); do \
		if curl -sf http://localhost:$(API_PORT)/health > /dev/null 2>&1; then \
			echo "API is ready!"; \
			exit 0; \
		fi; \
		echo "  Attempt $$i/12 - waiting 5 seconds..."; \
		sleep 5; \
	done; \
	echo "ERROR: API not ready after 60 seconds"; \
	exit 1

.PHONY: api-test-quick
api-test-quick: ## Quick API test (no export, just endpoint verification)
	@echo "==================================================================================="
	@echo "Model Management API - Quick Endpoint Test"
	@echo "==================================================================================="
	@echo ""
	@echo "--- Testing GET /models/ ---"
	@curl -s http://localhost:$(API_PORT)/models/ | jq '.triton_status, .total'
	@echo ""
	@echo "--- Testing GET /models/exports ---"
	@curl -s http://localhost:$(API_PORT)/models/exports | jq 'length'
	@echo ""
	@echo "--- Testing API Health ---"
	@curl -sf http://localhost:$(API_PORT)/health | jq '.status'
	@echo ""
	@echo "All quick tests passed!"

# ==================================================================================
# Model Export (CLI-based)
# ==================================================================================

.PHONY: download-models
download-models: ## Fetch the .pt/.onnx weights export-models etc. need (yolo11s.pt, SCRFD, ArcFace; not MobileCLIP, export-mobileclip fetches its own)
	@echo "Downloading base model weights into pytorch_models/ (inside the model-export image)..."
	$(EXPORT_RUN) bash -c 'source scripts/lib/download.sh && download_essential_models'

.PHONY: export-models
export-models: ## Export the default YOLO11 detector (fused TensorRT engine, boxes in input pixels)
	@echo "Exporting the default detector to a TensorRT engine..."
	@echo "(run 'make download-models' first on a fresh clone if yolo11s.pt is missing)"
	$(EXPORT_RUN) python /app/export/ultralytics_export.py --models small --formats trt

.PHONY: export-all
export-all: ## Export all YOLO11 sizes (nano through xlarge) as TensorRT engines
	@echo "Exporting all YOLO11 sizes..."
	@echo "WARNING: This will take 60-120 minutes depending on GPU"
	$(EXPORT_RUN) python /app/export/ultralytics_export.py --models nano small medium large xlarge --formats all

.PHONY: export-onnx
export-onnx: ## Export the default detector's fused ONNX only (no engine)
	@echo "Exporting the fused ONNX only..."
	$(EXPORT_RUN) python /app/export/ultralytics_export.py --models small --formats onnx

# The video engine's detectors (export/video_models.py): FP32 ONNX that nvinfer builds as FP16, and
# the INT8 Q/DQ graphs, calibrated on public photos listed in a file under VIDEO_CALIBRATION_DIR.
VIDEO_CALIBRATION_DIR ?=
VIDEO_CALIBRATION_LIST ?= manifests/coco2k.txt
.PHONY: export-video-models
export-video-models: ## Export the video engine's detectors (YOLO26 small, SCRFD 10G; FP32 + INT8 Q/DQ ONNX and manifest.json) into pytorch_models/video/ (usage: make export-video-models VIDEO_CALIBRATION_DIR=/path/to/public/photos)
	@if [ -z "$(VIDEO_CALIBRATION_DIR)" ]; then \
		echo "Usage: make export-video-models VIDEO_CALIBRATION_DIR=/path/to/public/photos [VIDEO_CALIBRATION_LIST=manifests/coco2k.txt]"; \
		echo "  the list file holds one photo path per line, relative to VIDEO_CALIBRATION_DIR"; \
		exit 1; \
	fi
	$(COMPOSE) run --rm --no-deps -T -v "$(abspath $(VIDEO_CALIBRATION_DIR)):/calibration:ro" model-export \
		python /app/export/video_models.py --models yolo26_small,scrfd_10g --precision fp16,int8 \
		--calibration-root /calibration --calibration-list "/calibration/$(VIDEO_CALIBRATION_LIST)"

.PHONY: export-custom
export-custom: ## Export custom model (usage: make export-custom MODEL=/path/to/model.pt [NAME=custom_name] [BATCH=32])
	@if [ -z "$(MODEL)" ]; then \
		echo "Error: MODEL parameter required"; \
		echo "Usage: make export-custom MODEL=/path/to/model.pt [NAME=custom_name] [BATCH=32]"; \
		echo ""; \
		echo "Examples:"; \
		echo "  make export-custom MODEL=/app/pytorch_models/my_model.pt"; \
		echo "  make export-custom MODEL=/app/pytorch_models/my_model.pt NAME=my_detector BATCH=64"; \
		exit 1; \
	fi
	@CUSTOM_ARG="$(MODEL)"; \
	if [ -n "$(NAME)" ]; then CUSTOM_ARG="$$CUSTOM_ARG:$(NAME)"; elif [ -n "$(BATCH)" ]; then CUSTOM_ARG="$$CUSTOM_ARG:"; fi; \
	if [ -n "$(BATCH)" ]; then CUSTOM_ARG="$$CUSTOM_ARG:$(BATCH)"; fi; \
	echo "Exporting custom model: $$CUSTOM_ARG"; \
	$(EXPORT_RUN) python /app/export/ultralytics_export.py \
		--custom-model "$$CUSTOM_ARG" \
		--formats trt

.PHONY: export-config
export-config: ## Export models from YAML config file (usage: make export-config CONFIG=/path/to/config.yaml)
	@if [ -z "$(CONFIG)" ]; then \
		echo "Error: CONFIG parameter required"; \
		echo "Usage: make export-config CONFIG=/path/to/config.yaml"; \
		echo ""; \
		echo "Example YAML format:"; \
		echo "  models:"; \
		echo "    my_model:"; \
		echo "      pt_file: /app/pytorch_models/my_model.pt"; \
		echo "      triton_name: my_custom_detector  # optional"; \
		echo "      max_batch: 32                    # optional"; \
		exit 1; \
	fi
	@echo "Exporting models from config: $(CONFIG)"
	$(EXPORT_RUN) python /app/export/ultralytics_export.py \
		--config-file "$(CONFIG)" \
		--formats trt

.PHONY: export-list
export-list: ## List available built-in models
	@$(EXPORT_RUN) python /app/export/ultralytics_export.py --list-models

.PHONY: export-mobileclip
export-mobileclip: ## Download MobileCLIP's weights (research license, ATTRIBUTION.md) and export its models
	@echo "Downloading MobileCLIP weights..."
	$(EXPORT_RUN) bash -c 'source scripts/lib/download.sh && download_model mobileclip_s2.pt'
	@echo "Exporting MobileCLIP image encoder..."
	$(EXPORT_RUN) python /app/export/export_mobileclip_image_encoder.py
	@echo "Exporting MobileCLIP text encoder..."
	$(EXPORT_RUN) python /app/export/export_mobileclip_text_encoder.py
	@$(MAKE) restart-triton

# PE-Core-L14-336 (curation embeddings). Walkthrough: export/README.md
# "PE-Core Encoders". Steps run in the model-export container (torch +
# perception_models + the mounted HF cache); the TRT build runs in the same
# image (export/build_pe_engine.py), on the card Triton serves from.
.PHONY: pe-download
pe-download: ## PE-Core: download + SHA-256 verify the pinned checkpoint into the HF cache
	$(EXPORT_RUN) python /app/export/download_pe_weights.py

.PHONY: pe-export-image
pe-export-image: ## PE-Core: image tower -> pytorch_models/pe_image_encoder.onnx (+ config.pbtxt)
	$(EXPORT_RUN) python /app/export/export_pe_image_encoder.py

.PHONY: pe-build-trt
pe-build-trt: ## PE-Core: image ONNX -> TensorRT plan in models/pe_image_encoder (built in the export image)
	$(PE_BUILD_ENV) ONNX_PATH=./pytorch_models/pe_image_encoder.onnx bash export/build_pe_trt.sh

.PHONY: pe-export-crop
pe-export-crop: ## PE-Core: crop encoder (the same weights at PE_CROP_SIZE 224 (default) or 336) -> pytorch_models/pe_crop_encoder.onnx (+ config.pbtxt)
	$(COMPOSE) run --rm --no-deps -T $(if $(PE_CROP_SIZE),-e PE_CROP_SIZE=$(PE_CROP_SIZE)) model-export python /app/export/export_pe_image_encoder.py --crop

.PHONY: pe-build-crop-trt
pe-build-crop-trt: ## PE-Core: crop ONNX -> TensorRT plan in models/pe_crop_encoder
	$(PE_BUILD_ENV) PE_ROLE=crop $(if $(PE_CROP_SIZE),PE_CROP_SIZE=$(PE_CROP_SIZE)) bash export/build_pe_trt.sh

.PHONY: pe-export-text
pe-export-text: ## PE-Core: text tower -> pytorch_models/pe_text_encoder.onnx (parity-gated vs PyTorch)
	$(EXPORT_RUN) python /app/export/export_pe_text_encoder.py

.PHONY: pe-export-text-triton
pe-export-text-triton: ## PE-Core: text export; builds the FP16 TensorRT plan, parity-gates it and installs Triton model pe_text_encoder
	$(EXPORT_RUN) python /app/export/export_pe_text_encoder.py \
		--install-triton --models-dir /app/models

.PHONY: pe-text-status
pe-text-status: ## PE-Core: which text backend the API is using (GET /health/pe_text; needs OP_API_KEY, an administrator's key with the admin scope)
	@test -n "$$OP_API_KEY" || { echo "set OP_API_KEY to an administrator's API key: /health/pe_text names internals and needs the admin scope"; exit 1; }
	@curl -s -H "Authorization: Bearer $$OP_API_KEY" http://localhost:$(API_PORT)/health/pe_text | jq . 2>/dev/null || \
		echo "API not reachable on port $(API_PORT)"

.PHONY: export-pe
export-pe: pe-download pe-export-image pe-build-trt pe-export-crop pe-build-crop-trt pe-export-text-triton ## PE-Core: full chain (weights, frame and crop image ONNX + TRT, text TensorRT plan served via Triton)
	@echo "pe_text_encoder is now installed under models/pe_text_encoder/1/model.plan --"
	@echo "reload/restart Triton (or 'make reload-promoted') to pick it up if it wasn't already loaded."
	@$(MAKE) restart-triton
	@echo "Restart the API to pick up the text engine: $(COMPOSE) restart $(API_SERVICE)"

.PHONY: export-status
export-status: ## Show status of all exported models
	@echo "==================================================================================="
	@echo "Model Export Status"
	@echo "==================================================================================="
	@echo ""
	@echo "PyTorch Models (pytorch_models/):"
	@ls -lh pytorch_models/*.pt 2>/dev/null || echo "  No PyTorch models found"
	@echo ""
	@echo "Triton Models (models/):"
	@for dir in models/yolov11*; do \
		if [ -d "$$dir" ]; then \
			name=$$(basename $$dir); \
			model=""; config=""; \
			[ -f "$$dir/1/model.onnx" ] && model="ONNX"; \
			[ -f "$$dir/1/model.plan" ] && model="TRT"; \
			[ -f "$$dir/config.pbtxt" ] && config="OK" || config="MISSING"; \
			printf "  %-35s model: %-5s config: %s\n" "$$name" "$${model:-NONE}" "$$config"; \
		fi \
	done
	@echo ""

.PHONY: validate-exports
validate-exports: ## Validate that Triton can load exported models
	@echo "Validating exported models with Triton..."
	@echo "Checking Triton model repository status..."
	@curl -s http://localhost:$(TRITON_HTTP_PORT)/v2/models | jq -r '.models[]? | "\(.name): \(.state)"' 2>/dev/null || echo "Triton not running. Start with: make up"
	@echo ""
	@echo "Model details:"
	@curl -s http://localhost:$(TRITON_HTTP_PORT)/v2/models/yolov11_small_trt/config 2>/dev/null | jq '.name, .max_batch_size' || echo "  yolov11_small_trt: Not loaded"
	@curl -s http://localhost:$(TRITON_HTTP_PORT)/v2/models/yolov11_small_trt_end2end/config 2>/dev/null | jq '.name, .max_batch_size' || echo "  yolov11_small_trt_end2end: Not loaded"

# ==================================================================================
# Face Detection & Recognition
# ==================================================================================

.PHONY: download-face-models
download-face-models: ## Download ArcFace face recognition models
	@echo "Downloading face recognition models..."
	$(EXPORT_RUN) python /app/export/download_face_models.py

.PHONY: export-face-recognition
export-face-recognition: ## Export ArcFace to TensorRT
	@echo "Exporting ArcFace face recognition to TensorRT..."
	$(EXPORT_RUN) python /app/export/export_face_recognition.py
	$(EXPORT_RUN) python /app/export/export_face_recognition.py --uint8
	@$(MAKE) load-face-models

.PHONY: load-face-models
load-face-models: ## Load face models into Triton (SCRFD + ArcFace)
	@echo "Loading face models into Triton..."
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/scrfd_10g_bnkps/load" || true
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/arcface_w600k_r50/load" || true
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/scrfd_10g_bnkps_uint8/load" || true
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/arcface_w600k_r50_uint8/load" || true
	@echo "Face models loaded."

.PHONY: setup-face-pipeline
setup-face-pipeline: download-face-models export-face-recognition export-scrfd restart-triton load-face-models ## Complete face pipeline setup (SCRFD + ArcFace)
	@echo "Face pipeline setup complete!"
	@echo ""
	@echo "Loaded models:"
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/index" | grep -E "(scrfd|arcface)" || true

.PHONY: download-face-test-data
download-face-test-data: ## Download LFW and WIDER Face test datasets
	@echo "Downloading face test datasets..."
	@bash $(SCRIPTS_DIR)/setup_face_test_data.sh --all
	@echo ""
	@echo "Datasets downloaded to test_images/faces/"

# ==================================================================================
# SCRFD (Face Detection with 5-point Landmarks)
# ==================================================================================

.PHONY: export-scrfd
export-scrfd: ## Download + export SCRFD to TensorRT for Triton
	@echo "Exporting SCRFD face detection to TensorRT..."
	$(EXPORT_RUN) python /app/export/export_scrfd.py
	$(EXPORT_RUN) python /app/export/export_scrfd.py --uint8

.PHONY: load-scrfd
load-scrfd: ## Load SCRFD model into Triton
	@echo "Loading SCRFD model..."
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/scrfd_10g_bnkps/load" || true
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/scrfd_10g_bnkps_uint8/load" || true
	@echo "SCRFD loaded."

.PHONY: setup-scrfd
setup-scrfd: export-scrfd restart-triton load-scrfd ## Complete SCRFD setup (download, export, deploy)
	@echo "SCRFD setup complete!"
	@echo ""
	@echo "Test with:"
	@echo "  curl -X POST http://localhost:$(API_PORT)/faces/recognize -F 'file=@test.jpg' | jq '.faces[0].landmarks'"

# ==================================================================================
# Integration Tests (uses tests/test_endpoints.sh)
# ==================================================================================

.PHONY: test-faces
test-faces: ## Test face detection + recognition (SCRFD + ArcFace)
	@./tests/test_endpoints.sh faces

.PHONY: test-endpoints
test-endpoints: download-test-images ## Run ALL endpoint integration tests
	@./tests/test_endpoints.sh all

.PHONY: test-models
test-models: ## Verify all Triton models are loaded
	@./tests/test_endpoints.sh models

# ==================================================================================
# OCR (PP-OCRv6)
# ==================================================================================

.PHONY: download-paddleocr
download-paddleocr: ## Download PP-OCRv6 ONNX models and dictionaries
	@echo "Downloading PP-OCRv6 models..."
	$(EXPORT_RUN) python /app/export/download_paddleocr.py

.PHONY: export-paddleocr-det
export-paddleocr-det: ## Export PaddleOCR detection model to TensorRT
	@echo "Exporting PP-OCRv6 detection to TensorRT..."
	$(EXPORT_RUN) python /app/export/export_paddleocr_det.py

.PHONY: export-paddleocr-rec
export-paddleocr-rec: ## Export PaddleOCR recognition model to TensorRT
	@echo "Exporting PP-OCRv6 recognition to TensorRT..."
	$(EXPORT_RUN) python /app/export/export_paddleocr_rec.py

.PHONY: export-paddleocr
export-paddleocr: export-paddleocr-det export-paddleocr-rec ## Export both PaddleOCR models to TensorRT
	@echo "Both OCR models exported!"

.PHONY: setup-ocr
setup-ocr: download-paddleocr export-paddleocr restart-triton ## Complete OCR pipeline setup
	@echo "OCR pipeline setup complete!"

.PHONY: load-ocr-models
load-ocr-models: ## Load OCR models into Triton
	@echo "Loading OCR models into Triton..."
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/paddleocr_det_trt_uint8/load" || true
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/paddleocr_rec_trt_uint8/load" || true
	@echo "OCR models loaded."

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

.PHONY: metrics
metrics: ## Show Triton metrics
	@curl -s http://localhost:$(TRITON_METRICS_PORT)/metrics | grep -E "nv_inference_|nv_gpu_" | head -n 20

.PHONY: gpu
gpu: ## Show GPU status
	@nvidia-smi

.PHONY: gpu-watch
gpu-watch: ## Watch GPU status (updates every second)
	@watch -n 1 nvidia-smi

# ==================================================================================
# Triton Model Management
# ==================================================================================

.PHONY: triton-health
triton-health: ## Check Triton server health
	@echo "Checking Triton health..."
	@curl -sf http://localhost:$(TRITON_HTTP_PORT)/v2/health/ready > /dev/null && echo "Triton is ready" || (echo "Triton not ready"; exit 1)

.PHONY: triton-models-ready
triton-models-ready: ## List all READY models in Triton
	@echo "=== Triton Models (READY) ==="
	@curl -s -X POST http://localhost:$(TRITON_HTTP_PORT)/v2/repository/index 2>/dev/null | \
		python3 -c "import sys,json; models=json.load(sys.stdin); ready=[m['name'] for m in models if m.get('state')=='READY']; print(f'Total: {len(ready)} models'); [print(f'  - {n}') for n in sorted(ready)]" 2>/dev/null || echo "Error: Cannot connect to Triton"

.PHONY: triton-stats
triton-stats: ## Show Triton model statistics
	@echo "=== Triton Model Statistics ==="
	@curl -s http://localhost:$(TRITON_HTTP_PORT)/v2/models/stats 2>/dev/null | \
		python3 -c "import sys,json; stats=json.load(sys.stdin); ms=stats.get('model_stats',[]); [print(f\"{m['name']}: {m['inference_stats']['success']['count']} inferences\") for m in ms if m['inference_stats']['success']['count']>0]" 2>/dev/null || echo "Error: Cannot fetch stats"

.PHONY: triton-metrics
triton-metrics: ## Show key Triton metrics (inference counts, latencies)
	@echo "=== Triton Key Metrics ==="
	@curl -s http://localhost:$(TRITON_METRICS_PORT)/metrics 2>/dev/null | \
		grep -E "nv_inference_count|nv_inference_compute_infer_duration" | \
		grep -v "^#" | head -30

.PHONY: triton-unload-all
triton-unload-all: ## Unload all models from Triton server
	@echo "Unloading all models from Triton..."
	@for model in $$(curl -s -X POST http://localhost:$(TRITON_HTTP_PORT)/v2/repository/index | jq -r '.[].name'); do \
		echo "  Unloading $$model..."; \
		curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/$$model/unload" > /dev/null; \
	done
	@sleep 3
	@echo ""
	@echo "READY models remaining:"
	@curl -s -X POST http://localhost:$(TRITON_HTTP_PORT)/v2/repository/index | jq -r '.[] | select(.state == "READY") | .name'

.PHONY: triton-models
triton-models: ## List all Triton models and their state
	@echo "Triton Model Repository:"
	@curl -s -X POST http://localhost:$(TRITON_HTTP_PORT)/v2/repository/index | jq -r '.[] | "\(.name): \(.state)"'

.PHONY: triton-load
triton-load: ## Load a model into Triton (usage: make triton-load MODEL=model_name)
	@if [ -z "$(MODEL)" ]; then \
		echo "Error: MODEL parameter required"; \
		echo "Usage: make triton-load MODEL=model_name"; \
		exit 1; \
	fi
	@echo "Loading $(MODEL) into Triton..."
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/$(MODEL)/load" | jq '.'

.PHONY: triton-unload
triton-unload: ## Unload a model from Triton (usage: make triton-unload MODEL=model_name)
	@if [ -z "$(MODEL)" ]; then \
		echo "Error: MODEL parameter required"; \
		echo "Usage: make triton-unload MODEL=model_name"; \
		exit 1; \
	fi
	@echo "Unloading $(MODEL) from Triton..."
	@curl -s -X POST "http://localhost:$(TRITON_HTTP_PORT)/v2/repository/models/$(MODEL)/unload" | jq '.'

# ==================================================================================
# Health & Status Checks
# ==================================================================================

.PHONY: check-all
check-all: ## Full system health check (API + Triton)
	@echo "==================================================================================="
	@echo "System Health Check"
	@echo "==================================================================================="
	@echo ""
	@echo "--- API Service ---"
	@curl -sf http://localhost:$(API_PORT)/health > /dev/null && echo "API is healthy" || echo "API not responding"
	@echo ""
	@echo "--- Triton Server ---"
	@curl -sf http://localhost:$(TRITON_HTTP_PORT)/v2/health/ready > /dev/null && echo "Triton is ready" || echo "Triton not ready"
	@echo ""
	@echo "--- GPU Status ---"
	@nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "Cannot query GPU"
	@echo ""
	@echo "==================================================================================="

# ==================================================================================
# Security Scanning
# ==================================================================================

.PHONY: scan
scan: ## Scan both Docker images for vulnerabilities (trivy/grype/dockle; FAIL_ON_CRITICAL=true)
	bash $(SCRIPTS_DIR)/security-scan.sh all

.PHONY: scan-api
scan-api: ## Scan only the API image
	bash $(SCRIPTS_DIR)/security-scan.sh api

.PHONY: scan-triton
scan-triton: ## Scan only the Triton image
	bash $(SCRIPTS_DIR)/security-scan.sh triton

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

.PHONY: clean-bench
clean-bench: ## Remove benchmark results
	@echo "Removing benchmark results..."
	@rm -rf $(BENCHMARK_DIR)/results/*
	@echo "Benchmark results cleared."

.PHONY: clean-exports
clean-exports: ## Clean old model exports (keeps configs, prepares for re-export)
	@echo "==================================================================================="
	@echo "Cleaning old model exports..."
	@echo "==================================================================================="
	@echo ""
	@echo "Backing up config.pbtxt files..."
	@mkdir -p models/backup_configs_$$(date +%Y%m%d_%H%M%S)
	@for config in models/*/config.pbtxt; do \
		if [ -f "$$config" ]; then \
			model_name=$$(dirname "$$config" | xargs basename); \
			cp "$$config" "models/backup_configs_$$(date +%Y%m%d_%H%M%S)/$${model_name}_config.pbtxt" 2>/dev/null || true; \
		fi; \
	done
	@echo ""
	@echo "Removing old ONNX and TRT files..."
	@for dir in models/yolov11_*/1; do \
		if [ -d "$$dir" ]; then \
			rm -f "$$dir/model.onnx" "$$dir/model.onnx.old" "$$dir/model.plan" "$$dir/model.plan.old" 2>/dev/null || true; \
		fi; \
	done
	@echo ""
	@echo "Clearing TRT cache..."
	@rm -rf trt_cache/* 2>/dev/null || true
	@echo ""
	@echo "Done! Run 'make export-status' to see current state."
	@echo "Then run 'make export-models' or 'make export-all' to re-export."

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
	@echo "  Triton HTTP:               http://localhost:$(TRITON_HTTP_PORT)"
	@echo "  Triton gRPC:               http://localhost:$(TRITON_GRPC_PORT)"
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
# Reference Repositories (for attribution and development)
# ==================================================================================

.PHONY: clone-refs-essential
clone-refs-essential: ## Clone essential reference repos (ultralytics-end2end, ml-mobileclip)
	@echo "Cloning essential reference repositories..."
	@bash $(SCRIPTS_DIR)/clone_reference_repos.sh --essential

.PHONY: clone-refs-recommended
clone-refs-recommended: ## Clone essential + recommended reference repos
	@echo "Cloning recommended reference repositories..."
	@bash $(SCRIPTS_DIR)/clone_reference_repos.sh --recommended

.PHONY: clone-refs-all
clone-refs-all: ## Clone all reference repositories
	@echo "Cloning all reference repositories..."
	@bash $(SCRIPTS_DIR)/clone_reference_repos.sh --all

.PHONY: clone-refs-list
clone-refs-list: ## List available reference repos and their status
	@bash $(SCRIPTS_DIR)/clone_reference_repos.sh --list

.PHONY: clone-ref
clone-ref: ## Clone a specific reference repo (usage: make clone-ref REPO=ultralytics-end2end)
	@if [ -z "$(REPO)" ]; then \
		echo "Error: REPO parameter required"; \
		echo "Usage: make clone-ref REPO=repo_name"; \
		echo ""; \
		echo "Available repos:"; \
		bash $(SCRIPTS_DIR)/clone_reference_repos.sh --list; \
		exit 1; \
	fi
	@bash $(SCRIPTS_DIR)/clone_reference_repos.sh --repo $(REPO)

# ==================================================================================
# Curation subsystem — EXPERIMENTAL, opt-in compose profile
# ==================================================================================
# The curation worker services (curation-detection-worker, curation-vlm-worker,
# curation-auto-label-worker, curation-assist-loop-worker,) all carry
# `profiles: [curation]` in docker-compose.yml, so `make up`/`make down`
# never touch them. Use the targets below instead.

.PHONY: curation-up
curation-up: ## Start the curation workers (all, or SERVICES="curation-vlm-worker ...")
	$(if $(filter-out $(CURATION_SERVICES),$(SERVICES)),$(error Not a curation service: $(filter-out $(CURATION_SERVICES),$(SERVICES)). Choose from: $(CURATION_SERVICES)))
	@echo "Starting curation subsystem (profile: curation)..."
	$(COMPOSE) --profile curation up -d $(SERVICES)
	@echo ""
	@echo "Curation services starting. Check status with: make curation-status"

.PHONY: curation-down
curation-down: ## Stop the curation worker services
	@echo "Stopping curation subsystem (profile: curation)..."
	$(COMPOSE) --profile curation down

.PHONY: curation-logs
curation-logs: ## Follow logs from the curation worker services
	$(COMPOSE) --profile curation logs -f \
		curation-detection-worker curation-vlm-worker \
		curation-auto-label-worker curation-assist-loop-worker

.PHONY: curation-status
curation-status: ## Show running curation worker containers
	$(COMPOSE) --profile curation ps \
		curation-detection-worker curation-vlm-worker \
		curation-auto-label-worker curation-assist-loop-worker curation-evaluator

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

.PHONY: help up down restart restart-triton restart-api build rebuild \
        logs logs-triton logs-api status health ps \
        test-detect test-faces test-verify test-embed test-embed-text test-embed-boxes test-ocr test-analyze test-analyze-full test-search test-ingest test-all \
        test-api-health test \
        bench-quick bench-detect bench-faces bench-embed bench-ingest bench-search bench-results bench-python \
        models-list models-status models-reload \
        shell-api shell-triton profile-api resize-images test-create-images \
        api-upload-model api-export-status api-exports api-models \
        api-load-model api-unload-model api-delete-model \
        api-health api-wait-ready api-test-quick \
        export-models export-all export-onnx export-custom export-config export-list \
        export-mobileclip export-status validate-exports \
        download-face-models export-face-recognition load-face-models setup-face-pipeline download-face-test-data download-test-images \
        export-scrfd load-scrfd setup-scrfd \
        download-paddleocr export-paddleocr-det export-paddleocr-rec export-paddleocr setup-ocr load-ocr-models \
        open-grafana open-prometheus metrics gpu gpu-watch \
        triton-health triton-models-ready triton-stats triton-metrics \
        triton-unload-all triton-models triton-load triton-unload \
        check-all \
        clean clean-all clean-logs clean-bench clean-exports \
        info docs docs-build \
        clone-refs-essential clone-refs-recommended clone-refs-all clone-refs-list clone-ref \
        dev-up dev-monitoring-up dev-down dev-restart dev-ps curation-up curation-down curation-logs curation-status curation-seed \
        sample-coco sample-coco-readme sample-coco-cars sample-coco-import sample-plates sample-clean
