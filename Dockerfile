# =============================================================================
# OpenProcessor images built from the repository root
# =============================================================================
# One build graph, published Python targets that share their heavy layers:
#
#   api        FastAPI service and every Celery worker on the runtime set, plus a pinned
#              jellyfin-ffmpeg build run as a child process by the media workers, the Rust front
#              `op-server` and the s6-overlay supervisor of the home layout's combined container
#              (the LAST stage, so an untargeted `docker build .` still produces the API)
#   ml         the CUDA machine-learning workers: the bake-off runner (queue gpu_eval) and the
#              probe worker (queue gpu_probe); the command comes from compose
#   export     the model conversion toolchain: the converters of export/ (PyTorch, ONNX tools, the
#              PE and OpenCLIP packages), ModelOpt for the DeepStream video tier only, and the
#              model-repo seed. `openprocessor models install` and `export` run in it.
#
#   base ------------------------------> runtime-base --+--> api (+ ffmpeg-base and restic-build binaries, + op-print)
#   builder (runtime set, freeze)                        \--> ml-base (+ /delta/ml, one layer)
#     \-> builder-ml (requirements-ml.txt) -> /delta/ml
#            +-> builder-export -> /delta/export                 +--> ml     (+ builder-eval delta)
#            +-> builder-eval   -> /delta/eval                   +--> export (+ builder-export delta)
#     \-> restic-build (restic built from its pinned source tarball, never an image); ffmpeg-base (the pinned FROM-scratch ffmpeg image)
#   op-print-build (the Rust image, never an image itself) --> its binary and assets go into api
#   op-server-build (the Rust image) --> op-server goes into api;  s6-fetch (pinned release tarballs) --> s6-overlay goes into api
#
# Each extra set installs under its parent's pip freeze (`-c`: a constraint fixes a version and
# never adds a package, https://pip.pypa.io/en/stable/user_guide/#constraints-files) and ships as
# a file-level delta (docker/buildlib/site_delta.sh), so a host that pulls every target downloads
# the runtime set once and the ML set once. A stage copies a delta in ONE COPY, so the layer is the
# same for every target that shares the stage
# (https://docs.docker.com/build/building/multi-stage/). OP_BUILD_SHA is declared at the very end
# of each target: a commit changes only the last metadata layer, never a multi-GB layer's cache key.
#
# The api image also carries `op-print` (engine/crates/op_print, built in the op-print-build stage), the
# program that writes print PDFs and tags print JPEGs; the library worker runs that image.
#
# VOLUME MOUNTS (for development):
#   - ./src:/app/src              (hot reload)
#   - ${OP_MODEL_CACHE_DIR:-./cache}/pytorch_models:/app/pytorch_models
#   - ./VERSION:/app/VERSION:ro
# =============================================================================

# The ffmpeg image the ffmpeg-base stage reads (see that stage). It is built locally from a pinned
# source by scripts/release/build_ffmpeg_base.sh (`make ffmpeg-base`; build_and_publish.sh runs it
# when the image is missing); --build-arg FFMPEG_BASE_IMAGE=<ref> names another.
ARG FFMPEG_BASE_IMAGE=op-local/ffmpeg-base:8.1.3-2-nofdk-probe

# -----------------------------------------------------------------------------
# base: the Debian runtime shared by every target
# -----------------------------------------------------------------------------
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS base

# Cache key for the OS package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs the upgrade; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
# Runtime-only system packages (no build tools); upgrade first for Debian point-release
# security fixes.
# procps -> pgrep, used by the curation worker services' healthchecks
# (docker-compose.yml `profiles: [curation]`) -- the api image is shared with those workers.
# postgresql-client -> pg_dump, used by the backup worker's backup run (src/services/backup/runs.py)
# perl -> what exiftool runs on, the lossless GPS strip of a `drop` project's exports
# (src/clients/exiftool_client.py; https://exiftool.org/). The capture read is the Rust front's.
# ExifTool itself is the pinned release installed below, not a Debian package.
# util-linux -> setpriv, which arms the parent-death signal of each ExifTool process without a
# preexec_fn (src/clients/exiftool_client.py); Debian installs it already, named so it stays
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
    curl \
    jq \
    procps \
    libgl1 \
    libglib2.0-0t64 \
    libgomp1 \
    libpq5 \
    perl \
    util-linux \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# The one ExifTool of the product and its tests: the upstream release named in
# docker/buildlib/exiftool.pin, checked by sha256 (tests/test_exiftool_pin.py keeps the Rust
# front's image and the CI jobs on the same pin). Installed before the pg_dump layer so a bump
# rebuilds only from here.
COPY docker/buildlib/exiftool.pin docker/buildlib/install_exiftool.sh /usr/local/share/op-build/
RUN /usr/local/share/op-build/install_exiftool.sh

# pg_dump must be the server's major version (it refuses a newer server): Debian trixie ships 17,
# the compose Postgres is 18, so the client comes from the PGDG apt repository
# (https://www.postgresql.org/download/linux/debian/; apt reads the .asc key directly).
RUN curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc -o /usr/share/keyrings/pgdg.asc \
    && echo "deb [signed-by=/usr/share/keyrings/pgdg.asc] https://apt.postgresql.org/pub/repos/apt trixie-pgdg main" \
        > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends postgresql-client-18 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# No package manager in the runtime images: even the newest pip vendors
# msgpack / setuptools / urllib3 builds that Trivy flags (HIGH), and nothing
# here installs packages at run time. Removed from the base image's system
# site-packages; the builder's user site never contains one.
RUN rm -rf /usr/local/lib/python3.13/site-packages/pip \
        /usr/local/lib/python3.13/site-packages/pip-*.dist-info \
        /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.13

# Non-root user with video group for GPU access
RUN groupadd -r appuser && \
    useradd -r -g appuser -G video -u 1000 -m -s /bin/bash appuser && \
    mkdir -p /app /app/logs && \
    chown -R appuser:appuser /app && \
    mkdir -p /home/appuser/.cache/huggingface \
             /home/appuser/.cache/torch && \
    chown -R appuser:appuser /home/appuser/.cache && \
    # CurationConfig.state_dir default, created + owned by appuser here so a fresh
    # named Docker volume mounted over it on first `up` inherits appuser ownership
    # (Docker copies an empty named volume's ownership from the image directory).
    # `projects` is the folder the front and the engine mount with volume.subpath, and
    # /data/store/landing is the upload store: whichever container mounts either empty volume
    # first populates it (https://docs.docker.com/engine/storage/volumes/#populate-a-volume-using-a-container).
    mkdir -p /var/lib/openprocessor/projects /data/store/landing && \
    chown -R appuser:appuser /var/lib/openprocessor /data/store

WORKDIR /app

ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    TORCH_HOME=/home/appuser/.cache/torch \
    YOLO_AUTOINSTALL=False \
    TRANSFORMERS_NO_ADVISORY_WARNINGS=1

# -----------------------------------------------------------------------------
# builder: the runtime dependency set, with compilers (never reaches an image)
# -----------------------------------------------------------------------------
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS builder

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
WORKDIR /build

# Cache key for the OS package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs the upgrade; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
# Build dependencies (isolated to this stage). apt-get upgrade pulls Debian point-release
# security fixes the base tag may lag behind.
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    cmake \
    make \
    git \
    pkg-config \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/requirements.txt .

RUN --mount=type=cache,target=/root/.cache/pip pip install --user --no-warn-script-location \
        -r requirements.txt

# The CLIP text tokenizer, fetched here once so the API never reaches huggingface.co at run time
# (src/utils/cache.py loads it with local_files_only). huggingface_hub: snapshot_download with
# allow_patterns; transformers docs, "Offline mode".
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/clip-vit-base-patch32', revision='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268', local_dir='/build/clip-tokenizer', allow_patterns=['vocab.json', 'merges.txt', 'tokenizer_config.json', 'special_tokens_map.json'])" \
    && rm -rf /build/clip-tokenizer/.cache

# The exact runtime versions, as pip constraints for the extra dependency sets below.
RUN pip freeze --user | LC_ALL=C sort > /tmp/runtime.freeze \
    && rm -rf /root/.local/lib/python3.13/site-packages/pip \
        /root/.local/lib/python3.13/site-packages/pip-*.dist-info \
        /root/.local/bin/pip /root/.local/bin/pip3 /root/.local/bin/pip3.13

COPY docker/buildlib/ /usr/local/share/op-build/

# -----------------------------------------------------------------------------
# builder-ml: the CUDA machine-learning set on top of the runtime set
# -----------------------------------------------------------------------------
FROM builder AS builder-ml

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

COPY requirements/requirements-ml.txt ./

# Under the runtime freeze nothing in the runtime set can move; the superset check and the
# delta script fail the build if it did anyway. /tmp/ml.freeze is the constraint file of the
# stages that build on this one.
RUN --mount=type=cache,target=/root/.cache/pip bash /usr/local/share/op-build/site_delta.sh snapshot /root/.local /tmp/pre.sha \
    && pip install --user --no-warn-script-location \
        -c /tmp/runtime.freeze \
        --extra-index-url https://pypi.nvidia.com \
        -r requirements-ml.txt \
    && pip freeze --user | LC_ALL=C sort > /tmp/ml.freeze \
    && missing="$(LC_ALL=C comm -23 /tmp/runtime.freeze /tmp/ml.freeze)" \
    && { [ -z "$missing" ] || { echo "runtime packages changed:" "$missing" >&2; exit 1; }; } \
    && rm -rf /root/.local/lib/python3.13/site-packages/pip \
        /root/.local/lib/python3.13/site-packages/pip-*.dist-info \
        /root/.local/bin/pip /root/.local/bin/pip3 /root/.local/bin/pip3.13 \
    && bash /usr/local/share/op-build/site_delta.sh delta /root/.local /tmp/pre.sha /delta/ml

# -----------------------------------------------------------------------------
# builder-export: ModelOpt (video tier), the ONNX tools and the PE package on top of the ML set
# -----------------------------------------------------------------------------
FROM builder-ml AS builder-export

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

COPY requirements/requirements-export.txt ./

# perception_models (top-level `core`) is installed with --no-deps: its own requirements exact-pin
# ~30 research packages (timm==1.0.15, numpy==2.1.2, ...) that conflict with open-clip-torch. Only
# the converters import it; the API tokenizes the PE text tower without it. The same goes for Apple's
# `mobileclip` (ml-mobileclip, MIT): its converter reads Apple's checkpoint through it, and its requirements
# (clip-benchmark, datasets) are not wanted; timm and open-clip-torch come from the ML set.
RUN --mount=type=cache,target=/root/.cache/pip bash /usr/local/share/op-build/site_delta.sh snapshot /root/.local /tmp/pre.sha \
    && pip install --user --no-warn-script-location \
        -c /tmp/ml.freeze \
        --extra-index-url https://pypi.nvidia.com \
        -r requirements-export.txt \
    && pip install --user --no-warn-script-location --no-deps \
        "perception_models @ git+https://github.com/facebookresearch/perception_models.git@3e352cca660658d4b5c90f42a7808b11469e4c66" \
        "mobileclip @ git+https://github.com/apple/ml-mobileclip.git@48faa0fea4b08d74188b3841771aca6ff2c92852" \
    && pip freeze --user | LC_ALL=C sort > /tmp/export.freeze \
    && missing="$(LC_ALL=C comm -23 /tmp/ml.freeze /tmp/export.freeze)" \
    && { [ -z "$missing" ] || { echo "runtime or ML packages changed:" "$missing" >&2; exit 1; }; } \
    && rm -rf /root/.local/lib/python3.13/site-packages/pip \
        /root/.local/lib/python3.13/site-packages/pip-*.dist-info \
        /root/.local/bin/pip /root/.local/bin/pip3 /root/.local/bin/pip3.13 \
    && bash /usr/local/share/op-build/site_delta.sh delta /root/.local /tmp/pre.sha /delta/export

# -----------------------------------------------------------------------------
# builder-eval: the bake-off harness extras on top of the ML set
# -----------------------------------------------------------------------------
FROM builder-ml AS builder-eval

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

COPY scripts/curation/bakeoff/requirements.txt bakeoff-requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip bash /usr/local/share/op-build/site_delta.sh snapshot /root/.local /tmp/pre.sha \
    && pip install --user --no-warn-script-location \
        -c /tmp/ml.freeze \
        -r bakeoff-requirements.txt \
    && pip freeze --user | LC_ALL=C sort > /tmp/eval.freeze \
    && missing="$(LC_ALL=C comm -23 /tmp/ml.freeze /tmp/eval.freeze)" \
    && { [ -z "$missing" ] || { echo "runtime or ML packages changed:" "$missing" >&2; exit 1; }; } \
    && rm -rf /root/.local/lib/python3.13/site-packages/pip \
        /root/.local/lib/python3.13/site-packages/pip-*.dist-info \
        /root/.local/bin/pip /root/.local/bin/pip3 /root/.local/bin/pip3.13 \
    && bash /usr/local/share/op-build/site_delta.sh delta /root/.local /tmp/pre.sha /delta/eval

# -----------------------------------------------------------------------------
# runtime-base: base + the runtime site-packages (the layers every target shares)
# -----------------------------------------------------------------------------
FROM base AS runtime-base

COPY --from=builder --chown=appuser:appuser /root/.local /home/appuser/.local

# -----------------------------------------------------------------------------
# ml-base: runtime-base + the CUDA machine-learning set, in ONE layer for ml, export and the images
# that build on them
# -----------------------------------------------------------------------------
FROM runtime-base AS ml-base

COPY --from=builder-ml --chown=appuser:appuser /delta/ml/ /home/appuser/.local/

# -----------------------------------------------------------------------------
# export: the model conversion toolchain (compose service model-export, profile setup)
# -----------------------------------------------------------------------------
FROM ml-base AS export

COPY --from=builder-export --chown=appuser:appuser /delta/export/ /home/appuser/.local/

COPY --chown=appuser:appuser src/ ./src/
# src/domain/accepted_formats.py reads this table at import.
COPY --chown=appuser:appuser examples/formats/ ./examples/formats/
# The compose healthcheck of model-export-worker: a task-less probe that imports no export code.
COPY --chown=appuser:appuser scripts/healthcheck/ ./scripts/healthcheck/
# What `openprocessor models install` and `sample coco` run in this image: the export scripts,
# the public COCO sample fetcher and the shell libraries model_setup.sh sources (config.sh and
# what it sources, download.sh). tests/test_dockerfile_hygiene.py checks this set against the
# imports.
COPY --chown=appuser:appuser export/ ./export/
COPY --chown=appuser:appuser scripts/datasets/ ./scripts/datasets/
# The set-V crafted-file builder in scripts/datasets imports the evaluation file writers (tests/test_dockerfile_hygiene.py
# derives this from the imports).
COPY --chown=appuser:appuser scripts/bench/_eval_sets_ch9.py scripts/bench/_eval_sets_edited.py scripts/bench/_eval_sets_media.py \
     ./scripts/bench/
COPY --chown=appuser:appuser scripts/lib/api_auth.py scripts/lib/colors.sh scripts/lib/config.sh scripts/lib/config_models.sh \
     scripts/lib/env_generator.sh scripts/lib/gpu.sh \
     scripts/lib/footprint.sh scripts/lib/host_sizing.sh \
     scripts/lib/ffmpeg_run.py scripts/lib/skip_stages.py ./scripts/lib/
# The licence and the third-party notices GET /curation/about/license and /about/notices serve (AGPL-3.0 section 13).
COPY --chown=appuser:appuser VERSION LICENSE ATTRIBUTION.md ./
COPY --chown=appuser:appuser config_templates/ ./config_templates/
# Model-repo seed: the frame engine's tensor front needs config.pbtxt/labels.txt/OCR dicts
# before any weights are installed. The release builds from the committed tree and .dockerignore
# excludes the large *.plan/*.onnx/*.pt/*.engine payloads, so this ships only the small tracked
# config tree. Seeded into ./models on first use by sync_model_seed.py.
COPY --chown=appuser:appuser models/ /opt/openprocessor/model_repo_seed/

# The export scripts run as `python /app/export/x.py` (sys.path[0] is export/) and import `src.*`.
ENV PYTHONPATH=/app
# The CUDA runtime comes from the nvidia-cuda-runtime wheel (libcudart.so.13), found only through
# LD_LIBRARY_PATH. The nvidia-cudnn-cu13 wheel keeps libcudnn.so.9 in nvidia/cudnn/lib: ModelOpt's INT8
# calibration (the DeepStream video tier, plan P7.5) runs ONNX Runtime's CUDA provider, which loads both
# through the same path (without it the calibration ran on the CPU).
ENV LD_LIBRARY_PATH=/home/appuser/.local/lib/python3.13/site-packages/nvidia/cu13/lib:/home/appuser/.local/lib/python3.13/site-packages/nvidia/cudnn/lib

USER appuser

# The 64 public photos the FP16 engine build calibrates on (export/trt/calibration.py): COCO val2017, CC BY 2.0
# (licence id 4), named and pinned by SHA-256 in export/trt/calibration_photos.tsv, fetched with the same
# verified download the dataset fetchers use (a wrong or missing byte fails the image build). Credit: ATTRIBUTION.md.
RUN python -c "import sys; sys.path.insert(0, '/app/export'); \
from trt.calibration import DEFAULT_DIR, pinned_photos; \
from scripts.datasets._common import download; \
from scripts.datasets.bench_set import IMAGE_URL_TMPL; \
DEFAULT_DIR.mkdir(parents=True, exist_ok=True); \
[download(IMAGE_URL_TMPL['val2017'].format(file_name=n), DEFAULT_DIR / n, expected_sha256=d) for n, d in pinned_photos()]"

CMD ["python", "-m", "export.preflight"]

LABEL org.opencontainers.image.title="OpenProcessor Model Export" \
      org.opencontainers.image.description="Model weight conversion and export toolchain" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.authors="OpenProcessor Contributors" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor" \
      org.opencontainers.image.documentation="https://github.com/davidamacey/OpenProcessor/blob/main/README.md"
# Build identity: the commit this image was built from (docker-compose.yml passes it as a
# build arg). Last, so a new commit rewrites only metadata. A runtime OP_BUILD_SHA still
# overrides -- see env.template.
ARG OP_BUILD_SHA=""
ENV OP_BUILD_SHA=${OP_BUILD_SHA}
LABEL org.opencontainers.image.revision=${OP_BUILD_SHA}

# -----------------------------------------------------------------------------
# ml: the CUDA machine-learning workers (compose services curation-evaluator and curation-probe-worker)
# -----------------------------------------------------------------------------
# One image, two Celery workers, each started by its compose `command`: the bake-off runner (queue
# gpu_eval; it scores each candidate detector of a bake-off job against a frozen test split and writes
# matrix.json/comparison.json for the review UI) and the probe worker (queue gpu_probe; the probe job's
# PyTorch and ONNX Runtime models). src/ is the whole application package because both workers load the
# Celery app and the job code; VERSION is read by src/config/settings.py.
FROM ml-base AS ml

COPY --from=builder-eval --chown=appuser:appuser /delta/eval/ /home/appuser/.local/

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser scripts/curation/ ./scripts/curation/
# The Celery pool health check the compose services of this image run.
COPY --chown=appuser:appuser scripts/healthcheck/ ./scripts/healthcheck/
COPY --chown=appuser:appuser VERSION ./VERSION
# scripts/curation/bakeoff/profile.py reads opt-in baseline profiles under the repo's examples/
# tree (path given explicitly via a job's baselines_path) -- bake it in so a non-checkout
# deploy doesn't need a bind mount just to use that opt-in feature.
COPY --chown=appuser:appuser examples/ ./examples/

USER appuser

ENV PYTHONPATH=/app

LABEL org.opencontainers.image.title="OpenProcessor ML Workers" \
      org.opencontainers.image.description="Detector bake-off runner and probe-model worker (PyTorch, Ultralytics, ONNX Runtime)" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor"
# Build identity: see the export target.
ARG OP_BUILD_SHA=""
ENV OP_BUILD_SHA=${OP_BUILD_SHA}
LABEL org.opencontainers.image.revision=${OP_BUILD_SHA}

# -----------------------------------------------------------------------------
# ffmpeg-base: the pinned jellyfin-ffmpeg build and its licence text (never reaches an image by itself)
# -----------------------------------------------------------------------------
# jellyfin-ffmpeg 8.1.3-2, the portable linux64 GPL build (static, NVENC and NVDEC through the
# driver's own libraries), rebuilt from its own builder (https://github.com/jellyfin/jellyfin-ffmpeg/tree/v8.1.3-2,
# builder/) by scripts/release/build_ffmpeg_base.sh, which checks the pinned commit and removes
# builder/scripts.d/50-fdk-aac-stripped.sh: the release build links no libfdk-aac,
# whose licence "is incompatible with the GPL" (https://ffmpeg.org/general.html). The native `aac`
# encoder replaces it. The result is a FROM-scratch image holding `/ffmpeg`, `/ffprobe` and `/COPYING.GPLv3`
# (labels `io.openprocessor.ffmpeg.*` name the builder commit). ffprobe is kept because the video burn-in
# of shares (plan 15 section 4.11) reads packet timestamps, keyframe flags and payload hashes that no stored
# fact holds; stream facts still come from ExifTool. The reference is the build argument FFMPEG_BASE_IMAGE
# (declared before the first FROM, the only place a FROM may read it:
# https://docs.docker.com/reference/dockerfile/#understand-how-arg-and-from-interact).
# `tests/docker/test_render_image_licence.py` fails when a built image links fdk-aac.
FROM ${FFMPEG_BASE_IMAGE} AS ffmpeg-base

# -----------------------------------------------------------------------------
# restic-build: restic built from its pinned source tarball (never reaches an image by itself)
# -----------------------------------------------------------------------------
# restic 0.20.0 (BSD-2-Clause), the backup engine src/clients/restic.py runs as a child process:
# https://github.com/restic/restic/releases/tag/v0.20.0
# restic has no release newer than 0.20.0, and its official binary is built with Go 1.27.4 and
# golang.org/x/net 0.62.0, whose fixable HIGH CVEs fail the release CVE gate. This stage builds the same
# release from the source tarball of the tag (ADD --checksum fails the build when a byte differs:
# https://docs.docker.com/reference/dockerfile/#add---checksum) on a current Go toolchain with
# golang.org/x/net raised to v0.64.0 (`go get` + `go mod tidy`; restic's own code is unmodified). The build is
# restic's documented one (`go run build.go`, doc/020_installation.rst "From Source": -trimpath, CGO off, version
# from the tarball's VERSION file), so `restic version` still reports 0.20.0.
FROM golang:1.27.5-alpine@sha256:5f45016684b61f62471a0fb44e9f5db16a4583df2cd2897c8e601123415c124d AS restic-build

ARG RESTIC_VERSION=0.20.0
SHELL ["/bin/ash", "-o", "pipefail", "-c"]
ENV CGO_ENABLED=0 GOTOOLCHAIN=local
WORKDIR /src
ADD --checksum=sha256:7def5bbe05e62640f7b030b865b6f304701fd876f7836f5a6a603b56e1f4e30a \
    https://github.com/restic/restic/archive/refs/tags/v${RESTIC_VERSION}.tar.gz \
    /tmp/restic.tar.gz
# DL3062 reads `go run build.go` as an unpinned package; it is the local build.go of the checksum-pinned tarball.
# hadolint ignore=DL3062
RUN tar -xzf /tmp/restic.tar.gz --strip-components=1 \
    && go get golang.org/x/net@v0.64.0 \
    && go mod tidy \
    && go run build.go -o /out/restic \
    && chmod 0755 /out/restic \
    && /out/restic version > /tmp/restic.version \
    && grep -q "^restic ${RESTIC_VERSION} " /tmp/restic.version

# -----------------------------------------------------------------------------
# builder-trainer: the trainer's own extras on top of the ML set
# -----------------------------------------------------------------------------
FROM builder-ml AS builder-trainer

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

COPY docker/trainer/requirements.txt trainer-requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip bash /usr/local/share/op-build/site_delta.sh snapshot /root/.local /tmp/pre.sha \
    && pip install --user --no-warn-script-location \
        -c /tmp/ml.freeze \
        -r trainer-requirements.txt \
    && pip freeze --user | LC_ALL=C sort > /tmp/trainer.freeze \
    && missing="$(LC_ALL=C comm -23 /tmp/ml.freeze /tmp/trainer.freeze)" \
    && { [ -z "$missing" ] || { echo "runtime or ML packages changed:" "$missing" >&2; exit 1; }; } \
    && rm -rf /root/.local/lib/python3.13/site-packages/pip \
        /root/.local/lib/python3.13/site-packages/pip-*.dist-info \
        /root/.local/bin/pip /root/.local/bin/pip3 /root/.local/bin/pip3.13 \
    && bash /usr/local/share/op-build/site_delta.sh delta /root/.local /tmp/pre.sha /delta/trainer

# -----------------------------------------------------------------------------
# trainer: the YOLO training worker, the consumer of the gpu_train queue (compose service curation-trainer)
# -----------------------------------------------------------------------------
# A Celery worker (one pool child per run, `--max-tasks-per-child=1`, so GPU memory is released
# when a run ends) that runs the `train` job kind through Ultralytics. The API half is
# src/services/training/jobs.py; this image carries the job runtime (src/tasks/runtime) and the
# database layer (src/db, src/config, src/domain) and no web code. Nothing domain-specific is
# baked in: the dataset, class subset, hyperparameters and augmentation arrive in the run's spec
# (training_runs.spec), and deployment paths and the queue and database URLs arrive as OP_* env vars
# (env.template). Torch, Ultralytics and OpenCV arrive through ml-base, the same layer the ml and
# export images share; GPU access is granted by compose (`deploy.resources.reservations.devices`).
#
# Runtime mounts (docker-compose.yml, profile `training`):
#   /var/lib/openprocessor/training_runs -> Ultralytics run outputs
#   the projects data root               -> run logs and artifacts (storage root `projects`)
#   the export root                      -> frozen dataset exports (read-only)
#
# IMPORTANT: the runs dir must be mounted at the SAME absolute path in this container and in api.
# The trainer records `checkpoint_path` verbatim in the run's progress and manifest, and promote
# resolves that exact string from the API container.
FROM ml-base AS trainer

COPY --from=builder-trainer --chown=appuser:appuser /delta/trainer/ /home/appuser/.local/

RUN mkdir -p /var/lib/openprocessor/training_runs /home/appuser/.config/Ultralytics \
    && chown appuser:appuser /var/lib/openprocessor/training_runs /home/appuser/.config \
        /home/appuser/.config/Ultralytics

ENV PYTHONPATH=/app

ENV YOLO_CONFIG_DIR=/home/appuser/.config/Ultralytics \
    OP_TRAIN_RUNS_ROOT=/var/lib/openprocessor/training_runs

# Flat module layout: /app is on PYTHONPATH, so `celery -A celery_tasks:app` resolves
# celery_tasks.py and its siblings as top-level modules.
COPY --chown=appuser:appuser docker/trainer/*.py ./
# The job runtime and what it imports; no web or service code
# (tests/trainer/test_runtime_import_minimal.py). `src` is a namespace package: no top __init__.
COPY --chown=appuser:appuser src/tasks/__init__.py ./src/tasks/__init__.py
COPY --chown=appuser:appuser src/tasks/runtime/ ./src/tasks/runtime/
COPY --chown=appuser:appuser src/clients/__init__.py ./src/clients/__init__.py
COPY --chown=appuser:appuser src/clients/s3_client.py ./src/clients/s3_client.py
COPY --chown=appuser:appuser src/clients/storage/ ./src/clients/storage/
COPY --chown=appuser:appuser src/db/ ./src/db/
COPY --chown=appuser:appuser src/config/ ./src/config/
COPY --chown=appuser:appuser src/domain/ ./src/domain/
# The wire models the database layer imports (src/db/models/phone.py).
COPY --chown=appuser:appuser src/schemas/ ./src/schemas/
# src/domain/accepted_formats.py reads this table at import.
COPY --chown=appuser:appuser examples/formats/ ./examples/formats/
COPY --chown=appuser:appuser src/utils/ ./src/utils/
# The augmentation preset catalog is shared with the API (which validates and
# serves it); copied flat so augment.py imports it as a top-level module.
COPY --chown=appuser:appuser src/services/training/augmentation_presets.py ./augmentation_presets.py

USER appuser

LABEL org.opencontainers.image.title="OpenProcessor Curation Trainer" \
      org.opencontainers.image.description="YOLO training worker for the gpu_train job queue" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor"

# Healthy while the worker answers a control ping on its own node name.
HEALTHCHECK --interval=60s --timeout=15s --start-period=60s --retries=3 \
    CMD ["sh", "-c", "celery -A celery_tasks:app inspect ping --timeout 10 -d \"celery@$(hostname)\" > /dev/null || exit 1"]

# Concurrency 1 and a fresh child per run: a run holds the card and releases its memory on exit.
ENTRYPOINT ["celery", "-A", "celery_tasks:app", "worker", "-Q", "gpu_train", "--pool=prefork", "--concurrency=1", "--max-tasks-per-child=1"]

# Build identity: see the export target. Read by job_manifest.build_lineage() as
# code_versions.trainer_sha (preferred over the API's submit-time trainer_image_revision
# observation, since this is the image actually running the code).
ARG OP_BUILD_SHA=""
ENV OP_BUILD_SHA=${OP_BUILD_SHA}
LABEL org.opencontainers.image.revision=${OP_BUILD_SHA}

# The installed Ultralytics is the PyPI release of every image (requirements-ml.txt, through
# ml-base). This SHA is the commit of that release's tag: it names the training recipe, not the
# installed bytes, and every run's manifest records it under code_versions.ultralytics_sha, so it
# is an ENV and readable at run time (`os.environ['ULTRALYTICS_SHA']`); an ARG alone is not.
# ULTRALYTICS_VERSION=8.4.220
# SHA of tag v8.4.220 (`gh api repos/ultralytics/ultralytics/commits/v8.4.220 --jq .sha`).
ARG ULTRALYTICS_SHA=b62088e5cd032d92de9476ac84a00013b8da9256
ENV ULTRALYTICS_SHA=${ULTRALYTICS_SHA}

# -----------------------------------------------------------------------------
# builder-render: Beat This! and torchaudio on top of the ML set
# -----------------------------------------------------------------------------
# Beat This! imports torchaudio at module level (MelSpectrogram) and no torchaudio matches torch 2.15;
# torchaudio 2.11.1 is pure Python with no ABI tie to torch, so the ML layer's CUDA torch serves the
# beat analysis and the render image adds only the extras (docs/research/image_slim_note.md, question 5).
FROM builder-ml AS builder-render

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

COPY docker/library-render/requirements.txt render-requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip bash /usr/local/share/op-build/site_delta.sh snapshot /root/.local /tmp/pre.sha \
    && pip install --user --no-warn-script-location \
        -c /tmp/ml.freeze \
        -r render-requirements.txt \
    && pip freeze --user | LC_ALL=C sort > /tmp/render.freeze \
    && missing="$(LC_ALL=C comm -23 /tmp/ml.freeze /tmp/render.freeze)" \
    && { [ -z "$missing" ] || { echo "runtime or ML packages changed:" "$missing" >&2; exit 1; }; } \
    && rm -rf /root/.local/lib/python3.13/site-packages/pip \
        /root/.local/lib/python3.13/site-packages/pip-*.dist-info \
        /root/.local/bin/pip /root/.local/bin/pip3 /root/.local/bin/pip3.13 \
    && bash /usr/local/share/op-build/site_delta.sh delta /root/.local /tmp/pre.sha /delta/render

# -----------------------------------------------------------------------------
# weights: the Beat This! checkpoint, checked against its pinned hash (never reaches an image as a stage)
# -----------------------------------------------------------------------------
FROM base AS weights

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# SHA-256 of final0.ckpt (81,058,141 bytes) fetched from BEAT_THIS_CHECKPOINT_URL, the checkpoint
# link of the Beat This! README, "Pretrained models" (https://github.com/CPJKU/beat_this).
# Hash read 2026-11-25. The build stops on any other content; a new checkpoint is a deliberate edit.
# An empty value (--build-arg BEAT_THIS_CHECKPOINT_SHA256=) fails the build too.
ARG BEAT_THIS_CHECKPOINT_SHA256=8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331
ARG BEAT_THIS_CHECKPOINT_URL=https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt
RUN test -n "${BEAT_THIS_CHECKPOINT_SHA256}" \
    || { echo "set --build-arg BEAT_THIS_CHECKPOINT_SHA256 to the sha256 of final0.ckpt" >&2; exit 1; }; \
    mkdir -p /out \
    && curl -fsSL --max-time 900 -o /out/final0.ckpt "${BEAT_THIS_CHECKPOINT_URL}" \
    && echo "${BEAT_THIS_CHECKPOINT_SHA256}  /out/final0.ckpt" | sha256sum -c -

# -----------------------------------------------------------------------------
# render: the library render worker (compose service library-render, profile render, queue media_render)
# -----------------------------------------------------------------------------
# Renders a memory's slideshow to an MP4 (an FFmpeg filtergraph over files the engine cut) and analyses
# the beats of a music track (Beat This!, on the CPU). It builds on ml-base for torch, so it shares those
# layers with the ml and export images, and takes the one jellyfin-ffmpeg of the ffmpeg-base stage (the
# api image carries it too), a separate program run as a child process and never linked (GPL-3.0
# section 6: the licence text is shipped at /usr/share/doc/media/ and the source is the tag named in
# the labels). The build is GPL and never
# `--enable-nonfree` (tests/docker/test_render_image_licence.py). The worker reads the local checkpoint
# and never downloads at run time.
FROM ml-base AS render

COPY --from=builder-render --chown=appuser:appuser /delta/render/ /home/appuser/.local/
COPY --from=ffmpeg-base /ffmpeg /opt/ffmpeg/ffmpeg
COPY --from=ffmpeg-base /COPYING.GPLv3 /usr/share/doc/media/COPYING.GPLv3
COPY --from=weights --chown=appuser:appuser /out/final0.ckpt /opt/beat_this/final0.ckpt
COPY --chown=appuser:appuser src/ ./src/
# src/domain/accepted_formats.py reads this table at import.
COPY --chown=appuser:appuser examples/formats/ ./examples/formats/
# The Celery pool healthcheck the compose service runs.
COPY --chown=appuser:appuser scripts/healthcheck/ ./scripts/healthcheck/

USER appuser

ENV PYTHONPATH=/app

# A build that cannot import the Celery app and every task module is refused here, not at the first job.
RUN OP_QUEUE_URL=redis://valkey:6379/0 python -c "import importlib, src.tasks.app as a; [importlib.import_module(m) for m in a.TASK_MODULES]"

# Healthy while the worker answers a control ping on its own node name (compose passes the command).
HEALTHCHECK --interval=60s --timeout=15s --start-period=60s --retries=3 \
    CMD ["python", "/app/scripts/healthcheck/celery_pool_healthcheck.py", "media_render"]

CMD ["celery", "-A", "src.tasks.app", "worker", "-Q", "media_render", "-c", "1", "--max-tasks-per-child=20", "--hostname", "media_render@%h", "-E"]

LABEL org.opencontainers.image.title="OpenProcessor Library Render Worker" \
      org.opencontainers.image.description="Slideshow render and music beat analysis worker (media_render queue); bundles jellyfin-ffmpeg 8.1.3-2 (GPL-3.0-or-later, no nonfree), source https://github.com/jellyfin/jellyfin-ffmpeg/tree/v8.1.3-2; Beat This! (MIT)" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later AND GPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor"
# Build identity: see the export target.
ARG OP_BUILD_SHA=""
ENV OP_BUILD_SHA=${OP_BUILD_SHA}
LABEL org.opencontainers.image.revision=${OP_BUILD_SHA}

# -----------------------------------------------------------------------------
# op-print-build: the print program (engine/crates/op_print): a print PDF writer and a JPEG tagger
# -----------------------------------------------------------------------------
# One Rust binary and its assets (the Noto fonts and two ICC profiles with their licence files), built
# the way docker/op-server/Dockerfile builds op-server: the pinned Rust image and the same cargo cache
# mounts. The files are laid out under /out with their final owner-by-default (root) and modes, so the
# api stage copies one tree: the binary and the assets are read-only to the app user.
FROM rust:1.100.0-slim-trixie@sha256:3b199fd6db7d709274df56565b8f4003f9e30d7bfcff9d53148c86053b7855e2 AS op-print-build

ENV RUSTUP_TOOLCHAIN=1.100.0

WORKDIR /repo
COPY engine /repo/engine
# Two cache mounts (Dockerfile reference, "RUN --mount=type=cache": id, sharing; the mount options take
# ARG expansion): the registry (one per image: cargo locks it with a file outside the mount, so
# two builds must not write one registry at once, and one shared locked mount makes the images wait for each
# other) and the target dir. Cargo rebuilds by file mtime and COPY keeps the checkout's mtimes, so ONE target dir shared by
# several checkouts reused newer artifacts in an older one (unresolved import op_media::motion_photo).
# The target cache id therefore carries CARGO_CACHE_SCOPE, one value per build line (compose build.args,
# the bake sets it to the integration branch); two checkouts never share it. sharing=locked: one build at a time.
# The RUN first touches every input under /repo (the target mount excepted) so the workspace crates always
# rebuild and only registry crates come from the cache: cargo freshness is by mtime and a `git archive` export
# has commit-time mtimes (the reason is written out in docker/frame-engine/Dockerfile).
ARG CARGO_CACHE_SCOPE=default
RUN --mount=type=cache,id=cargo-registry-op-print,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,id=cargo-target-${CARGO_CACHE_SCOPE}-op-print,target=/repo/engine/target,sharing=locked \
    find /repo -path /repo/engine/target -prune -o -type f -exec touch {} + \
    && cargo build --release --locked --manifest-path engine/Cargo.toml -p op_print \
    && install -D -m 0755 engine/target/release/op-print /out/usr/local/bin/op-print \
    && install -D -m 0644 -t /out/usr/local/share/op-print/fonts engine/crates/op_print/assets/fonts/*.ttf engine/crates/op_print/assets/fonts/OFL.txt \
    && install -D -m 0644 -t /out/usr/local/share/op-print/profiles engine/crates/op_print/assets/profiles/*.icc engine/crates/op_print/assets/profiles/*.txt

# -----------------------------------------------------------------------------
# op-server-build: the Rust front (engine/crates/op_server), run as a member of the combined container
# -----------------------------------------------------------------------------
# The same source and the same flags as docker/op-server/Dockerfile, which builds the slim front image of the
# scale layout; the two Dockerfiles keep their own cargo caches (a COPY --from across Dockerfiles would need
# bake or a pushed image, and the release script builds each image with a plain `docker build`). It takes the
# same two inputs that file takes: the table of accepted file types, and the contract files the binary embeds,
# from the named build context `contracts_json` (the root .dockerignore keeps contracts/ out of the main
# context; hadolint cannot know a build context).
FROM rust:1.100.0-slim-trixie@sha256:3b199fd6db7d709274df56565b8f4003f9e30d7bfcff9d53148c86053b7855e2 AS op-server-build

ENV RUSTUP_TOOLCHAIN=1.100.0

WORKDIR /repo
COPY engine /repo/engine
COPY examples/formats/accepted.tsv /repo/examples/formats/accepted.tsv
# hadolint ignore=DL3022
COPY --from=contracts_json retired_env.json /repo/contracts/json/retired_env.json
# hadolint ignore=DL3022
COPY --from=contracts_json quicktime_time_rules.json /repo/contracts/json/quicktime_time_rules.json
# hadolint ignore=DL3022
COPY --from=contracts_json maintenance_file.json /repo/contracts/json/maintenance_file.json
# The cache mounts and the source touch as in op-print-build above: the registry, and a target dir per build
# line (CARGO_CACHE_SCOPE).
# libraw_sys (op_media reads a camera RAW's develop size, engine/crates/op_media/src/raw_size.rs) compiles the
# vendored LibRaw C++ sources with cc-rs, which needs a C++ compiler; the slim Rust image ships only the C one.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

ARG CARGO_CACHE_SCOPE=default
RUN --mount=type=cache,id=cargo-registry-op-server-api,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,id=cargo-target-${CARGO_CACHE_SCOPE}-op-server-api,target=/repo/engine/target,sharing=locked \
    find /repo -path /repo/engine/target -prune -o -type f -exec touch {} + \
    && cargo build --release --locked --manifest-path engine/Cargo.toml -p op_server \
    && install -D -m 0755 engine/target/release/op-server /out/usr/local/bin/op-server

# -----------------------------------------------------------------------------
# s6-fetch: the pinned s6-overlay release (never reaches an image by itself)
# -----------------------------------------------------------------------------
# s6-overlay 3.2.3.2 (ISC), the supervisor (PID 1) of the home layout's combined container: it starts the front,
# uvicorn, the Celery workers and the beat in order, restarts a member that dies and stops them in reverse order
# (docs/design/v080_rust/07_deployment_layouts_plan.md section 3):
# https://github.com/just-containers/s6-overlay/blob/v3.2.3.2/README.md
# The two tarballs of the release, the scripts and the x86_64 binaries, each pinned by the digest of the
# release's own .sha256 file. ADD --checksum fails the build when a byte differs
# (https://docs.docker.com/reference/dockerfile/#add---checksum) and ADD does not unpack a remote file that is
# not a tar archive it was told to, so tar unpacks them; python:slim has no xz, so the stage installs xz-utils.
# The "symlinks" tarballs are not installed: the scripts name /command/... by absolute path.
FROM builder AS s6-fetch

ARG S6_OVERLAY_VERSION=3.2.3.2
ADD --checksum=sha256:5379750ed30a84bbd2e2dd74847ba6b5bd29cd0b2e3ea2ec58049b57eb2eda12 \
    https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-noarch.tar.xz \
    /tmp/s6-overlay-noarch.tar.xz
ADD --checksum=sha256:e6befcc96a437a3831386ecfc51808c5d3e939dc5fe3c02ae9284599e8aa2408 \
    https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-x86_64.tar.xz \
    /tmp/s6-overlay-x86_64.tar.xz
RUN apt-get update \
    && apt-get install -y --no-install-recommends xz-utils \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir /out \
    && tar -C /out -Jxpf /tmp/s6-overlay-noarch.tar.xz \
    && tar -C /out -Jxpf /tmp/s6-overlay-x86_64.tar.xz

# -----------------------------------------------------------------------------
# api: the FastAPI service and the curation workers (keep this the LAST stage)
# -----------------------------------------------------------------------------
# docker-compose.yml overrides CMD with environment-specific worker counts.
FROM runtime-base AS api

# restic (BSD-2-Clause), the backup engine; root-owned, mode 0755, started only by src/clients/restic.py.
COPY --from=restic-build --chown=root:root --chmod=0755 /out/restic /usr/local/bin/restic
# ffmpeg (GPL-3.0) is a separate program in this image, run as a child process by the media workers and
# never linked: the Python code binds no ffmpeg library. GPL-3.0 section 6: the licence text is shipped at
# /usr/share/doc/media/ and the source is the tag named in the labels. ffprobe, from the same build, is run
# the same way by the video burn-in (src/services/privacy/video_burn/probe.py).
COPY --from=ffmpeg-base /ffmpeg /opt/ffmpeg/ffmpeg
COPY --from=ffmpeg-base /ffprobe /opt/ffmpeg/ffprobe
COPY --from=ffmpeg-base /COPYING.GPLv3 /usr/share/doc/media/COPYING.GPLv3
COPY --from=builder --chown=appuser:appuser /build/clip-tokenizer /opt/clip-tokenizer
# The print program and its fonts and profiles, built above. No --chown: root owns them, so the app user
# runs them and cannot replace them (tests/compose/test_image_policy.py).
COPY --from=op-print-build /out/ /
# The Rust front, run by s6 as a member of the home layout's combined container (its own image is
# openprocessor-server, the scale layout's slim front). Root-owned, like op-print.
COPY --from=op-server-build /out/ /
# s6-overlay (ISC, ATTRIBUTION.md): /init, /command and /package; root-owned. Nothing starts it here: the image has
# no ENTRYPOINT, a plain `docker run` starts what it always did, and the home overlay sets `entrypoint: ["/init"]`.
COPY --from=s6-fetch /out/ /
# The members of the combined container: s6-rc source folders, the user bundle's contents and the shell library
# of their scripts (docker/app/). Copied folder by folder into what the s6-overlay tarball made under
# /etc/s6-overlay, never over a folder the tarball fills itself (its user-bundles.d/user/type), so every file under
# these roots is ours and the image audit can compare them with git.
COPY docker/app/s6-rc.d/ /etc/s6-overlay/s6-rc.d/
COPY docker/app/user-bundles.d/user/contents.d/ /etc/s6-overlay/user-bundles.d/user/contents.d/
COPY docker/app/lib/ /etc/s6-overlay/lib/
COPY --chown=appuser:appuser src/ ./src/
# Only what runs inside the container: the curation workers and the CLIs operators run with
# `docker compose exec api-py python -m scripts.curation...`, the public COCO sample fetcher, and
# the shell libraries the API container sources (config.sh and what it sources).
# tests/test_dockerfile_hygiene.py checks this set against the imports.
COPY --chown=appuser:appuser scripts/curation/ ./scripts/curation/
# Run by compose services of this image: db-migrate (scripts.db.migrate reads alembic.ini),
# the Celery pool healthcheck and the Flower config. tests/test_dockerfile_hygiene.py derives
# this set from docker-compose.yml.
COPY --chown=appuser:appuser scripts/db/ ./scripts/db/
# `./openprocessor user service-keys` runs scripts.admin.service_keys in this image: there is no source mount in production.
COPY --chown=appuser:appuser scripts/admin/ ./scripts/admin/
COPY --chown=appuser:appuser scripts/healthcheck/ ./scripts/healthcheck/
COPY --chown=appuser:appuser scripts/flower/ ./scripts/flower/
COPY --chown=appuser:appuser alembic.ini ./alembic.ini
# `./openprocessor backup restore --offline` runs scripts.backup.restore in backup-worker.
COPY --chown=appuser:appuser scripts/backup/ ./scripts/backup/
# `openprocessor storage move` runs this in the image.
COPY --chown=appuser:appuser scripts/storage/ ./scripts/storage/
COPY --chown=appuser:appuser scripts/datasets/ ./scripts/datasets/
# The set-V crafted-file builder in scripts/datasets imports the evaluation file writers (tests/test_dockerfile_hygiene.py
# derives this from the imports).
COPY --chown=appuser:appuser scripts/bench/_eval_sets_ch9.py scripts/bench/_eval_sets_edited.py scripts/bench/_eval_sets_media.py \
     ./scripts/bench/
# `openprocessor places install` (and the installer) fetch and load the GeoNames place data here.
COPY --chown=appuser:appuser scripts/library/install_places.py scripts/library/fetch_geonames.py ./scripts/library/
# `openprocessor faces purge`, `ocr purge` and `plate-text purge` run these in this image.
COPY --chown=appuser:appuser scripts/purge_face_data.py scripts/purge_text_data.py \
    scripts/purge_plate_text.py ./scripts/
COPY --chown=appuser:appuser scripts/lib/api_auth.py scripts/lib/api_auth_httpx.py scripts/lib/colors.sh scripts/lib/config.sh scripts/lib/config_models.sh \
     scripts/lib/env_generator.sh scripts/lib/gpu.sh \
     scripts/lib/footprint.sh scripts/lib/host_sizing.sh \
     scripts/lib/engine_answer.py scripts/lib/ffmpeg_run.py scripts/lib/skip_stages.py ./scripts/lib/
# GET /curation/about/license and /about/notices serve these two files (src/services/about.py).
COPY --chown=appuser:appuser VERSION LICENSE ATTRIBUTION.md ./
COPY --chown=appuser:appuser config_templates/ ./config_templates/
# docker-compose.yml is deploy-safe (no bind mount of ./examples), so the examples are baked in
# or the region profile and prompt pack templates under /app/examples 404 in an installed
# (non-checkout) deployment. deploy/compose/docker-compose.dev.yml still bind-mounts it for hot-reload.
COPY --chown=appuser:appuser examples/ ./examples/

# Celery puts the working directory on sys.path only while importing the app; jobs import `scripts.*` later.
ENV PYTHONPATH=/app

# The two media workers mount a named volume here (CUDA_CACHE_PATH, the driver's compiled filter kernels);
# a new volume takes the ownership of this folder, so appuser can write it
# (https://docs.docker.com/engine/storage/volumes/#populate-a-volume-using-a-container).
RUN mkdir -p /home/appuser/.nv/ComputeCache && chown -R appuser:appuser /home/appuser/.nv

USER appuser

EXPOSE 8000

# /live = process liveness only. /ready probes dependencies (the frame
# engine, the database) and returns 503 while any is down -- gating the container's
# health on it would mark api unhealthy (and cascade via
# depends_on: service_healthy) whenever a *downstream* dep degrades.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD ["sh", "-c", "curl -f http://localhost:8000/live || exit 1"]

# Production defaults (uvicorn takes its worker count from WEB_CONCURRENCY, else 1; docker-compose.yml sets it)
CMD ["uvicorn", "src.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--loop", "uvloop", \
     "--http", "httptools", \
     "--backlog", "4096", \
     "--limit-concurrency", "512", \
     "--timeout-keep-alive", "75", \
     "--timeout-graceful-shutdown", "30", \
     "--access-log", \
     "--log-level", "info"]

LABEL org.opencontainers.image.title="OpenProcessor FastAPI Service" \
      org.opencontainers.image.description="Visual AI API with object detection, face recognition, embeddings, and OCR; bundles jellyfin-ffmpeg 8.1.3-2 (GPL-3.0-or-later), source https://github.com/jellyfin/jellyfin-ffmpeg/tree/v8.1.3-2" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.authors="OpenProcessor Contributors" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later AND GPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor" \
      org.opencontainers.image.documentation="https://github.com/davidamacey/OpenProcessor/blob/main/README.md"
# Build identity: the commit this image was built from, baked in so every manifest's
# code_versions.api_sha reflects the running image rather than a dev checkout's live
# `git rev-parse` fallback (docker-compose.yml passes this as a build arg; empty stays
# "unknown" via _code_sha()). A runtime OP_BUILD_SHA still overrides -- see env.template.
ARG OP_BUILD_SHA=""
ENV OP_BUILD_SHA=${OP_BUILD_SHA}
LABEL org.opencontainers.image.revision=${OP_BUILD_SHA}
# The release and the build time the About dialog shows (GET /curation/about); the release script
# passes both, a plain `docker build` leaves them empty and the dialog reports the VERSION file.
ARG OP_BUILD_VERSION=""
ARG OP_BUILD_DATE=""
ENV OP_BUILD_VERSION=${OP_BUILD_VERSION} \
    OP_BUILD_DATE=${OP_BUILD_DATE}
LABEL org.opencontainers.image.version=${OP_BUILD_VERSION} \
      org.opencontainers.image.created=${OP_BUILD_DATE}
