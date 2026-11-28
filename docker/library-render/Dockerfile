# =============================================================================
# Library render worker: the consumer of the `media_render` queue
# =============================================================================
# Renders a memory's slideshow to an MP4 (FFmpeg filtergraph over files the engine cut) and
# analyses the beats of a music track (Beat This!, CPU PyTorch). Optional: compose profile
# `render` (docker-compose.yml). It is built from the repository root:
#   docker build -f docker/library-render/Dockerfile .
#
# What it installs: the API's requirements.txt without its two CUDA PyTorch pins (torch and
# torchvision), then docker/library-render/requirements.txt, which adds the CPU build of PyTorch
# and Beat This!. torch 2.15 has no matching torchaudio on the PyTorch CPU index, so the CPU
# build is the newest torch/torchaudio/torchvision set that does (2.11 / 2.11 / 0.26).
#
# FFmpeg is the distribution's (Debian trixie, 7.1: `-/filter_complex` needs 7.0). It is a child
# process, never linked into Python. Its build is GPL (libx264) and never `--enable-nonfree`
# (tests/docker/test_render_image_licence.py). It is linked into /opt/ffmpeg/ffmpeg, the path
# every ffmpeg run of the product uses (src/services/library/video/ffmpeg.py).
#
# The Beat This! checkpoint (MIT, like the code) is fetched once at build time and checked against
# BEAT_THIS_CHECKPOINT_SHA256; the worker reads the local file and never downloads at run time.
# The hash is pinned below as the ARG default, so build_and_publish.sh builds it with no extra argument;
# an empty value (--build-arg BEAT_THIS_CHECKPOINT_SHA256=) or a file that does not match fails the build.
# Beat This! README, "Pretrained models": https://github.com/CPJKU/beat_this

# -----------------------------------------------------------------------------
# builder: the Python packages, with compilers (never reaches the image)
# -----------------------------------------------------------------------------
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS builder

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
WORKDIR /build

# Cache key for the OS package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs the upgrade; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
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

ARG TORCH_CPU_INDEX=https://download.pytorch.org/whl/cpu

COPY requirements.txt api-requirements.txt
COPY docker/library-render/requirements.txt render-requirements.txt

# One resolution for both files, so pip sees the CPU torch pins when it checks what open-clip-torch
# and timm ask of torch. The PyTorch CPU index is an extra index: every other package comes from PyPI.
RUN --mount=type=cache,target=/root/.cache/pip \
    grep -v -E '^(torch|torchvision)==' api-requirements.txt > api-without-torch.txt \
    && pip install --user --no-warn-script-location \
        --extra-index-url https://pypi.nvidia.com \
        --extra-index-url "${TORCH_CPU_INDEX}" \
        -r api-without-torch.txt \
        -r render-requirements.txt \
    && rm -rf /root/.local/lib/python3.13/site-packages/pip \
        /root/.local/lib/python3.13/site-packages/pip-*.dist-info \
        /root/.local/bin/pip /root/.local/bin/pip3 /root/.local/bin/pip3.13

# -----------------------------------------------------------------------------
# weights: the Beat This! checkpoint, checked against its pinned hash (never reaches the image as a stage)
# -----------------------------------------------------------------------------
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS weights

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG OS_PACKAGES_REFRESH=initial
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# SHA-256 of final0.ckpt (81,058,141 bytes) fetched from BEAT_THIS_CHECKPOINT_URL, the checkpoint
# link of the Beat This! README, "Pretrained models" (https://github.com/CPJKU/beat_this).
# Hash read 2026-11-25. The build stops on any other content; a new checkpoint is a deliberate edit.
ARG BEAT_THIS_CHECKPOINT_SHA256=8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331
ARG BEAT_THIS_CHECKPOINT_URL=https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt
RUN test -n "${BEAT_THIS_CHECKPOINT_SHA256}" \
    || { echo "set --build-arg BEAT_THIS_CHECKPOINT_SHA256 to the sha256 of final0.ckpt" >&2; exit 1; }; \
    mkdir -p /out \
    && curl -fsSL --max-time 900 -o /out/final0.ckpt "${BEAT_THIS_CHECKPOINT_URL}" \
    && echo "${BEAT_THIS_CHECKPOINT_SHA256}  /out/final0.ckpt" | sha256sum -c -

# -----------------------------------------------------------------------------
# runtime
# -----------------------------------------------------------------------------
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

LABEL org.opencontainers.image.title="OpenProcessor Library Render Worker" \
      org.opencontainers.image.description="Slideshow render and music beat analysis worker (media_render queue); distribution FFmpeg (GPL, no nonfree), Beat This! (MIT)" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later AND GPL-2.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor"

ARG OS_PACKAGES_REFRESH=initial
# ffmpeg: the distribution build; util-linux: setpriv, which arms the child's parent-death signal
# (src/services/library/video/ffmpeg.py); libgomp1, libgl1, libglib2.0-0t64, libpq5: what the
# CPU PyTorch, OpenCV and psycopg wheels link against.
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    libgl1 \
    libglib2.0-0t64 \
    libgomp1 \
    libpq5 \
    util-linux \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# No package manager in the runtime image: nothing here installs packages at run time.
RUN rm -rf /usr/local/lib/python3.13/site-packages/pip \
        /usr/local/lib/python3.13/site-packages/pip-*.dist-info \
        /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.13 \
    && mkdir -p /opt/ffmpeg \
    && ln -s /usr/bin/ffmpeg /opt/ffmpeg/ffmpeg

# Non-root user, uid 1000 with the video group, like this repository's other images.
RUN groupadd -r appuser \
    && useradd -r -g appuser -G video -u 1000 -m -s /bin/bash appuser \
    && mkdir -p /app /var/lib/openprocessor /data/store \
    && chown appuser:appuser /app /var/lib/openprocessor /data/store

WORKDIR /app

COPY --from=builder --chown=appuser:appuser /root/.local /home/appuser/.local
COPY --from=weights --chown=appuser:appuser /out/final0.ckpt /opt/beat_this/final0.ckpt
COPY --chown=appuser:appuser src/ ./src/
# The Celery pool healthcheck the compose service runs.
COPY --chown=appuser:appuser scripts/healthcheck/ ./scripts/healthcheck/

ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

USER appuser

# A build that cannot import the Celery app and every task module is refused here, not at the first job.
RUN OP_QUEUE_URL=redis://valkey:6379/0 python -c "import importlib, src.tasks.app as a; [importlib.import_module(m) for m in a.TASK_MODULES]"

# Healthy while the worker answers a control ping on its own node name (compose passes the command).
HEALTHCHECK --interval=60s --timeout=15s --start-period=60s --retries=3 \
    CMD ["python", "/app/scripts/healthcheck/celery_pool_healthcheck.py", "media_render"]

CMD ["celery", "-A", "src.tasks.app", "worker", "-Q", "media_render", "-c", "1", "--max-tasks-per-child=20", "--hostname", "media_render@%h", "-E"]

# Build identity, last so a new commit rewrites only metadata and never a dependency layer.
ARG OP_BUILD_SHA=""
ENV OP_BUILD_SHA=${OP_BUILD_SHA}
LABEL org.opencontainers.image.revision=${OP_BUILD_SHA}
