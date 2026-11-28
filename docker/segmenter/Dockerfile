# =============================================================================
# OpenProcessor segmenter — promptable segmentation service (SAM 3).
# =============================================================================
# Serves the detection cascade's segmenter leg: the worker
# (scripts/curation/worker/client.py) POSTs a crop + a text prompt and
# gets candidate boxes back. See ./README.md for the wire contract,
# tuning knobs and GPU sizing, and ./NOTICE for attribution.
#
# Build:
#   docker compose --profile segmenter build segmenter
#   docker compose --profile segmenter build \
#     --build-arg SAM3_SHA=<sha> segmenter      # re-pin upstream SAM 3
#
# Run (needs a GPU and a HuggingFace token for the gated weights):
#   OP_SEGMENTER_URL=http://segmenter:8000 \
#     docker compose --profile curation --profile segmenter up -d
# =============================================================================

# -- Stage 1: fetch upstream SAM 3 ------------------------------------------
# Isolated so neither git nor the clone's history reaches the runtime
# image. Pinned to an upstream commit (upstream publishes no releases);
# pass --build-arg SAM3_SHA=<sha> to move the pin deliberately.
FROM alpine/git:v2.54.1@sha256:29cff25811f790b9f72fc266bf8009a5a911714c0e03c31c47339c50909d9aef AS sam3-src

ARG SAM3_SHA=f1647e8d0c1d280991f4d1b7d974c2704537fe66
WORKDIR /src
RUN git clone https://github.com/facebookresearch/sam3.git sam3
WORKDIR /src/sam3
RUN git checkout "$SAM3_SHA" && rm -rf .git

# -- Stage 2: build the Python environment ------------------------------------
# Wheels resolve into a relocatable --user tree here; the runtime stage copies only that tree, so
# neither pip's cache nor the SAM 3 source checkout reaches the final image. gcc/g++ are present
# so a dependency without a wheel can still compile.
# This base is Ubuntu 24.04 with a PEP 668 system Python (older bases used conda), so pip
# refuses to install without PIP_BREAK_SYSTEM_PACKAGES. Its torch lives in the system
# site-packages, which a --user install resolves against.
FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5 AS builder

ENV PIP_BREAK_SYSTEM_PACKAGES=1

# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt

# These four are deleted from the base's system site in the runtime stage, so they must exist in the
# user site even when the base already ships the pinned version (pip would skip them as satisfied).
RUN --mount=type=cache,target=/root/.cache/pip grep -E '^(pillow|certifi|filelock|dnspython)==' /tmp/requirements.txt > /tmp/shadow.txt \
    && pip install --user --no-warn-script-location --no-deps --ignore-installed -r /tmp/shadow.txt

# The exact set first, so SAM 3's own looser requirements find them already satisfied. Both come
# before the SAM 3 source is copied: a new SAM3_SHA then reinstalls only SAM 3.
RUN --mount=type=cache,target=/root/.cache/pip pip install --user --no-warn-script-location -r /tmp/requirements.txt

COPY --from=sam3-src /src/sam3 /opt/sam3
RUN --mount=type=cache,target=/root/.cache/pip pip install --user --no-warn-script-location /opt/sam3 \
    && rm -rf /root/.local/lib/python3.12/site-packages/pip \
        /root/.local/lib/python3.12/site-packages/pip-*.dist-info \
        /root/.local/bin/pip /root/.local/bin/pip3 /root/.local/bin/pip3.12

# -- Stage 3: runtime --------------------------------------------------------
# No -slim base is available for a CUDA + cuDNN + PyTorch runtime; this
# is the smallest official image that carries the stack the model needs.
FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5

LABEL org.opencontainers.image.title="OpenProcessor Segmenter" \
      org.opencontainers.image.description="Promptable segmentation (SAM 3) for the detection cascade" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor"

# Cache key for the OS package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs the upgrade; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
# libgl1/libglib: OpenCV runtime. gcc/g++: torch.compile's inductor
# backend builds C extensions on the first call, so SEGMENTER_COMPILE=1
# fails with "Failed to find C compiler" without them.
# hadolint ignore=DL3008
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# The base's system python lags security fixes the scans fail on. The builder stage installs the
# fixed pillow, certifi, filelock and dnspython into the user site (which shadows the system
# site), so the base's stale copies are deleted here rather than upgraded: no pip runs in this
# stage. uv, which nothing here runs, goes too, and so does every pip so no package manager is
# left at run time.
RUN rm -rf /usr/local/lib/python3.12/dist-packages/pip \
        /usr/local/lib/python3.12/dist-packages/pip-*.dist-info \
        /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.12 \
        /usr/lib/python3/dist-packages/pip /usr/lib/python3/dist-packages/pip-*.dist-info \
        /usr/bin/pip /usr/bin/pip3 /usr/local/bin/uv /usr/local/bin/uvx \
    && site=/usr/local/lib/python3.12/dist-packages \
    && rm -rf "$site"/PIL "$site"/pillow-*.dist-info "$site"/pillow.libs \
        "$site"/certifi "$site"/certifi-*.dist-info "$site"/filelock "$site"/filelock-*.dist-info \
        "$site"/dns "$site"/dnspython-*.dist-info "$site"/uv "$site"/uv-*.dist-info

# Ubuntu 24.04 bases ship an `ubuntu` user at uid 1000; appuser must own that
# uid to read the host-owned HF cache bind mount. No-op on bases without it.
RUN if getent passwd ubuntu >/dev/null; then userdel -r ubuntu; fi && \
    groupadd -r appuser && \
    useradd -r -g appuser -G video -u 1000 -m -s /bin/bash appuser && \
    mkdir -p /app /home/appuser/.cache && \
    chown -R appuser:appuser /app /home/appuser/.cache

WORKDIR /app
COPY --from=builder --chown=appuser:appuser /root/.local /home/appuser/.local
COPY --chown=appuser:appuser main.py sam3_backend.py /app/
# SAM License 1(b)(i): a copy of the licence travels with the SAM Materials.
COPY --from=sam3-src /src/sam3/LICENSE /usr/share/licenses/sam3/LICENSE

ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SEGMENTER_DEVICE=cuda:0 \
    SEGMENTER_LISTEN_PORT=8000 \
    SEGMENTER_LOG_LEVEL=info \
    HF_HOME=/home/appuser/.cache/huggingface \
    TORCH_HOME=/home/appuser/.cache/torch

USER appuser

EXPOSE 8000

# Long start period: the first boot downloads weights and builds the
# processor pool. /health answers 200 with loaded=false while that runs,
# so probe the flag, not just the socket.
HEALTHCHECK --interval=30s --timeout=10s --start-period=600s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if b'\"loaded\":true' in urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).read() else 1)"]

CMD ["python", "main.py"]
