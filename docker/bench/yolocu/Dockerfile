# The yolo.cu CUDA C arm of the detection speed measurement (plan 00_plan.md section 9, row M6; card P2.3):
# yolo.cu built unchanged from a pinned commit, so the FP16 kernels of `gpu_nn`'s `convmma` area
# (a Rust port of its `k_conv_mma` and `k_attn`) can be timed against the code they came from, and
# against TensorRT, on the same card, model and batch sizes.
#
# This is a scratch measurement image. It is built locally from this file, never pushed, never
# tagged for release and not part of any compose project. yolo.cu is MIT licensed
# (https://github.com/Soju06/yolo.cu, LICENSE kept in /opt/yolo.cu); its sources are not copied
# into this repository, only fetched here at the pinned commit.
#
# Build (network needed once, no GPU needed):
#   docker build -f docker/bench/yolocu/Dockerfile -t op-yolocu-arm:473b87d docker/bench/yolocu
# Measure (GPU 0 or 2, an exclusive window, `docker run --gpus device=N`; the host lock wrapper rules
# of the plan apply). The model folder is made by yolo.cu's own export script on the host or in the
# export image (its `make export MODEL=yolo11s IMGSZ=640` target, needs Ultralytics), mounted at /work/build:
#   docker run --rm --gpus device=0 -v "$PWD/build:/work/build:ro" op-yolocu-arm:473b87d \
#       ./yolocuda bench build/yolo11s 300
# `bench` prints the engine's batch-1 and batch-8 latencies (the engine's batch is the one the
# export was made for: export once per size, 1, 8 and 64). The ACC32 environment variable selects
# the FP32-accumulate path that `convmma` ports; run both, the default (hybrid FP16 window) is
# what yolo.cu reports as its headline. The numbers go in the wave record next to the TensorRT
# and `convmma` rows; the decision rule is the card's: within 1.5x of TensorRT network time at
# batch 8 means the port is the FP16 path, otherwise detection speed is decided at WG.
ARG CUDA_TAG=13.0.0-devel-ubuntu24.04
FROM nvidia/cuda:${CUDA_TAG}@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d

# 8.6: the two RTX A6000 and the RTX 3080 Ti of the host; pass another `-arch` for another card.
ARG ARCH=-arch=sm_86
ARG YOLOCU_REV=473b87da395e339ecaf31986c3aa779278e5b0f6

RUN apt-get update && apt-get install -y --no-install-recommends git make g++ ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/Soju06/yolo.cu.git /opt/yolo.cu \
    && git -C /opt/yolo.cu checkout --detach "${YOLOCU_REV}" \
    && make -C /opt/yolo.cu ARCH="${ARCH}"

# Runs as an unprivileged user: it only reads the model folder and prints timings.
WORKDIR /work
RUN useradd --create-home --uid 10001 bench \
    && ln -s /opt/yolo.cu/yolocuda /work/yolocuda
USER bench
