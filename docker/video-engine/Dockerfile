# syntax=docker/dockerfile:1
# =============================================================================
# OpenProcessor video engine (C++ on DeepStream 9.2 Service Maker; chapter 14).
# =============================================================================
# Built locally only, never pushed (DeepStream licence; docs/research/video_engine.md). From the
# repository root, with the engine source as a named context:
#
#   docker build -f docker/video-engine/Dockerfile \
#     --build-context engine_src=native/video_engine --target <build|test|runtime> \
#     -t op-video-engine-<stage>:<tag> docker/video-engine
#
# Stages (names fixed; the runtime stage copies exactly the /out/ paths below):
#   build    CMake build of the engine on the stock DeepStream image, clang-tidy on, installed
#            under /out/: /out/bin/video_engine, /out/bin/video_engine_batch,
#            /out/lib/libop_video_parsers.so, /out/configs/
#   test     ctest over the build (GoogleTest; no GPU: no test binary needs the driver)
#   runtime  the pinned base with the artifacts of `build`
#
# The base is NVIDIA's DeepStream 9.2 image, published on GHCR only, pinned by digest (read
# 2026-12-01; DS 9.2.0, CUDA 13.2, TensorRT 10.16.0.72, Ubuntu 24.04):
# https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_docker_containers.html
# Never run `gst-inspect` during a build: it would write a registry without the GPU elements.
ARG DS_BASE=ghcr.io/nvidia/deepstream:9.2-triton-multiarch@sha256:9f4c1d3d31a553bb4bb8a11bd45b285dd8a66fcf29cdb25787fd4ceb04284706

# -- build ----------------------------------------------------------------------------------------
FROM ${DS_BASE} AS build

# GoogleTest and clang-tidy from Ubuntu 24.04 (noble), the build stage only.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libgtest-dev=1.14.0-1 \
       clang-tidy-18=1:18.1.3-1ubuntu1 \
    && rm -rf /var/lib/apt/lists/*

# The source comes from the named build context `engine_src` (hadolint cannot know a build
# context, so it reads the name as an unknown stage).
# hadolint ignore=DL3022
COPY --from=engine_src . /src
# The image's PATH finds Triton's protoc first; the Ubuntu one matches libprotobuf-dev 3.21.12.
RUN cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/out \
       -DProtobuf_PROTOC_EXECUTABLE=/usr/bin/protoc -DOP_VE_CLANG_TIDY=ON \
    && cmake --build /build -j"$(nproc)" \
    && cmake --install /build

# -- test -----------------------------------------------------------------------------------------
FROM build AS test
RUN ctest --test-dir /build --output-on-failure

# -- runtime (lane L-VE1b completes it: user, registry, entrypoint) -------------------------------
FROM ${DS_BASE} AS runtime
COPY --from=build /out/bin/video_engine /opt/openprocessor/video-engine/bin/video_engine
COPY --from=build /out/lib/libop_video_parsers.so /opt/openprocessor/video-engine/lib/libop_video_parsers.so
COPY --from=build /out/configs/ /opt/openprocessor/video-engine/configs/
