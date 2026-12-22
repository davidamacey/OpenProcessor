# syntax=docker/dockerfile:1
# =============================================================================
# OpenProcessor video engine (C++ on DeepStream 9.2 Service Maker; chapter 14).
# =============================================================================
# Built locally only, never pushed (DeepStream licence; docs/research/video_engine.md). From the
# repository root, with the engine source as a named context:
#
#   docker build -f docker/video-engine/Dockerfile \
#     --build-context engine_src=engine/video_engine --target <build|test|runtime> \
#     -t op-video-engine-<stage>:<tag> docker/video-engine
#
# Stages (names fixed; the runtime stage copies exactly the /out/ paths below):
#   build    CMake build of the engine on the stock DeepStream image, clang-tidy on, installed
#            under /out/: /out/bin/video_engine, /out/bin/video_engine_batch,
#            /out/lib/libop_video_parsers.so, /out/configs/
#   test-run   ctest over the build (GoogleTest; no GPU: no test binary needs the driver); writes ctest's
#              JUnit file and exit code to /results and never fails the build, so the file always exists
#   test       fails the build when ctest failed: the stage a developer builds (`--target test`)
#   test-results  a stage of only /results (FROM scratch): `--target test-results --output type=local,dest=DIR`
#              exports ctest.xml and ctest.exit to DIR, which is how the test round reads the 127 cases
#              (scripts/test/round.sh, tier video-engine-ctest)
#   runtime  the pinned base with the artifacts of `build`
#
# The base is NVIDIA's DeepStream 9.2 image, published on GHCR only, pinned by digest (read
# 2026-12-01; DS 9.2.0, CUDA 13.2, TensorRT 10.16.0.72, Ubuntu 24.04):
# https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_docker_containers.html
# Never run `gst-inspect` during a build: it would write a registry without the GPU elements.
ARG DS_BASE=ghcr.io/nvidia/deepstream:9.2-triton-multiarch@sha256:9f4c1d3d31a553bb4bb8a11bd45b285dd8a66fcf29cdb25787fd4ceb04284706

# -- build ----------------------------------------------------------------------------------------
FROM ${DS_BASE} AS build

# GoogleTest, clang-tidy and prometheus-cpp (the metrics endpoint; its dev package pulls libcurl4-openssl-dev,
# which replaces the base's libcurl4-gnutls-dev, unused here) from Ubuntu 24.04 (noble), the build stage only.
# The dev package is `prometheus-cpp-dev` 1.0.2, the noble archive's version (checked 2026-12-02).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libgtest-dev=1.14.0-1 \
       clang-tidy-18=1:18.1.3-1ubuntu1 \
       prometheus-cpp-dev=1.0.2-2build2 \
    && rm -rf /var/lib/apt/lists/*

# The source comes from the named build context `engine_src` (hadolint cannot know a build
# context, so it reads the name as an unknown stage).
# hadolint ignore=DL3022
COPY --from=engine_src . /src
# The image's PATH finds the base image's own protoc first; the Ubuntu one matches libprotobuf-dev 3.21.12.
# libnvbufsurface needs libcuda.so.1 at link time and a build has no driver: ld finds CUDA's stub under
# that name in a throwaway folder (-rpath-link is link-time only; the stub never reaches the binary).
RUN mkdir /tmp/cuda-link-stub \
    && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cuda-link-stub/libcuda.so.1 \
    && cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/out \
       -DProtobuf_PROTOC_EXECUTABLE=/usr/bin/protoc -DOP_VE_CLANG_TIDY=ON \
       -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/tmp/cuda-link-stub \
    && cmake --build /build -j"$(nproc)" \
    && cmake --install /build

# -- test -----------------------------------------------------------------------------------------
# Multi-stage targets and the exporter that writes a stage's files to a folder:
# https://docs.docker.com/build/building/multi-stage/ and https://docs.docker.com/build/exporters/local-tar/.
# `ctest --output-junit` (CMake 3.21 and later) writes the JUnit file; it is written whether or not a test failed.
FROM build AS test-run
RUN mkdir /results \
    && { ctest --test-dir /build --output-on-failure --output-junit /results/ctest.xml; echo "$?" > /results/ctest.exit; }

FROM test-run AS test
RUN test "$(cat /results/ctest.exit)" = 0

FROM scratch AS test-results
COPY --from=test-run /results/ /

# -- runtime -------------------------------------------------------------------------------------
# The pinned base with the binary, the parser library and the configs, run by a non-root user.
# Nothing is compiled here and no GStreamer registry is written: the registry is made at start,
# with the GPU present (entrypoint.sh; docs/research/video_engine.md, `gst-inspect` during a build
# would blacklist every NVIDIA element for the life of the image).
FROM ${DS_BASE} AS runtime

# The libraries the binary links that the base does not carry (grpc++ and protobuf it does).
# Then the image sheds what a runtime never runs, so the Trivy CRITICAL gate and the file audit pass
# with no allow-list: the compilers and cmake (nothing compiles here); linux-libc-dev, the kernel
# headers (39 CRITICAL, dpkg-purged past libc6-dev's dependency because `apt-get purge --auto-remove`
# of the -dev chain would also pull GStreamer runtime libraries); the samples/ tree (NVIDIA demo
# .onnx models; the engine's configs are copied from engine/video_engine/configs, none read samples/);
# Nsight Systems CLI (a profiler with a Go binary carrying a stdlib CVE); the Python packages of the
# base's model-server tooling the C++ engine never imports (fastapi and starlette, virtualenv with its
# python-discovery and filelock, setuptools with its vendored wheel and jaraco.context); apt and its
# libraries upgraded to the fixed noble-updates build; and fixed anyio and certifi.
# Cache key for the package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs it; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
# hadolint ignore=DL3008
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       libprometheus-cpp-core1.0=1.0.2-2build2 \
       libprometheus-cpp-pull1.0=1.0.2-2build2 \
    && apt-get install -y --no-install-recommends --only-upgrade \
       apt=2.8.4ubuntu0.1 apt-utils=2.8.4ubuntu0.1 libapt-pkg6.0t64=2.8.4ubuntu0.1 \
    && apt-get purge -y build-essential cmake cmake-data g++ gcc make \
    && dpkg --purge --force-depends linux-libc-dev \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /root/.cache/gstreamer-1.0 /var/cache/gstreamer-1.0 \
    && rm -rf /opt/nvidia/deepstream/deepstream-9.2/samples \
       /usr/local/cuda-13.2/NsightSystems-cli-* \
    && pip3 uninstall -y --break-system-packages fastapi starlette virtualenv python-discovery filelock setuptools \
    && pip3 install --no-cache-dir --break-system-packages anyio==4.14.2 certifi==2026.10.18 \
    && groupadd --system --gid 10001 engine \
    && useradd --system --uid 10001 --gid engine --groups video --no-create-home \
       --home-dir /var/tmp/op-video-engine --shell /usr/sbin/nologin engine \
    && install -d -o engine -g engine -m 0755 /var/lib/op-video-engines /var/tmp/op-video-engine

# Fixed places the entrypoint reads. The volume `openprocessor-video-engines` is mounted over
# VE_ENGINES_ROOT; Docker copies this folder's owner into the empty volume at its first mount.
ENV VE_HOME=/opt/openprocessor/video-engine \
    VE_MODELS_DIR=/models/video \
    VE_ENGINES_ROOT=/var/lib/op-video-engines \
    VE_MEDIA_ROOTS=/data/store:/data/source:/var/lib/openprocessor \
    VE_GRPC_PORT=50051 \
    VE_METRICS_PORT=8002 \
    VE_DRAIN_SECONDS=30 \
    VE_IDLE_SECONDS=600 \
    HOME=/var/tmp/op-video-engine \
    CUDA_CACHE_PATH=/var/tmp/op-video-engine/cuda-cache \
    GST_REGISTRY=/var/tmp/op-video-engine/gst-registry.bin

COPY --from=build /out/bin/video_engine /opt/openprocessor/video-engine/bin/video_engine
COPY --from=build /out/lib/libop_video_parsers.so /opt/openprocessor/video-engine/lib/libop_video_parsers.so
COPY --from=build /out/configs/ /opt/openprocessor/video-engine/configs/
COPY --chmod=0755 entrypoint.sh /usr/local/bin/op-video-engine-entrypoint

EXPOSE 50051 8002
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/op-video-engine-entrypoint"]
CMD ["serve"]
