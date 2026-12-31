# =============================================================================
# OpenProcessor frame engine (Rust): decode each photo once on the GPU, cut every model
# input from that frame and run every model in its own process (engine/,
# docs/design/v080_rust/00_plan.md). Protocol version 1.
# =============================================================================
# Build (from the repository root; BuildKit, for the cache mounts):
#   docker build -f docker/frame-engine/Dockerfile --build-context contracts_json=contracts/json .
#
# Three stages, each on a base pinned by digest (read from Docker Hub on 2026-11-15; a deliberate
# bump re-reads them):
#
#   wheels   the CUDA user-space libraries and TensorRT from NVIDIA's pip wheels, the CUDA builds the model
#            server's image carries (docker/frame-engine/cuda-pins.txt): nvJPEG and cuBLASLt (the model
#            runtime's linear layers), two files only. The engine opens no NVRTC (kernels are prebuilt
#            cubins; NVRTC is only the offline xtask's), no CUDA runtime (it uses the driver API),
#            and not libcublas (cudakit prepares only cuBLASLt). It also carries the TensorRT 11.5
#            runtime, `libnvinfer.so.11` and `libnvinfer_plugin.so.11` from NVIDIA's tensorrt-cu13-libs
#            wheel (pinned by SHA-256, about 870 MB), the two libraries the TensorRT licence lets us
#            redistribute, with the licence text. The engine opens libnvinfer by name from
#            OP_FRAME_ENGINE_TRT_LIB_DIR (default /opt/nvidia/lib, what `gpu_trt` expects).
#   build    libjpeg-turbo 3.1.2 from its release tarball (SHA-256 pinned, SIMD required: nasm),
#            built static, then `cargo build --release --locked` of the engine. 3.1.2 is the version
#            both simplejpeg 1.9.0 and OpenCV 5.0.0.93 bundle, so the crop JPEGs can match byte for
#            byte; turbojpeg-sys links it through TURBOJPEG_SOURCE=explicit.
#   runtime  Debian slim, a non-root user, the engine binary, the CUDA libraries and libheif (the
#            Debian package, shared, with its libde265 and dav1d decoder plugins: HEIC, HEIF and AVIF photos). The
#            driver (libcuda, libnvidia-ml) is mounted by the NVIDIA container toolkit.
#
# libheif is LGPL-3.0: the engine links it as a shared library (libheif.so.1 from Debian trixie,
# 1.23.6 the version run R6 measured), never statically, so the image's user can replace the library
# with a modified build and the engine runs with it unchanged (ATTRIBUTION.md). Trivy scans the
# Debian packages, libheif included, so it needs no entry in the bill of materials below.

# Scanning: Trivy reads the Rust crates (Cargo.lock) and Debian packages, but not the C code built
# into the binary or the CUDA libraries copied from wheels. Trivy's documentation names no way to
# embed a bill of materials in an image, so those are listed in vendored-c-libraries.cdx.json and
# scanned beside the image:
#   trivy image --scanners vuln --severity HIGH,CRITICAL --exit-code 1 <image>
#   trivy sbom --severity HIGH,CRITICAL --exit-code 1 docker/frame-engine/vendored-c-libraries.cdx.json
# A version bump of a C library built below changes that file in the same commit.

# -- Stage 1: the CUDA libraries ---------------------------------------------------------------
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS wheels

COPY docker/frame-engine/cuda-pins.txt /tmp/cuda-pins.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    grep -E '^nvidia-(nvjpeg|cublas)==' /tmp/cuda-pins.txt > /tmp/cuda.txt \
    && test "$(wc -l < /tmp/cuda.txt)" -eq 2 \
    && pip download --no-deps --only-binary=:all: -r /tmp/cuda.txt -d /wheels \
    && mkdir /unpacked \
    && for wheel in /wheels/*.whl; do python -m zipfile -e "$wheel" /unpacked; done \
    && mkdir /cuda-libs \
    && cp -a /unpacked/nvidia/cu13/lib/libnvjpeg.so.13 /unpacked/nvidia/cu13/lib/libcublasLt.so.13 /cuda-libs/ \
    && mkdir -p /cuda-licenses/nvidia_nvjpeg /cuda-licenses/nvidia_cublas \
    && cp /unpacked/nvidia_nvjpeg-*.dist-info/licenses/[Ll][Ii][Cc]* /cuda-licenses/nvidia_nvjpeg/ \
    && cp /unpacked/nvidia_cublas-*.dist-info/licenses/[Ll][Ii][Cc]* /cuda-licenses/nvidia_cublas/

# TensorRT: the libs wheel is on NVIDIA's index (https://pypi.nvidia.com/tensorrt-cu13-libs/), 3.8 GB with the
# builder resources the engine never loads, so only the two libraries and the licence are extracted.
# --require-hashes: the pin in cuda-pins.txt carries the wheel's SHA-256.
RUN --mount=type=cache,target=/root/.cache/pip \
    grep -E '^tensorrt-cu13-libs==' /tmp/cuda-pins.txt > /tmp/trt.txt \
    && test "$(wc -l < /tmp/trt.txt)" -eq 1 \
    && pip download --no-deps --only-binary=:all: --require-hashes --extra-index-url https://pypi.nvidia.com \
        -r /tmp/trt.txt -d /trt-wheel \
    && python -c "import glob, zipfile; z = zipfile.ZipFile(glob.glob('/trt-wheel/*.whl')[0]); \
[z.extract(n, '/trt-unpacked') for n in z.namelist() if n.startswith('tensorrt_libs/libnvinfer.so.11') \
or n.startswith('tensorrt_libs/libnvinfer_plugin.so.11') or n.endswith('licenses/LICENSE.txt')]" \
    && mkdir /trt-libs /trt-doc \
    && cp -a /trt-unpacked/tensorrt_libs/libnvinfer.so.11 /trt-unpacked/tensorrt_libs/libnvinfer_plugin.so.11 /trt-libs/ \
    && cp /trt-unpacked/*.dist-info/licenses/LICENSE.txt /trt-doc/LICENSE.txt \
    && rm -rf /trt-wheel /trt-unpacked

# -- Stage 2: libjpeg-turbo and the engine ------------------------------------------------------
FROM rust:1.100.0-slim-trixie@sha256:3b199fd6db7d709274df56565b8f4003f9e30d7bfcff9d53148c86053b7855e2 AS build

ARG LIBJPEG_TURBO_VERSION=3.1.2
# SHA-256 of libjpeg-turbo-3.1.2.tar.gz from
# https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.2/ (read 2026-11-15)
ARG LIBJPEG_TURBO_SHA256=8f0012234b464ce50890c490f18194f913a7b1f4e6a03d6644179fa0f867d0cf

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates cmake curl g++ libheif-dev make nasm pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/src
RUN curl -fsSL -o libjpeg-turbo.tar.gz \
        "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VERSION}/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}.tar.gz" \
    && printf '%s  %s\n' "${LIBJPEG_TURBO_SHA256}" libjpeg-turbo.tar.gz > libjpeg-turbo.sha256 \
    && sha256sum -c libjpeg-turbo.sha256 \
    && tar -xzf libjpeg-turbo.tar.gz \
    && cmake -S "libjpeg-turbo-${LIBJPEG_TURBO_VERSION}" -B /opt/build \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/libjpeg-turbo -DCMAKE_INSTALL_LIBDIR=lib \
        -DENABLE_SHARED=0 -DENABLE_STATIC=1 -DWITH_TURBOJPEG=1 -DREQUIRE_SIMD=1 \
        -DCMAKE_POSITION_INDEPENDENT_CODE=1 \
    && cmake --build /opt/build --parallel "$(nproc)" \
    && cmake --install /opt/build \
    && rm -rf /opt/src /opt/build

# The crate links the build above, not a copy of its own; the toolchain is the base image's, and
# naming it keeps rustup from fetching the components rust-toolchain.toml lists for development.
ENV TURBOJPEG_SOURCE=explicit \
    TURBOJPEG_LIB_DIR=/opt/libjpeg-turbo/lib \
    TURBOJPEG_INCLUDE_DIR=/opt/libjpeg-turbo/include \
    TURBOJPEG_STATIC=1 \
    RUSTUP_TOOLCHAIN=1.100.0

WORKDIR /repo
COPY engine /repo/engine
# the table of accepted file types `op_config` embeds (`engine/crates/op_config/src/formats.rs`)
COPY examples/formats/accepted.tsv /repo/examples/formats/accepted.tsv
# the contract files the engine's crates embed, from the named build context `contracts_json` (the
# root .dockerignore keeps contracts/ out of the main context; hadolint cannot know a build
# context): the wire contract, and the retired-variable list `op_config` embeds
# hadolint ignore=DL3022
COPY --from=contracts_json frame_engine_v1.json /repo/contracts/json/frame_engine_v1.json
# hadolint ignore=DL3022
COPY --from=contracts_json retired_env.json /repo/contracts/json/retired_env.json
# hadolint ignore=DL3022
COPY --from=contracts_json precision_accuracy.json /repo/contracts/json/precision_accuracy.json
# hadolint ignore=DL3022
COPY --from=contracts_json vision_spaces.json /repo/contracts/json/vision_spaces.json
# Two cache mounts (Dockerfile reference, "RUN --mount=type=cache": id, sharing; the mount options take
# ARG expansion): the registry (one per image: cargo locks it with a file outside the mount, so
# two builds must not write one registry at once, and one shared locked mount makes the images wait for each
# other) and the target dir. Cargo rebuilds by file mtime and COPY keeps the checkout's mtimes, so ONE target dir shared by
# several checkouts reused newer artifacts in an older one (unresolved import op_media::motion_photo).
# The target cache id therefore carries CARGO_CACHE_SCOPE, one value per build line (compose build.args,
# the bake sets it to the integration branch); two checkouts never share it. sharing=locked: one build at a time.
# The scope does not cover two commits of one line: `git archive` (scripts/release/build_and_publish.sh) gives
# every file the commit time, so a commit whose time is older than the previous build's run had sources older
# than the cached artifacts, and cargo reused them (a stale binary shipped). Cargo compares each source mtime
# with the unit's dep-info mtime (cargo src/compiler/fingerprint/mod.rs, "Mtime comparison"); content
# checksums are `-Z checksum-freshness`, nightly only on 1.100 (Cargo book, Unstable features). So the RUN
# first touches every input under /repo, the target mount excepted: the workspace crates always rebuild, and
# registry crates, which carry no source files in their dep-info (same section), stay cached.
ARG CARGO_CACHE_SCOPE=default
RUN --mount=type=cache,id=cargo-registry-frame-engine,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,id=cargo-target-${CARGO_CACHE_SCOPE}-frame-engine,target=/repo/engine/target,sharing=locked \
    find /repo -path /repo/engine/target -prune -o -type f -exec touch {} + \
    && cargo build --release --locked --manifest-path engine/Cargo.toml -p frame_engine --features kernels \
    && install -D engine/target/release/op-frame-engine /out/op-frame-engine

# -- Stage 3: runtime ---------------------------------------------------------------------------
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0

# Cache key for the OS package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs the upgrade; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
# Debian point-release security fixes, libheif with the plugins that decode HEIC's HEVC pictures
# (libde265) and AVIF's AV1 pictures (dav1d)
# (the engine binary is linked to libheif.so.1 by `libheif-rs` in engine/crates/frame_engine), and
# ca-certificates: the engine's store client (object_store over reqwest with rustls) loads the system
# roots when it is built, and with none on the slim base it refuses to build even for a plain-http
# bucket endpoint ("Generic HTTP client error: builder error", chapter 6 gate, 26 Nov).
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends libheif1 libheif-plugin-libde265 libheif-plugin-dav1d ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean \
    && groupadd -r engine \
    && useradd -r -g engine -G video -u 1000 -m -s /usr/sbin/nologin engine

COPY --from=wheels /cuda-libs /opt/nvidia/lib
COPY --from=wheels /cuda-licenses /usr/share/licenses
COPY --from=wheels /trt-libs /opt/nvidia/lib
COPY --from=wheels /trt-doc/LICENSE.txt /usr/share/doc/tensorrt/LICENSE.txt
COPY docker/frame-engine/LICENSING.txt /usr/share/doc/openprocessor/LICENSING.txt
COPY --from=build /out/op-frame-engine /usr/local/bin/op-frame-engine
# the tracker profiles OP_VIDEO_TRACKER_PROFILE names (engine/crates/frame_engine/configs/tracker/)
COPY --from=build /repo/engine/crates/frame_engine/configs/tracker /usr/share/openprocessor/tracker-profiles
# The recogniser's dictionary belongs to the model build; the engine reads it at start
# (`ocr::ctc::DICTIONARY_PATH`) and refuses to start without it.
COPY models/paddleocr_rec_trt_uint8/ppocrv6_dict.txt /app/ocr/ppocrv6_dict.txt

# The engine opens nvJPEG, cuBLASLt and TensorRT (libnvinfer) by name at run time.
ENV LD_LIBRARY_PATH=/opt/nvidia/lib \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# The store folder (compose mounts the volume openprocessor-store here): a new named volume copies
# this folder's owner and mode on first use, so the first upload is not refused.
RUN mkdir -p /data/store/landing && chown -R engine:engine /data/store

USER engine

EXPOSE 8001 8002

# Ready means the model server answers and the region is registered: the running engine answers
# ModelReady (`op-frame-engine health` asks it on its own port).
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
    CMD ["op-frame-engine", "health"]

ENTRYPOINT ["op-frame-engine"]
CMD ["--pipeline", "gpu"]

ARG OP_BUILD_SHA=unknown
LABEL org.opencontainers.image.title="OpenProcessor Frame Engine (native)" \
      org.opencontainers.image.description="Decode once on the GPU, cut every model input, call the model server; Rust" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later AND LicenseRef-NVIDIA-TensorRT-SLA" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor"
LABEL org.opencontainers.image.revision=${OP_BUILD_SHA}
