# The pinned kernel builder: the one place PTX and cubins for engine/kernels/ are produced.
#
# Source: the `Dockerfile.kernel-builder` of the sibling transcription project
# (`release/v0.8.0`, commit `748d2d78e`), with cuda-oxide moved to v0.5.0 on stable Rust (the sibling
# image stays on `918bbde` and its nightly); the same LLVM and ptxas pins, plus the NVRTC wheel of the
# frame-engine kernels (below).
#
# It carries exactly the toolchain the xtask kernel project pins (engine/xtask/src/kernels/
# projects.rs): cuda-oxide at CUDA_OXIDE_REV with the stable toolchain it pins, LLVM 21 for cuda-oxide's
# `llc` step, and the CUDA 13.0.88 ptxas. cudakit-build refuses any other ptxas, and every pin is
# recorded in each area manifest, so a different toolchain shows up as stale artifacts. The steps
# follow cudakit's setup-gpu-box.sh script (the reference GPU box of speakrs and scriptrs), as a
# container: https://github.com/avencera/cudakit/blob/master/scripts/setup-gpu-box.sh
#
# Building kernels needs no GPU: cuda-oxide and ptxas only compile. Build the image, then run the
# xtask through docker/kernel-builder/run.sh, which bind-mounts the checkout as your own user,
# fetches the crates once with network, and runs every build and check with `--network none` and
# `cargo --offline --locked`:
#
#   docker build -f docker/kernel-builder/Dockerfile -t op-kernel-builder:oxide-v0.5.0 docker/kernel-builder
#   docker/kernel-builder/run.sh fetch
#   docker/kernel-builder/run.sh build
#
# engine/kernels/README.md is the full procedure. To move a pin, change it here AND in projects.rs
# (and the kernel crate's cuda-device rev) in one commit, rebuild every area, and commit the
# artifacts with it; a unit test of the xtask keeps the pins here equal to projects.rs.
#
# The frame engine's CUDA C kernels are compiled offline by NVRTC (`cargo xtask kernels
# frame-cubins`, engine/xtask/src/kernels/frame/). The cubins must be byte for byte what the engine
# compiled at every start, so the image carries the NVRTC build the engine image carried: the
# `nvidia-cuda-nvrtc` wheel pinned below, unpacked in its own stage and put first on
# LD_LIBRARY_PATH, ahead of the CUDA 13.0 devel image's own libnvrtc. The xtask refuses any NVRTC
# whose major.minor is not the one in engine/xtask/src/kernels/frame/mod.rs (a unit test keeps the
# wheel pin and that constant equal). This image therefore differs from the sibling project's.
#
# -- Stage 1: the pinned NVRTC -------------------------------------------------------------------
ARG NVRTC_WHEEL=nvidia-cuda-nvrtc==13.2.86

FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS nvrtc

ARG NVRTC_WHEEL
RUN --mount=type=cache,target=/root/.cache/pip \
    pip download --no-deps --only-binary=:all: "${NVRTC_WHEEL}" -d /wheels \
    && mkdir /unpacked \
    && python -m zipfile -e /wheels/*.whl /unpacked \
    && mkdir /nvrtc-lib \
    && cp -a /unpacked/nvidia/cu13/lib/. /nvrtc-lib/ \
    && for lib in /nvrtc-lib/libnvrtc.so*; do test -e "$lib" && break; done

# -- Stage 2: the builder ------------------------------------------------------------------------
# The base is pinned by digest (tag and digest change together). It is the CUDA 13.0 Update 1
# devel image, whose nvcc/ptxas is V13.0.88; the RUN below fails the build if it is not.
FROM nvidia/cuda:13.0.1-devel-ubuntu24.04@sha256:7d2f6a8c2071d911524f95061a0db363e24d27aa51ec831fcccf9e76eb72bc92

ARG NVRTC_WHEEL
# cuda-oxide v0.5.0 (tag `cuda-oxide/v0.5.0` of NVIDIA/cuda-rust, 1 Dec 2026), which builds on official
# stable Rust (since v0.3.0): the toolchain below is the stable release its
# cuda-oxide/rust-toolchain.toml pins, with the `rustc-dev` component. The build-argument name
# `CUDA_OXIDE_NIGHTLY` is cudakit-build's pin-field name (`Pins::cuda_oxide_nightly`): it is the
# `cargo +<toolchain>` string and may be a stable version.
ARG CUDA_OXIDE_REV=32b93c104dc6e6445a9884f8e16f4862f2da951f
ARG CUDA_OXIDE_NIGHTLY=1.99.1
# The stable toolchain runs the xtask; it must equal engine/rust-toolchain.toml.
ARG RUST_STABLE=1.100.0
ARG LLVM_MAJOR=21
# apt.llvm.org's exact package version; the PTX bytes depend on `llc`, so it is pinned too.
ARG LLVM_VERSION=1:21.1.8~++20251221032922+2078da43e25a-1~exp1~20251221153059.70
ARG PTXAS_PIN="Cuda compilation tools, release 13.0, V13.0.88"

# The pinned NVRTC first on the library path: the xtask loads libnvrtc by name at run time.
COPY --from=nvrtc /nvrtc-lib /opt/nvrtc/lib

ENV LD_LIBRARY_PATH=/opt/nvrtc/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    RUSTUP_HOME=/opt/rust/rustup \
    CARGO_HOME=/opt/rust/cargo \
    CUDA13_HOME=/usr/local/cuda \
    CUDA_TOOLKIT_PATH=/usr/local/cuda \
    CUDA_OXIDE_LLC=/usr/bin/llc-21 \
    LIBCLANG_PATH=/usr/lib/llvm-21/lib \
    CARGO_INCREMENTAL=0 \
    PATH=/opt/rust/cargo/bin:/usr/local/cuda/bin:/usr/lib/llvm-21/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       ca-certificates curl gnupg git build-essential pkg-config libssl-dev \
    && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
       | gpg --dearmor -o /usr/share/keyrings/apt.llvm.org.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/apt.llvm.org.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-${LLVM_MAJOR} main" \
       > /etc/apt/sources.list.d/llvm-${LLVM_MAJOR}.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       "llvm-${LLVM_MAJOR}=${LLVM_VERSION}" "clang-${LLVM_MAJOR}=${LLVM_VERSION}" \
       "libclang1-${LLVM_MAJOR}=${LLVM_VERSION}" "libclang-common-${LLVM_MAJOR}-dev=${LLVM_VERSION}" \
    && rm -rf /var/lib/apt/lists/* \
    && "${CUDA13_HOME}/bin/ptxas" --version | grep -qxF "${PTXAS_PIN}"

RUN curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
       | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none \
    && rustup toolchain install "${RUST_STABLE}" --profile minimal --component rustfmt,clippy \
    && rustup toolchain install "${CUDA_OXIDE_NIGHTLY}" --profile minimal \
       --component rust-src,rustc-dev,llvm-tools,rustfmt,clippy \
    && cargo "+${CUDA_OXIDE_NIGHTLY}" install --locked \
       --git https://github.com/NVIDIA/cuda-rust.git --rev "${CUDA_OXIDE_REV}" cargo-oxide

# cargo-oxide fetches and builds its codegen backend into CARGO_HOME on first use. Build a probe
# kernel now so the image carries the backend and a missing prerequisite fails here.
RUN mkdir -p /tmp/probe/src \
    && printf '[package]\nname = "probe"\nversion = "0.0.0"\nedition = "2024"\n\n[workspace]\n\n[dependencies]\ncuda-device = { git = "https://github.com/NVIDIA/cuda-rust.git", rev = "%s" }\n' \
       "${CUDA_OXIDE_REV}" > /tmp/probe/Cargo.toml \
    && printf 'use cuda_device::{DisjointSlice, kernel, thread};\n\n#[kernel]\npub fn probe(mut out: DisjointSlice<f32>) {\n    let idx = thread::index_1d();\n    if let Some(slot) = out.get_mut(idx) {\n        *slot = 1.0;\n    }\n}\n' \
       > /tmp/probe/src/lib.rs
WORKDIR /tmp/probe
RUN CUDA_OXIDE_PTX_DIR=/tmp/probe/ptx CARGO_TARGET_DIR=/tmp/probe/target \
       cargo "+${CUDA_OXIDE_NIGHTLY}" oxide build --arch sm_75 \
    && compgen -G "/tmp/probe/ptx/*.ptx" > /dev/null
WORKDIR /
RUN rm -rf /tmp/probe \
    && mkdir -p /opt/kernel-builder \
    && { echo "cuda_oxide_rev=${CUDA_OXIDE_REV}"; \
         echo "cuda_oxide_nightly=${CUDA_OXIDE_NIGHTLY}"; \
         echo "rust_stable=$(rustc "+${RUST_STABLE}" --version)"; \
         echo "rust_oxide=$(rustc "+${CUDA_OXIDE_NIGHTLY}" --version)"; \
         echo "llvm=${LLVM_VERSION}"; \
         echo "nvrtc_wheel=${NVRTC_WHEEL}"; \
         echo "ptxas=$("${CUDA13_HOME}/bin/ptxas" --version | tail -n 2 | head -n 1)"; } \
       > /opt/kernel-builder/PINS \
    && chmod -R a+rwX /opt/rust

# Runs as the caller's uid (`--user`); the toolchain directories are writable by any user so the
# registry and git caches work. The image runs builds only and is never deployed.
USER 1000:1000
WORKDIR /src
