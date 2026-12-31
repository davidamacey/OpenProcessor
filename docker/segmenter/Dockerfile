# =============================================================================
# OpenProcessor segmenter (Rust): `op-segmenter`, SAM 3 text-prompt segmentation for the curation
# detection cascade and the open-vocabulary pass (engine/crates/op_segmenter over op_segment and
# sam3rs; docs/design/v080_rust/00_plan.md, phase S).
# =============================================================================
# Build (from the repository root; BuildKit, for the cache mounts and the named build context):
#   docker build -f docker/segmenter/Dockerfile --build-context contracts_json=contracts/json .
#
# Three stages, each on a base pinned by digest (read with `docker buildx imagetools inspect` on
# 2026-12-09; a deliberate bump re-reads them):
#
#   wheels   cuBLAS 13 (libcublas.so.13, libcublasLt.so.13) from NVIDIA's pip wheel, pinned by version
#            and SHA-256 in docker/segmenter/cuda-pins.txt.
#   build    `cargo build --release --locked` of the `op_segmenter` package; sam3rs 0.4.0 comes from
#            crates.io and ships its kernels as prebuilt PTX, so the stage needs no CUDA toolkit.
#   runtime  Debian slim, a non-root user, the binary, cuBLAS and the licence texts. The driver
#            (libcuda) is mounted by the NVIDIA container toolkit. The weights are not in the image:
#            compose mounts the verified model directory read-only at SEGMENTER_MODEL_DIR.
#
# Scanning: Trivy reads the Rust crates (Cargo.lock) and the Debian packages, not the cuBLAS libraries
# copied from the wheel; those are listed in vendored-c-libraries.cdx.json, scanned beside the image
# (the same method as docker/frame-engine/Dockerfile):
#   trivy image --scanners vuln --severity HIGH,CRITICAL --exit-code 1 <image>
#   trivy sbom --severity HIGH,CRITICAL --exit-code 1 docker/segmenter/vendored-c-libraries.cdx.json
# A version bump in cuda-pins.txt changes that file in the same commit.

# -- Stage 1: cuBLAS ----------------------------------------------------------------------------
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS wheels

COPY docker/segmenter/cuda-pins.txt /tmp/cuda-pins.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip download --no-deps --only-binary=:all: --require-hashes -r /tmp/cuda-pins.txt -d /wheels \
    && mkdir /unpacked \
    && for wheel in /wheels/*.whl; do python -m zipfile -e "$wheel" /unpacked; done \
    && mkdir /cuda-libs \
    && cp -a /unpacked/nvidia/cu13/lib/libcublas.so.13 /unpacked/nvidia/cu13/lib/libcublasLt.so.13 /cuda-libs/ \
    && test -s /cuda-libs/libcublas.so.13 -a -s /cuda-libs/libcublasLt.so.13 \
    && mkdir -p /cuda-licenses/nvidia_cublas \
    && cp /unpacked/nvidia_cublas-*.dist-info/licenses/[Ll][Ii][Cc]* /cuda-licenses/nvidia_cublas/

# -- Stage 2: the service ------------------------------------------------------------------------
FROM rust:1.100.0-slim-trixie@sha256:24516ae4487ab804e3db145c93f7240e58e225587ab9b7c62ea31a218727bf67 AS build

# The toolchain is the base image's; naming it keeps rustup from fetching the components
# rust-toolchain.toml lists for development.
ENV RUSTUP_TOOLCHAIN=1.100.0

WORKDIR /repo
COPY engine /repo/engine
# the table of accepted file types `op_config` embeds (`engine/crates/op_config/src/formats.rs`)
COPY examples/formats/accepted.tsv /repo/examples/formats/accepted.tsv
# the retired-variable list `op_config` embeds and the service refuses at start, from the named build
# context `contracts_json` (the root .dockerignore keeps contracts/ out of the main context; hadolint
# cannot know a build context)
# hadolint ignore=DL3022
COPY --from=contracts_json retired_env.json /repo/contracts/json/retired_env.json
# The registry cache is this image's own (docker/frame-engine/Dockerfile says why); the target dir carries
# CARGO_CACHE_SCOPE (one value per build line), because cargo rebuilds by mtime and two checkouts must
# never share a target folder, and the RUN first touches every input under /repo (the target mount
# excepted) so a commit-time export never reuses stale workspace artifacts (both reasons are written out in
# docker/frame-engine/Dockerfile).
# The licence texts of sam3rs (Apache-2.0 LICENSE and its NOTICE) are copied from the source that was
# built, which crate_source.sh asks `cargo metadata` for: a registry folder, or a git checkout under the
# second cache mount. `install` stops the build on a missing file.
COPY docker/segmenter/crate_source.sh /repo/docker/segmenter/crate_source.sh
ARG CARGO_CACHE_SCOPE=default
RUN --mount=type=cache,id=cargo-registry-segmenter,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,id=cargo-git-segmenter,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,id=cargo-target-${CARGO_CACHE_SCOPE}-segmenter,target=/repo/engine/target,sharing=locked \
    find /repo -path /repo/engine/target -prune -o -type f -exec touch {} + \
    && cargo build --release --locked --manifest-path engine/Cargo.toml -p op_segmenter \
    && install -D engine/target/release/op-segmenter /out/op-segmenter \
    && sam3rs_src="$(docker/segmenter/crate_source.sh sam3rs engine/Cargo.toml)" \
    && install -D -m 0644 "$sam3rs_src/LICENSE" /out/licenses/sam3rs/LICENSE \
    && install -D -m 0644 "$sam3rs_src/NOTICE" /out/licenses/sam3rs/NOTICE

# -- Stage 3: runtime ----------------------------------------------------------------------------
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0

# Cache key for the OS package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs the upgrade; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apt-get update && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean \
    && groupadd -r segmenter \
    && useradd -r -g segmenter -u 1000 -m -s /usr/sbin/nologin segmenter

COPY --from=wheels /cuda-libs /opt/nvidia/lib
COPY --from=wheels /cuda-licenses /usr/share/licenses
COPY --from=build /out/op-segmenter /usr/local/bin/op-segmenter
# SAM License section 1(b)(i): a copy of the licence travels with the SAM Materials. The image carries
# no weights, but the service runs them, so the text is here; sam3rs's Apache-2.0 text and NOTICE sit
# beside it (Apache-2.0 section 4).
COPY docker/segmenter/LICENSE.SAM /usr/share/licenses/sam3/LICENSE
COPY --from=build /out/licenses/sam3rs /usr/share/licenses/sam3rs

# CUDA_CACHE_PATH: sam3rs ships PTX for compute_80 and compute_120 only, so a card with another
# capability (an sm_86 or sm_89) compiles the PTX once through the driver; the cache keeps the result
# across restarts (compose mounts a volume here). The size is the driver's own limit in bytes
# (CUDA Programming Guide, "CUDA Environment Variables": the default is 1 GiB, the largest 4 GiB).
ENV LD_LIBRARY_PATH=/opt/nvidia/lib \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_CACHE_PATH=/var/cache/op-segmenter/cuda \
    CUDA_CACHE_MAXSIZE=2147483648 \
    SEGMENTER_LISTEN_PORT=8000 \
    SEGMENTER_GRPC_PORT=8001 \
    SEGMENTER_MODEL_DIR=/models/sam3

# The cache folder is owned by the service user, so a new named volume mounted here copies that owner
# on first use; the model folder is a mount point only (read-only from compose).
RUN mkdir -p /var/cache/op-segmenter/cuda /models/sam3 \
    && chown -R segmenter:segmenter /var/cache/op-segmenter

USER segmenter

EXPOSE 8000 8001

# `op-segmenter health` exits 0 when the model is loaded, or loads when a request needs it
# (SEGMENTER_LOAD=on_demand). start-period is an upper bound for loading the weights and compiling the PTX on a
# cold cache; compose sets the measured value.
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
    CMD ["op-segmenter", "health"]

ENTRYPOINT ["op-segmenter"]

ARG OP_BUILD_SHA=unknown
ENV OP_BUILD_SHA=${OP_BUILD_SHA}
LABEL org.opencontainers.image.title="OpenProcessor Segmenter" \
      org.opencontainers.image.description="Promptable segmentation (SAM 3, sam3rs) for the detection cascade and the open-vocabulary pass; Rust" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor"
LABEL org.opencontainers.image.revision=${OP_BUILD_SHA}
