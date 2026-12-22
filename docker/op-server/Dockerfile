# =============================================================================
# OpenProcessor server (Rust): the `op-server` binary and its roles. The `api` role is the front on
# the API's port: it answers the routes Rust owns and forwards every other request to the Python
# API (docs/design/v070_rebuild/18_backend_rust_port_plan.md, 18a section 5 slice R1a). One image for
# every role, so the CPU side is one build.
# =============================================================================
# Build (from the repository root; BuildKit, for the cache mounts and the named build context):
#   docker compose build api              # the dev overlay names the context below
# or, without compose:
#   docker build -f docker/op-server/Dockerfile --build-context contracts_json=contracts/json .
#
# Three stages, each on a base pinned by digest (the same two as docker/frame-engine/Dockerfile,
# read from Docker Hub on 2026-11-15; a deliberate bump re-reads them):
#
#   build    `cargo build --release --locked` of the `op_server` package. The toolchain is the base
#            image's; naming it keeps rustup from fetching the components rust-toolchain.toml lists
#            for development.
#   exiftool the pinned ExifTool release (docker/buildlib/exiftool.pin), unpacked once for the runtime
#   runtime  Debian slim, a non-root user, the binary, ExifTool and Perl (the capture-metadata
#            reader of the ingest path, run by path as a `-stay_open` pool; the API image installs
#            the same pinned release), util-linux for `setpriv` and ca-certificates for S3 over
#            rustls. Nothing else: no shell tools beyond the base image.
# =============================================================================

# -- Stage 1: the binary ----------------------------------------------------------------------
FROM rust:1.100.0-slim-trixie@sha256:3b199fd6db7d709274df56565b8f4003f9e30d7bfcff9d53148c86053b7855e2 AS build

ENV RUSTUP_TOOLCHAIN=1.100.0

WORKDIR /repo
COPY engine /repo/engine
# the table of accepted file types `op_config` embeds (`engine/crates/op_config/src/formats.rs`)
COPY examples/formats/accepted.tsv /repo/examples/formats/accepted.tsv
# the contract files the binary embeds (the retired-variable list, the QuickTime per-make time
# table, the maintenance-mode rules), from the named build context `contracts_json` (the root .dockerignore keeps contracts/ out
# of the main context; hadolint cannot know a build context)
# hadolint ignore=DL3022
COPY --from=contracts_json retired_env.json /repo/contracts/json/retired_env.json
# hadolint ignore=DL3022
COPY --from=contracts_json quicktime_time_rules.json /repo/contracts/json/quicktime_time_rules.json
# hadolint ignore=DL3022
COPY --from=contracts_json maintenance_file.json /repo/contracts/json/maintenance_file.json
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
# libraw_sys (op_media reads a camera RAW's develop size, engine/crates/op_media/src/raw_size.rs) compiles the
# vendored LibRaw C++ sources with cc-rs, which needs a C++ compiler; the slim Rust image ships only the C one.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

ARG CARGO_CACHE_SCOPE=default
RUN --mount=type=cache,id=cargo-registry-op-server,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,id=cargo-target-${CARGO_CACHE_SCOPE}-op-server,target=/repo/engine/target,sharing=locked \
    find /repo -path /repo/engine/target -prune -o -type f -exec touch {} + \
    && cargo build --release --locked --manifest-path engine/Cargo.toml -p op_server \
    && install -D engine/target/release/op-server /out/op-server

# -- Stage 2: the pinned ExifTool ---------------------------------------------------------------
# The release the API image and the CI jobs use (one pin, tests/test_exiftool_pin.py); curl is only
# here, the runtime image has none.
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS exiftool
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl perl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY docker/buildlib/exiftool.pin docker/buildlib/install_exiftool.sh /opt/build/
RUN /opt/build/install_exiftool.sh /opt/exiftool

# -- Stage 3: runtime -------------------------------------------------------------------------
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0

# Cache key for the OS package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs the upgrade; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
# Debian point-release security fixes, then what the binary needs at run time: Perl (ExifTool runs
# on it; the release itself is copied from the exiftool stage), util-linux (`setpriv --pdeathsig` starts every ExifTool
# child so it dies with the server; already in the base, named so a base change cannot drop it)
# and ca-certificates (rustls's platform verifier reads the system roots for S3; the slim base has
# none). No libssl: TLS is rustls with the ring provider and the lock file holds no openssl crate.
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends perl util-linux ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean \
    && groupadd -r opserver \
    && useradd -r -g opserver -u 1000 -m -s /usr/sbin/nologin opserver

COPY --from=build /out/op-server /usr/local/bin/op-server
COPY --from=exiftool /opt/exiftool /opt/exiftool
RUN ln -s /opt/exiftool/exiftool /usr/local/bin/exiftool

# The store folder (compose mounts the volume openprocessor-store here): a new named volume copies
# this folder's owner and mode on first use, so the first upload is not refused.
RUN mkdir -p /data/store/landing && chown -R opserver:opserver /data/store

USER opserver

EXPOSE 8000

# Ready means the front answers on its own port; `op-server health` asks it (the image has no curl).
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD ["op-server", "health"]

ENTRYPOINT ["op-server"]
CMD ["api"]

ARG OP_BUILD_SHA=unknown
LABEL org.opencontainers.image.title="OpenProcessor Server" \
      org.opencontainers.image.description="The Rust front of the API: owns the routes ported to Rust, forwards the rest to the Python API" \
      org.opencontainers.image.vendor="OpenProcessor" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor"
LABEL org.opencontainers.image.revision=${OP_BUILD_SHA}
