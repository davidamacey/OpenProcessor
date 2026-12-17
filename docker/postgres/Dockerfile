# OpenProcessor's PostgreSQL: the pinned pgvector image plus VectorChord, the vector index of every
# embedding space (`vchordrq`, docs/research/vector_index_vectorchord.md; owner decision 27 Nov 2026).
#
# VectorChord is the maintained fork https://github.com/pgsty/vchord (release 1.5.0, 2026-11-24,
# AGPL-3.0-only, ATTRIBUTION.md). TensorChord's repository stopped at 1.1.1 and its image ships an older
# PostgreSQL 18 minor, and PGSTY publishes no image ("install the .deb package in your own image",
# https://vchord.pgsty.com/docs/vchord/getting-started/installation/). The method is Immich's
# (https://github.com/immich-app/base-images/blob/main/postgres/Dockerfile, read at 4a9a027, 2026-12-03):
# build on the pgvector project's image for the PostgreSQL major and add the fork's
# postgresql-<major>-vchord .deb.
#
# Differences from Immich, and why:
# * The package depends on the distribution's postgresql-18-pgvector, which this base does not register
#   (the pgvector image builds pgvector from source), so its files are unpacked with `dpkg-deb -x` rather
#   than installed with apt: no second pgvector build lands in the image. The final stage runs only
#   `apt-get upgrade` (below) with the pgdg packages held, for the Debian security fixes the pinned base predates.
# * The download is checked against the SHA-256 the release publishes
#   (postgresql-18-vchord_1.5.0-1_amd64.deb.sha256) with `sha256sum -c`, which works with BuildKit and with
#   the classic builder the test fixture's Docker SDK build uses (`ADD --checksum` needs BuildKit).
# * The package is checked and unpacked in a first stage and only its library and extension files are
#   copied, so the final image holds no downloaded .deb in a lower layer.
# * The image set is linux/amd64 only (scripts/release/build_and_publish.sh), so one package is pinned.
#
# The library must be preloaded ("Add vchord to shared_preload_libraries ... and restart"; without it
# CREATE EXTENSION stops with "vchord must be loaded via shared_preload_libraries"). The compose files pass
# their own `-c shared_preload_libraries=...` list, which names vchord; the sample configuration that
# initdb copies is edited too, so a server started from this image without a command (a plain
# `docker run`, a CI service container) preloads it as well.
#
# User: the base's entrypoint starts as root only to own the data folder and read the password file, then
# drops to the postgres user (uid 999) through gosu before the server starts; the server never runs as
# root. A USER line would break the mode-600 secret files the compose files mount, so none is set.
#
# gosu: the base ships gosu 1.19 built with Go 1.24.6, whose standard library carries CVE-2025-68121
# (crypto/tls, fixed in Go 1.24.13 / 1.25.7) and fails the release CVE gate. gosu's own README points
# to its release tags as the supported build, and its Dockerfile builds with CGO off, -trimpath and
# `-ldflags '-d -w'`; the `gosu` stage below builds the pinned release tag (1.20, Apache-2.0) with a
# current Go toolchain using those flags and replaces /usr/local/bin/gosu, so the base entrypoint is
# unchanged. (The alternative, util-linux setpriv, would need a changed entrypoint.) The source archive
# is checked against a pinned SHA-256 and `go build` verifies modules against go.sum.
#
# CVE note: PostgreSQL 18.7 (the base digest, built 2026-11-12) carries the fix for CVE-2026-6460 that
# TensorChord's image lacks. The release scans this image with Trivy like every other published image.
ARG BASE=pgvector/pgvector:0.8.7-pg18-trixie@sha256:ab49524d18df7200b74ac9a475e1db6297fc1eb57da4c214c63d10ecc4b754fa

FROM ${BASE} AS vchord
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG VCHORD_VERSION=1.5.0
ARG VCHORD_SHA256=35f311f4015b82d8f375dbb93bbe6137c75618a69bb08bfcc019226c182ed99d
ADD https://github.com/pgsty/vchord/releases/download/${VCHORD_VERSION}/postgresql-18-vchord_${VCHORD_VERSION}-1_amd64.deb /tmp/vchord.deb
RUN echo "${VCHORD_SHA256}  /tmp/vchord.deb" | sha256sum -c - \
    && mkdir /out \
    && dpkg-deb -x /tmp/vchord.deb /out \
    && test -f /out/usr/lib/postgresql/18/lib/vchord.so \
    && test -f /out/usr/share/postgresql/18/extension/vchord.control

FROM golang:1.26.12-alpine@sha256:d34389256c71ba781b9caf896befc399bc5327885fe91de8d3edf449a6c04b2c AS gosu
ARG GOSU_VERSION=1.20
ARG GOSU_SHA256=207a2045e890d3ca3326027c5f585733085960b401a49dbc00e3bb628c054cf8
SHELL ["/bin/ash", "-o", "pipefail", "-c"]
ENV CGO_ENABLED=0 GOTOOLCHAIN=local
WORKDIR /src
ADD https://github.com/tianon/gosu/archive/refs/tags/${GOSU_VERSION}.tar.gz /tmp/gosu.tar.gz
RUN echo "${GOSU_SHA256}  /tmp/gosu.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/gosu.tar.gz --strip-components=1 \
    && go build -trimpath -ldflags '-d -w' -buildvcs=false -o /out/gosu . \
    && /out/gosu --version | grep -q "^${GOSU_VERSION} " \
    && /out/gosu nobody true

FROM ${BASE}
ARG VCHORD_VERSION=1.5.0
# Cache key for the OS package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs the upgrade; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# The base configures the pgdg apt repository, which carries newer builds of the server and of libpq (even
# libpq 19) than the pinned digest. A plain `apt-get upgrade` would replace the PostgreSQL build vchord was
# built against and add the new files in a second layer (+137 MB). Every package installed from pgdg is put
# on hold first (https://manpages.debian.org/trixie/apt/apt-mark.8.en.html: held packages are not
# upgraded), so the upgrade applies only the Debian security fixes (libc, openssl, krb5, zstd, zlib).
# locales and libc-l10n come from the glibc source package like libc itself, and a glibc CVE is fixed in
# them too (CVE-2026-136270, OUTPUT_CHARSET in AT_SECURE programs, fixed in 2.41-12+deb13u6:
# https://security-tracker.debian.org/tracker/CVE-2026-136270), so they are upgraded with it; holding them
# left them at the base's version and failed the release CVE gate. The upgrade rewrites ~25 MB of locale
# data into the layer; the size budget carries it (scripts/release/image_budgets.tsv).
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && dpkg-query -W -f='${Package} ${Version}\n' | awk '$2 ~ /pgdg/ {print $1}' | xargs -r apt-mark hold \
    && apt-mark showhold | grep -qx postgresql-18 \
    && apt-get update && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* /var/cache/debconf/*-old /var/log/apt /var/log/dpkg.log /var/log/alternatives.log \
    && apt-get clean
COPY --from=gosu /out/gosu /usr/local/bin/gosu
COPY --from=vchord /out/usr/lib/postgresql/18/lib/ /usr/lib/postgresql/18/lib/
COPY --from=vchord /out/usr/share/postgresql/18/extension/ /usr/share/postgresql/18/extension/
RUN sed -i "s/^#shared_preload_libraries = ''/shared_preload_libraries = 'vchord'/" \
        /usr/share/postgresql/postgresql.conf.sample \
    && grep -q "^shared_preload_libraries = 'vchord'" /usr/share/postgresql/postgresql.conf.sample

LABEL org.opencontainers.image.title="openprocessor-postgres" \
      org.opencontainers.image.description="PostgreSQL 18 with pgvector 0.8.7 and VectorChord (pgsty/vchord) ${VCHORD_VERSION}" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/pgsty/vchord/tree/${VCHORD_VERSION}"
