# syntax=docker/dockerfile:1
# The bundle is architecture-independent static files, so build it once on
# the native build platform; only the nginx stage below is per-arch. This
# keeps a multi-arch (amd64 + arm64) build from running npm under emulation.
FROM --platform=$BUILDPLATFORM node:26-alpine@sha256:454d0b047f8c94058fee4e5c4c05c6ff84eb61989321c334cbb6f343f295a9eb AS builder
WORKDIR /app
COPY package*.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY . .
# $contracts (vite alias, tsconfig path) resolves to ../contracts, i.e. /contracts. The generated
# TypeScript lives outside this build context, so it comes in as the named context "contracts"
# (docker build --build-context contracts=<repo>/contracts; compose additional_contexts).
# Only contracts/ts is read by the build.
# "contracts" is a build-time named context, not a FROM stage, so hadolint cannot see it.
# hadolint ignore=DL3022
COPY --from=contracts ts /contracts/ts
ENV PUBLIC_TRITON_API_URL=__RUNTIME__
ENV PUBLIC_API_PREFIX=__API_PREFIX__
RUN npm run build

# Runtime: nginx as a non-root user (uid 101) listening on 8080.
# Pinned to an exact patch + Alpine tag (not a floating minor) so a base
# rebuild never silently changes what's shipped; Dependabot bumps this.
FROM nginxinc/nginx-unprivileged:1.31.7-alpine3.24@sha256:b5047b9b76845eac124358373c6852377c52e4b05834a47647e955dd91cb8f1e

USER root
# Cache key for the OS package upgrade below: build_and_publish.sh passes a new value per day (or
# --os-refresh), so a warm build cache re-runs the upgrade; the default keeps a plain build cached.
ARG OS_PACKAGES_REFRESH=initial
# curl is dropped: it was the source of most base-image CVEs and is
# unused — the HEALTHCHECK below uses busybox wget, already on the base.
RUN echo "OS packages refresh: ${OS_PACKAGES_REFRESH}" \
    && apk upgrade --no-cache && apk del --no-cache curl && rm -rf /usr/share/nginx/html/*
# The runtime-config script rewrites placeholders in the bundle and in default.conf with
# `sed -i` at container start, as uid 101 (group 0, group-writable). Ownership and mode are set
# on COPY (--chown/--chmod) so no file is rewritten into a second layer; the directories
# themselves, empty or already present, are the only paths changed here.
RUN mkdir -p /etc/nginx/gateway.d /etc/nginx/edge.d \
    && chown 101:0 /usr/share/nginx/html /etc/nginx/conf.d /etc/nginx/gateway.d /etc/nginx/edge.d \
    && chmod g+w /usr/share/nginx/html /etc/nginx/conf.d /etc/nginx/gateway.d /etc/nginx/edge.d
COPY --from=builder --chown=101:0 --chmod=g+w /app/build /usr/share/nginx/html
COPY --chown=101:0 --chmod=g+w nginx.conf /etc/nginx/conf.d/default.conf
COPY nginx-security-headers.conf /etc/nginx/snippets/security-headers.conf
COPY nginx-accel-file.conf /etc/nginx/snippets/accel-file.conf
COPY nginx-gateway.conf /etc/nginx/snippets/gateway-subpaths.conf
COPY nginx-tls.conf /etc/nginx/snippets/tls.conf
COPY nginx-csp.conf /etc/nginx/snippets/csp.conf
COPY nginx-csp-share.conf /etc/nginx/snippets/csp-share.conf
COPY --chmod=0755 docker-entrypoint.sh /docker-entrypoint.d/40-runtime-config.sh
USER 101

EXPOSE 8080
# With a certificate the port speaks TLS only (a plain request is redirected), so the check tries
# plain HTTP, then https without verifying: it asks this container's own nginx, not the certificate.
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD ["sh", "-c", "wget -q --spider http://127.0.0.1:8080/nginx-health || wget -q --spider --no-check-certificate https://127.0.0.1:8080/nginx-health || exit 1"]

# Build identity last: VERSION and REVISION change per release or commit, and an ARG above a RUN
# invalidates that RUN's cache.
ARG VERSION=0.7.0
ARG REVISION=unknown
LABEL org.opencontainers.image.title="Cropwright" \
      org.opencontainers.image.description="From raw images to a trained detector, without labeling one box at a time. Labeling frontend for OpenProcessor." \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"
