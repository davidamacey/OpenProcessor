#!/usr/bin/env bash
# smoke_cropwright_nginx.sh: prove a built Cropwright image starts nginx with every config the
# entrypoint can render.
#
# Why: the entrypoint (frontend/docker-entrypoint.sh) rewrites nginx's config at container start,
# so a config nginx refuses only shows at runtime, as a restart loop. A buffer-size mistake did
# exactly that while every unit test passed, because nothing ran nginx on the rendered result.
# This runs, per variant, the image's own entrypoint script and then `nginx -t`
# (https://nginx.org/en/docs/switches.html: -t tests the configuration and exits non-zero on error).
#
# No network is needed: every proxy_pass in the config is the variable form behind a `resolver`
# (https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_pass), so `nginx -t` resolves no
# upstream host name.
#
# Usage: smoke_cropwright_nginx.sh IMAGE
# Env:   DOCKER_BIN  docker client to use (default: docker)
# Exit:  0 every variant passes, 1 a variant fails, 2 usage error.
set -euo pipefail

DOCKER_BIN="${DOCKER_BIN:-docker}"
RENDER='/docker-entrypoint.d/40-runtime-config.sh >/dev/null && nginx -t'

if [[ $# -ne 1 || "$1" == -* ]]; then
    echo "usage: ${0##*/} IMAGE" >&2
    exit 2
fi
IMAGE="$1"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
# A real certificate and key (nginx -t loads them), made by the installer's own script. The folder is
# readable by the image's uid 101: it is a directory bind mount, where the host's modes apply.
TLS_DIR="$WORK/tls"
mkdir "$TLS_DIR"
bash "$(dirname "${BASH_SOURCE[0]}")/../tls/make_self_signed.sh" "$TLS_DIR" smoke.example.test > /dev/null
chmod 0755 "$TLS_DIR"
TLS="-v $TLS_DIR:/run/secrets/op_tls:ro"

# name|docker run arguments (space separated)
VARIANTS=(
    "defaults|"
    "tls-hsts|$TLS -e OP_TLS_HSTS=true"
    "gateway-subpaths|-e OP_GATEWAY_SUBPATHS=true"
    "small-size-caps|-e OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB=1 -e OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB=1"
    "large-size-caps|-e OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB=65536 -e OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB=65536"
    "custom-prefix-and-upstreams|-e PUBLIC_API_PREFIX=/api/v2 -e API_UPSTREAM=https://api.example.test:8443 -e DOCS_UPSTREAM=http://docs:8080"
    "everything-on|$TLS -e OP_TLS_HSTS=true -e OP_TRUSTED_PROXIES=10.0.0.0/8,fd00::/8 -e OP_MAP_TILE_URL=/t/{z}/{x}/{y}.png -e OP_GATEWAY_SUBPATHS=true"
)

failed=0
for entry in "${VARIANTS[@]}"; do
    name="${entry%%|*}"
    # Word splitting is intended: the arguments hold no spaces (the temp path has none).
    # shellcheck disable=SC2206
    args=(${entry#*|})
    if out="$("$DOCKER_BIN" run --rm --entrypoint sh "${args[@]}" "$IMAGE" -c "$RENDER" 2>&1)"; then
        echo "[smoke] ok    $name"
    else
        echo "[smoke] FAIL  $name: nginx rejected the rendered config" >&2
        printf '%s\n' "$out" | sed 's/^/[smoke]   /' >&2
        failed=1
    fi
done

if [[ $failed -ne 0 ]]; then
    echo "[smoke] $IMAGE would restart-loop: fix frontend/nginx.conf or the entrypoint" >&2
    exit 1
fi
echo "[smoke] $IMAGE: every config variant passes nginx -t"
