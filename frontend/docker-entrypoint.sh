#!/bin/sh
# Replaces __RUNTIME__ placeholder in built JS files with the actual
# PUBLIC_API_URL at container start. Lets us bake one image and
# point it at any OpenProcessor URL via env var.
#
# Default is empty — that makes the JS issue *relative* fetches, which
# the labeler's nginx then proxies to API_UPSTREAM over the docker network.
# Works regardless of which host or LAN IP the browser uses to reach
# the labeler. The previous `http://localhost:4603` default broke any
# browser not running on the host (LAN IPs hit their own localhost,
# which has no API). Override the env var only when the labeler needs
# to call a OpenProcessor on a different origin.
set -eu

TARGET_URL="${PUBLIC_API_URL-}"
# Empty is the default (relative URLs). Anything else is substituted into a
# JS string literal through sed, so it is restricted to characters that are
# inert in both (no `&`, `|`, quotes or whitespace).
if [ -n "$TARGET_URL" ] && ! printf '%s' "$TARGET_URL" | grep -Eq '^https?://[][A-Za-z0-9.:/_-]+$'; then
    echo "[entrypoint] PUBLIC_API_URL must be empty or http(s)://host[:port][/path] using only A-Za-z0-9.:/_-[], got: $TARGET_URL" >&2
    exit 1
fi

# Where nginx proxies /curation/* to — the OpenProcessor API container,
# reached by name over a shared docker network. Restricted to a plain
# http(s)://host[:port] so it can't break out of the sed below.
API_UPSTREAM="${API_UPSTREAM:-http://op-api:8000}"
case "$API_UPSTREAM" in
    http://* | https://*) ;;
    *)
        echo "[entrypoint] API_UPSTREAM must be http(s)://host[:port], got: $API_UPSTREAM" >&2; exit 1
        ;;
esac
if printf '%s' "$API_UPSTREAM" | grep -q '[^A-Za-z0-9.:/_-]'; then
    echo "[entrypoint] API_UPSTREAM contains unsupported characters: $API_UPSTREAM" >&2
    exit 1
fi

# Where nginx proxies /OpenProcessor/ (the one docs site) to. Same shape
# and validation as API_UPSTREAM.
DOCS_UPSTREAM="${DOCS_UPSTREAM:-http://docs:8080}"
case "$DOCS_UPSTREAM" in
    http://* | https://*) ;;
    *)
        echo "[entrypoint] DOCS_UPSTREAM must be http(s)://host[:port], got: $DOCS_UPSTREAM" >&2; exit 1
        ;;
esac
if printf '%s' "$DOCS_UPSTREAM" | grep -q '[^A-Za-z0-9.:/_-]'; then
    echo "[entrypoint] DOCS_UPSTREAM contains unsupported characters: $DOCS_UPSTREAM" >&2
    exit 1
fi

# Deployment-owned upload/body-size cap (docs/design/
# ingest-ui-and-acceptance-plan-2026-09-24.md §A.4) — ours, not the
# backend's. Substituted into both nginx.conf's client_max_body_size
# (as `<n>m`) and window.__CROPWRIGHT_INGEST_MAX_REQUEST_MB__
# (src/app.html) so the client-side chunk planner and the proxy's actual
# limit can never drift apart. Must be a bare positive integer (MB) —
# it's interpolated directly into nginx config.
INGEST_MAX_REQUEST_MB="${OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB:-256}"
case "$INGEST_MAX_REQUEST_MB" in
    '' | *[!0-9]*)
        echo "[entrypoint] OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB must be a positive integer, got: $INGEST_MAX_REQUEST_MB" >&2
        exit 1
        ;;
esac

# The dataset-archive upload cap (W10 `POST .../datasets/uploads`):
# nginx's client_max_body_size for that one location, and
# window.__CROPWRIGHT_DATASET_UPLOAD_MAX_MB__ for the client's pre-check.
DATASET_UPLOAD_MAX_MB="${OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB:-2048}"
case "$DATASET_UPLOAD_MAX_MB" in
    '' | *[!0-9]*)
        echo "[entrypoint] OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB must be a positive integer, got: $DATASET_UPLOAD_MAX_MB" >&2
        exit 1
        ;;
esac

# Gateway mode: serve the monitoring UIs under sub-paths of this one origin.
# Same spelling as the API's OP_GATEWAY_SUBPATHS (CurationConfig._bool), plus an
# explicit refusal of anything else so a typo cannot silently leave it off.
GATEWAY_DIR=/etc/nginx/gateway.d
GATEWAY_SNIPPET=/etc/nginx/snippets/gateway-subpaths.conf
TLS_SNIPPET=/etc/nginx/snippets/tls.conf
CSP_SNIPPET=/etc/nginx/snippets/csp.conf
GATEWAY_ON=0
case "$(printf '%s' "${OP_GATEWAY_SUBPATHS:-}" | tr 'A-Z' 'a-z')" in
    1 | true | yes | on) GATEWAY_ON=1 ;;
    '' | 0 | false | no | off) ;;
    *)
        echo "[entrypoint] OP_GATEWAY_SUBPATHS must be true/false (1, true, yes, on / 0, false, no, off), got: ${OP_GATEWAY_SUBPATHS}" >&2
        exit 1
        ;;
esac

# A UI upstream is a bare compose service name over plain http: no IP, no
# dotted name, no path. That is what keeps the gateway from proxying to
# anything outside the compose network.
gateway_upstream() {
    var="$1"
    value="$2"
    if ! printf '%s' "$value" | grep -Eq '^http://[a-z][a-z0-9-]*:[0-9]{1,5}$'; then
        echo "[entrypoint] $var must be http://<compose-service-name>:<port> (single-label name, no IP or path), got: $value" >&2
        exit 1
    fi
    printf '%s' "$value"
}

# The scheme, host and port of an http(s) URL for the content security policy, or a refusal: nothing
# else may reach the configuration file. A source without a port means the scheme's default port; an
# IPv6 address has no source that browsers match. https://www.w3.org/TR/CSP3/#framework-source-list
policy_origin() {
    var="$1"
    origin="$(printf '%s' "$2" | sed -E 's#^(https?://[^/]+).*#\1#')"
    if ! printf '%s' "$origin" | grep -Eq '^https?://[A-Za-z0-9.-]+(:[0-9]{1,5})?$'; then
        echo "[entrypoint] $var has a host this policy cannot name: $origin" >&2
        exit 1
    fi
    printf '%s' "$origin"
}

mkdir -p "$GATEWAY_DIR"
rm -f "$GATEWAY_DIR/gateway-subpaths.conf"
if [ "$GATEWAY_ON" != 1 ]; then
    # Off: these paths are not the SPA's. Without this, `try_files` would answer a
    # /grafana/ link with the app shell (200) as if something were served there.
    for sub in grafana prometheus mlflow; do
        printf 'location ^~ /%s/ {\n    return 404;\n}\nlocation = /%s {\n    return 404;\n}\n' "$sub" "$sub"
    done > "$GATEWAY_DIR/gateway-subpaths.conf"
else
    GRAFANA_UPSTREAM="$(gateway_upstream GRAFANA_UPSTREAM "${GRAFANA_UPSTREAM:-http://grafana:3000}")"
    PROMETHEUS_UPSTREAM="$(gateway_upstream PROMETHEUS_UPSTREAM "${PROMETHEUS_UPSTREAM:-http://prometheus:9090}")"
    MLFLOW_UPSTREAM="$(gateway_upstream MLFLOW_UPSTREAM "${MLFLOW_UPSTREAM:-http://curation-mlflow:5000}")"
    sed "s|__GRAFANA_UPSTREAM__|${GRAFANA_UPSTREAM}|g; s|__PROMETHEUS_UPSTREAM__|${PROMETHEUS_UPSTREAM}|g; s|__MLFLOW_UPSTREAM__|${MLFLOW_UPSTREAM}|g" \
        "$GATEWAY_SNIPPET" > "$GATEWAY_DIR/gateway-subpaths.conf"
fi

# --- The edge: TLS listener, trusted proxies, HSTS and the content security policy -------------
# Everything nginx.conf includes from edge.d is rendered here, in every mode, so `nginx -t` always
# finds the four files. https://nginx.org/en/docs/http/ngx_http_core_module.html#include
EDGE_DIR=/etc/nginx/edge.d
TLS_SRC=/run/secrets/op_tls
mkdir -p "$EDGE_DIR"
rm -f "$EDGE_DIR"/listen.conf "$EDGE_DIR"/real-ip.conf "$EDGE_DIR"/hsts.conf "$EDGE_DIR"/csp.conf

# A certificate and its key are both mounted, or neither: half a pair is a mistake, not a plain install.
# A folder this user cannot read hides a pair that may be there: refuse, never fall back to plain http.
if [ -d "$TLS_SRC" ] && { [ ! -r "$TLS_SRC" ] || [ ! -x "$TLS_SRC" ]; }; then
    echo "[entrypoint] $TLS_SRC is not readable by uid $(id -u): make secrets/tls mode 755 on the host and its files 644" >&2
    exit 1
fi
TLS_ON=0
if [ -s "$TLS_SRC/fullchain.pem" ] && [ -s "$TLS_SRC/privkey.pem" ]; then
    TLS_ON=1
elif [ -s "$TLS_SRC/fullchain.pem" ] || [ -s "$TLS_SRC/privkey.pem" ]; then
    echo "[entrypoint] $TLS_SRC needs both fullchain.pem and privkey.pem (or neither, for plain HTTP)" >&2
    exit 1
fi
if [ "$TLS_ON" = 1 ]; then
    cp "$TLS_SNIPPET" "$EDGE_DIR/listen.conf"
else
    printf 'listen 8080;\n' > "$EDGE_DIR/listen.conf"
fi

# HSTS only with a certificate the person supplied: a browser will not let anyone click through the
# warning of a certificate it knows only from a host under HSTS (OP_TLS_HSTS is false for a self-signed one).
case "$(printf '%s' "${OP_TLS_HSTS:-}" | tr 'A-Z' 'a-z')" in
    1 | true | yes | on) HSTS_ON=1 ;;
    '' | 0 | false | no | off) HSTS_ON=0 ;;
    *)
        echo "[entrypoint] OP_TLS_HSTS must be true/false (1, true, yes, on / 0, false, no, off), got: ${OP_TLS_HSTS}" >&2
        exit 1
        ;;
esac
if [ "$HSTS_ON" = 1 ] && [ "$TLS_ON" != 1 ]; then
    echo "[entrypoint] OP_TLS_HSTS is on but no certificate is mounted at $TLS_SRC: HSTS over plain HTTP would be ignored and would hide the mistake" >&2
    exit 1
fi
: > "$EDGE_DIR/hsts.conf"
if [ "$HSTS_ON" = 1 ]; then
    # No includeSubDomains and no preload: this host's other names are not ours to commit.
    # https://cheatsheetseries.owasp.org/cheatsheets/HTTP_Strict_Transport_Security_Cheat_Sheet.html
    printf 'add_header Strict-Transport-Security "max-age=31536000" always;\n' > "$EDGE_DIR/hsts.conf"
fi

# The operator's reverse proxies in front of this nginx (Caddy, Tailscale Serve): the address in their
# X-Forwarded-For is believed, and only theirs. Every other peer's header is ignored, and nginx sends
# the API the address it settled on as the one X-Forwarded-For value.
# https://nginx.org/en/docs/http/ngx_http_realip_module.html
REAL_IP=""
proxies="$(printf '%s' "${OP_TRUSTED_PROXIES:-}" | tr ',' ' ')"
if [ -n "$proxies" ]; then
    for proxy in $proxies; do
        # An address, a CIDR range or a host name (nginx 1.13.1 resolves it at start): nothing else may
        # reach the configuration file.
        if ! printf '%s' "$proxy" | grep -Eq '^([0-9A-Fa-f:.]+(/[0-9]{1,3})?|[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?)$'; then
            echo "[entrypoint] OP_TRUSTED_PROXIES entries must be an address, a CIDR range or a host name, got: $proxy" >&2
            exit 1
        fi
        REAL_IP="${REAL_IP}set_real_ip_from ${proxy};
"
    done
    REAL_IP="${REAL_IP}real_ip_header X-Forwarded-For;
real_ip_recursive on;
"
fi
printf '%s' "$REAL_IP" > "$EDGE_DIR/real-ip.conf"

# The map's tile server is the one origin besides this one that the page may fetch from. Relative
# (served here): none. The default is the API's own default (OP_MAP_TILE_URL in src/config/curation.py).
TILE_URL="${OP_MAP_TILE_URL:-https://tile.openstreetmap.org/{z}/{x}/{y}.png}"
case "$TILE_URL" in
    /*) TILE_ORIGIN="" ;;
    http://* | https://*) TILE_ORIGIN="$(policy_origin OP_MAP_TILE_URL "$TILE_URL")" ;;
    *)
        echo "[entrypoint] OP_MAP_TILE_URL must be a path or an http(s) URL, got: $TILE_URL" >&2; exit 1
        ;;
esac

# Direct upload: the browser sends each file to the bucket itself, at the address the API signs
# (src/services/curation/direct_upload.py), so that address joins connect-src. Off, or a store in
# local folders: nothing is added.
UPLOAD_ORIGINS=""
case "$(printf '%s' "${OP_UPLOAD_DIRECT:-}" | tr 'A-Z' 'a-z')" in
    1 | true | yes | on) DIRECT_ON=1 ;;
    '' | 0 | false | no | off) DIRECT_ON=0 ;;
    *)
        echo "[entrypoint] OP_UPLOAD_DIRECT must be true/false (1, true, yes, on / 0, false, no, off), got: ${OP_UPLOAD_DIRECT}" >&2
        exit 1
        ;;
esac
case "${OP_STORAGE_URL:-}" in
    s3://*) ;;
    *) DIRECT_ON=0 ;;
esac
if [ "$DIRECT_ON" = 1 ]; then
    if [ -n "${OP_STORAGE_S3_PUBLIC_ENDPOINT:-}" ]; then
        UPLOAD_ORIGINS=" $(policy_origin OP_STORAGE_S3_PUBLIC_ENDPOINT "$OP_STORAGE_S3_PUBLIC_ENDPOINT")"
    elif [ -n "${OP_STORAGE_S3_ENDPOINT:-}" ]; then
        UPLOAD_ORIGINS=" $(policy_origin OP_STORAGE_S3_ENDPOINT "$OP_STORAGE_S3_ENDPOINT")"
    else
        # Amazon S3. https://docs.aws.amazon.com/AmazonS3/latest/userguide/VirtualHosting.html
        BUCKET="${OP_STORAGE_URL#s3://}"
        REGION="${OP_STORAGE_S3_REGION:-us-east-1}"
        if ! printf '%s' "$BUCKET" | grep -Eq '^[A-Za-z0-9._-]+$'; then
            echo "[entrypoint] OP_STORAGE_URL must be s3://<bucket>, got: $OP_STORAGE_URL" >&2
            exit 1
        fi
        if ! printf '%s' "$REGION" | grep -Eq '^[a-z0-9-]+$'; then
            echo "[entrypoint] OP_STORAGE_S3_REGION is not a region name, got: $REGION" >&2
            exit 1
        fi
        # The signer names the global host; S3 may answer it with a redirect to the regional one,
        # which the policy must allow too.
        case "$REGION" in
            cn-*) S3_HOSTS="s3.$REGION.amazonaws.com.cn" ;;
            *) S3_HOSTS="s3.amazonaws.com s3.$REGION.amazonaws.com" ;;
        esac
        # A DNS name goes in front of the host; one with a dot or a capital stays in the path.
        BUCKET_HOST=""
        if printf '%s' "$BUCKET" | grep -Eq '^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$'; then
            BUCKET_HOST="$BUCKET."
        fi
        for host in $S3_HOSTS; do
            UPLOAD_ORIGINS="$UPLOAD_ORIGINS https://$BUCKET_HOST$host"
        done
    fi
fi
sed "s|__MAP_TILE_ORIGIN__|${TILE_ORIGIN}|g; s|__UPLOAD_ORIGINS__|${UPLOAD_ORIGINS}|g" "$CSP_SNIPPET" > "$EDGE_DIR/csp.conf"

find /usr/share/nginx/html -type f \( -name '*.js' -o -name '*.html' -o -name 'robots.txt' \) \
    -exec sed -i "s|__RUNTIME__|${TARGET_URL}|g; s|__INGEST_MAX_REQUEST_MB__|${INGEST_MAX_REQUEST_MB}|g; s|__DATASET_UPLOAD_MAX_MB__|${DATASET_UPLOAD_MAX_MB}|g" {} +

# nginx's proxy `location` must track the same prefix, or the SPA asks
# for {prefix}/... and nginx answers with index.html. This runs as
# /docker-entrypoint.d/40-runtime-config.sh, i.e. before nginx starts.
sed -i "s|__API_UPSTREAM__|${API_UPSTREAM}|g; s|__DOCS_UPSTREAM__|${DOCS_UPSTREAM}|g; s|__INGEST_MAX_REQUEST_MB__|${INGEST_MAX_REQUEST_MB}|g; s|__DATASET_UPLOAD_MAX_MB__|${DATASET_UPLOAD_MAX_MB}|g" /etc/nginx/conf.d/default.conf

echo "[entrypoint] PUBLIC_API_URL=${TARGET_URL:-<empty - relative URLs via nginx proxy>}"
echo "[entrypoint] API_UPSTREAM=${API_UPSTREAM}"
echo "[entrypoint] DOCS_UPSTREAM=${DOCS_UPSTREAM}"
echo "[entrypoint] OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB=${INGEST_MAX_REQUEST_MB}"
echo "[entrypoint] OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB=${DATASET_UPLOAD_MAX_MB}"
echo "[entrypoint] OP_GATEWAY_SUBPATHS=${GATEWAY_ON} (1 = monitoring UIs proxied under /grafana/, /prometheus/, /mlflow/)"
echo "[entrypoint] TLS=${TLS_ON} HSTS=${HSTS_ON} (TLS 1 = a certificate is mounted at ${TLS_SRC}; the port then speaks https only)"
echo "[entrypoint] OP_TRUSTED_PROXIES=${OP_TRUSTED_PROXIES:-<none>}"
