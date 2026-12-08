#!/bin/bash
# =============================================================================
# first-boot.sh - install OpenProcessor on a fresh cloud GPU box (cloud-init user data)
# =============================================================================
# Runs once per instance, as root, from cloud-init. Settings are in /etc/openprocessor/cloud.env:
# OP_VERSION (vX.Y.Z), OP_FOOTPRINT (auto|tiny|small|standard, the installer's --footprint), OP_ENCODER
# (pe|mobileclip|both; mobileclip is Apple's research licence and choosing it accepts it), OP_STORAGE_URL
# (s3://BUCKET, keys from the instance role), OP_PUBLIC_HOST, OP_INSTALL_DIR, OP_INSTALLER_URL.
# It needs an NVIDIA GPU, installs Docker and the NVIDIA Container Toolkit when missing (docs.docker.com/
# engine/install/ubuntu; docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
# runs the installer, publishes the web app at the box's address and keeps the owner's one-time setup link
# in a root-only file. Only the login banner shows the link; installer output is filtered before it is logged.
set -euo pipefail
umask 077

CONF="${OP_CLOUD_CONF:-/etc/openprocessor/cloud.env}"
STATE_DIR="${OP_CLOUD_STATE_DIR:-/var/lib/openprocessor-cloud}"
DOC_DIR="${OP_CLOUD_DOC_DIR:-/usr/share/doc/openprocessor}"
LICENCES_TSV="${OP_CLOUD_LICENCES:-/etc/openprocessor/model-licences.tsv}"
GH_REPO="${OP_GH_REPO:-davidamacey/OpenProcessor}"
APT_DIR="${OP_CLOUD_APT_DIR:-/etc/apt}"
KEYRINGS_DIR="${OP_CLOUD_KEYRINGS_DIR:-/usr/share/keyrings}"

log() { printf 'openprocessor-first-boot: %s\n' "$*" >&2; }

set_status() {
    printf '%s\n' "$1" > "${STATE_DIR}/status"
    chmod 644 "${STATE_DIR}/status"
}

load_conf() {
    [[ -r "$CONF" ]] || {
        log "no configuration at ${CONF}"
        return 1
    }
    # shellcheck disable=SC1090 # the file is written by cloud-init from this release
    source "$CONF"
    : "${OP_VERSION:?OP_VERSION is not set in ${CONF}}"
    [[ "$OP_VERSION" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
        log "OP_VERSION must look like v1.2.3, got '${OP_VERSION}'"
        return 1
    }
    OP_FOOTPRINT="${OP_FOOTPRINT:-auto}"
    OP_INSTALL_DIR="${OP_INSTALL_DIR:-/opt/openprocessor}"
    OP_INSTALLER_URL="${OP_INSTALLER_URL:-https://raw.githubusercontent.com/${GH_REPO}/${OP_VERSION}/setup-openprocessor.sh}"
}

have_gpu() {
    local out
    out="$(nvidia-smi -L 2> /dev/null)" || true
    grep -q '^GPU ' <<< "$out"
}

docker_ready() { docker compose version > /dev/null 2>&1; }
nvidia_runtime_ready() {
    local out
    out="$(docker info 2> /dev/null)" || true
    grep -qi nvidia <<< "$out"
}

# Docker Engine from Docker's own apt repository (the "Install using the apt repository" steps).
install_docker() {
    local codename
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -y
    apt-get install -y ca-certificates curl
    install -m 0755 -d "${APT_DIR}/keyrings"
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o "${APT_DIR}/keyrings/docker.asc"
    chmod a+r "${APT_DIR}/keyrings/docker.asc"
    mkdir -p "${APT_DIR}/sources.list.d"
    # shellcheck disable=SC1091
    codename="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")"
    cat > "${APT_DIR}/sources.list.d/docker.sources" << DOCKER_SOURCES
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: ${codename}
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: ${APT_DIR}/keyrings/docker.asc
DOCKER_SOURCES
    apt-get update -y
    apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
}

# The NVIDIA Container Toolkit from NVIDIA's apt repository, then Docker's runtime configured to use it.
install_nvidia_toolkit() {
    export DEBIAN_FRONTEND=noninteractive
    apt-get install -y --no-install-recommends curl gnupg2
    mkdir -p "${APT_DIR}/sources.list.d" "$KEYRINGS_DIR"
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | gpg --dearmor --yes -o "${KEYRINGS_DIR}/nvidia-container-toolkit-keyring.gpg"
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed "s#deb https://#deb [signed-by=${KEYRINGS_DIR}/nvidia-container-toolkit-keyring.gpg] https://#g" \
            > "${APT_DIR}/sources.list.d/nvidia-container-toolkit.list"
    apt-get update -y
    apt-get install -y nvidia-container-toolkit
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
}

# The address people open: the configured one, else the provider's metadata (AWS IMDSv2, DigitalOcean),
# else the address of the interface that routes out (Vultr and most others put the public IPv4 there).
public_host() {
    local token host
    if [[ -n "${OP_PUBLIC_HOST:-}" ]]; then
        printf '%s' "$OP_PUBLIC_HOST"
        return 0
    fi
    if token="$(curl -fsS --max-time 2 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token 2> /dev/null)" \
        && host="$(curl -fsS --max-time 2 -H "X-aws-ec2-metadata-token: ${token}" http://169.254.169.254/latest/meta-data/public-ipv4 2> /dev/null)" \
        && [[ -n "$host" ]]; then
        printf '%s' "$host"
        return 0
    fi
    if host="$(curl -fsS --max-time 2 http://169.254.169.254/metadata/v1/interfaces/public/0/ipv4/address 2> /dev/null)" \
        && [[ "$host" =~ ^[0-9.]+$ ]]; then
        printf '%s' "$host"
        return 0
    fi
    ip -4 route get 1.1.1.1 | awk '{ for (i = 1; i < NF; i++) if ($i == "src") { print $(i + 1); exit } }'
}

# Installer output goes to a root-only log with every setup link hidden.
redact() { sed -u -E 's#(/setup/)[A-Za-z0-9._~-]+#\1[hidden; see the login banner]#g'; }

run_installer() {
    local -a args=(--dir "$OP_INSTALL_DIR" --version "$OP_VERSION" --tiers "core,cropwright"
        --footprint "$OP_FOOTPRINT" --unattended --lan)
    [[ -z "${OP_ENCODER:-}" ]] || args+=(--encoder "$OP_ENCODER")
    [[ -z "${OP_STORAGE_URL:-}" ]] || args+=(--storage bucket --storage-url "$OP_STORAGE_URL")
    log "installing ${OP_VERSION} (footprint ${OP_FOOTPRINT}); output in ${STATE_DIR}/installer.log"
    local rc=0
    curl -fsSL "$OP_INSTALLER_URL" | bash -s -- "${args[@]}" 2>&1 | redact >> "${STATE_DIR}/installer.log" || rc=$?
    return "$rc"
}

# The web app's address becomes the sign-in address (and gets its certificate), then the owner's link is kept.
publish_and_make_owner_link() {
    local host port
    host="$(public_host)"
    port="$(sed -n 's/^OP_CROPWRIGHT_PORT=//p' "${OP_INSTALL_DIR}/.env" | tail -n1)"
    port="${port:-5184}"
    "${OP_INSTALL_DIR}/openprocessor" network lan --url "https://${host}:${port}" >> "${STATE_DIR}/installer.log" 2>&1
    printf 'https://%s:%s\n' "$host" "$port" > "${STATE_DIR}/address"
    chmod 644 "${STATE_DIR}/address"
    "${OP_INSTALL_DIR}/openprocessor" user setup-link 2> /dev/null \
        | grep -Eo 'https?://[^ ]+/setup/[A-Za-z0-9._~-]+' | tail -n1 > "${STATE_DIR}/owner-link" || true
    [[ -s "${STATE_DIR}/owner-link" ]] || log "no owner link was made; run ./openprocessor user setup-link in ${OP_INSTALL_DIR}"
}

# The licence screen and the source offer, from the one table in model-licences.tsv.
write_notices() {
    mkdir -p "$DOC_DIR"
    {
        echo "Models in this OpenProcessor install and their licences."
        echo "Check each licence before any commercial use."
        echo
        while IFS=$'\t' read -r model licence url note; do
            [[ "$model" == '#'* || -z "$model" ]] && continue
            printf '  %s: %s (%s)\n' "$model" "$licence" "$url"
            [[ -z "$note" ]] || printf '      %s\n' "$note"
        done < "$LICENCES_TSV"
    } > "${DOC_DIR}/model-licences.txt"
    cat > "${DOC_DIR}/SOURCE-OFFER.txt" << OFFER
OpenProcessor ${OP_VERSION} is free software under the GNU AGPL-3.0-or-later. Its source, and the source of the
AGPL and GPL parts it ships (Ultralytics YOLO, the jellyfin-ffmpeg build), is available at
https://github.com/${GH_REPO}/tree/${OP_VERSION} . The notices of every third-party component are in
ATTRIBUTION.md in that tree.
OFFER
    chmod 644 "${DOC_DIR}"/*.txt
}

main() {
    mkdir -p "$STATE_DIR"
    chmod 755 "$STATE_DIR"
    : > "${STATE_DIR}/installer.log"
    chmod 600 "${STATE_DIR}/installer.log"
    set_status installing
    load_conf || {
        set_status "failed: configuration"
        exit 1
    }
    write_notices
    if ! have_gpu; then
        log "no NVIDIA GPU: nothing is installed"
        set_status "no-gpu"
        exit 0
    fi
    docker_ready || install_docker
    nvidia_runtime_ready || install_nvidia_toolkit
    local rc=0
    run_installer || rc=$?
    case "$rc" in
        0) ;;
        4)
            log "the installer refused this machine's GPU or memory (exit 4); see ${STATE_DIR}/installer.log"
            set_status "refused: gpu"
            exit 0
            ;;
        *)
            log "the installer failed (exit ${rc}); see ${STATE_DIR}/installer.log"
            set_status "failed: installer"
            exit 1
            ;;
    esac
    publish_and_make_owner_link
    set_status ready
}

main "$@"
