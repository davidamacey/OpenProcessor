#!/bin/bash
# ============================================================================
# 90-openprocessor - login banner of an OpenProcessor cloud box (/etc/update-motd.d/)
# ============================================================================
# Progress, address, model licences and, only while the install owner has not set up, the owner's
# one-time link (72 hours; `./openprocessor user setup-link` makes another). The one place it is shown.
set -u

STATE_DIR="${OP_CLOUD_STATE_DIR:-/var/lib/openprocessor-cloud}"
DOC_DIR="${OP_CLOUD_DOC_DIR:-/usr/share/doc/openprocessor}"
CONF="${OP_CLOUD_CONF:-/etc/openprocessor/cloud.env}"

status="$(cat "${STATE_DIR}/status" 2> /dev/null || echo unknown)"
install_dir="/opt/openprocessor"
# shellcheck disable=SC1090 # written by cloud-init from this release
[[ -r "$CONF" ]] && source "$CONF" && install_dir="${OP_INSTALL_DIR:-$install_dir}"

echo
echo "OpenProcessor (with Cropwright)"
case "$status" in
    installing)
        echo "  Setting up: images are being pulled and engines built for this GPU. This takes a while."
        echo "  Progress: sudo tail -f ${STATE_DIR}/installer.log"
        ;;
    no-gpu)
        echo "  OpenProcessor needs an NVIDIA GPU with at least 4 GB of memory (6 GB recommended)."
        echo "  No GPU, or no NVIDIA driver, was found here. Use a GPU plan with an image that has the NVIDIA driver, or see the CPU option in the docs when it exists."
        ;;
    refused:*)
        echo "  The installer refused this machine (${status#refused: }). Details: sudo cat ${STATE_DIR}/installer.log"
        ;;
    failed:*)
        echo "  Setup failed (${status#failed: }). Details: sudo cat ${STATE_DIR}/installer.log"
        ;;
    ready)
        address="$(cat "${STATE_DIR}/address" 2> /dev/null || true)"
        echo "  Open: ${address:-the address of this box}"
        echo "  The first visit shows a browser warning (the certificate is made by this box); passkeys need a trusted one."
        port="$(sed -n 's/^API_PORT=//p' "${install_dir}/.env" 2> /dev/null | tail -n1)"
        if curl -fsS --max-time 3 "http://127.0.0.1:${port:-4603}/curation/auth/status" 2> /dev/null | grep -q '"setup_required":true'; then
            if [[ -s "${STATE_DIR}/owner-link" ]]; then
                echo
                echo "  Set up the owner account (one time, 72 hours; claim this box soon):"
                echo "    $(cat "${STATE_DIR}/owner-link")"
                echo "  A new link: cd ${install_dir} && ./openprocessor user setup-link"
            else
                echo "  Set up the owner account: cd ${install_dir} && ./openprocessor user setup-link"
            fi
        fi
        ;;
    *)
        echo "  Status: ${status}"
        ;;
esac
if [[ -r "${DOC_DIR}/model-licences.txt" ]]; then
    echo
    echo "  Model licences (some are for research or non-commercial use):"
    echo "    ${DOC_DIR}/model-licences.txt"
    echo "  Source offer: ${DOC_DIR}/SOURCE-OFFER.txt"
fi
echo
