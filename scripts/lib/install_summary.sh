#!/bin/bash
# =============================================================================
# install_summary.sh - the installer's closing summary (print_summary, dry_run_report)
# =============================================================================
# Sourced by setup-openprocessor.sh after the release files are installed, so
# it runs with the installer's globals (ENV_FILE, INSTALL_REF, SELECTED_TIERS,
# OP_* flags) and helpers (read_env_var, _has_tier, is_loopback_ipv4) in scope.
# Kept out of the installer to hold that file to its size baseline.

print_summary() {
    local h="$1" api tri seg vlmp ml
    if _has_tier engine; then
        engine_tier_summary "$h"
        return 0
    fi
    api="$(read_env_var "$ENV_FILE" API_PORT || true)"
    tri="$(read_env_var "$ENV_FILE" FRAME_ENGINE_METRICS_PORT || true)"
    tri="${tri:-4613}"
    log_step "Summary"
    echo "  install dir : ${OP_REAL_DIR}"
    echo "  release     : $(_short_ref "$INSTALL_REF") (${RESOLVED_MODE}; images: ${IMAGE_MODE})"
    echo "  project     : ${OP_PROJECT}"
    echo "  tiers       : ${SELECTED_TIERS}"
    echo "  GPU plan    : ${GPU_PLAN_SUMMARY:-none}"
    if ((${DETECTOR_SWITCHED:-0})); then
        echo "  detector    : yolo26_small_trt, the new default (yolov11_small_trt_end2end stays installed; set"
        echo "                OP_INGEST_PRIMARY_DETECTOR_MODEL to it in .env to keep using it)"
    fi
    echo "  health      : ${HEALTH_RESULT}"
    # A line in .env is a person's: the installer keeps its own computed list in .install/managed.env.
    local own_list
    own_list="$(_read_env_file "$ENV_FILE" OP_MODEL_PRELOAD || true)"
    [[ -z "$own_list" ]] || echo "  start list  : ${own_list} (your line in .env); every other model loads on first use"
    [[ -z "${LEGACY_PRELOAD_DROPPED:-}" ]] \
        || echo "  not loaded at start: ${LEGACY_PRELOAD_DROPPED} (no installed weights); each loads on first use once installed"
    local export_ref
    export_ref="$(read_env_var "$ENV_FILE" OP_EXPORT_IMAGE || true)"
    [[ -n "$export_ref" ]] || export_ref="${OP_IMAGE_REPO}/openprocessor-export:${OP_IMAGE_TAG}"
    echo "  export image: ${export_ref}"
    local export_bytes frees=""
    export_bytes="$(docker image inspect --format '{{.Size}}' "$export_ref" 2> /dev/null || true)"
    if [[ "$export_bytes" =~ ^[0-9]+$ ]]; then
        frees=" (frees about $(awk -v b="$export_bytes" 'BEGIN { printf "%.1f GB", b / 1073741824 }'))"
    fi
    echo "                kept for publishing and research (the model weights are installed by models install); to reclaim its disk space: docker image rm ${export_ref}${frees}"
    echo ""
    echo "  URLs:"
    echo "    API docs    http://${h}:${api}/docs"
    echo "    API ready   http://${h}:${api}/ready"
    echo "    Engine      http://${h}:${tri}/metrics (the frame engine, which serves the models)"
    if _has_tier segmenter; then
        seg="$(read_env_var "$ENV_FILE" SEGMENTER_PORT)"
        echo "    Segmenter   http://${h}:${seg}/health"
    fi
    if _has_tier vlm; then
        vlmp="$(read_env_var "$ENV_FILE" VLM_PORT)"
        echo "    VLM         http://${h}:${vlmp}/v1/models (${VLM_PICK})"
    fi
    if _has_tier trainer; then
        ml="$(read_env_var "$ENV_FILE" MLFLOW_PORT)"
        echo "    MLflow      http://${h}:${ml}"
    fi
    if _has_tier cropwright; then
        local scheme=http
        [[ -s "${OP_DIR}/secrets/tls/fullchain.pem" && -s "${OP_DIR}/secrets/tls/privkey.pem" ]] && scheme=https
        echo "    Cropwright  ${scheme}://${h}:${OP_CROPWRIGHT_PORT}"
        if ! is_loopback_ipv4 "${OP_CROPWRIGHT_BIND:-127.0.0.1}"; then
            local lan="$OP_CROPWRIGHT_BIND"
            [[ "$lan" == 0.0.0.0 ]] && lan="$(lan_ipv4_addresses | head -n1)"
            echo "    Cropwright on your LAN: ${scheme}://${lan:-<this-computer-ip>}:${OP_CROPWRIGHT_PORT}"
            if [[ "$scheme" == https ]]; then
                log_warn "Cropwright is reachable from your LAN over https: sign in with an account. A computer's browser warns until it trusts ${OP_DIR}/secrets/tls-ca/ca.pem (INSTALLATION.md)."
                echo "    Phones      open the library, then Phones > Connect a phone, and scan the code with the Cropwright app"
            else
                log_warn "Cropwright is reachable from your LAN over plain http: sign in with an account, but a browser keeps no sign-in over http from another computer. Add a certificate (INSTALLATION.md)."
            fi
            log_warn "Never port-forward it to the internet (SECURITY.md); ./openprocessor network local keeps it on this computer."
        fi
    fi
    if [[ "$OP_WITH_MONITORING" == 1 ]]; then
        echo "    Grafana     http://${h}:$(read_env_var "$ENV_FILE" GRAFANA_PORT) (default admin/admin: change it)"
    fi
    [[ -n "$OP_DOCS_URL" ]] && echo "    Docs        ${OP_DOCS_URL}"
    local public_url
    public_url="$(read_env_var "$ENV_FILE" OP_PUBLIC_URL || true)"
    [[ -z "$public_url" ]] || echo "    Share links ${public_url} (share links are built from this address)"
    echo ""
    if ! is_loopback_ipv4 "$OP_BIND_ADDRESS"; then
        log_warn "SECURITY: services are published on ${OP_BIND_ADDRESS} beyond this computer. The API needs a sign-in; the side services do not. See SECURITY.md."
    elif _has_tier cropwright && ! is_loopback_ipv4 "${OP_CROPWRIGHT_BIND:-127.0.0.1}"; then
        echo "  Security: every OpenProcessor API port is bound to ${OP_BIND_ADDRESS}; Cropwright is the exception (your LAN, above)."
        echo "            People sign in with accounts; never forward a port to the internet (SECURITY.md)."
    else
        echo "  Security: every port is bound to ${OP_BIND_ADDRESS} only. People sign in with accounts; never forward a port to the internet (SECURITY.md)."
    fi
    summary_model_groups
    legacy_models_summary "$OP_DIR"
    echo ""
    echo "  Manage: cd ${OP_REAL_DIR} && ./openprocessor status|logs|health|stop|start"
    echo "          ./setup-openprocessor.sh --repair   (also --rollback, --uninstall)"
    [[ "$OP_NO_START" == 1 ]] && echo "  Nothing was started (--no-start): run ./openprocessor start, then ./openprocessor models install"
    return 0
}

# summary_model_groups -- the model groups that did not end well, and the command that repairs each.
summary_model_groups() {
    local failed degraded stale unavailable g
    failed="$(awk -F'\t' '$2 != "ok" && $2 != "skipped" && $2 != "planned" && $2 != "degraded" && $2 != "stale" && $2 != "unavailable" { printf "%s ", $1 }' "${OP_DIR}/.install/groups.tsv" 2> /dev/null || true)"
    if [[ -n "$failed" ]]; then
        echo ""
        echo "  Failed model groups: ${failed}"
        for g in $failed; do echo "    re-run: ./openprocessor models install --only ${g}"; done
    fi
    unavailable="$(awk -F'\t' '$2 == "unavailable" { printf "%s ", $1 }' "${OP_DIR}/.install/groups.tsv" 2> /dev/null || true)"
    if [[ -n "$unavailable" ]]; then
        echo ""
        echo "  UNAVAILABLE model groups (their model is not published and none was supplied; nothing failed): ${unavailable}"
        echo "    the plate detector goes at <model cache>/pytorch_models/plate_detector/plate_detector.pt, a one-class .pt or ONNX export (under the model store instead, when one is set); plate finding stays off until then, and until the plate detector is turned on under Models. Then:"
        for g in $unavailable; do echo "    ./openprocessor models install --only ${g}"; done
    fi
    degraded="$(awk -F'\t' '$2 == "degraded" { printf "%s ", $1 }' "${OP_DIR}/.install/groups.tsv" 2> /dev/null || true)"
    if [[ -n "$degraded" ]]; then
        echo ""
        echo "  DEGRADED model groups (an FP32 fallback engine was built instead of FP16): ${degraded}"
        echo "    details: ./openprocessor models status"
        for g in $degraded; do echo "    retry FP16: ./openprocessor models install --only ${g}"; done
    fi
    stale="$(awk -F'\t' '$2 == "stale" { printf "%s ", $1 }' "${OP_DIR}/.install/groups.tsv" 2> /dev/null || true)"
    if [[ -n "$stale" ]]; then
        echo ""
        echo "  STALE model groups (this release pins another build; the rebuild failed, so the old engines keep serving): ${stale}"
        echo "    details: ./openprocessor models status"
        for g in $stale; do echo "    rebuild: ./openprocessor models repair --only ${g}"; done
    fi
}

# dry_run_report -- what a real run would change in an existing dir
dry_run_report() {
    [[ "$OP_DRY_RUN" == 1 && "$DIR_STATE" != fresh ]] || return 0
    local rel changed=0 key
    log_step "Dry-run: changes a real run would make in ${OP_REAL_DIR}"
    while IFS= read -r rel; do
        if [[ ! -f "${OP_REAL_DIR}/${rel}" ]]; then
            echo "  would add    ${rel}"
            changed=1
        elif ! cmp -s "${OP_DIR}/${rel}" "${OP_REAL_DIR}/${rel}"; then
            echo "  would change ${rel}"
            changed=1
        fi
    done < <(manifest_installed_files "$OP_DIR")
    while IFS= read -r key; do
        [[ -z "$key" ]] && continue
        if [[ "$(read_env_var "${OP_DIR}/.env" "$key" || true)" != "$(read_env_var "${OP_REAL_DIR}/.env" "$key" || true)" ]]; then
            echo "  would set    ${key}"
            changed=1
        fi
    done < <(awk -F= '/^[A-Z_][A-Z0-9_]*=/ { print $1 }' "${OP_DIR}/.env" "${OP_DIR}/.install/managed.env" 2> /dev/null | sort -u)
    ((changed)) || echo "  no file or .env changes"
}
