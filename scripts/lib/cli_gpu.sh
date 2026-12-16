#!/bin/bash
# =============================================================================
# cli_gpu.sh - gpu plan, vlm and train-mode commands
# =============================================================================
# Sourced lazily by the `openprocessor` CLI, which supplies dc(), _env_value(),
# log_*(), require_checkout(), PROJECT_DIR, SCRIPT_DIR and IS_CHECKOUT.

[[ -n "${_CLI_GPU_SH_LOADED:-}" ]] && return 0
_CLI_GPU_SH_LOADED=1

# The frame engine's GPU memory besides its region (measured on an A6000, frame engine image,
# 2026-11-14). Working: the CUDA context, CuPy, NVRTC and the nvJPEG lane buffers it grows once it
# decodes, on top of its CuPy pool cap.
FRAME_ENGINE_CONTEXT_MIB=1024
# nvJPEG device buffers of one decode lane that decoded a 26 MP photo, outside the pool cap
# (engine/crates/frame_engine/src/lane_budget.rs; tests/test_frame_engine_profile_sizes.py keeps it equal).
FRAME_ENGINE_LANE_MIB=211

# MiB one instance of MODEL takes on its card: the registry's measured value when the database
# is up (model_engines.device_mib_measured), else the GPU_MIB_PER_INSTANCE the model ships in
# its config.pbtxt. Prints nothing when neither is known.
_gpu_model_mib() {
    local model="$1" mib=""
    if command -v docker &> /dev/null && [[ -n "$(dc ps -q postgres 2> /dev/null)" ]]; then
        mib="$(dc exec -T postgres psql -U op_owner -d openprocessor -Atc \
            "SELECT device_mib_measured FROM model_engines WHERE triton_model_name = '${model}' AND status = 'ready' AND device_mib_measured IS NOT NULL ORDER BY built_at DESC NULLS LAST LIMIT 1" \
            2> /dev/null | head -1 | tr -d '[:space:]')" || mib=""
    fi
    if [[ ! "$mib" =~ ^[0-9]+$ ]]; then
        mib="$(sed -n -E '/GPU_MIB_PER_INSTANCE/{s/.*string_value: *"([0-9]+)".*/\1/p;n;s/.*string_value: *"([0-9]+)".*/\1/p}' \
            "${PROJECT_DIR}/models/${model}/config.pbtxt" 2> /dev/null | head -1)" || mib=""
    fi
    [[ "$mib" =~ ^[0-9]+$ ]] && echo "$mib"
    return 0
}

# _compose_service_running PROJECT SERVICE: a container of the service is running. Compose names
# containers <project>-<service>-<n>, so the lookup uses its labels
# (https://docs.docker.com/reference/compose-file/services/#labels), never a name.
_compose_service_running() {
    [[ -n "$(docker ps -q --filter "label=com.docker.compose.project=$1" \
        --filter "label=com.docker.compose.service=$2" 2> /dev/null)" ]]
}

# _gpu_crop_floor_mib: the planning figure of the crop encoder at the configured PE_CROP_SIZE (MiB).
# setup-openprocessor.sh holds the same table (a test keeps them equal). A recorded or
# measured figure below it is a reading of the other size's engine and is never used.
_gpu_crop_floor_mib() {
    case "$(_env_value PE_CROP_SIZE)" in
        336) echo 1024 ;;
        *) echo 768 ;;
    esac
}

# Explain where the PE encoders run and refuse a FRAME_ENGINE_GPU_ID that this
# host cannot honour (missing card, mixed architectures, no room).
_gpu_plan_placement() {
    local ids pe_mib running=0 project table out line rc=0 primary_mib
    ids="$(_env_value FRAME_ENGINE_GPU_ID)"
    ids="${ids:-0}"
    if ! command -v nvidia-smi &> /dev/null; then
        log_warn "nvidia-smi not found: the placement of FRAME_ENGINE_GPU_ID=${ids} is not verified"
        return 0
    fi
    # The engine runs one instance of each PE encoder on every listed card (neither config pins gpus).
    local frame_mib crop_mib
    frame_mib="$(_gpu_model_mib pe_image_encoder)"
    crop_mib="$(_gpu_model_mib pe_crop_encoder)"
    local crop_floor
    crop_floor="$(_gpu_crop_floor_mib)"
    ((${crop_mib:-0} >= crop_floor)) || crop_mib="$crop_floor"
    pe_mib=$((${frame_mib:-1536} + crop_mib))
    project="$(_env_value COMPOSE_PROJECT_NAME)"
    if command -v docker &> /dev/null \
        && _compose_service_running "${project:-openprocessor}" frame-engine; then
        running=1
    fi
    local profile
    profile="$(_env_value GPU_PROFILE)"
    profile="${profile:-standard}"
    case "$profile" in
        micro) primary_mib=3072 ;;
        minimal) primary_mib=8192 ;;
        small) primary_mib=10240 ;;
        library) primary_mib=5120 ;;
        full) primary_mib=17408 ;;
        *) primary_mib=12288 ;;
    esac
    table="$(nvidia-smi --query-gpu=index,name,memory.total,memory.used,compute_cap \
        --format=csv,noheader,nounits | awk -F', ' '{ print $1 "|" $2 "|" $3 "|" $4 "|" $5 }')"
    out="$(gpu_pe_placement "$ids" "$pe_mib" "$table" "$running" "$primary_mib")" || rc=$?
    echo "  PE encoders (frame + crop, about ${pe_mib} MiB per card):"
    while IFS= read -r line; do
        case "$line" in
            gpu=*) echo "    GPU ${line#gpu=}" ;;
            warn=*) log_warn "${line#warn=}" ;;
            problem=*) log_error "${line#problem=}" ;;
        esac
    done <<< "$out"
    echo "  every other model runs on the primary card (the lowest id in FRAME_ENGINE_GPU_ID)"
    echo "  engine models (profile ${profile}): about ${primary_mib} MiB on GPU $(tr ',' '\n' <<< "$ids" | sort -n | head -1)"
    _gpu_plan_decode "$ids" "$table" "$running" "$primary_mib"
    return "$rc"
}

# Say what the frame engine takes on the primary card: every photo of an ingest goes through it, so
# there is no off switch. Refuses nothing: a card without room for the engine's size (.env, else the
# engine's defaults: the context plus its region plus its pool cap plus its lanes' buffers) only warns.
_gpu_plan_decode() {
    local ids="$1" table="$2" running="$3" primary_mib="$4" profile primary
    local decode_mib region pool lanes
    profile="$(_env_value GPU_PROFILE)"
    profile="${profile:-standard}"
    region="$(_env_value OP_FRAME_ENGINE_INPUT_MIB)"
    pool="$(_env_value OP_FRAME_ENGINE_POOL_MIB)"
    lanes="$(_env_value OP_FRAME_ENGINE_LANES)"
    decode_mib=$((FRAME_ENGINE_CONTEXT_MIB + ${region:-1024} + ${pool:-4096} + ${lanes:-0} * FRAME_ENGINE_LANE_MIB))
    echo "  Frame engine (ingest): the frame engine holds about ${decode_mib} MiB on the primary card"
    primary="$(tr ',' '\n' <<< "$ids" | sort -n | head -1)"
    local idx name total used cc need=$((primary_mib + decode_mib)) have
    # shellcheck disable=SC2034  # name and cc are positional fields of the nvidia-smi row
    while IFS='|' read -r idx name total used cc; do
        [[ "$idx" == "$primary" ]] || continue
        # A running engine already holds its models, so only the card's total can be judged then.
        if [[ "$running" == 1 ]]; then have=$total; else have=$((total - used)); fi
        if ((have < need)); then
            log_warn "GPU ${idx} has ${have} MiB $([[ "$running" == 1 ]] && echo total || echo free); the ${profile} profile's models (${primary_mib} MiB) plus the frame engine (${decode_mib} MiB) need about ${need} MiB. Without room the engine cannot hold its frames and ingest answers 503 engine_unavailable; use the profile's small engine sizes (openprocessor profile)"
        fi
    done <<< "$table"
}

# The local VLM's planned card memory (the catalog's vram_gb budget), only with the vlm profile on.
_gpu_plan_vlm_line() {
    local id vram
    [[ "$1" == *,vlm,* ]] || return 0
    id="$(_env_value VLM_CATALOG_ID)"
    [[ -n "$id" ]] || return 0
    vram="$(vlm_catalog_field "$id" vram_gb)" || return 0
    echo "  VLM (${id}): about ${vram} GB on GPU $(_env_value VLM_GPU_ID)"
}

cmd_gpu() {
    local sub="${1:-plan}"
    case "$sub" in
        plan)
            log_step "GPU plan (from .install/managed.env and .env)"
            # A project service is placed only when its compose profile is on (COMPOSE_PROFILES).
            local profiles
            profiles=",$(_env_value COMPOSE_PROFILES),"
            for key in FRAME_ENGINE_GPU_ID API_GPU_ID SEGMENTER_GPU_ID VLM_GPU_ID OP_TRAIN_GPU_ORDER EVALUATOR_GPU_ID MEDIA_GPU_ID GPU_PROFILE; do
                local value
                case "$key" in
                    SEGMENTER_GPU_ID) [[ "$profiles" == *,segmenter,* ]] || continue ;;
                    VLM_GPU_ID) [[ "$profiles" == *,vlm,* ]] || continue ;;
                    OP_TRAIN_GPU_ORDER) [[ "$profiles" == *,training,* ]] || continue ;;
                esac
                value="$(_env_value "$key")"
                echo "  ${key}=${value:-<unset>}"
            done
            _gpu_plan_vlm_line "$profiles"
            _gpu_plan_placement
            ;;
        *)
            log_error "unknown gpu subcommand: $sub"
            return 1
            ;;
    esac
}

cmd_vlm() {
    local sub="${1:-list}"
    shift 2> /dev/null || true
    case "$sub" in
        list)
            log_step "VLM catalog"
            printf '%-20s %-10s %-8s %-10s\n' "id" "licence" "vram_gb" "status"
            while IFS=$'\t' read -r id _repo licence vram _sctx _mctx _maximg status _rank _gated _key; do
                printf '%-20s %-10s %-8s %-10s\n' "$id" "$licence" "$vram" "$status"
            done < <(vlm_catalog_rows)
            ;;
        status) _vlm_status ;;
        use) _vlm_use "$@" ;;
        apply) _vlm_apply "$@" ;;
        probe) _vlm_probe ;;
        key)
            local action="${1:-}" slug="${2:-}"
            if [[ "$action" != "set" || -z "$slug" ]]; then
                log_error "usage: openprocessor vlm key set <slug>"
                return 2
            fi
            if [[ ! "$slug" =~ ^[a-z0-9][a-z0-9_-]{0,63}$ ]]; then
                log_error "slug must match [a-z0-9][a-z0-9_-]{0,63}"
                return 2
            fi
            if ! { : < /dev/tty; } 2> /dev/null; then
                log_error "no terminal to read the key from"
                return 2
            fi
            (
                umask 077
                mkdir -p "${PROJECT_DIR}/secrets/vlm"
            )
            chmod 700 "${PROJECT_DIR}/secrets" "${PROJECT_DIR}/secrets/vlm"
            local key_value=""
            printf "VLM API key for '%s' (input hidden): " "$slug" > /dev/tty
            IFS= read -rs key_value < /dev/tty || true
            printf '\n' > /dev/tty
            [[ -n "$key_value" ]] || {
                log_error "empty key"; return 2
            }
            (
                umask 077
                printf '%s' "$key_value" > "${PROJECT_DIR}/secrets/vlm/${slug}"
            )
            key_value=""
            chmod 600 "${PROJECT_DIR}/secrets/vlm/${slug}"
            log_success "stored secrets/vlm/${slug} (mode 600); reference it as secret:${slug}"
            ;;
        *)
            log_error "unknown vlm subcommand: $sub"
            return 1
            ;;
    esac
}

cmd_train_mode() {
    local mode="${1:-}" state="${PROJECT_DIR}/.install/train_mode" trn seg services=(vlm)
    trn="$(_env_value OP_TRAIN_GPU_ORDER)"
    seg="$(_env_value SEGMENTER_GPU_ID)"
    if [[ -n "$trn" && "$trn" == "$seg" ]]; then
        services+=(segmenter)
    fi
    case "$mode" in
        on)
            log_step "train-mode on: stopping ${services[*]} for the training run"
            dc stop "${services[@]}"
            (
                umask 077
                mkdir -p "${PROJECT_DIR}/.install"
                printf 'on %s\n' "${services[*]}" > "$state"
            )
            log_success "train-mode on (stopped: ${services[*]})"
            ;;
        off)
            if [[ -f "$state" ]]; then
                read -r _ services_line < "$state" || true
                read -ra services <<< "${services_line:-vlm}"
            fi
            log_step "train-mode off: starting ${services[*]}"
            dc up -d "${services[@]}"
            (
                umask 077
                printf 'off\n' > "$state"
            )
            log_success "train-mode off (started: ${services[*]})"
            ;;
        *)
            log_error "usage: openprocessor train-mode on|off"
            return 2
            ;;
    esac
}
