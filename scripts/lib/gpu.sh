#!/bin/bash
# =============================================================================
# gpu.sh - GPU detection and profile selection for OpenProcessor
# =============================================================================

# Avoid redefining if already sourced
[[ -n "${_GPU_SH_LOADED:-}" ]] && return 0
_GPU_SH_LOADED=1

# Source colors if not already loaded
_GPU_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=colors.sh
[[ -z "${NC:-}" ]] && source "${_GPU_SH_DIR}/colors.sh"

# =============================================================================
# GPU Detection
# =============================================================================

# Detect NVIDIA GPU information
# Sets: GPU_NAME, GPU_VRAM_MB, GPU_COMPUTE_CAP, GPU_COUNT
detect_gpu() {
    if ! command -v nvidia-smi &> /dev/null; then
        log_error "nvidia-smi not found. Please install NVIDIA drivers."
        return 1
    fi

    # Get GPU count
    GPU_COUNT=$(nvidia-smi --query-gpu=count --format=csv,noheader,nounits 2> /dev/null | head -1)
    if [[ -z "$GPU_COUNT" ]] || [[ "$GPU_COUNT" -eq 0 ]]; then
        log_error "No NVIDIA GPUs detected."
        return 1
    fi

    # Get GPU info for first GPU (or specified GPU_ID)
    local gpu_id="${GPU_ID:-0}"

    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$gpu_id" 2> /dev/null)
    GPU_VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$gpu_id" 2> /dev/null)
    GPU_VRAM_USED_MB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu_id" 2> /dev/null)
    GPU_VRAM_USED_MB="${GPU_VRAM_USED_MB:-0}"

    # Get compute capability
    local compute_cap
    compute_cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$gpu_id" 2> /dev/null || echo "")
    if [[ -z "$compute_cap" ]]; then
        # Fallback: check via deviceQuery if available
        compute_cap="unknown"
    fi
    GPU_COMPUTE_CAP="$compute_cap"

    # Convert to GB for display
    GPU_VRAM_GB=$((GPU_VRAM_MB / 1024))

    export GPU_NAME GPU_VRAM_MB GPU_VRAM_USED_MB GPU_VRAM_GB GPU_COMPUTE_CAP GPU_COUNT

    log_debug "Detected GPU: $GPU_NAME ($GPU_VRAM_GB GB, compute $GPU_COMPUTE_CAP)"
    return 0
}

# List all available GPUs
list_gpus() {
    if ! command -v nvidia-smi &> /dev/null; then
        log_error "nvidia-smi not found."
        return 1
    fi

    echo -e "${CYAN}Available GPUs:${NC}"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | while IFS=',' read -r idx name mem; do
        echo "  [$idx] $name ($mem)"
    done
}

# Check if selected GPU has sufficient VRAM
check_gpu_memory() {
    local required_mb="${1:-6000}"

    detect_gpu || return 1

    if [[ "$GPU_VRAM_MB" -lt "$required_mb" ]]; then
        log_warn "GPU has ${GPU_VRAM_GB}GB VRAM, minimum ${required_mb}MB recommended."
        return 1
    fi

    return 0
}

# =============================================================================
# Profile Selection
# =============================================================================

# Profiles based on the card's FREE VRAM in whole GB (the same thresholds as
# _profile_for_free_gb in setup-openprocessor.sh; tests/installer/test_profile_rules_agree.py
# keeps the two equal)
# minimal:  <12GB  (6-8GB GPUs like RTX 3060, RTX 4060; a 12GB card with other users)
# small:    12-16GB (12GB GPUs like RTX 3080 Ti, RTX 3060 12GB): all models, one instance
#           each, engines built with the small TensorRT target (2 GB workspace, half max batch)
# standard: 16-40GB (16-24GB GPUs like RTX 4080, RTX 4090)
# full:     >=40GB (A6000, A100, etc.)

# Auto-select profile based on the detected GPU's free VRAM
select_profile() {
    detect_gpu || return 1

    local free_gb=$(((GPU_VRAM_MB - GPU_VRAM_USED_MB) / 1024))
    if ((free_gb < 12)); then
        SELECTED_PROFILE="minimal"
    elif ((free_gb < 16)); then
        SELECTED_PROFILE="small"
    elif ((free_gb < 40)); then
        SELECTED_PROFILE="standard"
    else
        SELECTED_PROFILE="full"
    fi

    export SELECTED_PROFILE
    log_debug "Auto-selected profile: $SELECTED_PROFILE (based on ${free_gb}GB free VRAM)"
}

# Get profile description
get_profile_description() {
    local profile="${1:-$SELECTED_PROFILE}"

    case "$profile" in
        minimal)
            echo "6-8GB VRAM (RTX 3060, RTX 4060) - Core models only"
            ;;
        small)
            echo "12-15GB VRAM (RTX 3080 Ti, RTX 3060 12GB) - All models, smaller engines, one instance each"
            ;;
        standard)
            echo "16-24GB VRAM (RTX 4080, RTX 4090) - All models"
            ;;
        full)
            echo "40GB+ VRAM (A6000, A100) - All models, max parallelism"
            ;;
        *)
            echo "Unknown profile"
            ;;
    esac
}

# Load profile configuration from JSON
load_profile() {
    local profile="${1:-$SELECTED_PROFILE}"
    local project_dir="${PROJECT_DIR:-$(dirname "$(dirname "$(dirname "${BASH_SOURCE[0]}")")")}"
    local profile_file="$project_dir/config_templates/profiles/${profile}.json"

    if [[ ! -f "$profile_file" ]]; then
        log_error "Profile not found: $profile_file"
        return 1
    fi

    # Parse JSON and export variables
    # Using simple grep/sed since jq may not be installed
    PROFILE_NAME=$(grep -o '"name"[[:space:]]*:[[:space:]]*"[^"]*"' "$profile_file" | cut -d'"' -f4)
    PROFILE_INSTANCE_COUNT=$(grep -o '"instance_count"[[:space:]]*:[[:space:]]*[0-9]*' "$profile_file" | grep -o '[0-9]*$')
    PROFILE_MAX_BATCH=$(grep -o '"max_batch_size"[[:space:]]*:[[:space:]]*[0-9]*' "$profile_file" | grep -o '[0-9]*$')

    PROFILE_FRAME_ENGINE_REGION_MIB=$(grep -o '"frame_engine_region_mib"[[:space:]]*:[[:space:]]*[0-9]*' "$profile_file" | grep -o '[0-9]*$')
    PROFILE_FRAME_ENGINE_POOL_MIB=$(grep -o '"frame_engine_pool_mib"[[:space:]]*:[[:space:]]*[0-9]*' "$profile_file" | grep -o '[0-9]*$')
    PROFILE_FRAME_ENGINE_BUDGET_MIB=$(grep -o '"frame_engine_budget_mib"[[:space:]]*:[[:space:]]*[0-9]*' "$profile_file" | grep -o '[0-9]*$')
    PROFILE_FRAME_ENGINE_LANES=$(grep -o '"frame_engine_lanes"[[:space:]]*:[[:space:]]*[0-9]*' "$profile_file" | grep -o '[0-9]*$')
    PROFILE_FRAME_ENGINE_WORKERS=$(grep -o '"frame_engine_workers"[[:space:]]*:[[:space:]]*[0-9]*' "$profile_file" | grep -o '[0-9]*$')

    export PROFILE_NAME PROFILE_INSTANCE_COUNT PROFILE_MAX_BATCH \
        PROFILE_FRAME_ENGINE_REGION_MIB PROFILE_FRAME_ENGINE_POOL_MIB PROFILE_FRAME_ENGINE_BUDGET_MIB \
        PROFILE_FRAME_ENGINE_LANES PROFILE_FRAME_ENGINE_WORKERS

    log_debug "Loaded profile: $PROFILE_NAME (instances=$PROFILE_INSTANCE_COUNT, batch=$PROFILE_MAX_BATCH)"
    return 0
}

# =============================================================================
# Docker GPU runtime validation
# =============================================================================

# Check Docker with NVIDIA runtime
validate_docker_nvidia() {
    if ! command -v docker &> /dev/null; then
        log_error "Docker not found. Please install Docker."
        return 1
    fi

    # Check if nvidia runtime is available
    # Captured first: `docker info | grep -q` under pipefail reads a match as a non-match when grep exits
    # before docker has written everything (SIGPIPE), about 1 run in 500.
    local docker_info_out
    docker_info_out="$(docker info 2> /dev/null)" || true
    if ! grep -q "nvidia" <<< "$docker_info_out"; then
        log_warn "NVIDIA Docker runtime not detected."
        log_info "Install: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"

        # Try a test container
        if docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi &> /dev/null; then
            log_success "Docker GPU access verified via --gpus flag."
            return 0
        else
            log_error "Cannot access GPU from Docker containers."
            return 1
        fi
    fi

    log_debug "Docker NVIDIA runtime available."
    return 0
}

# =============================================================================
# GPU Memory Check
# =============================================================================

# Check current GPU memory usage
check_gpu_memory_usage() {
    local gpu_id="${1:-0}"

    if ! command -v nvidia-smi &> /dev/null; then
        return 1
    fi

    local used free total
    read -r used free total < <(nvidia-smi --query-gpu=memory.used,memory.free,memory.total \
        --format=csv,noheader,nounits -i "$gpu_id" | tr ',' ' ')

    local used_gb=$((used / 1024))
    local free_gb=$((free / 1024))
    local total_gb=$((total / 1024))
    local percent_used=$((used * 100 / total))

    echo "GPU $gpu_id: ${used_gb}GB / ${total_gb}GB used (${percent_used}%), ${free_gb}GB free"
}

# Wait for GPU memory to be available
wait_for_gpu_memory() {
    local required_mb="${1:-4000}"
    local timeout="${2:-60}"
    local gpu_id="${GPU_ID:-0}"

    log_info "Waiting for ${required_mb}MB free GPU memory..."

    local elapsed=0
    while [[ $elapsed -lt $timeout ]]; do
        local free_mb
        free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu_id" 2> /dev/null)

        if [[ "$free_mb" -ge "$required_mb" ]]; then
            log_success "GPU memory available: ${free_mb}MB"
            return 0
        fi

        sleep 2
        elapsed=$((elapsed + 2))
    done

    log_error "Timeout waiting for GPU memory. Only ${free_mb}MB free."
    return 1
}

# =============================================================================
# PE encoder placement (FRAME_ENGINE_GPU_ID may list several GPUs)
# =============================================================================

# gpu_pe_placement IDS PE_MIB TABLE [TRITON_RUNNING] [PRIMARY_MIB]
#   IDS     FRAME_ENGINE_GPU_ID as written in .env: "1" or "0,2" (host indexes)
#   PE_MIB  GPU memory of one instance of each PE encoder (frame + crop)
#   TABLE   one GPU per line: index|name|total_mib|used_mib|compute_cap
#   TRITON_RUNNING=1: this stack's Triton already holds its memory, so a
#           shortfall of free memory is a warning, not a refusal
#   PRIMARY_MIB: memory the primary card needs for every Triton model (the
#           profile's budget); a 12 GB card is a PE-only secondary, not a primary
# Prints, one per line: primary=ID, pe_gpus=ID,ID, gpu=ID role=... lines,
# warn=... and problem=.... Returns 1 when there is any problem. Fails closed:
# a listed GPU the host does not have, a repeated id, cards of different
# compute capability (one TensorRT plan serves them all) or too little free
# memory all refuse.
gpu_pe_placement() {
    local ids_csv="$1" pe_mib="$2" table="$3" running="${4:-0}" primary_mib="${5:-0}"
    local -A name=() total=() used=() cc=()
    local -a have=() want=() problems=() warns=() listed=()
    local -A kinds=()
    local idx n t u c id seen=" " primary="" line free ccs="" need what

    while IFS='|' read -r idx n t u c; do
        [[ -z "$idx" ]] && continue
        have+=("$idx")
        name[$idx]="$n"
        total[$idx]="$t"
        used[$idx]="$u"
        cc[$idx]="$c"
    done <<< "$table"

    if [[ -z "$ids_csv" ]]; then
        problems+=("FRAME_ENGINE_GPU_ID is empty")
    else
        IFS=',' read -ra want <<< "$ids_csv"
    fi
    for id in "${want[@]}"; do
        id="${id// /}"
        if [[ ! "$id" =~ ^[0-9]+$ ]]; then
            problems+=("FRAME_ENGINE_GPU_ID entry '${id}' is not a GPU index")
        elif [[ "$seen" == *" ${id} "* ]]; then
            problems+=("GPU ${id} is listed twice in FRAME_ENGINE_GPU_ID")
        elif [[ -z "${total[$id]+x}" ]]; then
            problems+=("GPU ${id} is not present on this host (it has: $(
                IFS=,
                echo "${have[*]:-none}"
            ))")
            seen+="${id} "
        else
            seen+="${id} "
            listed+=("$id")
            if [[ -z "$primary" ]] || ((id < primary)); then primary=$id; fi
        fi
    done

    for id in "${listed[@]}"; do
        free=$((total[$id] - used[$id]))
        need=$pe_mib
        what="the PE encoder (frame and crop encoders) needs about ${pe_mib} MiB"
        if [[ "$id" == "$primary" ]] && ((primary_mib > pe_mib)); then
            need=$primary_mib
            what="the primary card runs every Triton model and needs about ${primary_mib} MiB (put a larger card first, i.e. give it the lowest id)"
        fi
        if ((free < need)); then
            line="GPU ${id} has ${free} MiB free; ${what}"
            if [[ "$running" == 1 ]]; then
                warns+=("${line} (Triton is running: its own memory is already counted as used)")
            else
                problems+=("$line")
            fi
        fi
        [[ " ${ccs} " == *" ${cc[$id]} "* ]] || ccs+="${cc[$id]} "
        kinds[${name[$id]}]=1
    done
    if (($(wc -w <<< "$ccs") > 1)); then
        problems+=("the listed GPUs have different compute capabilities (${ccs% }): one TensorRT plan cannot serve them all")
    fi
    if ((${#kinds[@]} > 1)); then
        warns+=("the listed GPUs are different models; the PE plan is built on one model, TensorRT warns when another loads it and the cards run at their own speed")
    fi

    if [[ -n "$primary" ]]; then
        echo "primary=${primary}"
        echo "pe_gpus=$(printf '%s\n' "${listed[@]}" | sort -n | paste -sd, -)"
        for id in $(printf '%s\n' "${listed[@]}" | sort -n); do
            local role=pe
            [[ "$id" == "$primary" ]] && role=primary
            echo "gpu=${id} role=${role} name=${name[$id]} total_mib=${total[$id]} free_mib=$((total[$id] - used[$id])) compute_cap=${cc[$id]}"
        done
    fi
    for line in "${warns[@]}"; do echo "warn=${line}"; done
    for line in "${problems[@]}"; do echo "problem=${line}"; done
    ((${#problems[@]} == 0))
}

# =============================================================================
# Print GPU Summary
# =============================================================================

print_gpu_summary() {
    detect_gpu || return 1

    echo ""
    echo -e "${BOLD}GPU Configuration${NC}"
    echo "-------------------------------------------"
    echo -e "  GPU:              ${GREEN}$GPU_NAME${NC}"
    echo -e "  VRAM:             ${GPU_VRAM_GB}GB"
    echo -e "  Compute Cap:      $GPU_COMPUTE_CAP"
    echo -e "  GPU Count:        $GPU_COUNT"

    if [[ -n "${SELECTED_PROFILE:-}" ]]; then
        echo -e "  Selected Profile: ${CYAN}$SELECTED_PROFILE${NC}"
        echo -e "  Profile Info:     $(get_profile_description "$SELECTED_PROFILE")"
    fi

    echo "-------------------------------------------"
    check_gpu_memory_usage "${GPU_ID:-0}"
    echo ""
}

# =============================================================================
# One Triton server per card (installer-generated overlay)
# =============================================================================

# gpu_topo_cpusets TOPO_TEXT
#   TOPO_TEXT  the output of `nvidia-smi topo -m`
# Prints one line per GPU row: index|cpu_list (the "CPU Affinity" column, e.g. 0-11,24-35).
# Returns 1 when the matrix has no GPU row with a CPU affinity. The affinity column sits right
# after the matrix cells: one cell per header entry before the "CPU" column (GPUs and NICs).
gpu_topo_cpusets() {
    local text="$1" line cells=0 found=0 tok
    local -a f
    text="$(sed -E 's/\x1B\[[0-9;]*m//g' <<< "$text")"
    while IFS= read -r line; do
        read -ra f <<< "$line"
        if ((cells == 0)); then
            for tok in "${f[@]}"; do
                [[ "$tok" == CPU ]] && break
                [[ "$tok" =~ ^(GPU|NIC)[0-9]+$ ]] && cells=$((cells + 1))
            done
            continue
        fi
        if [[ "${f[0]:-}" =~ ^GPU([0-9]+)$ && -n "${f[$((cells + 1))]:-}" ]]; then
            echo "${BASH_REMATCH[1]}|${f[$((cells + 1))]}"
            found=1
        fi
    done <<< "$text"
    ((found == 1))
}

# gpu_triton_cards_overlay IDS TOPO_TEXT
#   IDS  FRAME_ENGINE_GPU_ID as written in .env ("0,2": host indexes, two or more cards)
# Prints docker-compose.triton-cards.yml: `triton-server` keeps the lowest listed card (the
# primary, where every Triton model runs) and every other card gets `triton-server-<slot>`,
# an extension of it with no published ports; each is pinned (cpuset) to the CPUs of the
# card's NUMA node, from the topology matrix. Fails closed: a card with no CPU affinity in
# the matrix, a repeated or non-numeric id, or fewer than two cards prints nothing, returns 1.
gpu_triton_cards_overlay() {
    local ids_csv="$1" topo="$2" id primary="" seen=" " map
    local -a want=() sorted=()
    local -A cpus=()
    map="$(gpu_topo_cpusets "$topo")" || {
        echo "no CPU affinity in the topology matrix" >&2; return 1
    }
    while IFS='|' read -r id c; do cpus[$id]="$c"; done <<< "$map"
    IFS=',' read -ra want <<< "$ids_csv"
    for id in "${want[@]}"; do
        id="${id// /}"
        [[ "$id" =~ ^[0-9]+$ ]] || {
            echo "GPU id '${id}' is not an index" >&2; return 1
        }
        [[ "$seen" == *" ${id} "* ]] && {
            echo "GPU ${id} is listed twice" >&2; return 1
        }
        [[ -n "${cpus[$id]:-}" ]] || {
            echo "GPU ${id} has no CPU affinity in the matrix" >&2; return 1
        }
        seen+="${id} "
        sorted+=("$id")
    done
    ((${#sorted[@]} >= 2)) || {
        echo "one card needs no per-card overlay" >&2; return 1
    }
    mapfile -t sorted < <(printf '%s\n' "${sorted[@]}" | sort -n)
    primary="${sorted[0]}"
    echo "# Written by the installer from FRAME_ENGINE_GPU_ID and \`nvidia-smi topo -m\`; do not edit."
    echo "services:"
    for id in "${sorted[@]}"; do
        if [[ "$id" == "$primary" ]]; then
            echo "  triton-server:"
        else
            echo "  triton-server-${id}:"
            echo "    extends:"
            echo "      file: docker-compose.yml"
            echo "      service: triton-server"
            echo "    ports: !override []"
        fi
        echo "    cpuset: \"${cpus[$id]}\""
        echo "    deploy:"
        echo "      resources:"
        echo "        reservations:"
        echo "          devices: !override"
        echo "            - driver: nvidia"
        echo "              device_ids: [ '${id}' ]"
        echo "              capabilities:"
        echo "                - gpu"
    done
}
