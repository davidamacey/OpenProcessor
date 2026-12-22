#!/bin/bash
# =============================================================================
# footprint.sh - the one table of values per footprint (tiny | small | standard), and the layouts
# =============================================================================
# Sourced by host_sizing.sh (and through it by setup-openprocessor.sh and config.sh), and by
# `openprocessor`. src/config/footprint.py is the Python twin; tests/test_footprint_tables.py keeps the two
# equal, the way pe_crop_mib is kept equal across files.
#
# EVERY NUMBER HERE IS A PROPOSAL (docs/design/deployment_profiles_plan.md sections 5.3, 5.4, 6.3, 7.1 and
# 7.2, docs/design/v080_rust/07_deployment_layouts_plan.md section 5). The measurement wave replaces them,
# which changes numbers in this table and no code.
# An empty cell means the footprint does not set the key (the compose default, or today's behaviour, stays).
#
# Keys:
#   API_WORKERS_CAP                 uvicorn workers are min(nproc, cap) on the scale layout (the one source of
#                                   API_WORKERS); API_WORKERS_CAP_HOME is the cap on the home layout
#   OP_HOME_BULK_CONCURRENCY, OP_HOME_FAST_CONCURRENCY, OP_HOME_MAX_MEMORY_PER_CHILD_KB
#                                   the two Celery workers inside the combined `api` container of the home layout
#   OP_HOME_APP_MEM_LIMIT           the one cgroup limit of that container: the sum of its members
#   OP_HOME_BACKUP_MEM_LIMIT        the backup runner, its own container on home (tiny 768m: with the 4352m combined
#                                   container it keeps the 8 GiB worst case under the 7.5 GiB bar)
#   OP_HOME_ENGINE_MEM_RESERVATION  the engine's host-memory reservation (deploy/compose/docker-compose.home.yml)
#   The OP_HOME_* cells are written only on the home layout; every footprint has one for the keys above except
#   the engine reservation, which `standard` leaves to the compose default.
#   OP_PG_*, OP_VALKEY_*            PostgreSQL and Valkey memory; `standard` equals the compose defaults
#   OP_DB_API_CONNECTIONS_TOTAL     database connections shared by every API process
#   OP_MODEL_ON_DEMAND, OP_MODEL_IDLE_UNLOAD_S, OP_STAGED_INGEST
#   OP_DEFAULT_TIERS                the tiers a fresh install of this footprint starts with
#   MIN_RAM_MIB                     RAM for Docker below which the install is refused (and `auto` steps up)
#   MIN_FREE_VRAM_MIB               free VRAM of the engine's card below which the install is refused
#   AUTO_MIN_FREE_VRAM_MIB          free VRAM from which `auto` picks this footprint
# By card (functions below): footprint_gpu_profile, footprint_preload.
# OP_REQUIRED_MODELS is derived, not a cell: for an on-demand footprint it is the preload list
# intersected with the install's models (plan section 6.6), written by the installer.
# =============================================================================

FOOTPRINTS=(tiny small standard)

# The layout is the packaging, a setting of its own beside the footprint (the sizes): `home` runs the app's
# processes in one combined container, `scale` runs one container per queue. `home` works with every footprint;
# `scale` needs `standard`. An install made before layouts existed keeps its shape: tiny and small are home,
# standard is scale (plan 07 section 5, decision D2).
LAYOUTS=(home scale)

# _footprint_row KEY -> "tiny|small|standard" cells of KEY; non-zero for an unknown key.
_footprint_row() {
    case "$1" in
        # standard stays at today's installer value (32) until lane 10's 8-versus-32 UI latency check
        # decides the cap (plan section 5.3); the compose default and env.template still say 8.
        API_WORKERS_CAP) echo '1|2|32' ;;
        # The compose default is 8; on home the one container holds the workers' memory too.
        API_WORKERS_CAP_HOME) echo '1|2|8' ;;
        OP_HOME_BULK_CONCURRENCY) echo '1|3|4' ;;
        OP_HOME_FAST_CONCURRENCY) echo '3|3|3' ;;
        OP_HOME_MAX_MEMORY_PER_CHILD_KB) echo '1200000|1000000|1200000' ;;
        # tiny: front 256, uvicorn 1024, worker 1536, worker-fast 1024, beat 512. small: 256, 1536, 3072, 1024, 512.
        # standard: front 256, 8 uvicorn processes at about 0.4 GiB, 4 bulk slots at the 1.2 GB child cap, 3 fast slots,
        # beat. The curation tier's two stream workers add 512m in the overlay.
        OP_HOME_APP_MEM_LIMIT) echo '4352m|6400m|12g' ;;
        OP_HOME_BACKUP_MEM_LIMIT) echo '768m|2g|2g' ;;
        OP_HOME_ENGINE_MEM_RESERVATION) echo '1g|1536m|' ;;
        OP_PG_SHARED_BUFFERS) echo '256MB|512MB|1GB' ;;
        OP_PG_MAX_CONNECTIONS) echo '64|100|400' ;;
        OP_PG_MEM_LIMIT) echo '1g|2g|4g' ;;
        OP_PG_EFFECTIVE_CACHE_SIZE) echo '2GB|4GB|3GB' ;;
        OP_PG_WORK_MEM) echo '4MB|8MB|16MB' ;;
        OP_PG_MAINTENANCE_WORK_MEM) echo '64MB|256MB|256MB' ;;
        OP_VALKEY_MAXMEMORY) echo '128mb|256mb|1gb' ;;
        OP_VALKEY_MEM_LIMIT) echo '256m|512m|2g' ;;
        OP_DB_API_CONNECTIONS_TOTAL) echo '16|16|128' ;;
        OP_MODEL_ON_DEMAND) echo 'true|true|false' ;;
        OP_MODEL_IDLE_UNLOAD_S) echo '300|300|0' ;;
        OP_STAGED_INGEST) echo 'true|false|false' ;;
        OP_DEFAULT_TIERS) echo 'core,cropwright|core,cropwright|' ;;
        MIN_RAM_MIB) echo '7168|14336|28672' ;;
        MIN_FREE_VRAM_MIB) echo '3277|7168|8192' ;;
        AUTO_MIN_FREE_VRAM_MIB) echo '3277|7168|14336' ;;
        *) return 1 ;;
    esac
}

# footprint_valid NAME -> 0 when NAME is a footprint.
footprint_valid() {
    local f
    for f in "${FOOTPRINTS[@]}"; do [[ "$1" == "$f" ]] && return 0; done
    return 1
}

# footprint_value FOOTPRINT KEY -> the cell (possibly empty); non-zero for an unknown footprint or key.
footprint_value() {
    footprint_valid "$1" || return 1
    local row col=0 f cells
    row="$(_footprint_row "$2")" || return 1
    for f in "${FOOTPRINTS[@]}"; do
        [[ "$f" == "$1" ]] && break
        col=$((col + 1))
    done
    IFS='|' read -ra cells <<< "${row}|"
    printf '%s\n' "${cells[col]:-}"
}

# layout_valid NAME -> 0 when NAME is a layout.
layout_valid() {
    local l
    for l in "${LAYOUTS[@]}"; do [[ "$1" == "$l" ]] && return 0; done
    return 1
}

# layout_for_footprint FOOTPRINT -> the layout an install of that footprint has when it records none (decision D2).
layout_for_footprint() {
    case "$1" in
        tiny | small) echo home ;;
        standard) echo scale ;;
        *) return 1 ;;
    esac
}

# layout_pair_valid LAYOUT FOOTPRINT -> 0 when the pair is allowed: `home` with any footprint, `scale` with `standard`.
layout_pair_valid() {
    layout_valid "$1" && footprint_valid "$2" || return 1
    [[ "$1" == home || "$2" == standard ]]
}

# layout_line LAYOUT -> the one line the installer's plan and `openprocessor layout show` / `config show` print.
layout_line() {
    case "$1" in
        home) echo "LAYOUT home: 8 containers (api runs front, api-py, worker, worker-fast, beat)" ;;
        scale) echo "LAYOUT scale: one container per queue (19 containers with the default tiers)" ;;
        *) return 1 ;;
    esac
}

# footprint_api_workers FOOTPRINT [LAYOUT] -> API_WORKERS: min(nproc, cap), the home cap on the home layout (the
# layout of the footprint when none is given). OP_NPROC overrides nproc (tests).
footprint_api_workers() {
    local cap n="${OP_NPROC:-}" layout="${2:-}" key=API_WORKERS_CAP
    [[ -n "$layout" ]] || layout="$(layout_for_footprint "$1")" || return 1
    [[ "$layout" != home ]] || key=API_WORKERS_CAP_HOME
    cap="$(footprint_value "$1" "$key")" || return 1
    [[ "$n" =~ ^[0-9]+$ ]] || n="$(nproc 2> /dev/null)"
    [[ "$n" =~ ^[0-9]+$ ]] && ((n >= 1)) || return 1
    ((n > cap)) && n="$cap"
    echo "$n"
}

# The free VRAM of the engine's card, in MiB, from which it is in a class. A 12 GB card with a display on it has
# about 12,200 MiB free, 11 whole GiB, so the 12 GB class starts at 11 GiB. Twins in src/config/footprint.py.
SMALL_MIN_FREE_MIB=11264
MINIMAL_MIN_FREE_MIB=8192

# footprint_gpu_profile FOOTPRINT FREE_MIB -> the GPU profile the footprint allows on a card with FREE_MIB
# free: `tiny` micro; `small` minimal from MINIMAL_MIN_FREE_MIB and small from SMALL_MIN_FREE_MIB, refused
# (non-zero, nothing printed) below the first; `standard` prints nothing and returns 0, the existing rule decides.
footprint_gpu_profile() {
    local free="$2"
    [[ "$free" =~ ^[0-9]+$ ]] || return 1
    case "$1" in
        tiny) echo micro ;;
        small)
            if ((free >= SMALL_MIN_FREE_MIB)); then
                echo small
            elif ((free >= MINIMAL_MIN_FREE_MIB)); then
                echo minimal
            else
                return 1
            fi
            ;;
        standard) ;;
        *) return 1 ;;
    esac
}

# footprint_preload FOOTPRINT FREE_GB -> OP_MODEL_PRELOAD: the models the engine loads at start (plan section
# 6.3). `standard` prints nothing (the compose default is today's full list); `small` adds OCR from 12 GB.
footprint_preload() {
    local free="$2"
    [[ "$free" =~ ^[0-9]+$ ]] || return 1
    case "$1" in
        tiny) echo 'yolov11_small_trt_end2end,pe_image_encoder' ;;
        small)
            local list='yolov11_small_trt_end2end,scrfd_10g_bnkps_uint8,arcface_w600k_r50_uint8,pe_image_encoder,pe_text_encoder'
            ((free >= 12)) && list+=',paddleocr_det_trt_uint8,paddleocr_rec_trt_uint8'
            echo "$list"
            ;;
        standard) ;;
        *) return 1 ;;
    esac
}

# _footprint_gib MIB -> "7.0": the MiB figure in GiB with one decimal, for the words of a refusal.
_footprint_gib() {
    printf '%d.%d\n' "$(($1 / 1024))" "$((($1 % 1024) * 10 / 1024))"
}

# footprint_auto RAM_MIB FREE_MIB -> the footprint `auto` picks (plan section 7.2): the largest whose RAM floor
# (MIN_RAM_MIB) and free-VRAM floor (AUTO_MIN_FREE_VRAM_MIB) the host holds. RAM_MIB is the memory Docker gets
# (the WSL VM's limit under WSL2), FREE_MIB the free VRAM of the engine's card. Prints nothing and returns
# non-zero when even `tiny` does not fit, or a reading is not a number.
footprint_auto() {
    local ram="$1" free="$2" f pick=""
    [[ "$ram" =~ ^[0-9]+$ && "$free" =~ ^[0-9]+$ ]] || return 1
    for f in "${FOOTPRINTS[@]}"; do
        if ((ram >= $(footprint_value "$f" MIN_RAM_MIB) && free >= $(footprint_value "$f" AUTO_MIN_FREE_VRAM_MIB))); then
            pick="$f"
        fi
    done
    [[ -n "$pick" ]] || return 1
    echo "$pick"
}

# footprint_fits FOOTPRINT RAM_MIB FREE_MIB -> 0 when the host holds the footprint's floors (MIN_RAM_MIB, then
# MIN_FREE_VRAM_MIB). Otherwise prints why, in words for the user, and returns 1.
footprint_fits() {
    local name="$1" ram="$2" free="$3" need_ram need_free
    need_ram="$(footprint_value "$name" MIN_RAM_MIB)" || {
        echo "unknown footprint '${name}' (known: ${FOOTPRINTS[*]})"; return 1
    }
    need_free="$(footprint_value "$name" MIN_FREE_VRAM_MIB)"
    [[ "$ram" =~ ^[0-9]+$ && "$free" =~ ^[0-9]+$ ]] || {
        echo "footprint ${name}: the host's RAM or free VRAM could not be read"; return 1
    }
    if ((ram < need_ram)); then
        echo "footprint ${name} needs $(_footprint_gib "$need_ram") GiB of RAM for Docker and this host gives it $(_footprint_gib "$ram") GiB"
        return 1
    fi
    if ((free < need_free)); then
        echo "footprint ${name} needs $(_footprint_gib "$need_free") GiB of free VRAM on the engine's card and it has $(_footprint_gib "$free") GiB"
        return 1
    fi
}

# The table keys that are .env settings (the rest, API_WORKERS_CAP, API_WORKERS_CAP_HOME, the floors and
# OP_DEFAULT_TIERS, are read by the installer and written nowhere). The OP_HOME_* keys are written on the home
# layout only. tests/installer/test_footprint_choice.py keeps this list and that set equal to the table.
FOOTPRINT_ENV_KEYS=(
    OP_HOME_BULK_CONCURRENCY OP_HOME_FAST_CONCURRENCY OP_HOME_MAX_MEMORY_PER_CHILD_KB
    OP_HOME_APP_MEM_LIMIT OP_HOME_BACKUP_MEM_LIMIT OP_HOME_ENGINE_MEM_RESERVATION
    OP_PG_SHARED_BUFFERS OP_PG_MAX_CONNECTIONS OP_PG_MEM_LIMIT OP_PG_EFFECTIVE_CACHE_SIZE OP_PG_WORK_MEM
    OP_PG_MAINTENANCE_WORK_MEM OP_VALKEY_MAXMEMORY OP_VALKEY_MEM_LIMIT OP_DB_API_CONNECTIONS_TOTAL
    OP_MODEL_ON_DEMAND OP_MODEL_IDLE_UNLOAD_S OP_STAGED_INGEST
)

# The residency of an install without the curation tier (docs/design/v080_rust/19_library_gpu_memory_plan.md,
# mechanism 1). It runs the photo-library stages only, so the stages it leaves off never load their models: every
# model loads on first use and unloads after this many idle seconds (the cells `tiny` and `small` already have), and
# only the active encoder's text tower stays preloaded (compose_model_preload). With the curation tier, which
# clusters and labels with the whole model set, the footprint's cells decide as before.
# src/config/footprint.py (LIBRARY_RESIDENCY, residency_for) is the Python twin; tests keep them equal.
LIBRARY_ON_DEMAND=true
LIBRARY_IDLE_UNLOAD_S=300

# tiers_lack_curation TIERS -> 0 when TIERS (comma or space separated) is a recorded list without `curation`.
# An empty list is an install that records no tiers: it keeps today's behaviour.
tiers_lack_curation() {
    local list="${1//[[:space:]]/,}"
    [[ -n "${list//,/}" && ",${list}," != *,curation,* ]]
}

# residency_lines TIERS -> the KEY=VALUE lines the residency of an install without the curation tier sets, and
# nothing for an install with it (or with no recorded tiers).
residency_lines() {
    tiers_lack_curation "$1" || return 0
    echo "OP_MODEL_ON_DEMAND=${LIBRARY_ON_DEMAND}"
    echo "OP_MODEL_IDLE_UNLOAD_S=${LIBRARY_IDLE_UNLOAD_S}"
}

# footprint_env_lines FOOTPRINT FREE_MIB [LAYOUT] -> the KEY=VALUE lines the installer and `openprocessor layout set`
# and `footprint set` write into .env: OP_FOOTPRINT always; for tiny and small every non-empty cell of the table
# and OP_MODEL_PRELOAD for the card (footprint_preload); on the home layout the OP_HOME_* cells too, which for
# `standard` are all it writes (its other values are the compose defaults and the host-sized PostgreSQL and
# worker values of host_sizing.sh; a test keeps those `standard` cells equal to the compose defaults). LAYOUT
# defaults to the footprint's own; a pair that is not valid (scale below standard) is refused.
footprint_env_lines() {
    local name="$1" layout="${3:-}" key cell preload
    footprint_valid "$name" || return 1
    [[ -n "$layout" ]] || layout="$(layout_for_footprint "$name")" || return 1
    layout_pair_valid "$layout" "$name" || return 1
    echo "OP_FOOTPRINT=${name}"
    for key in "${FOOTPRINT_ENV_KEYS[@]}"; do
        [[ "$layout" == home || "$key" != OP_HOME_* ]] || continue
        [[ "$name" != standard || "$key" == OP_HOME_* ]] || continue
        cell="$(footprint_value "$name" "$key")"
        [[ -z "$cell" ]] || echo "${key}=${cell}"
    done
    [[ "$name" != standard ]] || return 0
    [[ "$2" =~ ^[0-9]+$ ]] || return 1
    preload="$(footprint_preload "$name" "$(($2 / 1024))")" || return 1
    [[ -z "$preload" ]] || echo "OP_MODEL_PRELOAD=${preload}"
}
