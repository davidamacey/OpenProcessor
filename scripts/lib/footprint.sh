#!/bin/bash
# =============================================================================
# footprint.sh - the one table of values per footprint (tiny | small | standard)
# =============================================================================
# Sourced by host_sizing.sh (and through it by setup-openprocessor.sh and config.sh), and by
# `openprocessor`. src/config/footprint.py is the Python twin; tests/test_footprint_tables.py keeps the two
# equal, the way pe_crop_mib is kept equal across files.
#
# EVERY NUMBER HERE IS A PROPOSAL (docs/design/deployment_profiles_plan.md sections 5.3, 5.4, 6.3, 7.1 and
# 7.2). The measurement wave (lane 10) replaces them, which changes numbers in this table and no code.
# An empty cell means the footprint does not set the key (the compose default, or today's behaviour, stays).
#
# Keys:
#   API_WORKERS_CAP                 uvicorn workers are min(nproc, cap)   (the one source of API_WORKERS)
#   OP_HOME_BULK_CONCURRENCY, OP_HOME_FAST_CONCURRENCY, OP_HOME_MAX_MEMORY_PER_CHILD_KB, OP_STOP_GRACE_HOME
#                                   the two merged Celery workers of the home layout
#   OP_HOME_BULK_MEM_LIMIT, OP_HOME_FAST_MEM_LIMIT, OP_HOME_API_MEM_LIMIT, OP_HOME_TRITON_MEM_RESERVATION
#                                   memory limits of the two workers and api-py, Triton's host-memory reservation
#                                   (docker-compose.home.yml; plan section 5.5)
#   OP_PG_*, OP_VALKEY_*            PostgreSQL and Valkey memory; `standard` equals the compose defaults
#   OP_DB_API_CONNECTIONS_TOTAL     database connections shared by every API process
#   OP_TRITON_ON_DEMAND, OP_TRITON_IDLE_UNLOAD_S, OP_STAGED_INGEST
#   OP_DEFAULT_TIERS                the tiers a fresh install of this footprint starts with
#   MIN_RAM_MIB                     RAM for Docker below which the install is refused (and `auto` steps up)
#   MIN_FREE_VRAM_MIB               free VRAM of the Triton card below which the install is refused
#   AUTO_MIN_FREE_VRAM_MIB          free VRAM from which `auto` picks this footprint
# By card (functions below): footprint_gpu_profile, footprint_preload.
# OP_REQUIRED_MODELS is derived, not a cell: for an on-demand footprint it is the preload list
# intersected with the install's models (plan section 6.6), written by the installer.
# =============================================================================

FOOTPRINTS=(tiny small standard)

# _footprint_row KEY -> "tiny|small|standard" cells of KEY; non-zero for an unknown key.
_footprint_row() {
    case "$1" in
        # standard stays at today's installer value (32) until lane 10's 8-versus-32 UI latency check
        # decides the cap (plan section 5.3); the compose default and env.template still say 8.
        API_WORKERS_CAP) echo '1|2|32' ;;
        OP_HOME_BULK_CONCURRENCY) echo '1|3|' ;;
        OP_HOME_FAST_CONCURRENCY) echo '3|3|' ;;
        OP_HOME_MAX_MEMORY_PER_CHILD_KB) echo '1200000|1000000|' ;;
        OP_STOP_GRACE_HOME) echo '210|210|' ;;
        OP_HOME_BULK_MEM_LIMIT) echo '1536m|3g|' ;;
        OP_HOME_FAST_MEM_LIMIT) echo '1g|1g|' ;;
        OP_HOME_API_MEM_LIMIT) echo '1g|1536m|' ;;
        OP_HOME_TRITON_MEM_RESERVATION) echo '1g|1536m|' ;;
        OP_PG_SHARED_BUFFERS) echo '256MB|512MB|1GB' ;;
        OP_PG_MAX_CONNECTIONS) echo '60|100|400' ;;
        OP_PG_MEM_LIMIT) echo '1g|2g|4g' ;;
        OP_PG_EFFECTIVE_CACHE_SIZE) echo '2GB|4GB|3GB' ;;
        OP_PG_WORK_MEM) echo '4MB|8MB|16MB' ;;
        OP_PG_MAINTENANCE_WORK_MEM) echo '64MB|256MB|256MB' ;;
        OP_VALKEY_MAXMEMORY) echo '128mb|256mb|1gb' ;;
        OP_VALKEY_MEM_LIMIT) echo '256m|512m|2g' ;;
        OP_DB_API_CONNECTIONS_TOTAL) echo '16|16|128' ;;
        OP_TRITON_ON_DEMAND) echo 'true|true|false' ;;
        OP_TRITON_IDLE_UNLOAD_S) echo '300|300|0' ;;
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

# footprint_api_workers FOOTPRINT -> API_WORKERS: min(nproc, cap). OP_NPROC overrides nproc (tests).
footprint_api_workers() {
    local cap n="${OP_NPROC:-}"
    cap="$(footprint_value "$1" API_WORKERS_CAP)" || return 1
    [[ "$n" =~ ^[0-9]+$ ]] || n="$(nproc 2> /dev/null)"
    [[ "$n" =~ ^[0-9]+$ ]] && ((n >= 1)) || return 1
    ((n > cap)) && n="$cap"
    echo "$n"
}

# footprint_gpu_profile FOOTPRINT FREE_GB -> the GPU profile the footprint allows on a card with FREE_GB
# whole GB free (plan section 4): `tiny` micro; `small` minimal from 8 GB and small from 12 GB, refused
# (non-zero, nothing printed) below 8; `standard` prints nothing and returns 0, the existing rule decides.
footprint_gpu_profile() {
    local free="$2"
    [[ "$free" =~ ^[0-9]+$ ]] || return 1
    case "$1" in
        tiny) echo micro ;;
        small)
            if ((free >= 12)); then
                echo small
            elif ((free >= 8)); then
                echo minimal
            else
                return 1
            fi
            ;;
        standard) ;;
        *) return 1 ;;
    esac
}

# footprint_preload FOOTPRINT FREE_GB -> OP_TRITON_PRELOAD: the Triton models loaded at start (plan section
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
