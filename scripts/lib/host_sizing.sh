#!/bin/bash
# =============================================================================
# host_sizing.sh - defaults sized from this host
# =============================================================================
# Sourced by setup-openprocessor.sh and scripts/lib/config.sh.
# =============================================================================

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_HOST_SIZING_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_HOST_SIZING_SH_DIR" == */* ]] && _HOST_SIZING_SH_DIR="${_HOST_SIZING_SH_DIR%/*}" || _HOST_SIZING_SH_DIR=.
# shellcheck source=footprint.sh
source "${_HOST_SIZING_SH_DIR}/footprint.sh"

# api_workers_for_host -> API_WORKERS default: min(nproc, cap of the footprint) with the cap from
# footprint.sh (`standard` 32 on scale and 8 on home, `small` 2, `tiny` 1); OP_FOOTPRINT picks the footprint,
# `standard` when unset, and OP_LAYOUT the layout (the footprint's own when unset).
# uvicorn reads it as WEB_CONCURRENCY; the database, thread and engine-call pool shares per process shrink as it
# grows (src/config/api_pools.py).
api_workers_for_host() {
    footprint_api_workers "${OP_FOOTPRINT:-standard}" "${OP_LAYOUT:-}"
}

# host_memory_mb -> this host's memory in MB (OP_HOST_MEM_MB overrides; else MemTotal of
# ${OP_MEMINFO:-/proc/meminfo}); non-zero when it cannot be read.
host_memory_mb() {
    local mb="${OP_HOST_MEM_MB:-}"
    if [[ ! "$mb" =~ ^[0-9]+$ ]]; then
        local kb
        kb="$(awk '/^MemTotal:/ {print $2}' "${OP_MEMINFO:-/proc/meminfo}" 2> /dev/null)"
        [[ "$kb" =~ ^[0-9]+$ ]] || return 1
        mb=$((kb / 1024))
    fi
    ((mb >= 1)) || return 1
    echo "$mb"
}

# postgres_memory_for_host -> the PostgreSQL memory knobs docker-compose.yml reads, one KEY=VALUE per
# line. The container ceiling is a quarter of the host's memory, between 2 and 64 GB (the database
# shares the host with the engine, the API and the workers). Inside it, PostgreSQL 18's "Resource
# Consumption" guidance (https://www.postgresql.org/docs/18/runtime-config-resource.html): shared_buffers
# a quarter ("a reasonable starting value ... is 25% of the memory"), maintenance_work_mem a sixteenth up
# to 1 GB (index builds and VACUUM; each autovacuum worker may take as much), work_mem 16 MB, 32 MB from a
# 16 GB ceiling (per sort or hash node of each of up to max_connections sessions); effective_cache_size
# three quarters (a planner estimate, nothing is allocated: runtime-config-query, "Planner Cost
# Constants"). VectorChord's index build takes its own memory beside these (lists x sampling_factor
# sampled vectors; src/domain/vector_index.py bounds it).
postgres_memory_for_host() {
    local host limit work
    host="$(host_memory_mb)" || return 1
    limit=$((host / 4))
    ((limit < 2048)) && limit=2048
    ((limit > 65536)) && limit=65536
    work=16
    ((limit >= 16384)) && work=32
    local maintenance=$((limit / 16))
    ((maintenance > 1024)) && maintenance=1024
    echo "OP_PG_MEM_LIMIT=${limit}m"
    echo "OP_PG_SHARED_BUFFERS=$((limit / 4))MB"
    echo "OP_PG_EFFECTIVE_CACHE_SIZE=$((limit * 3 / 4))MB"
    echo "OP_PG_MAINTENANCE_WORK_MEM=${maintenance}MB"
    echo "OP_PG_WORK_MEM=${work}MB"
}

# host_sizing_defaults -> set API_WORKERS and the PostgreSQL memory knobs from this host
# (env_set_default keeps a value the user chose); non-zero when the CPU count or the memory cannot be
# read.
host_sizing_defaults() {
    local workers pg line
    workers="$(api_workers_for_host)" || {
        log_error "could not read the CPU count (nproc)"; return 1
    }
    env_set_default API_WORKERS "$workers"
    # A home footprint takes its PostgreSQL memory from the footprint table (footprint.sh), not from the host.
    case "${OP_FOOTPRINT:-standard}" in
        tiny | small) return 0 ;;
    esac
    pg="$(postgres_memory_for_host)" || {
        log_error "could not read the host memory (MemTotal)"; return 1
    }
    while IFS= read -r line; do
        env_set_default "${line%%=*}" "${line#*=}"
    done <<< "$pg"
}
