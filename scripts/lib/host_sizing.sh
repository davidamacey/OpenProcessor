#!/bin/bash
# =============================================================================
# host_sizing.sh - defaults sized from this host
# =============================================================================
# Sourced by setup-openprocessor.sh and scripts/lib/config.sh.
# =============================================================================

# api_workers_for_host -> API_WORKERS default: min(nproc, 32). uvicorn reads it as WEB_CONCURRENCY;
# the database, thread and Triton pool shares per process shrink as it grows (src/config/api_pools.py).
api_workers_for_host() {
    local n="${OP_NPROC:-}"
    [[ "$n" =~ ^[0-9]+$ ]] || n="$(nproc 2>/dev/null)"
    [[ "$n" =~ ^[0-9]+$ ]] && (( n >= 1 )) || return 1
    (( n > 32 )) && n=32
    echo "$n"
}

# host_sizing_defaults -> set API_WORKERS from this host (env_set_default keeps a value the user
# chose); non-zero when the CPU count cannot be read.
host_sizing_defaults() {
    local workers
    workers="$(api_workers_for_host)" || { log_error "could not read the CPU count (nproc)"; return 1; }
    env_set_default API_WORKERS "$workers"
}
