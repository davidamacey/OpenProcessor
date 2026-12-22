# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# The evidence of a stack or an install of scripts/test/round.sh, saved before anything can take it away: a red is read
# from <out>/evidence/<name>/<when>/ and never needs a second run to see its logs. <name> is the name of the teardown
# recipe (the compose project of a stack, `inst-<project>` of an install) and <when> the tier or stage of the
# collection, so a later one (containers recreated or gone by then) never overwrites an earlier one.
#
# Sourced by round_core.sh for register_evidence and evidence_collect. evidence_collect runs this same file with `bash`,
# so that one `timeout` bounds the whole collection of one stack.
#
# The containers are found by the labels compose gives them, so no compose file is needed: `docker compose -p` with no
# file reads the project from its containers (https://docs.docker.com/reference/cli/docker/compose/logs/,
# https://docs.docker.com/reference/cli/docker/compose/ps/).

EVIDENCE_BOUND_S=${EVIDENCE_BOUND_S:-180}
# The last lines kept of a service that no cause is usually read from (_evidence_whole_log names the others).
EVIDENCE_TAIL_LINES=20000

# register_evidence NAME TEXT: shell text that collects what only the owner of NAME knows, run at every collection of
# NAME with EVIDENCE_DIR set to its folder. Beside register_down.
register_evidence() {
    [[ $DRY == 1 ]] && return 0
    mkdir -p "$OUT/.evidence"
    printf '%s\n' "$2" > "$OUT/.evidence/$1.sh"
}

# evidence_collect NAME WHEN: nothing for a name with no teardown recipe (it was never started, or it is down).
evidence_collect() {
    local name=$1 when=$2 recipe="$OUT/.down/$1.sh" project dest dir
    [[ $DRY != 1 && -f $recipe ]] || return 0
    project=${name#inst-}
    dest="$OUT/evidence/$name/$when"
    mkdir -p "$dest"
    local -a folders=()
    # the folder of an install is the one its teardown recipe changes into
    for dir in "$OUT"/inst/*; do
        [[ -d $dir ]] && grep -qF -- "cd $(printf '%q' "$dir");" "$recipe" && folders+=("$dir")
    done
    EVIDENCE_ROUND="$OUT" timeout --kill-after=10 "$EVIDENCE_BOUND_S" bash "${BASH_SOURCE[0]}" "$project" "$dest" \
        "$(keys_dir "$project")/owner.key" "$OUT/.evidence/$name.sh" ${folders[@]+"${folders[@]}"} >> "$dest/collect.log" 2>&1 \
        || printf 'evidence of %s at %s is not complete: %s\n' "$name" "$when" "$dest/collect.log" >&2
}

# -- the collection (run by evidence_collect) ------------------------------------------------------------------

_evidence_docker() { timeout 45 docker "$@"; }

# _evidence_container PROJECT SERVICE...: the first container of the first of the services the project has.
_evidence_container() {
    local project=$1 service id
    shift
    for service in "$@"; do
        id=$(_evidence_docker ps -a -q --filter "label=com.docker.compose.project=$project" \
            --filter "label=com.docker.compose.service=$service" | head -1)
        [[ -n $id ]] && {
            printf '%s' "$id"; return 0
        }
    done
}

_evidence_address() {
    [[ -n $1 ]] || return 0
    _evidence_docker inspect -f '{{range .NetworkSettings.Networks}}{{println .IPAddress}}{{end}}' "$1" | head -1
}

# _evidence_get FILE URL [curl options]: the answer with its status, whatever the status is.
_evidence_get() {
    local file=$1 url=$2 code
    shift 2
    code=$(timeout 30 curl -sS --max-time 20 -o "$file.body" -w '%{http_code}' "$@" "$url")
    {
        printf 'GET %s -> HTTP %s\n' "$url" "${code:-none}"
        [[ -f $file.body ]] && cat "$file.body"
    } > "$file"
    rm -f "$file.body"
}

# What the API, its front and the engine say of themselves. The front is the service `front` in the harness stacks and
# `api` in an install; its metrics are on its internal listener (8001), the engine's on 8002.
_evidence_answers() {
    local project=$1 dest=$2 key=$3 front engine port base ip
    front=$(_evidence_container "$project" front api)
    if [[ -n $front ]]; then
        port=$(_evidence_docker ps -a --filter "id=$front" --format '{{.Ports}}' | grep -oE ':[0-9]+->8000/tcp' | head -1)
        port=${port#:}
        port=${port%%-*}
        if [[ -n $port ]]; then
            base="http://127.0.0.1:$port"
            _evidence_get "$dest/ready.txt" "$base/ready"
            if [[ -s $key ]]; then
                # the key is read by curl from a pipe: in no command line and no file
                _evidence_get "$dest/models.txt" "$base/models/" -H @<(printf 'Authorization: Bearer %s\n' "$(< "$key")")
                _evidence_get "$dest/models_catalog.txt" "$base/models/catalog" \
                    -H @<(printf 'Authorization: Bearer %s\n' "$(< "$key")")
            fi
        fi
        ip=$(_evidence_address "$front")
        [[ -n $ip ]] && _evidence_get "$dest/front_metrics.txt" "http://$ip:8001/metrics/front"
    fi
    engine=$(_evidence_container "$project" frame-engine)
    ip=$(_evidence_address "$engine")
    [[ -n $ip ]] && _evidence_get "$dest/engine_metrics.txt" "http://$ip:8002/metrics"
}

# _evidence_key_names FILE OUT: the names of the settings of an env file, never a value.
_evidence_key_names() {
    [[ -f $1 ]] || return 0
    sed -nE 's/^(export )?([A-Z][A-Z0-9_]*)=.*/\2/p' "$1" > "$2"
}

# What the installer left in an install folder. state.json keeps the values it wrote into .env under `starter_values`:
# only their names are kept.
_evidence_install() {
    local dir=$1 to=$2 timings
    mkdir -p "$to"
    [[ -f $dir/.install/install.log ]] && cp "$dir/.install/install.log" "$to/"
    [[ -d $dir/.install/logs ]] && cp -r "$dir/.install/logs" "$to/"
    timings=$(find "$dir/.install" -maxdepth 1 -name 'timings-*.tsv' 2> /dev/null | sort | tail -1)
    [[ -n $timings ]] && cp "$timings" "$to/"
    [[ -f $dir/.install/state.json ]] \
        && jq 'if has("starter_values") then .starter_values |= keys else . end' "$dir/.install/state.json" > "$to/state.json"
    _evidence_key_names "$dir/.env" "$to/env.keys"
    _evidence_key_names "$dir/.install/managed.env" "$to/managed.env.keys"
}

# The logs and phase records of the acceptance runs' work folders, by name only: a work folder also holds copies of the
# install's .env.
_evidence_acceptance() {
    local to=$1 work file
    for work in "$EVIDENCE_ROUND"/tmp/*/tmp.* "$EVIDENCE_ROUND"/seed/acceptance; do
        [[ -d $work ]] || continue
        for file in "$work"/*.log "$work"/*.out "$work"/*.jsonl "$work"/ev.*; do
            [[ -f $file ]] || continue
            mkdir -p "$to/$(basename "$work")"
            cp "$file" "$to/$(basename "$work")/"
        done
    done
}

# The services a cause is read from: their whole log is kept.
_evidence_whole_log() {
    case "$1" in
        api | api-py | front | frame-engine | db-migrate | *-worker) return 0 ;;
        *) return 1 ;;
    esac
}

_evidence_logs() {
    local project=$1 dest=$2 service
    local -a services=() whole=() rest=()
    mapfile -t services < <(_evidence_docker ps -a --filter "label=com.docker.compose.project=$project" \
        --format '{{.Label "com.docker.compose.service"}}' | sort -u)
    for service in ${services[@]+"${services[@]}"}; do
        [[ -n $service ]] || continue
        if _evidence_whole_log "$service"; then whole+=("$service"); else rest+=("$service"); fi
    done
    mkdir -p "$dest/logs"
    # the ones a cause is read from first: the bound of the collection cuts from the end
    for service in ${whole[@]+"${whole[@]}"}; do
        _evidence_docker compose -p "$project" logs --no-color --timestamps "$service" > "$dest/logs/$service.log" 2>&1
    done
    for service in ${rest[@]+"${rest[@]}"}; do
        _evidence_docker compose -p "$project" logs --no-color --timestamps --tail "$EVIDENCE_TAIL_LINES" "$service" \
            > "$dest/logs/$service.log" 2>&1
    done
}

# _evidence_run PROJECT DEST KEY_FILE EXTRA_TEXT_FILE [INSTALL_DIR...]: each part on its own, none stops the next.
_evidence_run() {
    local project=$1 dest=$2 key=$3 extra=$4 dir
    shift 4
    cd / || return 1 # no compose file of a checkout in reach: the project is read from its containers
    _evidence_docker compose -p "$project" ps -a --format json > "$dest/ps.json"
    {
        timeout 30 nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
        timeout 30 nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv
    } > "$dest/gpu.txt" 2>&1
    _evidence_answers "$project" "$dest" "$key"
    if (($# > 0)); then
        for dir in "$@"; do _evidence_install "$dir" "$dest/install/$(basename "$dir")"; done
        _evidence_acceptance "$dest/acceptance"
    fi
    [[ -f $extra ]] && EVIDENCE_DIR="$dest" timeout 60 bash "$extra"
    _evidence_logs "$project" "$dest"
    return 0
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    set -uo pipefail
    _evidence_run "$@"
fi
