#!/bin/bash
# =============================================================================
# cli_engine_clients.sh - `openprocessor engine-clients`: who may call the image engine
# =============================================================================
# The engine's clients are the [[client]] tables of secrets/engine/clients.toml, each with the secret of one
# file under secrets/engine/clients/. The engine mounts the folder, reads it at start and again on SIGHUP.
# Every change writes a file whole beside the old one, renames it over it and then tells the engine; one
# `flock` on the folder keeps two runs from losing each other's change. A secret is never printed and never
# an argument of a process. `publish` and `unpublish` open and close the engine's signed port on this host.
# Works on a product install and on the engine alone. Sourced by `openprocessor`, whose PROJECT_DIR,
# IS_CHECKOUT, DC_FILES, dc(), resolve_project, assert_project_owned and _env_value it uses.

# shellcheck source=scripts/lib/secrets_control_plane.sh
source "${SCRIPT_DIR}/lib/secrets_control_plane.sh"
# shellcheck source=scripts/lib/cropwright_access.sh
source "${SCRIPT_DIR}/lib/cropwright_access.sh"

_EC_USAGE="usage: openprocessor engine-clients list | add NAME [--class live|interactive|bulk|backfill] [--in-flight N] [--mount PATH]... | rotate NAME | remove NAME | check NAME | publish [--address IPV4] | unpublish"
# The product's own client: the engine's health check and every service of this install sign in as it.
_EC_PRODUCT=openprocessor
# Where the engine's container sees secrets/engine (the `frame-engine` mount of docker-compose.yml).
_EC_MOUNTED=/run/secrets/op_engine
# The engine's limits (engine/crates/op_vision_server/src/clients.rs): it does not start beyond them.
_EC_MAX_CLIENTS=16
_EC_MAX_MOUNTS=64
_EC_MAX_MOUNT_BYTES=128
_EC_DEFAULT_PORT=4620
_EC_LOCK_SECONDS=60
_EC_SEP=$'\x1f'

# One line per [[client]] table: name, class, calls in flight, operator, secret_file, mounts. Exit 3 on anything
# the engine's table does not have, so that a file this cannot rewrite faithfully is left to a person.
read -r -d '' _EC_RECORDS << 'AWK' || true
function unquote(v,   quote, rest, end) {
    sub(/^[ \t]+/, "", v)
    quote = substr(v, 1, 1)
    if (quote == "\"" || quote == "'") {
        rest = substr(v, 2)
        end = index(rest, quote)
        if (end && substr(rest, end + 1) ~ /^[ \t]*(#.*)?$/) return substr(rest, 1, end - 1)
        bad = 1
        return ""
    }
    sub(/[ \t]*(#.*)?$/, "", v)
    return v
}
function mounts_of(text,   out) {
    out = ""
    while (match(text, /"[^"]*"|'[^']*'/)) {
        out = out (out == "" ? "" : ",") substr(text, RSTART + 1, RLENGTH - 2)
        text = substr(text, RSTART + RLENGTH)
    }
    return out
}
function flush() {
    if (!tables) return
    if (name == "" || secret == "") bad = 1
    printf "%s%s%s%s%s%s%s%s%s%s%s\n", name, sep, class, sep, calls, sep, operator, sep, secret, sep, mounts
}
{ sub(/\r$/, "") }
in_array {
    line = $0
    sub(/^[ \t]*#.*/, "", line)
    array = array " " line
    if (line ~ /\][ \t]*(#.*)?$/) { in_array = 0; mounts = mounts_of(array) }
    next
}
/^[ \t]*(#.*)?$/ { next }
/^[ \t]*\[\[[ \t]*client[ \t]*\]\][ \t]*(#.*)?$/ {
    flush()
    tables++
    name = class = calls = operator = secret = mounts = ""
    next
}
tables && /^[ \t]*(name|secret_file|max_class|max_in_flight|mounts|operator)[ \t]*=/ {
    key = $0
    sub(/[ \t]*=.*/, "", key)
    sub(/^[ \t]*/, "", key)
    value = $0
    sub(/^[^=]*=[ \t]*/, "", value)
    if (key == "mounts") {
        if (value ~ /^\[.*\][ \t]*(#.*)?$/) mounts = mounts_of(value)
        else if (value ~ /^\[/) { in_array = 1; array = value }
        else bad = 1
    } else if (key == "name") name = unquote(value)
    else if (key == "secret_file") secret = unquote(value)
    else if (key == "max_class") class = unquote(value)
    else if (key == "max_in_flight") calls = unquote(value)
    else operator = unquote(value)
    next
}
{ bad = 1 }
END {
    flush()
    if (bad || in_array) exit 3
}
AWK

# The file without the table number `drop`: its header and fields. Comments and blank lines after its last field
# stay, because they belong to what follows.
read -r -d '' _EC_WITHOUT << 'AWK' || true
{ line[NR] = $0 }
/^[ \t]*\[\[[ \t]*client[ \t]*\]\]/ { start[++tables] = NR }
END {
    end = drop < tables ? start[drop + 1] - 1 : NR
    while (end > start[drop] && line[end] ~ /^[ \t\r]*(#.*)?$/) end--
    for (i = 1; i <= NR; i++) if (i < start[drop] || i > end) print line[i]
}
AWK

# Run in the engine's container: exit 0 when the serving engine catches SIGHUP (bit 0 of SigCgt, proc(5)). The
# default action of SIGHUP ends a process, and a restart loads every model again, so an engine without the
# handler is not signalled. $1 is /proc. The serving process is the container's first, or the child of its init.
read -r -d '' _EC_CATCHES_HUP << 'SH' || true
mask="$(cat "$1"/[0-9]*/status 2> /dev/null | awk '
    $1 == "Name:" { engine = $2 == "op-frame-engine" }
    $1 == "Pid:" { pid = $2 }
    $1 == "PPid:" { parent = $2 }
    $1 == "SigCgt:" && engine && (pid == 1 || parent == 1) { print $2 }
')"
case "$mask" in *[13579bdf]) exit 0 ;; esac
exit 1
SH

# Run in the engine's container: one signed ModelReady call as the client $1, with the secret of the file $2, by
# the engine's own health command, which signs in as a client of the clients file it is given. $3 = wrong: the
# same call with another secret, which an engine that checks clients refuses. ModelReady loads no model and takes
# none of the client's slots.
read -r -d '' _EC_SIGN_IN << 'SH' || true
set -eu
dir="$(mktemp -d)"
trap 'rm -f "$dir/clients.toml" "$dir/wrong"; rmdir "$dir"' EXIT
umask 077
file="$2"
if [ "${3:-}" = wrong ]; then
    file="$dir/wrong"
    printf 'engine-clients-check-with-a-wrong-secret-000000000000' > "$file"
fi
printf '[[client]]\nname = "%s"\nsecret_file = "%s"\nmax_class = "backfill"\nmax_in_flight = 1\nmounts = []\noperator = true\n' \
    "$1" "$file" > "$dir/clients.toml"
OP_FRAME_ENGINE_CLIENTS_FILE="$dir/clients.toml" op-frame-engine health --timeout-seconds 5 2>&1
SH

_ec_usage() {
    log_error "$_EC_USAGE"
    return 2
}

# _ec_secrets_dir -> the folder compose mounts as ${OP_SECRETS_DIR:-./secrets}. An installed folder ignores the
# shell's OP_SECRETS_DIR, as dc() does.
_ec_secrets_dir() {
    local dir=""
    [[ "$IS_CHECKOUT" != 1 ]] || dir="${OP_SECRETS_DIR:-}"
    [[ -n "$dir" ]] || dir="$(_env_value OP_SECRETS_DIR)"
    dir="${dir:-secrets}"
    [[ "$dir" == /* ]] || dir="$PROJECT_DIR/${dir#./}"
    echo "$dir"
}

# _ec_valid_name NAME -- the engine's rule (1 to 64 of a-z, 0-9 and -), less a leading -, which would take a
# mistyped option for a name.
_ec_valid_name() {
    local LC_ALL=C
    [[ "$1" =~ ^[a-z0-9][a-z0-9-]{0,63}$ ]]
}

# _ec_valid_mount PATH -- a relative path without `.`, `..` or an empty part, as the engine asks; no quote or
# backslash, which would need escaping in the file.
_ec_valid_mount() {
    local LC_ALL=C mount="$1" part
    local -a parts=()
    [[ -n "$mount" && ${#mount} -le $_EC_MAX_MOUNT_BYTES ]] || return 1
    [[ "$mount" != /* && "$mount" != */ && "$mount" != *[\"\\]* && ! "$mount" =~ [[:cntrl:]] ]] || return 1
    IFS=/ read -r -a parts <<< "$mount"
    for part in "${parts[@]}"; do
        [[ -n "$part" && "$part" != . && "$part" != .. ]] || return 1
    done
}

# _ec_lock DIR -- one `flock` on DIR, held until this command ends (flock(1) on a descriptor of the folder).
_ec_lock() {
    command -v flock > /dev/null 2>&1 || {
        log_error "flock is missing (util-linux): the engine's clients are not changed without it"
        return 1
    }
    exec {_EC_LOCK_FD}< "$1" || return 1
    flock -w "$_EC_LOCK_SECONDS" "$_EC_LOCK_FD" || {
        log_error "another openprocessor engine-clients command still runs after ${_EC_LOCK_SECONDS}s: nothing was changed"
        return 1
    }
}

# _ec_like REFERENCE FILE -- give FILE the owner, group and mode of REFERENCE, never readable or writable by
# others: the engine reads as uid 1000, and a rewritten file must stay readable to it.
_ec_like() {
    local uid gid mode have
    read -r uid gid mode < <(stat -c '%u %g %a' "$1") || return 1
    chmod "$(printf '%o' $(((8#$mode & 8#640) | 8#600)))" "$2" || return 1
    have="$(stat -c '%u %g' "$2")" || return 1
    [[ "$have" == "$uid $gid" ]] && return 0
    chown "$uid:$gid" "$2" 2> /dev/null || {
        log_error "cannot give the new file the owner ${uid}:${gid} of $1, so the engine might not read it: run this as that user"
        return 1
    }
}

# _ec_replace FILE REFERENCE VALUE -- write VALUE to a new file beside FILE and rename it over FILE.
_ec_replace() {
    local file="$1" reference="$2" value="$3" tmp
    tmp="$(
        umask 077
        mktemp "${file%/*}/.new.XXXXXX"
    )" || return 1
    if ! { printf '%s' "$value" > "$tmp" && _ec_like "$reference" "$tmp" && mv -f "$tmp" "$file"; }; then
        rm -f "$tmp"
        return 1
    fi
}

# _ec_table FILE -> the records of the clients file, or an error that leaves it alone.
_ec_table() {
    [[ -f "$1" ]] || {
        log_error "there is no clients file ($1): ./openprocessor repair makes it" >&2
        return 1
    }
    awk -v sep="$_EC_SEP" "$_EC_RECORDS" "$1" || {
        log_error "$1 is not a list of [[client]] tables this command can rewrite: nothing was changed. Correct it by hand (name, secret_file, max_class, max_in_flight, mounts, operator)" >&2
        return 1
    }
}

# _ec_find NAME RECORDS -> EC_INDEX (from 1) and EC_RECORD of the table of NAME; 1 when there is none
_ec_find() {
    local record index=0
    while IFS= read -r record; do
        index=$((index + 1))
        if [[ "${record%%"$_EC_SEP"*}" == "$1" ]]; then
            EC_INDEX=$index
            EC_RECORD="$record"
            return 0
        fi
    done <<< "$2"
    return 1
}

# _ec_field RECORD NUMBER -> one field of a record (2 class, 3 calls, 4 operator, 5 secret_file, 6 mounts)
_ec_field() {
    local -a fields=()
    IFS="$_EC_SEP" read -r -a fields <<< "$1"
    echo "${fields[$(($2 - 1))]:-}"
}

# _ec_host_secret ENGINE_DIR SECRET_FILE -> where a secret_file of the engine's container is on this host
_ec_host_secret() {
    local below="${2#"$_EC_MOUNTED"/}"
    if [[ "$below" == "$2" ]] || ! _ec_valid_mount "$below"; then
        log_error "secret_file '$2' is not below ${_EC_MOUNTED}/, so this command cannot reach it: change it by hand" >&2
        return 1
    fi
    echo "$1/$below"
}

# _ec_engine_is STATUS... -- 0 when the engine has one of the statuses of `compose ps --status`, 1 when not,
# 2 when Docker cannot say
_ec_engine_is() {
    local services status
    local -a statuses=()
    for status in "$@"; do statuses+=(--status "$status"); done
    services="$(dc ps --services "${statuses[@]}")" || {
        log_error "cannot ask Docker whether the engine runs"
        return 2
    }
    grep -qx frame-engine <<< "$services"
}

# _ec_tell_engine -- after a change on disk: SIGHUP, so that a running engine reads its clients again
_ec_tell_engine() {
    local rc=0
    # one that restarts is between two processes: there is nothing to signal, and it reads the file at its start
    _ec_engine_is running || rc=$?
    case "$rc" in
        0) ;;
        1)
            log_info "the engine is not running: it reads its clients when it starts"
            return 0
            ;;
        *) return 1 ;;
    esac
    dc exec -T frame-engine sh -c "$_EC_CATCHES_HUP" sh /proc || {
        log_error "written, but not applied: the running engine was not seen to read its clients on a signal, so it got none (an engine without sign-in would end). To apply: ./openprocessor restart frame-engine"
        return 1
    }
    dc kill -s SIGHUP frame-engine || {
        log_error "written, but the engine could not be signalled: ./openprocessor restart frame-engine"
        return 1
    }
    log_info "the engine was told to read its clients again"
}

# _ec_published -> "ADDRESS:PORT" of the signed port as compose resolves it, empty when it is closed
_ec_published() {
    local address port
    address="$(compose_setting "$PROJECT_DIR" OP_ENGINE_BIND_ADDRESS)"
    [[ -n "$address" ]] || return 0
    port="$(compose_setting "$PROJECT_DIR" OP_ENGINE_PORT)"
    echo "${address}:${port:-$_EC_DEFAULT_PORT}"
}

_ec_tls_files() {
    [[ -s "$1/tls/fullchain.pem" && -s "$1/tls/privkey.pem" ]]
}

# _ec_connection NAME CLASS SECRET -- what the author of the other app needs, never the secret itself
_ec_connection() {
    local name="$1" class="$2" secret="$3" published network
    published="$(_ec_published)"
    network="${OP_PROJECT}_engine_net"
    echo ""
    echo "For the app that calls the engine:"
    echo "  from another compose project   join the network ${network}, call openprocessor-engine:8001"
    if [[ -z "$published" ]]; then
        echo "  published on this host         not published (./openprocessor engine-clients publish)"
    elif _ec_tls_files "$(_ec_secrets_dir)"; then
        echo "  published on this host         ${published} (TLS with the certificate of secrets/tls)"
    else
        echo "  published on this host         ${published} (no TLS: this computer only)"
    fi
    echo "  client name                    ${name}"
    echo "  secret file                    ${secret}"
    echo "  metadata of every call         authorization: Bearer <the file's text>, op-client: ${name}, op-queue-class: ${class}"
    echo ""
    echo "  In the other app's compose file, to reach the engine and mount the secret:"
    cat << YAML
    services:
      your-app:
        networks: [default, engine_net]
        volumes:
          - type: bind
            source: ${secret}
            target: /run/secrets/op_engine_client_secret
            read_only: true
            bind:
              create_host_path: false
    networks:
      engine_net:
        external: true
        name: ${network}
YAML
    echo "  The file is readable by uid $(stat -c %u "$secret") only: run the app's container as that user."
}

_ec_list() {
    local dir records name class calls operator secret mounts file state
    dir="$(_ec_secrets_dir)/engine"
    records="$(_ec_table "$dir/clients.toml")" || return 1
    printf '%-24s %-12s %-10s %-9s %-8s %s\n' NAME CLASS IN-FLIGHT OPERATOR SECRET MOUNTS
    while IFS="$_EC_SEP" read -r name class calls operator secret mounts; do
        [[ -n "$name" ]] || continue
        state=missing
        file="$(_ec_host_secret "$dir" "$secret" 2> /dev/null)" && [[ -s "$file" ]] && state=present
        printf '%-24s %-12s %-10s %-9s %-8s %s\n' "$name" "$class" "$calls" "$operator" "$state" "${mounts:--}"
    done <<< "$records"
    echo "Signed port on this host: $(_ec_published | grep . || echo "not published")"
}

_ec_add() {
    local name="${1:-}" class=bulk calls="" mount dir sdir records record secret clients mounted value block list=""
    local -a mounts=()
    (($#)) || {
        _ec_usage; return 2
    }
    shift
    while (($#)); do
        case "$1" in
            --class) class="${2:-}" ;;
            --in-flight) calls="${2:-}" ;;
            --mount) mounts+=("${2:-}") ;;
            *)
                log_error "unknown option '$1'; ${_EC_USAGE}"
                return 2
                ;;
        esac
        (($# >= 2)) || {
            _ec_usage; return 2
        }
        shift 2
    done
    _ec_valid_name "$name" || {
        log_error "a client name is 1 to 64 of a-z, 0-9 and -, not starting with - (got '${name}')"
        return 2
    }
    case "$class" in
        # A client that never pauses in a class above bulk could push the product's ingest past its deadline:
        # the classes below get one turn in 17 between them (engine/crates/gpu_sched/src/queue.rs).
        live | interactive) calls="${calls:-4}" ;;
        bulk | backfill) calls="${calls:-16}" ;;
        *)
            log_error "--class is live, interactive, bulk or backfill (got '${class}')"
            return 2
            ;;
    esac
    [[ "$calls" =~ ^[1-9][0-9]{0,8}$ ]] || {
        log_error "--in-flight is a number of calls from 1 (got '${calls}')"
        return 2
    }
    ((${#mounts[@]} <= _EC_MAX_MOUNTS)) || {
        log_error "a client has at most ${_EC_MAX_MOUNTS} mounts"
        return 2
    }
    for mount in ${mounts[@]+"${mounts[@]}"}; do
        _ec_valid_mount "$mount" || {
            log_error "--mount is a relative path such as source/scans, without '.', '..' or an empty part (got '${mount}')"
            return 2
        }
        list+="${list:+, }\"${mount}\""
    done

    resolve_project
    sdir="$(_ec_secrets_dir)"
    dir="$sdir/engine"
    ensure_engine_client_files "$PROJECT_DIR" "$sdir" || return 1
    _ec_lock "$dir" || return 1
    clients="$dir/clients.toml"
    records="$(_ec_table "$clients")" || return 1
    ! _ec_find "$name" "$records" || {
        log_error "there is already a client '${name}': rotate gives it a new secret, remove takes it away"
        return 1
    }
    (($(grep -c . <<< "$records") < _EC_MAX_CLIENTS)) || {
        log_error "the engine knows at most ${_EC_MAX_CLIENTS} clients: remove one first"
        return 1
    }
    mounted="${_EC_MOUNTED}/clients/${name}"
    while IFS= read -r record; do
        [[ "$(_ec_field "$record" 5)" != "$mounted" ]] || {
            log_error "${mounted} is the secret_file of client '${record%%"$_EC_SEP"*}' already"
            return 1
        }
    done <<< "$records"

    secret="$dir/clients/$name"
    value="$(_cp_random)" || return 1
    [[ -n "$value" ]] || return 1
    _ec_replace "$secret" "$dir/clients/$_EC_PRODUCT" "$value" || return 1
    printf -v block '\n[[client]]\nname = "%s"\nsecret_file = "%s"\nmax_class = "%s"\nmax_in_flight = %s\nmounts = [%s]\noperator = false\n' \
        "$name" "$mounted" "$class" "$calls" "$list"
    # $(cat) drops the trailing newlines; the block brings its own blank line.
    _ec_replace "$clients" "$clients" "$(cat "$clients")"$'\n'"$block" || {
        rm -f "$secret"
        return 1
    }
    log_success "client '${name}' added: class ${class}, ${calls} calls in flight, mounts: ${list:-none (it sends bytes)}"
    local told=0
    _ec_tell_engine || told=1
    _ec_connection "$name" "$class" "$secret"
    return "$told"
}

# _ec_callers -> the services whose resolved config mounts the product's secret
_ec_callers() {
    local config
    config="$(dc config)" || return 1
    awk '
        /^[^ ]/ { services = $0 == "services:" }
        services && /^  [^ ].*:$/ { service = $1; sub(/:$/, "", service) }
        services && /^ +source: .*\/engine\/clients\/openprocessor"?$/ { print service }
    ' <<< "$config" | sort -u
}

_ec_rotate() {
    local name="$1" dir records secret value callers="" running="" service
    local -a recreate=()
    resolve_project
    dir="$(_ec_secrets_dir)/engine"
    [[ -d "$dir" ]] || {
        log_error "there is no ${dir}: ./openprocessor repair makes it"
        return 1
    }
    _ec_lock "$dir" || return 1
    records="$(_ec_table "$dir/clients.toml")" || return 1
    _ec_find "$name" "$records" || {
        log_error "there is no client '${name}' (./openprocessor engine-clients list)"
        return 1
    }
    secret="$(_ec_host_secret "$dir" "$(_ec_field "$EC_RECORD" 5)")" || return 1
    # A caller of the product mounts the one file, and a renamed file leaves it the old one until the container
    # is made again. Who they are is asked before anything changes.
    if [[ "$name" == "$_EC_PRODUCT" ]]; then
        callers="$(_ec_callers)" || {
            log_error "cannot read the services of this install: nothing was changed"
            return 1
        }
        running="$(dc ps --services --status running --status restarting)" || {
            log_error "cannot ask Docker what runs: nothing was changed"
            return 1
        }
        while IFS= read -r service; do
            [[ -z "$service" ]] || ! grep -qxF -- "$service" <<< "$running" || recreate+=("$service")
        done <<< "$callers"
    fi
    value="$(_cp_random)" || return 1
    [[ -n "$value" ]] || return 1
    # the file keeps who may read it; a missing one is made like the product's own
    local reference="$secret"
    [[ -f "$reference" ]] || reference="$dir/clients/$_EC_PRODUCT"
    _ec_replace "$secret" "$reference" "$value" || return 1
    log_success "client '${name}' has a new secret in ${secret}"
    if ((${#recreate[@]} == 0)); then
        _ec_tell_engine || return 1
        [[ "$name" == "$_EC_PRODUCT" ]] || log_info "restart the app that uses it, unless it reads the file at every call"
        return 0
    fi
    ! grep -qx frame-engine <<< "$running" || recreate=(frame-engine "${recreate[@]}")
    log_warn "recreating the engine and its callers together: ${recreate[*]}. The engine loads its models again, a few minutes"
    dc up -d --no-deps --force-recreate "${recreate[@]}" || {
        log_error "not every container was recreated, and one with the old secret is refused: ./openprocessor start"
        return 1
    }
    log_success "recreated: ${recreate[*]}"
}

_ec_remove() {
    local name="$1" dir clients records secret mounted record shared=0 table
    [[ "$name" != "$_EC_PRODUCT" ]] || {
        log_error "'${_EC_PRODUCT}' is this install's own client: its services and the engine's health check sign in as it. rotate gives it a new secret"
        return 1
    }
    resolve_project
    dir="$(_ec_secrets_dir)/engine"
    [[ -d "$dir" ]] || {
        log_error "there is no ${dir}: ./openprocessor repair makes it"
        return 1
    }
    _ec_lock "$dir" || return 1
    clients="$dir/clients.toml"
    records="$(_ec_table "$clients")" || return 1
    _ec_find "$name" "$records" || {
        log_error "there is no client '${name}' (./openprocessor engine-clients list)"
        return 1
    }
    mounted="$(_ec_field "$EC_RECORD" 5)"
    while IFS= read -r record; do
        [[ "$(_ec_field "$record" 5)" != "$mounted" ]] || shared=$((shared + 1))
    done <<< "$records"
    table="$(awk -v drop="$EC_INDEX" "$_EC_WITHOUT" "$clients")" || return 1
    _ec_replace "$clients" "$clients" "$table"$'\n' || return 1
    # The table first: an engine that reads in between must not find a client without its secret.
    if ((shared == 1)) && secret="$(_ec_host_secret "$dir" "$mounted")"; then
        rm -f "$secret" || return 1
    else
        log_warn "the secret file ${mounted} is left in place: another client uses it, or it is not below ${_EC_MOUNTED}/"
    fi
    log_success "client '${name}' removed"
    _ec_tell_engine
}

# _ec_ask NAME SECRET_FILE [wrong] -> EC_ANSWER accepted|refused|unknown, EC_SAID the engine's last line
_ec_ask() {
    local out rc=0
    out="$(dc exec -T frame-engine sh -c "$_EC_SIGN_IN" sh "$@" 2>&1)" || rc=$?
    EC_SAID="${out##*$'\n'}"
    # The health command's own words (engine/crates/frame_engine/src/health.rs): a clients file it cannot use
    # makes it ask only whether the process lives, which proves no sign-in. The refusal is tonic's fixed text for
    # the UNAUTHENTICATED code (https://docs.rs/tonic/latest/tonic/enum.Code.html).
    if [[ "$out" == *"cannot sign in"* ]]; then
        EC_ANSWER=unknown
    elif ((rc == 0)) || [[ "$out" == *"is not ready"* ]]; then
        EC_ANSWER=accepted
    elif [[ "$out" == *"does not have valid authentication credentials"* ]]; then
        EC_ANSWER=refused
    else
        EC_ANSWER=unknown
    fi
}

_ec_check() {
    local name="$1" dir records secret mounted mode rc=0
    resolve_project
    dir="$(_ec_secrets_dir)/engine"
    records="$(_ec_table "$dir/clients.toml")" || return 1
    _ec_find "$name" "$records" || {
        log_error "there is no client '${name}' (./openprocessor engine-clients list)"
        return 1
    }
    mounted="$(_ec_field "$EC_RECORD" 5)"
    secret="$(_ec_host_secret "$dir" "$mounted")" || return 1
    [[ -f "$secret" && -s "$secret" ]] || {
        log_error "the secret file of '${name}' is missing or empty (${secret}): ./openprocessor engine-clients rotate ${name}"
        return 1
    }
    mode="$(stat -c %a "$secret")" || return 1
    (((8#$mode & 8#006) == 0)) || {
        log_error "${secret} is open to every user (mode ${mode}), and the engine refuses such a file: chmod o-rw ${secret}"
        return 1
    }
    _ec_engine_is running || rc=$?
    ((rc == 0)) || {
        log_error "not checked: the engine is not running (./openprocessor start)"
        return 1
    }
    assert_project_owned "$OP_PROJECT" "$PROJECT_DIR"
    _ec_ask "$name" "$mounted"
    case "$EC_ANSWER" in
        refused)
            log_error "the engine refused '${name}' with the secret of ${secret}: it may still hold the clients it had. See ./openprocessor logs frame-engine"
            return 1
            ;;
        unknown)
            log_error "not checked: the engine could not be asked: ${EC_SAID}"
            return 1
            ;;
    esac
    # An engine that asks nobody would have accepted anything: only a refused wrong secret proves the sign-in.
    _ec_ask "$name" "$mounted" wrong
    case "$EC_ANSWER" in
        refused)
            log_success "the engine accepts '${name}' with the secret of ${secret}, and refuses a wrong one"
            ;;
        accepted)
            log_error "nothing was proven: the engine also answered a wrong secret for '${name}', so it does not check clients (an engine without sign-in)"
            return 1
            ;;
        *)
            log_error "nothing was proven: the call with a wrong secret got no refusal: ${EC_SAID}"
            return 1
            ;;
    esac
}

# _ec_private_address IPV4 -- loopback or a private range (RFC 1918): the rule the installer's is_private_url has
_ec_private_address() {
    local a b
    IFS=. read -r a b _ _ <<< "$1"
    ((a == 127 || a == 10 || (a == 192 && b == 168) || (a == 172 && b >= 16 && b <= 31)))
}

# _ec_check_address IPV4 -- loopback, or as `network lan --address` one of this computer's LAN addresses, and
# never a public one
_ec_check_address() {
    local address="$1" lan octet='(25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])'
    [[ "$address" =~ ^127(\.$octet){3}$ ]] && return 0
    lan="$(lan_ipv4_addresses || true)"
    if [[ -z "$address" ]] || ! grep -qxF -- "$address" <<< "$lan"; then
        log_error "--address must be 127.0.0.1 or one of this computer's LAN addresses ($(paste -sd' ' - <<< "$lan")); ${_EC_USAGE}"
        return 2
    fi
    _ec_private_address "$address" || {
        log_error "${address} is a public address: the engine is not published to the internet (SECURITY.md)"
        return 2
    }
}

# A value in the shell beats .env when compose reads it, so it would publish something else than was written.
_ec_no_shell_override() {
    local key
    for key in OP_ENGINE_BIND_ADDRESS OP_ENGINE_PORT; do
        [[ -z "${!key:-}" ]] || {
            log_error "${key} is set in your shell, and compose would use it instead of .env: unset ${key} first"
            return 1
        }
    done
}

# _ec_recreate_engine -- make the engine again with the compose files as .env now says, and wait until healthy
_ec_recreate_engine() {
    local rc=0 secs="${OP_READY_TIMEOUT:-3600}"
    compose_file_args "$PROJECT_DIR" || return 1
    # shellcheck disable=SC2034 # read by dc() of openprocessor
    DC_FILES=("${COMPOSE_FILE_ARGS[@]}")
    # one that fails over and over is made again too: that is how a port it cannot open is closed
    _ec_engine_is running restarting || rc=$?
    case "$rc" in
        0) ;;
        1)
            log_info "the engine is not running: this applies when it starts (./openprocessor start)"
            return 0
            ;;
        *) return 1 ;;
    esac
    log_warn "recreating the engine: it loads its models again, a few minutes (bound ${secs}s, OP_READY_TIMEOUT)"
    dc up -d --no-deps --force-recreate --wait --wait-timeout "$secs" frame-engine || {
        log_error "the engine did not become healthy: ./openprocessor logs frame-engine"
        return 1
    }
    log_success "the engine was recreated and is healthy"
}

# _ec_choose_port -> the port .env has, else the default, moved past a port that is taken (the installer's rule)
_ec_choose_port() {
    local want file taken=" "
    want="$(compose_env_value "$PROJECT_DIR/.env" OP_ENGINE_PORT)"
    [[ "$want" =~ ^[0-9]+$ ]] || want=$_EC_DEFAULT_PORT
    for file in "$PROJECT_DIR/.install/managed.env" "$PROJECT_DIR/.env"; do
        [[ ! -f "$file" ]] || taken+="$(awk -F= '/^[A-Z0-9_]*PORT=[0-9]+$/ && $1 != "OP_ENGINE_PORT" { printf "%s ", $2 }' "$file")"
    done
    collect_docker_ports "$OP_PROJECT" || {
        log_error "docker ps failed while looking for a free port" >&2
        return 1
    }
    next_free_port "$want" "$taken" || {
        log_error "no free port at or above ${want}" >&2
        return 1
    }
}

_ec_publish() {
    local address=127.0.0.1 sdir port want
    while (($#)); do
        case "$1" in
            --address)
                (($# >= 2)) || {
                    _ec_usage; return 2
                }
                address="$2"
                shift 2
                ;;
            *)
                log_error "unknown option '$1'; ${_EC_USAGE}"
                return 2
                ;;
        esac
    done
    _ec_check_address "$address" || return 2
    _ec_no_shell_override || return 1
    [[ -f "$(compose_overlay "$PROJECT_DIR" engine-published)" ]] || {
        log_error "$(compose_overlay "$PROJECT_DIR" engine-published) is missing: ./openprocessor repair"
        return 1
    }
    resolve_project
    sdir="$(_ec_secrets_dir)"
    if [[ "$address" != 127.* ]] && ! _ec_tls_files "$sdir"; then
        log_error "${address} is not loopback, so the port needs TLS: put fullchain.pem and privkey.pem in ${sdir}/tls (scripts/tls/make_self_signed.sh, or ./openprocessor network lan)"
        return 1
    fi
    ensure_engine_client_files "$PROJECT_DIR" "$sdir" || return 1
    _ec_lock "$sdir/engine" || return 1
    # The overlay mounts the folder whether or not it holds a certificate.
    [[ -d "$sdir/tls" ]] || (umask 022 && mkdir -p "$sdir/tls") || return 1
    want="$(compose_env_value "$PROJECT_DIR/.env" OP_ENGINE_PORT)"
    port="$(_ec_choose_port)" || return 1
    [[ -z "$want" || "$want" == "$port" ]] || log_warn "port ${want} is in use: using ${port}"
    env_set_key "$PROJECT_DIR/.env" OP_ENGINE_BIND_ADDRESS "$address" || return 1
    env_set_key "$PROJECT_DIR/.env" OP_ENGINE_PORT "$port" || return 1
    log_info "publishing the engine's signed port on ${address}:${port}"
    [[ "$address" == 127.* ]] || log_warn "every computer that reaches ${address} can try to sign in; Docker-published ports bypass ufw/firewalld; never forward this port to the internet"
    _ec_recreate_engine || {
        log_error "to close the port again: ./openprocessor engine-clients unpublish"
        return 1
    }
    log_success "the engine's signed port is ${address}:${port} (every call needs a client's secret)"
}

_ec_unpublish() {
    local file key had=0
    _ec_no_shell_override || return 1
    resolve_project
    if [[ -d "$(_ec_secrets_dir)/engine" ]]; then
        _ec_lock "$(_ec_secrets_dir)/engine" || return 1
    fi
    [[ -z "$(_ec_published)" ]] || had=1
    for file in "$PROJECT_DIR/.env" "$PROJECT_DIR/.install/managed.env"; do
        for key in OP_ENGINE_BIND_ADDRESS OP_ENGINE_PORT; do
            env_unset_key "$file" "$key" || return 1
        done
    done
    ((had)) || {
        log_info "the engine's signed port was not published"
        return 0
    }
    _ec_recreate_engine || return 1
    log_success "the engine's signed port is closed"
}

cmd_engine_clients() {
    local sub="${1:-}"
    (($#)) || {
        _ec_usage; return 2
    }
    shift
    case "$sub" in
        add) _ec_add "$@" ;;
        publish) _ec_publish "$@" ;;
        list | unpublish)
            (($# == 0)) || {
                _ec_usage; return 2
            }
            "_ec_${sub}"
            ;;
        rotate | remove | check)
            (($# == 1)) || {
                _ec_usage; return 2
            }
            "_ec_${sub}" "$1"
            ;;
        *) _ec_usage ;;
    esac
}
