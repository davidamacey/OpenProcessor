# shellcheck shell=bash
# The host's lock. Where several projects share one machine they agree on a file, `~/host-coord/heavy.lock`, that a heavy
# run holds with flock(1); `heavy.lock.owner` beside it says who. A round fills the host and measures time, so it holds the
# lock exclusively from its start to the end of its process. A machine without that folder has no lock.
# ROUND_HOST_LOCK=shared: the parts of a round that measure no time run beside other projects' shared runs (flock -s).
#
# Globals set by round.sh: MAIN_ROOT, OUT, PHASE. pf_fail is round_preflight.sh's.

HOST_LOCK_HELD=0

host_lock_file() { printf '%s/host-coord/heavy.lock' "$HOME"; }
host_lock_shared() { [[ -d ${HOME:-}/host-coord ]]; }

_host_lock_mode() { [[ ${ROUND_HOST_LOCK:-} == shared ]] && printf -- '-s' || printf -- '-x'; }

_host_lock_refusal() {
    local owner
    owner=$(cat "$(host_lock_file).owner" 2> /dev/null)
    printf 'this host is taken (%s): %s' "$(host_lock_file)" "${owner:-the holder did not write its name}"
}

pf_host_lock() {
    [[ ${PHASE:-} != 4 && $HOST_LOCK_HELD != 1 ]] && host_lock_shared || return 0
    command -v flock > /dev/null || {
        pf_fail "flock is not installed: the lock of this host cannot be read"
        return 0
    }
    flock -n "$(_host_lock_mode)" "$(host_lock_file)" true || pf_fail "$(_host_lock_refusal)"
}

# take_host_lock: hold the lock until this process is gone; 1 when another run has it. The holder is a process of its own
# that waits for this one, so the lock ends with a round that is killed too, and `-o` keeps the lock's descriptor from the
# round's children: a build server that outlives the round would hold it on. `setsid`: an interrupt from the terminal
# reaches the round and not the holder, which must last through the teardown.
take_host_lock() {
    [[ ${PHASE:-} != 4 ]] && host_lock_shared || return 0
    local lock answer='' held
    lock=$(host_lock_file)
    # shellcheck disable=SC2016  # the holder's own arguments
    exec {held}< <(exec setsid flock -n "$(_host_lock_mode)" -o "$lock" bash -c '
        printf "%s\n" "$2" > "$3.owner"
        echo held
        exec > /dev/null
        tail --pid="$1" -f /dev/null
        : > "$3.owner"
    ' host-lock "$$" "$(basename "$MAIN_ROOT"): release round $(basename "$OUT"), since $(date '+%F %T')" "$lock" \
        < /dev/null 2> /dev/null)
    read -r -t 30 answer <&"$held"
    exec {held}<&-
    [[ $answer == held ]] || {
        printf 'round.sh: %s\n' "$(_host_lock_refusal)" >&2
        return 1
    }
    HOST_LOCK_HELD=1
}
