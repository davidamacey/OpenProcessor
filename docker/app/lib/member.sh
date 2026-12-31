# shellcheck shell=sh
# Shared by the run and finish scripts of the combined container's members (docker/app/s6-rc.d/*).
# Sourced, never run: a run script sources it after `#!/command/with-contenv sh`.
#
# s6 has no restart back-off: s6-supervise restarts a longrun at once, after at most one start per
# second (https://skarnet.org/software/s6/servicedir.html). A member whose start fails fast, such as a
# worker with a broken broker URL, would import the Celery app once a second for ever. So each member's
# `finish` script records the time of every exit here, and its next `run` waits longer as the exits
# pile up. The record lives in /run, which is a tmpfs, so it never outlives the container.
# s6-svc, s6-svstat and the other s6 programs are called by their /command path: /command is not on the
# image's PATH (docs/design/v080_rust/07_deployment_layouts_plan.md section 3.2).

BACKOFF_DIR=${BACKOFF_DIR:-/run/op-backoff}
BACKOFF_WINDOW_S=${BACKOFF_WINDOW_S:-60}
METRICS_ROOT=${METRICS_ROOT:-/run/op-prom}
DISK_TMP_ROOT=${DISK_TMP_ROOT:-/var/lib/openprocessor/tmp}

# member_backoff_wait MEMBER: sleep before a start when MEMBER exited three or more times in the last
# BACKOFF_WINDOW_S seconds: 5 s for three, then 10, 20, 40 and 60 s for seven or more.
member_backoff_wait() {
    _member=$1
    _file=$BACKOFF_DIR/$_member
    _since=$(($(date +%s) - BACKOFF_WINDOW_S))
    _recent=0
    if [ -f "$_file" ]; then
        while read -r _stamp; do
            if [ "$_stamp" -ge "$_since" ]; then
                _recent=$((_recent + 1))
            fi
        done < "$_file"
    fi
    case $_recent in
        0 | 1 | 2) return 0 ;;
        3) _pause=5 ;;
        4) _pause=10 ;;
        5) _pause=20 ;;
        6) _pause=40 ;;
        *) _pause=60 ;;
    esac
    echo "$_member: $_recent exits in the last ${BACKOFF_WINDOW_S}s, waiting ${_pause}s before the next start" >&2
    sleep "$_pause"
}

# member_finish MEMBER CODE: what a member's `finish` script does with the exit code s6 hands it (256: the
# run script was killed by a signal). It says so on stderr and appends the time to the member's record,
# dropping the entries older than the window so the file stays small. It never stops the container.
member_finish() {
    _member=$1
    echo "$_member: exited with code $2 (256 means killed by a signal)" >&2
    mkdir -p "$BACKOFF_DIR"
    _file=$BACKOFF_DIR/$_member
    _now=$(date +%s)
    _since=$((_now - BACKOFF_WINDOW_S))
    {
        if [ -f "$_file" ]; then
            while read -r _stamp; do
                if [ "$_stamp" -ge "$_since" ]; then
                    echo "$_stamp"
                fi
            done < "$_file"
        fi
        echo "$_now"
    } > "$_file.new"
    mv "$_file.new" "$_file"
}

# member_oom_adjust VALUE: raise this process's oom_score_adj. Raising your own value needs no privilege
# (proc_pid_oom_score_adj(5), https://man7.org/linux/man-pages/man5/proc_pid_oom_score_adj.5.html); the
# value is inherited by the exec'd program and by the Celery pool children.
member_oom_adjust() {
    echo "$1" > /proc/self/oom_score_adj
}

# member_metrics_dir MEMBER: an empty multiprocess metrics folder for MEMBER, exported as
# PROMETHEUS_MULTIPROC_DIR. A restart inside the container must not read the dead processes' files
# (https://prometheus.github.io/client_python/multiprocess/).
member_metrics_dir() {
    rm -rf "${METRICS_ROOT:?}/$1"
    mkdir -p "$METRICS_ROOT/$1"
    PROMETHEUS_MULTIPROC_DIR=$METRICS_ROOT/$1
    export PROMETHEUS_MULTIPROC_DIR
}

# member_disk_tmp MEMBER: temporary files of MEMBER on the state volume. /tmp is memory in this container, and a form
# upload is spooled whole before the route sees it: a 2 GiB dataset archive would take half of the container's limit.
member_disk_tmp() {
    rm -rf "${DISK_TMP_ROOT:?}/$1"
    mkdir -p "$DISK_TMP_ROOT/$1"
    TMPDIR=$DISK_TMP_ROOT/$1
    export TMPDIR
}
