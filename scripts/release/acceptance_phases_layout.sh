#!/bin/bash
# =============================================================================
# acceptance_phases_layout.sh - the upgrade_layout and layout acceptance phases
# =============================================================================
# Sourced by acceptance_run.sh after acceptance_phases.sh (it uses need_install_dir, op_cli and
# the library helpers from there). Plan: docs/design/v080_rust/07_deployment_layouts_plan.md
# section 7 (rows E1-c to E1-e for `layout`, E3 and E4 for `upgrade_layout`).
#
# Docker safety: every call is `docker compose -p <--project-name> ...` or a `docker ps` / `docker
# inspect` filtered to that project's label or to a container id taken from it; the default compose
# project (a live stack) is never addressed. Not runnable on its own.

# Variables are assigned by acceptance_run.sh before this file is sourced.
# shellcheck disable=SC2154

# The services each layout runs and the ones it must not (names of docker-compose.yml and
# deploy/compose/docker-compose.home.yml). Opt-in tiers (cropwright, curation workers of other kinds, monitoring) are
# not listed: a stack with a tier on stays valid.
LAYOUT_HOME_REQUIRED=(postgres valkey backup-verify-db frame-engine api backup-worker)
LAYOUT_HOME_ABSENT=(
    api-py jobs-beat worker worker-fast jobs-worker interactive-worker periodic-worker open-vocab-worker
    library-worker library-scan-worker phone-ingest-worker media-remux-worker media-transcode-worker media-analyse-worker
    curation-detection-worker curation-vlm-worker
)
LAYOUT_SCALE_REQUIRED=(
    postgres valkey backup-verify-db frame-engine api api-py jobs-beat jobs-worker interactive-worker
    periodic-worker backup-worker open-vocab-worker library-worker library-scan-worker phone-ingest-worker media-remux-worker
    media-transcode-worker media-analyse-worker
)
LAYOUT_SCALE_ABSENT=(worker worker-fast)
S6_BIN=/command
S6_SERVICES=/run/service

# running_services [-a]: the compose service names of this project's containers, one per line (-a:
# stopped ones too). Docker CLI: `docker ps --format` with `.Label "key"`.
running_services() {
    [[ -n "$PROJECT_NAME" ]] || return 0
    docker ps ${1:+"$1"} --filter "label=com.docker.compose.project=${PROJECT_NAME}" \
        --format '{{.Label "com.docker.compose.service"}}' | sort -u
}

# env_value KEY: the last KEY= line of the install's .env (a value is read, never printed by a phase).
env_value() {
    sed -n -E "s/^${1}=//p" "${INSTALL_DIR}/.env" | tail -n 1
}

# assert_layout_services LAYOUT: the running set holds the layout's services and none of the other layout's.
assert_layout_services() {
    local layout="$1" running every s
    local -a must_run must_not
    case "$layout" in
        home)
            must_run=("${LAYOUT_HOME_REQUIRED[@]}")
            must_not=("${LAYOUT_HOME_ABSENT[@]}")
            ;;
        scale)
            must_run=("${LAYOUT_SCALE_REQUIRED[@]}")
            must_not=("${LAYOUT_SCALE_ABSENT[@]}")
            ;;
        *) fail "unknown layout '${layout}'" ;;
    esac
    running="$(running_services)"
    every="$(running_services -a)"
    for s in "${must_run[@]}"; do
        grep -qx -- "$s" <<< "$running" || fail "layout ${layout}: service ${s} is not running"
    done
    for s in "${must_not[@]}"; do
        ! grep -qx -- "$s" <<< "$every" || fail "layout ${layout}: container of service ${s} exists (a stale one of the other layout?)"
    done
    ev "layout ${layout}: $(wc -l <<< "$running") services running, the layout's ${#must_run[@]} present, ${#must_not[@]} of the other layout absent"
}

# app_cid [-a]: the id of the running `api` container (the combined one on home); -a: a stopped one too.
app_cid() {
    docker compose -p "$PROJECT_NAME" ps ${1:+"$1"} -q api | head -n 1
}
# compose_as_installed ARGS...: `docker compose` on the compose files, project folder and env files the
# install's api container was made with (compose's own labels on it), not through the install's CLI; the
# shell's compose and secrets variables are dropped as the CLI drops them (openprocessor, dc).
compose_as_installed() {
    local cid f
    local -a args=(-p "$PROJECT_NAME") files envs
    cid="$(app_cid -a)"
    [[ -n "$cid" ]] || fail "the install has no api container"
    label() { inspect_field "{{index .Config.Labels \"com.docker.compose.project.$1\"}}" "$cid"; }
    args+=(--project-directory "$(label working_dir)")
    IFS=, read -ra files <<< "$(label config_files)"
    IFS=, read -ra envs <<< "$(label environment_file)"
    for f in "${files[@]}"; do args+=(-f "$f"); done
    for f in "${envs[@]}"; do args+=(--env-file "$f"); done
    env -u COMPOSE_PROFILES -u COMPOSE_FILE -u COMPOSE_ENV_FILES -u OP_SECRETS_DIR docker compose "${args[@]}" "$@"
}
# s6 SUBCOMMAND ARGS...: an s6 tool inside the combined container, by absolute path (not on the image PATH).
s6() {
    docker compose -p "$PROJECT_NAME" exec -T api "${S6_BIN}/$1" "${@:2}"
}
member_pid() { s6 s6-svstat -o pid "${S6_SERVICES}/$1" 2> /dev/null | tr -d '[:space:]'; }
member_up() { [[ "$(s6 s6-svstat -o up "${S6_SERVICES}/$1" 2> /dev/null | tr -d '[:space:]')" == true ]]; }
inspect_field() { docker inspect -f "$1" "$2"; }
container_healthy() { [[ "$(inspect_field '{{.State.Health.Status}}' "$(app_cid)")" == healthy ]]; }
live_ok() {
    api GET /live
    [[ "$HTTP_CODE" == 200 ]]
}
# wait_stack_ready: the API answers and the container is healthy again, bounded by the phase timeout.
wait_stack_ready() {
    poll "$PHASE_TIMEOUT" live_ok || fail "$1: /live did not answer within ${PHASE_TIMEOUT}s"
    poll "$PHASE_TIMEOUT" container_healthy || fail "$1: the api container did not return to healthy within ${PHASE_TIMEOUT}s"
}

# kill_member MEMBER: SIGKILL one member (s6-svc -k) and wait for s6 to start it again with a new pid.
# Sets RESTART_S to the seconds the restart took.
kill_member() {
    local member="$1" before t0
    before="$(member_pid "$member")"
    [[ -n "$before" && "$before" != 0 ]] || fail "member ${member} has no pid before the kill (not running)"
    t0=$(date +%s)
    s6 s6-svc -k "${S6_SERVICES}/${member}" || fail "s6-svc -k ${member} failed"
    _restarted() {
        local now
        now="$(member_pid "$member")"
        [[ -n "$now" && "$now" != 0 && "$now" != "$before" ]] && member_up "$member"
    }
    poll "$PHASE_TIMEOUT" _restarted || fail "member ${member} was not restarted by s6 within ${PHASE_TIMEOUT}s"
    RESTART_S=$(($(date +%s) - t0))
}

# member_serving MEMBER PROGRAM: the member's process is its program, not its run script. A run script waits out its
# back-off itself (docker/app/lib/member.sh), so while it waits s6 already reports the member up with the pid
# the program keeps after `exec`: only the command line of that pid tells the two apart.
member_serving() {
    local pid cmd
    pid="$(member_pid "$1")"
    [[ -n "$pid" && "$pid" != 0 ]] || return 1
    cmd="$(docker compose -p "$PROJECT_NAME" exec -T api cat "/proc/${pid}/cmdline" 2> /dev/null | tr '\0' ' ')"
    [[ "$cmd" == *"$2"* ]]
}

# layout_supervision: rows E1-c to E1-e on the combined container of the home layout.
layout_supervision() {
    local cid0 beat_pid front_pid t0 served_s pause
    cid0="$(app_cid)"
    [[ -n "$cid0" ]] || fail "no running api container in project ${PROJECT_NAME}"
    member_up front || fail "member front is not up"
    member_up api-py || fail "member api-py is not up"
    ev "s6 reports front and api-py up in ${cid0:0:12}"

    # E1-c: s6 restarts only the killed member, the front keeps answering
    beat_pid="$(member_pid beat)"
    kill_member worker
    live_ok || fail "/live stopped answering while worker was restarted"
    [[ "$(member_pid beat)" == "$beat_pid" ]] || fail "killing worker restarted beat too"
    ev "SIGKILL of worker: restarted by s6 in ${RESTART_S}s; /live kept answering; beat untouched"
    front_pid="$(member_pid front)"
    kill_member front
    [[ "$(member_pid front)" != "$front_pid" ]] || fail "front pid did not change"
    wait_stack_ready "after the front was killed"
    ev "SIGKILL of front: restarted by s6 in ${RESTART_S}s; /live and the container health recovered"

    # E1-c: a member that keeps dying backs off before its next start (docker/app/lib: 5 s after three
    # deaths in 60 s) and the container stays up.
    for _ in 1 2 3; do kill_member worker; done
    t0=$(date +%s)
    kill_member worker
    _serving() { member_serving worker celery; }
    poll "$PHASE_TIMEOUT" _serving || fail "worker did not serve again within ${PHASE_TIMEOUT}s of its fourth death in a minute"
    served_s=$(($(date +%s) - t0))
    # the pause the member itself announced; the time to serve again must hold it
    pause="$(docker compose -p "$PROJECT_NAME" logs --no-log-prefix --since "$(date -u -d "@${t0}" +%FT%TZ)" api 2>&1 \
        | sed -n 's/.*worker: [0-9]* exits in the last [0-9]*s, waiting \([0-9]*\)s before the next start.*/\1/p' | tail -n 1)" # layout-ok: "worker:" is the member's name in the log text; the service is api
    [[ -n "$pause" ]] && ((pause >= 5 && served_s >= pause)) \
        || fail "worker served again ${served_s}s after the fourth death in a minute (announced pause: ${pause:-none}): no back-off"
    [[ "$(app_cid)" == "$cid0" ]] || fail "the container was replaced by a member crash loop"
    wait_stack_ready "after the crash loop"
    ev "crash loop: the worker served again ${served_s}s after the fourth death (back-off of ${pause}s); the container stayed up"

    # E1-c: what the runtime does on a cgroup OOM (read only; the forced-OOM row needs a test task, see the report)
    ev "memory.oom.group: $(docker compose -p "$PROJECT_NAME" exec -T api cat /sys/fs/cgroup/memory.oom.group 2> /dev/null | tr -d '[:space:]')"
    ev "OOMPolicy of the scope: $(systemctl show "docker-${cid0}.scope" -p OOMPolicy 2> /dev/null || echo unavailable)"

    layout_refusal
    layout_stop_order
    layout_verbs
}

# _refusal_restore ENVFILE BACKUP: the install's .env back, and the api container made again from it. A container made
# with the retired variable stops itself at every start (restart: always), so it is made again however the phase ends:
# RR11 left it down after a failed check, and the teardown and every later tier met a dead API.
_refusal_restore() {
    cp -p "$2" "$1" || return 1
    op_cli restart api >> "$WORKDIR/layout.log" 2>&1
}

# E1-c: a retired variable in .env is refused twice. The install's CLI refuses every command before it touches a
# container (openprocessor main, refuse_retired_env), so the container is then made the way a plain `docker compose up`
# would make it, and it stops itself (nonzero exit code: s6-rc halts with its own code and the refusal's 78 is only in
# the log, docker/app/lib/settings-check) with the log naming the variable.
layout_refusal() {
    local retired envfile="${INSTALL_DIR}/.env" backup="$WORKDIR/env.layout.bak" code cid
    retired="$(jq -r '.retired[0].name' "${_ACC_DIR}/../../contracts/json/retired_env.json" 2> /dev/null)"
    [[ -n "$retired" && "$retired" != null ]] || fail "contracts/json/retired_env.json names no retired variable"
    cp -p "$envfile" "$backup"
    # restores the install's .env and container however the phase ends (the phase runs in its own subshell, so the
    # two globals the trap reads live only as long as it)
    REFUSAL_ENVFILE="$envfile" REFUSAL_BACKUP="$backup"
    trap '_refusal_restore "$REFUSAL_ENVFILE" "$REFUSAL_BACKUP" || echo "layout: the api container was not made again after the refusal" >&2' EXIT
    printf '%s=1\n' "$retired" >> "$envfile"
    cid="$(app_cid)"
    if op_cli restart api > "$WORKDIR/refusal.cli.log" 2>&1; then
        fail "the install's CLI restarted api with a retired variable (${retired}) in .env"
    fi
    grep -q -- "$retired" "$WORKDIR/refusal.cli.log" || fail "the CLI's refusal does not name ${retired}: $(tail -c 300 "$WORKDIR/refusal.cli.log")"
    [[ "$(app_cid)" == "$cid" ]] || fail "the CLI refused ${retired} but the api container was replaced"
    ev "the install's CLI refused ${retired} and left the container alone"
    compose_as_installed up -d --force-recreate --no-deps api >> "$WORKDIR/layout.log" 2>&1 || true
    _refused() {
        code="$(inspect_field '{{.State.ExitCode}}' "$(app_cid -a)")"
        [[ "$code" =~ ^[0-9]+$ && "$code" != 0 ]]
    }
    poll "$PHASE_TIMEOUT" _refused || fail "a retired variable (${retired}) did not stop the container with a nonzero exit code (last: ${code:-none})"
    # The log is read whole into a file before it is searched: `docker compose logs | grep -q` under pipefail fails when
    # grep stops at the match while compose still writes (SIGPIPE, exit 141), and the restarting container's log is long.
    docker compose -p "$PROJECT_NAME" logs --no-color api > "$WORKDIR/refusal.container.log" 2>&1 \
        || fail "cannot read the api container log: $(tail -c 300 "$WORKDIR/refusal.container.log")"
    grep -q -- "$retired" "$WORKDIR/refusal.container.log" \
        || fail "the refusal of ${retired} is not visible in the container log"
    ev "retired variable refused: the container stopped with exit code ${code} and the log names ${retired}"
    trap - EXIT
    _refusal_restore "$envfile" "$backup" || fail "restart of api after removing ${retired} failed"
    wait_stack_ready "after the refusal was cleared"
    ev "the install's .env restored; the stack is healthy again (container ${cid:0:12} replaced)"
}

# E1-d: a stop is orderly: exit code 0, inside the grace period, no SIGKILL in the log, queued work is
# finished or redelivered and not lost.
layout_stop_order() {
    local lib="${SLUG}-lay" lib_api cid grace t0 secs code sent stored
    lib_api="${API_PREFIX}/projects/${lib}"
    need_absent project "${lib}" "$lib_api"
    track_extra_project "$lib"
    create_project_and_wait "$lib" "" library
    ingest_images_into "$lib_api" async
    sent="$(st_get ingested)"
    cid="$(app_cid)"
    grace="$(inspect_field '{{.Config.StopTimeout}}' "$cid")"
    t0=$(date +%s)
    docker compose -p "$PROJECT_NAME" stop api >> "$WORKDIR/layout.log" 2>&1 || fail "docker compose stop api failed"
    secs=$(($(date +%s) - t0))
    code="$(inspect_field '{{.State.ExitCode}}' "$cid")"
    [[ "$code" == 0 ]] || fail "the api container stopped with exit code ${code}, not 0"
    [[ "$grace" =~ ^[0-9]+$ ]] && ((secs < grace)) || fail "the stop took ${secs}s against a grace period of ${grace:-?}s"
    docker compose -p "$PROJECT_NAME" logs --no-color api > "$WORKDIR/stop.container.log" 2>&1 \
        || fail "cannot read the api container log: $(tail -c 300 "$WORKDIR/stop.container.log")"
    ! grep -qiE 'sigkill|killed process|signal 9' "$WORKDIR/stop.container.log" || fail "the stop log shows a SIGKILL"
    ev "stop: exit code 0 after ${secs}s (grace ${grace}s), no SIGKILL in the log"
    op_cli start >> "$WORKDIR/layout.log" 2>&1 || fail "start after the stop failed"
    wait_stack_ready "after the stop and start"
    _drained() {
        api GET "${lib_api}/ingest/status"
        [[ "$HTTP_CODE" == 200 ]] && stored="$(jqb '.total // 0')" && [[ "$stored" -ge "$sent" ]]
    }
    poll "$PHASE_TIMEOUT" _drained || fail "the library holds ${stored:-0} of ${sent} photos after the stop and start: queued work was lost"
    ev "after the stop and start the library holds all ${sent} photos"
}

# E1-e: one-off commands start exactly one process, `reload` restarts one member, `restart` recreates.
layout_verbs() {
    local before_ids after_ids cid pid beat_pid started
    before_ids="$(running_services -a | tr '\n' ' ')"
    beat_pid="$(member_pid beat)"
    op_cli user list >> "$WORKDIR/layout.log" 2>&1 || fail "user list failed on the combined container"
    op_cli faces purge --dry-run >> "$WORKDIR/layout.log" 2>&1 || fail "faces purge --dry-run failed on the combined container"
    after_ids="$(running_services -a | tr '\n' ' ')"
    [[ "$before_ids" == "$after_ids" ]] || fail "a one-off command left a container behind (before: ${before_ids}; after: ${after_ids})"
    [[ "$(member_pid beat)" == "$beat_pid" ]] || fail "a one-off command restarted beat (a second bundle booted)"
    ev "one-off commands left no container and did not touch beat"
    cid="$(app_cid)"
    started="$(inspect_field '{{.State.StartedAt}}' "$cid")"
    pid="$(member_pid worker)"
    op_cli reload worker >> "$WORKDIR/layout.log" 2>&1 || fail "reload worker failed"
    _reloaded() { [[ "$(member_pid worker)" != "$pid" ]] && member_up worker; }
    poll "$PHASE_TIMEOUT" _reloaded || fail "reload worker did not restart the member"
    [[ "$(app_cid)" == "$cid" && "$(inspect_field '{{.State.StartedAt}}' "$cid")" == "$started" ]] \
        || fail "reload worker replaced the container: it must restart one member only"
    ev "reload worker restarted the member and kept the container"
    op_cli restart api-py >> "$WORKDIR/layout.log" 2>&1 || fail "restart api-py failed"
    wait_stack_ready "after restart api-py"
    [[ "$(app_cid)" != "$cid" ]] || fail "restart api-py kept the container: it must recreate it to apply a changed .env"
    ev "restart api-py recreated the combined container and it is healthy"
}

ph_layout() {
    [[ -n "$LAYOUT" ]] || skip "pass --layout home|scale to enable"
    need_install_dir
    [[ -n "$PROJECT_NAME" ]] || skip "needs --project-name"
    local installed
    installed="$(env_value OP_LAYOUT)"
    [[ "$installed" == "$LAYOUT" ]] || fail "the install records OP_LAYOUT=${installed:-<unset>}, not ${LAYOUT}"
    ev "OP_LAYOUT=${installed}"
    assert_layout_services "$LAYOUT"
    if [[ "$LAYOUT" == scale ]]; then
        ev "scale: one container per queue; the s6 supervision rows (E1-c to E1-e) apply to home only"
        return 0
    fi
    if ((! LAYOUT_SUPERVISION)); then
        ev "the container set only (--no-layout-supervision): another run does the supervision rows"
        return 0
    fi
    layout_supervision
}

# layout_for_footprint FOOTPRINT: the layout a v0.7.0 install of that footprint upgrades to.
layout_for_footprint() {
    case "$1" in
        tiny | small) echo home ;;
        *) echo scale ;;
    esac
}

# prepare_old_install: install the release named by --upgrade-from from its published assets, into the
# empty --install-dir, as a person would. It needs no API key. The person then makes the owner key (a
# setup link) and runs the acceptance run again without --prepare-only, which ingests, upgrades and checks.
prepare_old_install() {
    [[ -n "$INSTALL_DIR" && -n "$PROJECT_NAME" ]] || die_usage "--upgrade-from needs --install-dir and --project-name"
    [[ -z "$(ls -A "$INSTALL_DIR" 2> /dev/null)" ]] || die_usage "--install-dir ${INSTALL_DIR} is not empty: the old release installs into a new directory"
    command -v gh > /dev/null || die_usage "gh is required to fetch the release installer"
    local repo="${OP_GH_REPO:-davidamacey/OpenProcessor}" dl="$WORKDIR/old-release" sum
    local -a old_args
    read -r -a old_args <<< "$OLD_INSTALL_ARGS"
    mkdir -p "$dl"
    gh release download "$UPGRADE_FROM" --repo "$repo" --dir "$dl" \
        --pattern setup-openprocessor.sh --pattern SHA256SUMS || die_usage "gh release download ${UPGRADE_FROM} failed"
    sum="$(awk '$2 ~ /(^|\/)setup-openprocessor\.sh$/ {print $1}' "$dl/SHA256SUMS")"
    [[ -n "$sum" && "$(sha256sum "$dl/setup-openprocessor.sh" | cut -d' ' -f1)" == "$sum" ]] \
        || die_usage "setup-openprocessor.sh of ${UPGRADE_FROM} does not match its SHA256SUMS"
    bash "$dl/setup-openprocessor.sh" --unattended --version "$UPGRADE_FROM" --dir "$INSTALL_DIR" \
        --project "$PROJECT_NAME" "${old_args[@]}" || return 1
    upgrade_seed_files || return 1
    echo "old release ${UPGRADE_FROM} installed in ${INSTALL_DIR} (project ${PROJECT_NAME})."
    echo "next: make the owner key (${INSTALL_DIR}/openprocessor user setup-link), export OP_API_KEY, then run"
    echo "acceptance_run.sh again with the same --upgrade-from, --install-dir, --project-name and the new release's"
    echo "--installer-args (--release-dir ... --version ... --image-tag ...), without --prepare-only."
}

# E3 and E4: the install of an older release takes the new installer's upgrade, keeps its data and lands
# on the layout its footprint maps to, with no container of the other layout left.
ph_upgrade_layout() {
    [[ -n "$UPGRADE_FROM" ]] || skip "pass --upgrade-from vX.Y.Z to enable"
    need_install_dir
    [[ -n "$PROJECT_NAME" ]] || fail "needs --project-name"
    local state="${INSTALL_DIR}/.install/state.json" recorded footprint want lib lib_api stored got addrs
    recorded="$(sed -n -E 's/^  "version": "([^"]*)",?$/\1/p' "$state" | head -n1)"
    [[ "$recorded" == "$UPGRADE_FROM" ]] || fail "the install records ${recorded:-no version}, not ${UPGRADE_FROM}: it is not the old install"
    api GET /ready
    expect 200
    footprint="$(env_value OP_FOOTPRINT)"
    want="$(layout_for_footprint "$footprint")"
    ev "old install ${recorded} (footprint ${footprint:-<unset>}) is up; expected layout after the upgrade: ${want}"
    lib="${SLUG}-up"
    lib_api="${API_PREFIX}/projects/${lib}"
    need_absent project "${lib}" "$lib_api"
    track_extra_project "$lib"
    create_project_and_wait "$lib" "" library
    ingest_images_into "$lib_api"
    api GET "${lib_api}/ingest/status"
    expect 200
    stored="$(jqb '.total // 0')"
    [[ "$stored" =~ ^[0-9]+$ && "$stored" -gt 0 ]] || fail "the old install stores ${stored} photos in ${lib}"
    ev "old install: ${lib} stores ${stored} public photos"
    op_cli upgrade --yes "${INSTALLER_ARGS_ARR[@]}" >> "$WORKDIR/installer.log" 2>&1 || {
        # the installer also exits non-zero on an upgraded, healthy install (one model group failed): the run goes on then
        ! jq -e --arg old "$recorded" '.version != $old and (.upgrade_from_version // "") == ""' "$state" > /dev/null || st_set upgrade_done 1
        fail "upgrade from ${recorded} failed: $(tail -c 300 "$WORKDIR/installer.log")"
    }
    poll "$PHASE_TIMEOUT" live_ok || fail "the upgraded stack did not answer /live within ${PHASE_TIMEOUT}s"
    st_set upgrade_done 1
    got="$(env_value OP_LAYOUT)"
    [[ "$got" == "$want" ]] || fail "the upgrade wrote OP_LAYOUT=${got:-<unset>}, not ${want}"
    ev "OP_LAYOUT=${got} derived from footprint ${footprint:-<unset>}"
    assert_layout_services "$want"
    addrs="$(docker compose -p "$PROJECT_NAME" exec -T api getent ahostsv4 api-py | awk '{print $1}' | sort -u | wc -l)" # layout-ok: api-py is the DNS name being resolved, not a compose service
    [[ "$addrs" == 1 ]] || fail "the name api-py resolves to ${addrs} addresses inside api; exactly one container may answer it"
    ev "api-py resolves to exactly one address"
    if [[ "$want" == home ]]; then
        member_up beat || fail "the combined container's beat is not up"
        ev "exactly one beat: the member of api (no jobs-beat container)"
    else
        [[ "$(running_services | grep -cx jobs-beat)" == 1 ]] || fail "scale layout does not run exactly one jobs-beat"
        ev "exactly one beat: jobs-beat"
    fi
    api GET "${lib_api}/ingest/status"
    expect 200
    [[ "$(jqb '.total // 0')" == "$stored" ]] || fail "after the upgrade ${lib} stores $(jqb '.total // 0') photos, not ${stored} (data lost or re-ingested)"
    ev "photos kept: ${lib} still stores ${stored}, no re-ingest"
}
