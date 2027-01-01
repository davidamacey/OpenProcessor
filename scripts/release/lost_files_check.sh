#!/bin/bash
# =============================================================================
# lost_files_check.sh - the lost-file stop on a real, running install (scripts/lib/lost_files.sh)
# =============================================================================
#   OP_API_KEY=... scripts/release/lost_files_check.sh --dir DIR --project NAME --url URL -- INSTALLER --data-dir FOLDER [ARG...]
#
# tests/installer/test_lost_files.py proves the rules with a stand-in for Docker; this proves them with the real one, on
# an install that is thrown away right after (the round's small install, its last step). INSTALLER ARG... is the
# command the install was made with. Each of the four files is moved aside in turn, beside the running containers:
#   1. the installer, unattended, stops with exit 9, names the file, makes no new one and touches no container;
#      `openprocessor start` stops too for the three files under secrets/;
#   2. the two passwords are not given up by --accept-lost-files either;
#   3. with .env gone, --accept-lost-files makes a new one: the restore point is taken, the install comes up, and the
#      owner's key still opens the same projects (the same database).
# INSTALLER ARG... names a data folder (--data-dir); without it the stop must read that folder from Docker, and it does not
# go on. An install whose database is in a Docker volume is only played: an empty volume with Compose's labels.
# A file that was moved is put back at the end, whatever happened; its content is never read or printed.
# Exit 0 when every check held, 1 with the first that did not, 2 on a usage error.
set -euo pipefail

CONSENT=9
DIR="" PROJECT="" URL=""
usage() {
    echo "usage: lost_files_check.sh --dir DIR --project NAME --url URL -- INSTALLER --data-dir FOLDER [ARG...]" >&2
    exit 2
}
while (($# > 0)); do
    case "$1" in
        --dir) DIR="${2:?}" && shift 2 ;;
        --project) PROJECT="${2:?}" && shift 2 ;;
        --url) URL="${2:?}" && shift 2 ;;
        --) shift && break ;;
        *) usage ;;
    esac
done
[[ -n "$DIR" && -n "$PROJECT" && -n "$URL" && $# -gt 0 && -n "${OP_API_KEY:-}" ]] || usage
[[ -s "$DIR/.env" && -s "$DIR/.install/state.json" ]] || {
    echo "no finished install in $DIR" >&2
    exit 2
}
INSTALL=("$@")
DATA="" UNNAMED=() # the data folder, and the same command without it
while (($# > 0)); do
    if [[ "$1" == --data-dir ]]; then
        DATA="${2:?}" && shift 2
    else
        UNNAMED+=("$1") && shift
    fi
done
[[ -n "$DATA" ]] || usage
ENV_FILE=.env
SUPER=secrets/postgres/super_password
TOKEN=secrets/library/token_key
BACKUP=secrets/backup/local/repository_password
LOG="$(mktemp)"
PLAYED="$(mktemp -d)"
PLAYED_PROJECT="${PROJECT}-played"
AWAY=""

put_back() {
    [[ -z "$AWAY" ]] || mv -f "$DIR/$AWAY.lost-check" "$DIR/$AWAY"
    AWAY=""
}
trap 'put_back; docker volume rm -f "${PLAYED_PROJECT}_openprocessor-pg" > /dev/null 2>&1; rm -rf -- "$PLAYED" "$LOG"' EXIT
fail() {
    echo "FAILED: $*" >&2
    tail -n 25 "$LOG" >&2
    exit 1
}
take_away() {
    [[ -s "$DIR/$1" ]] || fail "$1 is not in the install, so its loss cannot be tried"
    mv "$DIR/$1" "$DIR/$1.lost-check"
    AWAY="$1"
}
containers() { docker ps -aq --no-trunc --filter "label=com.docker.compose.project=$PROJECT" | sort; }
# the key reaches curl through its config on stdin, so it is in no command line
projects() {
    printf 'header = "Authorization: Bearer %s"\n' "$OP_API_KEY" \
        | curl -fsS --max-time 60 -K - "$URL/curation/projects?include_archived=true" | jq -e '.total'
}
# the lines of `backup list` that are a restore point (tests/install/test_backup_cli.py reads them the same way)
restore_points() { "$DIR/openprocessor" backup list --target local 2> "$LOG" | awk '/^  / && NF > 3 { n++ } END { print n + 0 }'; }
# stops LABEL FILE RC COMMAND...: the command ends with RC (any but 0 when RC is "any") and changes nothing
stops() {
    local label="$1" file="$2" want="$3" rc=0 before
    shift 3
    before="$(containers)"
    timeout 600 "$@" < /dev/null > "$LOG" 2>&1 || rc=$?
    if [[ "$want" == any ]]; then
        ((rc != 0 && rc != 124)) || fail "$label: exit $rc, expected a stop"
    else
        ((rc == want)) || fail "$label: exit $rc, expected $want"
    fi
    grep -qF "$DIR/$file: " "$LOG" || fail "$label: the message does not name $DIR/$file"
    [[ ! -e "$DIR/$file" ]] || fail "$label: a new $file was made"
    [[ "$(containers)" == "$before" ]] || fail "$label: the containers changed"
    echo "ok: $label"
}

# copies must exist, or the loss of their password is no loss
"$DIR/openprocessor" backup now --target local > "$LOG" 2>&1 || fail "no first backup could be made"

for file in "$ENV_FILE" "$SUPER" "$TOKEN" "$BACKUP"; do
    take_away "$file"
    stops "without $file the installer stops" "$file" "$CONSENT" "${INSTALL[@]}"
    [[ "$file" == "$ENV_FILE" ]] || stops "without $file openprocessor start stops" "$file" any "$DIR/openprocessor" start
    case "$file" in
        "$SUPER" | "$BACKUP") stops "$file is not given up by --accept-lost-files" "$file" "$CONSENT" "${INSTALL[@]}" --accept-lost-files ;;
    esac
    put_back
done

take_away "$ENV_FILE"
stops "a lost .env is not given up while the data folder is not named" "$ENV_FILE" "$CONSENT" "${UNNAMED[@]}" --accept-lost-files
grep -qF -- "--data-dir $DATA" "$LOG" || fail "the message does not name the data folder Docker knows"
put_back

mkdir -p "$PLAYED/secrets/postgres"
echo played > "$PLAYED/secrets/postgres/super_password"
docker volume create --label "com.docker.compose.project=$PLAYED_PROJECT" --label com.docker.compose.volume=openprocessor-pg \
    "${PLAYED_PROJECT}_openprocessor-pg" > /dev/null || fail "the played volume could not be made"
played() (
    log_error() { echo "$*" >&2; }
    log_warn() { echo "$*" >&2; }
    # shellcheck source=scripts/lib/lost_files.sh
    source "$DIR/scripts/lib/lost_files.sh"
    lost_files_refuse "$PLAYED" --project "$PLAYED_PROJECT"
)
played > "$LOG" 2>&1 && fail "a lost .env beside a database volume did not stop"
grep -qF "the Docker volume ${PLAYED_PROJECT}_openprocessor-pg" "$LOG" || fail "the message does not name the database volume"
echo "ok: a lost .env beside a database in a Docker volume stops"
# the two commands of INSTALLATION.md, "An old library in the way"; the label limits them to the played project
docker ps -aq --filter "label=com.docker.compose.project=$PLAYED_PROJECT" | xargs -r docker rm -fv > "$LOG" 2>&1 \
    && docker volume ls -q --filter "label=com.docker.compose.project=$PLAYED_PROJECT" | xargs -r docker volume rm > "$LOG" 2>&1 \
    || fail "the commands of the manual failed"
rm "$PLAYED/secrets/postgres/super_password"
played > "$LOG" 2>&1 || fail "the name is not free after the commands of the manual"
echo "ok: the commands of the manual free the name of an old library"

had="$(projects)" || fail "the projects of the install cannot be listed"
points="$(restore_points)" || fail "the restore points cannot be listed"
((points > 0)) || fail "the first backup is not listed"
take_away "$ENV_FILE"
"${INSTALL[@]}" --accept-lost-files < /dev/null > "$LOG" 2>&1 || fail "the installer with --accept-lost-files and no .env: exit $?"
[[ -s "$DIR/$ENV_FILE" ]] || fail "no new .env was made"
# the new .env is the install's now; the old one is not put back over it
rm -f "$DIR/$ENV_FILE.lost-check"
AWAY=""
curl -fsS --max-time 60 --retry 20 --retry-delay 15 --retry-connrefused --retry-all-errors -o /dev/null "$URL/ready" || fail "the install is not ready with its new .env"
now="$(projects)" || fail "the owner's key does not open the install with its new .env"
[[ "$now" == "$had" ]] || fail "the install shows $now projects, before it showed $had"
now="$(restore_points)" || fail "the restore points cannot be listed with the new .env"
((now > points)) || fail "no restore point was taken before the install went on"
echo "ok: a new .env beside the old database: restore point taken, ready, the same $had projects"
