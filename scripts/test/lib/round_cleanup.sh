# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# The cleanup of scripts/test/round.sh, part of the round. After the verdict: the small evidence is copied to the history
# folder (input OP_R3_HISTORY_DIR), the folders of the installs that are down are handed back to the user and removed
# with the nextest archives, and the round's image tags go. At the start of a round the tags of earlier rounds go.
# Kept, always: an install that is still up (--keep, or one waiting for the second stage of fe-ui-acceptance) or left in
# a round folder (the owner stack), every image tag its .install/state.json names, and an image a running container
# uses. Nothing is left without being named.
#
# Globals set by round.sh: OUT, DRY, KEEP (array), ROUND_IMAGE_TAG, INPUTS_FILE.

# apply_keeps: the installs named by --keep are remembered in <out>/.keep, so a later call on the same --out leaves them
# up too; `--phase cleanup` forgets them.
apply_keeps() {
    local name
    for name in ${KEEP[@]+"${KEEP[@]}"}; do
        mkdir -p "$OUT/.keep"
        : > "$OUT/.keep/$name"
    done
}

# recipe_names_dir DIR: does a teardown recipe that is still to run belong to the install in DIR?
recipe_names_dir() {
    local file
    for file in "$OUT"/.down/*.sh; do
        [[ -f $file ]] && grep -qF -- "cd $(printf '%q' "$1");" "$file" && return 0
    done
    return 1
}

# kept_install_dirs: the installs that still need their images: one of this round with a recipe still to run, one
# compose has containers of (the folder it records on each, https://docs.docker.com/reference/compose-file/services/#labels),
# and one left in this or a sibling round folder outside inst/ (the owner stack: `openprocessor stop` removes its
# containers and the next `start` needs the images again).
kept_install_dirs() {
    local dir
    {
        for dir in "$OUT"/inst/*; do
            [[ -d $dir ]] && recipe_names_dir "$dir" && printf '%s\n' "$dir"
        done
        for dir in "$(dirname "$OUT")"/*/*/.install/state.json; do
            printf '%s\n' "${dir%/.install/state.json}"
        done
        docker ps -a --format '{{.Label "com.docker.compose.project.working_dir"}}' 2> /dev/null
    } | sort -u | while IFS= read -r dir; do
        [[ -n $dir && -f $dir/.install/state.json ]] && printf '%s\n' "$dir"
    done
}

# tag_named_by_install TAG: the folder of a kept install whose state names the tag.
tag_named_by_install() {
    local dir
    while IFS= read -r dir; do
        grep -qF -- "$1" "$dir/.install/state.json" && {
            printf '%s' "$dir"; return 0
        }
    done < <(kept_install_dirs)
    return 1
}

# remove_round_images this|earlier: the op-local tags of this round, or of the rounds before it. An image goes by tag,
# never with force (https://docs.docker.com/reference/cli/docker/image/rm/).
remove_round_images() {
    local which=$1 ref tag keeper running removed=0
    running=$(docker ps --format '{{.Image}}' 2> /dev/null)
    while IFS= read -r ref; do
        tag=${ref##*:}
        [[ $tag =~ -r3-[0-9a-f]{8}$ ]] || continue
        if [[ $which == this ]]; then
            [[ $tag == "$ROUND_IMAGE_TAG" ]] || continue
        else
            [[ $tag != "$ROUND_IMAGE_TAG" ]] || continue
        fi
        if keeper=$(tag_named_by_install "$tag"); then
            say "cleanup: kept $ref (the install in $keeper names its tag)"
        elif grep -qxF -- "$ref" <<< "$running"; then
            say "cleanup: kept $ref (a running container uses it)"
        elif docker image rm "$ref" > /dev/null; then
            say "cleanup: removed $ref"
            removed=1
        else
            say "cleanup: could not remove $ref"
        fi
    done < <(docker image ls --filter 'reference=op-local/*' --format '{{.Repository}}:{{.Tag}}' 2> /dev/null)
    # a round resumed on this --out must build again what is gone
    if [[ $which == this && $removed == 1 ]]; then rm -f "$OUT/.built/images" "$OUT/.built/test-images"; fi
}

# hand_back DIR: what a container wrote into a bind mount is root's; give it back to this user through a container (an
# image the round built), so that no step needs sudo (https://docs.docker.com/engine/storage/bind-mounts/).
hand_back() {
    local image
    for image in "$(round_image api)" "$(round_image postgres)"; do
        docker image inspect "$image" > /dev/null 2>&1 || continue
        timeout 600 docker run --rm --pull=never --user 0 -v "$1:/d" --entrypoint chown "$image" -R "$(id -u):$(id -g)" /d
        return
    done
    say "cleanup: no image of the round left to hand $1 back with"
    return 1
}

# _remove_folder DIR: handed back first; what cannot be removed is named.
_remove_folder() {
    [[ -d $1 ]] || return 0
    hand_back "$1" || true
    if rm -rf -- "$1"; then say "cleanup: removed $1"; else say "cleanup: could not remove all of $1"; fi
}

remove_round_folders() {
    local dir
    for dir in "$OUT"/inst/*; do
        [[ -d $dir ]] || continue
        if recipe_names_dir "$dir"; then
            say "cleanup: kept $dir (its install is up)"
        else
            _remove_folder "$dir"
        fi
    done
    rm -rf -- "$OUT/archives" "$OUT/tmp"
    # a round resumed on this --out must build the archives again; a scan that was stopped leaves its unpacked images
    rm -rf -- "$OUT/trivy/tmp"
    rm -f "$OUT/.built/archive-cpu" "$OUT/.built/archive-gpu"
}

# The small evidence of the round, copied where it outlives the round folder. Never the keys, never a build artefact.
archive_round() {
    local root dest file
    root=$(input_value OP_R3_HISTORY_DIR)
    if [[ -z $root ]]; then
        say "cleanup: not archived: OP_R3_HISTORY_DIR is not set in $INPUTS_FILE"
        return 0
    fi
    dest="$root/$(basename "$OUT")"
    mkdir -p "$dest" || {
        say "cleanup: not archived: cannot make $dest"; return 0
    }
    for file in "$OUT"/*.tsv "$OUT"/*.txt "$OUT"/*.log "$OUT"/*.json "$OUT"/*.xml; do
        [[ -e $file ]] && cp -r "$file" "$dest/"
    done
    for file in "$OUT"/ui-acceptance/*/verdicts; do
        [[ -d $file ]] || continue
        mkdir -p "$dest/ui-verdicts/$(basename "$(dirname "$file")")"
        cp -r "$file/." "$dest/ui-verdicts/$(basename "$(dirname "$file")")/"
    done
    while IFS= read -r file; do
        cp "$file" "$dest/"
    done < <(find "$OUT" -maxdepth 3 -name 'vram_table.*' -not -path "$dest/*" 2> /dev/null)
    if [[ -d $OUT/evidence ]]; then
        tar -czf "$dest/evidence.tar.gz" -C "$OUT" evidence || say "cleanup: the evidence folder was not archived whole"
    fi
    say "cleanup: archived to $dest"
}

# The server of the test databases goes with its data at the end of every round, green, red or stopped. It is shared with
# every checkout on the host, so it stays while another test run uses it.
stop_seed_server() {
    say "cleanup: test databases: $("$ROOT/scripts/test/stop_seed_server.sh" 2>&1 | tail -n 1)"
}

# -- a round that does not reach its end --------------------------------------------------------------------------
# <out>/.running holds the pid and start time of the round from its first step to its last. It is still there when the
# round is stopped (the exit trap cleans up) and when it is killed or the host goes down (the next round does).

round_temp_dir() { printf '%s/.claude/tmp/r%s' "$MAIN_ROOT" "$1"; }

# start_running: the round's temp folder is on the data disk, with a short name: a Unix socket path holds 107 bytes.
start_running() {
    local temp
    temp=$(round_temp_dir "$$")
    mkdir -p "$temp"
    export TMPDIR="$temp" PYTEST_DEBUG_TEMPROOT="$temp"
    printf '%s %s\n' "$$" "$(start_of "$$")" > "$OUT/.running"
}

end_running() {
    rm -rf -- "$(round_temp_dir "$$")"
    rm -f "$OUT/.running"
}

# clean_stopped_round PID: what the stopped round of that pid wrote, but for its logs, results and evidence.
clean_stopped_round() {
    remove_round_folders
    if [[ -d $CARGO_TARGET_DIR ]]; then
        (cd "$ROOT/engine" && timeout 1800 cargo clean) >> "$OUT/cleanup.log" 2>&1 || say "cleanup: cargo clean failed ($OUT/cleanup.log)"
    fi
    rm -f "$OUT/.built/archive-native-bin"
    stop_seed_server
    rm -rf -- "$(round_temp_dir "$1")"
    rm -f "$OUT/.running"
}

# clean_dead_rounds: the rounds beside this one that were killed. The stacks and the build folder have one name for every
# round, so nothing is touched while another round runs.
clean_dead_rounds() {
    local file pid start
    local -a dead=()
    for file in "$(dirname "$OUT")"/*/.running; do
        [[ -f $file ]] || continue
        read -r pid start < "$file"
        if still_is "$pid" "$start"; then
            say "cleanup: a round is running in ${file%/.running}: nothing of an earlier round is removed"
            return 0
        fi
        dead+=("$pid:${file%/.running}")
    done
    for file in ${dead[@]+"${dead[@]}"}; do
        (
            OUT=${file#*:}
            say "cleanup: the round in $OUT was killed"
            [[ ! -f $OUT/head.txt ]] || ROUND_IMAGE_TAG="$(< "$ROOT/VERSION")-r3-$(head -c 8 "$OUT/head.txt")"
            kill_tracks
            if teardown_all; then
                clean_stopped_round "${file%%:*}"
            else
                say "cleanup: a stack or an install of it is still up; the next round tries again: $OUT/.down"
            fi
        )
    done
}

# cleanup_round: after the teardown of the stacks and installs.
cleanup_round() {
    if [[ $DRY == 1 ]]; then
        say "[cleanup] archive: the evidence of $OUT into the folder OP_R3_HISTORY_DIR names"
        say "[cleanup] folders: hand back and remove $OUT/inst (not an install that is up), $OUT/archives and $OUT/tmp"
        say "[cleanup] test databases: take the seed server away with its data (not while another run uses it)"
        say "[cleanup] images: remove op-local/*:$ROUND_IMAGE_TAG (not one a kept install names or a running container uses)"
        return 0
    fi
    archive_round
    remove_round_folders
    stop_seed_server # before the images: its container may hold one
    remove_round_images this
}

# `--phase cleanup`: what --keep and a pending UI stage left up comes down now (but for the installs this call keeps),
# and the round folder is cleaned.
phase_cleanup() {
    CUR_TIER=cleanup
    if [[ $DRY == 1 ]]; then
        say "[cleanup] teardown: every recipe of $OUT/.down but the installs named by --keep"
    else
        rm -rf -- "$OUT/.keep" "$OUT/.keep-installs"
        apply_keeps
        teardown_all || echo "round.sh: a stack or an install is still up; the recipes are in $OUT/.down" >&2
    fi
    cleanup_round
}
