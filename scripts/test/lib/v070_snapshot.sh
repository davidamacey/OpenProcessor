# shellcheck shell=bash
# The frozen 0.7.0 install of the round (plan 31 A8). 0.7.0 is frozen and pinned by digest, so one passing install is
# the same install every time: it is saved once, after the round's own 0.7.0 installer and owner key, and restored by
# later rounds instead of installing it and building its engines again. A snapshot is the install folder, each named
# volume of the compose project (Docker's documented `docker run --rm -v <volume>:... tar` backup,
# https://docs.docker.com/engine/storage/volumes/#back-up-restore-or-migrate-data-volumes, taken with the stack
# stopped) and the round's keys of the install. It is kept under <store>/<key>/, one at a time, readable by the owner
# only (it holds the install's secrets). The key is the sha256 of v0.7.0's SHA256SUMS, the card's name and driver
# major, the installer arguments, the port base and the project name: any change of those installs again.
#
# Sourced inside a step's shell (round_install.sh); defines functions only, and needs no `set -e`.

V070_RELEASE=v0.7.0
# /ready after a start: 45 tries 20 s apart (the models and the VLM load again)
V070_READY_RETRIES=45

# v070_card GPU: what the engines of an install depend on, printed: the card's name and the driver's major, one a line.
v070_card() {
    local card driver
    card=$(nvidia-smi -i "$1" --query-gpu=name,driver_version --format=csv,noheader) || return 1
    driver=${card##*, }
    [[ -n $driver ]] || return 1
    printf '%s\n' "${card%, *}" "${driver%%.*}"
}

# v070_record_card INSTALL_DIR GPU: the install keeps the card it was made on; 0.7.0 records none, and an install is
# adopted only for the same one.
v070_record_card() {
    v070_card "$2" > "$1/.install/round-card"
}

# v070_key SUMS GPU OLD_ARGS PORT_BASE PROJECT: the snapshot key, printed.
v070_key() {
    local sums=$1 gpu=$2 old_args=$3 port_base=$4 project=$5 card
    card=$(v070_card "$gpu") && [[ -s $sums ]] || {
        echo "v070_snapshot: no release checksums or no card to make the key of" >&2
        return 1
    }
    {
        cat "$sums"
        printf '%s\n' "$card" "$old_args" "$port_base" "$project"
    } | sha256sum | cut -d' ' -f1
}

# v070_start INSTALL_DIR URL: the install's own CLI starts it, and /ready answers. The round's OP_SECRETS_DIR is
# dropped: 0.7.0's CLI would hand it to compose and mount the checkout's secrets. VLM_REASONING_PARSER is set
# empty, as for the install (round_install.sh, _setup_v070).
v070_start() {
    env -u OP_SECRETS_DIR VLM_REASONING_PARSER= "$1/openprocessor" start || return 1
    curl -fsS --max-time 20 --retry "$V070_READY_RETRIES" --retry-delay 20 --retry-connrefused --retry-all-errors \
        "$2/ready" > /dev/null
}

_v070_empty() {
    [[ -z $(ls -A "$1" 2> /dev/null) ]] || {
        echo "v070_snapshot: $1 is not empty; a restore never mixes two installs" >&2
        return 1
    }
}

# _v070_relocate INSTALL_DIR OLD_DIR: the files that record where the install is (.env, .install/) name the new folder.
_v070_relocate() {
    local dir=$1 old=$2 pattern file
    local -a files=()
    [[ -n $old && $old != null && $old != "$dir" ]] || return 0
    pattern=$(printf '%s' "$old" | sed 's/[][\.*^$|]/\\&/g')
    mapfile -t files < <(grep -rIlF -- "$old" "$dir/.env" "$dir/.install" 2> /dev/null)
    for file in "${files[@]}"; do
        sed -i "s|$pattern|$dir|g" "$file" || return 1
    done
}

# _v070_stop INSTALL_DIR PROJECT: the whole install is down, by its own CLI (it keeps the volumes). `docker compose -p` from
# another folder would read that folder's compose file, and a service it does not name (0.7.0's model server, a worker
# of a profile) would go on writing while the volumes are copied.
_v070_stop() {
    local left
    env -u OP_SECRETS_DIR "$1/openprocessor" stop || return 1
    left=$(docker ps -q --filter "label=com.docker.compose.project=$2") || return 1
    [[ -z $left ]] || {
        echo "v070_snapshot: containers of $2 are still running after the stop, so nothing is saved: ${left//$'\n'/ }" >&2
        return 1
    }
}

# v070_save STORE KEY INSTALL_DIR KEYS_DIR PROJECT IMAGE URL: the snapshot of the running install, replacing any
# other. The stack is stopped for it and started again, also when a copy failed.
v070_save() {
    local store=$1 key=$2 install=$3 keys=$4 project=$5 image=$6 url=$7 volume old rc=0
    local new="$store/.new"
    local -a volumes=()
    grep -q "\"version\": \"$V070_RELEASE\"" "$install/.install/state.json" || {
        echo "v070_snapshot: $install is not a $V070_RELEASE install; not saved" >&2
        return 1
    }
    rm -rf -- "$new"
    (umask 077 && mkdir -p "$new/volumes" "$new/keys") || return 1
    mapfile -t volumes < <(docker volume ls -q --filter "label=com.docker.compose.project=$project")
    _v070_stop "$install" "$project" || {
        rm -rf -- "$new"
        v070_start "$install" "$url"
        return 1
    }
    docker run --rm --network none --user 0 -v "$install:/src:ro" -v "$new:/dst" --entrypoint tar "$image" \
        --numeric-owner -C /src -cpf /dst/install.tar . || rc=1
    for volume in "${volumes[@]}"; do
        [[ -n $volume ]] || continue
        docker run --rm --network none --user 0 -v "$volume:/src:ro" -v "$new/volumes:/dst" --entrypoint tar "$image" \
            --numeric-owner -C /src -cpf "/dst/$volume.tar" . || rc=1
    done
    cp -a "$keys/." "$new/keys/" || rc=1
    printf '%s\n' "$install" > "$new/install_dir"
    v070_start "$install" "$url" || rc=1
    if ((rc != 0)); then
        rm -rf -- "$new"
        return "$rc"
    fi
    : > "$new/complete"
    rm -rf -- "${store:?}/$key"
    mv "$new" "$store/$key" || return 1
    # one snapshot at a time: only folders this file made (a 64-hex name with its marker) are removed
    for old in "$store"/*/complete; do
        old=${old%/complete}
        [[ ${old##*/} =~ ^[0-9a-f]{64}$ && ${old##*/} != "$key" ]] && rm -rf -- "$old"
    done
    echo "v070_snapshot: saved $key"
}

# v070_restore STORE KEY INSTALL_DIR KEYS_DIR PROJECT IMAGE URL: exit 3 when the store holds no snapshot of KEY.
v070_restore() {
    local store=$1 key=$2 install=$3 keys=$4 project=$5 image=$6 url=$7 tar volume
    local snap="$store/$key"
    [[ -f $snap/complete ]] || return 3
    _v070_empty "$install" || return 1
    mkdir -p "$install" "$keys" || return 1
    docker run --rm --network none --user 0 -v "$snap:/src:ro" -v "$install:/dst" --entrypoint tar "$image" \
        --numeric-owner -C /dst -xpf /src/install.tar || return 1
    for tar in "$snap"/volumes/*.tar; do
        [[ -f $tar ]] || continue
        volume=$(basename "$tar" .tar)
        # the labels compose itself writes, so the stack adopts the volume and the preflight can name it
        docker volume create --label "com.docker.compose.project=$project" \
            --label "com.docker.compose.volume=${volume#"${project}"_}" "$volume" || return 1
        docker run --rm --network none --user 0 -v "$snap/volumes:/src:ro" -v "$volume:/dst" --entrypoint tar "$image" \
            --numeric-owner -C /dst -xpf "/src/$volume.tar" || return 1
    done
    cp -a "$snap/keys/." "$keys/" || return 1
    _v070_relocate "$install" "$(< "$snap/install_dir")" || return 1
    v070_start "$install" "$url"
}

# v070_matches INSTALL_DIR PROJECT OLD_ARGS: does the install's own record say it was installed with these arguments?
# The arguments are the key's: port base, footprint, tiers, card of each service (.install/state.json) and GPU profile
# (.env: 0.7.0's state has no field of its own for it).
v070_matches() {
    local state="$1/.install/state.json" project=$2 old_args=$3 word flag='' tier part
    local footprint='' tiers='' port_base='' gpu_plan='' profile=''
    local -a words
    read -r -a words <<< "$old_args"
    for word in "${words[@]}"; do
        case "$flag" in
            --footprint) footprint=$word ;;
            --profile) profile=$word ;;
            --tiers) tiers=$word ;;
            --port-base) port_base=$word ;;
            --gpu-plan) gpu_plan=$word ;;
        esac
        flag=$word
    done
    jq -e --arg v "$V070_RELEASE" --arg p "$project" --arg f "$footprint" --arg port "API_PORT=$((port_base + 3))" \
        '.version == $v and .project == $p and .footprint == $f and (.ports | split(",") | index($port) != null)' \
        "$state" > /dev/null 2>&1 || return 1
    grep -qx "GPU_PROFILE=$profile" "$1/.env" || return 1
    for tier in ${tiers//,/ }; do
        [[ $tier == core ]] && continue
        jq -e --arg t "$tier" '.tiers | split(" ") | index($t) != null' "$state" > /dev/null || return 1
    done
    for part in ${gpu_plan//,/ }; do
        jq -e --arg k "$part" '.gpu_plan | split(",") | index($k) != null' "$state" > /dev/null || return 1
    done
}

# v070_adopt FROM INSTALL_DIR PROJECT IMAGE URL OLD_ARGS GPU: an existing 0.7.0 install folder becomes the round's
# install. Exit 3 when its record does not match: other arguments, or another card or driver. The folder alone is copied
# and the volumes are made anew, so nothing may have been ingested: whatever was is in the project's volumes, and while
# those exist (compose would attach them to the copy) the adoption fails.
v070_adopt() {
    local from=$1 install=$2 project=$3 image=$4 url=$5 old_args=$6 gpu=$7 volumes
    v070_matches "$from" "$project" "$old_args" || {
        echo "v070_snapshot: $from was not installed as this round installs 0.7.0; not adopted" >&2
        return 3
    }
    [[ -f $from/.install/round-card && $(< "$from/.install/round-card") == "$(v070_card "$gpu")" ]] || {
        echo "v070_snapshot: $from was not made on this card and driver (or does not record them); not adopted" >&2
        return 3
    }
    volumes=$(docker volume ls -q --filter "label=com.docker.compose.project=$project") || return 1
    [[ -z $volumes ]] || {
        echo "v070_snapshot: volumes of $project exist, so $from cannot be adopted: ${volumes//$'\n'/ }" >&2
        return 1
    }
    _v070_empty "$install" || return 1
    mkdir -p "$install" || return 1
    docker run --rm --network none --user 0 -v "$from:/src:ro" -v "$install:/dst" --entrypoint cp "$image" \
        -a /src/. /dst/ || return 1
    _v070_relocate "$install" "$(jq -r '.install_dir' "$install/.install/state.json")" || return 1
    v070_start "$install" "$url"
}

# v070_fill STORE WORK INSTALL_DIR KEYS_DIR PROJECT IMAGE URL GPU PORT_BASE OLD_ARGS FROM: the install from the
# snapshot of this key, else from FROM (ROUND_SNAPSHOT_FROM, may be empty). <WORK>/key holds the key and <WORK>/from
# says what happened: `restored`, `adopted`, or nothing (the installer runs).
v070_fill() {
    local store=$1 work=$2 install=$3 keys=$4 project=$5 image=$6 url=$7 gpu=$8 port_base=$9 old_args=${10} from=${11}
    local key rc
    mkdir -p "$work" || return 1
    rm -f -- "$work/from" "$work/key"
    [[ -s $work/SHA256SUMS ]] || gh release download "$V070_RELEASE" -p SHA256SUMS -D "$work" || return 1
    key=$(v070_key "$work/SHA256SUMS" "$gpu" "$old_args" "$port_base" "$project") || return 1
    printf '%s\n' "$key" > "$work/key"
    v070_restore "$store" "$key" "$install" "$keys" "$project" "$image" "$url"
    rc=$?
    case $rc in
        0)
            echo restored > "$work/from"
            return 0
            ;;
        3) echo "v070_snapshot: no snapshot of key $key in $store" ;;
        *) return "$rc" ;;
    esac
    [[ -n $from ]] || return 0
    v070_adopt "$from" "$install" "$project" "$image" "$url" "$old_args" "$gpu"
    rc=$?
    case $rc in
        0) echo adopted > "$work/from" ;;
        3) ;;
        *) return "$rc" ;;
    esac
}

# cache_copy FROM TO IMAGE: the prepared graphs and built engines of one model cache into another, entries the target
# does not have. Copied, not linked: a link out of the folder would not resolve inside the containers that mount it.
# Run as root in a container, because both caches hold files the product's containers wrote. tar --skip-old-files keeps
# what is there and succeeds (GNU tar manual, "Overwriting Existing Files"; `cp -n` changed its status across releases).
cache_copy() {
    local from=$1 to=$2 image=$3
    [[ -d $from && -d $to ]] || {
        echo "cache_copy: nothing to copy from $from to $to"
        return 0
    }
    docker run --rm --network none --user 0 -v "$from:/from:ro" -v "$to:/to" --entrypoint bash "$image" -c \
        'set -euo pipefail; cd /from ; for d in prepared engines; do [ -d $d ] || continue; tar -cf - $d | tar -C /to --skip-old-files -xpf - ; done'
}
