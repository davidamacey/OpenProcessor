# shellcheck shell=bash
# The converted models and the TensorRT engines of our cards, one copy for every round: the model repository the
# device tests read (input OP_TRT_TEST_MODELS, usually on a network disk). Before an installer run a test install gets
# the models it would convert and the engines of its own card in its models/ folder; after it, an engine the install had
# to build is kept in STORE-installs, so no engine is built twice. Not in STORE itself: a device test reads every engine
# of a model there, and an install of another profile needs other batch sizes. The installer still decides:
# export/install_weights.py keeps a pair only when its manifest names the pinned source and the file's hash is right, and
# export/trt/build_engines.py keeps an engine only when it fits the model, the card, TensorRT and the settings
# (engine_key.check_engine). Whatever does not fit is made again.
#
# Sourced inside a step's shell (round_install.sh); defines functions only.

# engine_store_models TIERS: the models an install of these tiers (the installer's comma list) converts, one per line.
engine_store_models() {
    # shellcheck source=../../lib/model_groups.sh
    source scripts/lib/model_groups.sh
    local groups group
    groups=$(model_setup_groups_for_tiers "${1//,/ }") || return 1
    for group in $groups; do model_setup_group_models "$group" | tr ' ' '\n'; done | sed '/^$/d' | sort -u
}

# _engine_store_same A B: both folders hold the same converted model, so an engine of one is an engine of the other.
_engine_store_same() {
    local file
    for file in model.json model.safetensors; do cmp -s "$1/$file" "$2/$file" || return 1; done
}

# _engine_store_copy FROM TO: the engine folder FROM as TO, whole or not at all; one that is there stays.
_engine_store_copy() {
    local from=$1 to=$2 work
    [[ ! -e $to ]] || return 1
    mkdir -p "${to%/*}" && work=$(mktemp -d "${to%/*}/.new-XXXXXX") || return 2
    if cp -p "$from/engine.json" "$from/engine.plan" "$work/" && chmod 755 "$work" && mv -nT "$work" "$to" && [[ ! -e $work ]]; then
        return 0
    fi
    rm -rf -- "$work"
    [[ -e $to ]] && return 1
    return 2
}

# engine_store_seed STORE MODELS GPU NAME...: each NAME's converted pair from STORE, and the engines made on the card GPU
# from STORE and the folders beside it (STORE-small: the view of the 12 GB card's profile, STORE-installs), into the
# model folder MODELS of an install. Copied, not linked: an install owns its files and the engine refuses
# a symbolic link. Nothing that is there is replaced; an install's own conversion that differs gets no engine.
engine_store_seed() {
    local store=$1 models=$2 gpu=$3 card name pair to engine rc pairs=0 engines=0
    shift 3
    [[ -d $store ]] || {
        echo "engine_store: $store is missing" >&2
        return 1
    }
    card=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader) && [[ -n $card ]] || return 1
    for name in "$@"; do
        [[ -f $store/$name/1/model.json && -f $store/$name/1/model.safetensors ]] || {
            echo "engine_store: no $name; the install converts it"
            continue
        }
        pair=$store/$name/1 to=$models/$name/1
        if [[ ! -e $to/model.json ]]; then
            # the manifest last: a pair that was cut short is copied again
            mkdir -p "$to" && cp -p "$pair/model.safetensors" "$to/" && cp -p "$pair/model.json" "$to/" || return 1
            pairs=$((pairs + 1))
        elif ! _engine_store_same "$pair" "$to"; then
            echo "engine_store: the install's own $name differs; it builds its engines"
            continue
        fi
        for engine in "$store"{,-*}/"$name"/1/trt/*/engine.json; do
            [[ -f $engine && $(jq -r '.card.name' "$engine") == "$card" ]] || continue
            engine=${engine%/engine.json} rc=0
            _engine_store_copy "$engine" "$to/trt/${engine##*/}" || rc=$?
            case $rc in 0) engines=$((engines + 1)) ;; 1) ;; *) return 1 ;; esac
        done
    done
    echo "engine_store: $pairs models and $engines engines for $card copied to $models"
}

# engine_store_save STORE MODELS AFTER: the engines of an install that STORE and the folders beside it do not have, of the
# models both hold, into STORE-installs. AFTER names the
# installer run in the log.
engine_store_save() {
    local store=$1 models=$2 engine model key rc engines=0
    for engine in "$models"/*/1/trt/*/engine.json; do
        [[ -f $engine && -f ${engine%/*}/engine.plan ]] || continue
        engine=${engine%/engine.json}
        model=${engine#"$models"/} model=${model%%/*}
        _engine_store_same "$store/$model/1" "$models/$model/1" || continue
        key=$model/1/trt/${engine##*/} rc=0
        [[ -z $(compgen -G "$store/$key") && -z $(compgen -G "$store-*/$key") ]] || continue
        _engine_store_copy "$engine" "$store-installs/$key" || rc=$?
        case $rc in 0) engines=$((engines + 1)) ;; 1) ;; *) return 1 ;; esac
    done
    echo "engine_store: $engines new engines of $3 saved in $store-installs"
}

# vlm_store_seed STORE CACHE ID IMAGE: the files of the catalog's VLM ID from the model store STORE, into the model cache
# CACHE of an install that mounts no store, so a `vlm use` of the round waits for no download. As root, in a container
# of IMAGE: the VLM's own container made the folder. What the install has already stays. The copy takes its name only
# when it is whole: a part of one would be taken for a finished download.
vlm_store_seed() {
    local store=$1 cache=$2 id=$3 image=$4 name revision
    IFS=$'\t' read -r name revision < <(awk -F'\t' -v OFS='\t' -v id="$id" \
        'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "revision") r = i} $1 == id {print $2, $r}' examples/vlm/catalog.tsv)
    [[ -n $name ]] || {
        echo "vlm_store: examples/vlm/catalog.tsv has no VLM $id" >&2
        return 1
    }
    name=models--${name//\//--}
    if [[ ! -d $store/vllm/hub/$name/snapshots/$revision ]]; then
        echo "vlm_store: no $name of revision $revision in $store; the install downloads it"
    elif [[ -d $cache/vllm/hub/$name ]]; then
        echo "vlm_store: the install has $name"
    else
        mkdir -p "$cache/vllm" || return 1
        docker run --rm --init --network none --user 0 -v "$store/vllm/hub:/src:ro" -v "$cache/vllm:/dst" --entrypoint sh "$image" \
            -c 'rm -rf /dst/.seed && mkdir -p /dst/hub /dst/.seed && cp -a --no-preserve=ownership "/src/$1" /dst/.seed/ && mv -T "/dst/.seed/$1" "/dst/hub/$1" && rmdir /dst/.seed' \
            sh "$name" || return 1
        echo "vlm_store: $name copied from the store"
    fi
}
