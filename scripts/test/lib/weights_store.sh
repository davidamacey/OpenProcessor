# shellcheck shell=bash
# The converted model files of a fresh install (models/<name>/<version>/model.json + model.safetensors), kept between
# rounds: converting the publishers' checkpoints is most of the time of a first install and gives the same files while
# the converter is the same. A store is <store>/<key>/, one at a time, saved after an install that converted them itself.
# The key covers the converter (weights_key), so a changed pin, converter or toolchain converts again. The installer
# still decides: export/install_weights.py keeps a pair only when its manifest names the pinned source and the file's
# hash is right, and converts any other.
#
# Sourced inside a step's shell (round_install.sh); defines functions only.

# What the conversion reads: the exporters with their pins, what they import of src/, and the image they run in.
# tests/scripts/test_round_weights.py checks the imports against this list.
WEIGHTS_SOURCES=(
    export src/domain/__init__.py src/domain/model_families.py src/utils/__init__.py src/utils/http_download.py
    Dockerfile requirements/requirements.txt requirements/requirements-ml.txt requirements/requirements-export.txt
)

# weights_key ROOT: the key of the converter in the commit of the checkout ROOT, printed.
weights_key() {
    local ids
    ids=$(git -C "$1" rev-parse "${WEIGHTS_SOURCES[@]/#/HEAD:}") || return 1
    printf '%s\n' "$ids" | sha256sum | cut -d' ' -f1
}

# weights_seed STORE KEY MODELS: the pairs of KEY into the model repository of an install that has none yet.
weights_seed() {
    [[ -f $1/$2/complete ]] || {
        echo "weights_store: no model files of key $2; the install converts them"
        return 0
    }
    [[ ! -e $3 ]] || {
        echo "weights_store: $3 exists already; left as it is"
        return 0
    }
    mkdir -p "$3" && cp -a --reflink=auto "$1/$2/models/." "$3/" && echo "weights_store: seeded $3 from key $2"
}

# weights_save STORE KEY MODELS: the pairs of an install, replacing the store's other keys; nothing when KEY is there.
weights_save() {
    local store=$1 key=$2 models=$3 new="$1/.new" pair old
    [[ ! -f $store/$key/complete ]] || return 0
    rm -rf -- "$new"
    mkdir -p "$new/models" || return 1
    for pair in "$models"/*/*/model.safetensors; do
        pair=${pair%/*}
        [[ -f $pair/model.safetensors && -f $pair/model.json ]] || continue
        mkdir -p "$new/models/${pair#"$models"/}" \
            && cp -a --reflink=auto "$pair/model.json" "$pair/model.safetensors" "$new/models/${pair#"$models"/}/" || return 1
        : > "$new/complete"
    done
    [[ -f $new/complete ]] || {
        echo "weights_store: $models holds no converted model" >&2
        return 1
    }
    rm -rf -- "${store:?}/$key"
    mv "$new" "$store/$key" || return 1
    # only folders this file made: a 64-hex name with its marker
    for old in "$store"/*/complete; do
        old=${old%/complete}
        [[ ${old##*/} =~ ^[0-9a-f]{64}$ && ${old##*/} != "$key" ]] && rm -rf -- "$old"
    done
    echo "weights_store: saved $key"
}
