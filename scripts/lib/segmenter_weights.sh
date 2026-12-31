#!/bin/bash
# =============================================================================
# segmenter_weights.sh - the SAM 3 files the segmenter tier needs, fetched against pinned hashes
# =============================================================================
# The segmenter (op-segmenter, sam3rs) loads three files from SEGMENTER_MODEL_DIR: the official
# model.safetensors and the tokenizer's vocab.json and merges.txt, at one revision of Meta's gated
# facebook/sam3 repository. The installer fetches them to ${OP_MODEL_CACHE_DIR}/sam3 on the host with
# the person's HuggingFace token (the token never enters a container: compose mounts the folder
# read-only), checks every file against the sha256 and size pinned here, and records the licence it
# showed. A file that differs is never kept.
#
# The pins: model.safetensors is the LFS object of the official repository at SAM3_REVISION (the
# ungated mirror avencera/sam3-safetensors has the same git object id, so the same bytes); vocab.json
# and merges.txt were hashed from that mirror and their git object ids equal the official tree's.
# The S0 spike (docs/design/v080_rust/01_lane_cards.md) recomputes all three with the token.
#
# Sourced by setup-openprocessor.sh; log_* come from the caller. Never calls docker.

[[ -n "${_SEGMENTER_WEIGHTS_SH_LOADED:-}" ]] && return 0
_SEGMENTER_WEIGHTS_SH_LOADED=1

SAM3_REPO="facebook/sam3"
SAM3_REVISION="3c879f39826c281e95690f02c7821c4de09afae7"
# name|sha256|bytes
SAM3_FILES=(
    "model.safetensors|6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a|3439938512"
    "vocab.json|5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363|862328"
    "merges.txt|9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a|524619"
)
SAM3_LICENCE_URL="https://huggingface.co/${SAM3_REPO}/blob/${SAM3_REVISION}/LICENSE"

# sam3_file_ok DIR NAME SHA BYTES: the file is there, has the pinned size and the pinned sha256.
sam3_file_ok() {
    local f="$1/$2" sum
    [[ -f "$f" && "$(stat -c %s "$f")" == "$4" ]] || return 1
    sum="$(sha256sum "$f" | cut -d' ' -f1)" || return 1
    [[ "$sum" == "$3" ]]
}

# segmenter_weights_ok DIR: every pinned file is there and matches.
segmenter_weights_ok() {
    local entry name sha bytes
    for entry in "${SAM3_FILES[@]}"; do
        IFS='|' read -r name sha bytes <<< "$entry"
        sam3_file_ok "$1" "$name" "$sha" "$bytes" || return 1
    done
}

# segmenter_weights_in_store DIR: the same check for a read-only model store, naming each file it lacks. Nothing
# is fetched or written there.
segmenter_weights_in_store() {
    local entry name sha bytes rc=0
    for entry in "${SAM3_FILES[@]}"; do
        IFS='|' read -r name sha bytes <<< "$entry"
        sam3_file_ok "$1" "$name" "$sha" "$bytes" || {
            log_error "segmenter weights: ${1}/${name} is not there or is not the pinned file (sha256 ${sha}, ${bytes} bytes): the model store is read-only, put the pinned file there"
            rc=1
        }
    done
    return "$rc"
}

# sam3_licence_notice: what the person is shown before the files are fetched.
sam3_licence_notice() {
    cat << EOF
SAM 3 (Meta) is used under the SAM License: redistribution carries the license, results that use it
acknowledge SAM, reverse engineering and uses its trade restrictions forbid are not allowed, and Meta may
change the terms. This also covers what the apps that call your engine do with it.
Text: ${SAM3_LICENCE_URL}
The weights are fetched from ${SAM3_REPO} at ${SAM3_REVISION} with your HuggingFace token, which stays
on this machine (the segmenter container never sees it).
EOF
}

# _sam3_fetch_one SOURCE DIR NAME SHA BYTES TOKEN_HEADER_FILE
# SOURCE is a folder (a mirror kept on disk) or an https base URL (the official resolve/<revision> path
# is built from the repository when SOURCE is empty). The file is written as NAME.part, checked, then renamed.
_sam3_fetch_one() {
    local source="$1" dir="$2" name="$3" sha="$4" bytes="$5" hdr="$6" part
    part="${dir}/${name}.part"
    if [[ -z "$source" ]]; then
        curl --proto '=https' --tlsv1.2 -fL --retry 3 --max-time 7200 -H "@${hdr}" -C - -o "$part" \
            "https://huggingface.co/${SAM3_REPO}/resolve/${SAM3_REVISION}/${name}" || return 1
    elif [[ "$source" == https://* ]]; then
        curl --proto '=https' --tlsv1.2 -fL --retry 3 --max-time 7200 -C - -o "$part" \
            "${source%/}/${name}" || return 1
    elif [[ -f "${source}/${name}" ]]; then
        cp -- "${source}/${name}" "$part" || return 1
    else
        log_error "segmenter weights: ${source}/${name} does not exist"
        return 1
    fi
    if ! sam3_file_ok "$dir" "${name}.part" "$sha" "$bytes"; then
        rm -f "$part"
        log_error "segmenter weights: ${name} is not the pinned file (sha256 ${sha}, ${bytes} bytes); it was not kept"
        return 1
    fi
    mv -f "$part" "${dir}/${name}"
}

# fetch_segmenter_weights DIR [SOURCE] [TOKEN_VAR]
# Fetches what is missing or wrong into DIR (mode 755, files 644: the container reads them as another user).
# TOKEN_VAR names the variable that holds the HuggingFace token (never echoed, never in argv: it goes to
# curl through a mode-600 header file). Returns 0 when every file is in place and checked.
fetch_segmenter_weights() {
    local dir="$1" source="${2:-${OP_SEGMENTER_WEIGHTS_SOURCE:-}}" token_var="${3:-}" entry name sha bytes hdr=""
    mkdir -p "$dir" && chmod 755 "$dir" || return 1
    if segmenter_weights_ok "$dir"; then
        log_info "segmenter weights: already in ${dir} and checked"
        return 0
    fi
    if [[ -z "$source" ]]; then
        [[ -n "$token_var" && -n "${!token_var:-}" ]] || {
            log_error "segmenter weights: SAM 3 is gated; a HuggingFace token is needed (HF_TOKEN_FILE) or OP_SEGMENTER_WEIGHTS_SOURCE names a folder or https mirror that holds the files"
            return 1
        }
        hdr="$(
            umask 077
            mktemp
        )"
        (
            umask 077
            printf 'Authorization: Bearer %s\n' "${!token_var}" > "$hdr"
        )
    fi
    for entry in "${SAM3_FILES[@]}"; do
        IFS='|' read -r name sha bytes <<< "$entry"
        if sam3_file_ok "$dir" "$name" "$sha" "$bytes"; then
            continue
        fi
        log_info "segmenter weights: fetching ${name} ($((bytes / 1048576)) MiB)"
        if ! _sam3_fetch_one "$source" "$dir" "$name" "$sha" "$bytes" "$hdr"; then
            [[ -z "$hdr" ]] || rm -f "$hdr"
            return 1
        fi
        chmod 644 "${dir}/${name}"
    done
    [[ -z "$hdr" ]] || rm -f "$hdr"
    return 0
}

# record_segmenter_licence INSTALL_DIR: what was shown and when, so a later audit can see it.
record_segmenter_licence() {
    local file="${1}/.install/sam3_licence_shown" entry name sha bytes
    mkdir -p "${1}/.install"
    {
        date -u +%Y-%m-%dT%H:%M:%SZ
        echo "repository ${SAM3_REPO} revision ${SAM3_REVISION}"
        echo "license ${SAM3_LICENCE_URL}"
        for entry in "${SAM3_FILES[@]}"; do
            IFS='|' read -r name sha bytes <<< "$entry"
            echo "${name} sha256 ${sha} bytes ${bytes}"
        done
    } > "$file"
    chmod 600 "$file"
}
