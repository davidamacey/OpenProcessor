#!/bin/bash
# =============================================================================
# transcribe.sh - connect OpenTranscribe: the address check and the token file
# =============================================================================
# Shared by the installer (--transcribe-url, --transcribe-token-file) and `openprocessor transcribe`
# (docs/CURATION.md, "Transcripts from OpenTranscribe"). Needs log_error from colors.sh. The token is
# never read into a variable, echoed or logged: it is only ever copied file to file.

# Where the containers read the token (docker-compose.yml mounts secrets/transcribe here, read-only).
# shellcheck disable=SC2034  # read by the installer and cli_transcribe.sh, which source this file
TRANSCRIBE_TOKEN_FILE_IN_CONTAINER=/run/secrets/op_transcribe/token

# transcribe_normalize_url URL -> the server address without a trailing slash, or return 1 (message on stderr).
# The server's own address only: http(s), a host with an optional port, no user name, no path (OpenProcessor adds
# /api itself), no query.
transcribe_normalize_url() {
    local url="${1%/}"
    if [[ ! "$url" =~ ^https?://[A-Za-z0-9._-]+(:[0-9]{1,5})?$ && ! "$url" =~ ^https?://\[[0-9A-Fa-f:.]+\](:[0-9]{1,5})?$ ]]; then
        log_error "the OpenTranscribe address must be the server's own address, such as http://ot.example.test:5174 (http or https, a host, an optional port; no /api, no path, no user name)"
        return 1
    fi
    echo "$url"
}

# transcribe_store_token SRC ROOT -> ROOT/secrets/transcribe/token, mode 600 in a mode 700 folder; return 1 when
# SRC is not a readable, non-empty file. Nothing is printed.
transcribe_store_token() {
    local src="$1" root="$2" dir tmp
    dir="${root}/secrets/transcribe"
    if [[ ! -f "$src" || ! -r "$src" || ! -s "$src" ]]; then
        log_error "the OpenTranscribe token file must be a readable file that is not empty: ${src}"
        return 1
    fi
    (
        umask 077
        mkdir -p "$dir"
    ) || return 1
    chmod 700 "${root}/secrets" "$dir" || return 1
    tmp="$(
        umask 077
        mktemp "${dir}/.token.XXXXXX"
    )" || return 1
    if ! cp -- "$src" "$tmp" || ! chmod 600 "$tmp" || ! mv -f -- "$tmp" "${dir}/token"; then
        rm -f -- "$tmp"
        log_error "could not store the OpenTranscribe token in ${dir}"
        return 1
    fi
}
