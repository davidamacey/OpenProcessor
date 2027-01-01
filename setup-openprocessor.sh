#!/bin/bash
# =============================================================================
# setup-openprocessor.sh - one-line OpenProcessor installer
# =============================================================================
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/${OP_GH_REPO}/main/setup-openprocessor.sh | bash
#   curl -fsSL .../setup-openprocessor.sh | bash -s -- --tiers core,curation --unattended
#
# Installs a pinned OpenProcessor release into ./openprocessor/ with no git
# clone, no local image build and no host Python. Design:
# the installer design
#
# The whole script is one function (__op_define) that only defines things,
# followed by a single line that calls it and then main. A truncated
# `curl | bash` download is a syntax error before anything runs (plan 3.3).
#
# When read from a pipe, this copy does one job: resolve the release,
# download that release's setup-openprocessor.sh plus SHA256SUMS, verify
# the checksum and exec the verified copy with the same arguments.
#
# Env vars (all optional; a flag wins over its env var):
#   OP_GH_REPO             GitHub org/repo to install from (default davidamacey/OpenProcessor)
#   OP_GH_DEFAULT_REF      default branch for --branch (default main)
#   OP_IMAGE_NAMESPACE     Docker Hub namespace (default davidamacey)
#   OP_DOCS_URL            docs-site URL printed in the summary (default: the published site)
#   OP_ARTIFACT_BASE_URL   release-asset base (https only; <base>/<ref>/<asset>)
#   OP_RAW_BASE_URL        raw-file base (https only; <base>/<ref>/<path>)
#   OP_INSTALL_DIR / --dir           install directory (default ./openprocessor, or . when run inside an install dir)
#   OP_PROJECT / --project           compose project name + container prefix
#   OP_VERSION / --version           pinned release tag (vX.Y.Z)
#   OP_BRANCH / --branch             testing install from a branch head
#   OP_RELEASE_DIR / --release-dir   read the release assets from a local
#                                    directory (scripts/release/build_deploy_bundle.sh
#                                    output) instead of GitHub; still verified
#   OP_IMAGE_TAG / --image-tag       run images by tag instead of images.lock
#                                    digests (local-only test builds);
#                                    OP_IMAGE_REPO picks the repo prefix
#   OP_TIERS / --tiers               comma list of tiers, or --all
#   OP_ACCEPT_DEEPSTREAM_LICENCE=1 / --accept-deepstream-licence   your acceptance of NVIDIA's DeepStream
#                                    licence for the video tier: the engine image is built on this machine
#                                    from NVIDIA's image; unattended runs leave the tier off without it
#   OP_GPU_PLAN / --gpu-plan         engine=1,segmenter=0,vlm=2,trainer=0,video=0 (engine=0+2: PE encoder on both)
#   --executor                       auto|rust|tensorrt: the executor of the models' networks (OP_FRAME_ENGINE_EXECUTOR);
#                                    rust skips the TensorRT engine build
#   GPU_PROFILE / --profile          minimal|small|standard|library|full (library: chosen by the installer for an
#                                    install without the curation tier)
#   OP_FOOTPRINT / --footprint       auto|tiny|small|standard: how much of the host the install may use
#                                    (default auto on a fresh install: the largest the RAM and the free VRAM
#                                    of the engine's card hold; a re-run keeps the installed one)
#   OP_LAYOUT / --layout             auto|home|scale: how the app's processes are packaged. home is one combined
#                                    api container (8 containers in all), scale one container per queue; auto,
#                                    the default on a fresh install, is home; a re-run keeps the installed one
#   OP_VLM_URL / --vlm-remote, OP_VLM_MODEL / --vlm-model,
#   OP_VLM_KEY_FILE / --vlm-key-file remote OpenAI-compatible VLM
#   OP_VLM_CATALOG_ID / --vlm-model-id   explicit local VLM catalog entry
#   --transcribe-url URL / --transcribe-token-file PATH   connect your OpenTranscribe server: the address goes
#                                    to .env (OP_TRANSCRIBE_URL), the token file is copied to secrets/transcribe/token
#   OP_BIND_ADDRESS / --bind         publish address (default 127.0.0.1)
#   OP_PORT_BASE / --port-base       shift the whole 46xx block to N..N+14 (Cropwright, 5184, to N+584)
#   OP_DATA_DIR / --data-dir DIR     keep the database, queue and upload-store data under DIR (absolute;
#                                    an SSD); created if missing, the store owned by uid 1000
#   OP_BACKUP_DIR / --backup-dir DIR keep the library backup (the default backup place) under DIR (absolute;
#                                    another disk than the database); created if missing; written to .env so
#                                    every later `./openprocessor backup ...` mounts the same folder
#   OP_SOURCE_ROOT_HOST / --source-root DIR   the host folder the API and workers read photos from
#                                    (absolute; mounted read-only at /data/source)
#   OP_SOURCE_EXTRA_ROOTS / --extra-source-root ALIAS=DIR   more photo folders, alias=/host/folder (the flag
#                                    repeats; the variable is a comma list): each is mounted read-only into
#                                    every service that reads sources (docker-compose.source-roots.yml)
#   OP_MODEL_CACHE_DIR / --model-cache DIR   the one host folder for the downloaded model files: the
#                                    Hugging Face hub cache, the vLLM cache and the source weights
#                                    (absolute or relative to the install dir; default ./cache, so
#                                    ./cache/pytorch_models; an upgrade moves 0.7.0's ./pytorch_models
#                                    there once). Installs that name the same folder share one
#                                    copy; the TensorRT engines (./models) and ./data stay per install.
#   OP_MODEL_STORE_DIR / --model-store DIR   a host folder that already holds the downloaded model files
#                                    (pytorch_models/, huggingface/, vllm/, sam3/), read and never written:
#                                    mounted read-only, outside the install dir and the model cache; a file
#                                    it lacks is a refusal, not a download. What an install builds, and the
#                                    weights uploaded to it, stay in the model cache. Unset by default.
#   --offline-models                 set HF_HUB_OFFLINE=1 for the stack: no model call reaches the hub
#                                    (every pinned revision must already be in the cache)
#   --storage local|bucket|local-s3  where the product keeps its own files (default local folders);
#                                    bucket takes --storage-url s3://NAME, optional --storage-endpoint URL
#                                    and --storage-access-key-id-file / --storage-secret-key-file (both or
#                                    neither); local-s3 adds the local S3 server (compose profile s3local)
#   --upload-direct | --no-upload-direct   OP_UPLOAD_DIRECT: the browser and the upload tool send photos
#                                    straight to the bucket (needs --storage bucket or local-s3);
#                                    --s3-public-endpoint URL is the S3 address the browser reaches
#   OP_WITH_MONITORING / --with-monitoring, OP_SAMPLE_DATA / --sample-data
#   OP_UNATTENDED / --unattended     no prompts (auto when /dev/tty is unusable)
#   OP_DRY_RUN / --dry-run           print every mutating command, run none
#   OP_FORCE_CPU / --cpu             no GPU: explains why and exits 4 (there is no CPU inference path)
#   OP_ALLOW_PUBLIC_BIND=1           unattended consent for a non-loopback --bind
#   OP_ALLOW_HTTP_STORAGE=1          unattended consent for a plain http:// --storage-endpoint
#   OP_ALLOW_EXTERNAL_VLM=1          unattended consent for a non-private --vlm-remote
#   --yes                            consent to a destructive step (uninstall, rollback,
#                                    upgrade) without a prompt; --unattended implies it.
#                                    A missing terminal alone is never consent.
#   --force-existing-dir             install into a non-empty dir this installer did not
#                                    create (its files are backed up first)
#   OP_ACCEPT_LOST_FILES=<project> / --accept-lost-files   go on with a new .env or calendar key although the old
#                                    one is missing beside existing data (scripts/lib/lost_files.sh);
#                                    --yes and --unattended do not imply it
#   OP_CONFIRM_PURGE=<project>       unattended consent for --purge-volumes/--purge-data
#   OP_CONFIRM_PURGE_SECRETS=<project>  unattended consent to also delete secrets/
#   HF_TOKEN_FILE / HF_TOKEN         HuggingFace token for gated tiers (segmenter)
#   OP_HEALTH_TIMEOUT                cap (seconds) on every health wait
#   OP_READY_TIMEOUT                 seconds to wait for the models to load and the API to be
#                                    ready (default 3600; OP_HEALTH_TIMEOUT still caps it)
#
# Exit codes:
#   0 ok | 1 failure | 2 usage | 3 project or container-name collision
#   4 no usable GPU / GPU plan refused | 5 Docker unreachable
#   6 HuggingFace token missing or rejected for a gated tier
#   7 artifact, checksum or image-digest verification failed
#   8 health check or model setup failed
#   9 consent not given, or data exist but a file that belongs to them is missing
# =============================================================================

__op_define() {

    OP_GH_REPO="${OP_GH_REPO:-davidamacey/OpenProcessor}"
    OP_GH_DEFAULT_REF="${OP_GH_DEFAULT_REF:-main}"
    OP_IMAGE_NAMESPACE="${OP_IMAGE_NAMESPACE:-davidamacey}"
    OP_DOCS_URL="${OP_DOCS_URL:-https://davidamacey.github.io/OpenProcessor/}"

    SCRIPT_VERSION="0.8.0"

    EXIT_USAGE=2
    EXIT_COLLISION=3
    EXIT_GPU=4
    EXIT_DOCKER=5
    EXIT_TOKEN=6
    EXIT_VERIFY=7
    EXIT_HEALTH=8
    EXIT_CONSENT=9

    TIER_LIST=(core curation segmenter vlm trainer cropwright render video)
    RETIRED_CONTROL_PLANE_ONLY="--control-plane-only (and OP_CONTROL_PLANE_ONLY) no longer exists in 0.7.0: every service needs its dependencies and the API refuses to start without the engine. Install on a machine with an NVIDIA GPU and the NVIDIA container runtime (there is no CPU inference path); an install made with the flag cannot be upgraded, so reinstall on a GPU host or stay on 0.6.0."

    # --- Logging (self-contained: nothing is sourced before the release is verified) ---
    log_info() { echo "[INFO] $*"; }
    log_warn() { echo "[WARN] $*" >&2; }
    log_error() { echo "[ERROR] $*" >&2; }
    log_success() { echo "[OK] $*"; }
    log_step() {
        _op_step_close
        echo ""
        echo "=== $* ==="
        _OP_STEP="$*"
        _OP_STEP_RESULT=ok
        op_now_us _OP_STEP_T0
        # A dry run of adopt, rollback or uninstall works on the real folder, and writes nothing there.
        if [[ -z "$_OP_TIMINGS_FILE" && -d "${OP_DIR:-}/.install" ]] \
            && [[ "${OP_DRY_RUN:-0}" != 1 || "$OP_DIR" != "${OP_REAL_DIR:-}" ]]; then
            local stamp
            TZ=UTC0 printf -v stamp '%(%Y%m%dT%H%M%S)T' "$((_OP_STEP_T0 / 1000000))"
            _OP_TIMINGS_FILE="${OP_DIR}/.install/timings-${stamp}.${_OP_STEP_T0: -6}Z.tsv"
        fi
    }

    # --- Step timings: one row (step, start_utc, seconds, result) per `=== step ===`, and one per model step
    # and engine (scripts/lib/model_setup.sh), appended to .install/timings-<start>.tsv. Builtins only.
    _OP_STEP="" _OP_STEP_T0="" _OP_STEP_RESULT=ok _OP_TIMINGS_FILE=""

    # op_now_us VAR -- the time now in microseconds (EPOCHREALTIME's decimal mark follows the locale)
    op_now_us() {
        local t="${EPOCHREALTIME:-$(date +%s).000000}" # bash before 5: whole seconds
        printf -v "$1" '%s' "${t//[!0-9]/}"
    }

    # op_timing_row NAME START_US RESULT
    op_timing_row() {
        [[ -n "$_OP_TIMINGS_FILE" ]] || return 0
        local now took start
        op_now_us now
        took=$((now - $2))
        TZ=UTC0 printf -v start '%(%Y-%m-%dT%H:%M:%SZ)T' "$(($2 / 1000000))"
        (
            umask 077
            printf '%s\t%s\t%d.%d\t%s\n' "$1" "$start" "$((took / 1000000))" "$((took % 1000000 / 100000))" "$3" \
                >> "$_OP_TIMINGS_FILE"
        )
    }

    _op_step_close() {
        [[ -n "$_OP_STEP" ]] || return 0
        op_timing_row "$_OP_STEP" "$_OP_STEP_T0" "$_OP_STEP_RESULT"
        _OP_STEP=""
    }

    # The table of this run's timings, slowest first.
    _op_print_timings() {
        _op_step_close
        [[ -s "$_OP_TIMINGS_FILE" ]] || return 0
        local name start secs result
        echo ""
        echo "  Step timings, slowest first (${OP_REAL_DIR}/.install/${_OP_TIMINGS_FILE##*/}):"
        while IFS=$'\t' read -r name start secs result; do
            printf '  %9ss  %s  %s\n' "$secs" "$result" "$name"
        done < <(LC_ALL=C sort -t $'\t' -k3,3nr "$_OP_TIMINGS_FILE")
    }

    die() {
        log_error "$1"
        exit "${2:-1}"
    }

    _truthy() {
        case "${1,,}" in
            1 | true | yes | y | on) return 0 ;;
            *) return 1 ;;
        esac
    }

    # Same masking rules as scripts/lib/model_setup.sh (plan section 7).
    _op_redact() {
        sed -u -E \
            -e 's/hf_[A-Za-z0-9]{10,}/hf_***REDACTED***/g' \
            -e 's/(Bearer)[[:space:]]+[^[:space:]"]+/\1 ***REDACTED***/g' \
            -e 's/(^|[^A-Za-z0-9_])([A-Z0-9_]*(_API_KEY|_TOKEN|_SECRET|_PASSWORD))=[^[:space:]]*/\1\2=***REDACTED***/g'
    }

    # The console shows the owner's one-time setup link once; the persistent install log never holds its token.
    _op_redact_setup_link() {
        sed -u -E 's#(/setup/)[A-Za-z0-9._~-]+#\1***REDACTED***#g'
    }

    # --- 5.1 Compose invocation rule: every compose call goes through dc(). ---
    # _dc_is_readonly ARGS... -> 0 if the compose subcommand never changes state
    _dc_is_readonly() {
        while (($# > 0)); do
            case "$1" in
                --profile) shift 2 ;;
                -*) shift ;;
                config | ps | version | images | ls | logs | port | top) return 0 ;;
                *) return 1 ;;
            esac
        done
        return 1
    }

    # Shell-level COMPOSE_* variables would silently override the install's
    # .env (project name drives container_name; profiles pick services), so
    # dc() clears them (and the Cropwright overrides) and pins COMPOSE_PROJECT_NAME.
    dc() {
        local project="${OP_PROJECT:?OP_PROJECT not set}" dir="${OP_DIR:?OP_DIR not set}"
        declare -F compose_file_args > /dev/null || die "internal error: dc() called before load_compose_files_lib"
        # The same file list the CLI uses (scripts/lib/compose_files.sh), read from the install's own
        # files and .env: a postgres started for a dump must sit on the install's data, not a new volume.
        # The installed manifest says where this install's overlays are: a release from before the overlays moved
        # to deploy/compose keeps them beside the base file. The upgrade's dump and its undo run this release's
        # list on that install, and an undone upgrade still has the new release's deploy/compose files beside
        # the old base file, so the folder cannot be told from what exists.
        local overlay_dir=
        grep -q '^deploy/compose/' "${dir}/release-manifest.txt" 2> /dev/null && overlay_dir=deploy/compose
        COMPOSE_OVERLAY_DIR="$overlay_dir" compose_file_args "$dir"
        # The installer's computed values first, .env second: the later file wins, so a person's value does.
        local -a cmd=(docker compose -p "$project")
        [[ ! -f "${dir}/.install/managed.env" ]] || cmd+=(--env-file "${dir}/.install/managed.env")
        cmd+=(--env-file "${dir}/.env" --project-directory "$dir" "${COMPOSE_FILE_ARGS[@]}")
        cmd+=("$@")
        if [[ "${OP_DRY_RUN:-0}" == "1" ]] && ! _dc_is_readonly "$@"; then
            echo "DRY: ${cmd[*]//"$dir"/"${OP_REAL_DIR:-$dir}"}"
            return 0
        fi
        compose_args_run_up "$@" && compose_remove_leftovers "$project"
        # -u OP_SECRETS_DIR: the install's secrets are its own ./secrets; compose reads the shell before any env file
        env -u COMPOSE_PROFILES -u COMPOSE_FILE -u COMPOSE_ENV_FILES -u OP_CROPWRIGHT_BIND_ADDRESS \
            -u OP_CROPWRIGHT_IMAGE -u OP_CROPWRIGHT_PORT -u OP_SECRETS_DIR COMPOSE_PROJECT_NAME="$project" "${cmd[@]}"
    }

    # load_compose_files_lib DIR -- source DIR/scripts/lib/compose_files.sh, the one compose file list
    # (shared with the CLI). Before an upgrade's backup DIR is the verified staging dir of the new
    # release: the install being backed up may be older than the library.
    load_compose_files_lib() {
        local dir="$1"
        [[ -f "${dir}/scripts/lib/compose_files.sh" ]] || die "${dir}/scripts/lib/compose_files.sh is missing: this install is older than the shared compose file list; re-run setup-openprocessor.sh to upgrade it first" "$EXIT_VERIFY"
        # shellcheck source=scripts/lib/compose_files.sh
        source "${dir}/scripts/lib/compose_files.sh"
    }

    # docker_mut ARGS... -- a state-changing plain docker call (pull/run/rmi)
    docker_mut() {
        if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
            local line="docker $*"
            if [[ -n "${OP_DIR:-}" && -n "${OP_REAL_DIR:-}" ]]; then
                line="${line//"$OP_DIR"/"$OP_REAL_DIR"}"
            fi
            echo "DRY: ${line}"
            return 0
        fi
        docker "$@"
    }

    # --- Prompts: always /dev/tty, because under `curl | bash` stdin is the script. ---
    tty_usable() {
        { : < /dev/tty; } 2> /dev/null
    }

    # prompt_line VARNAME TEXT HINT
    # Unattended or no tty: fails with HINT (the flag/env that answers it).
    prompt_line() {
        local __var="$1" text="$2" hint="$3" __reply=""
        if [[ "$OP_UNATTENDED" == "1" ]] || ! tty_usable; then
            die "a prompt needs an answer but there is no terminal (unattended): ${hint}" "$EXIT_CONSENT"
        fi
        printf '%s' "$text" > /dev/tty
        IFS= read -r __reply < /dev/tty || __reply=""
        printf -v "$__var" '%s' "$__reply"
    }

    # prompt_secret VARNAME TEXT HINT -- no echo, never logged
    prompt_secret() {
        local __var="$1" text="$2" hint="$3" __reply=""
        if [[ "$OP_UNATTENDED" == "1" ]] || ! tty_usable; then
            die "a secret prompt needs an answer but there is no terminal: ${hint}" "$EXIT_TOKEN"
        fi
        printf '%s' "$text" > /dev/tty
        IFS= read -rs __reply < /dev/tty || __reply=""
        printf '\n' > /dev/tty
        printf -v "$__var" '%s' "$__reply"
    }

    confirm_yes() {
        local reply=""
        prompt_line reply "$1 [Y/n]: " "$2"
        [[ -z "$reply" || "${reply,,}" == y || "${reply,,}" == yes ]]
    }

    # --- Validation ---
    validate_project_name() {
        [[ "$1" =~ ^[a-z0-9][a-z0-9_-]{0,62}$ ]]
    }

    validate_version() {
        [[ "$1" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]]
    }

    validate_branch_name() {
        [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$ && "$1" != *..* ]]
    }

    validate_https_base() {
        [[ "$1" =~ ^https://[A-Za-z0-9.-]+(:[0-9]+)?(/[A-Za-z0-9._~/-]*)?$ ]]
    }

    is_ipv4() {
        local ip="$1" o
        [[ "$ip" =~ ^(0|[1-9][0-9]{0,2})(\.(0|[1-9][0-9]{0,2})){3}$ ]] || return 1
        local IFS=.
        for o in $ip; do
            ((10#$o <= 255)) || return 1
        done
        return 0
    }

    # normalize_bind ADDR -> prints a Docker-usable host IP, or fails
    normalize_bind() {
        local addr="$1"
        case "$addr" in
            localhost)
                echo "127.0.0.1"; return 0
                ;;
            ::1 | '[::1]' | :: | '[::]')
                log_error "IPv6 bind addresses are not supported; use 127.0.0.1 or an IPv4 address"
                return 1
                ;;
        esac
        if is_ipv4 "$addr"; then
            echo "$addr"
            return 0
        fi
        log_error "--bind must be an IPv4 address (got '${addr}')"
        return 1
    }

    is_loopback_ipv4() {
        is_ipv4 "$1" && [[ "$1" == 127.* ]]
    }

    # --- Downloads: https only, no protocol downgrade on redirect ---
    _dl() {
        local url="$1" out="$2"
        # a download over the loaded checksum list makes the loaded table stale: verification refuses until reloaded
        [[ "$out" != "$_OP_SUMS_FILE" ]] || _sums_drop
        # file:// only ever comes from --release-dir (never from a user URL).
        if [[ "$url" == file://* ]]; then
            [[ -n "${OP_RELEASE_DIR:-}" && "${url#file://}" == "${OP_RELEASE_DIR}"/* && -f "${url#file://}" ]] || return 1
            cp -- "${url#file://}" "$out"
            return
        fi
        curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL \
            --retry 2 --connect-timeout 20 -o "$out" "$url"
    }

    # _sha256 FILE -> the sha256 of FILE (one sha256sum; the hash is cut out by expansion, not by `cut`)
    _sha256() {
        local out
        out="$(sha256sum -- "$1")" || return
        printf '%s\n' "${out%% *}"
    }

    # _sums_load SUMS_FILE -- read the checksum list once into _OP_SUMS (key "n:NAME" -> sha256; the prefix keeps a
    # name such as "@" from meaning anything to the array). Same rule as the awk it replaced: the name is the
    # second blank-separated field, a leading "*" (binary mode) is optional, the first line for a name wins.
    declare -gA _OP_SUMS=()
    _OP_SUMS_FILE=""
    _sums_load() {
        local hash name _rest key
        _OP_SUMS=()
        _OP_SUMS_FILE="$1"
        while read -r hash name _rest || [[ -n "$hash" ]]; do
            [[ -n "$name" ]] || continue
            for key in "$name" "${name#\*}"; do
                [[ -n "${_OP_SUMS["n:${key}"]+set}" ]] || _OP_SUMS["n:${key}"]="$hash"
            done
        done < "$1"
    }

    # _sums_drop -- forget the loaded list (the file is gone or about to be replaced)
    _sums_drop() {
        _OP_SUMS=()
        _OP_SUMS_FILE=""
    }

    # verify_against_sums SUMS FILE NAME -> 0 when FILE's sha256 is NAME's entry. SUMS must be the list _sums_load
    # read last: a caller loads it right after each download (_dl drops the table when it writes over the loaded
    # path), and any other path is refused, so a list is never checked against a table read from another one.
    verify_against_sums() {
        local sums="$1" file="$2" name="$3" want got
        if [[ "$_OP_SUMS_FILE" != "$sums" ]]; then
            log_error "the checksum list ${sums} is not loaded"
            return 1
        fi
        want="${_OP_SUMS["n:${name}"]:-}"
        if [[ ! "$want" =~ ^[0-9a-f]{64}$ ]]; then
            log_error "SHA256SUMS has no entry for ${name}"
            return 1
        fi
        got="$(_sha256 "$file")"
        if [[ "$got" != "$want" ]]; then
            log_error "checksum mismatch for ${name}"
            return 1
        fi
        return 0
    }

    # verify_tree_against_sums SUMS DIR -- every file under DIR is NAME-relative in the checksum list and hashes to
    # it, checked with ONE sha256sum run. SUMS must be loaded (see verify_against_sums). On failure VERIFY_BAD_REL is
    # a path relative to DIR (the first bad file in find order, as the per-file loop reported it) and the reason is
    # in the log. A path holding a backslash, a carriage return or a newline is refused: sha256sum escapes such
    # names and the output could no longer be matched to the files by position.
    verify_tree_against_sums() {
        local sums="$1" dir="$2" f out line i want
        local -a files=() lines=()
        VERIFY_BAD_REL=""
        if [[ "$_OP_SUMS_FILE" != "$sums" ]]; then
            log_error "the checksum list ${sums} is not loaded"
            return 1
        fi
        while IFS= read -r -d '' f; do
            if [[ "$f" == *\\* || "$f" == *$'\n'* || "$f" == *$'\r'* ]]; then
                VERIFY_BAD_REL="${f#"$dir"/}"
                log_error "refusing a file whose name holds a backslash, a carriage return or a newline: ${VERIFY_BAD_REL@Q}"
                return 1
            fi
            files+=("$f")
        done < <(find "$dir" -type f -print0)
        ((${#files[@]} > 0)) || return 0
        VERIFY_BAD_REL="${files[0]#"$dir"/}"
        out="$(sha256sum -- "${files[@]}")" || {
            log_error "could not hash the files under ${dir}"; return 1
        }
        mapfile -t lines <<< "$out"
        if ((${#lines[@]} != ${#files[@]})); then
            log_error "sha256sum answered ${#lines[@]} lines for ${#files[@]} files under ${dir}"
            return 1
        fi
        for i in "${!files[@]}"; do
            f="${files[$i]}"
            VERIFY_BAD_REL="${f#"$dir"/}"
            want="${_OP_SUMS["n:${VERIFY_BAD_REL}"]:-}"
            if [[ ! "$want" =~ ^[0-9a-f]{64}$ ]]; then
                log_error "SHA256SUMS has no entry for ${VERIFY_BAD_REL}"
                return 1
            fi
            line="${lines[$i]}"
            if [[ "$line" == \\* ]]; then
                log_error "sha256sum escaped the name of ${VERIFY_BAD_REL}; refusing"
                return 1
            fi
            if [[ "${line%% *}" != "$want" ]]; then
                log_error "checksum mismatch for ${VERIFY_BAD_REL}"
                return 1
            fi
        done
        VERIFY_BAD_REL=""
    }

    _asset_url() {
        if [[ -n "${OP_RELEASE_DIR:-}" ]]; then
            printf 'file://%s/%s' "$OP_RELEASE_DIR" "$2"
            return
        fi
        printf '%s/%s/%s' "${OP_ARTIFACT_BASE_URL:-https://github.com/${OP_GH_REPO}/releases/download}" "$1" "$2"
    }

    _raw_url() {
        if [[ -n "${OP_RELEASE_DIR:-}" ]]; then
            printf 'file://%s/raw/%s' "$OP_RELEASE_DIR" "$2"
            return
        fi
        printf '%s/%s/%s' "${OP_RAW_BASE_URL:-https://raw.githubusercontent.com/${OP_GH_REPO}}" "$1" "$2"
    }

    # --- 3.2 Version pinning ---
    # resolve_branch_sha BRANCH -> the full 40-hex head SHA, or fails
    resolve_branch_sha() {
        local branch="$1" body sha
        body="$(curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --retry 2 \
            "https://api.github.com/repos/${OP_GH_REPO}/commits/${branch}")" || return 1
        sha="$(printf '%s\n' "$body" | sed -n -E 's/^[[:space:]]*"sha":[[:space:]]*"([0-9a-f]{40})".*/\1/p' | head -n1)"
        [[ "$sha" =~ ^[0-9a-f]{40}$ ]] || return 1
        echo "$sha"
    }

    # resolve_install_ref -> sets RESOLVED_REF (git ref for downloads) and
    # RESOLVED_MODE (release|branch). Never floats to a branch silently.
    resolve_install_ref() {
        if [[ -n "${OP_VERSION:-}" ]]; then
            validate_version "$OP_VERSION" || die "--version must look like v1.2.3 (got '${OP_VERSION}')" "$EXIT_USAGE"
            RESOLVED_REF="$OP_VERSION"
            RESOLVED_MODE=release
            return 0
        fi
        if [[ -n "${OP_BRANCH:-}" ]]; then
            validate_branch_name "$OP_BRANCH" || die "invalid --branch '${OP_BRANCH}'" "$EXIT_USAGE"
            local sha
            sha="$(resolve_branch_sha "$OP_BRANCH")" || die "could not resolve the head commit of branch '${OP_BRANCH}'"
            RESOLVED_REF="$sha"
            RESOLVED_MODE=branch
            return 0
        fi
        local attempt=1 body ref=""
        while ((attempt <= 3)); do
            if body="$(curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL \
                "https://api.github.com/repos/${OP_GH_REPO}/releases/latest" 2> /dev/null)"; then
                ref="$(printf '%s\n' "$body" | sed -n -E 's/.*"tag_name":[[:space:]]*"([^"]+)".*/\1/p' | head -n1)"
                [[ -n "$ref" ]] && break
            fi
            sleep $((attempt * 2))
            attempt=$((attempt + 1))
        done
        [[ -n "$ref" ]] || die "could not resolve the latest GitHub Release of ${OP_GH_REPO} (use --version)"
        validate_version "$ref" || die "latest release tag '${ref}' is not a vX.Y.Z version" "$EXIT_VERIFY"
        RESOLVED_REF="$ref"
        RESOLVED_MODE=release
    }

    # --- 3.3 One-liner bootstrap ---
    # needs_bootstrap SELF_PATH -> 0 when this copy was read from a pipe
    needs_bootstrap() {
        local self="$1"
        [[ -z "$self" || "$self" == /dev/fd/* || "$self" == /proc/self/fd/* || "$self" == /dev/stdin ]]
    }

    bootstrap_reexec() {
        resolve_install_ref
        local tmp
        tmp="$(mktemp -d)"
        local script="${tmp}/setup-openprocessor.sh"
        if [[ "$RESOLVED_MODE" == "branch" ]]; then
            _dl "$(_raw_url "$RESOLVED_REF" setup-openprocessor.sh)" "$script" \
                || {
                    rm -rf "$tmp"
                    die "download of setup-openprocessor.sh at ${RESOLVED_REF} failed"
                }
            log_warn "TESTING install from branch '${OP_BRANCH}' (${RESOLVED_REF:0:12}): not reproducible, no checksum"
        else
            if ! _dl "$(_asset_url "$RESOLVED_REF" setup-openprocessor.sh)" "$script" \
                || ! _dl "$(_asset_url "$RESOLVED_REF" SHA256SUMS)" "${tmp}/SHA256SUMS"; then
                rm -rf "$tmp"
                die "could not download the ${RESOLVED_REF} installer and its SHA256SUMS" "$EXIT_VERIFY"
            fi
            if ! _sums_load "${tmp}/SHA256SUMS" \
                || ! verify_against_sums "${tmp}/SHA256SUMS" "$script" setup-openprocessor.sh; then
                rm -rf "$tmp"
                die "the downloaded ${RESOLVED_REF} installer failed checksum verification; nothing was run" "$EXIT_VERIFY"
            fi
        fi
        log_info "running the verified ${RESOLVED_REF} installer"
        # The child removes the temp dir on exit (exec replaces this process,
        # so no trap here could ever fire).
        OP_BOOTSTRAP_TMP="$tmp" OP_BOOTSTRAP_REF="$RESOLVED_REF" \
            OP_BOOTSTRAP_MODE="$RESOLVED_MODE" exec bash "$script" "$@"
    }

    # bootstrap_child_setup -- the OP_BOOTSTRAP_* hand-off is honoured only by
    # the verified copy the bootstrap itself exec'd (this script's own path is
    # <OP_BOOTSTRAP_TMP>/setup-openprocessor.sh, a mktemp dir we own). From
    # anywhere else the variables are ignored, so the environment can neither
    # point the cleanup at another path nor inject a release ref.
    bootstrap_child_setup() {
        local tmp="${OP_BOOTSTRAP_TMP:-}" ref="${OP_BOOTSTRAP_REF:-}" mode="${OP_BOOTSTRAP_MODE:-}"
        unset OP_BOOTSTRAP_TMP OP_BOOTSTRAP_REF OP_BOOTSTRAP_MODE
        _OP_BOOT_TMP=""
        _OP_BOOT_REF=""
        _OP_BOOT_MODE=""
        [[ -n "$tmp" ]] || return 0
        if [[ "$tmp" =~ ^/[A-Za-z0-9._/-]*/tmp\.[A-Za-z0-9]{6,}$ && "$tmp" != *..* && -d "$tmp" && ! -L "$tmp" && -O "$tmp"
            && "${_OP_SELF_PATH:-}" == "${tmp}/setup-openprocessor.sh" ]]; then
            _OP_BOOT_TMP="$tmp"
            if [[ "$mode" == release ]] && validate_version "$ref"; then
                _OP_BOOT_REF="$ref"
                _OP_BOOT_MODE=release
            elif [[ "$mode" == branch && "$ref" =~ ^[0-9a-f]{40}$ ]]; then
                _OP_BOOT_REF="$ref"
                _OP_BOOT_MODE=branch
            fi
        fi
    }

    _op_cleanup() {
        local rc=$?
        ((rc == 0)) || _OP_STEP_RESULT=failed
        _op_step_close
        [[ -n "${_OP_BOOT_TMP:-}" ]] && rm -rf -- "$_OP_BOOT_TMP"
        [[ -n "${_OP_SCRATCH:-}" ]] && rm -rf -- "$_OP_SCRATCH"
        ((rc != 0)) && [[ -n "${_OP_UNDO_DIR:-}" ]] && undo_changed_install
        return 0
    }

    # undo_changed_install -- the way back for an upgrade or re-run that stops before it starts the new version
    # (every refusal, every failed check, Ctrl-C). From the backup made before the first file changed it puts back
    # the release files, .env, managed.env, state.json and groups.tsv, so the install names the version it had and
    # a plain `openprocessor start` runs that version. Files that only the new release has stay in place, unused;
    # secrets and directories made on the way are additive and stay. Commit (_OP_UNDO_DIR cleared) is the step
    # right before anything of the new version is started. Docker is not touched here.
    undo_changed_install() {
        local src="$_OP_UNDO_DIR" ver="${_OP_UNDO_VERSION:-the installed version}" stopped="${_OP_SERVICES_STOPPED:-0}"
        _OP_UNDO_DIR=""
        if restore_install_files "$src"; then
            log_error "the new version was not started: the files, .env and state of ${ver} were put back from ${src}, so the install is as it was before this run (files only the new release has were left in place, unused)"
            ((stopped)) && restart_stopped_services "$ver"
        else
            log_error "the upgrade stopped and the files of ${ver} could not be put back automatically: ./setup-openprocessor.sh --rollback restores them from ${src}"
        fi
        return 0
    }

    # restart_stopped_services VERSION -- the install the rollback put back must keep running: its own compose
    # files, .env and profiles (dc reads them from the install) start the services this run stopped, from the
    # images that are already there. A start that fails says the command to run.
    restart_stopped_services() {
        if compose_stop_inactive "$OP_DIR" \
            && dc up -d --no-build --remove-orphans; then
            log_info "the services of ${1} were started again"
        else
            log_error "the services of ${1} were stopped for the GPU plan and could not be started again: run ./openprocessor start"
        fi
    }

    # restore_install_files BACKUP [UNDO] -- every file of a backups/<timestamp>/ directory placed back over the
    # install by rename (a running script keeps its old inode); with UNDO, the files it replaces are kept there.
    restore_install_files() {
        local src="$1" undo="${2:-}" rel
        _OP_TEMPLATE_FILE=""
        while IFS= read -r -d '' rel; do
            rel="${rel#"$src"/}"
            if [[ -n "$undo" && -f "${OP_DIR}/${rel}" ]]; then
                mkdir -p "${undo}/$(dirname "$rel")" && cp -p "${OP_DIR}/${rel}" "${undo}/${rel}" || return 1
            fi
            mkdir -p "${OP_DIR}/$(dirname "$rel")" && _place_file "${src}/${rel}" "${OP_DIR}/${rel}" || return 1
        done < <(find "$src" -type f -print0)
    }

    # _short_ref REF -> a 40-hex branch SHA shortened to 12 for display; a release
    # tag is unchanged. State and URLs keep the full value.
    _short_ref() {
        if [[ "$1" =~ ^[0-9a-f]{40}$ ]]; then printf '%s' "${1:0:12}"; else printf '%s' "$1"; fi
    }

    # refuse_pre_070 RECORDED TARGET -- a recorded 0.x (x <= 6) install cannot move in place to 0.7.0
    # or later; nothing has been pulled, backed up or stopped when this runs. A branch install
    # (a commit SHA) and any move inside 0.6.x never match.
    refuse_pre_070() {
        local recorded="$1" target="$2"
        if [[ "$recorded" =~ ^v?0\.[0-6]\. ]] \
            && [[ "$target" =~ ^v?0\.([7-9]|[1-9][0-9])\. || "$target" =~ ^v?[1-9][0-9]*\. ]]; then
            die "this version cannot upgrade in place; export your datasets and import them" "$EXIT_USAGE"
        fi
    }

    # _op_on_error RC LINE FUNC SOURCE COMMAND -- the ERR trap: a command that ends the run under `set -e` says which
    # one (exit status, file:line, function, the command text, secrets masked). Only the main shell reports: a failure
    # inside $(...) or a pipeline stage reaches here again as the failure of the statement that ran it.
    _op_on_error() {
        local rc="$1" line="$2" fn="$3" src="$4" failed="$5"
        [[ "$BASHPID" == "${_OP_MAIN_PID:-}" ]] || return 0
        failed="$(printf '%s' "$failed" | _op_redact)" || failed="(command text unavailable)"
        log_error "unexpected failure (exit ${rc}) at ${src##*/}:${line} in ${fn:-main}: ${failed}"
    }

    # _op_on_signal NAME NUMBER -- Ctrl-C or SIGTERM: say so and how to continue,
    # then exit with the shell convention 128+N (the EXIT trap still cleans up).
    # Nothing is rolled back: every step is re-run safe and a run resumes.
    # The logging pipe's tee gets the same signal as the installer (one process
    # group), so the message goes to the terminal saved before the redirect.
    _op_on_signal() {
        trap - INT TERM
        local msg="[WARN] interrupted (${1}): nothing was rolled back; re-run the same command to continue where it stopped"
        [[ -n "${_OP_UNDO_DIR:-}" ]] && msg="[WARN] interrupted (${1}) before the new version was started: the install is being put back to the version it had; re-run the same command to try again"
        if [[ -n "${_OP_TTY_FD:-}" ]]; then
            printf '%s\n' "$msg" >&"$_OP_TTY_FD"
        else
            printf '%s\n' "$msg" >&2
        fi
        exit $((128 + $2))
    }

    # --- 3.1 Release artifacts ---
    # manifest_entries MANIFEST -> "path<TAB>flags" lines (comments dropped)
    manifest_entries() {
        awk 'NF && $1 !~ /^#/ { print $1 "\t" (NF > 1 ? $2 : "") }' "$1"
    }

    # _tar_is_safe TARBALL -> no absolute paths, no "..", only files and dirs
    _tar_is_safe() {
        local tb="$1" line name
        while IFS= read -r line; do
            case "${line:0:1}" in
                - | d) ;;
                *)
                    log_error "release tarball contains a non-regular entry: ${line}"; return 1
                    ;;
            esac
        done < <(tar -tvzf "$tb")
        while IFS= read -r name; do
            if [[ "$name" == /* || "$name" == ".." || "$name" == ../* || "$name" == */../* || "$name" == */.. ]]; then
                log_error "release tarball contains an unsafe path: ${name}"
                return 1
            fi
        done < <(tar -tzf "$tb")
    }

    # fetch_release_artifacts REF MODE STAGING
    # Release mode: SHA256SUMS first, then the deploy tarball (every file
    # inside re-verified against SHA256SUMS, nothing extra allowed), falling
    # back to raw files at the tag, each verified. Branch mode: raw files, no
    # checksums (a loudly-labelled testing install).
    fetch_release_artifacts() {
        local ref="$1" mode="$2" staging="$3" sums="" tb path flags f rel
        rm -rf "$staging"
        mkdir -p "$staging"

        if [[ "$mode" == "release" ]]; then
            sums="${staging}.SHA256SUMS"
            _dl "$(_asset_url "$ref" SHA256SUMS)" "$sums" \
                || die "could not download SHA256SUMS for ${ref}" "$EXIT_VERIFY"
            _sums_load "$sums" || die "could not read the SHA256SUMS for ${ref}" "$EXIT_VERIFY"
            # Running the installer straight out of a release dir: it must match
            # that release's checksum list too (the piped bootstrap does the same).
            if [[ -n "${OP_RELEASE_DIR:-}" && "${_OP_SELF_PATH:-}" == "${OP_RELEASE_DIR}/setup-openprocessor.sh" ]]; then
                verify_against_sums "$sums" "$_OP_SELF_PATH" setup-openprocessor.sh \
                    || die "this setup-openprocessor.sh does not match the ${ref} checksums; nothing was installed" "$EXIT_VERIFY"
            fi
            tb="${staging}.tar.gz"
            if _dl "$(_asset_url "$ref" "openprocessor-deploy-${ref}.tar.gz")" "$tb"; then
                verify_against_sums "$sums" "$tb" "openprocessor-deploy-${ref}.tar.gz" \
                    || die "deploy tarball for ${ref} failed checksum verification; nothing was installed" "$EXIT_VERIFY"
                _tar_is_safe "$tb" || die "deploy tarball for ${ref} is unsafe; nothing was installed" "$EXIT_VERIFY"
                tar -xzf "$tb" -C "$staging" --no-same-owner --no-same-permissions
                rm -f "$tb"
                verify_tree_against_sums "$sums" "$staging" \
                    || die "file ${VERIFY_BAD_REL} in the ${ref} tarball failed verification; nothing was installed" "$EXIT_VERIFY"
            else
                log_warn "deploy tarball not available for ${ref}; fetching verified raw files at the tag"
                _dl "$(_raw_url "$ref" release-manifest.txt)" "${staging}/release-manifest.txt" \
                    || die "could not download release-manifest.txt at ${ref}" "$EXIT_VERIFY"
                verify_against_sums "$sums" "${staging}/release-manifest.txt" release-manifest.txt \
                    || die "release-manifest.txt failed verification" "$EXIT_VERIFY"
                while IFS=$'\t' read -r path flags; do
                    if [[ "$path" == *'**' ]]; then
                        local prefix="${path%%\*\*}"
                        while read -r _ rel; do
                            rel="${rel#\*}"
                            [[ "$rel" == "$prefix"* ]] || continue
                            mkdir -p "${staging}/$(dirname "$rel")"
                            _dl "$(_raw_url "$ref" "$rel")" "${staging}/${rel}" \
                                || die "download failed: ${rel}" "$EXIT_VERIFY"
                            verify_against_sums "$sums" "${staging}/${rel}" "$rel" || die "${rel} failed verification" "$EXIT_VERIFY"
                        done < "$sums"
                        continue
                    fi
                    [[ "$path" == "release-manifest.txt" ]] && continue
                    mkdir -p "${staging}/$(dirname "$path")"
                    if ! _dl "$(_raw_url "$ref" "$path")" "${staging}/${path}"; then
                        [[ "$flags" == *optional* ]] && continue
                        die "download failed: ${path}" "$EXIT_VERIFY"
                    fi
                    verify_against_sums "$sums" "${staging}/${path}" "$path" || die "${path} failed verification" "$EXIT_VERIFY"
                done < <(manifest_entries "${staging}/release-manifest.txt")
            fi
            rm -f "$sums"
            _sums_drop
        else
            _dl "$(_raw_url "$ref" release-manifest.txt)" "${staging}/release-manifest.txt" \
                || die "could not download release-manifest.txt at ${ref}"
            while IFS=$'\t' read -r path flags; do
                if [[ "$path" == *'**' ]]; then
                    log_warn "branch install: optional '${path}' is not fetched (no checksum list to enumerate it)"
                    continue
                fi
                [[ "$path" == "release-manifest.txt" ]] && continue
                mkdir -p "${staging}/$(dirname "$path")"
                if ! _dl "$(_raw_url "$ref" "$path")" "${staging}/${path}"; then
                    [[ "$flags" == *optional* ]] && continue
                    die "download failed: ${path}"
                fi
            done < <(manifest_entries "${staging}/release-manifest.txt")
        fi

        [[ -f "${staging}/release-manifest.txt" ]] || die "release has no release-manifest.txt" "$EXIT_VERIFY"
        while IFS=$'\t' read -r path flags; do
            [[ "$path" == *'**' || "$flags" == *optional* ]] && continue
            [[ -f "${staging}/${path}" ]] || die "release is missing ${path}" "$EXIT_VERIFY"
        done < <(manifest_entries "${staging}/release-manifest.txt")
    }

    # manifest_installed_files DIR -> every manifest file present under DIR
    manifest_installed_files() {
        local dir="$1" path flags f
        [[ -f "${dir}/release-manifest.txt" ]] || return 0
        echo "release-manifest.txt"
        while IFS=$'\t' read -r path flags; do
            if [[ "$path" == *'**' ]]; then
                local prefix="${path%%\*\*}"
                [[ -d "${dir}/${prefix}" ]] || continue
                while IFS= read -r -d '' f; do
                    echo "${f#"$dir"/}"
                done < <(find "${dir}/${prefix}" -type f -print0)
            elif [[ -f "${dir}/${path}" && "$path" != "release-manifest.txt" ]]; then
                echo "$path"
            fi
        done < <(manifest_entries "${dir}/release-manifest.txt")
    }

    # _dir_of PATH VAR -- VAR = the directory part of PATH, by expansion instead of a `dirname` process. Only the
    # forms the installer uses are answered, the way dirname answers them (a name with no slash is "."); an empty
    # path, a trailing slash or a leading "//" is refused (rc 1) because dirname reads those differently.
    _dir_of() {
        local __p="$1" __d
        [[ -n "$__p" && "$__p" != */ && "$__p" != //* ]] || return 1
        if [[ "$__p" != */* ]]; then
            printf -v "$2" '%s' .
            return 0
        fi
        __d="${__p%/*}"
        while [[ "$__d" == */ ]]; do
            __d="${__d%/}"
        done
        printf -v "$2" '%s' "${__d:-/}"
    }

    # _place_file SRC DEST -- replace by rename: a running bash script keeps its old inode
    _place_file() { cp -p "$1" "$2.op-new" && mv -f "$2.op-new" "$2"; }

    # postgres_holds_data -- true when the install has a database, whatever happened to its container.
    # `openprocessor stop` runs `compose down`, which removes the container and keeps the data, so the
    # container's existence says nothing. The data is in the named volume `openprocessor-pg` of this
    # compose project, or in ${OP_DATA_DIR}/postgres of a data-dir install (deploy/compose/docker-compose.data-dir.yml).
    # The directory is checked for existing only: it is owned by the postgres uid and may be unreadable.
    postgres_holds_data() {
        local data_dir vols
        data_dir="$(read_env_var "${OP_DIR}/.env" OP_DATA_DIR || true)"
        if [[ -n "$data_dir" ]]; then
            [[ -d "${data_dir}/postgres" ]]; return
        fi
        vols="$(docker volume ls -q --filter "label=com.docker.compose.project=${OP_PROJECT}" \
            --filter "label=com.docker.compose.volume=openprocessor-pg" 2> /dev/null)" || return 1
        [[ -n "$vols" ]]
    }

    # pre_upgrade_cli ARGS... -- the running install's server half (`scripts.backup.cli`) in a one-off
    # backup-worker container: `--no-deps`, so db-migrate is never started (the point is of the data as the
    # running release left it, before any schema change). Its images are the ones the install's own .env names:
    # dump_database_before_upgrade runs in an environment with every exported image variable removed.
    # The backup tables live in the database, so only the code that matches that schema may read them:
    # the new image has not migrated them yet.
    pre_upgrade_cli() {
        dc run --rm --no-deps -T backup-worker python -m scripts.backup.cli "$@"
    }

    # take_restore_point -- the restore point of the database, taken by the running install before the upgrade.
    # Postgres is up (the caller made sure). valkey and backup-worker (the queue's only consumer) are started
    # alone (`--no-deps`: no db-migrate) and the ones that were not running are stopped again. `--offline` is
    # the server half's direct call, the same as `--direct` (which only the shell tool of a newer install knows)
    # and it needs no API key, which the installer does not have. rc 0: taken, or no backup place exists (said
    # plainly: nothing to restore to, so the files and .env backup is all there is); rc 1: the backup failed.
    take_restore_point() {
        local places target s i rc=0
        local -a to_stop=()
        places="$(pre_upgrade_cli target list)" || return 1
        # the default place `local` when there is one, else the first place listed
        target="$(awk -F'\t' 'NF >= 4 {if ($1 == "local") {print $1; exit} if (first == "") first = $1} END {if (first != "" ) print first}' <<< "$places" | head -n 1)"
        if [[ -z "$target" ]]; then
            log_warn "no backup place is set up on this install, so no database restore point is taken before the upgrade (./openprocessor backup init makes one; only the files and .env are backed up now)"
            return 0
        fi
        for s in valkey backup-worker; do
            [[ -n "$(dc ps -q "$s" 2> /dev/null)" ]] || to_stop+=("$s")
        done
        if [[ " ${to_stop[*]:-} " == *" valkey "* ]]; then dc up -d --wait valkey >&2 || rc=1; fi
        if ((! rc)) && [[ " ${to_stop[*]:-} " == *" backup-worker "* ]]; then dc up -d --no-deps --wait backup-worker >&2 || rc=1; fi
        if ((! rc)); then pre_upgrade_cli now --offline --target "$target" >&2 || rc=1; fi
        for ((i = ${#to_stop[@]} - 1; i >= 0; i--)); do dc stop "${to_stop[i]}" >&2 || rc=1; done
        return "$rc"
    }

    # handoff_to_release_installer STAGING -- an upgrade is run by the release's own installer, not by the copy
    # the install holds (which is the old one): when the verified setup-openprocessor.sh of STAGING differs from
    # this script, it is copied to a private temp dir and run in this one's place with the same arguments, the
    # release pinned and the consent already given. It is a bootstrap child (OP_BOOTSTRAP_*), so it removes the
    # temp dir when it ends. The install lock is released first: the child takes it again.
    handoff_to_release_installer() {
        local staged="${1}/setup-openprocessor.sh" tmp
        [[ -f "$staged" && -n "${_OP_SELF_PATH:-}" ]] || return 0
        cmp -s "$staged" "$_OP_SELF_PATH" && return 0
        [[ "$OP_DRY_RUN" == 1 ]] && return 0
        tmp="$(mktemp -d)" || die "cannot make a temp dir for the release installer"
        cp -p "$staged" "${tmp}/setup-openprocessor.sh" || {
            rm -rf "$tmp"
            die "cannot copy the release installer"
        }
        log_info "handing the upgrade to the verified $(_short_ref "$INSTALL_REF") installer"
        local -a extra=(--yes)
        [[ "$RESOLVED_MODE" == release && -z "$OP_VERSION" ]] && extra+=(--version "$INSTALL_REF")
        [[ -n "${_OP_LOCK_FD:-}" ]] && exec {_OP_LOCK_FD}>&-
        OP_BOOTSTRAP_TMP="$tmp" OP_BOOTSTRAP_REF="$INSTALL_REF" OP_BOOTSTRAP_MODE="$RESOLVED_MODE" \
            exec bash "${tmp}/setup-openprocessor.sh" "${_OP_ARGS[@]}" "${extra[@]}"
    }

    # dump_database_before_upgrade -- the new release's migration (its `start`, or the settings import of the upgrade) runs db-migrate, so the restore point taken here
    # (take_restore_point, to the default target) is the way back. A postgres that is running is used as it is.
    # Otherwise, when the data volume (or data dir) exists, postgres is started alone from the current files,
    # dumped and put back the way it was: stopped if its container existed (`docker stop`), removed if it did
    # not (`openprocessor stop` removes it). An install with no data has no database. A failed start or dump fails
    # the upgrade.
    dump_database_before_upgrade() {
        [[ "${OP_DRY_RUN:-0}" == 1 ]] && return 0
        # Every compose call below (postgres, valkey, the backup-worker the dump runs in) must take its images
        # from the install's own .env, whatever OP_IMAGE_TAG / OP_IMAGE_REPO / OP_*_IMAGE the caller exported for
        # the new release: a new image against the old schema stops the upgrade (schema_not_current).
        local v
        while IFS= read -r v; do unset "$v"; done < <(compgen -e | grep -E '^OP_(IMAGE_TAG|IMAGE_REPO|[A-Z_]+_IMAGE)$' || true)
        local started=0 existed=0 rc=0
        if [[ -z "$(dc ps -q postgres 2> /dev/null)" ]]; then
            [[ -n "$(dc ps -a -q postgres 2> /dev/null)" ]] && existed=1
            ((existed)) || postgres_holds_data || return 0
            log_info "postgres is not running: starting it alone for the dump taken before the upgrade"
            started=1
            dc up -d --wait postgres >&2 || rc=1
        fi
        ((rc)) || take_restore_point || rc=1
        if ((started)); then
            if ((existed)); then dc stop postgres >&2 || rc=1; else dc rm -s -f postgres >&2 || rc=1; fi
        fi
        return "$rc"
    }

    # backup_install -> dumps the database, copies the current release files, .env and state into
    # backups/<UTC timestamp>/ and prints that directory
    backup_install() {
        local ts dest part rel
        local -a files=()
        # stdout of this function is the backup directory; the dump logs to stderr
        dump_database_before_upgrade >&2 || return 1
        ts="$(date -u +%Y%m%dT%H%M%SZ)"
        dest="${OP_DIR}/backups/${ts}"
        # The files are copied into a directory outside backups/ and moved there in one step: a backups/<ts> that
        # exists is whole, so a stop part way (a kill included) leaves nothing for --rollback or a resume to trust.
        part="${OP_DIR}/.install/backup-partial"
        [[ ! -e "$dest" ]] || return 1
        rm -rf "$part"
        mkdir -p "$part" "${OP_DIR}/backups"
        chmod 700 "${OP_DIR}/backups" "$part"
        # one cp for the whole list (a process or two per file was 2 s of an upgrade)
        mapfile -t files < <(manifest_installed_files "$OP_DIR")
        if ((${#files[@]})) && ! (cd "$OP_DIR" && cp -p --parents -- "${files[@]}" "$part"); then
            rm -rf "$part"
            return 1
        fi
        for rel in .env .install/state.json .install/managed.env .install/groups.tsv; do
            if [[ -f "${OP_DIR}/${rel}" ]]; then
                mkdir -p "${part}/$(dirname "$rel")" && cp -p "${OP_DIR}/${rel}" "${part}/${rel}" || {
                    rm -rf "$part"; return 1
                }
            fi
        done
        mv -T -- "$part" "$dest" || {
            rm -rf "$part"; return 1
        }
        echo "$dest"
    }

    # write_first_env TEMPLATE -- the .env of an install that lost it, when the person said to go on: whole from its
    # first moment, with the project, the named data folder and the bucket, so the dump, the backup, a resume and the undo of this
    # run find the same data a later run finds.
    write_first_env() {
        local new="${ENV_FILE}.op-new" tag url="" endpoint recorded
        tag="$(state_get image_tag || true)"
        endpoint="$(read_env_var "$ENV_FILE" OP_STORAGE_S3_ENDPOINT || true)"
        recorded="$(read_env_var "$ENV_FILE" OP_STORAGE_S3_ALLOW_HTTP || true)"
        # .env named the bucket. That there is one show the other storage settings, which managed.env has only then, or
        # the bucket's key file (settings written by hand). Without its name the library would start on an empty local store.
        # The key file alone is no proof: a `storage move` that failed late leaves it, so --storage local is believed then.
        if [[ -n "$recorded" ]] || [[ -s "${OP_DIR}/secrets/storage_s3/access_key_id" && "$STORAGE_FLAG" != local ]]; then
            if [[ "$endpoint" == "$STORAGE_LOCAL_S3_ENDPOINT" ]]; then
                url="$STORAGE_LOCAL_S3_URL"
            elif [[ "$STORAGE_FLAG" == bucket ]]; then
                url="$STORAGE_URL_FLAG"
            elif [[ -z "$recorded" ]]; then
                die "there is a key of a bucket in ${OP_REAL_DIR}/secrets/storage_s3, and only the lost .env said whether this library uses one. Nothing was changed; say it: --storage bucket --storage-url s3://<bucket> (with --storage-endpoint if it had one), or --storage local" "$EXIT_CONSENT"
            else
                die "the files of this library are in a bucket, and only the lost .env named it. Nothing was changed; name it again: --storage bucket --storage-url s3://<bucket>$([[ -n "$endpoint" ]] && echo " (its address ${endpoint} is known)" || echo ", with --storage-endpoint if it had one")" "$EXIT_CONSENT"
            fi
        fi
        (
            umask 077
            install -m 600 "$1" "$new"
        ) || die "could not write ${ENV_FILE}"
        upsert_env_var "$new" COMPOSE_PROJECT_NAME "$OP_PROJECT"
        [[ -z "$OP_DATA_DIR" ]] || upsert_env_var "$new" OP_DATA_DIR "$OP_DATA_DIR"
        # only .env names the tag of an install made with --image-tag; the dump runs in those images
        [[ -z "$tag" ]] || upsert_env_var "$new" OP_IMAGE_TAG "$tag"
        [[ -z "$url" ]] || upsert_env_var "$new" OP_STORAGE_URL "$url"
        mv -f "$new" "$ENV_FILE" || die "could not write ${ENV_FILE}"
    }

    # upgrade_backup_whole DIR VERSION -- DIR is a backups/<timestamp> that backup_install published (it moves a
    # finished copy into place in one step, so a directory that is there is complete) of the install that
    # VERSION names: it holds the .env and the state of that version.
    upgrade_backup_whole() {
        local dir="$1" ver="$2"
        [[ -d "$dir" && -s "${dir}/.env" && -s "${dir}/.install/state.json" ]] || return 1
        [[ "$(STATE_FILE="${dir}/.install/state.json" state_get version || true)" == "$ver" ]]
    }

    # load_unfinished_upgrade -- an earlier run backed up the install, switched its files and .env to a new
    # release and stopped before db-migrate and the health check passed (state.json holds the upgrade record).
    # rc 1: there is none. rc 0: its record is loaded into UPGRADE_* (so every state_write keeps it) and the
    # backup it names is whole; that backup stays the way back and no second dump is taken: the database is as
    # that run's dump left it, because model setup (its `--no-deps` one-shot containers) never opens it and
    # the migration, which did not run (after a failed settings import it did, and the dump is still the way
    # back). A record whose backup is gone or not whole refuses the run, before anything is downloaded or changed.
    load_unfinished_upgrade() {
        local rel from tag label dir
        rel="$(state_get upgrade_backup || true)"
        [[ -n "$rel" ]] || return 1
        from="$(state_get upgrade_from_version || true)"
        tag="$(state_get upgrade_from_image_tag || true)"
        label="$(_short_ref "$from")${tag:+ (images ${tag})}"
        dir="${OP_DIR}/${rel}"
        if [[ "$rel" != backups/* || "$rel" == *..* ]] || ! upgrade_backup_whole "$dir" "$from"; then
            die "an earlier upgrade from ${label} stopped before it finished, and the backup taken before it (${dir}) is missing or not whole, so it cannot be resumed and nothing was changed: run ./setup-openprocessor.sh --rollback to put back the newest backup of another version from backups/, or restore ${dir} from a copy first"
        fi
        UPGRADE_FROM_VERSION="$from"
        UPGRADE_FROM_IMAGE_TAG="$tag"
        UPGRADE_BACKUP="$rel"
        log_info "an earlier upgrade from ${label} stopped before it finished; resuming it, keeping the backup taken at ${dir}"
    }

    # _path_has_symlink REL -> succeeds when REL, or a folder above it, under OP_DIR is a symlink: a removal
    # through it would reach outside the install.
    _path_has_symlink() {
        local cur="" part
        local -a parts=()
        IFS=/ read -ra parts <<< "$1"
        for part in "${parts[@]}"; do
            cur="${cur:+${cur}/}${part}"
            [[ -L "${OP_DIR}/${cur}" ]] && return 0
        done
        return 1
    }

    # prune_dropped_files OLD_MANIFEST NEW_MANIFEST -> remove the files OLD_MANIFEST (the manifest of the release
    # that was installed) lists and NEW_MANIFEST (the release just installed) does not: a file a release dropped
    # or moved. install_staged only adds, so without this an upgraded install keeps every dropped file. It runs
    # after install_staged, so a stop in between leaves the old files in place beside the new ones, never neither.
    # What goes: the regular files at the paths OLD_MANIFEST names (an edited copy too, unless it is flagged
    # preserve) and every regular file under a `**` folder it names, unless NEW_MANIFEST still lists the path or a
    # `**` folder above it. Never .env, release-manifest.txt, a file no manifest names, a symlink, a path with
    # `..` or an absolute path, or anything below a symlinked folder. backup_install copied them all first, so
    # --rollback and the undo put them back. A dry run prints the list.
    prune_dropped_files() {
        local old="$1" new="$2" path flags prefix rel f dir
        local -A still_shipped=()
        local -a new_prefixes=() dropped=() gone=()
        [[ -f "$old" && -f "$new" ]] || return 0
        while IFS=$'\t' read -r path flags; do
            if [[ "$path" == *'**' ]]; then
                new_prefixes+=("${path%'**'}")
            else
                still_shipped["$path"]=1
            fi
        done < <(manifest_entries "$new")
        while IFS=$'\t' read -r path flags; do
            [[ "$flags" == *preserve* ]] && continue
            if [[ "$path" == *'**' ]]; then
                prefix="${path%'**'}"
                prefix="${prefix%/}"
                [[ -n "$prefix" && "$prefix" != . && "$prefix" != /* && "$prefix" != *..* ]] || continue
                [[ -d "${OP_DIR}/${prefix}" ]] && ! _path_has_symlink "$prefix" || continue
                while IFS= read -r -d '' f; do
                    dropped+=("${f#"${OP_DIR}"/}")
                done < <(find -P "${OP_DIR}/${prefix}" -type f -print0)
            else
                dropped+=("$path")
            fi
        done < <(manifest_entries "$old")
        for rel in "${dropped[@]}"; do
            [[ -n "$rel" && "$rel" != /* && "$rel" != *..* && "$rel" != .env && "$rel" != release-manifest.txt ]] || continue
            [[ -f "${OP_DIR}/${rel}" ]] && ! _path_has_symlink "$rel" || continue
            [[ -z "${still_shipped[$rel]:-}" ]] || continue
            for prefix in "${new_prefixes[@]}"; do
                [[ "$rel" == "$prefix"* ]] && continue 2
            done
            gone+=("$rel")
        done
        ((${#gone[@]})) || return 0
        if [[ "$OP_DRY_RUN" == 1 ]]; then
            printf 'DRY: remove %s (the new release no longer ships it)\n' "${gone[@]}"
            return 0
        fi
        log_info "removing ${#gone[@]} file(s) the new release no longer ships: ${gone[*]}"
        for rel in "${gone[@]}"; do
            rm -f -- "${OP_DIR}/${rel}"
            dir="$(dirname "$rel")"
            while [[ "$dir" != . ]] && rmdir -- "${OP_DIR}/${dir}" 2> /dev/null; do
                dir="$(dirname "$dir")"
            done
        done
    }

    # install_staged STAGING -> copy verified files into OP_DIR (preserve-flagged
    # files are never overwritten; .env is never part of a release). Directories and modes are made with one
    # mkdir and at most two chmod runs for the whole release; the modes are set on the staged files, and `cp -p`
    # carries them into the file that is renamed into place. Release files are not secret, and several are
    # bind-mounted into containers running as other users (Prometheus, Grafana, Loki), so they are 644 or 755.
    install_staged() {
        local staging="$1" path flags f rel dir
        local -A flag_of=() dest_dirs=()
        local -a todo=() exec_files=() plain_files=()
        while IFS=$'\t' read -r path flags; do
            flag_of["$path"]="$flags"
        done < <(manifest_entries "${staging}/release-manifest.txt")
        while IFS= read -r -d '' f; do
            rel="${f#"$staging"/}"
            [[ "$rel" == ".env" ]] && continue
            if [[ "${flag_of[$rel]:-}" == *preserve* && -e "${OP_DIR}/${rel}" ]]; then
                continue
            fi
            _dir_of "$rel" dir || {
                log_error "cannot place ${rel}"; return 1
            }
            dest_dirs["${OP_DIR}/${dir}"]=1
            todo+=("$rel")
            if [[ "${flag_of[$rel]:-}" == *exec* ]]; then
                exec_files+=("$f")
            else
                plain_files+=("$f")
            fi
        done < <(find "$staging" -type f -print0)
        ((${#dest_dirs[@]} == 0)) || mkdir -p -- "${!dest_dirs[@]}" || return 1
        ((${#exec_files[@]} == 0)) || chmod 755 -- "${exec_files[@]}" || return 1
        ((${#plain_files[@]} == 0)) || chmod 644 -- "${plain_files[@]}" || return 1
        _OP_TEMPLATE_FILE=""
        for rel in "${todo[@]}"; do
            _place_file "${staging}/${rel}" "${OP_DIR}/${rel}" || return 1
        done
        rm -rf "$staging"
    }

    # --- 2. Install tiers ---
    tier_implies() {
        case "$1" in
            curation) echo "core" ;;
            segmenter | vlm | trainer) echo "core curation" ;;
            cropwright | render | video) echo "core" ;;
            *) echo "" ;;
        esac
    }

    # tiers_close_dependencies "t1,t2" -> closure in TIER_LIST order, space-separated
    tiers_close_dependencies() {
        local -A selected=()
        local -a requested out=()
        local t dep
        IFS=',' read -ra requested <<< "$1"
        # the image engine alone implies nothing, with or without its segmenter; tiers_validate refuses the rest
        [[ ",$1," != *",engine,"* ]] || {
            [[ ",$1," == *",segmenter,"* ]] && echo "engine segmenter" || echo engine
            return 0
        }
        for t in "${requested[@]}"; do
            [[ -z "$t" ]] && continue
            selected["$t"]=1
            for dep in $(tier_implies "$t"); do
                selected["$dep"]=1
            done
        done
        for t in "${TIER_LIST[@]}"; do
            [[ -n "${selected[$t]:-}" ]] && out+=("$t")
        done
        echo "${out[*]}"
    }

    tiers_validate() {
        local -a requested
        local t known
        IFS=',' read -ra requested <<< "$1"
        if [[ ",$1," == *",engine,"* ]]; then
            for t in "${requested[@]}"; do
                [[ -z "$t" || "$t" == engine || "$t" == segmenter ]] && continue
                log_error "the engine tier is the image engine alone and takes no other tier than segmenter: ${t} is part of the product (use --tiers engine or engine,segmenter, or leave engine out)"
                return 1
            done
            return 0
        fi
        for t in "${requested[@]}"; do
            [[ -z "$t" ]] && continue
            for known in "${TIER_LIST[@]}"; do
                [[ "$t" == "$known" ]] && continue 2
            done
            log_error "unknown tier: ${t} (known: ${TIER_LIST[*]}, or engine alone)"
            return 1
        done
        return 0
    }

    _has_tier() {
        [[ " ${SELECTED_TIERS} " == *" $1 "* ]]
    }

    # --- 2.1 GPU detection and recommendation ---
    # gpu_query -> raw nvidia-smi rows (index, name, total MiB, used MiB, cc)
    gpu_query() {
        command -v nvidia-smi > /dev/null 2>&1 || return 1
        nvidia-smi --query-gpu=index,name,memory.total,memory.used,compute_cap \
            --format=csv,noheader,nounits 2> /dev/null
    }

    # gpu_normalize -> "index total_mib used_mib" per row; parses from the right
    # so a GPU name containing commas cannot shift the numeric columns.
    gpu_normalize() {
        awk -F',' 'NF >= 5 {
        idx = $1; total = $(NF-2); used = $(NF-1)
        gsub(/[^0-9]/, "", idx); gsub(/[^0-9]/, "", total); gsub(/[^0-9]/, "", used)
        if (idx != "" && total != "" && used != "") print idx, total, used
    }'
    }

    # gpu_labels -> "0=NVIDIA RTX A6000,1=..." (names with commas are squashed)
    gpu_labels() {
        awk -F',' 'NF >= 5 {
        idx = $1; gsub(/[^0-9]/, "", idx)
        name = $2; for (i = 3; i <= NF - 3; i++) name = name " " $i
        gsub(/^[ \t]+|[ \t]+$/, "", name); gsub(/[^A-Za-z0-9 ._()-]/, "", name)
        printf "%s%s=%s", (n++ ? "," : ""), idx, name
    } END { print "" }'
    }

    # gpu_own_usage -> "index mib" per GPU: VRAM held by this project's own
    # containers, so a re-run does not count its own services as "other
    # processes" (the plan would otherwise refuse or shrink what is installed).
    gpu_own_usage() {
        command -v nvidia-smi > /dev/null 2>&1 || return 0
        local cid pids="" apps idx
        for cid in $(docker ps -q --filter "label=com.docker.compose.project=${OP_PROJECT}" 2> /dev/null); do
            # A container between two restarts has no process table: `docker top` fails, and under
            # pipefail that must not end the whole count.
            pids+=" $(docker top "$cid" -eo pid 2> /dev/null | awk 'NR > 1 { print $1 }' | tr '\n' ' ' || true)"
        done
        [[ -n "${pids// /}" ]] || return 0
        apps="$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits 2> /dev/null || true)"
        idx="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2> /dev/null || true)"
        awk -F', *' -v pids="$pids" -v idxmap="$idx" '
        BEGIN {
            n = split(pids, a, " "); for (i = 1; i <= n; i++) mine[a[i]] = 1
            m = split(idxmap, rows, "\n")
            for (i = 1; i <= m; i++) { split(rows[i], f, ", *"); if (f[2] != "") byuuid[f[2]] = f[1] }
        }
        ($1 in mine) && ($2 in byuuid) { sum[byuuid[$2]] += $3 }
        END { for (g in sum) print g, sum[g] }' <<< "$apps"
    }

    # stop_own_services_for_gpu_plan -- a re-run that goes on to start services is stop-the-world
    # (INSTALLATION.md, "Upgrades are stop-the-world"): the install's own running containers are
    # stopped before the GPUs are read. They hold VRAM that the GPU plan needs
    # (a running vlm or segmenter would still hold its card), and nvidia-smi pids are not reliably mapped to containers. Other projects'
    # containers are not touched (`-p` scopes compose to this project), so a card they hold still
    # counts as used. `compose stop` leaves the containers in place for `up -d`
    # (https://docs.docker.com/reference/cli/docker/compose/stop/); it only reaches profiled
    # services when `--profile "*"` enables them all (https://docs.docker.com/compose/how-tos/profiles/).
    stop_own_services_for_gpu_plan() {
        local running
        running="$(docker ps -q --filter "label=com.docker.compose.project=${OP_PROJECT}" 2> /dev/null || true)"
        [[ -n "$running" ]] || return 0
        log_info "stopping this install's running services before the GPU plan: their VRAM is free for the plan; the upgrade starts them again (if it stops first, the previous version's services are started again)"
        dc --profile '*' stop || die "could not stop the running services of '${OP_PROJECT}' for the GPU plan"
        _OP_SERVICES_STOPPED=1
    }

    # gpu_subtract_own GPUS OWN -- GPUS rows "index total used" minus OWN rows
    # "index mib" (never below 0)
    gpu_subtract_own() {
        awk 'NR == FNR { own[$1] += $2; next }
         { u = $3 - ($1 in own ? own[$1] : 0); if (u < 0) u = 0; print $1, $2, u }' \
            <(printf '%s\n' "$2") <(printf '%s\n' "$1")
    }

    # docker_runtime_has_nvidia -> 1 yes, 0 no, 2 could not determine
    docker_runtime_has_nvidia() {
        local out
        if ! out="$(docker info --format '{{json .Runtimes}}' 2> /dev/null)" || [[ -z "$out" ]]; then
            echo 2
            return 0
        fi
        if [[ "$out" == *nvidia* ]]; then
            echo 1
        else
            echo 0
        fi
    }

    # micro is the tiny footprint's profile: its planned peak is the footprint's free-VRAM floor
    # (footprint.sh MIN_FREE_VRAM_MIB of tiny, 3277 MiB) in whole GB; tests/installer/test_footprint_plan.py keeps them equal.
    _engine_need_gb() {
        case "$1" in
            micro) echo 3 ;;
            minimal) echo 8 ;;
            small) echo 10 ;;
            library) echo 5 ;;
            full) echo 17 ;;
            *) echo 12 ;;
        esac
    }

    # _engine_gate_gb PROFILE -> the whole GB the tier and encoder gates hold for the engine's own models. The
    # small class starts at SMALL_MIN_FREE_MIB, under its full set plus the PE encoders, which rely on loading on
    # demand and eviction there: the gates count what a minimal card holds.
    _engine_gate_gb() { case "$1" in small) _engine_need_gb minimal ;; *) _engine_need_gb "$1" ;; esac; }

    # Least free VRAM on the engine's card, in MiB, for a profile. full: its models (17,408 MiB) plus the frame
    # engine at its working sizes; 32 GB cards get standard (#373). The others: the 12 GB class (footprint.sh).
    _profile_min_free_mib() { case "$1" in full) echo $((40 * 1024)) ;; *) echo "$SMALL_MIN_FREE_MIB" ;; esac; }
    # _profile_for_free_mib MIB -> the profile of a card with that much free. Needs footprint.sh sourced.
    _profile_for_free_mib() { if (($1 >= $(_profile_min_free_mib full))); then echo full; elif (($1 >= 16 * 1024)); then echo standard; elif (($1 >= SMALL_MIN_FREE_MIB)); then echo small; else echo minimal; fi; }

    # Frame engine sizes per profile, "REGION POOL BUDGET" in MiB then "LANES WORKERS"; the `library` profile (an install
    # without the curation tier) is lean: its 512 MiB region gives each of its 8 workers the 64 MiB window the largest
    # first round of model inputs needs. Mirrors
    # "frame_engine_*" in config_templates/profiles/*.json. A profile without room for the working
    # sizes runs the engine at its smallest sizes with one decode lane and one worker; those sizes
    # hold one photo of the engine's largest frame (OP_FRAME_ENGINE_MAX_MEGAPIXELS, 100; a larger photo
    # decodes reduced to fit), so no profile refuses a photo the engine decodes at all, and a region that holds the largest round of model
    # inputs the product sends (tests/test_frame_engine_profile_sizes.py).
    _frame_engine_sizes_for_profile() {
        case "$1" in
            full) echo "1024 4096 2048 16 16" ;;
            library) echo "512 1536 1024 8 8" ;;
            *) echo "64 727 630 1 1" ;;
        esac
    }

    # _plan_refuse N MSG: the two lines every impossible plan prints; always returns 1.
    _plan_refuse() {
        echo "gpu_count=$1"
        echo "refuse=$2"; return 1
    }

    # pe_crop_mib SIZE: the planning MiB of one crop encoder instance at PE_CROP_SIZE SIZE (empty is
    # the default 224); returns 1 for any other size. scripts/lib/cli_gpu.sh holds the same table (a test keeps them equal).
    PE_FRAME_MIB=1536
    pe_crop_mib() {
        case "${1:-224}" in
            224) echo 768 ;;
            336) echo 1024 ;;
            *) return 1 ;;
        esac
    }

    # pe_need_gb SIZE: whole GB the PE encoders (frame + crop) need on a card, to the nearest GB with
    # half rounding up: 1536 + 768 = 2304 MiB is 2 GB, 1536 + 1024 = 2560 MiB is 3 GB.
    pe_need_gb() {
        local crop
        crop="$(pe_crop_mib "${1:-}")" || return 1
        echo $((((PE_FRAME_MIB + crop) * 2 + 1024) / 2048))
    }

    # mobileclip_need_gb: whole GB the MobileCLIP2-S2 engines (image + text) need on a card, to the nearest GB
    # with half rounding up. The planning figure is an upper estimate from the measured loadout
    # (docs-site/docs/deployment/gpu-sizing.mdx: about 1.7 GB for the image engine, built FP32 at the time,
    # plus 0.7 GB for the text engine); the resident figure of the current FP16 build replaces it once
    # measured (card P5, measurement M5).
    MOBILECLIP_MIB=2560
    mobileclip_need_gb() {
        echo $(((MOBILECLIP_MIB * 2 + 1024) / 2048))
    }

    # Labels and licences of the two library encoders (the ENC line of the plan, the consent words).
    ENCODER_PE_LABEL="PE-Core L/14-336 (Apache-2.0)"
    ENCODER_MOBILECLIP_LABEL="MobileCLIP2-S2 (apple-amlr)"
    MOBILECLIP_LICENCE_URL="https://huggingface.co/apple/MobileCLIP2-S2"

    # crop_size_setting: the crop encoder's input size, the shell's PE_CROP_SIZE first, else .env's
    # (empty when neither sets it).
    crop_size_setting() {
        printf '%s' "${PE_CROP_SIZE:-$(read_env_var "$ENV_FILE" PE_CROP_SIZE 2> /dev/null || true)}"
    }

    # recommend_plan GPUS TIERS [force=0|1] [vlm_id=ID] [gpu_plan=k=v,...]
    #                [profile=NAME] [remote=0|1] [crop_size=224|336]
    #                [encoder=pe|mobileclip|both] [active=pe|mobileclip]
    #                [footprint=tiny|small|standard]
    # footprint=: a home footprint (tiny, small) replaces the 8 GB card floor with its own free-VRAM floor
    # (scripts/lib/footprint.sh, MIN_FREE_VRAM_MIB) and caps the GPU profile at the one its table allows
    # (footprint_gpu_profile); standard and no footprint leave every rule as it is. Needs footprint.sh sourced
    # (its card thresholds pick the profile).
    # GPUS: "index total_mib used_mib" lines. TIERS: requested closure
    # (space-separated) or "" to recommend. Pure: reads only the VLM catalog.
    # Prints key=value lines; every key at most once, "warn=" may repeat.
    # Returns 1 (with refuse=) when the plan is impossible.
    recommend_plan() {
        local gpus="$1" req_tiers="$2"
        shift 2
        local force=0 vlm_id="" gpu_plan="" profile_ovr="" remote=0 crop_size="" enc_sets="" enc_active="" kv foot=""
        for kv in "$@"; do
            case "$kv" in
                footprint=*) foot="${kv#footprint=}" ;;
                encoder=*) enc_sets="${kv#encoder=}" ;;
                active=*) enc_active="${kv#active=}" ;;
                force=*) force="${kv#force=}" ;;
                vlm_id=*) vlm_id="${kv#vlm_id=}" ;;
                gpu_plan=*) gpu_plan="${kv#gpu_plan=}" ;;
                profile=*) profile_ovr="${kv#profile=}" ;;
                remote=*) remote="${kv#remote=}" ;;
                crop_size=*) crop_size="${kv#crop_size=}" ;;
            esac
        done
        pe_need_gb "$crop_size" > /dev/null \
            || {
                _plan_refuse 0 "PE_CROP_SIZE must be 224 or 336, got '${crop_size}'"; return 1
            }

        local home=0 floor_mib="$MINIMAL_MIN_FREE_MIB" floor_gb=8
        case "$foot" in
            tiny | small)
                home=1
                floor_mib="$(footprint_value "$foot" MIN_FREE_VRAM_MIB)"
                floor_gb=$(((floor_mib + 1023) / 1024))
                ;;
            "" | standard) ;;
            *)
                _plan_refuse 0 "unknown footprint '${foot}'"; return 1
                ;;
        esac

        local -a ids=() tot=() free=() free_mib=() warns=()
        local -A pos=()
        local i t u n=0
        while read -r i t u; do
            [[ -z "${i:-}" ]] && continue
            ids+=("$i")
            tot+=($(((t + 512) / 1024)))
            free+=($(((t - u) / 1024)))
            free_mib+=($((t - u)))
            pos["$i"]=$n
            if ((t > 0 && u * 100 / t > 10)); then
                warns+=("GPU ${i}: $((u * 100 / t))% of its VRAM is already in use by other processes")
            fi
            n=$((n + 1))
        done <<< "$gpus"

        local tri="" vlm="" seg="" trn="" vid="" profile="" single=0
        local -a pe_extra=()
        local -a usable=()
        for ((i = 0; i < n; i++)); do
            if ((free_mib[i] >= floor_mib)); then usable+=("$i"); fi
        done

        if ((n == 0)); then
            echo "gpu_count=0"
            echo "refuse=no NVIDIA GPU detected"
            return 1
        fi
        if ((${#usable[@]} == 0)); then
            if [[ "$force" == 1 ]]; then
                local best=0
                for ((i = 1; i < n; i++)); do ((free[i] > free[best])) && best=$i; done
                usable=("$best")
                warns+=("no GPU has ${floor_gb} GB free; --force installs core with GPU_PROFILE=minimal anyway")
            else
                echo "gpu_count=${n}"
                if ((home)); then
                    echo "refuse=no GPU has the $(_footprint_gib "$floor_mib") GiB of free VRAM the ${foot} footprint needs; use --force to try anyway"
                else
                    echo "refuse=no GPU has at least 8 GB of free VRAM (the core tier's floor); use --force to try anyway"
                fi
                for kv in "${warns[@]}"; do echo "warn=${kv}"; done
                return 1
            fi
        fi

        local k=${#usable[@]} a b c best
        if ((k == 1)); then
            single=1
            tri=${usable[0]}
            vlm=$tri
            seg=$tri
            trn=$tri
            # The one card also holds the other tiers' models, so it never gets the full profile.
            profile=$(_profile_for_free_mib "${free_mib[tri]}")
            [[ "$profile" != full ]] || profile=standard
        elif ((k == 2)); then
            a=${usable[0]}
            b=${usable[1]}
            if ((free[a] > free[b])); then
                c=$a
                a=$b
                b=$c
            fi
            if ((free[a] >= 40 && free[b] >= 40)); then
                tri=$a
                seg=$a
                trn=$a
                vlm=$b
            else
                tri=$a
                vlm=$b
                seg=$b
                if ((free[a] - $(_engine_need_gb standard) - 2 >= 16)); then
                    trn=$a
                else
                    trn=$b
                fi
            fi
            profile=$(_profile_for_free_mib "${free_mib[tri]}")
        else
            # Engine: the smallest card that is >= 12 GB (fixed, latency-bound).
            tri=""
            for i in "${usable[@]}"; do
                ((tot[i] >= 12)) || continue
                if [[ -z "$tri" ]] || ((tot[i] < tot[tri])); then tri=$i; fi
            done
            if [[ -z "$tri" ]]; then
                tri=${usable[0]}
                for i in "${usable[@]}"; do ((tot[i] < tot[tri])) && tri=$i; done
            fi
            # VLM: the largest remaining card (ties: more free VRAM wins).
            vlm=""
            for i in "${usable[@]}"; do
                ((i == tri)) && continue
                if [[ -z "$vlm" ]] || ((tot[i] > tot[vlm])) || ((tot[i] == tot[vlm] && free[i] > free[vlm])); then
                    vlm=$i
                fi
            done
            # Segmenter + trainer + evaluator: the remaining card with most free.
            seg=""
            for i in "${usable[@]}"; do
                ((i == tri || i == vlm)) && continue
                if [[ -z "$seg" ]] || ((free[i] > free[seg])); then seg=$i; fi
            done
            trn=$seg
            profile=$(_profile_for_free_mib "${free_mib[tri]}")
        fi

        # Explicit --gpu-plan wins over the automatic placement.
        if [[ -n "$gpu_plan" ]]; then
            local -a pairs
            local key val
            IFS=',' read -ra pairs <<< "$gpu_plan"
            for kv in "${pairs[@]}"; do
                key="${kv%%=*}"
                val="${kv#*=}"
                # engine=0+2 also runs a PE encoder instance on GPU 2; the lowest
                # id is the primary card (the one every other model runs on, since
                # the container numbers its GPUs in host order).
                local -a listed=()
                local v seen=" " lowest=""
                IFS='+' read -ra listed <<< "$val"
                for v in "${listed[@]}"; do
                    if [[ -z "${pos[$v]+x}" ]]; then
                        _plan_refuse "$n" "--gpu-plan ${kv}: no GPU with index ${v}" || return 1
                    fi
                    if [[ "$seen" == *" ${v} "* ]]; then
                        _plan_refuse "$n" "--gpu-plan ${kv}: GPU ${v} listed twice" || return 1
                    fi
                    seen+="${v} "
                    if [[ -z "$lowest" ]] || ((v < lowest)); then lowest=$v; fi
                done
                if ((${#listed[@]} > 1)) && [[ "$key" != engine ]]; then
                    _plan_refuse "$n" "--gpu-plan ${kv}: only engine takes several GPUs (engine=0+2)" || return 1
                fi
                val=$lowest
                case "$key" in
                    engine)
                        tri=${pos[$val]}
                        # The profile follows the card the engine now runs on, not the one the automatic
                        # placement chose (the single-card rule above keeps its own cap).
                        ((k == 1)) || profile=$(_profile_for_free_mib "${free_mib[tri]}")
                        pe_extra=()
                        for v in "${listed[@]}"; do
                            ((v == lowest)) || pe_extra+=("${pos[$v]}")
                        done
                        ;;
                    segmenter) seg=${pos[$val]} ;;
                    vlm) vlm=${pos[$val]} ;;
                    trainer | evaluator) trn=${pos[$val]} ;;
                    video) vid=${pos[$val]} ;;
                    *)
                        _plan_refuse "$n" "--gpu-plan: unknown key '${key}' (engine, segmenter, vlm, trainer, video)" || return 1
                        ;;
                esac
            done
            single=0
            if ((tri == vlm && vlm == seg)); then single=1; fi
        fi
        if [[ -n "$foot" ]]; then
            # The footprint caps the profile: a bigger card does not raise it, a smaller card lowers it (plan
            # section 4). A footprint with no cap (standard) prints nothing and leaves the card's pick.
            local fp_mib=${free_mib[tri]} fp_gb=$((free_mib[tri] / 1024)) fp_profile
            ((fp_mib < MINIMAL_MIN_FREE_MIB && fp_mib >= floor_mib)) && [[ "$foot" == small ]] && fp_mib=$MINIMAL_MIN_FREE_MIB
            if fp_profile="$(footprint_gpu_profile "$foot" "$fp_mib")"; then
                [[ -z "$fp_profile" ]] || profile="$fp_profile"
            elif [[ "$force" == 1 ]]; then
                profile=minimal
                warns+=("the ${foot} footprint has no profile for a card with ${fp_gb} GB free; --force uses GPU_PROFILE=minimal")
            else
                echo "gpu_count=${n}"
                echo "FRAME_ENGINE_GPU_ID=${ids[tri]}"
                echo "refuse=the ${foot} footprint has no GPU profile for a card with ${fp_gb} GB free (use --force to try anyway)"
                for kv in "${warns[@]}"; do echo "warn=${kv}"; done
                return 1
            fi
        fi
        [[ -n "$profile_ovr" ]] && profile="$profile_ovr"
        if [[ -z "$profile" ]]; then
            _plan_refuse "$n" "no GPU profile was chosen for this card (internal error)"; return 1
        fi

        # Frame encoder 1536 MiB plus the crop encoder (768 MiB at 224, 1024 at 336): this gate works
        # in whole GB, and `gpu plan` checks the exact figure in MiB.
        local tn gate pe_need
        pe_need="$(pe_need_gb "$crop_size")"
        tn=$(_engine_need_gb "$profile")
        gate=$(_engine_gate_gb "$profile")

        # A plan refused after the placement still says which card and profile it refused.
        _plan_placed_keys() {
            echo "FRAME_ENGINE_GPU_ID=${ids[tri]}"
            echo "GPU_PROFILE=${profile}"
        }

        # Extra PE encoder GPUs (engine=0+2): each needs room for one instance
        # (GPU_MIB_PER_INSTANCE in models/pe_image_encoder/config.pbtxt, 2 GB here).
        local x pe_shared_vlm=0
        for x in "${pe_extra[@]}"; do
            if ((free[x] < pe_need)); then
                local pe_msg="GPU ${ids[x]} has only ${free[x]} GB free; the PE encoder needs about ${pe_need} GB there"
                if [[ "$force" != 1 ]]; then
                    echo "gpu_count=${n}"
                    _plan_placed_keys
                    echo "refuse=--gpu-plan engine: ${pe_msg} (free it, drop that GPU from engine=, or pass --force)"
                    for kv in "${warns[@]}"; do echo "warn=${kv}"; done
                    return 1
                fi
                warns+=("${pe_msg}; forced")
            fi
            if ((x == vlm)); then
                pe_shared_vlm=1
                warns+=("GPU ${ids[x]} also runs a PE encoder instance (about ${pe_need} GB); the VLM gets the VRAM left after it")
            fi
            ((x == seg)) && warns+=("GPU ${ids[x]} also runs a PE encoder instance (about ${pe_need} GB) next to the segmenter")
        done

        # free VRAM left on the VLM card for the VLM (the segmenter took at most 3,096 MiB)
        local vlm_avail
        _plan_vlm_avail() {
            local x=${free[vlm]}
            ((tri == vlm)) && x=$((x - tn - pe_need))
            ((pe_shared_vlm == 1)) && x=$((x - pe_need))
            ((seg == vlm)) && x=$((x - 3))
            echo "$x"
        }

        # Which tiers the hardware allows (and why not).
        local -A allowed=() why=()
        local ftri=${free[tri]}
        allowed[core]=1
        allowed[engine]=1
        if ((ftri - gate >= pe_need || tri != seg)); then allowed[curation]=1; else why[curation]="not enough VRAM for the PE encoder next to the engine's other models"; fi
        if ((single == 1 && free[seg] < 12)); then
            why[segmenter]="needs a card with at least 12 GB free (has ${free[seg]} GB)"
        else
            allowed[segmenter]=1
        fi
        if ((single == 1 && free[trn] < 16)); then
            why[trainer]="needs at least 16 GB free for a training run"
        else
            allowed[trainer]=1
        fi
        allowed[cropwright]=1
        # The video engine decodes on the media card's NVDEC (MEDIA_GPU_ID); a card without NVDEC fails at its own start.
        # The media workers (transcode, remux's storyboard) use the same card and record a CPU fallback when it cannot.
        allowed[video]=1
        [[ -n "$vid" ]] || vid=$seg
        # The render worker encodes on the media card (MEDIA_GPU_ID, libx264 when NVENC is absent): no VRAM floor.
        allowed[render]=1

        local wants_vlm=0
        if [[ -z "$req_tiers" ]]; then
            [[ "$remote" != 1 ]] && wants_vlm=1
        elif [[ " $req_tiers " == *" vlm "* ]]; then
            wants_vlm=1
        fi

        local vlm_pick="" vlm_status="none" line
        if ((wants_vlm == 1)); then
            vlm_avail=$(_plan_vlm_avail)
            if [[ -n "$vlm_id" ]]; then
                local need st
                if ! need="$(vlm_catalog_field "$vlm_id" vram_gb)"; then
                    _plan_refuse "$n" "--vlm-model-id '${vlm_id}' is not in the VLM catalog" || return 1
                fi
                st="$(vlm_catalog_field "$vlm_id" status)"
                if ((need > vlm_avail)) && [[ "$force" != 1 ]]; then
                    why[vlm]="--vlm-model-id ${vlm_id} needs ${need} GB, only ${vlm_avail} GB is available on GPU ${ids[vlm]} (use --force to try anyway)"
                else
                    ((need > vlm_avail)) && warns+=("VLM ${vlm_id} needs ${need} GB but only ${vlm_avail} GB is free; forced")
                    allowed[vlm]=1
                    vlm_pick="$vlm_id"
                    vlm_status="$st"
                    [[ "$st" != tested ]] && warns+=("VLM ${vlm_id} is unverified/experimental (not tested with the prompt contract; prefer a tested catalog entry); run 'openprocessor vlm probe' after install and check the pairing warnings")
                fi
            else
                line="$(pick_vlm "$vlm_avail")" || line=""
                if [[ -n "${line:-}" ]]; then
                    allowed[vlm]=1
                    vlm_pick="${line%%$'\t'*}"
                    vlm_status=tested
                else
                    why[vlm]="no tested catalog entry fits the ${vlm_avail} GB left on GPU ${ids[vlm]} (tested floor $(vlm_catalog_floor_gb) GB); use --vlm-remote, or pick an unverified entry explicitly with --vlm-model-id"
                fi
            fi
        else
            vlm_avail=$(_plan_vlm_avail)
        fi

        local rec="core"
        [[ -n "${allowed[curation]:-}" ]] && rec+=",curation"
        if [[ -n "${allowed[segmenter]:-}" ]] && ! ((single == 1 && free[seg] < 16)); then rec+=",segmenter"; fi
        if [[ -n "${allowed[vlm]:-}" && "$remote" != 1 && -z "$req_tiers" ]]; then rec+=",vlm"; fi

        local final="" tt
        if [[ -n "$req_tiers" ]]; then
            for tt in $req_tiers; do
                if [[ -z "${allowed[$tt]:-}" ]]; then
                    if [[ "$force" == 1 && "$tt" != vlm ]]; then
                        warns+=("tier ${tt}: ${why[$tt]:-not supported on this hardware}; forced")
                    else
                        echo "gpu_count=${n}"
                        _plan_placed_keys
                        echo "refuse=tier ${tt}: ${why[$tt]:-not supported on this hardware}"
                        for kv in "${warns[@]}"; do echo "warn=${kv}"; done
                        return 1
                    fi
                fi
                final+="${final:+,}${tt}"
            done
        else
            final="$rec"
            [[ -n "${why[vlm]:-}" && "$remote" != 1 ]] && warns+=("local VLM not offered: ${why[vlm]}")
        fi

        # The library's image encoder (OP_CORE_ENCODER). With none requested PE is chosen where it fits the engine
        # card next to the profile's models (and always with the curation tier, whose workspaces are PE);
        # where it does not fit the plan says "ask": MobileCLIP2-S2 is under Apple's research licence and the
        # installer never picks it silently.
        local curation_on=0 pe_in=0 mc_in=0 mc_need enc_need
        [[ ",$final," == *",curation,"* ]] && curation_on=1
        # An install without the curation tier runs the photo-library stages only, so the card does not size it: the
        # lean `library` profile replaces the standard and full profiles (a smaller card's profile and the footprint's
        # cap stay, and --profile wins). Its models load on first use.
        if ((curation_on == 0)) && [[ -z "$profile_ovr" && ("$profile" == standard || "$profile" == full) ]]; then
            profile=library
            gate=$(_engine_gate_gb "$profile")
        fi
        mc_need="$(mobileclip_need_gb)"
        if [[ -z "$enc_sets" ]]; then
            if ((curation_on == 1 || free[tri] >= gate + pe_need)); then
                enc_sets=pe
            elif [[ "$force" == 1 ]]; then
                enc_sets=pe
                warns+=("PE-Core does not fit GPU ${ids[tri]} (${free[tri]} GB free, needs $((gate + pe_need)) GB); forced")
            else
                enc_sets=ask
            fi
        fi
        if [[ "$enc_sets" != ask ]]; then
            [[ -n "$enc_active" ]] || { [[ "$enc_sets" == mobileclip ]] && enc_active=mobileclip || enc_active=pe; }
            [[ "$enc_sets" == pe || "$enc_sets" == both ]] && pe_in=1
            [[ "$enc_sets" == mobileclip || "$enc_sets" == both ]] && mc_in=1
            ((curation_on == 1)) && pe_in=1
            enc_need=$((gate + pe_in * pe_need + mc_in * mc_need))
            if ((enc_need > free[tri])); then
                local enc_msg
                case "$enc_sets" in
                    pe)
                        enc_msg="PE-Core does not fit GPU ${ids[tri]} (${free[tri]} GB free, needs ${enc_need} GB). To use MobileCLIP2-S2 re-run with --encoder mobileclip, which means you accept Apple's license (apple-amlr, ${MOBILECLIP_LICENCE_URL})"
                        ;;
                    both)
                        enc_msg="--encoder both: PE-Core and MobileCLIP2-S2 together need ${enc_need} GB on GPU ${ids[tri]} and it has ${free[tri]} GB free; use --encoder pe or --encoder mobileclip"
                        ;;
                    *)
                        enc_msg="the engine's models and MobileCLIP2-S2 need ${enc_need} GB on GPU ${ids[tri]} and it has ${free[tri]} GB free"
                        ;;
                esac
                if [[ "$force" != 1 ]] && { [[ "$enc_sets" == both ]] || { [[ "$enc_sets" == pe ]] && ((curation_on == 0)); }; }; then
                    echo "gpu_count=${n}"
                    _plan_placed_keys
                    echo "refuse=${enc_msg}"
                    for kv in "${warns[@]}"; do echo "warn=${kv}"; done
                    return 1
                fi
                warns+=("${enc_msg}$([[ "$force" == 1 ]] && echo '; forced')")
            fi
        fi

        if [[ ",$final," == *",vlm,"* ]] && ((single == 1 || tri == vlm)); then
            warns+=("the VLM shares GPU ${ids[vlm]} with the engine; it gets only the VRAM left after the engine and the segmenter")
        fi
        if [[ ",$final," == *",trainer,"* ]] && ((trn == vlm || trn == seg && single == 1)); then
            warns+=("training shares its GPU with the VLM/segmenter: run 'openprocessor train-mode on' before a run and 'train-mode off' after")
        fi

        local util="" total_mib=$((tot[vlm] * 1024))
        if [[ -n "$vlm_pick" ]]; then
            util="$(vlm_gpu_memory_utilization "$(vlm_catalog_field "$vlm_pick" vram_gb)" "${tot[vlm]}")"
        fi

        local allowed_ids
        allowed_ids="$(
            IFS=,
            echo "${ids[*]}"
        )"
        echo "gpu_count=${n}"
        local engine_ids="${ids[tri]}"
        if ((${#pe_extra[@]} > 0)); then
            engine_ids="$({
                echo "${ids[tri]}"
                for x in "${pe_extra[@]}"; do echo "${ids[x]}"; done
            } | sort -n | paste -sd, -)"
        fi
        echo "FRAME_ENGINE_GPU_ID=${engine_ids}"
        echo "API_GPU_ID=${ids[tri]}"
        echo "SEGMENTER_GPU_ID=${ids[seg]}"
        echo "VLM_GPU_ID=${ids[vlm]}"
        echo "EVALUATOR_GPU_ID=${ids[trn]}"
        echo "MEDIA_GPU_ID=${ids[seg]}"
        echo "VIDEO_ENGINE_0_GPU_ID=${ids[vid]}"
        echo "OP_TRAIN_GPU_ORDER=${ids[trn]}"
        echo "OP_TRAIN_DEFAULT_GPUS=${ids[trn]}"
        echo "OP_GPU_ALLOWED_IDS=${allowed_ids}"
        echo "GPU_PROFILE=${profile}"
        if [[ -n "$foot" ]]; then
            echo "FOOTPRINT=${foot}"
            echo "footprint_free_mib=${free_mib[tri]}"
        fi
        local fe_region fe_pool fe_budget fe_lanes fe_workers
        read -r fe_region fe_pool fe_budget fe_lanes fe_workers <<< "$(_frame_engine_sizes_for_profile "$profile")"
        echo "OP_FRAME_ENGINE_INPUT_MIB=${fe_region}"
        echo "OP_FRAME_ENGINE_POOL_MIB=${fe_pool}"
        echo "OP_FRAME_ENGINE_BUDGET_MIB=${fe_budget}"
        echo "OP_FRAME_ENGINE_LANES=${fe_lanes}"
        echo "OP_FRAME_ENGINE_WORKERS=${fe_workers}"
        echo "vlm_available_gb=${vlm_avail}"
        echo "VLM_GPU_TOTAL_MIB=${total_mib}"
        echo "VLM_CATALOG_ID=${vlm_pick}"
        echo "vlm_status=${vlm_status}"
        echo "VLM_GPU_MEMORY_UTILIZATION=${util}"
        echo "recommended_tiers=${rec}"
        echo "tiers=${final}"
        echo "ENCODER_SETS=${enc_sets}"
        if [[ "$enc_sets" == ask ]]; then
            echo "encoder_gpu=${ids[tri]}"
            echo "encoder_free_gb=${free[tri]}"
            echo "encoder_need_gb=$((gate + pe_need))"
        else
            echo "ENCODER=${enc_active}"
        fi
        for kv in "${warns[@]}"; do echo "warn=${kv}"; done
        return 0
    }

    # plan_get PLAN KEY -> value of KEY in recommend_plan output
    # The first match wins; no match is not an error (rc 0, nothing printed).
    plan_get() {
        local line
        while IFS= read -r line; do
            if [[ "$line" == "$2="* ]]; then
                printf '%s\n' "${line#"$2="}"
                return 0
            fi
        done <<< "$1"
        return 0
    }

    # --- 5.2 / 7 .env handling: pure-bash rewrite, value never in any argv ---
    # _env_write FILE KEY VARNAME -- writes KEY=<value of $VARNAME> atomically
    _env_write() {
        local file="$1" key="$2" __name="$3"
        local value="${!__name}" dir tmp line found=0
        [[ "$key" =~ ^[A-Z_][A-Z0-9_]*$ ]] || {
            log_error "invalid .env key: ${key}"; return 1
        }
        if [[ "$value" == *$'\n'* || "$value" == *$'\r'* ]]; then
            log_error "refusing a multi-line value for ${key}"
            return 1
        fi
        _dir_of "$file" dir || {
            log_error "invalid .env path: ${file}"; return 1
        }
        # mktemp creates the file 0600 (GNU coreutils: "read and write permissions for the current user, but no
        # permissions for the group or others", reduced only by a stricter umask), so no chmod follows.
        tmp="$(mktemp "${dir}/.env.XXXXXX")" || return 1
        if ! {
            if [[ -f "$file" ]]; then
                while IFS= read -r line || [[ -n "$line" ]]; do
                    if [[ "$line" == "${key}="* ]]; then
                        if ((found == 0)); then
                            printf '%s=%s\n' "$key" "$value"
                        fi
                        found=1
                    else
                        printf '%s\n' "$line"
                    fi
                done < "$file"
            fi
            if ((found == 0)); then
                printf '%s=%s\n' "$key" "$value"
            fi
        } > "$tmp" || ! mv -f "$tmp" "$file"; then
            rm -f "$tmp"
            return 1
        fi
    }

    # upsert_env_var FILE KEY VALUE (non-secret values only)
    upsert_env_var() {
        local __val="$3"
        _env_write "$1" "$2" __val
    }

    # _env_last_value KEY FILE... -> the value of the last line "KEY=..." over the files, in order (exact key, the
    # text after the first "="), rc 1 when no line has it. A lookup starts no process (it replaced one awk per read)
    # and reads the lines from the end; a pattern cut over the whole text (${all##*KEY=}) took bash 20 ms a lookup.
    _env_last_value() {
        local key="$1" f i
        local -a env_lines=() env_part=()
        shift
        for f in "$@"; do
            mapfile -t env_part < "$f"
            env_lines+=("${env_part[@]}")
        done
        for ((i = ${#env_lines[@]} - 1; i >= 0; i--)); do
            [[ "${env_lines[i]}" == "${key}="* ]] || continue
            printf '%s\n' "${env_lines[i]#*=}"
            return 0
        done
        return 1
    }

    # _read_env_file FILE KEY -> last value of KEY in that one file (exact key match, no regex)
    _read_env_file() {
        [[ -f "$1" ]] || return 1
        _env_last_value "$2" "$1"
    }

    # read_env_var FILE KEY -> last value of KEY. The .env of an install is read over the installer's computed values
    # (.install/managed.env beside it), the order Compose uses (`--env-file managed --env-file .env`).
    read_env_var() {
        local -a files=()
        if [[ "${1##*/}" == .env && -f "${1%/*}/.install/managed.env" ]]; then
            files+=("${1%/*}/.install/managed.env")
        fi
        [[ ! -f "$1" ]] || files+=("$1")
        ((${#files[@]} > 0)) || return 1
        _env_last_value "$2" "${files[@]}"
    }

    # The starter values the installer wrote, this run and every earlier one: a starter name lives in .env beside a
    # person's own values, so env_set_default compares .env with this record to tell the two apart. The record is the
    # "starter_values" object of .install/state.json (state_write writes it, _starter_record_load reads it back);
    # STARTER_KEYS keeps the order the names were first written in.
    declare -gA STARTER_WRITTEN=()
    declare -ga STARTER_KEYS=()
    _STARTER_RECORD_FROM=""

    # _starter_record_load -- read the record of earlier runs from STATE_FILE once per state file. Lines of the object
    # are `    "NAME": "VALUE"` with the value escaped by _json_str (a backslash and a double quote only).
    _starter_record_load() {
        local line in_block=0 key val
        [[ "$_STARTER_RECORD_FROM" != "$STATE_FILE" ]] || return 0
        _STARTER_RECORD_FROM="$STATE_FILE"
        STARTER_WRITTEN=()
        STARTER_KEYS=()
        [[ -f "$STATE_FILE" ]] || return 0
        while IFS= read -r line || [[ -n "$line" ]]; do
            if [[ "$line" == '  "starter_values": {'* ]]; then
                in_block=1
            elif ((in_block == 1)); then
                [[ "$line" == '  }'* ]] && break
                [[ "$line" =~ ^\ \ \ \ \"([^\"]+)\":\ \"(.*)\",?$ ]] || continue
                key="${BASH_REMATCH[1]}"
                val="${BASH_REMATCH[2]//\\\\/$'\x01'}"
                val="${val//\\\"/\"}"
                STARTER_WRITTEN["$key"]="${val//$'\x01'/\\}"
                STARTER_KEYS+=("$key")
            fi
        done < "$STATE_FILE"
    }

    # _starter_record_set KEY VALUE -- the installer wrote this starter value
    _starter_record_set() {
        _starter_record_load
        [[ -n "${STARTER_WRITTEN["$1"]+set}" ]] || STARTER_KEYS+=("$1")
        STARTER_WRITTEN["$1"]="$2"
    }

    # _starter_record_lines -- the "starter_values" object for state.json (nothing when no value was written)
    _starter_record_lines() {
        local key n=0 total comma
        _starter_record_load
        total=${#STARTER_KEYS[@]}
        ((total > 0)) || return 0
        echo '  "starter_values": {'
        for key in "${STARTER_KEYS[@]}"; do
            n=$((n + 1))
            comma=","
            ((n < total)) || comma=""
            echo "    $(_json_str "$key"): $(_json_str "${STARTER_WRITTEN["$key"]}")${comma}"
        done
        echo '  },'
    }

    # env_set KEY VALUE -- the installer owns this value (flags, pins, project). A name of the starter template goes to
    # .env and into the record above; any other name is computed, so it goes to .install/managed.env and a line of it
    # in .env, which would win over it, is dropped.
    env_set() {
        local rc=0
        env_is_starter_key "${OP_DIR}/env.template" "$1" || rc=$?
        case "$rc" in
            0)
                upsert_env_var "$ENV_FILE" "$1" "$2"
                _starter_record_set "$1" "$2"
                ;;
            1)
                upsert_env_var "${OP_DIR}/.install/managed.env" "$1" "$2"
                env_unset_key "$ENV_FILE" "$1" || die "could not update ${ENV_FILE}"
                ;;
            *) die "cannot read ${OP_DIR}/env.template to tell the starter settings from the computed ones" ;;
        esac
    }

    # template_get VAR KEY -- VAR = the value of KEY in ${OP_DIR}/env.template, rc 1 when the key is not there. The
    # template is a release file that does not change between install_staged runs, so one awk reads every
    # KEY=VALUE pair (the last one of a key wins, as read_env_var's program does) into a table the first time.
    # install_staged and restore_install_files drop the table when they replace files.
    declare -gA _OP_TEMPLATE=()
    _OP_TEMPLATE_FILE=""
    template_get() {
        local __tg_file="${OP_DIR}/env.template" __tg_line
        if [[ "$_OP_TEMPLATE_FILE" != "$__tg_file" ]]; then
            [[ -f "$__tg_file" ]] || return 1
            _OP_TEMPLATE=()
            while IFS= read -r __tg_line; do
                _OP_TEMPLATE["k:${__tg_line%%=*}"]="${__tg_line#*=}"
            done < <(awk '{ i = index($0, "=") } i > 1' "$__tg_file")
            _OP_TEMPLATE_FILE="$__tg_file"
        fi
        [[ -n "${_OP_TEMPLATE["k:${2}"]+set}" ]] || return 1
        printf -v "$1" '%s' "${_OP_TEMPLATE["k:${2}"]}"
    }

    # env_set_default KEY VALUE -- never overwrite a value the user set: the
    # current value of .env is kept unless it is unset, the template default, the value this installer computed last
    # time (managed.env), a starter value this installer wrote in this or an earlier run (the record above), or the
    # new one. A starter value a person changed after the installer wrote it differs from the record and is kept.
    env_set_default() {
        local key="$1" value="$2" cur tmpl managed
        _starter_record_load
        cur="$(_read_env_file "$ENV_FILE" "$key" || true)"
        template_get tmpl "$key" || tmpl=""
        managed="$(read_env_var "${OP_DIR}/.install/managed.env" "$key" || true)"
        if [[ -n "$cur" && "$cur" != "$tmpl" && "$cur" != "$managed" && "$cur" != "$value" && "$cur" != "${STARTER_WRITTEN["$key"]:-}" ]]; then
            log_info "keeping your ${key}=${cur} (installer would set ${value})"
            return 0
        fi
        env_set "$key" "$value"
    }

    # -----------------------------------------------------------------------------
    # 4.4 HuggingFace token: never in argv, logs or xtrace. The token lives in
    # the global _OP_HF_TOKEN and is only ever handed around by variable name.
    # -----------------------------------------------------------------------------
    # check_secret_file PATH LABEL -> owned by us, no group/world bits, non-empty
    check_secret_file() {
        local f="$1" label="$2" perms
        [[ -f "$f" ]] || {
            log_error "${label} not found: ${f}"; return 1
        }
        [[ -O "$f" ]] || {
            log_error "${label} must be owned by you: ${f}"; return 1
        }
        perms="$(stat -c '%a' "$f")" || return 1
        if (((8#$perms & 8#077) != 0)); then
            log_error "${label} permissions too open (${perms}); run: chmod 600 ${f}"
            return 1
        fi
        [[ -s "$f" ]] || {
            log_error "${label} is empty: ${f}"; return 1
        }
        return 0
    }

    # _normalize_token VARNAME -- strip whitespace and a pasted HF_TOKEN= prefix
    _normalize_token() {
        local __n="$1" __t="${!1}"
        __t="${__t#HF_TOKEN=}"
        __t="${__t//[[:space:]]/}"
        printf -v "$__n" '%s' "$__t"
    }

    # read_hf_token_unattended -> sets _OP_HF_TOKEN from HF_TOKEN_FILE or HF_TOKEN
    read_hf_token_unattended() {
        _OP_HF_TOKEN=""
        if [[ -n "${HF_TOKEN_FILE:-}" ]]; then
            check_secret_file "$HF_TOKEN_FILE" HF_TOKEN_FILE || return 1
            _OP_HF_TOKEN="$(< "$HF_TOKEN_FILE")" || return 1
        elif [[ -n "${HF_TOKEN:-}" ]]; then
            _OP_HF_TOKEN="$HF_TOKEN"
        fi
        _normalize_token _OP_HF_TOKEN
        [[ -n "$_OP_HF_TOKEN" ]]
    }

    # hf_token_http_code REPO -> HTTP status for REPO with _OP_HF_TOKEN
    # (000 = network error). The token goes to curl through a mode-600 header
    # file (-H @file), never argv.
    hf_token_http_code() {
        local repo="$1" hdr code
        hdr="$(
            umask 077
            mktemp
        )"
        (
            umask 077
            printf 'Authorization: Bearer %s\n' "$_OP_HF_TOKEN" > "$hdr"
        )
        code="$(curl --proto '=https' --tlsv1.2 -sS -o /dev/null -w '%{http_code}' \
            --max-time 30 -H "@${hdr}" "https://huggingface.co/api/models/${repo}" 2> /dev/null)" || true
        rm -f "$hdr"
        [[ "$code" =~ ^[0-9]{3}$ ]] || code=000
        echo "$code"
    }

    # gated_repos -> HF repos the selected tiers need access to
    gated_repos() {
        if _has_tier segmenter; then echo "facebook/sam3"; fi
        if _has_tier vlm && [[ -n "${VLM_PICK:-}" ]] \
            && [[ "$(vlm_catalog_field "$VLM_PICK" gated 2> /dev/null)" == "true" ]]; then
            vlm_catalog_field "$VLM_PICK" hf_repo
        fi
        return 0
    }

    # hf_token_path -> the file the token lives in (a secret is a file, never an .env value: plan 25 card E5;
    # containers read it through HF_TOKEN_PATH)
    hf_token_path() {
        printf '%s/secrets/huggingface/token' "$OP_DIR"
    }

    # hf_token_stored -> the stored token on stdout; 1 when there is none. A token without the hf_ prefix is
    # stored with a warning by ensure_hf_token, so it is found again here.
    hf_token_stored() {
        local f stored
        f="$(hf_token_path)"
        [[ -s "$f" ]] || return 1
        stored="$(< "$f")" || return 1
        [[ -n "$stored" ]] || return 1
        printf '%s' "$stored"
    }

    # hf_token_store VARNAME -- write the token held in VARNAME to its file (mode 600 in a 700 folder)
    hf_token_store() {
        local f
        f="$(hf_token_path)"
        (
            umask 077
            mkdir -p "$(dirname "$f")"
            # a file made by hand with wider bits must not hold the token for a moment: replace it, never write into it
            rm -f "$f"
            printf '%s' "${!1}" > "$f"
        ) || return 1
        chmod 700 "${OP_DIR}/secrets" "$(dirname "$f")" && chmod 600 "$f"
    }

    # hf_token_in_env_to_move -> 0 in a dry run when .env still holds the token 0.7.0 kept there. A dry run
    # rewrites nothing, so the upgrade has not moved it to its file yet; the value is never read.
    hf_token_in_env_to_move() {
        [[ "$OP_DRY_RUN" == 1 ]] && _retired_env_has "$ENV_FILE" HF_TOKEN
    }

    # hf_token_available -> 0 when a token can be had without prompting
    hf_token_available() {
        [[ -n "${HF_TOKEN_FILE:-}" || -n "${HF_TOKEN:-}" ]] && return 0
        hf_token_stored > /dev/null 2>&1 || hf_token_in_env_to_move
    }

    # ensure_hf_token -- only when a selected tier is gated (plan 4.4)
    ensure_hf_token() {
        local repos=() repo code attempt=0 existing
        mapfile -t repos < <(gated_repos)
        if ((${#repos[@]} == 0)); then
            log_info "no gated model in the selected tiers: no HuggingFace token needed"
            return 0
        fi
        log_step "HuggingFace token (gated: ${repos[*]})"

        _OP_HF_TOKEN=""
        if [[ "$OP_RESET_HF_TOKEN" != 1 ]] && hf_token_in_env_to_move && ! hf_token_stored > /dev/null 2>&1; then
            log_info "the HuggingFace token in .env is moved to secrets/huggingface/token by the upgrade (not checked in a dry run)"
            return 0
        fi
        existing="$(hf_token_stored || true)"
        if [[ "$OP_RESET_HF_TOKEN" != 1 && -n "$existing" ]]; then
            _OP_HF_TOKEN="$existing"
        elif [[ -n "${HF_TOKEN_FILE:-}" || -n "${HF_TOKEN:-}" ]]; then
            # An exported token is used in every mode; the prompt is only for
            # when none was given.
            read_hf_token_unattended || die "HF_TOKEN_FILE/HF_TOKEN is set but unusable (see above)" "$EXIT_TOKEN"
        elif [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable; then
            die "the ${SELECTED_TIERS// /,} tiers need a HuggingFace token: set HF_TOKEN_FILE=/path (mode 600) or HF_TOKEN" "$EXIT_TOKEN"
        fi

        while :; do
            if [[ -z "$_OP_HF_TOKEN" ]]; then
                echo "A HuggingFace Read token is needed for: ${repos[*]}"
                echo "  1. Create a Read token: https://huggingface.co/settings/tokens"
                for repo in "${repos[@]}"; do echo "  2. Accept the license at https://huggingface.co/${repo}"; done
                prompt_secret _OP_HF_TOKEN "HuggingFace token (input hidden): " "set HF_TOKEN_FILE"
                _normalize_token _OP_HF_TOKEN
                [[ -n "$_OP_HF_TOKEN" ]] || die "no token entered" "$EXIT_TOKEN"
            fi
            [[ "$_OP_HF_TOKEN" == hf_* ]] || log_warn "the token does not start with 'hf_'"
            local bad=""
            for repo in "${repos[@]}"; do
                code="$(hf_token_http_code "$repo")"
                case "$code" in
                    200) ;;
                    401 | 403)
                        bad="$repo"
                        log_error "access to ${repo} denied (HTTP ${code}): accept the license at https://huggingface.co/${repo} and check the token"
                        ;;
                    000) log_warn "could not reach huggingface.co to verify ${repo} (network error); continuing unverified" ;;
                    *) log_warn "unexpected HTTP ${code} verifying ${repo}; continuing unverified" ;;
                esac
            done
            if [[ -z "$bad" ]]; then
                break
            fi
            attempt=$((attempt + 1))
            if [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable || ((attempt >= 3)); then
                die "HuggingFace token cannot access ${bad}" "$EXIT_TOKEN"
            fi
            _OP_HF_TOKEN=""
        done

        hf_token_store _OP_HF_TOKEN || die "could not store the HuggingFace token in $(hf_token_path)" "$EXIT_TOKEN"
        _OP_HF_TOKEN=""
        log_success "HuggingFace token verified and stored in secrets/huggingface/token (mode 600)"
    }

    # install_segmenter_weights: the segmenter tier's three SAM 3 files, on the host, against pinned hashes. The SAM
    # License is shown and recorded first. The HuggingFace token stays here (the segmenter container mounts the
    # folder read-only and gets no token). OP_SEGMENTER_WEIGHTS_SOURCE names a folder or an https mirror instead.
    install_segmenter_weights() {
        _has_tier segmenter || return 0
        if [[ "$OP_SKIP_MODELS" == 1 ]]; then
            log_info "--skip-models: the SAM 3 files are not fetched; run ./openprocessor models install later"
            return 0
        fi
        local dir
        dir="$(model_cache_sam3_dir "$OP_DIR")"
        sam3_licence_notice
        if [[ -n "$(model_store_resolved)" ]]; then
            if [[ "$OP_DRY_RUN" == 1 ]]; then
                echo "DRY: check the SAM 3 files in ${dir} against their pinned hashes (the model store is not written)"
                return 0
            fi
            segmenter_weights_in_store "$dir" || die "the model store does not hold the SAM 3 files (see above)" "$EXIT_VERIFY"
            record_segmenter_licence "$OP_DIR"
            log_success "segmenter weights: ${dir} (the model store; SAM License shown and recorded in .install/sam3_licence_shown)"
            return 0
        fi
        if [[ "$OP_DRY_RUN" == 1 ]]; then
            echo "DRY: fetch the SAM 3 files into ${dir} and check them against their pinned hashes"
            return 0
        fi
        local _OP_SAM3_TOKEN
        _OP_SAM3_TOKEN="$(hf_token_stored || true)"
        fetch_segmenter_weights "$dir" "${OP_SEGMENTER_WEIGHTS_SOURCE:-$(read_env_var "$ENV_FILE" OP_SEGMENTER_WEIGHTS_SOURCE || true)}" _OP_SAM3_TOKEN \
            || die "could not install the SAM 3 files for the segmenter tier (see above); the same step by hand: set HF_TOKEN_FILE and re-run, or point OP_SEGMENTER_WEIGHTS_SOURCE at a folder that holds the three files" "$EXIT_VERIFY"
        record_segmenter_licence "$OP_DIR"
        log_success "segmenter weights: ${dir} (SAM License shown and recorded in .install/sam3_licence_shown)"
    }

    # --- 5.6 Ports ---
    PORT_DEFAULTS=(
        "FRAME_ENGINE_METRICS_PORT 4613 core"
        "API_PORT 4603 base"
        "PHONE_UPLOAD_PORT 4617 base"
        "MLFLOW_PORT 4609 trainer"
        "SEGMENTER_PORT 4611 segmenter"
        "VLM_PORT 4612 vlm"
        "PROMETHEUS_PORT 4604 monitoring"
        "GRAFANA_PORT 4605 monitoring"
        "LOKI_PORT 4606 monitoring"
        "DCGM_PORT 4610 monitoring"
        "S3_LOCAL_PORT 4614 s3local"
        "FLOWER_PORT 4615 monitoring"
        "DOCS_PORT 4616 docs"
        "VIDEO_ENGINE_0_METRICS_PORT 4618 video"
        "VIDEO_ENGINE_1_METRICS_PORT 4619 video"
        "OP_ENGINE_PORT 4620 engine_published"
    )

    # plan_ports -- pick every published port for the selected tiers, shift on
    # conflict, write them to .env
    plan_ports() {
        local entry key def tier want got taken=" " base="${OP_PORT_BASE:-}" reply
        collect_docker_ports "$OP_PROJECT" || die "docker ps failed while scanning ports" "$EXIT_DOCKER"
        for entry in "${PORT_DEFAULTS[@]}"; do
            read -r key def tier <<< "$entry"
            # the engine alone publishes its metrics and, when asked, its signed port: nothing of the product
            if _has_tier engine && [[ "$tier" != core && "$tier" != engine_published ]]; then continue; fi
            case "$tier" in
                base) ;;
                core) ;;
                monitoring) [[ "$OP_WITH_MONITORING" == 1 ]] || continue ;;
                s3local) [[ "$STORAGE_MODE" == local-s3 ]] || continue ;;
                docs) [[ -f "${OP_DIR}/deploy/compose/docker-compose.docs.yml" ]] || continue ;;
                # The video engine's image is built from a checkout, never installed from a release.
                video) [[ -f "${OP_DIR}/docker/video-engine/Dockerfile" ]] || continue ;;
                engine_published) [[ -n "$(read_env_var "$ENV_FILE" OP_ENGINE_BIND_ADDRESS || true)" ]] || continue ;;
                *) _has_tier "$tier" || continue ;;
            esac
            if [[ -n "$base" ]]; then
                want=$((base + def - 4600))
            else
                want="$(read_env_var "$ENV_FILE" "$key" || true)"
                [[ "$want" =~ ^[0-9]+$ ]] || want="$def"
            fi
            got="$(next_free_port "$want" "$taken")" || die "no free port at or above ${want} for ${key}"
            if [[ "$got" != "$want" ]]; then
                if [[ "$OP_UNATTENDED" != 1 ]] && tty_usable; then
                    prompt_line reply "Port ${want} (${key}) is in use. Use ${got} instead? [Y/n]: " "--port-base"
                    if [[ -n "$reply" && "${reply,,}" != y* ]]; then
                        die "port ${want} for ${key} is in use; re-run with --port-base N to move the block" "$EXIT_USAGE"
                    fi
                fi
                log_warn "port ${want} (${key}) is in use: using ${got}"
                env_set "$key" "$got"
            elif [[ -n "$base" ]]; then
                env_set "$key" "$got"
            else
                env_set_default "$key" "$got"
            fi
            taken+="${got} "
            TAKEN_PORTS+="${got} "
            PORTS_SUMMARY+="${key}=${got},"
        done
    }

    # --- 5.1 Project / container-name collision guards (fail closed) ---
    docker_reachable() {
        command -v docker > /dev/null 2>&1 || return 1
        docker info > /dev/null 2>&1
    }

    require_docker() {
        docker_reachable || die "cannot talk to the Docker daemon (is it running, and are you in the docker group?)" "$EXIT_DOCKER"
    }

    # check_project_owner PROJECT EXPECTED_DIR
    # rc 0: every container of PROJECT belongs to EXPECTED_DIR (or none exist)
    # rc 1: another directory owns the project; rc 2: docker could not be queried
    check_project_owner() {
        local project="$1" expected="$2" out wd
        # "<name>|<working_dir>": the name keeps a row with an empty label visible.
        if ! out="$(docker ps -a --filter "label=com.docker.compose.project=${project}" \
            --format '{{.Names}}|{{.Label "com.docker.compose.project.working_dir"}}' 2>&1)"; then
            log_error "could not list containers of project '${project}': ${out}"
            return 2
        fi
        [[ -z "$out" ]] && return 0
        while IFS= read -r wd; do
            wd="${wd#*|}"
            if [[ -z "$wd" ]]; then
                log_error "a container of compose project '${project}' has no working_dir label; cannot prove who owns it"
                return 1
            fi
            if [[ "$wd" != "$expected" ]]; then
                log_error "compose project '${project}' already belongs to ${wd}, not ${expected}"
                return 1
            fi
        done <<< "$out"
        return 0
    }

    guard_projects() {
        local rc
        if check_project_owner "$OP_PROJECT" "$OP_REAL_DIR"; then
            return 0
        else
            rc=$?
        fi
        ((rc == 2)) && die "Docker is unreachable; refusing to continue without the collision check" "$EXIT_DOCKER"
        die "project name '${OP_PROJECT}' is taken by another install: re-run with --project <another-name> (or OP_PROJECT=...)" "$EXIT_COLLISION"
    }

    # compose_config_container_names JSON -> container_name values
    compose_config_container_names() {
        printf '%s\n' "$1" | sed -n -E 's/^[[:space:]]*"container_name":[[:space:]]*"([^"]+)".*/\1/p'
    }

    # compose_config_network_names JSON -> names of the top-level networks this stack creates. A network
    # with `external: true` (a local overlay attaching a service to another project's network, such as the
    # s3local test bucket) is only joined, never created or renamed by this stack, so it is not listed.
    compose_config_network_names() {
        printf '%s\n' "$1" | awk '
        /^  "networks": \{/ { inside = 1; next }
        inside && /^  [}]/ { flush(); inside = 0 }
        inside && /^    "[^"]+": \{/ { flush(); name = ""; external = 0; have = 1; next }
        inside && /^      "name": "/ { name = $0; sub(/^      "name": "/, "", name); sub(/".*/, "", name) }
        inside && /^      "external": true/ { external = 1 }
        function flush() { if (have && !external && name != "") print name; have = 0 }
    '
    }

    # _container_owner NAME -> "<name>|<project label>" for an existing container NAME
    _container_owner() {
        docker ps -a --filter "name=^/${1}\$" --format '{{.Names}}|{{.Label "com.docker.compose.project"}}'
    }

    # assert_container_names_free NAME... -- no other project owns these names
    assert_container_names_free() {
        local n owner
        for n in "$@"; do
            [[ "$n" == "${OP_PROJECT}-"* ]] \
                || die "container name '${n}' does not start with '${OP_PROJECT}-'; COMPOSE_PROJECT_NAME is not wired" "$EXIT_COLLISION"
            owner="$(_container_owner "$n")" || die "docker ps failed checking container name ${n}" "$EXIT_DOCKER"
            owner="${owner%%$'\n'*}"
            [[ -z "$owner" ]] && continue
            owner="${owner#*|}"
            if [[ -z "$owner" ]]; then
                die "a container named '${n}' already exists and was not created by Compose; remove or rename it" "$EXIT_COLLISION"
            fi
            if [[ "$owner" != "$OP_PROJECT" ]]; then
                die "a container named '${n}' already exists and belongs to project '${owner}'" "$EXIT_COLLISION"
            fi
        done
    }

    # assert_compose_config -- before any `up`: every container is prefixed with
    # the project, the networks are <project>_op_net and <project>_engine_net (the frame
    # engine alone; a release before 0.8.0 has no such network), no name is taken.
    assert_compose_config() {
        local json names nets
        json="$(dc config --format json)" || die "compose config failed for ${OP_DIR}" "$EXIT_VERIFY"
        # No service sets container_name (Compose names containers <project>-<service>-<n>), so a
        # name is only checked when a local overlay sets one.
        mapfile -t names < <(compose_config_container_names "$json")
        ((${#names[@]} == 0)) || assert_container_names_free "${names[@]}"
        mapfile -t nets < <(compose_config_network_names "$json")
        case "${nets[*]:-}" in
            "${OP_PROJECT}_op_net" | "${OP_PROJECT}_engine_net ${OP_PROJECT}_op_net") ;;
            *) die "compose networks are '${nets[*]:-<none>}', expected '${OP_PROJECT}_op_net' and '${OP_PROJECT}_engine_net'" "$EXIT_COLLISION" ;;
        esac
        log_success "compose config: ${#names[@]} containers, all '${OP_PROJECT}-*', networks ${nets[*]}"
    }

    # --- The library's image encoder: the request, the sets built, the licence consent ---

    # --- Footprint: tiny | small | standard (plan section 7; the table is scripts/lib/footprint.sh) ---

    # footprint_host_free_mib GPUS -> free MiB of the card the engine will use: the first card of
    # --gpu-plan engine=, else the card with the most free memory.
    footprint_host_free_mib() {
        local gpus="$1" want="" id total used free best=0 named=""
        if [[ "${OP_GPU_PLAN:-}" =~ (^|,)engine=([0-9]+) ]]; then want="${BASH_REMATCH[2]}"; fi
        while read -r id total used; do
            [[ -n "${id:-}" ]] || continue
            free=$((total - used))
            ((free > best)) && best=$free
            [[ "$id" == "$want" ]] && named=$free
        done <<< "$gpus"
        echo "${named:-$best}"
    }

    # footprint_wsl_hint FOOTPRINT: under WSL2 the RAM Docker sees is the VM's limit, not the laptop's;
    # print the .wslconfig lines that give the VM what the footprint needs.
    footprint_wsl_hint() {
        grep -qi microsoft "${OP_PROC_VERSION:-/proc/version}" 2> /dev/null || return 0
        log_warn "this is a WSL2 VM, and Docker gets the VM memory, not the laptop memory. In %USERPROFILE%\\.wslconfig under [wsl2] set memory=$((($(footprint_value "$1" MIN_RAM_MIB) + 1023) / 1024))GB, then run 'wsl --shutdown' and install again"
    }

    # footprint_refuse WHY FOOTPRINT: the refusal of a host below a footprint's floors: exit 4, like a GPU plan.
    footprint_refuse() {
        log_error "$1"
        footprint_wsl_hint "$2"
        die "install refused (pass --force to install anyway)" "$EXIT_GPU"
    }

    # resolve_footprint GPUS EXISTING: FOOTPRINT, FOOTPRINT_CHANGED and FOOTPRINT_FREE_MIB. The order is the
    # flag (or OP_FOOTPRINT), else the installed one, else standard for an install made before footprints
    # existed, else `auto` on a fresh install. An explicit choice below the footprint's floors is refused
    # unless --force; standard's card floor is the plan's own 8 GB rule, so only its RAM is checked here.
    resolve_footprint() {
        local gpus="$1" existing="$2" installed requested ram why vram
        installed="$(read_env_var "$ENV_FILE" OP_FOOTPRINT || true)"
        if [[ -n "$installed" ]] && ! footprint_valid "$installed"; then
            die "OP_FOOTPRINT=${installed} in ${ENV_FILE} is not tiny, small or standard" "$EXIT_USAGE"
        fi
        requested="$FOOTPRINT_FLAG"
        [[ "$requested" != auto ]] || requested=""
        ram="$(host_memory_mb)" || die "could not read the host memory to choose a footprint"
        FOOTPRINT_FREE_MIB="$(footprint_host_free_mib "$gpus")"
        FOOTPRINT_CHANGED=0
        if [[ -n "$requested" ]]; then
            FOOTPRINT="$requested"
            # An install made before footprints existed is a standard one.
            if ((existing)) && [[ "${installed:-standard}" != "$requested" ]]; then FOOTPRINT_CHANGED=1; fi
            if [[ "$OP_FORCE" != 1 ]]; then
                vram="$FOOTPRINT_FREE_MIB"
                [[ "$FOOTPRINT" != standard ]] || vram="$(footprint_value standard MIN_FREE_VRAM_MIB)"
                why="$(footprint_fits "$FOOTPRINT" "$ram" "$vram")" || footprint_refuse "$why" "$FOOTPRINT"
            fi
        elif [[ -n "$installed" ]]; then
            FOOTPRINT="$installed"
            log_info "keeping the installed footprint: ${FOOTPRINT} (pass --footprint to change it)"
        elif ((existing)); then
            FOOTPRINT=standard
        else
            if ! FOOTPRINT="$(footprint_auto "$ram" "$FOOTPRINT_FREE_MIB")"; then
                why="$(footprint_fits tiny "$ram" "$FOOTPRINT_FREE_MIB" || true)"
                if [[ "$OP_FORCE" != 1 ]]; then
                    footprint_refuse "no footprint fits this host: ${why:-the host memory could not be read}" tiny
                fi
                FOOTPRINT=tiny
            fi
            log_info "footprint auto: ${FOOTPRINT} ($(_footprint_gib "$ram") GiB RAM for Docker, $(_footprint_gib "$FOOTPRINT_FREE_MIB") GiB free VRAM on the engine's card; --footprint changes it)"
        fi
        case "$FOOTPRINT" in
            tiny | small)
                if [[ -n "${OP_GPU_ARBITER_CONTAINERS:-}$(read_env_var "$ENV_FILE" OP_GPU_ARBITER_CONTAINERS || true)" ]]; then
                    die "OP_GPU_ARBITER_CONTAINERS is set and the ${FOOTPRINT} footprint uses the home GPU sequencer: the API would refuse to start. Remove OP_GPU_ARBITER_CONTAINERS and deploy/compose/docker-compose.gpu-arbiter.yml, or choose --footprint standard" "$EXIT_GPU"
                fi
                ;;
        esac
        # The footprint's own worker cap sizes API_WORKERS (host_sizing.sh reads OP_FOOTPRINT).
        OP_FOOTPRINT="$FOOTPRINT"
    }

    # resolve_layout EXISTING: LAYOUT. The order is the flag (or OP_LAYOUT), else the installed
    # one, else the shape an install made before layouts existed keeps (the footprint's: tiny and small are home,
    # standard is scale; the person is told how to move), else `home` on a fresh install whatever its footprint
    # (decision D1 of docs/design/v080_rust/07_deployment_layouts_plan.md). Runs after resolve_footprint: `scale`
    # needs the standard footprint (a usage error when --layout asks for it; a layout that only came from OP_LAYOUT
    # or the installed one gives way to `home`, so `footprint set tiny` on a scale install works), and the PgBouncer
    # overlay (it names api-py and jobs-beat, which home does not run) is refused on home.
    resolve_layout() {
        local existing="$1" installed requested
        installed="$(read_env_var "$ENV_FILE" OP_LAYOUT || true)"
        if [[ -n "$installed" ]] && ! layout_valid "$installed"; then
            die "OP_LAYOUT=${installed} in ${ENV_FILE} is not home or scale" "$EXIT_USAGE"
        fi
        requested="$LAYOUT_FLAG"
        [[ "$requested" != auto ]] || requested=""
        if [[ -n "$requested" ]]; then
            LAYOUT="$requested"
        elif [[ -n "$installed" ]]; then
            LAYOUT="$installed"
            log_info "keeping the installed layout: ${LAYOUT} (pass --layout to change it)"
        elif ((existing)); then
            LAYOUT="$(layout_for_footprint "$FOOTPRINT")"
            log_info "this install keeps its ${LAYOUT} layout"
            if [[ "$LAYOUT" == scale ]]; then
                log_info "./openprocessor layout set home would run the app in one container (8 containers in all instead of one per queue)"
            fi
        else
            LAYOUT=home
        fi
        if ! layout_pair_valid "$LAYOUT" "$FOOTPRINT"; then
            [[ "$LAYOUT_FLAG_EXPLICIT" != 1 ]] \
                || die "--layout scale needs the standard footprint and this install is ${FOOTPRINT}: use --layout home, or --footprint standard" "$EXIT_USAGE"
            log_info "the ${FOOTPRINT} footprint runs the home layout, not ${LAYOUT}"
            LAYOUT=home
        fi
        if [[ "$LAYOUT" == home ]] && _pgbouncer_requested; then
            die "the PgBouncer overlay names api-py and jobs-beat, services the home layout does not run (its app is one container that talks to PostgreSQL directly, and the beat's lock needs the direct host): use --layout scale, or drop the overlay" "$EXIT_USAGE"
        fi
        # The compose file list and the sizing read the layout like the footprint: the shell value wins over .env.
        OP_LAYOUT="$LAYOUT"
    }

    # _pgbouncer_requested: the PgBouncer overlay is in use (deploy/compose/docker-compose.pgbouncer.yml in COMPOSE_FILE, or
    # OP_DB_POOLER=pgbouncer in the shell or .env).
    _pgbouncer_requested() {
        [[ "${OP_DB_POOLER:-$(read_env_var "$ENV_FILE" OP_DB_POOLER || true)}" == pgbouncer ]] && return 0
        [[ "${COMPOSE_FILE:-$(read_env_var "$ENV_FILE" COMPOSE_FILE || true)}" == *docker-compose.pgbouncer.yml* ]]
    }

    # write_footprint_env: OP_FOOTPRINT and OP_LAYOUT, and the footprint's values with env_set_default, so a value
    # the user edited stays and one the installer wrote for the footprint before is replaced. The OP_HOME_* cells are
    # written on the home layout only (their `standard` cells size a home install on a large host); on scale they are
    # reset to empty. Back on standard, what a smaller footprint set is reset to the compose defaults of the
    # `standard` column; the PostgreSQL memory and API_WORKERS are sized from the host by host_sizing_defaults,
    # which runs next.
    write_footprint_env() {
        local line key cell preload=""
        env_set OP_FOOTPRINT "$FOOTPRINT"
        env_set OP_LAYOUT "$LAYOUT"
        if [[ "$FOOTPRINT" == standard ]]; then
            for key in "${FOOTPRINT_ENV_KEYS[@]}"; do
                [[ -n "$(read_env_var "${OP_DIR}/.install/managed.env" "$key" || true)" ]] || continue
                [[ "$LAYOUT" == scale || "$key" != OP_HOME_* ]] || continue # the home cells are written below
                cell="$(footprint_value standard "$key" 2> /dev/null || true)"
                [[ "$key" != OP_HOME_* ]] || cell=""
                env_set_default "$key" "$cell"
            done
        fi
        while IFS= read -r line; do
            key="${line%%=*}"
            case "$key" in
                OP_FOOTPRINT) ;;
                OP_MODEL_PRELOAD) preload="${line#*=}" ;;
                *) env_set_default "$key" "${line#*=}" ;;
            esac
        done < <(footprint_env_lines "$FOOTPRINT" "$FOOTPRINT_FREE_MIB" "$LAYOUT")
        # A card with room writes no list: a list the installer wrote before (a smaller card) is reset.
        [[ -z "$preload" && -z "$(read_env_var "${OP_DIR}/.install/managed.env" OP_MODEL_PRELOAD || true)" ]] \
            || env_set_default OP_MODEL_PRELOAD "$preload"
        if [[ "$LAYOUT" == home ]]; then
            # Compose renders one device id for the combined container (a list takes one variable), so the app side
            # shares one card: faiss and the media workers' NVDEC and NVENC follow API_GPU_ID.
            cell="$(read_env_var "$ENV_FILE" API_GPU_ID || true)"
            if [[ -n "$cell" ]]; then
                env_set_default MEDIA_GPU_ID "$cell"
                log_info "layout home: the app side shares one card, so MEDIA_GPU_ID follows API_GPU_ID (${cell}); ./openprocessor layout set scale keeps both keys"
            fi
        fi
    }

    # write_segmenter_env: where the engine and the API reach the segmenter, and when it loads its model. A value this
    # installer wrote that the tier or the footprint no longer wants is dropped, so the compose default applies again.
    write_segmenter_env() {
        local line key managed="${OP_DIR}/.install/managed.env" engine_only=0
        local -A want=()
        if _has_tier segmenter; then
            want[OP_FRAME_ENGINE_SEGMENTER]=segmenter:8001
            ! _has_tier engine || engine_only=1
            while IFS= read -r line; do
                want["${line%%=*}"]="${line#*=}"
            done < <(footprint_segmenter_env_lines "$FOOTPRINT" "$engine_only")
            # The API's /models/status sam3 row and the segmenter leg read this (#113); an engine install has no API.
            ((engine_only)) || env_set_default OP_SEGMENTER_URL http://segmenter:8000
        fi
        for key in OP_FRAME_ENGINE_SEGMENTER SEGMENTER_LOAD SEGMENTER_IDLE_UNLOAD_S; do
            if [[ -n "${want[$key]:-}" ]]; then
                env_set_default "$key" "${want[$key]}"
            elif [[ -n "$(read_env_var "$managed" "$key" || true)" ]]; then
                env_unset_key "$managed" "$key" || die "could not update ${managed}"
            fi
        done
    }

    # footprint_plan_line PLAN: the "  FOOT ..." line of the printed plan and the "  LAYOUT ..." line under it;
    # nothing when the plan has no footprint.
    footprint_plan_line() {
        local plan="$1" name workers
        name="$(plan_get "$plan" FOOTPRINT)"
        [[ -n "$name" ]] || return 0
        workers="$(footprint_api_workers "$name" "${LAYOUT:-}" || echo '?')"
        if [[ "${LAYOUT:-}" == home ]]; then
            printf '  FOOT %s: bulk worker %s + fast %s, API %s workers, engine preload %s, idle unload %s s\n' \
                "$name" "$(footprint_value "$name" OP_HOME_BULK_CONCURRENCY)" "$(footprint_value "$name" OP_HOME_FAST_CONCURRENCY)" \
                "$workers" "$(footprint_preload_summary "$(plan_get "$plan" footprint_free_mib)")" \
                "$(footprint_value "$name" OP_MODEL_IDLE_UNLOAD_S)"
        else
            printf '  FOOT %s: API up to %s workers\n' "$name" "$workers"
        fi
        [[ -z "${LAYOUT:-}" ]] || printf '  %s\n' "$(layout_line "$LAYOUT")"
    }

    # footprint_preload_summary FREE_MIB -> what the engine loads at start on a card with FREE_MIB free.
    footprint_preload_summary() {
        if (($1 >= SMALL_MIN_FREE_MIB)); then echo "the library ingest set"; else echo "the text encoder alone"; fi
    }

    # encoder_sets_union A B -> the engine sets built when A was installed and B is now asked for: the
    # same one, else both (an encoder's models stay exported once built and load on demand).
    encoder_sets_union() {
        if [[ -z "$1" ]]; then echo "$2"; elif [[ -z "$2" || "$1" == "$2" ]]; then echo "$1"; else echo both; fi
    }

    # resolve_encoder_request: ENC_CURRENT (the encoder serving now: OP_CORE_ENCODER from the environment, else
    # the install's .env), ENC_REQUEST (the sets asked for: --encoder, else the current one, else none) and
    # ENC_ACTIVE (the one that serves; --encoder both serves --serve, else keeps the current one, else pe). An encoder already in
    # the environment or .env counts as chosen, MobileCLIP's licence included.
    resolve_encoder_request() {
        ENC_CURRENT="${OP_CORE_ENCODER:-$(read_env_var "$ENV_FILE" OP_CORE_ENCODER || true)}"
        case "$ENC_CURRENT" in
            "" | pe | mobileclip) ;;
            *) die "OP_CORE_ENCODER=${ENC_CURRENT}: not one of pe, mobileclip" "$EXIT_USAGE" ;;
        esac
        ENC_REQUEST="${ENCODER_FLAG:-$ENC_CURRENT}"
        case "$ENCODER_FLAG" in
            both) ENC_ACTIVE="${SERVE_FLAG:-${ENC_CURRENT:-pe}}" ;;
            "") ENC_ACTIVE="$ENC_CURRENT" ;;
            *) ENC_ACTIVE="$ENCODER_FLAG" ;;
        esac
    }

    # require_mobileclip_consent PLAN: the plan said "ask" (PE does not fit and no --encoder was given). Prints
    # the licence words and takes the typed word `accept`; --yes and --unattended are no consent (exit 9).
    require_mobileclip_consent() {
        local plan="$1" words reply
        words="MobileCLIP2-S2 is published by Apple under its research license (apple-amlr, ${MOBILECLIP_LICENCE_URL}). It may be used for research, not in a commercial product. PE-Core, the default, is Apache-2.0. PE-Core does not fit GPU $(plan_get "$plan" encoder_gpu) ($(plan_get "$plan" encoder_free_gb) GB free, needs $(plan_get "$plan" encoder_need_gb) GB). To use MobileCLIP2-S2 re-run with --encoder mobileclip, which means you accept Apple's license."
        printf '%s\n' "$words" >&2
        if [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable; then
            die "no library encoder fits this GPU without the MobileCLIP2-S2 license: pass --encoder mobileclip to accept it (--yes is not consent)" "$EXIT_CONSENT"
        fi
        prompt_line reply "Type 'accept' to use MobileCLIP2-S2: " "--encoder mobileclip"
        [[ "$reply" == accept ]] || die "license not accepted; nothing was installed (re-run with a larger GPU, or --encoder mobileclip to accept it)" "$EXIT_CONSENT"
    }

    # --- The video tier: NVIDIA's licence, the image built on this machine, the media roots ---

    # video_engine_image: the image the engine runs (OP_VIDEO_ENGINE_IMAGE of .env, else docker-compose.yml's
    # default tag); it is built here, never pulled. Defined in the installer, not the library, because a rollback
    # pulls images with the running installer while the restored library may be older.
    video_engine_image() {
        local v
        v="$(read_env_var "$ENV_FILE" OP_VIDEO_ENGINE_IMAGE 2> /dev/null || true)"
        echo "${v:-openprocessor-video-engine:local}"
    }

    # video_engine_licence_words: what the person accepts before the engine image is built on this machine.
    video_engine_licence_words() {
        cat << 'WORDS'
The video engine is built on NVIDIA's DeepStream container image, which is under NVIDIA's own license
(the DeepStream container license and SDK supplement), not under OpenProcessor's. That license governs
redistribution, so OpenProcessor never publishes this image: it is built here, on your machine, from
NVIDIA's pinned image (ghcr.io/nvidia/deepstream), and stays here. Two terms to know: you may not
publish benchmark results of DeepStream without NVIDIA's written permission, and the DeepStream parts
may not be placed under an open-source license. Read the license in the image, and in
docs/research/video_engine.md of the source, before you accept. The build downloads about 10 GB.
WORDS
    }

    # video_tier_drop: leave the video tier out of SELECTED_TIERS.
    video_tier_drop() {
        local t kept=()
        for t in $SELECTED_TIERS; do [[ "$t" == video ]] || kept+=("$t"); done
        SELECTED_TIERS="${kept[*]}"
    }

    # video_licence_gate: the video engine image is built here from NVIDIA's DeepStream container and never
    # published. Without a recorded acceptance (.install/deepstream_licence_accepted), --accept-deepstream-licence
    # or the typed word `accept` is needed; no acceptance leaves the tier off with a message, never fails the
    # install (--all and the "Everything" choice name the tier too).
    video_licence_gate() {
        _has_tier video || return 0
        local marker="${OP_DIR}/.install/deepstream_licence_accepted" reply=""
        if [[ "$OP_ACCEPT_DEEPSTREAM_LICENCE" != 1 && ! -f "$marker" ]]; then
            if [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable; then
                log_warn "video tier left off: it builds its engine image from NVIDIA's DeepStream container on this machine, and that needs your acceptance of NVIDIA's license. Re-run with --accept-deepstream-licence (or OP_ACCEPT_DEEPSTREAM_LICENCE=1) to add it"
                video_tier_drop
                return 0
            fi
            video_engine_licence_words >&2
            prompt_line reply "Type 'accept' to build the video engine here (anything else leaves video analysis off): " "--accept-deepstream-licence"
            if [[ "$reply" != accept ]]; then
                log_warn "video tier left off: the DeepStream license was not accepted. Videos are registered and played, but not analyzed; re-run with --tiers ...,video to add it later"
                video_tier_drop
                return 0
            fi
        fi
        (
            umask 077
            date -u +%Y-%m-%dT%H:%M:%SZ > "$marker"
        )
    }

    # build_video_engine_image: `docker build` of the engine from the sources the release ships, tagged as the
    # image compose runs (never pulled, never pushed). The layer cache makes a repeat run quick.
    build_video_engine_image() {
        _has_tier video || return 0
        local image
        image="$(video_engine_image)"
        [[ -f "${OP_DIR}/docker/video-engine/Dockerfile" && -d "${OP_DIR}/engine/video_engine" ]] \
            || die "this install has no video engine sources (docker/video-engine, engine/video_engine): install a release that ships them" "$EXIT_VERIFY"
        log_step "Video engine image (built here from NVIDIA's DeepStream container; about 10 GB, a few minutes)"
        (cd "$OP_DIR" && docker_mut build -f docker/video-engine/Dockerfile \
            --build-context engine_src=engine/video_engine --target runtime -t "$image" docker/video-engine) \
            || die "building the video engine image failed; the same step by hand: cd ${OP_REAL_DIR} && docker build -f docker/video-engine/Dockerfile --build-context engine_src=engine/video_engine --target runtime -t ${image} docker/video-engine" "$EXIT_DOCKER"
    }

    # video_models_ready: the detectors' manifest (pytorch_models/video/manifest.json under the model cache) exists.
    video_models_ready() {
        [[ -f "$(model_cache_weights_dir "$OP_DIR")/video/manifest.json" ]]
    }

    # --- 7. Security: bind address and external VLM consent ---
    LINK_REACH_SENTENCE="Anyone who holds a share link you make can open it from wherever this address is reachable."
    require_bind_consent() {
        local addr="$1" reply
        is_loopback_ipv4 "$addr" && return 0
        log_warn "$LINK_REACH_SENTENCE"
        if [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable; then
            [[ "${OP_ALLOW_PUBLIC_BIND:-0}" == 1 ]] && return 0
            die "binding to ${addr} publishes every service beyond this computer; unattended installs must also set OP_ALLOW_PUBLIC_BIND=1" "$EXIT_CONSENT"
        fi
        log_warn "Binding to ${addr} publishes every service beyond this computer. The API asks people to sign in; the frame engine, the monitoring tools and the other side services have no login."
        log_warn "Docker-published ports bypass ufw/firewalld."
        log_warn "Put a reverse proxy with auth in front (see SECURITY.md)."
        prompt_line reply "Type 'expose' to continue: " "OP_ALLOW_PUBLIC_BIND=1"
        [[ "$reply" == "expose" ]] || die "bind address not confirmed" "$EXIT_CONSENT"
    }

    # --- Where the product keeps its own files: --storage local|bucket|local-s3 ---
    STORAGE_MODE=local
    STORAGE_LOCAL_URL=file:///data/store
    STORAGE_LOCAL_S3_URL=s3://openprocessor
    STORAGE_LOCAL_S3_ENDPOINT=http://s3-local:9000

    # validate_storage_flags: the options that need no install state (called by parse_args).
    validate_storage_flags() {
        local f
        if [[ -n "$STORAGE_FLAG" && ! "$STORAGE_FLAG" =~ ^(local|bucket|local-s3)$ ]]; then
            die "--storage must be local, bucket or local-s3" "$EXIT_USAGE"
        fi
        if [[ "$STORAGE_FLAG" != bucket ]]; then
            for f in "$STORAGE_URL_FLAG" "$STORAGE_ENDPOINT_FLAG" "$STORAGE_KEY_ID_FILE" "$STORAGE_SECRET_FILE"; do
                [[ -z "$f" ]] || die "--storage-url, --storage-endpoint and the key file options go only with --storage bucket" "$EXIT_USAGE"
            done
            return 0
        fi
        [[ "$STORAGE_URL_FLAG" =~ ^s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$ ]] \
            || die "--storage bucket needs --storage-url s3://<bucket> (the bucket name only, no path)" "$EXIT_USAGE"
        if [[ -n "$STORAGE_ENDPOINT_FLAG" ]] && ! url_host "$STORAGE_ENDPOINT_FLAG" > /dev/null; then
            die "--storage-endpoint must be an http(s) URL (got '${STORAGE_ENDPOINT_FLAG}')" "$EXIT_USAGE"
        fi
        if [[ -n "$STORAGE_KEY_ID_FILE" && -z "$STORAGE_SECRET_FILE" ]] || [[ -z "$STORAGE_KEY_ID_FILE" && -n "$STORAGE_SECRET_FILE" ]]; then
            die "give both --storage-access-key-id-file and --storage-secret-key-file, or neither (an instance role)" "$EXIT_USAGE"
        fi
        if [[ -n "$STORAGE_KEY_ID_FILE" ]]; then
            check_secret_file "$STORAGE_KEY_ID_FILE" "--storage-access-key-id-file" || exit "$EXIT_USAGE"
            check_secret_file "$STORAGE_SECRET_FILE" "--storage-secret-key-file" || exit "$EXIT_USAGE"
        fi
    }

    # storage_installed_mode -> local | bucket | local-s3, read from the install's .env
    storage_installed_mode() {
        local url endpoint
        url="$(read_env_var "$ENV_FILE" OP_STORAGE_URL || true)"
        endpoint="$(read_env_var "$ENV_FILE" OP_STORAGE_S3_ENDPOINT || true)"
        if [[ "$url" != s3://* ]]; then
            echo local
        elif [[ "$endpoint" == "$STORAGE_LOCAL_S3_ENDPOINT" ]]; then
            echo local-s3
        else
            echo bucket
        fi
    }

    # require_http_storage_consent ENDPOINT: a plain http:// S3 endpoint sends the photos unencrypted.
    require_http_storage_consent() {
        local reply
        [[ "$1" == http://* ]] || return 0
        if [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable; then
            [[ "${OP_ALLOW_HTTP_STORAGE:-0}" == 1 ]] && return 0
            die "--storage-endpoint ${1} is plain http: the photos would cross the network unencrypted; unattended installs must also set OP_ALLOW_HTTP_STORAGE=1" "$EXIT_CONSENT"
        fi
        log_warn "The storage endpoint ${1} is plain http: the photos cross the network unencrypted."
        prompt_line reply "Type 'http' to continue: " "OP_ALLOW_HTTP_STORAGE=1"
        [[ "$reply" == http ]] || die "plain http storage endpoint not confirmed" "$EXIT_CONSENT"
    }

    # _storage_set KEY VALUE: one .env line of the choice, printed on a dry run.
    _storage_set() {
        env_set "$1" "$2"
        [[ "$OP_DRY_RUN" != 1 ]] || echo "DRY: set ${1}=${2}"
    }

    # storage_resolve EXISTING: the one choice, made at install and kept after (STORAGE_MODE), and its
    # .env lines. An installed product keeps its storage: a different choice is refused.
    storage_resolve() {
        local existing="$1" installed endpoint=""
        installed="$(storage_installed_mode)"
        if ((existing)); then
            if [[ -n "$STORAGE_FLAG" && "$STORAGE_FLAG" != "$installed" ]] \
                || [[ "$STORAGE_FLAG" == bucket && "$STORAGE_URL_FLAG" != "$(read_env_var "$ENV_FILE" OP_STORAGE_URL || true)" ]]; then
                die "the storage of an installed product cannot be switched by the installer; to put a local store into a bucket run ./openprocessor storage move --to s3://<bucket>; for any other change export your datasets, install fresh, import them" "$EXIT_USAGE"
            fi
            STORAGE_MODE="$installed"
        else
            STORAGE_MODE="${STORAGE_FLAG:-local}"
        fi
        ((! existing)) || [[ -n "$STORAGE_FLAG" ]] || {
            log_info "storage: ${STORAGE_MODE} (kept)"; return 0
        }
        case "$STORAGE_MODE" in
            local)
                _storage_set OP_STORAGE_URL "$STORAGE_LOCAL_URL"
                ;;
            bucket)
                endpoint="$STORAGE_ENDPOINT_FLAG"
                # an address the install has on record is not blanked by a run that leaves the option out
                [[ -n "$endpoint" ]] || ((! existing)) || endpoint="$(read_env_var "$ENV_FILE" OP_STORAGE_S3_ENDPOINT || true)"
                require_http_storage_consent "$endpoint"
                _storage_set OP_STORAGE_URL "$STORAGE_URL_FLAG"
                _storage_set OP_STORAGE_S3_ENDPOINT "$endpoint"
                _storage_set OP_STORAGE_S3_ALLOW_HTTP "$([[ "$endpoint" == http://* ]] && echo true || echo false)"
                ;;
            local-s3)
                _storage_set OP_STORAGE_URL "$STORAGE_LOCAL_S3_URL"
                _storage_set OP_STORAGE_S3_ENDPOINT "$STORAGE_LOCAL_S3_ENDPOINT"
                _storage_set OP_STORAGE_S3_ALLOW_HTTP true
                ;;
        esac
        log_info "storage: ${STORAGE_MODE}"
    }

    # --- Direct upload to the bucket: --upload-direct, --s3-public-endpoint ---
    # Both are settings of the storage choice: OP_UPLOAD_DIRECT (src/config/direct_upload.py refuses the start
    # when it is on without a bucket) and OP_STORAGE_S3_PUBLIC_ENDPOINT, the S3 address the browser signs for.

    # validate_upload_direct_flags: the options that need no install state (called by parse_args).
    validate_upload_direct_flags() {
        if [[ -n "$S3_PUBLIC_ENDPOINT_FLAG" ]]; then
            url_host "$S3_PUBLIC_ENDPOINT_FLAG" > /dev/null \
                || die "--s3-public-endpoint must be an http(s) URL (got '${S3_PUBLIC_ENDPOINT_FLAG}')" "$EXIT_USAGE"
            [[ "$UPLOAD_DIRECT_FLAG" != off ]] \
                || die "--s3-public-endpoint is the address of a direct upload and cannot go with --no-upload-direct" "$EXIT_USAGE"
        fi
        if [[ "$UPLOAD_DIRECT_FLAG" == on && "$STORAGE_FLAG" == local ]]; then
            die "--upload-direct needs a bucket: use --storage bucket or --storage local-s3 (local folders have nothing to send photos to)" "$EXIT_USAGE"
        fi
    }

    # upload_direct_on -> 0 when direct upload will be on: the flag, else what .env holds.
    upload_direct_on() {
        case "$UPLOAD_DIRECT_FLAG" in
            on) return 0 ;;
            off) return 1 ;;
        esac
        [[ "$(read_env_var "$ENV_FILE" OP_UPLOAD_DIRECT 2> /dev/null || true)" =~ ^([Tt]rue|1|[Yy]es|[Oo]n)$ ]]
    }

    # _storage_allows_http -> 0 when the product runs with OP_STORAGE_S3_ALLOW_HTTP=true (a plain http
    # public endpoint is refused by the API without it).
    _storage_allows_http() {
        case "$STORAGE_MODE" in
            local-s3) return 0 ;;
            bucket)
                # storage_resolve has written it, from the option or from the address on record
                [[ "$STORAGE_ENDPOINT_FLAG" == http://* || "$(read_env_var "$ENV_FILE" OP_STORAGE_S3_ALLOW_HTTP 2> /dev/null || true)" == true ]]
                ;;
            *) return 1 ;;
        esac
    }

    # upload_direct_resolve: after storage_resolve (STORAGE_MODE is known). Refuses a direct upload the storage
    # cannot serve with one sentence, before anything is written; then writes the flags' .env lines.
    upload_direct_resolve() {
        if [[ "$STORAGE_MODE" == local ]] && upload_direct_on; then
            die "direct upload needs a bucket and this install keeps its files in local folders (run ./openprocessor storage move --to s3://<bucket> first, or install fresh with --storage bucket or --storage local-s3)" "$EXIT_USAGE"
        fi
        if [[ -n "$S3_PUBLIC_ENDPOINT_FLAG" ]]; then
            upload_direct_on || die "--s3-public-endpoint goes with direct upload: add --upload-direct" "$EXIT_USAGE"
            if [[ "$S3_PUBLIC_ENDPOINT_FLAG" == [Hh][Tt][Tt][Pp]://* ]]; then
                _storage_allows_http \
                    || die "--s3-public-endpoint ${S3_PUBLIC_ENDPOINT_FLAG} is plain http but the storage endpoint is not: use an https:// address" "$EXIT_USAGE"
                if [[ "$STORAGE_MODE" != local-s3 ]] || ! is_private_url "$S3_PUBLIC_ENDPOINT_FLAG"; then
                    require_http_storage_consent "$S3_PUBLIC_ENDPOINT_FLAG"
                fi
            fi
            _storage_set OP_STORAGE_S3_PUBLIC_ENDPOINT "$S3_PUBLIC_ENDPOINT_FLAG"
        fi
        case "$UPLOAD_DIRECT_FLAG" in
            on)
                _storage_set OP_UPLOAD_DIRECT true
                log_info "direct upload: on. The bucket's CORS rule must allow your frontend's origin (INSTALLATION.md, Where the product keeps its own files)"
                ;;
            off) _storage_set OP_UPLOAD_DIRECT false ;;
        esac
    }

    # upload_direct_default_endpoint: after plan_ports. The local S3 server is published on the bind address
    # at S3_LOCAL_PORT, which is the address the browser reaches (the CORS rule the s3local profile sets
    # names the frontend's loopback origins); a bucket needs none, its own endpoint is signed.
    upload_direct_default_endpoint() {
        local port host
        [[ "$STORAGE_MODE" == local-s3 && -z "$S3_PUBLIC_ENDPOINT_FLAG" ]] || return 0
        upload_direct_on || return 0
        [[ "$PORTS_SUMMARY" =~ S3_LOCAL_PORT=([0-9]+) ]] || return 0
        port="${BASH_REMATCH[1]}"
        host="$(_health_host)"
        env_set_default OP_STORAGE_S3_PUBLIC_ENDPOINT "http://${host}:${port}"
        [[ "$OP_DRY_RUN" != 1 ]] || echo "DRY: set OP_STORAGE_S3_PUBLIC_ENDPOINT=http://${host}:${port}"
    }

    # _storage_put_secret FILE VALUE: a credential file at mode 600; the value never reaches argv or a log.
    _storage_put_secret() {
        (
            umask 077
            printf '%s' "$2" > "$1"
        ) || return 1
        chmod 600 "$1"
    }

    # _storage_fill_random FILE LENGTH: random letters and digits (the s3-local setup service refuses ':', '@'
    # and '/'), only into a file that is still empty, so a re-run never rotates a key.
    _storage_fill_random() {
        [[ -s "$1" ]] && return 0
        _storage_put_secret "$1" "$(head -c 1024 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | cut -c1-"$2")"
    }

    # storage_write_secrets: after ensure_control_plane_secrets made the empty files. A bucket's key files
    # are copied in; the local S3 server gets random root and application keys.
    storage_write_secrets() {
        local sdir="${OP_DIR}/secrets"
        case "$STORAGE_MODE" in
            bucket)
                [[ -z "$STORAGE_KEY_ID_FILE" ]] && return 0
                _storage_put_secret "${sdir}/storage_s3/access_key_id" "$(< "$STORAGE_KEY_ID_FILE")" \
                    || die "could not write the bucket keys under ${sdir}/storage_s3"
                _storage_put_secret "${sdir}/storage_s3/secret_access_key" "$(< "$STORAGE_SECRET_FILE")" \
                    || die "could not write the bucket keys under ${sdir}/storage_s3"
                [[ "$OP_DRY_RUN" != 1 ]] || echo "DRY: write secrets/storage_s3/access_key_id and secret_access_key (mode 600)"
                ;;
            local-s3)
                local spec
                for spec in storage_s3_local/root_user:16 storage_s3_local/root_password:32 \
                    storage_s3/access_key_id:20 storage_s3/secret_access_key:40; do
                    _storage_fill_random "${sdir}/${spec%:*}" "${spec#*:}" \
                        || die "could not make the local S3 server keys under ${sdir}"
                done
                [[ "$OP_DRY_RUN" != 1 ]] || echo "DRY: make random keys in secrets/storage_s3_local and secrets/storage_s3 (mode 600)"
                ;;
        esac
    }

    # url_host URL -> the real host (after any userinfo), lower-cased
    url_host() {
        local url="$1" rest authority host
        [[ "$url" =~ ^[Hh][Tt][Tt][Pp][Ss]?://(.*)$ ]] || return 1
        rest="${BASH_REMATCH[1]}"
        authority="${rest%%[/?#]*}"
        authority="${authority##*@}"
        if [[ "$authority" == \[* ]]; then
            host="${authority#\[}"
            host="${host%%\]*}"
        else
            host="${authority%%:*}"
        fi
        [[ -n "$host" ]] || return 1
        echo "${host,,}"
    }

    # is_private_url URL -- literal private IPv4, loopback, localhost or
    # host.docker.internal only. Every DNS name is external, and so is any URL
    # with userinfo ("http://127.0.0.1@evil.example" connects to evil.example).
    is_private_url() {
        local url="$1" rest authority host a b
        [[ "$url" =~ ^[Hh][Tt][Tt][Pp][Ss]?://(.*)$ ]] || return 1
        rest="${BASH_REMATCH[1]}"
        authority="${rest%%[/?#]*}"
        [[ "$authority" == *@* ]] && return 1
        host="$(url_host "$url")" || return 1
        case "$host" in
            localhost | host.docker.internal) return 0 ;;
        esac
        is_ipv4 "$host" || return 1
        IFS=. read -r a b _ _ <<< "$host"
        ((a == 127 || a == 10)) && return 0
        ((a == 192 && b == 168)) && return 0
        ((a == 172 && b >= 16 && b <= 31)) && return 0
        return 1
    }

    require_external_vlm_consent() {
        local url="$1" reply
        is_private_url "$url" && return 0
        if [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable; then
            [[ "${OP_ALLOW_EXTERNAL_VLM:-0}" == 1 ]] && return 0
            die "--vlm-remote ${url} is outside private address space (crops would leave this host); unattended installs must set OP_ALLOW_EXTERNAL_VLM=1" "$EXIT_CONSENT"
        fi
        log_warn "This VLM endpoint is outside private address space: crops leave this host."
        prompt_line reply "Type 'external' to continue: " "OP_ALLOW_EXTERNAL_VLM=1"
        [[ "$reply" == "external" ]] || die "external VLM not confirmed" "$EXIT_CONSENT"
    }

    # --- 3.2 Images: images.lock digests, or an explicit tag for local-only builds ---
    _lock_line_valid() {
        [[ "$1" =~ ^[a-z0-9_-]+=[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9._-]+)?@sha256:[0-9a-f]{64}$ && "$1" != *:latest@* ]]
    }

    # lock_value LOCK KEY -> image ref for KEY
    # The lock is a short list of image references, so a bash loop beats starting awk; the first match wins.
    lock_value() {
        local line
        [[ -r "$1" ]] || return 2
        while IFS= read -r line || [[ -n "$line" ]]; do
            if [[ "${line%%=*}" == "$2" ]]; then
                printf '%s\n' "${line:${#2}+1}"
                return 0
            fi
        done < "$1"
        return 0
    }

    # validate_images_lock LOCK -- every entry digest-pinned, none :latest
    validate_images_lock() {
        local lock="$1" line bad=0
        while IFS= read -r line; do
            [[ -z "$line" || "$line" == \#* ]] && continue
            if ! _lock_line_valid "$line"; then
                if [[ "$line" =~ @sha256:0+dev[0-9]+$ ]]; then
                    log_error "images.lock still has a development placeholder digest (${line%%=*}): this checkout is not a release. Install a published release (--version vX.Y.Z), or build the images locally and pass --image-tag <tag>."
                else
                    log_error "images.lock entry is not a digest-pinned, non-latest image: ${line}"
                fi
                bad=1
            fi
        done < "$lock"
        return "$bad"
    }

    # check_lock_repos LOCK -- every key the table knows must name the repo
    # scripts/lib/image_keys.sh names for it (build images under
    # OP_IMAGE_NAMESPACE). Catches a release-script mix-up; the lock's own
    # integrity comes from SHA256SUMS, and neither is an authenticity check.
    check_lock_repos() {
        local lock="$1" line key ref repo want kind bad=0
        while IFS= read -r line; do
            [[ -z "$line" || "$line" == \#* ]] && continue
            key="${line%%=*}"
            kind="$(image_key_field "$key" kind 2> /dev/null)" || continue
            ref="${line#*=}"
            repo="${ref%%@*}"
            [[ "${repo##*/}" == *:* ]] && repo="${repo%:*}"
            if [[ "$kind" == build ]]; then
                want="${OP_IMAGE_NAMESPACE}/$(image_key_field "$key" image)"
            else
                want="$(image_key_field "$key" source)"
                [[ "${want##*/}" == *:* ]] && want="${want%:*}"
            fi
            if [[ "$repo" != "$want" ]]; then
                log_error "images.lock '${key}' names ${repo}, not ${want} (scripts/lib/image_keys.sh). This is an integrity check against a release-script mistake, not a signature check; the release is inconsistent, so nothing was pulled."
                bad=1
            fi
        done < "$lock"
        return "$bad"
    }

    # apply_image_pins -- lock mode: every images.lock key (scripts/lib/image_keys.sh,
    # the table the release script writes from) is written to its *_IMAGE var,
    # third-party images included. Tag mode: OP_IMAGE_REPO/TAG for our images,
    # and any valid third-party pins the lock does carry.
    apply_image_pins() {
        local lock="${OP_DIR}/images.lock" key envk ref vkey
        PINNED_IMAGES=()
        if [[ -f "$lock" ]]; then
            check_lock_repos "$lock" || die "images.lock does not match scripts/lib/image_keys.sh" "$EXIT_VERIFY"
        fi
        if [[ "$IMAGE_MODE" == lock ]]; then
            validate_images_lock "$lock" \
                || die "images.lock is not fully digest-pinned; this release cannot be installed reproducibly (for a local build use --image-tag)" "$EXIT_VERIFY"
            for key in $(image_keys build); do
                ref="$(lock_value "$lock" "$key")"
                [[ -n "$ref" ]] || die "images.lock has no '${key}' entry" "$EXIT_VERIFY"
                env_set "$(image_key_field "$key" env)" "$ref"
                PINNED_IMAGES+=("$ref")
            done
            env_set OP_IMAGE_TAG ""
        else
            log_warn "UNPINNED install: images run by tag ${OP_IMAGE_REPO}/*:${OP_IMAGE_TAG}; digests are recorded, not verified against images.lock"
            env_set OP_IMAGE_REPO "$OP_IMAGE_REPO"
            env_set OP_IMAGE_TAG "$OP_IMAGE_TAG"
            for key in $(image_keys build); do
                env_set "$(image_key_field "$key" env)" ""
            done
        fi
        for key in $(image_keys third); do
            envk="$(image_key_field "$key" env)"
            [[ "$envk" == VLM_IMAGE ]] && continue
            ref="$(lock_value "$lock" "$key" || true)"
            if _lock_line_valid "${key}=${ref}"; then
                env_set "$envk" "$ref"
                PINNED_IMAGES+=("$ref")
            elif [[ "$IMAGE_MODE" == lock ]]; then
                die "images.lock has no digest-pinned '${key}' entry (third-party images are pinned too)" "$EXIT_VERIFY"
            fi
        done
        if _has_tier vlm && [[ -n "${VLM_PICK:-}" ]]; then
            vkey="$(vlm_catalog_field "$VLM_PICK" vllm_image_key)"
            ref="$(lock_value "$lock" "$vkey" || true)"
            if _lock_line_valid "${vkey}=${ref}"; then
                env_set VLM_IMAGE "$ref"
                PINNED_IMAGES+=("$ref")
            elif [[ "$IMAGE_MODE" == lock ]]; then
                die "images.lock has no digest-pinned '${vkey}' entry for the ${VLM_PICK} VLM" "$EXIT_VERIFY"
            else
                log_warn "images.lock has no usable '${vkey}' digest; the vlm service keeps the compose default image"
            fi
        fi
    }

    # image_repo_digests REF -> RepoDigests of a local image (one per line)
    image_repo_digests() {
        docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$1" 2> /dev/null
    }

    # pull_images -- pull every image of the active services that is missing
    pull_images() {
        local images=() img missing=() out
        out="$(compose_image_refs)" || die "compose config --images failed"
        mapfile -t images <<< "$out"
        # The video engine's image is built on this machine (build_video_engine_image): never pulled, never in images.lock.
        mapfile -t images < <(printf '%s\n' "${images[@]}" | grep -vxF -- "$(video_engine_image)" || true)
        ACTIVE_IMAGES=("${images[@]}")
        for img in "${images[@]}"; do
            [[ -z "$img" ]] && continue
            if docker image inspect "$img" > /dev/null 2>&1; then
                continue
            fi
            missing+=("$img")
        done
        if ((${#missing[@]} == 0)); then
            log_info "all ${#images[@]} images are already present"
            return 0
        fi
        log_info "pulling ${#missing[@]} image(s); the images carry the CUDA libraries and are large"
        for img in "${missing[@]}"; do
            if [[ "$IMAGE_MODE" == tag && "$RESOLVED_MODE" != branch && "$img" == "${OP_IMAGE_REPO}/openprocessor"*":${OP_IMAGE_TAG}" ]]; then
                die "${img} is not present locally: --image-tag runs local builds only and never pulls an unpinned image (build it, or install a release)" "$EXIT_VERIFY"
            fi
            if ! docker_mut pull "$img"; then
                if [[ "$IMAGE_MODE" == tag ]]; then
                    die "image ${img} is neither local nor pullable (no images built for this tag/commit?)" "$EXIT_VERIFY"
                fi
                die "pull failed: ${img}" "$EXIT_VERIFY"
            fi
        done
    }

    # verify_image_digests -- lock mode: every image the active services run
    # must be one images.lock pins, and its RepoDigests must contain exactly
    # that digest. Tag mode: record image IDs.
    verify_image_digests() {
        local ref repo digest p pinned
        IMAGE_DIGESTS=()
        if [[ "$IMAGE_MODE" == lock ]]; then
            for ref in "${ACTIVE_IMAGES[@]}"; do
                [[ -z "$ref" ]] && continue
                pinned=0
                for p in "${PINNED_IMAGES[@]}"; do [[ "$p" == "$ref" ]] && pinned=1; done
                if ((pinned == 0)); then
                    die "service image ${ref} is not pinned by images.lock" "$EXIT_VERIFY"
                fi
                repo="${ref%@*}"
                [[ "${repo##*/}" == *:* ]] && repo="${repo%:*}"
                digest="${ref##*@}"
                if [[ "$OP_DRY_RUN" == 1 ]] && ! docker image inspect "$ref" > /dev/null 2>&1; then
                    echo "DRY: verify ${repo}@${digest} after pull"
                    continue
                fi
                local pulled_digests
                pulled_digests="$(image_repo_digests "$ref")" || true
                if ! grep -qxF "${repo}@${digest}" <<< "$pulled_digests"; then
                    die "image digest mismatch for ${ref}: the pulled image is not the one images.lock pins" "$EXIT_VERIFY"
                fi
                IMAGE_DIGESTS+=("${repo}@${digest}")
            done
            [[ "$OP_DRY_RUN" == 1 ]] || log_success "all ${#IMAGE_DIGESTS[@]} pinned image digests verified"
        else
            local img
            for img in openprocessor openprocessor-server openprocessor-export openprocessor-frame-engine; do
                ref="${OP_IMAGE_REPO}/${img}:${OP_IMAGE_TAG}"
                digest="$(docker image inspect --format '{{.Id}}' "$ref" 2> /dev/null || true)"
                [[ -n "$digest" ]] && IMAGE_DIGESTS+=("${ref}=${digest}")
            done
        fi
    }

    # gpu_container_probe ID... -- a real container sees each planned GPU
    gpu_container_probe() {
        local id img
        img="$(read_env_var "$ENV_FILE" OP_FRAME_ENGINE_IMAGE || true)"
        [[ -n "$img" ]] || img="${OP_IMAGE_REPO}/openprocessor-frame-engine:${OP_IMAGE_TAG}"
        for id in "$@"; do
            if [[ "$OP_DRY_RUN" == 1 ]]; then
                echo "DRY: docker run --rm --gpus device=${id} --entrypoint nvidia-smi ${img} -L"
                continue
            fi
            if ! docker run --rm --gpus "device=${id}" --entrypoint nvidia-smi "$img" -L > /dev/null; then
                die "a container cannot see GPU ${id}: install/fix the NVIDIA Container Toolkit (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)" "$EXIT_GPU"
            fi
        done
    }

    # --- 5.2 State (.install/state.json, mode 600, atomic) ---
    _json_str() {
        local s="$1"
        s="${s//\\/\\\\}"
        s="${s//\"/\\\"}"
        printf '"%s"' "$s"
    }

    state_get() {
        [[ -f "$STATE_FILE" ]] || return 1
        sed -n -E "s/^  \"$1\": \"([^\"]*)\",?\$/\\1/p" "$STATE_FILE" | head -n1
    }

    # installed_gb <install dir>: whole GB already held by the install's model, data and cache
    # dirs (and a database volume kept under it). A slow or failed du counts as 0: no credit.
    # pytorch_models is 0.7.0's weights folder, still there until the upgrade moves it into cache/.
    installed_gb() {
        local d total_kib=0 kib
        for d in models pytorch_models data cache db pgdata; do
            [[ -d "${1}/${d}" ]] || continue
            kib="$(timeout 60 du -sk "${1}/${d}" 2> /dev/null | cut -f1)" || kib=""
            [[ "$kib" =~ ^[0-9]+$ ]] && total_kib=$((total_kib + kib))
        done
        echo $((total_kib / 1024 / 1024))
    }

    # _state_upgrade_lines -- the record of an upgrade that is not finished, as state.json lines (none when no
    # upgrade is in progress): the version and image tag the database schema belongs to, and the backup taken
    # before the first file changed. state_write keeps them; state_mark_upgrade adds them; state_clear_upgrade
    # drops them once the new release has migrated the database and passed its health check.
    _state_upgrade_lines() {
        [[ -n "${UPGRADE_BACKUP:-}" ]] || return 0
        echo "  \"upgrade_from_version\": $(_json_str "${UPGRADE_FROM_VERSION:-}"),"
        echo "  \"upgrade_from_image_tag\": $(_json_str "${UPGRADE_FROM_IMAGE_TAG:-}"),"
        echo "  \"upgrade_backup\": $(_json_str "$UPGRADE_BACKUP"),"
    }

    # state_mark_upgrade FROM_VERSION FROM_IMAGE_TAG BACKUP -- recorded in the state file of the install as it
    # stands (still the old version's), right after the backup is whole and before any file changes: a stop
    # from here on is an upgrade in progress. BACKUP is relative to the install dir (backups/<timestamp>).
    state_mark_upgrade() {
        local tmp line
        UPGRADE_FROM_VERSION="$1"
        UPGRADE_FROM_IMAGE_TAG="$2"
        UPGRADE_BACKUP="$3"
        tmp="$(mktemp "${OP_DIR}/.install/state.XXXXXX")"
        while IFS= read -r line; do
            [[ "$line" == '  "groups": {'* ]] && _state_upgrade_lines
            printf '%s\n' "$line"
        done < "$STATE_FILE" > "$tmp"
        mv -f "$tmp" "$STATE_FILE"
    }

    # state_clear_upgrade -- the upgrade is done: db-migrate ran and the health check passed. The backup stays in
    # backups/ as the way back; it is no longer the one this install resumes from.
    state_clear_upgrade() {
        UPGRADE_FROM_VERSION=""
        UPGRADE_FROM_IMAGE_TAG=""
        UPGRADE_BACKUP=""
        state_write
    }

    state_write() {
        local tmp groups="" g st secs first=1
        if [[ -f "${OP_DIR}/.install/groups.tsv" ]]; then
            while IFS=$'\t' read -r g st secs; do
                if ((first == 0)); then groups+=","; fi
                [[ "$secs" =~ ^[0-9]+$ ]] || secs=0
                groups+=$'\n'"    $(_json_str "$g"): {\"status\": $(_json_str "$st"), \"seconds\": ${secs}}"
                first=0
            done < "${OP_DIR}/.install/groups.tsv"
        fi
        tmp="$(mktemp "${OP_DIR}/.install/state.XXXXXX")"
        {
            echo "{"
            echo "  \"schema\": \"1\","
            echo "  \"version\": $(_json_str "${INSTALL_REF:-}"),"
            echo "  \"mode\": $(_json_str "${RESOLVED_MODE:-}"),"
            echo "  \"image_mode\": $(_json_str "${IMAGE_MODE:-}"),"
            echo "  \"image_tag\": $(_json_str "${OP_IMAGE_TAG:-}"),"
            echo "  \"project\": $(_json_str "$OP_PROJECT"),"
            echo "  \"install_dir\": $(_json_str "$OP_REAL_DIR"),"
            echo "  \"installed_at\": $(_json_str "${INSTALLED_AT:-}"),"
            echo "  \"updated_at\": $(_json_str "$(date -u +%Y-%m-%dT%H:%M:%SZ)"),"
            echo "  \"footprint\": $(_json_str "${FOOTPRINT:-}"),"
            echo "  \"layout\": $(_json_str "${LAYOUT:-}"),"
            echo "  \"tiers\": $(_json_str "${SELECTED_TIERS:-}"),"
            echo "  \"encoders\": $(_json_str "${ENCODER_SETS_INSTALLED:-$(state_get encoders || true)}"),"
            echo "  \"with_monitoring\": $(_json_str "${OP_WITH_MONITORING:-0}"),"
            echo "  \"gpu_plan\": $(_json_str "${GPU_PLAN_SUMMARY:-}"),"
            echo "  \"ports\": $(_json_str "${PORTS_SUMMARY%,}"),"
            echo "  \"image_digests\": $(_json_str "$(
                IFS=' '
                echo "${IMAGE_DIGESTS[*]:-}"
            )"),"
            echo "  \"health\": $(_json_str "${HEALTH_RESULT:-not-run}"),"
            _state_upgrade_lines
            _starter_record_lines
            echo "  \"groups\": {${groups}"
            echo "  }"
            echo "}"
        } > "$tmp"
        mv -f "$tmp" "$STATE_FILE"
    }

    # --- 7. Cropwright tier (the `cropwright` profile of the main compose project) ---
    setup_cropwright() {
        local port
        # An installed port is what people open and what OP_PUBLIC_URL names, so an upgrade never
        # moves it, with or without --port-base. A new install takes the 5184 slot of the block whose
        # base is 4600, so --port-base N puts it at N + 584.
        port="$(read_env_var "${OP_DIR}/.env" OP_CROPWRIGHT_PORT || true)"
        if [[ ! "$port" =~ ^[0-9]+$ ]]; then
            port=$((${OP_PORT_BASE:-4600} + 5184 - 4600))
        fi
        port="$(next_free_port "$port" "${TAKEN_PORTS}")" || die "no free port for Cropwright"
        OP_CROPWRIGHT_PORT="$port"
        env_set OP_CROPWRIGHT_PORT "$port"
        env_set OP_CROPWRIGHT_BIND_ADDRESS "$OP_CROPWRIGHT_BIND"
        # A backend published beyond this computer has its own consent and prompts (resolve_public_url and
        # resolve_certificate); the web app alone on the LAN gets its certificate and https address here.
        if [[ "$OP_DRY_RUN" != 1 ]] && is_loopback_ipv4 "$OP_BIND_ADDRESS"; then
            configure_lan_access "$OP_DIR" "$OP_CROPWRIGHT_BIND" "$port" || die "could not set up the web app's address and certificate" "$EXIT_VERIFY"
        fi

        # Check what Compose will really do with the cropwright service: the
        # published host IP must be the chosen one, and the image the pinned one.
        local json hosts
        json="$(dc config --format json)" || die "compose config failed for Cropwright"
        # awk reads all of it (no `exit` at the first match): the JSON of a full install is far past the pipe buffer,
        # and an awk that quits early kills printf with SIGPIPE, which pipefail turns into exit 141.
        hosts="$(printf '%s\n' "$json" | awk '/"cropwright": \{/ {on=1} on && !seen && /"host_ip":/ {gsub(/.*"host_ip": *"|".*/, ""); print; seen=1}')"
        # A port without a host IP is published on every interface.
        [[ -z "$hosts" ]] && hosts="0.0.0.0"
        if [[ "$hosts" != "$OP_CROPWRIGHT_BIND" ]]; then
            die "the cropwright service would publish on '${hosts}', not ${OP_CROPWRIGHT_BIND} (its compose entry must honor OP_CROPWRIGHT_BIND_ADDRESS)" "$EXIT_VERIFY"
        fi
        log_success "Cropwright configured on ${OP_CROPWRIGHT_BIND}:${OP_CROPWRIGHT_PORT}"
    }

    # --- 7.1 Loopback origins ---
    # set_loopback_ports -- the API accepts sign-in and writes from http://127.0.0.1:<port> only for the
    # ports of OP_LOOPBACK_PORTS (default 4603,5184). The ports chosen here (a conflict or --port-base
    # moves them) are the API's and, with the cropwright tier, Cropwright's; a value the user set stays.
    set_loopback_ports() {
        local api cw ports
        api="$(read_env_var "$ENV_FILE" API_PORT || true)"
        [[ "$api" =~ ^[0-9]+$ ]] || api=4603
        ports="$api"
        if _has_tier cropwright; then
            cw="$(read_env_var "$ENV_FILE" OP_CROPWRIGHT_PORT || true)"
            [[ "$cw" =~ ^[0-9]+$ ]] || cw=5184
            ports+=",${cw}"
        fi
        env_set_default OP_LOOPBACK_PORTS "$ports"
    }

    # --- 6.1 Health ---
    _health_host() {
        if [[ "$OP_BIND_ADDRESS" == 0.0.0.0 ]]; then echo 127.0.0.1; else echo "$OP_BIND_ADDRESS"; fi
    }

    # The readiness the front reports to a client on the docker network (GET /ready, a public route: docs at
    # src/routers/health.py). Standard library only: the api-py runtime image has no OpenCV or NumPy, and
    # the inference routes need an API key the installer does not hold. A 503 names the services that are down.
    _API_PROBE_PY='
import json, sys, urllib.error, urllib.request
base = sys.argv[1]
try:
    with urllib.request.urlopen(base + "/ready", timeout=60) as r:
        code, raw = r.status, r.read()
except urllib.error.HTTPError as e:
    code, raw = e.code, e.read()
except Exception as e:
    print(f"/ready: {e}")
    sys.exit(1)
try:
    body = json.loads(raw or b"{}")
except ValueError:
    body = {}
down = [n for n, v in (body.get("services") or {}).items() if isinstance(v, dict) and v.get("ok") is False]
status = body.get("status")
if code == 200 and status == "ready":
    print("the API answers /ready: ready")
    sys.exit(0)
print("/ready: HTTP " + str(code) + ", status " + str(status) + (", not ok: " + " ".join(down) if down else ""))
sys.exit(1)
'

    # run_health -- every check in plan 6.1 for the selected tiers
    run_health() {
        local h p vp m fails=() vlm_repo
        h="$(_health_host)"
        HEALTH_RESULT="not-run"
        if [[ "$OP_DRY_RUN" == 1 || "$OP_NO_START" == 1 ]]; then
            log_info "health checks skipped: nothing was started"
            return 0
        fi
        log_step "Health"
        if _has_tier engine; then
            engine_tier_run_health
            return
        fi
        p="$(read_env_var "$ENV_FILE" API_PORT)"
        local api_rc=0
        # Models still loading (a first start, an upgrade right after one) are waited for first, with
        # progress (its readiness covers the required models).
        if [[ "$OP_SKIP_MODELS" != 1 ]]; then
            api_ready_wait "http://${h}:${p}" "${OP_READY_TIMEOUT:-$API_READY_DEFAULT_TIMEOUT_S}" || api_rc=$?
        fi
        if [[ "$OP_SKIP_MODELS" != 1 ]] && ! dc exec -T frame-engine op-frame-engine health > /dev/null 2>&1; then
            fails+=("the frame engine is not ready: ./openprocessor logs frame-engine")
        fi
        # The VLM loads for minutes on a cold start: wait for it before the verdict below.
        if _has_tier vlm; then
            vp="$(read_env_var "$ENV_FILE" VLM_PORT)"
            vlm_repo="$(read_env_var "$ENV_FILE" VLM_MODEL)"
            if wait_http "http://${h}:${vp}/health" 1200 '' -fsS '' vlm \
                && wait_http "http://${h}:${vp}/v1/models" 60 '"id":"local-vlm"' -fsS '' vlm \
                && wait_http "http://${h}:${vp}/v1/models" 5 "\"root\":\"${vlm_repo}\""; then
                :
            else
                fails+=("vlm not serving local-vlm (${vlm_repo}): ./openprocessor logs vlm")
            fi
        fi
        if [[ "$OP_SKIP_MODELS" == 1 ]]; then
            # Without its models (--skip-models) /ready is 503 by design; its body still shows the database is up.
            wait_http "http://${h}:${p}/ready" 240 '"database":{"ok":true' -sS \
                && log_warn "API is up but not ready (expected without the model weights: --skip-models)" \
                || fails+=("API /ready not ready: ./openprocessor logs api-py")
        elif ((api_rc == 2 && ${_API_READY_ENGINE_DOWN:-0})); then
            fails+=("the frame engine did not answer within the wait (OP_READY_TIMEOUT): ./openprocessor logs frame-engine, then ./openprocessor start")
        elif ((api_rc == 2)); then
            fails+=("API still loading its models after the wait (OP_READY_TIMEOUT): ./openprocessor status; it keeps loading, run ./openprocessor start to wait again")
        elif ((api_rc != 0)); then
            fails+=("API not ready, a model cannot load or nothing is loading it: ./openprocessor models repair; ./openprocessor logs frame-engine")
        else
            if ! dc_py_exec "$OP_DIR" python -c "$_API_PROBE_PY" "http://api:8000"; then
                fails+=("the API is not ready from inside the docker network: ./openprocessor logs api-py")
            fi
        fi
        if _has_tier segmenter; then
            # Its own healthcheck, not `loaded`: one set to load on demand is healthy while it holds no model.
            compose_wait_healthy 600 segmenter || fails+=("segmenter not ready: ./openprocessor logs segmenter")
        fi
        if _has_tier trainer; then
            p="$(read_env_var "$ENV_FILE" MLFLOW_PORT)"
            wait_http "http://${h}:${p}/health" 180 '' -fsS '' curation-mlflow || fails+=("mlflow not healthy: ./openprocessor logs curation-mlflow")
        fi
        if _has_tier cropwright; then
            verify_cropwright "$h"
        fi
        if [[ "$OP_WITH_MONITORING" == 1 ]]; then
            local unreadable
            # awk, not head: head quits after three lines and kills find with SIGPIPE under pipefail
            unreadable="$(find "${OP_DIR}/monitoring" \( -type f ! -perm -o=r \) -o \( -type d ! -perm -o=rx \) 2> /dev/null | awk 'NR <= 3')"
            [[ -z "$unreadable" ]] || fails+=("monitoring config not readable by the container users: ${unreadable//$'\n'/ }")
            p="$(read_env_var "$ENV_FILE" PROMETHEUS_PORT)"
            wait_http "http://${h}:${p}/api/v1/status/config" 120 'job_name:frame-engine' \
                || fails+=("prometheus did not load monitoring/prometheus.yml: ./openprocessor logs prometheus")
            p="$(read_env_var "$ENV_FILE" LOKI_PORT)"
            wait_http "http://${h}:${p}/ready" 180 || fails+=("loki not ready (config not loaded?): ./openprocessor logs loki")
            p="$(read_env_var "$ENV_FILE" GRAFANA_PORT)"
            if ! wait_http "http://${h}:${p}/api/health" 120; then
                fails+=("grafana not healthy: ./openprocessor logs grafana")
            elif
                grafana_logs="$(dc logs --no-color --tail 500 grafana 2> /dev/null)" || true
                grep -qiE 'permission denied|failed to provision|failed to read' <<< "$grafana_logs"
            then
                fails+=("grafana could not load its provisioning files: ./openprocessor logs grafana")
            fi
        fi
        if [[ -n "${OP_VLM_URL:-}" ]]; then
            log_warn "remote VLM registered; its endpoint probe needs the model-selection API (not in this release): check with ./openprocessor health"
        fi
        if ((${#fails[@]} > 0)); then
            HEALTH_RESULT="failed"
            _OP_STEP_RESULT=failed
            for m in "${fails[@]}"; do log_error "health: ${m}"; done
            return 1
        fi
        HEALTH_RESULT="ok"
        log_success "all health checks passed"
    }

    # --- 5.3 Uninstall / purge ---
    require_purge_confirmation() {
        local project="$1" what="$2" envvar="$3" reply
        if [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable; then
            [[ "${!envvar:-}" == "$project" ]] && return 0
            die "unattended ${what} requires ${envvar}=${project}" "$EXIT_CONSENT"
        fi
        prompt_line reply "Type the project name (${project}) to confirm ${what}: " "${envvar}=${project}"
        [[ "$reply" == "$project" ]] || die "${what} not confirmed" "$EXIT_CONSENT"
    }

    # assert_purgeable_dir DIR -- an installer-managed dir that is not / or ~ or
    # a top-level system path
    assert_purgeable_dir() {
        local real
        real="$(realpath -e "$1")" || die "install dir does not exist: $1"
        case "$real" in
            / | /bin | /boot | /dev | /etc | /home | /lib | /lib64 | /media | /mnt | /opt | /proc | /root | /run | /sbin | /srv | /sys | /tmp | /usr | /var)
                die "refusing to purge a system directory: ${real}"
                ;;
        esac
        [[ "$real" == "$(realpath -m "$HOME")" ]] && die "refusing to purge your home directory"
        [[ "$real" =~ ^/[^/]+/.+ ]] || die "refusing to purge a top-level directory: ${real}"
        [[ -f "${real}/.install/state.json" ]] \
            || die "${real} has no .install/state.json: not an installer-managed directory, nothing purged"
    }

    # purge_data_paths INSTALL_DIR -> the real paths --purge-data deletes. Only
    # models/ pytorch_models/ (0.7.0's weights folder, until an upgrade moves it into cache/)
    # cache/ data/ that are real directories inside the install dir; a symlink or anything
    # resolving outside is never listed.
    # OP_SOURCE_ROOT_HOST is read from the install's .env, resolved against the
    # install dir, and reported as kept when it points outside the purged dirs.
    purge_data_paths() {
        local dir="$1" root d real src
        root="$(realpath -e "$dir")" || return 1
        for d in models pytorch_models cache data; do
            [[ -e "${root}/${d}" || -L "${root}/${d}" ]] || continue
            if [[ -L "${root}/${d}" ]]; then
                log_warn "not purging ${root}/${d}: it is a symlink" >&2
                continue
            fi
            real="$(realpath -e "${root}/${d}")" || continue
            case "$real" in
                "${root}"/*) echo "$real" ;;
                *) log_warn "not purging ${root}/${d}: resolves outside the install dir" >&2 ;;
            esac
        done
        src="$(read_env_var "${root}/.env" OP_SOURCE_ROOT_HOST 2> /dev/null || true)"
        if [[ -n "$src" ]]; then
            [[ "$src" == /* ]] || src="${root}/${src}"
            real="$(realpath -m "$src")"
            case "$real" in
                "${root}/data" | "${root}/data"/*) ;;
                *) log_info "keeping OP_SOURCE_ROOT_HOST (${real}): outside the purged directories" >&2 ;;
            esac
        fi
        return 0
    }

    # _tree_has_foreign_files DIR -> 0 when something under DIR is not ours
    # (e.g. chowned to the container uid 1000 on a host where we are not 1000)
    _tree_has_foreign_files() {
        [[ -n "$(find "$1" ! -user "$(id -u)" -print -quit 2> /dev/null)" ]]
    }

    safe_rm_tree() {
        local p="$1" img
        if [[ "$OP_DRY_RUN" == 1 ]]; then
            echo "DRY: rm -rf --one-file-system -- ${p}"
            return 0
        fi
        if _tree_has_foreign_files "$p"; then
            # Files owned by the container user: delete them the way they were
            # created, from a container, scoped to this one directory.
            img="$(installed_api_image)"
            docker run --rm --user 0 --entrypoint rm -v "$(dirname "$p"):/purge" "$img" \
                -rf --one-file-system -- "/purge/$(basename "$p")" \
                || die "could not delete ${p} (it holds files owned by the container user)"
            return 0
        fi
        rm -rf --one-file-system -- "$p"
    }

    # require_owned_install -- the dir holds .install/state.json written by this
    # installer for this dir, and its project matches .env. Everything that
    # changes an existing install (uninstall, purge, rollback, repair, upgrade)
    # goes through this.
    require_owned_install() {
        local sp sd envp
        [[ -f "$STATE_FILE" ]] \
            || die "${OP_REAL_DIR} has no .install/state.json: not an install made by this installer; nothing was changed" "$EXIT_COLLISION"
        sp="$(state_get project || true)"
        sd="$(state_get install_dir || true)"
        envp="$(read_env_var "$ENV_FILE" COMPOSE_PROJECT_NAME || true)"
        [[ -n "$sp" && "$sd" == "$OP_REAL_DIR" ]] \
            || die "${OP_REAL_DIR}/.install/state.json records another install (${sd:-no dir}); nothing was changed$(moved_state_says_moved "$sd" && echo ". $(moved_hint "$sd" "$OP_REAL_DIR")")" "$EXIT_COLLISION"
        [[ -z "$envp" || "$envp" == "$sp" ]] \
            || die "project mismatch: .env says '${envp}', .install/state.json says '${sp}'; nothing was changed" "$EXIT_COLLISION"
        if [[ -n "$_OP_PROJECT_FLAG" && "$_OP_PROJECT_FLAG" != "$sp" ]]; then
            die "--project ${_OP_PROJECT_FLAG} does not match this install's project '${sp}'" "$EXIT_USAGE"
        fi
        OP_PROJECT="$sp"
    }

    # require_destructive_consent WHAT -- a prompt on a terminal, or an explicit
    # --yes/--unattended. A missing terminal on its own is never consent.
    require_destructive_consent() {
        local what="$1"
        [[ "$OP_ASSUME_YES" == 1 ]] && return 0
        if tty_usable; then
            confirm_yes "${what}?" "--yes" || die "cancelled" "$EXIT_CONSENT"
            return 0
        fi
        die "${what} needs confirmation, and there is no terminal: re-run with --yes (or --unattended)" "$EXIT_CONSENT"
    }

    # hand_back_model_cache -- the `vlm` service writes its hub cache as root, and the others as uid 1000:
    # give the cache folders to the installing user through a container, so removing them needs no sudo.
    hand_back_model_cache() {
        local root img d
        local -a dirs=()
        root="$(model_cache_resolved)"
        [[ -n "$root" ]] || root="${OP_REAL_DIR}/cache"
        for d in huggingface vllm pytorch_models tensorrt_timing sam3; do
            [[ -d "${root}/${d}" && ! -L "${root}/${d}" ]] && dirs+=("/d/${d}")
        done
        ((${#dirs[@]})) || return 0
        img="$(installed_api_image)"
        docker_mut run --rm --user 0 -v "${root}:/d" --entrypoint chown "$img" -R "$(id -u):$(id -g)" "${dirs[@]}" \
            || log_warn "could not hand ${root} back to you; removing it may need root"
    }

    # installed_api_image -- the API image this install runs
    installed_api_image() {
        local img
        img="$(read_env_var "$ENV_FILE" OP_API_IMAGE || true)"
        [[ -n "$img" ]] || img="$(read_env_var "$ENV_FILE" OP_IMAGE_REPO || echo "$OP_IMAGE_NAMESPACE")/openprocessor:$(read_env_var "$ENV_FILE" OP_IMAGE_TAG || true)"
        echo "$img"
    }

    do_uninstall() {
        [[ -d "$OP_DIR" ]] || die "no install at ${OP_DIR}"
        require_owned_install
        load_compose_files_lib "$OP_DIR"
        require_docker
        guard_projects

        local purge_any=0 paths=() vols=() containers=()
        [[ "$OP_PURGE_VOLUMES" == 1 || "$OP_PURGE_DATA" == 1 ]] && purge_any=1
        if ((purge_any)); then assert_purgeable_dir "$OP_DIR"; fi

        log_step "Uninstall plan for project ${OP_PROJECT} (${OP_DIR})"
        local listing
        listing="$(docker ps -a --filter "label=com.docker.compose.project=${OP_PROJECT}" --format '{{.Names}}')" \
            || die "docker ps failed" "$EXIT_DOCKER"
        mapfile -t containers <<< "$listing"
        echo "containers to remove: ${containers[*]:-<none>}"
        if [[ "$OP_PURGE_VOLUMES" == 1 ]]; then
            listing="$(docker volume ls --filter "label=com.docker.compose.project=${OP_PROJECT}" --format '{{.Name}}')" \
                || die "docker volume ls failed" "$EXIT_DOCKER"
            mapfile -t vols <<< "$listing"
            echo "volumes to delete: ${vols[*]:-<none>}"
        fi
        if [[ "$OP_PURGE_DATA" == 1 ]]; then
            mapfile -t paths < <(purge_data_paths "$OP_DIR")
            echo "directories to delete: ${paths[*]:-<none>}"
        fi
        require_destructive_consent "Stop and remove the containers of ${OP_PROJECT}"
        if ((purge_any)); then
            require_purge_confirmation "$OP_PROJECT" "the purge" OP_CONFIRM_PURGE
        fi

        if [[ "$OP_PURGE_VOLUMES" == 1 ]]; then
            dc --profile '*' down --remove-orphans -v || die "compose down -v failed" # all profiles: opt-in containers too
        else
            dc --profile '*' down --remove-orphans || die "compose down failed"
        fi
        hand_back_model_cache

        local p
        for p in "${paths[@]}"; do
            safe_rm_tree "$p"
        done
        if [[ "$OP_PURGE_DATA" == 1 && -d "${OP_DIR}/secrets" && ! -L "${OP_DIR}/secrets" ]]; then
            echo "secrets/ holds VLM API keys: it is deleted only with a separate confirmation"
            local ok=0 reply
            if [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable; then
                [[ "${OP_CONFIRM_PURGE_SECRETS:-}" == "$OP_PROJECT" ]] && ok=1
            else
                prompt_line reply "Also delete ${OP_DIR}/secrets? Type the project name to confirm: " "OP_CONFIRM_PURGE_SECRETS"
                [[ "$reply" == "$OP_PROJECT" ]] && ok=1
            fi
            if ((ok)); then safe_rm_tree "$(realpath -e "${OP_DIR}/secrets")"; else log_info "kept ${OP_DIR}/secrets"; fi
        fi
        if [[ "$OP_REMOVE_IMAGES" == 1 ]]; then
            remove_install_images
        fi
        if [[ "$OP_DRY_RUN" == 1 ]]; then
            log_info "dry-run: nothing was stopped or deleted"
        else
            log_success "uninstalled project ${OP_PROJECT}; the install dir keeps .env, the release files and anything not purged"
            local data_kept
            data_kept="$(read_env_var "$ENV_FILE" OP_DATA_DIR || true)"
            [[ -z "$data_kept" || ! -d "${data_kept}/postgres" ]] \
                || log_info "kept the data folder ${data_kept} with the database and the photos: no option of this command deletes it"
        fi
    }

    # remove_install_images -- only images pinned by this install's images.lock
    # (or its tag), and only when no container at all still uses them
    remove_install_images() {
        local ref users refs=()
        if [[ -f "${OP_DIR}/images.lock" ]]; then
            while IFS= read -r ref; do
                [[ -z "$ref" || "$ref" == \#* ]] && continue
                _lock_line_valid "$ref" && refs+=("${ref#*=}")
            done < "${OP_DIR}/images.lock"
        fi
        for ref in "${refs[@]}"; do
            docker image inspect "$ref" > /dev/null 2>&1 || continue
            users="$(docker ps -a --filter "ancestor=${ref}" --format '{{.Names}}')" || die "docker ps failed" "$EXIT_DOCKER"
            if [[ -n "$users" ]]; then
                log_info "keeping ${ref}: still used by ${users//$'\n'/ }"
                continue
            fi
            docker_mut rmi "$ref" || log_warn "could not remove ${ref}"
        done
    }

    # --- 5.2 Rollback ---
    do_rollback() {
        require_owned_install
        local newest="" env_project rel current b bver
        # The newest backup of a DIFFERENT version: a same-version re-run or
        # `openprocessor upgrade` also backs up, and rolling back to that would
        # land on the version already installed. With no older version on
        # record, the newest backup (a config rollback) is used.
        current="$(state_get version || true)"
        while IFS= read -r b; do
            [[ -z "$newest" ]] && newest="$b"
            bver="$(STATE_FILE="${b}/.install/state.json" state_get version || true)"
            if [[ -n "$current" && -n "$bver" && "$bver" != "$current" ]]; then
                newest="$b"
                log_info "rolling back to the previous version ${bver} (installed: ${current}); skipping same-version backups"
                break
            fi
        done < <(find "${OP_DIR}/backups" -mindepth 1 -maxdepth 1 -type d 2> /dev/null | sort -r || true)
        [[ -n "$newest" ]] || die "no backups/ entry to roll back to"
        env_project="$(read_env_var "${newest}/.env" COMPOSE_PROJECT_NAME || true)"
        [[ "$env_project" == "$OP_PROJECT" ]] || die "backup ${newest} belongs to project '${env_project:-none}', not '${OP_PROJECT}'" "$EXIT_COLLISION"
        require_docker
        guard_projects

        log_step "Rollback to $(basename "$newest")"
        echo "restores: $(cd "$newest" && find . -type f | sed 's#^\./##' | tr '\n' ' ')"
        require_destructive_consent "Restore these files and restart ${OP_PROJECT}"
        local undo k
        undo="${OP_DIR}/.install/rollback-undo/$(date -u +%Y%m%dT%H%M%SZ)"
        if [[ "$OP_DRY_RUN" == 1 ]]; then
            echo "DRY: restore ${newest} into ${OP_DIR} (current files saved to ${undo})"
            return 0
        fi
        # Load this installer's library before the restore swaps scripts/lib/ for the older release's; never re-source after it.
        # shellcheck source=scripts/lib/image_keys.sh
        source "${OP_DIR}/scripts/lib/image_keys.sh"
        load_compose_files_lib "$OP_DIR"
        mkdir -p "$undo"
        chmod 700 "${OP_DIR}/.install/rollback-undo" "$undo"
        restore_install_files "$newest" "$undo" || die "could not restore ${newest}; the files it replaced are kept in ${undo}"

        IMAGE_MODE=lock
        if [[ -z "$(read_env_var "$ENV_FILE" OP_FRAME_ENGINE_IMAGE || true)" ]]; then
            IMAGE_MODE=tag
            OP_IMAGE_REPO="$(read_env_var "$ENV_FILE" OP_IMAGE_REPO || echo "$OP_IMAGE_NAMESPACE")"
            OP_IMAGE_TAG="$(read_env_var "$ENV_FILE" OP_IMAGE_TAG || true)"
        fi
        PINNED_IMAGES=()
        while IFS='=' read -r k rel; do [[ "$k" == *_IMAGE && -n "$rel" ]] && PINNED_IMAGES+=("$rel"); done < <(cat -- "${OP_DIR}/.install/managed.env" "$ENV_FILE" 2> /dev/null)
        assert_compose_config
        pull_images
        if [[ "$IMAGE_MODE" == lock ]]; then
            validate_images_lock "${OP_DIR}/images.lock" || die "restored images.lock is not digest-pinned" "$EXIT_VERIFY"
        fi
        verify_image_digests
        if [[ "$OP_NO_START" == 1 ]]; then
            log_info "--no-start: nothing was restarted"
        else
            compose_stop_inactive "$OP_DIR" || die "could not stop the services the restored layout does not start"
            dc up -d --remove-orphans || die "compose up failed after restoring $(basename "$newest")"
        fi
        log_success "rolled back to $(basename "$newest"); run ./openprocessor health (run ./openprocessor models install if the model files changed)"
    }

    # --- Flags (section 5.4) ---
    usage() {
        cat << 'EOF'
Usage: setup-openprocessor.sh [options]

  --dir PATH              install directory (default ./openprocessor)
  --project NAME          compose project name + container prefix ([a-z0-9][a-z0-9_-]*)
  --version vX.Y.Z        pinned release (default: latest published release)
  --branch REF            testing install from a branch head (not reproducible)
  --image-tag TAG         run images by tag (OP_IMAGE_REPO prefix) instead of images.lock digests
  --release-dir DIR       install from locally built release assets (still checksum-verified)
  --tiers LIST | --all    core,curation,segmenter,vlm,trainer,cropwright,render,video
                          (engine, alone or with segmenter: the image engine, with AI masks for your other
                          apps -- no database, accounts or web page)
  --accept-deepstream-licence
                          the video tier builds its engine image on this machine from NVIDIA's DeepStream
                          container (never published): this is your acceptance of NVIDIA's license; an
                          unattended run without it leaves the tier off
  --gpu-plan K=V,...      override placement: engine=1,segmenter=0,vlm=2,trainer=0,video=0
                          (engine=0+2 also runs the PE image encoder on GPU 2)
  --profile NAME          minimal|small|standard|library|full (the engine's model profile; the installer picks
                          library for an install without the curation tier; a re-run keeps the installed one,
                          also with --gpu-plan, unless the engine moves to a card too small to hold it)
  --footprint auto|tiny|small|standard
                          how much of the host the install uses: tiny is a laptop (7 GiB RAM for Docker,
                          3.2 GiB free VRAM), small a homelab (14 GiB, 7 GiB), standard a workstation
                          (28 GiB, 8 GiB). auto, the default on a fresh install, picks the largest the host
                          holds; a re-run keeps the installed one. Below its floors the install exits 4
                          unless --force. Written as OP_FOOTPRINT
  --layout auto|home|scale
                          how the app's processes are packaged: home runs the front, the Python API, the
                          workers and the scheduler in one container (8 containers in all, the right shape
                          for one machine of any size), scale runs one container per queue so each kind of
                          work scales on its own (needs the standard footprint; no PgBouncer overlay on
                          home). auto, the default on a fresh install, is home; a re-run keeps the installed
                          one, and an install made before layouts existed keeps its shape (tiny and small
                          are home, standard is scale). Written as OP_LAYOUT; ./openprocessor layout set
                          changes it later
  --encoder pe|mobileclip|both
                          the library's image encoder (OP_CORE_ENCODER): pe is PE-Core L/14-336 (Apache-2.0,
                          the default where it fits), mobileclip is MobileCLIP2-S2 (Apple research license,
                          apple-amlr: this option is your acceptance of it), both builds both engine sets
  --serve pe|mobileclip   which encoder serves when --encoder both builds both (with pe or mobileclip
                          it must name that encoder); without it the encoder already in use serves, else pe.
                          Changing the serving encoder of an installed library is a re-embed
  --vlm-remote URL --vlm-model NAME [--vlm-key-file PATH]
  --vlm-model-id ID       choose a VLM catalog entry explicitly
  --transcribe-url URL [--transcribe-token-file PATH]
                          connect your OpenTranscribe server (its own address, no /api); the token file is
                          copied to secrets/transcribe/token, mode 600, and never printed. A re-run keeps both
  --bind ADDR             publish address (default 127.0.0.1); a specific non-loopback
                          address also narrows Cropwright to that interface
  --port-base N           shift the 46xx port block to N..N+14 (Cropwright, 5184, to N+584)
  --data-dir DIR          database, queue and upload-store data under DIR (absolute path, ideally an SSD)
  --backup-dir DIR        folder of the library backup (absolute path, ideally another disk than the database);
                          kept in .env as OP_BACKUP_DIR, so every backup command uses it; a re-run keeps it
  --source-root DIR       host folder with your photos (absolute path; read-only at /data/source)
  --extra-source-root ALIAS=DIR
                          one more photo folder (a second drive, a share), read-only in every service that
                          reads sources; repeat it for each folder (OP_SOURCE_EXTRA_ROOTS lists them in .env)
  --model-cache DIR       one host folder for the downloaded model files (the hub cache, the
                          vLLM cache and the weights); installs naming it share one copy
  --model-store DIR       a host folder of downloaded model files to read and never write (absolute path; it
                          holds pytorch_models/, huggingface/, vllm/ and sam3/); a file it lacks is refused
  --offline-models        no model call reaches the Hugging Face hub (needs the pinned models cached)
  --storage local|bucket|local-s3
                          where the product keeps its own files, chosen once at install: local folders
                          (default), a cloud bucket, or the local S3 server (compose profile s3local)
  --storage-url s3://NAME the bucket (with --storage bucket)
  --storage-endpoint URL  the S3 server address, for a bucket that is not AWS; plain http:// needs your
                          consent (type 'http', or OP_ALLOW_HTTP_STORAGE=1 unattended)
  --storage-access-key-id-file PATH | --storage-secret-key-file PATH
                          the bucket's keys as files (mode 600), both or neither (neither: an instance
                          role); never given on the command line
  --upload-direct         the browser and the upload tool send photos straight to the bucket
                          (OP_UPLOAD_DIRECT=true; needs --storage bucket or local-s3; --no-upload-direct
                          turns it off); the bucket's CORS must allow your frontend's origin
  --s3-public-endpoint URL
                          the S3 address the browser reaches when it is not the storage endpoint
                          (with --upload-direct; local-s3 defaults to http://<bind address>:<S3_LOCAL_PORT>)
  --with-monitoring       add Prometheus/Grafana/Loki (default-open dashboards)
  --sample-data           fetch the public COCO sample after install
  --no-faces              face models off (OP_FACES_ENABLED=false): no face detection, no faces group
  --executor auto|rust|tensorrt
                          which executor runs the models' networks (OP_FRAME_ENGINE_EXECUTOR): auto, the
                          default, builds TensorRT engines at install and runs them where they are current,
                          the rust executor elsewhere; rust skips the engine build and never uses TensorRT;
                          tensorrt refuses a model with no current engine. The engines are built on this
                          machine's GPU with NVIDIA's TensorRT (NVIDIA's license terms, INSTALLATION.md)
  --skip-models           do not install model weights (the model groups and the segmenter's SAM 3 files)
  --no-start              configure and pull only; start nothing
  --unattended            never prompt (automatic when there is no terminal)
  --dry-run               print every state-changing command; run none
  --force                 accept a plan the hardware check refused
  --force-existing-dir    install into a non-empty dir this installer did not create (backed up first)
  --local-only            Cropwright only on this computer (default: reachable from your LAN); also switches an
                          existing LAN install back
  --lan                   Cropwright on every network interface: switches an existing local-only install to the
                          LAN (a plain re-run keeps what is installed). Later: ./openprocessor network lan|local
  --tls-cert FILE | --tls-key FILE
                          your own certificate and its key for the LAN address (both; copied to secrets/tls,
                          HSTS on). Without them one is made, signed by a local authority you trust once
  --yes                   confirm destructive steps (uninstall, rollback, upgrade) without a prompt
  --accept-lost-files     go on with a new .env or calendar key although the old one is missing beside existing
                          data (without it the run stops and says what is lost); never for a password
  --cpu                   no GPU: refused (there is no CPU inference path)
  --adopt-moved-install   take over an install directory that was moved (mv, rsync): checks everything first,
                          rewrites the old path in .env and the generated overlays, then state.json; changes
                          nothing when anything is unclear
  --repair | --rollback | --uninstall [--purge-volumes] [--purge-data] [--remove-images]
                          (--rollback restores the newest backup of a different version)
  --reset-hf-token        ask for a new HuggingFace token
  -h | --help
EOF
    }

    need_arg() {
        if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
            log_error "$1 needs a value"
            usage >&2
            exit "$EXIT_USAGE"
        fi
    }

    parse_args() {
        OP_TIERS="${OP_TIERS:-}"
        OP_BIND_ADDRESS="${OP_BIND_ADDRESS:-127.0.0.1}"
        if [[ -z "${OP_INSTALL_DIR:-}" && -f ./.install/state.json ]]; then
            # Running from inside an install dir means "this install".
            OP_INSTALL_DIR="."
        fi
        OP_INSTALL_DIR="${OP_INSTALL_DIR:-./openprocessor}"
        OP_VERSION="${OP_VERSION:-}"
        OP_BRANCH="${OP_BRANCH:-}"
        OP_IMAGE_TAG="${OP_IMAGE_TAG:-}"
        OP_RELEASE_DIR="${OP_RELEASE_DIR:-}"
        OP_IMAGE_REPO_GIVEN="${OP_IMAGE_REPO:-}"
        OP_IMAGE_REPO="${OP_IMAGE_REPO:-$OP_IMAGE_NAMESPACE}"
        OP_GPU_PLAN="${OP_GPU_PLAN:-}"
        OP_ACCEPT_DEEPSTREAM_LICENCE="${OP_ACCEPT_DEEPSTREAM_LICENCE:-0}"
        GPU_PROFILE_FLAG="${GPU_PROFILE:-}"
        FOOTPRINT_FLAG="${OP_FOOTPRINT:-}"
        LAYOUT_FLAG="${OP_LAYOUT:-}"
        LAYOUT_FLAG_EXPLICIT=0
        ENCODER_FLAG=""
        SERVE_FLAG=""
        EXECUTOR_FLAG=""
        STORAGE_FLAG=""
        STORAGE_URL_FLAG=""
        STORAGE_ENDPOINT_FLAG=""
        STORAGE_KEY_ID_FILE=""
        STORAGE_SECRET_FILE=""
        UPLOAD_DIRECT_FLAG=""
        S3_PUBLIC_ENDPOINT_FLAG=""
        OP_VLM_URL="${OP_VLM_URL:-}"
        OP_VLM_MODEL="${OP_VLM_MODEL:-}"
        OP_VLM_KEY_FILE="${OP_VLM_KEY_FILE:-}"
        OP_VLM_CATALOG_ID="${OP_VLM_CATALOG_ID:-}"
        TRANSCRIBE_URL_FLAG=""
        TRANSCRIBE_TOKEN_SRC=""
        OP_PORT_BASE="${OP_PORT_BASE:-}"
        OP_DATA_DIR="${OP_DATA_DIR:-}"
        OP_BACKUP_DIR="${OP_BACKUP_DIR:-}"
        OP_SOURCE_ROOT_HOST="${OP_SOURCE_ROOT_HOST:-}"
        OP_SOURCE_EXTRA_ROOTS="${OP_SOURCE_EXTRA_ROOTS:-}"
        OP_MODEL_CACHE_DIR="${OP_MODEL_CACHE_DIR:-}"
        OP_MODEL_STORE_DIR="${OP_MODEL_STORE_DIR:-}"
        OP_OFFLINE_MODELS=0
        ACCEPT_LOST_FILES=0
        _OP_PROJECT_FLAG="${OP_PROJECT:-}"
        OP_ACTION="install"
        local unattended="${OP_UNATTENDED:-0}" dry="${OP_DRY_RUN:-0}" cpu="${OP_FORCE_CPU:-0}"
        local mon="${OP_WITH_MONITORING:-0}" sample="${OP_SAMPLE_DATA:-0}"
        OP_SKIP_MODELS=0
        OP_NO_START=0
        OP_FORCE=0
        OP_PURGE_VOLUMES=0
        OP_PURGE_DATA=0
        OP_REMOVE_IMAGES=0
        OP_RESET_HF_TOKEN=0
        OP_FORCE_EXISTING_DIR=0
        OP_LOCAL_ONLY=0
        OP_LAN=0
        OP_TLS_CERT_FILE="${OP_TLS_CERT_FILE:-}"
        OP_TLS_KEY_FILE="${OP_TLS_KEY_FILE:-}"
        local yes=0 extra_roots_flags=""

        while [[ $# -gt 0 ]]; do
            # shellcheck disable=SC2034 # OP_LOCAL_ONLY and OP_LAN are read by choose_cropwright_bind (scripts/lib/cropwright_access.sh)
            case "$1" in
                --dir)
                    need_arg "$@"
                    OP_INSTALL_DIR="$2"; shift 2
                    ;;
                --project)
                    need_arg "$@"
                    _OP_PROJECT_FLAG="$2"; shift 2
                    ;;
                --version)
                    need_arg "$@"
                    OP_VERSION="$2"; shift 2
                    ;;
                --branch)
                    need_arg "$@"
                    OP_BRANCH="$2"; shift 2
                    ;;
                --image-tag)
                    need_arg "$@"
                    OP_IMAGE_TAG="$2"; shift 2
                    ;;
                --release-dir)
                    need_arg "$@"
                    OP_RELEASE_DIR="$2"; shift 2
                    ;;
                --tiers)
                    need_arg "$@"
                    OP_TIERS="$2"; shift 2
                    ;;
                --all)
                    OP_TIERS="$(
                        IFS=,
                        echo "${TIER_LIST[*]}"
                    )"; shift
                    ;;
                --accept-deepstream-licence)
                    OP_ACCEPT_DEEPSTREAM_LICENCE=1; shift
                    ;;
                --gpu-plan)
                    need_arg "$@"
                    OP_GPU_PLAN="$2"; shift 2
                    ;;
                --profile)
                    need_arg "$@"
                    GPU_PROFILE_FLAG="$2"; shift 2
                    ;;
                --footprint)
                    need_arg "$@"
                    FOOTPRINT_FLAG="$2"; shift 2
                    ;;
                --layout)
                    need_arg "$@"
                    LAYOUT_FLAG="$2"
                    LAYOUT_FLAG_EXPLICIT=1
                    shift 2
                    ;;
                --encoder)
                    need_arg "$@"
                    ENCODER_FLAG="$2"; shift 2
                    ;;
                --serve)
                    need_arg "$@"
                    SERVE_FLAG="$2"; shift 2
                    ;;
                --storage)
                    need_arg "$@"
                    STORAGE_FLAG="$2"; shift 2
                    ;;
                --storage-url)
                    need_arg "$@"
                    STORAGE_URL_FLAG="$2"; shift 2
                    ;;
                --storage-endpoint)
                    need_arg "$@"
                    STORAGE_ENDPOINT_FLAG="$2"; shift 2
                    ;;
                --storage-access-key-id-file)
                    need_arg "$@"
                    STORAGE_KEY_ID_FILE="$2"; shift 2
                    ;;
                --storage-secret-key-file)
                    need_arg "$@"
                    STORAGE_SECRET_FILE="$2"; shift 2
                    ;;
                --vlm-remote)
                    need_arg "$@"
                    OP_VLM_URL="$2"; shift 2
                    ;;
                --vlm-model)
                    need_arg "$@"
                    OP_VLM_MODEL="$2"; shift 2
                    ;;
                --vlm-key-file)
                    need_arg "$@"
                    OP_VLM_KEY_FILE="$2"; shift 2
                    ;;
                --vlm-model-id)
                    need_arg "$@"
                    OP_VLM_CATALOG_ID="$2"; shift 2
                    ;;
                --transcribe-url)
                    need_arg "$@"
                    TRANSCRIBE_URL_FLAG="$2"; shift 2
                    ;;
                --transcribe-token-file)
                    need_arg "$@"
                    TRANSCRIBE_TOKEN_SRC="$2"; shift 2
                    ;;
                --bind)
                    need_arg "$@"
                    OP_BIND_ADDRESS="$2"; shift 2
                    ;;
                --port-base)
                    need_arg "$@"
                    OP_PORT_BASE="$2"; shift 2
                    ;;
                --data-dir)
                    need_arg "$@"
                    OP_DATA_DIR="$2"; shift 2
                    ;;
                --backup-dir)
                    need_arg "$@"
                    OP_BACKUP_DIR="$2"; shift 2
                    ;;
                --source-root)
                    need_arg "$@"
                    OP_SOURCE_ROOT_HOST="$2"; shift 2
                    ;;
                --extra-source-root)
                    need_arg "$@"
                    OP_SOURCE_EXTRA_ROOTS="${extra_roots_flags:+${extra_roots_flags},}$2"
                    extra_roots_flags="$OP_SOURCE_EXTRA_ROOTS"; shift 2
                    ;;
                --model-cache)
                    need_arg "$@"
                    OP_MODEL_CACHE_DIR="$2"; shift 2
                    ;;
                --model-store)
                    need_arg "$@"
                    OP_MODEL_STORE_DIR="$2"; shift 2
                    ;;
                --offline-models)
                    OP_OFFLINE_MODELS=1; shift
                    ;;
                --with-monitoring)
                    mon=1; shift
                    ;;
                --sample-data)
                    sample=1; shift
                    ;;
                --no-faces)
                    OP_FACES_ENABLED=false; shift
                    ;;
                --executor)
                    need_arg "$@"
                    EXECUTOR_FLAG="$2"; shift 2
                    ;;
                --upload-direct)
                    UPLOAD_DIRECT_FLAG=on; shift
                    ;;
                --no-upload-direct)
                    UPLOAD_DIRECT_FLAG=off; shift
                    ;;
                --s3-public-endpoint)
                    need_arg "$@"
                    S3_PUBLIC_ENDPOINT_FLAG="$2"; shift 2
                    ;;
                --skip-models)
                    OP_SKIP_MODELS=1; shift
                    ;;
                --no-start)
                    OP_NO_START=1; shift
                    ;;
                --unattended)
                    unattended=1; shift
                    ;;
                --dry-run)
                    dry=1; shift
                    ;;
                --cpu)
                    cpu=1; shift
                    ;;
                --control-plane-only) die "$RETIRED_CONTROL_PLANE_ONLY" "$EXIT_USAGE" ;;
                --force)
                    OP_FORCE=1; shift
                    ;;
                --force-existing-dir)
                    OP_FORCE_EXISTING_DIR=1; shift
                    ;;
                --local-only)
                    OP_LOCAL_ONLY=1; shift
                    ;;
                --lan)
                    OP_LAN=1; shift
                    ;;
                --tls-cert)
                    need_arg "$@"
                    OP_TLS_CERT_FILE="$2"; shift 2
                    ;;
                --tls-key)
                    need_arg "$@"
                    OP_TLS_KEY_FILE="$2"; shift 2
                    ;;
                --yes | -y)
                    yes=1; shift
                    ;;
                --accept-lost-files)
                    ACCEPT_LOST_FILES=1; shift
                    ;;
                --repair)
                    OP_ACTION="repair"; shift
                    ;;
                --rollback)
                    OP_ACTION="rollback"; shift
                    ;;
                --uninstall)
                    OP_ACTION="uninstall"; shift
                    ;;
                --adopt-moved-install)
                    OP_ACTION="adopt"; shift
                    ;;
                --purge-volumes)
                    OP_PURGE_VOLUMES=1; shift
                    ;;
                --purge-data)
                    OP_PURGE_DATA=1; shift
                    ;;
                --remove-images)
                    OP_REMOVE_IMAGES=1; shift
                    ;;
                --reset-hf-token)
                    OP_RESET_HF_TOKEN=1; shift
                    ;;
                -h | --help)
                    usage; exit 0
                    ;;
                *)
                    log_error "unknown flag: $1"
                    usage >&2
                    exit "$EXIT_USAGE"
                    ;;
            esac
        done

        OP_UNATTENDED=0
        _truthy "$unattended" && OP_UNATTENDED=1
        # Consent to destructive steps only ever comes from an explicit flag or
        # env var, never from the terminal simply being absent.
        OP_ASSUME_YES=0
        if [[ "$yes" == 1 || "$OP_UNATTENDED" == 1 ]]; then OP_ASSUME_YES=1; fi
        OP_DRY_RUN=0
        _truthy "$dry" && OP_DRY_RUN=1
        OP_FORCE_CPU=0
        _truthy "$cpu" && OP_FORCE_CPU=1
        OP_WITH_MONITORING=0
        _truthy "$mon" && OP_WITH_MONITORING=1
        OP_SAMPLE_DATA=0
        _truthy "$sample" && OP_SAMPLE_DATA=1
        ! _truthy "${OP_CONTROL_PLANE_ONLY:-0}" || die "$RETIRED_CONTROL_PLANE_ONLY" "$EXIT_USAGE"
        if ! tty_usable; then OP_UNATTENDED=1; fi

        if [[ "$OP_LOCAL_ONLY" == 1 && "$OP_LAN" == 1 ]]; then
            die "--lan and --local-only exclude each other: Cropwright is on your LAN or on this computer only" "$EXIT_USAGE"
        fi
        if [[ -n "$_OP_PROJECT_FLAG" ]] && ! validate_project_name "$_OP_PROJECT_FLAG"; then
            die "--project must match [a-z0-9][a-z0-9_-]* (got '${_OP_PROJECT_FLAG}')" "$EXIT_USAGE"
        fi
        if [[ -n "$OP_PORT_BASE" ]] && { [[ ! "$OP_PORT_BASE" =~ ^[0-9]+$ ]] || ((OP_PORT_BASE < 1024 || OP_PORT_BASE > 64951)); }; then
            die "--port-base must be a number in 1024..64951 (Cropwright sits at N+584)" "$EXIT_USAGE"
        fi
        if [[ -n "$GPU_PROFILE_FLAG" && ! "$GPU_PROFILE_FLAG" =~ ^(minimal|small|standard|library|full)$ ]]; then
            die "--profile must be minimal, small, standard, library or full" "$EXIT_USAGE"
        fi
        if [[ -n "$FOOTPRINT_FLAG" && ! "$FOOTPRINT_FLAG" =~ ^(auto|tiny|small|standard)$ ]]; then
            die "--footprint must be auto, tiny, small or standard" "$EXIT_USAGE"
        fi
        if [[ -n "$LAYOUT_FLAG" && ! "$LAYOUT_FLAG" =~ ^(auto|home|scale)$ ]]; then
            die "--layout must be auto, home or scale" "$EXIT_USAGE"
        fi
        if [[ -n "$ENCODER_FLAG" && ! "$ENCODER_FLAG" =~ ^(pe|mobileclip|both)$ ]]; then
            die "--encoder must be pe, mobileclip or both" "$EXIT_USAGE"
        fi
        if [[ -n "$EXECUTOR_FLAG" && ! "$EXECUTOR_FLAG" =~ ^(auto|rust|tensorrt)$ ]]; then
            die "--executor must be auto, rust or tensorrt" "$EXIT_USAGE"
        fi
        if [[ -n "$SERVE_FLAG" ]]; then
            [[ "$SERVE_FLAG" =~ ^(pe|mobileclip)$ ]] || die "--serve must be pe or mobileclip" "$EXIT_USAGE"
            [[ -n "$ENCODER_FLAG" ]] || die "--serve needs --encoder (use --encoder both to build both and choose which serves)" "$EXIT_USAGE"
            if [[ "$ENCODER_FLAG" != both && "$ENCODER_FLAG" != "$SERVE_FLAG" ]]; then
                die "--serve ${SERVE_FLAG} does not match --encoder ${ENCODER_FLAG}: only --encoder both can build one encoder and serve the other" "$EXIT_USAGE"
            fi
        fi
        validate_storage_flags
        validate_upload_direct_flags
        if [[ -n "$OP_IMAGE_TAG" && ! "$OP_IMAGE_TAG" =~ ^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$ ]]; then
            die "--image-tag is not a valid Docker tag" "$EXIT_USAGE"
        fi
        if [[ "$OP_IMAGE_TAG" == latest ]]; then
            die "--image-tag latest is refused: pin a version or a local build tag" "$EXIT_USAGE"
        fi
        [[ "$OP_IMAGE_REPO" =~ ^[a-z0-9][a-z0-9._/-]*$ ]] || die "OP_IMAGE_REPO is not a valid image repository" "$EXIT_USAGE"
        if [[ -n "$OP_VERSION" && -n "$OP_BRANCH" ]]; then
            die "use either --version or --branch" "$EXIT_USAGE"
        fi
        if [[ -n "$OP_RELEASE_DIR" ]]; then
            # a re-run or repair of a release-dir install reuses the installed release
            [[ -n "$OP_VERSION$OP_BRANCH" || "$(STATE_FILE="${OP_INSTALL_DIR}/.install/state.json" state_get mode || true)" != release ]] \
                || OP_VERSION="$(STATE_FILE="${OP_INSTALL_DIR}/.install/state.json" state_get version || true)"
            [[ -n "$OP_VERSION" && -z "$OP_BRANCH" ]] || die "--release-dir needs --version (the version the assets were built for)" "$EXIT_USAGE"
            OP_RELEASE_DIR="$(cd -P "$OP_RELEASE_DIR" 2> /dev/null && pwd)" || die "--release-dir not found" "$EXIT_USAGE"
            [[ -f "${OP_RELEASE_DIR}/SHA256SUMS" ]] || die "--release-dir has no SHA256SUMS (build it with scripts/release/build_deploy_bundle.sh)" "$EXIT_USAGE"
        fi
        if [[ -n "$OP_VLM_URL" && -z "$OP_VLM_MODEL" ]]; then
            die "--vlm-remote needs --vlm-model NAME" "$EXIT_USAGE"
        fi
        if [[ -n "$OP_VLM_URL" ]] && { [[ "$OP_VLM_URL" == *[[:space:]]* ]] || ! url_host "$OP_VLM_URL" > /dev/null; }; then
            die "--vlm-remote must be an http(s) URL (got '${OP_VLM_URL}')" "$EXIT_USAGE"
        fi
        if [[ -n "$OP_VLM_MODEL" && ! "$OP_VLM_MODEL" =~ ^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,199}$ ]]; then
            die "--vlm-model has unsupported characters" "$EXIT_USAGE"
        fi
        local b
        b="$(normalize_bind "$OP_BIND_ADDRESS")" || exit "$EXIT_USAGE"
        OP_BIND_ADDRESS="$b"
        if [[ -n "$OP_DATA_DIR" && "$OP_DATA_DIR" != /* ]]; then
            die "--data-dir must be an absolute path (got '${OP_DATA_DIR}')" "$EXIT_USAGE"
        fi
        if [[ -n "$OP_BACKUP_DIR" && "$OP_BACKUP_DIR" != /* ]]; then
            die "--backup-dir / OP_BACKUP_DIR must be an absolute path (got '${OP_BACKUP_DIR}')" "$EXIT_USAGE"
        fi
        if [[ -n "$OP_SOURCE_ROOT_HOST" && "$OP_SOURCE_ROOT_HOST" != /* ]]; then
            die "--source-root must be an absolute path (got '${OP_SOURCE_ROOT_HOST}')" "$EXIT_USAGE"
        fi
        [[ -z "$OP_VERSION" ]] || validate_version "$OP_VERSION" || die "--version must look like v1.2.3 (got '${OP_VERSION}')" "$EXIT_USAGE"
        local base
        for base in "${OP_ARTIFACT_BASE_URL:-}" "${OP_RAW_BASE_URL:-}"; do
            [[ -z "$base" ]] && continue
            validate_https_base "$base" || die "artifact base URLs must be https:// (got '${base}')" "$EXIT_USAGE"
        done
        [[ "$OP_GH_REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || die "OP_GH_REPO must be owner/repo" "$EXIT_USAGE"
        if [[ "$OP_ACTION" != uninstall ]] && ((OP_PURGE_VOLUMES || OP_PURGE_DATA || OP_REMOVE_IMAGES)); then
            die "--purge-volumes, --purge-data and --remove-images only go with --uninstall" "$EXIT_USAGE"
        fi
    }

    # --- Adopt a moved install (--adopt-moved-install) ---
    # state.json pins the directory an install was made in; every command refuses a directory whose state
    # names another one. After a move (mv, rsync) the install is adopted here: verify everything, change
    # nothing when anything is unclear, then rewrite the old directory to the new one. The logic lives in
    # this file on purpose: it must work from a fresh installer on an install of an older release, whose
    # scripts/lib/ does not have it.

    # moved_hint OLD NEW -> the sentence that names the move and the way out
    moved_hint() {
        echo "${2} was moved from ${1} (that directory no longer holds an install). Adopt it: ./setup-openprocessor.sh --dir ${2} --adopt-moved-install"
    }

    # moved_state_says_moved RECORDED_DIR -> 0 when the recorded directory holds no install any more
    moved_state_says_moved() {
        [[ -n "$1" && "$1" == /* && ! -e "${1}/.install/state.json" ]]
    }

    # moved_rewrite_value OLD NEW TEXT -> TEXT with every OLD replaced by NEW. OLD must stand at a path
    # boundary (start, or after = , : space or a quote; end, or before / , : space or a quote). Any other
    # occurrence (OLD2/x, a longer word) is ambiguous: nothing is printed and the status is 1.
    moved_rewrite_value() {
        local old="$1" new="$2" rest="$3" out="" pre post before after
        while [[ "$rest" == *"$old"* ]]; do
            pre="${rest%%"$old"*}"
            post="${rest#*"$old"}"
            before="${out}${pre}"
            before="${before: -1}"
            after="${post:0:1}"
            case "$before" in '' | = | , | : | ' ' | '"' | "'") ;; *) return 1 ;; esac
            case "$after" in '' | / | , | : | ' ' | '"' | "'") ;; *) return 1 ;; esac
            out+="${pre}${new}"
            rest="$post"
        done
        printf '%s' "${out}${rest}"
    }

    # moved_rewrite_file FILE OLD NEW OUT -> writes OUT with FILE's lines rewritten. 0: changed, 3: no line
    # names OLD (OUT not written), 1: a line is ambiguous (its key, or its number, is printed to stderr).
    moved_rewrite_file() {
        local file="$1" old="$2" new="$3" out="$4" line fixed n=0 changed=0 key
        : > "$out"
        while IFS= read -r line || [[ -n "$line" ]]; do
            n=$((n + 1))
            if [[ "$line" == *"$old"* ]]; then
                if ! fixed="$(moved_rewrite_value "$old" "$new" "$line")"; then
                    key="${line%%=*}"
                    [[ "$line" == *=* && "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || key="line ${n}"
                    echo "${file}: ${key}" >&2
                    return 1
                fi
                line="$fixed"
                changed=1
            fi
            printf '%s\n' "$line" >> "$out"
        done < "$file"
        ((changed)) || return 3
    }

    # moved_check_containers PROJECT OLD NEW -> sets MOVED_STOPPED to the stopped containers of the project
    # that were made from OLD or NEW; dies on a running one, one of a third directory, or one that cannot be
    # attributed.
    moved_check_containers() {
        local project="$1" old="$2" new="$3" running all row name wd
        running="$(docker ps --filter "label=com.docker.compose.project=${project}" --format '{{.Names}}' 2>&1)" \
            || die "cannot query Docker (${running}); nothing was changed" "$EXIT_DOCKER"
        all="$(docker ps -a --filter "label=com.docker.compose.project=${project}" \
            --format '{{.Names}}|{{.Label "com.docker.compose.project.working_dir"}}' 2>&1)" \
            || die "cannot query Docker (${all}); nothing was changed" "$EXIT_DOCKER"
        MOVED_STOPPED=()
        while IFS= read -r row; do
            [[ -n "$row" ]] || continue
            name="${row%%|*}"
            wd="${row#*|}"
            if grep -Fxq -- "$name" <<< "$running"; then
                die "container ${name} of project ${project} is running: stop the stack first (./openprocessor stop, from where it was started). Nothing was changed." "$EXIT_COLLISION"
            fi
            if [[ -z "$wd" || ("$wd" != "$old" && "$wd" != "$new") ]]; then
                die "container ${name} of project ${project} belongs to ${wd:-an unknown directory}, not ${old} or ${new}: not adopting. Nothing was changed." "$EXIT_COLLISION"
            fi
            MOVED_STOPPED+=("$name")
        done <<< "$all"
    }

    # moved_check_store_volume PROJECT EXPECTED_DEVICE OLD_DEVICE -> sets MOVED_VOLUME to the bind store
    # volume to re-create (else empty). A bind volume keeps the folder it was made with; Compose refuses a
    # volume whose options differ from the file's. Removing it loses nothing: the data is the folder.
    moved_check_store_volume() {
        local project="$1" expected="$2" olddev="$3" volume dev
        volume="${project}_openprocessor-store"
        MOVED_VOLUME=""
        local volumes
        volumes="$(docker volume ls -q 2> /dev/null || true)"
        grep -Fxq -- "$volume" <<< "$volumes" || return 0
        dev="$(docker volume inspect --format '{{index .Options "device"}}' "$volume" 2> /dev/null || true)"
        [[ "$dev" == '<no value>' ]] && dev=""
        [[ -n "$dev" && "$dev" != "$expected" ]] || return 0
        if [[ -n "$expected" && "$dev" == "$olddev" ]]; then
            [[ -d "$expected" ]] || die "the data folder ${expected} is missing: move the data folder with the install (it was ${olddev}), then adopt again. Nothing was changed." "$EXIT_COLLISION"
            MOVED_VOLUME="$volume"
            return 0
        fi
        die "volume ${volume} points at ${dev}, which is neither this install's data folder (${expected:-OP_DATA_DIR unset}) nor the one it had before the move (${olddev:-none}): not adopting. Nothing was changed." "$EXIT_COLLISION"
    }

    do_adopt() {
        local old sp envp
        old="$(state_get install_dir || true)"
        sp="$(state_get project || true)"
        envp="$(read_env_var "$ENV_FILE" COMPOSE_PROJECT_NAME || true)"
        [[ -n "$sp" && -n "$old" ]] || die "${STATE_FILE} records no project or directory; nothing was changed" "$EXIT_COLLISION"
        if [[ "$old" == "$OP_REAL_DIR" ]]; then
            log_info "nothing to adopt: ${OP_REAL_DIR} is where this install was made"
            return 0
        fi
        [[ "$old" == /* && "$old" != / ]] || die "${STATE_FILE} records '${old}', not an absolute directory; nothing was changed" "$EXIT_COLLISION"
        [[ -n "$envp" && "$envp" == "$sp" ]] \
            || die "project mismatch: .env says '${envp:-none}', .install/state.json says '${sp}'; nothing was changed" "$EXIT_COLLISION"
        [[ ! -e "${old}/.install/state.json" ]] \
            || die "${old} still holds an install (this looks like a copy, not a move): two directories must not share project ${sp}. Remove or move that one first. Nothing was changed." "$EXIT_COLLISION"
        require_docker
        moved_check_containers "$sp" "$old" "$OP_REAL_DIR"

        log_step "Adopt ${OP_REAL_DIR} (moved from ${old}, project ${sp})"
        local scratch rel f rc data_old data_new
        _OP_SCRATCH="$(mktemp -d)"
        scratch="$_OP_SCRATCH"
        local -a files=() changed=()
        for rel in .env .install/managed.env docker-compose.source-roots.yml; do
            [[ -f "${OP_REAL_DIR}/${rel}" ]] || continue
            rc=0
            moved_rewrite_file "${OP_REAL_DIR}/${rel}" "$old" "$OP_REAL_DIR" "${scratch}/${rel//\//_}" || rc=$?
            case "$rc" in
                0)
                    files+=("$rel")
                    changed+=("$rel")
                    ;;
                3) ;;
                *) die "${rel} names ${old} in a way that cannot be rewritten without doubt (above); fix it by hand and adopt again. Nothing was changed." "$EXIT_COLLISION" ;;
            esac
        done
        if [[ -f "${OP_REAL_DIR}/docker-compose.local.yml" ]] && grep -Fq -- "$old" "${OP_REAL_DIR}/docker-compose.local.yml"; then
            die "docker-compose.local.yml is your own file and names ${old}: change it to ${OP_REAL_DIR}, then adopt again. Nothing was changed." "$EXIT_COLLISION"
        fi
        data_old="$(read_env_var "$ENV_FILE" OP_DATA_DIR || true)"
        data_new="$data_old"
        [[ ! -f "${scratch}/.env" ]] || data_new="$(read_env_var "${scratch}/.env" OP_DATA_DIR || true)"
        moved_check_store_volume "$sp" "${data_new:+${data_new}/store}" "${data_old:+${data_old}/store}"

        local f_changed
        for f_changed in "${changed[@]:-}"; do
            [[ -n "$f_changed" ]] || continue
            echo "rewrites ${f_changed}: every ${old} becomes ${OP_REAL_DIR}, in $(diff --unchanged-line-format= --old-line-format= --new-line-format='%L' \
                "${OP_REAL_DIR}/${f_changed}" "${scratch}/${f_changed//\//_}" | cut -d= -f1 | tr '\n' ' ')"
        done
        echo "state.json: install_dir ${old} -> ${OP_REAL_DIR}"
        ((${#MOVED_STOPPED[@]})) && echo "removes the stopped containers: ${MOVED_STOPPED[*]}"
        [[ -z "$MOVED_VOLUME" ]] || echo "re-creates the bind volume ${MOVED_VOLUME} (its folder ${data_new}/store keeps the data)"
        if [[ "$OP_DRY_RUN" == 1 ]]; then
            echo "DRY: the files above are saved under .install/moved-from-<time>/, then rewritten; state.json last"
            return 0
        fi
        if ((${#MOVED_STOPPED[@]})) || [[ -n "$MOVED_VOLUME" ]]; then
            require_destructive_consent "Remove the stopped containers of ${sp}$([[ -n "$MOVED_VOLUME" ]] && echo " and re-create ${MOVED_VOLUME}")"
        fi

        local saved
        saved="${OP_REAL_DIR}/.install/moved-from-$(date -u +%Y%m%dT%H%M%SZ)"
        mkdir -p "$saved"
        chmod 700 "$saved"
        for rel in "${files[@]}" .install/state.json; do
            [[ "$rel" == .install/state.json ]] && cp -p "$STATE_FILE" "${saved}/state.json" && continue
            cp -p "${OP_REAL_DIR}/${rel}" "${saved}/$(basename "$rel")"
        done
        ((${#MOVED_STOPPED[@]})) && { docker rm "${MOVED_STOPPED[@]}" > /dev/null || die "could not remove the stopped containers; the files are unchanged (saved copies in ${saved})" "$EXIT_DOCKER"; }
        [[ -z "$MOVED_VOLUME" ]] || docker volume rm "$MOVED_VOLUME" > /dev/null \
            || die "could not remove volume ${MOVED_VOLUME}; the files are unchanged (saved copies in ${saved})" "$EXIT_DOCKER"
        for rel in "${files[@]}"; do
            f="${OP_REAL_DIR}/${rel}"
            chmod --reference="$f" "${scratch}/${rel//\//_}"
            mv -f "${scratch}/${rel//\//_}" "$f"
        done
        # state.json last: until it names this directory a repeated adopt redoes the idempotent steps above
        local tmp
        tmp="$(mktemp "${OP_REAL_DIR}/.install/state.XXXXXX")"
        while IFS= read -r line || [[ -n "$line" ]]; do
            if [[ "$line" =~ ^\ \ \"install_dir\":\  ]]; then
                printf '  "install_dir": %s,\n' "$(_json_str "$OP_REAL_DIR")"
            else
                printf '%s\n' "$line"
            fi
        done < "$STATE_FILE" > "$tmp"
        mv -f "$tmp" "$STATE_FILE"
        log_success "adopted ${OP_REAL_DIR}; the originals are in ${saved}"
        log_info "start it with: ./openprocessor start"
    }

    # --- Install / repair ---
    # classify_install_dir -> DIR_STATE = fresh | owned | forced
    # owned: .install/state.json written by this installer for this very dir.
    # A non-empty dir without it (a git checkout, another tool's dir) is refused
    # unless --force-existing-dir, which backs its files up first.
    classify_install_dir() {
        local sd
        if [[ ! -e "$OP_REAL_DIR" ]]; then
            DIR_STATE=fresh
            return 0
        fi
        [[ -d "$OP_REAL_DIR" ]] || die "${OP_REAL_DIR} exists and is not a directory" "$EXIT_USAGE"
        if [[ -f "$STATE_FILE" ]]; then
            sd="$(state_get install_dir || true)"
            [[ "$sd" == "$OP_REAL_DIR" ]] \
                || die "${OP_REAL_DIR}/.install/state.json records another install (${sd:-no dir}); refusing$(moved_state_says_moved "$sd" && echo ". $(moved_hint "$sd" "$OP_REAL_DIR")")" "$EXIT_COLLISION"
            DIR_STATE=owned
            return 0
        fi
        if [[ -z "$(find "$OP_REAL_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
            DIR_STATE=fresh
            return 0
        fi
        if [[ "$OP_FORCE_EXISTING_DIR" == 1 ]]; then
            log_warn "${OP_REAL_DIR} is not empty and was not created by this installer; adopting it (--force-existing-dir)"
            DIR_STATE=forced
            return 0
        fi
        local what="not empty"
        [[ -e "${OP_REAL_DIR}/.git" ]] && what="a git checkout"
        die "${OP_REAL_DIR} is ${what} and was not created by this installer; nothing was changed. Use another --dir, or --force-existing-dir to adopt it (its files are backed up first)" "$EXIT_COLLISION"
    }

    # backup_foreign_dir -- before adopting a dir we did not create, save every
    # file we could overwrite (everything but data/model/cache trees).
    backup_foreign_dir() {
        local ts dest
        ts="$(date -u +%Y%m%dT%H%M%SZ)"
        dest="${OP_REAL_DIR}/backups"
        mkdir -p "$dest"
        chmod 700 "$dest"
        tar -C "$OP_REAL_DIR" --exclude=./models --exclude=./pytorch_models --exclude=./data --exclude=./cache \
            --exclude=./backups -czf "${dest}/${ts}-pre-install.tar.gz" . \
            || {
                rm -f "${dest}/${ts}-pre-install.tar.gz"
                die "could not back up ${OP_REAL_DIR}; nothing was changed"
            }
        chmod 600 "${dest}/${ts}-pre-install.tar.gz"
        log_info "backed up the existing files to ${dest}/${ts}-pre-install.tar.gz"
    }

    # select_tiers_interactive REC -> the validated tier list; an invalid answer
    # re-prompts, and three invalid answers exit 2 (never a silent fallback).
    select_tiers_interactive() {
        local rec="$1" reply custom attempt
        local -a presets=("$rec" core "core,curation,cropwright" "$(
            IFS=,
            echo "${TIER_LIST[*]}"
        )")
        printf '%s\n' "Choose what to install (dependencies are added automatically):" \
            "  1) Recommended for this machine: ${presets[0]}" "  2) Core only (inference API)" \
            "  3) Curation with the Cropwright web UI" "  4) Everything" "  5) Custom (type a list)" >&2
        for attempt in 1 2 3; do
            prompt_line reply "Choice [1]: " "--tiers LIST"
            case "${reply:-1}" in
                [1-4])
                    echo "${presets[$((${reply:-1} - 1))]}"; return 0
                    ;;
                5)
                    prompt_line custom "Tiers (from: ${TIER_LIST[*]}): " "--tiers LIST"
                    if tiers_validate "${custom// /}"; then
                        echo "${custom// /}"; return 0
                    fi
                    ;;
            esac
            ((attempt < 3)) && echo "Enter a number from 1 to 5." >&2
        done
        die "no valid selection after 3 tries" "$EXIT_USAGE"
    }

    print_gpu_plan() {
        local plan="$1" key refused
        refused="$(plan_get "$plan" refuse)"
        # shellcheck disable=SC2034  # read by _has_tier
        local SELECTED_TIERS
        SELECTED_TIERS="$(plan_get "$plan" tiers)"
        SELECTED_TIERS="${SELECTED_TIERS//,/ }"
        for key in FRAME_ENGINE_GPU_ID SEGMENTER_GPU_ID VLM_GPU_ID OP_TRAIN_GPU_ORDER VIDEO_ENGINE_0_GPU_ID GPU_PROFILE VLM_CATALOG_ID vlm_available_gb; do
            # A service whose tier is off is not placed: the plan names it on the OFF line only.
            case "$key" in
                SEGMENTER_*) _has_tier segmenter || continue ;;
                VLM_* | vlm_*) _has_tier vlm || continue ;;
                OP_TRAIN_GPU_ORDER) _has_tier trainer || continue ;;
                VIDEO_ENGINE_0_GPU_ID) _has_tier video || continue ;;
            esac
            # A refused plan carries only what it knows; it prints those keys, not empty ones.
            [[ -n "$refused" && -z "$(plan_get "$plan" "$key")" ]] && continue
            printf '  %-22s %s\n' "$key" "$(plan_get "$plan" "$key")"
        done
        if [[ -z "$refused" ]]; then
            gpu_plan_memory_lines "$plan"
            _has_tier engine || footprint_plan_line "$plan"
            gpu_enc_line "$plan"
            gpu_plan_off_line "$plan"
        fi
        while IFS= read -r key; do
            log_warn "${key#warn=}"
        done < <(printf '%s\n' "$plan" | grep '^warn=' || true)
    }

    # _plan_installs_pe PLAN: the pe model group is installed (the curation tier, or the library encoder
    # set holds PE); reads SELECTED_TIERS like _has_tier.
    _plan_installs_pe() {
        local sets
        sets="$(plan_get "$1" ENCODER_SETS)"
        [[ "$sets" == pe || "$sets" == both ]] || _has_tier curation
    }

    # gpu_plan_memory_lines PLAN: one "  MEM  <service>: <card memory>" line per service the plan places on
    # a card, from the tables that already decide the profile (_engine_need_gb, pe_need_gb,
    # mobileclip_need_gb, the frame engine sizes of the plan) and the VLM catalog; the VLM line only with
    # its tier on, the PE line whenever the pe group is installed, the MobileCLIP line when the library
    # encoder set holds it. These are planned figures, not peaks (peaks are measured at the release gate).
    # A refused plan has no profile and prints nothing.
    gpu_plan_memory_lines() {
        local plan="$1" profile primary pe_gb vlm_id vlm_gpu sets
        profile="$(plan_get "$plan" GPU_PROFILE)"
        [[ -n "$profile" ]] || return 0
        primary="$(plan_get "$plan" FRAME_ENGINE_GPU_ID)"
        primary="${primary%%,*}"
        sets="$(plan_get "$plan" ENCODER_SETS)"
        printf '  MEM  Engine models: %s GB on GPU %s (profile %s)\n' "$(_engine_need_gb "$profile")" "$primary" "$profile"
        if _plan_installs_pe "$plan" && pe_gb="$(pe_need_gb "$(crop_size_setting)")"; then
            printf '  MEM  PE encoders: %s GB on each engine card\n' "$pe_gb"
        fi
        if [[ "$sets" == mobileclip || "$sets" == both ]]; then
            printf '  MEM  MobileCLIP2-S2: %s GB on GPU %s\n' "$(mobileclip_need_gb)" "$primary"
        fi
        printf '  MEM  Frame engine: region %s MiB, pool %s MiB, %s decode lane(s) on GPU %s\n' \
            "$(plan_get "$plan" OP_FRAME_ENGINE_INPUT_MIB)" "$(plan_get "$plan" OP_FRAME_ENGINE_POOL_MIB)" \
            "$(plan_get "$plan" OP_FRAME_ENGINE_LANES)" "$primary"
        vlm_id="$(plan_get "$plan" VLM_CATALOG_ID)"
        vlm_gpu="$(plan_get "$plan" VLM_GPU_ID)"
        if _has_tier vlm && [[ -n "$vlm_id" ]]; then
            printf '  MEM  VLM: about %s GB on GPU %s (%s)\n' "$(vlm_catalog_field "$vlm_id" vram_gb)" "$vlm_gpu" "$vlm_id"
        fi
    }

    # gpu_enc_line PLAN: the "  ENC  library encoder: <label> (<licence>)" line of a plan that chose its
    # encoder; with both sets built it names the one that serves first and the other as also built.
    gpu_enc_line() {
        local plan="$1" sets active
        sets="$(plan_get "$plan" ENCODER_SETS)"
        active="$(plan_get "$plan" ENCODER)"
        case "$sets" in
            pe) printf '  ENC  library encoder: %s\n' "$ENCODER_PE_LABEL" ;;
            mobileclip) printf '  ENC  library encoder: %s\n' "$ENCODER_MOBILECLIP_LABEL" ;;
            both)
                if [[ "$active" == mobileclip ]]; then
                    printf '  ENC  library encoder: %s; %s also built\n' "$ENCODER_MOBILECLIP_LABEL" "$ENCODER_PE_LABEL"
                else
                    printf '  ENC  library encoder: %s; %s also built\n' "$ENCODER_PE_LABEL" "$ENCODER_MOBILECLIP_LABEL"
                fi
                ;;
        esac
    }

    # gpu_plan_off_line PLAN: one "  OFF  a (why), b (why)" line naming what the plan leaves out, read
    # from the plan's own values (its tiers, SEGMENTER_GPU_ID, VLM_CATALOG_ID, ENCODER_SETS); a refused
    # plan has no tiers and prints nothing. OCR is installed on every profile, so it is never named here.
    gpu_plan_off_line() {
        local plan="$1" tiers off=() why="tier off"
        tiers="$(plan_get "$plan" tiers)"
        [[ -n "$tiers" ]] || return 0
        case "$(plan_get "$plan" FOOTPRINT)" in
            tiny | small) why="not in the $(plan_get "$plan" FOOTPRINT) footprint's tiers" ;;
        esac
        # shellcheck disable=SC2034  # read by _has_tier
        local SELECTED_TIERS="${tiers//,/ }"
        _plan_installs_pe "$plan" || off+=("pe (library encoder $(plan_get "$plan" ENCODER), curation off)")
        _has_tier curation || off+=("curation (${why})")
        if ! _has_tier segmenter; then
            off+=("segmenter (${why})")
        elif [[ -z "$(plan_get "$plan" SEGMENTER_GPU_ID)" ]]; then
            off+=("segmenter (no room)")
        fi
        if ! _has_tier vlm; then
            off+=("vlm (${why})")
        elif [[ -z "$(plan_get "$plan" VLM_CATALOG_ID)" ]]; then
            off+=("local VLM (no room)")
        fi
        _has_tier trainer || off+=("trainer (${why})")
        local joined="" item
        for item in "${off[@]}"; do joined+="${joined:+, }${item}"; done
        printf '  OFF  %s\n' "${joined:-nothing}"
    }

    # model_cache_resolved -> the absolute folder OP_MODEL_CACHE_DIR names (--model-cache or the
    # environment, else the install's .env; a relative value is taken against the install dir), or
    # nothing when it is not set and the folders stay inside the install dir.
    model_cache_resolved() {
        local v="${OP_MODEL_CACHE_DIR:-}"
        [[ -n "$v" ]] || v="$(read_env_var "$ENV_FILE" OP_MODEL_CACHE_DIR 2> /dev/null || true)"
        [[ -n "$v" ]] || return 0
        case "$v" in
            /*) realpath -m -s -- "$v" ;;
            *) realpath -m -s -- "${OP_REAL_DIR}/${v}" ;;
        esac
    }

    # model_cache_check: refuse a model cache folder the invoking user cannot use -- a file, or a folder
    # (or, for one that does not exist yet, the nearest existing parent) that is not writable. It changes
    # nothing: the folders are made later as this user (scripts/lib/bind_dirs.sh), never by Docker.
    model_cache_check() {
        local dir probe
        dir="$(model_cache_resolved)"
        [[ -n "$dir" ]] || return 0
        [[ ! -e "$dir" || -d "$dir" ]] || die "--model-cache / OP_MODEL_CACHE_DIR ${dir} is a file, not a folder" "$EXIT_USAGE"
        probe="$dir"
        while [[ ! -e "$probe" ]]; do probe="$(dirname -- "$probe")"; done
        [[ -d "$probe" ]] || die "--model-cache / OP_MODEL_CACHE_DIR ${dir}: ${probe} is a file, not a folder" "$EXIT_USAGE"
        [[ -w "$probe" && -x "$probe" ]] || die "--model-cache / OP_MODEL_CACHE_DIR ${dir} is not writable by $(id -un) (${probe}); pick a folder you can write to" "$EXIT_USAGE"
    }

    # model_store_resolved -> OP_MODEL_STORE_DIR (--model-store or the environment, else the install's .env),
    # or nothing when the install has no model store.
    model_store_resolved() {
        local v="${OP_MODEL_STORE_DIR:-}"
        [[ -n "$v" ]] || v="$(read_env_var "$ENV_FILE" OP_MODEL_STORE_DIR 2> /dev/null || true)"
        printf '%s' "$v"
    }

    # model_store_preflight: refuse a model store that is not one, before anything is changed. It makes nothing.
    # Where it may lie is checked with the model cache's folders (model_store_check, scripts/lib/bind_dirs.sh).
    model_store_preflight() {
        local dir name
        dir="$(model_store_resolved)"
        [[ -n "$dir" ]] || return 0
        [[ "$dir" == /* ]] || die "--model-store / OP_MODEL_STORE_DIR ${dir} is not an absolute path" "$EXIT_USAGE"
        for name in pytorch_models huggingface vllm sam3; do
            [[ -d "${dir}/${name}" && -r "${dir}/${name}" && -x "${dir}/${name}" ]] \
                || die "the model store ${dir} has no readable folder ${name}/ (--model-store / OP_MODEL_STORE_DIR): nothing is made there; fill the store or unset the setting" "$EXIT_USAGE"
        done
    }

    # _df_row <path> -> "<filesystem>|<mount point>|<free KiB>" of the filesystem that holds <path>
    _df_row() {
        df -Pk "$1" 2> /dev/null | awk 'NR==2 { print $1 "|" $6 "|" $4 }'
    }

    # disk_preflight "<tiers, space separated>" -- refuses (unless --force) when the disk cannot hold the
    # install, and says which disk. Container images are pulled into Docker's data root; models, data and
    # caches (the headroom) live under the install dir. On one filesystem the two add up; on two, each
    # is checked on its own. An upgrade already holds its models, data and caches under the install dir:
    # on a shared filesystem only the growth needs room, never less than the headroom. It changes
    # nothing, and an upgrade runs it before the backup and the file switch, so a refusal leaves the
    # install as it was.
    disk_preflight() {
        # shellcheck disable=SC2034  # read by _has_tier
        local SELECTED_TIERS="$1"
        local image_gb=47 headroom=20 present=0 estimate need
        _has_tier curation && image_gb=$((image_gb + 5))
        _has_tier segmenter && image_gb=$((image_gb + 11))
        _has_tier vlm && image_gb=$((image_gb + 34))
        _has_tier trainer && image_gb=$((image_gb + 29))
        _has_tier video && image_gb=$((image_gb + 12))
        estimate=$((image_gb + headroom))
        [[ "$DIR_STATE" == owned ]] && present="$(installed_gb "$OP_REAL_DIR")"

        # The target filesystem, not the dry run's scratch copy: the nearest
        # existing ancestor of the real install dir (it may not exist yet).
        local df_target="$OP_REAL_DIR" root row_dir row_root=""
        while [[ ! -e "$df_target" && "$df_target" != / ]]; do df_target="$(dirname -- "$df_target")"; done
        row_dir="$(_df_row "$df_target")"
        root="$(docker info --format '{{.DockerRootDir}}' 2> /dev/null || true)"
        [[ -n "$root" ]] && row_root="$(_df_row "$root")"
        local free_dir="${row_dir##*|}" free_root="${row_root##*|}"
        if ! [[ "$free_dir" =~ ^[0-9]+$ ]]; then
            log_warn "could not check free disk space on ${df_target}"
            return 0
        fi
        free_dir=$((free_dir / 1024 / 1024))
        local shared=1
        if [[ "$free_root" =~ ^[0-9]+$ ]]; then
            free_root=$((free_root / 1024 / 1024))
            [[ "${row_dir%|*}" == "${row_root%|*}" ]] || shared=0
        else
            log_warn "could not check free disk space on Docker's data root; counting the images against ${OP_REAL_DIR}'s filesystem"
        fi

        local problem=""
        if ((shared)); then
            need=$estimate
            if [[ "$DIR_STATE" == owned ]]; then
                need=$((estimate - present))
                ((need < headroom)) && need=$headroom
            fi
            if ((free_dir < need)); then
                local how=""
                [[ "$DIR_STATE" == owned ]] && how=" (estimate ${estimate} GB, already installed ${present} GB)"
                problem="need ~${need} GB free on ${OP_REAL_DIR}'s filesystem${how}, have ${free_dir} GB"
            fi
        else
            if ((free_root < image_gb)); then
                problem="need ~${image_gb} GB free for the images in Docker's data root ${root}, have ${free_root} GB"
            fi
            if ((free_dir < headroom)); then
                problem="${problem:+${problem}; }need ~${headroom} GB free on ${OP_REAL_DIR}'s filesystem for models, data and caches, have ${free_dir} GB"
            fi
        fi
        # A model cache on another filesystem (OP_MODEL_CACHE_DIR, often a NAS) holds the downloaded
        # models, so it needs the models' share of the headroom on its own.
        local cache_dir cache_row
        cache_dir="$(model_cache_resolved)"
        if [[ -n "$cache_dir" ]]; then
            df_target="$cache_dir"
            while [[ ! -e "$df_target" && "$df_target" != / ]]; do df_target="$(dirname -- "$df_target")"; done
            cache_row="$(_df_row "$df_target")"
            if [[ "${cache_row%%|*}" != "${row_dir%%|*}" && "${cache_row##*|}" =~ ^[0-9]+$ ]] \
                && ((${cache_row##*|} / 1024 / 1024 < headroom)); then
                problem="${problem:+${problem}; }need ~${headroom} GB free for the model cache on ${cache_dir}'s filesystem, have $((${cache_row##*|} / 1024 / 1024)) GB"
            fi
        fi
        [[ -z "$problem" ]] && return 0
        if [[ "$OP_FORCE" == 1 ]]; then
            log_warn "${problem} (continuing: --force)"
            return 0
        fi
        die "${problem} (use --force to try anyway)"
    }

    do_install() {
        local mode="$1" existing=0 plan rec tiers_arg="" KEPT_GPU_PLAN=0 disk_checked=0
        model_cache_check
        model_store_preflight
        if [[ -f "$STATE_FILE" ]]; then
            require_owned_install
            [[ -n "$(state_get version || true)" ]] && existing=1
        fi
        if [[ "$mode" == repair ]]; then
            ((existing)) || die "--repair needs an existing install (no ${STATE_FILE})"
            FORCED_REF="$(state_get version)"
            FORCED_MODE="$(state_get mode)"
            [[ -n "$FORCED_REF" && "$FORCED_MODE" =~ ^(release|branch)$ ]] || die "state.json has no usable version to repair"
            if [[ "$FORCED_MODE" == release ]]; then
                validate_version "$FORCED_REF" || die "state.json version '${FORCED_REF}' is not a release tag"
            else
                [[ "$FORCED_REF" =~ ^[0-9a-f]{40}$ ]] || die "state.json branch ref is not a commit SHA"
                OP_BRANCH="${OP_BRANCH:-${FORCED_REF:0:12}}"
            fi
            if [[ "$(state_get image_mode)" == tag && -z "$OP_IMAGE_TAG" ]]; then
                OP_IMAGE_TAG="$(state_get image_tag)"
                [[ "$OP_IMAGE_REPO" == "$OP_IMAGE_NAMESPACE" ]] && OP_IMAGE_REPO="$(read_env_var "$ENV_FILE" OP_IMAGE_REPO || echo "$OP_IMAGE_REPO")"
            fi
        fi
        if ((existing)); then
            # A re-run or upgrade keeps what is installed unless told otherwise.
            if [[ -z "$OP_IMAGE_REPO_GIVEN" ]]; then
                OP_IMAGE_REPO="$(read_env_var "$ENV_FILE" OP_IMAGE_REPO || echo "$OP_IMAGE_REPO")"
            fi
            if [[ -z "$OP_TIERS" ]]; then
                OP_TIERS="$(state_get tiers)"
                OP_TIERS="${OP_TIERS// /,}"
                log_info "keeping the installed tiers: ${OP_TIERS} (pass --tiers to change them)"
            fi
            if [[ "$(state_get control_plane_only)" == 1 || -f "${OP_DIR}/docker-compose.cpu.yml" ]]; then
                die "this install was made with --control-plane-only. $RETIRED_CONTROL_PLANE_ONLY" "$EXIT_USAGE"
            fi
            if [[ "$(state_get with_monitoring)" == 1 ]]; then
                OP_WITH_MONITORING=1
            fi
            INSTALLED_AT="$(state_get installed_at || true)"
        elif [[ "$DIR_STATE" == forced ]]; then
            local envp
            envp="$(read_env_var "$ENV_FILE" COMPOSE_PROJECT_NAME || true)"
            if [[ -n "$envp" && -z "$_OP_PROJECT_FLAG" ]]; then
                OP_PROJECT="$envp"
            fi
        fi
        [[ -n "$INSTALLED_AT" ]] || INSTALLED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

        # --- preflight: docker, collisions (fail closed) ----------------------
        log_step "Preflight"
        require_docker
        guard_projects
        if [[ ! -f "$STATE_FILE" && "$OP_DRY_RUN" != 1 ]]; then
            # Claim the dir now that the project name is known to be free, so an
            # interrupted install can be resumed (and only resumed) by this installer.
            state_write
        fi
        local rt
        rt="$(docker_runtime_has_nvidia)"
        case "$rt" in
            1) log_info "Docker has the nvidia runtime registered" ;;
            0) log_warn "Docker lists no nvidia runtime; relying on the --gpus container probe" ;;
            *) log_warn "could not determine Docker's runtimes; relying on the --gpus container probe" ;;
        esac

        # --- release artifacts --------------------------------------------------
        log_step "Release"
        if [[ -n "$FORCED_REF" ]]; then
            RESOLVED_REF="$FORCED_REF"
            RESOLVED_MODE="$FORCED_MODE"
        elif [[ -n "${_OP_BOOT_REF:-}" && -z "$OP_VERSION" && -z "$OP_BRANCH" ]]; then
            RESOLVED_REF="$_OP_BOOT_REF"
            RESOLVED_MODE="$_OP_BOOT_MODE"
        else
            resolve_install_ref
        fi
        INSTALL_REF="$RESOLVED_REF"
        if [[ "$RESOLVED_MODE" == branch ]]; then
            log_warn "================================================================"
            log_warn " TESTING install from branch ${OP_BRANCH} at ${RESOLVED_REF:0:12}"
            log_warn " Not reproducible: files are not checksum-verified and images"
            log_warn " run by the sha-${RESOLVED_REF:0:12} tag."
            log_warn "================================================================"
            [[ -n "$OP_IMAGE_TAG" ]] || OP_IMAGE_TAG="sha-${RESOLVED_REF:0:12}"
        fi
        IMAGE_MODE=lock
        [[ -n "$OP_IMAGE_TAG" ]] && IMAGE_MODE=tag
        local prev
        prev="$(state_get version || true)"
        if ((existing)); then refuse_pre_070 "$prev" "$INSTALL_REF"; fi
        local resumed=0
        if ((existing)) && load_unfinished_upgrade; then resumed=1; fi
        # An upgrade's tiers are the installed ones (or --tiers), so its disk is known now: refuse here,
        # before the consent prompt, the backup, the file switch and the stop of the running services.
        # A new install learns its tiers from the GPU plan and checks below.
        # Narrowing a product install to the engine would leave its database and services running unmanaged.
        local installed_tiers=""
        ((existing == 0)) || installed_tiers="$(state_get tiers || true)"
        if ((existing)) && [[ ",${OP_TIERS}," == *",engine,"* && " ${installed_tiers//,/ } " != *" engine "* ]]; then
            die "--tiers engine is for a new install, and this one holds the product: install the engine alone in its own folder (--dir and --project)" "$EXIT_USAGE"
        fi
        if ((existing)) && [[ -n "$OP_TIERS" ]]; then
            tiers_validate "$OP_TIERS" || exit "$EXIT_USAGE"
            disk_preflight "$(tiers_close_dependencies "$OP_TIERS")"
            disk_checked=1
        fi
        local upgrading=0
        if ((existing)) && [[ -n "$prev" && "$prev" != "$INSTALL_REF" && "$mode" != repair ]]; then
            upgrading=1
            log_info "upgrade: $(_short_ref "$prev") -> $(_short_ref "$INSTALL_REF")"
            if ((resumed)); then
                require_destructive_consent "Resume the interrupted upgrade of ${OP_PROJECT} from $(_short_ref "$UPGRADE_FROM_VERSION") to $(_short_ref "$INSTALL_REF") (the backup taken before it is kept)"
            else
                require_destructive_consent "Upgrade ${OP_PROJECT} from $(_short_ref "$prev") to $(_short_ref "$INSTALL_REF") (files are backed up first)"
            fi
        fi
        fetch_release_artifacts "$INSTALL_REF" "$RESOLVED_MODE" "${OP_DIR}/.install/staging"
        log_success "release $(_short_ref "$INSTALL_REF") downloaded$([[ "$RESOLVED_MODE" == branch ]] || echo " and verified")"
        ((upgrading)) && handoff_to_release_installer "${OP_DIR}/.install/staging"
        # Before the backup, the file switch and every file this run would make: data without .env or without their
        # password is a stop, never a new file (the real folder is read, also in a dry run).
        # shellcheck source=scripts/lib/lost_files.sh
        source "${OP_DIR}/.install/staging/scripts/lib/lost_files.sh"
        local accept_lost="${OP_ACCEPT_LOST_FILES:-}"
        [[ "$ACCEPT_LOST_FILES" != 1 ]] || accept_lost="$OP_PROJECT"
        OP_ACCEPT_LOST_FILES="$accept_lost" lost_files_refuse "$OP_REAL_DIR" --project "$OP_PROJECT" --data-dir "$OP_DATA_DIR" --backup-dir "$OP_BACKUP_DIR" \
            || exit "$EXIT_CONSENT"
        if ((existing)) && [[ ! -s "$ENV_FILE" ]]; then
            # A new .env is this version's; the dump before an upgrade runs the installed one.
            ((! upgrading)) || die "an upgrade needs the .env of the installed version. Put it back, or write ${OP_REAL_DIR}/.env by hand with COMPOSE_PROJECT_NAME=${OP_PROJECT} and, if the data lie in a folder of their own, OP_DATA_DIR=<that folder>; then upgrade" "$EXIT_CONSENT"
            write_first_env "${OP_DIR}/.install/staging/env.template"
        fi
        # An install that never reached its health check and has taken no pre-upgrade backup was stopped
        # part way (model builds, say): it holds no data and no migrated schema, so there is nothing to
        # back up and the dump would only fail. The run resumes it instead.
        local unfinished=0
        if ((existing)) && [[ "$(state_get health || true)" == not-run ]] \
            && [[ -z "$(find "${OP_DIR}/backups" -mindepth 1 -maxdepth 1 -print -quit 2> /dev/null)" ]]; then
            unfinished=1
            log_info "the earlier install never finished: resuming it (nothing to back up yet)"
        fi
        if ((existing && ! unfinished && ! resumed)); then
            local bdir
            # The backup starts postgres with the CURRENT install's files and .env; only the library that
            # builds the file list comes from the new, verified release.
            load_compose_files_lib "${OP_DIR}/.install/staging"
            bdir="$(backup_install)" || die "could not back up the current install; its files, .env and state were not changed"
            log_info "backed up the current install to ${bdir}"
            # From here every file is the new release's until the commit below: a stop before it puts them back.
            if [[ "$OP_DRY_RUN" != 1 ]]; then
                # Any run that backs up can change the images and so the schema: until the new release has
                # migrated the database and passed its health check, a re-run resumes from this backup.
                state_mark_upgrade "$prev" "$(state_get image_tag || true)" "backups/$(basename "$bdir")"
                _OP_UNDO_VERSION="$(_short_ref "$prev")"
                _OP_UNDO_DIR="$bdir"
            fi
        fi
        # install_staged replaces the installed manifest and removes the staging folder, so both manifests the
        # prune compares are copied first.
        local old_manifest="${OP_DIR}/.install/old-manifest.txt" new_manifest="${OP_DIR}/.install/new-manifest.txt"
        rm -f "$old_manifest" "$new_manifest"
        [[ ! -f "${OP_DIR}/release-manifest.txt" ]] || cp -p "${OP_DIR}/release-manifest.txt" "$old_manifest"
        cp -p "${OP_DIR}/.install/staging/release-manifest.txt" "$new_manifest"
        install_staged "${OP_DIR}/.install/staging"
        prune_dropped_files "$old_manifest" "$new_manifest"
        rm -f "$old_manifest" "$new_manifest"

        # Only now, from verified files, is any library sourced.
        # shellcheck source=scripts/lib/vlm_catalog.sh
        source "${OP_DIR}/scripts/lib/vlm_catalog.sh"
        # shellcheck source=scripts/lib/model_setup.sh
        source "${OP_DIR}/scripts/lib/model_setup.sh"
        # shellcheck source=scripts/lib/image_keys.sh
        source "${OP_DIR}/scripts/lib/image_keys.sh"
        # shellcheck source=scripts/lib/host_sizing.sh
        source "${OP_DIR}/scripts/lib/host_sizing.sh"
        # shellcheck source=scripts/lib/env_generator.sh
        source "${OP_DIR}/scripts/lib/env_generator.sh"
        # shellcheck source=scripts/lib/secrets_control_plane.sh
        source "${OP_DIR}/scripts/lib/secrets_control_plane.sh"
        # shellcheck source=scripts/lib/retired_env.sh
        source "${OP_DIR}/scripts/lib/retired_env.sh"
        # shellcheck source=scripts/lib/settings_import.sh
        source "${OP_DIR}/scripts/lib/settings_import.sh"
        # shellcheck source=scripts/lib/model_renames.sh
        source "${OP_DIR}/scripts/lib/model_renames.sh"
        # shellcheck source=scripts/lib/legacy_models.sh
        source "${OP_DIR}/scripts/lib/legacy_models.sh"
        # shellcheck source=scripts/lib/segmenter_weights.sh
        source "${OP_DIR}/scripts/lib/segmenter_weights.sh"
        # shellcheck source=scripts/lib/cropwright_access.sh
        source "${OP_DIR}/scripts/lib/cropwright_access.sh"
        # shellcheck source=scripts/lib/data_dir.sh
        source "${OP_DIR}/scripts/lib/data_dir.sh"
        # shellcheck source=scripts/lib/backup_nas.sh
        source "${OP_DIR}/scripts/lib/backup_nas.sh"
        # shellcheck source=scripts/lib/bind_dirs.sh
        source "${OP_DIR}/scripts/lib/bind_dirs.sh"
        # shellcheck source=scripts/lib/ports.sh
        source "${OP_DIR}/scripts/lib/ports.sh"
        load_compose_files_lib "$OP_DIR"
        # shellcheck source=scripts/lib/install_summary.sh
        source "${OP_DIR}/scripts/lib/install_summary.sh"
        # shellcheck source=scripts/lib/api_ready.sh
        source "${OP_DIR}/scripts/lib/api_ready.sh"
        # shellcheck source=scripts/lib/source_roots.sh
        source "${OP_DIR}/scripts/lib/source_roots.sh"
        # shellcheck source=scripts/lib/setup_access.sh
        source "${OP_DIR}/scripts/lib/setup_access.sh"
        # shellcheck source=scripts/lib/transcribe.sh
        source "${OP_DIR}/scripts/lib/transcribe.sh"
        if [[ -n "$TRANSCRIBE_URL_FLAG" ]]; then
            TRANSCRIBE_URL_FLAG="$(transcribe_normalize_url "$TRANSCRIBE_URL_FLAG")" || exit "$EXIT_USAGE"
        fi
        # A 0.7.0 .env is upgraded in place (renamed and removed names, old file kept) before the
        # refusal, which then only stops what has no safe migration.
        if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
            migrate_retired_env "$ENV_FILE" --dry-run
        else
            migrate_retired_env "$ENV_FILE" || die "the .env upgrade stopped: see the message above" "$EXIT_USAGE"
        fi
        # 0.7.0 kept the source weights in ./pytorch_models; with no OP_MODEL_CACHE_DIR they live in
        # ./cache/pytorch_models now. Move the folder first: the plate model rename below reads the new place.
        # (OP_REAL_DIR, not OP_DIR: a dry run works on a scratch copy that holds no weights.)
        if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
            model_cache_move_weights "$OP_REAL_DIR" --dry-run || die "weights folder move: see the message above" "$EXIT_USAGE"
        else
            model_cache_move_weights "$OP_REAL_DIR" || die "weights folder move: see the message above" "$EXIT_USAGE"
        fi
        # The plate models changed names in 0.8.0: carry the supplied detector, the converted model folders
        # and the preload names over (copies the detector, never deletes it).
        if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
            migrate_model_renames "$(dirname -- "$ENV_FILE")" --dry-run || die "plate model rename: see the message above" "$EXIT_USAGE"
        else
            migrate_model_renames "$(dirname -- "$ENV_FILE")" || die "plate model rename: see the message above" "$EXIT_USAGE"
        fi
        if [[ "${OP_DRY_RUN:-0}" == "1" ]]; then
            refuse_retired_env "$ENV_FILE" --migratable-ok
        else
            refuse_retired_env "$ENV_FILE"
        fi

        local from_070=0
        if ((existing)) && [[ ! -e "${OP_DIR}/.install/env-rewritten-0.8.0" ]]; then from_070=1; fi
        # before env_generate writes that marker, so a run that stops later says it again
        if ((from_070)); then settings_import_keep_plate_models "$OP_DIR" "$OP_REAL_DIR"; fi
        _env_msg="$(env_generate "${OP_DIR}/env.template" "$ENV_FILE")" || die "could not create ${ENV_FILE}"
        [[ -z "$_env_msg" ]] || log_info "$_env_msg"
        env_set COMPOSE_PROJECT_NAME "$OP_PROJECT"
        # Without a primary ingest detector /ingest answers 503 on a fresh install. 0.7.0 wrote its default
        # (yolov11_small_trt_end2end) into .env, so an upgrade from it follows the new default; any other value
        # is the person's choice and stays.
        DETECTOR_SWITCHED=0
        if ((from_070)) && [[ "$(read_env_var "$ENV_FILE" OP_INGEST_PRIMARY_DETECTOR_MODEL || true)" == yolov11_small_trt_end2end ]]; then
            env_set OP_INGEST_PRIMARY_DETECTOR_MODEL yolo26_small_trt
            # shellcheck disable=SC2034  # read by print_summary (scripts/lib/install_summary.sh)
            DETECTOR_SWITCHED=1
            log_info "the default detector is now yolo26_small_trt (was yolov11_small_trt_end2end)"
        else
            env_set_default OP_INGEST_PRIMARY_DETECTOR_MODEL yolo26_small_trt
        fi

        # A re-run keeps the installed catalog VLM unless --vlm-model-id says
        # otherwise: re-planning must never silently swap the model.
        if ((existing)) && [[ -z "$OP_VLM_CATALOG_ID" && -z "$OP_VLM_URL" && ",${OP_TIERS}," == *",vlm,"* ]]; then
            local kept_vlm
            kept_vlm="$(read_env_var "$ENV_FILE" VLM_CATALOG_ID || true)"
            if [[ -n "$kept_vlm" && -n "$(vlm_catalog_field "$kept_vlm" hf_repo 2> /dev/null || true)" ]]; then
                OP_VLM_CATALOG_ID="$kept_vlm"
                log_info "keeping the installed VLM: ${kept_vlm} (pass --vlm-model-id to change it)"
            fi
        fi

        # Likewise the installed GPU placement (also for tiers now off: a card that differs from the template's own was set by an earlier plan): re-planning from free VRAM would move services on an unchanged re-run.
        if ((existing)) && [[ -z "$OP_GPU_PLAN" ]]; then
            local kept_plan="" kv_id spec tv
            for spec in engine:FRAME_ENGINE_GPU_ID segmenter:SEGMENTER_GPU_ID vlm:VLM_GPU_ID trainer:OP_TRAIN_GPU_ORDER; do
                kv_id="$(read_env_var "$ENV_FILE" "${spec#*:}" || true)"
                [[ "${spec%%:*}" == trainer ]] && kv_id="${kv_id%%,*}"
                [[ -z "$kv_id" || ("${spec%%:*}" == vlm && -n "$OP_VLM_URL") ]] && continue
                template_get tv "${spec#*:}" || tv=""
                [[ "${spec%%:*}" == engine || ",${OP_TIERS}," == *",${spec%%:*},"* || "$kv_id" != "$tv" ]] && kept_plan+="${spec%%:*}=${kv_id//,/+},"
            done
            if [[ -n "$kept_plan" ]]; then
                OP_GPU_PLAN="${kept_plan%,}"
                KEPT_GPU_PLAN=1
                log_info "keeping the installed GPU placement: ${OP_GPU_PLAN} (pass --gpu-plan to change it)"
            fi
        fi

        # --- consent ------------------------------------------------------------
        require_bind_consent "$OP_BIND_ADDRESS"
        env_set OP_BIND_ADDRESS "$OP_BIND_ADDRESS"
        [[ ",${OP_TIERS}," == *",engine,"* ]] || resolve_public_url # the engine has no address people open
        storage_resolve "$existing"
        upload_direct_resolve
        # An explicit --data-dir wins; without it a value already in .env (the user's own, or the one
        # recorded by an earlier run) is left alone.
        [[ -z "$OP_DATA_DIR" ]] || env_set OP_DATA_DIR "$OP_DATA_DIR"
        # The backup folder is recorded the same way: a value given only to this run (flag or environment)
        # would otherwise be forgotten, and later backup commands would mount the empty default folder.
        [[ -z "$OP_BACKUP_DIR" ]] || env_set OP_BACKUP_DIR "$OP_BACKUP_DIR"
        # Likewise the model cache folder and the offline switch: only an explicit option or setting
        # changes what an earlier run recorded.
        [[ -z "$OP_MODEL_CACHE_DIR" ]] || env_set OP_MODEL_CACHE_DIR "$OP_MODEL_CACHE_DIR"
        [[ -z "$OP_MODEL_STORE_DIR" ]] || env_set OP_MODEL_STORE_DIR "$OP_MODEL_STORE_DIR"
        if [[ "$OP_OFFLINE_MODELS" == 1 ]]; then env_set HF_HUB_OFFLINE 1; fi
        if [[ -n "$OP_VLM_URL" ]]; then
            require_external_vlm_consent "$OP_VLM_URL"
        fi

        # --- GPUs and tiers -------------------------------------------------------
        log_step "GPUs"
        local raw_gpus gpus=""
        if ((existing)) && [[ "$OP_NO_START" != 1 && "$OP_DRY_RUN" != 1 ]]; then
            # Refuse a root-owned secrets/tls now: later it fails the LAN step, after the services are stopped.
            ensure_tls_dir "$OP_DIR" --check || die "cannot use ${OP_DIR}/secrets/tls; nothing was stopped or changed beyond this run's file backup" "$EXIT_VERIFY"
            stop_own_services_for_gpu_plan
        fi
        raw_gpus="$(gpu_query || true)"
        gpus="$(printf '%s\n' "$raw_gpus" | gpu_normalize)"
        if ((existing)) && [[ -n "$gpus" ]]; then
            gpus="$(gpu_subtract_own "$gpus" "$(gpu_own_usage)")"
        fi
        if [[ "$OP_FORCE_CPU" == 1 || -z "$gpus" ]]; then
            log_error "$([[ "$OP_FORCE_CPU" == 1 ]] && echo "--cpu on its own cannot work" || echo "No usable NVIDIA GPU"). There is no CPU inference path today."
            log_error "The frame engine needs an NVIDIA GPU and the NVIDIA container runtime; install on a host that has both."
            exit "$EXIT_GPU"
        fi
        resolve_footprint "$gpus" "$existing"
        resolve_layout "$existing"
        if [[ -z "$OP_TIERS" ]] && ((! existing)); then
            OP_TIERS="$(footprint_value "$FOOTPRINT" OP_DEFAULT_TIERS)"
        fi
        if [[ -n "$OP_TIERS" ]]; then
            tiers_validate "$OP_TIERS" || exit "$EXIT_USAGE"
            tiers_arg="$(tiers_close_dependencies "$OP_TIERS")"
        fi
        if [[ -n "$OP_VLM_URL" && " $tiers_arg " == *" vlm "* ]]; then
            die "choose either the local vlm tier or --vlm-remote, not both" "$EXIT_USAGE"
        fi
        local remote=0
        [[ -n "$OP_VLM_URL" ]] && remote=1
        resolve_encoder_request
        local -a plan_args=("force=${OP_FORCE}" "vlm_id=${OP_VLM_CATALOG_ID}" "gpu_plan=${OP_GPU_PLAN}" "profile=${GPU_PROFILE_FLAG}" "remote=${remote}" "crop_size=$(crop_size_setting)" "encoder=${ENC_REQUEST}" "active=${ENC_ACTIVE}" "footprint=${FOOTPRINT}")
        if ! plan="$(recommend_plan "$gpus" "$tiers_arg" "${plan_args[@]}")"; then
            print_gpu_plan "$plan"
            die "GPU plan refused: $(plan_get "$plan" refuse)" "$EXIT_GPU"
        fi
        if [[ "$(plan_get "$plan" ENCODER_SETS)" == ask ]]; then
            require_mobileclip_consent "$plan"
            ENC_REQUEST=mobileclip
            ENC_ACTIVE=mobileclip
            plan_args+=("encoder=mobileclip" "active=mobileclip")
            plan="$(recommend_plan "$gpus" "$tiers_arg" "${plan_args[@]}")" || die "GPU plan refused: $(plan_get "$plan" refuse)" "$EXIT_GPU"
        fi
        print_gpu_plan "$plan"
        local busy line
        while read -r line; do
            [[ "$line" =~ ^[0-9]+$ ]] || continue
            busy="$(nvidia-smi -i "$line" --query-compute-apps=pid --format=csv,noheader 2> /dev/null | grep -c . || true)"
            ((busy > 0)) && log_info "GPU ${line}: ${busy} other process(es) hold VRAM"
        done < <(printf '%s\n' "$plan" | sed -n -E 's/^warn=GPU ([0-9]+):.*in use.*/\1/p')
        rec="$(plan_get "$plan" recommended_tiers)"
        if [[ -z "$tiers_arg" && ",${rec}," == *",segmenter,"* ]] && ! hf_token_available \
            && { [[ "$OP_UNATTENDED" == 1 ]] || ! tty_usable; }; then
            rec="${rec//,segmenter/}"
            log_warn "the segmenter tier needs a HuggingFace token (SAM 3 is gated) and none was given: not selected (set HF_TOKEN_FILE and add --tiers ...,segmenter)"
        fi
        if [[ -z "$tiers_arg" ]]; then
            local chosen="$rec"
            if [[ "$OP_UNATTENDED" != 1 ]] && tty_usable; then
                chosen="$(select_tiers_interactive "$rec")"
            fi
            tiers_arg="$(tiers_close_dependencies "$chosen")"
            if ! plan="$(recommend_plan "$gpus" "$tiers_arg" "${plan_args[@]}")"; then
                die "GPU plan refused: $(plan_get "$plan" refuse)" "$EXIT_GPU"
            fi
        fi
        SELECTED_TIERS="$(tiers_close_dependencies "$(plan_get "$plan" tiers)")"
        video_licence_gate
        ! _has_tier engine || engine_tier_refuse_options
        VLM_PICK="$(plan_get "$plan" VLM_CATALOG_ID)"
        local key val profile_flip=0 installed_profile installed_lib=0 planned_lib=0
        # Adding or dropping the curation tier moves the install between the `library` profile and the card's own
        # standard or full: the installed profile and its engine sizes are not kept across that change, like across a
        # footprint change. A smaller profile (a small card's, or one asked for with --profile) is kept as ever.
        # The change is read from the tiers the install recorded, not from its profile: an install whose tiers did not
        # change keeps its profile (a library-only install made before the library profile holds `full`, and an upgrade
        # that names no --profile must not shrink its model set).
        installed_profile="$(read_env_var "$ENV_FILE" GPU_PROFILE || true)"
        tiers_lack_curation "$(state_get tiers || true)" && installed_lib=1
        [[ "$(plan_get "$plan" GPU_PROFILE)" == library ]] && planned_lib=1
        [[ "$installed_profile" =~ ^(standard|library|full)$ ]] && ((installed_lib != planned_lib)) && profile_flip=1
        # Otherwise the installed profile and engine sizes stand unless --profile names one, also when --gpu-plan
        # places the services anew. The exception is a plan that moves the engine to a card too small to hold the
        # installed profile, judged by the card's total memory, which other processes do not move.
        local keep_sizes=0 installed_card engine_card card_mib
        local -A kept_size=()
        if ((existing && FOOTPRINT_CHANGED == 0 && profile_flip == 0)) && [[ -z "$GPU_PROFILE_FLAG" && -n "$installed_profile" ]]; then
            keep_sizes=1
            installed_card="$(read_env_var "$ENV_FILE" FRAME_ENGINE_GPU_ID || true)"
            engine_card="$(plan_get "$plan" FRAME_ENGINE_GPU_ID)"
            if [[ -n "$installed_card" && "${installed_card%%,*}" != "${engine_card%%,*}" ]]; then
                card_mib="$(awk -v id="${engine_card%%,*}" '$1 == id { print $2 }' <<< "$gpus")"
                (($(_engine_need_gb "$installed_profile") <= $(_engine_need_gb "$(_profile_for_free_mib "$card_mib")"))) || keep_sizes=0
            fi
        fi
        if ((keep_sizes)); then
            # An install without these sizes (0.7.0) gets the kept profile's, not the planned profile's.
            read -r "kept_size[OP_FRAME_ENGINE_INPUT_MIB]" "kept_size[OP_FRAME_ENGINE_POOL_MIB]" \
                "kept_size[OP_FRAME_ENGINE_BUDGET_MIB]" "kept_size[OP_FRAME_ENGINE_LANES]" \
                "kept_size[OP_FRAME_ENGINE_WORKERS]" <<< "$(_frame_engine_sizes_for_profile "$installed_profile")"
            [[ "$installed_profile" == "$(plan_get "$plan" GPU_PROFILE)" ]] \
                || log_info "keeping the installed GPU profile: ${installed_profile} (pass --profile to change it)"
        fi
        for key in FRAME_ENGINE_GPU_ID API_GPU_ID SEGMENTER_GPU_ID VLM_GPU_ID EVALUATOR_GPU_ID MEDIA_GPU_ID \
            OP_TRAIN_GPU_ORDER OP_TRAIN_DEFAULT_GPUS OP_GPU_ALLOWED_IDS GPU_PROFILE VIDEO_ENGINE_0_GPU_ID \
            OP_FRAME_ENGINE_INPUT_MIB OP_FRAME_ENGINE_POOL_MIB OP_FRAME_ENGINE_BUDGET_MIB \
            OP_FRAME_ENGINE_LANES OP_FRAME_ENGINE_WORKERS; do
            val="${kept_size[$key]:-$(plan_get "$plan" "$key")}"
            # a re-run keeps installed values: free VRAM now includes this install's own services (#411)
            if [[ -n "$(read_env_var "$ENV_FILE" "$key" || true)" ]]; then
                case "$key" in
                    GPU_PROFILE | OP_FRAME_ENGINE_*) ((keep_sizes == 0)) || continue ;;
                    *) [[ "$KEPT_GPU_PLAN" != 1 || -n "$GPU_PROFILE_FLAG" ]] || continue ;;
                esac
                [[ "$key" != SEGMENTER_* || "$OP_GPU_PLAN" == *segmenter=* || " $(tiers_close_dependencies "$(plan_get "$plan" tiers)") " == *" segmenter "* ]] || continue
            fi
            if [[ -n "$OP_GPU_PLAN" || ("$key" == GPU_PROFILE && -n "$GPU_PROFILE_FLAG") ]]; then
                env_set "$key" "$val"
            else
                env_set_default "$key" "$val"
            fi
        done
        [[ -n "${OP_FACES_ENABLED:-}" ]] && env_set OP_FACES_ENABLED "$OP_FACES_ENABLED"
        OP_FACES_ENABLED="$(read_env_var "$ENV_FILE" OP_FACES_ENABLED || true)"
        export OP_FACES_ENABLED
        # The executor of the frame engine's networks (plan 09 section 8): written when asked for, else the installed
        # value stands. The engines group of the model setup reads both settings back from .env.
        [[ -n "$EXECUTOR_FLAG" ]] && env_set OP_FRAME_ENGINE_EXECUTOR "$EXECUTOR_FLAG"
        OP_FRAME_ENGINE_EXECUTOR="$(read_env_var "$ENV_FILE" OP_FRAME_ENGINE_EXECUTOR || true)"
        OP_FRAME_ENGINE_EXECUTOR_FAMILIES="$(read_env_var "$ENV_FILE" OP_FRAME_ENGINE_EXECUTOR_FAMILIES || true)"
        export OP_FRAME_ENGINE_EXECUTOR OP_FRAME_ENGINE_EXECUTOR_FAMILIES
        # The library encoder: written (a re-run keeps it), and the engine sets this install builds are the earlier
        # ones plus the asked-for ones (an encoder built once stays exported and loads on demand).
        local prev_sets prev_encoder
        prev_sets="$(state_get encoders || true)"
        prev_encoder="$ENC_CURRENT"
        if ((existing)); then
            [[ -n "$prev_sets" ]] || prev_sets=pe
            [[ -n "$prev_encoder" ]] || prev_encoder=pe
        fi
        OP_CORE_ENCODER="$(plan_get "$plan" ENCODER)"
        env_set OP_CORE_ENCODER "$OP_CORE_ENCODER"
        ENCODER_SETS_INSTALLED="$(encoder_sets_union "$prev_sets" "$(plan_get "$plan" ENCODER_SETS)")"
        MODEL_SETUP_BOTH_ENCODERS=0
        [[ "$ENCODER_SETS_INSTALLED" == both ]] && MODEL_SETUP_BOTH_ENCODERS=1
        export OP_CORE_ENCODER MODEL_SETUP_BOTH_ENCODERS
        if [[ -n "$prev_encoder" && "$prev_encoder" != "$OP_CORE_ENCODER" ]]; then
            log_warn "the library encoder changes from ${prev_encoder} to ${OP_CORE_ENCODER}: each library needs a re-embed (POST /curation/projects/{project}/library/encoder/re_embed), not a re-ingest. The ${prev_encoder} models stay exported and load on demand, so the old vectors can still be read until the re-embed is done"
        fi
        env_set OP_GPU_LABELS "$(printf '%s\n' "$raw_gpus" | gpu_labels)"
        env_set OP_REQUIRED_MODELS "$(model_setup_required_models "$SELECTED_TIERS")"
        GPU_PROFILE="$(read_env_var "$ENV_FILE" GPU_PROFILE)"
        GPU_PLAN_SUMMARY="engine=$(read_env_var "$ENV_FILE" FRAME_ENGINE_GPU_ID),segmenter=$(read_env_var "$ENV_FILE" SEGMENTER_GPU_ID),vlm=$(read_env_var "$ENV_FILE" VLM_GPU_ID),trainer=$(read_env_var "$ENV_FILE" OP_TRAIN_GPU_ORDER),profile=${GPU_PROFILE}"
        if _has_tier vlm; then
            [[ -n "$VLM_PICK" ]] || die "the vlm tier was selected but no catalog entry was chosen" "$EXIT_GPU"
            local maxi ctx
            maxi="$(vlm_catalog_field "$VLM_PICK" max_images)"
            ctx="$(vlm_catalog_field "$VLM_PICK" served_context)"
            env_set VLM_CATALOG_ID "$VLM_PICK"
            env_set VLM_MODEL "$(vlm_catalog_field "$VLM_PICK" hf_repo)"
            local vlm_pin
            vlm_pin="$(vlm_catalog_field "$VLM_PICK" revision)"
            [[ "$vlm_pin" =~ ^[0-9a-f]{40}$ ]] || die "the catalog row ${VLM_PICK} has no 40-hex revision; a model is only served at a pinned commit" "$EXIT_GPU"
            env_set VLM_REVISION "$vlm_pin"
            model_store_vlm_check "$OP_DIR" "$(vlm_catalog_field "$VLM_PICK" hf_repo)" "$vlm_pin" \
                || die "the model store does not hold the local VLM ${VLM_PICK} (see above)" "$EXIT_VERIFY"
            # The model's serving arguments too: a model chosen earlier by `openprocessor vlm use` left its own, and a
            # value the installer does not write would outlive the switch.
            env_set VLM_REASONING_PARSER "$(vlm_catalog_field "$VLM_PICK" reasoning_parser)"
            env_set VLM_CHAT_TEMPLATE "$(vlm_catalog_field "$VLM_PICK" chat_template)"
            env_set VLM_EXTRA_ARGS "$(vlm_catalog_field "$VLM_PICK" extra_args)"
            env_set VLM_SERVED_MODEL_NAME local-vlm
            env_set OP_VLM_MODEL local-vlm
            env_set OP_VLM_URL "http://vlm:8000/v1"
            env_set OP_LOCAL_VLM_ENDPOINT env
            env_set VLM_MAX_MODEL_LEN "$ctx"
            env_set VLM_LIMIT_MM_IMAGES "$maxi"
            env_set OP_VLM_MAX_IMAGES_PER_CALL "$maxi"
            env_set VLM_GPU_MEMORY_UTILIZATION "$(plan_get "$plan" VLM_GPU_MEMORY_UTILIZATION)"
            env_set VLM_GPU_TOTAL_MIB "$(plan_get "$plan" VLM_GPU_TOTAL_MIB)"
            log_info "local VLM: ${VLM_PICK} ($(read_env_var "$ENV_FILE" VLM_MODEL), status $(plan_get "$plan" vlm_status))"
            [[ "$(plan_get "$plan" vlm_status)" == tested ]] || log_warn "VLM ${VLM_PICK} is unverified/experimental; prefer a tested catalog entry"
        fi
        log_info "tiers: ${SELECTED_TIERS}"

        if [[ -n "$OP_VLM_URL" ]]; then
            env_set OP_VLM_URL "$OP_VLM_URL"
            env_set OP_VLM_MODEL "$OP_VLM_MODEL"
            if [[ -n "$OP_VLM_KEY_FILE" ]]; then
                check_secret_file "$OP_VLM_KEY_FILE" "--vlm-key-file" || exit "$EXIT_USAGE"
                (
                    umask 077
                    mkdir -p "${OP_DIR}/secrets/vlm"
                )
                chmod 700 "${OP_DIR}/secrets" "${OP_DIR}/secrets/vlm"
                local _vk
                _vk="$(< "$OP_VLM_KEY_FILE")"
                (
                    umask 077
                    printf '%s' "$_vk" > "${OP_DIR}/secrets/vlm/env_endpoint"
                )
                _vk=""
                chmod 600 "${OP_DIR}/secrets/vlm/env_endpoint"
                log_info "remote VLM key stored in secrets/vlm/env_endpoint (mode 600)"
            fi
        fi

        if [[ -n "$TRANSCRIBE_URL_FLAG" ]]; then
            env_set OP_TRANSCRIBE_URL "$TRANSCRIBE_URL_FLAG"
        fi
        if [[ -n "$TRANSCRIBE_TOKEN_SRC" ]]; then
            transcribe_store_token "$TRANSCRIBE_TOKEN_SRC" "$OP_DIR" || exit "$EXIT_USAGE"
            env_set OP_TRANSCRIBE_TOKEN_FILE "$TRANSCRIBE_TOKEN_FILE_IN_CONTAINER"
            log_info "OpenTranscribe token stored in secrets/transcribe/token (mode 600)"
        fi

        # --- .env: profiles, worker count, sources ----------------------------------------
        # `export` runs model-export-worker on every install with the core tier and every footprint and layout, so a
        # person can add their own detector on a library-only install too (owner decision, plan 22 PD-Q2 (b)).
        local profiles=(export) t
        for t in $SELECTED_TIERS; do
            case "$t" in
                curation | segmenter | vlm | cropwright | render) profiles+=("$t") ;;
                trainer) profiles+=(training) ;;
                video) profiles+=(video) ;;
            esac
        done
        [[ "$OP_WITH_MONITORING" == 1 ]] && profiles+=(monitoring)
        [[ "$STORAGE_MODE" == local-s3 ]] && profiles+=(s3local)
        if _has_tier engine; then
            profiles=() # not even the export worker: it needs the database
            ! _has_tier segmenter || profiles=(segmenter)
        fi
        env_set COMPOSE_PROFILES "$(
            IFS=,
            echo "${profiles[*]:-}"
        )"
        env_set OP_TIERS "${SELECTED_TIERS// /,}"
        if _has_tier video; then
            env_set OP_VIDEO_ANALYSE on
            env_set_default OP_VIDEO_ENGINE_URLS video-engine-0:50051
        fi
        write_footprint_env
        write_segmenter_env
        host_sizing_defaults || die "could not read host memory or the CPU count to size API_WORKERS"
        if [[ -n "$OP_SOURCE_ROOT_HOST" ]]; then
            [[ -d "$OP_SOURCE_ROOT_HOST" ]] || log_warn "--source-root ${OP_SOURCE_ROOT_HOST} is not a directory yet; the API reads photos from it once it exists"
            env_set OP_SOURCE_ROOT_HOST "$OP_SOURCE_ROOT_HOST"
        else
            # The default is the folder an earlier --source-root recorded, else ./data: a re-run must not
            # turn the recorded value back into the template default.
            env_set_default OP_SOURCE_ROOT_HOST "$(read_env_var "$ENV_FILE" OP_SOURCE_ROOT_HOST || echo ./data)"
        fi
        # More photo folders: one list in .env (OP_SOURCE_EXTRA_ROOTS); source_roots_write below mounts each into
        # every service that reads sources. A re-run without the option keeps the installed list.
        if [[ -n "$OP_SOURCE_EXTRA_ROOTS" ]]; then
            local extra_alias extra_dir extra_list
            extra_list="$(source_roots_list "$OP_SOURCE_EXTRA_ROOTS")" || die "--extra-source-root / OP_SOURCE_EXTRA_ROOTS is not usable" "$EXIT_USAGE"
            while IFS=$'\t' read -r extra_alias extra_dir; do
                [[ -d "$extra_dir" ]] || log_warn "--extra-source-root ${extra_alias}=${extra_dir} is not a directory yet; the services read photos from it once it exists"
            done <<< "$extra_list"
            env_set OP_SOURCE_EXTRA_ROOTS "$OP_SOURCE_EXTRA_ROOTS"
        fi
        ensure_hf_token
        install_segmenter_weights
        plan_ports
        upload_direct_default_endpoint
        apply_image_pins
        if _has_tier cropwright; then
            choose_cropwright_access
            setup_cropwright
        fi
        set_loopback_ports
        resolve_certificate

        local d
        local make_secrets=ensure_control_plane_secrets
        ! _has_tier engine || make_secrets=engine_tier_files # no database, queue or account secret
        "$make_secrets" "$OP_DIR" || die "could not create the secrets under ${OP_DIR}/secrets"
        _has_tier engine || storage_write_secrets
        for d in models data data/samples data/source library-backup; do
            _has_tier engine && break # engine_tier_files made the two folders the engine mounts
            mkdir -p "${OP_DIR}/${d}"
        done
        # A chosen backup folder is made here as this user, before compose can create it as root.
        if [[ -n "$OP_BACKUP_DIR" && "$OP_DRY_RUN" != 1 ]]; then
            mkdir -p "$OP_BACKUP_DIR" || die "could not create ${OP_BACKUP_DIR} (--backup-dir / OP_BACKUP_DIR)"
        fi
        # The model cache folders (the default ones inside the install dir, or OP_MODEL_CACHE_DIR): made
        # here as this user, before compose can create them as root. A dry run makes none.
        if [[ "$OP_DRY_RUN" == 1 ]]; then
            echo "DRY: create the model cache folders (huggingface, vllm, pytorch_models) under ${OP_MODEL_CACHE_DIR:-$(read_env_var "$ENV_FILE" OP_MODEL_CACHE_DIR || echo "${OP_REAL_DIR}/cache")}"
        else
            model_cache_make_dirs "$OP_DIR" || die "could not create the model cache folders"
        fi
        source_roots_write "$OP_DIR" || die "could not write the extra source roots (OP_SOURCE_EXTRA_ROOTS)" "$EXIT_VERIFY"
        assert_compose_config
        state_write

        # --- disk -----------------------------------------------------------------
        # An upgrade checked it before it changed anything (above).
        ((disk_checked)) || disk_preflight "$SELECTED_TIERS"

        # The databases wait on the disk for every commit: say so when it spins.
        storage_check_data_location "$OP_DIR"

        # --- images ---------------------------------------------------------------
        log_step "Images"
        pull_images
        verify_image_digests
        build_video_engine_image
        state_write
        local ids=()
        mapfile -t ids < <(for key in FRAME_ENGINE_GPU_ID SEGMENTER_GPU_ID VLM_GPU_ID OP_TRAIN_GPU_ORDER $(_has_tier video && echo VIDEO_ENGINE_0_GPU_ID); do
            read_env_var "$ENV_FILE" "$key"
        done | tr ',' '\n' | sort -u)
        gpu_container_probe "${ids[@]}"

        # --- host dir ownership (containers run as uid 1000) ----------------------
        local api_img
        api_img="$(read_env_var "$ENV_FILE" OP_API_IMAGE || true)"
        [[ -n "$api_img" ]] || api_img="${OP_IMAGE_REPO}/openprocessor:${OP_IMAGE_TAG}"
        if [[ "$(id -u)" != 1000 ]]; then
            local -a own_dirs=(/w/models /w/data)
            local cache_root
            cache_root="$(model_cache_resolved)"
            [[ -n "$cache_root" ]] || own_dirs+=(/w/cache)
            docker_mut run --rm --user 0 --entrypoint chown -v "${OP_DIR}:/w" "$api_img" \
                -R 1000:1000 "${own_dirs[@]}" \
                || die "could not hand models/ data/ cache/ to the container user (uid 1000)"
            if [[ -n "$cache_root" ]]; then
                # The folder of OP_MODEL_CACHE_DIR may be shared or on a network disk: a refused chown is
                # a warning, the containers only need to be able to write there as uid 1000.
                # with a model store the cache holds no downloaded folder but the install's own weights
                local -a cache_dirs=(/w/pytorch_models)
                [[ -n "$(model_store_resolved)" ]] || cache_dirs+=(/w/huggingface /w/vllm)
                docker_mut run --rm --user 0 --entrypoint chown -v "${cache_root}:/w" "$api_img" \
                    -R 1000:1000 "${cache_dirs[@]}" \
                    || log_warn "could not hand ${cache_root} to the container user (uid 1000); the containers must be able to write there"
            fi
        fi

        # --- OP_DATA_DIR: the directories `openprocessor start` prepares, made before compose can
        # create them as root. The store must belong to uid 1000 (scripts/lib/data_dir.sh).
        local data_dir
        data_dir="$(data_dir_value "$ENV_FILE")"
        if [[ -n "$data_dir" ]]; then
            if [[ "$OP_DRY_RUN" == 1 ]]; then
                echo "DRY: create ${data_dir}/{postgres,valkey,store/landing}, store owned by uid 1000"
            else
                if [[ "$(id -u)" != 1000 ]]; then
                    data_dir_create "$data_dir" || die "could not create ${data_dir}"
                    docker_mut run --rm --user 0 --entrypoint chown -v "${data_dir}:/w" "$api_img" \
                        -R 1000:1000 /w/store \
                        || die "could not hand ${data_dir}/store to the container user (uid 1000)"
                fi
                data_dir_prepare "$OP_DIR" "$OP_PROJECT" || die "OP_DATA_DIR=${data_dir} is not ready"
            fi
        fi

        # --- OP_BACKUP_NAS_DIR: the NAS share must be mounted before anything starts over it.
        local nas_dir
        nas_dir="$(backup_nas_value "$ENV_FILE")"
        if [[ -n "$nas_dir" ]]; then
            if [[ "$OP_DRY_RUN" == 1 ]]; then
                echo "DRY: check that ${nas_dir} is a mounted share of its own (OP_BACKUP_NAS_DIR)"
            else
                backup_nas_require_mounted "$nas_dir" "$OP_DIR" || die "OP_BACKUP_NAS_DIR=${nas_dir} is not ready"
            fi
        fi

        # Commit: every check that can refuse has passed. From here the new configuration stays whatever
        # happens next (model setup and the start have their own repair path: --repair).
        _OP_UNDO_DIR=""
        # A detector uploaded or promoted in 0.7.0 has only an engine this release cannot load, and the engine
        # refuses to start with one in its preload list: take it out now, convert it once the stack is healthy.
        if [[ "$OP_DRY_RUN" == 1 ]]; then
            legacy_models_hold "$OP_DIR" --dry-run
        else
            legacy_models_hold "$OP_DIR"
        fi
        if [[ "$OP_NO_START" == 1 ]]; then
            log_info "--no-start: configuration and images are ready; nothing was started"
            HEALTH_RESULT="not-started"
            state_write
            print_summary "$(_health_host)"
            _op_print_timings
            return 0
        fi

        # --- settings moved out of .env: into the app, after the migration and before any service starts ---
        # (the database is migrated from here on, so a failure stops the run with the file kept; a re-run imports it)
        settings_import_run "$OP_DIR" || die "the settings import stopped: see the message above" "$EXIT_DOCKER"

        # --- model setup (the weights go in before the engine starts: it loads its preload list at start) ---
        # These are read by scripts/lib/model_setup.sh (same shell).
        # shellcheck disable=SC2034
        API_PORT="$(read_env_var "$ENV_FILE" API_PORT || echo 4603)"
        # The crop encoder's input size: the shell's value beats .env (as for the API).
        PE_CROP_SIZE="$(crop_size_setting)"
        export PE_CROP_SIZE
        # shellcheck disable=SC2034
        MODEL_SETUP_LOGDIR="${OP_DIR}/.install/logs"
        local group_rc=0
        local -a failed_steps=()
        if [[ "$OP_SKIP_MODELS" == 1 ]]; then
            log_info "--skip-models: the model weights are not installed; run ./openprocessor models install later"
        else
            log_step "Model setup"
            model_setup_run_groups "$SELECTED_TIERS" || group_rc=1
            state_write
        fi

        # A start list carried from 0.7.0 may name a model this install has no weights for: the engine would not
        # start. (Without a model setup there is nothing to judge by: `models install` does it then.)
        [[ "$OP_DRY_RUN" == 1 || "$OP_SKIP_MODELS" == 1 || -z "${UPGRADE_BACKUP:-}" ]] \
            || legacy_models_preload_trim "$OP_DIR"

        # --- up + health ----------------------------------------------------------
        log_step "Start"
        local gate=()
        [[ "$OP_SKIP_MODELS" == 1 ]] && gate=(--no-deps) # the API is 503 until models exist: do not gate dependents on it
        # The engine mounts its detectors with create_host_path: false, so it cannot start before they exist.
        if _has_tier video && ! video_models_ready; then
            gate+=(--scale video-engine-0=0)
            log_warn "the video engine is not started: its detector models are missing (the video model group did not run or failed). Run ./openprocessor models install --only video, then ./openprocessor start"
        fi
        compose_stop_inactive "$OP_DIR" || die "could not stop the services this layout does not start (an old container would answer beside the new one)"
        dc up -d --remove-orphans ${gate[@]+"${gate[@]}"} || die "compose up failed"
        _has_tier video && log_info "video engine: it builds its TensorRT models on the first start (a few minutes); ./openprocessor status shows it healthy when it is ready"
        local health_rc=0
        run_health || health_rc=1
        if [[ "$OP_DRY_RUN" != 1 && "$health_rc" == 0 ]]; then
            log_step "Detectors uploaded or promoted in 0.7.0"
            legacy_models_convert "$OP_DIR"
            if [[ "$LEGACY_MODELS_RESTORED" == 1 ]]; then
                log_info "recreating the services that read the start list, so every one has the converted detectors"
                # every app service loads .env (env_file), not the engine alone: the `up` of the start, whose orphans are gone
                dc up -d ${gate[@]+"${gate[@]}"} || log_warn "the services were not recreated: ./openprocessor start loads the converted detectors"
                run_health || health_rc=1
            fi
        fi
        if [[ "$OP_SAMPLE_DATA" == 1 ]]; then
            log_step "Sample data (public COCO subset)"
            if [[ "$OP_DRY_RUN" == 1 || "$health_rc" == 0 ]]; then
                model_setup_sample_coco || log_warn "sample fetch failed: re-run ./openprocessor sample coco"
            else
                log_warn "sample data skipped: the stack is not healthy"
            fi
        fi
        if ! _has_tier engine; then # keys, place names and backups are the product's
            log_step "Service keys"
            if [[ "$OP_DRY_RUN" != 1 && "$OP_NO_START" != 1 && "$health_rc" == 0 ]]; then
                make_service_keys || {
                    log_error "service keys: not made; the workers that call the API cannot sign in until ./openprocessor user service-keys succeeds"
                    failed_steps+=("service keys")
                }
            else
                log_warn "service keys: not made; run ./openprocessor user service-keys once the stack is healthy"
            fi
            log_step "Place names (GeoNames, CC BY 4.0)"
            if [[ "$OP_DRY_RUN" == 1 || "$health_rc" == 0 ]]; then
                model_setup_places || log_warn "places: not loaded; the library shows no place names until ./openprocessor places install succeeds (it needs the network)"
            else
                log_warn "places: not loaded: the stack is not healthy; run ./openprocessor places install once it is"
            fi
            log_step "Backup place (the default folder)"
            if [[ "$OP_DRY_RUN" != 1 && "$OP_NO_START" != 1 && "$health_rc" == 0 ]]; then
                "${OP_DIR}/openprocessor" backup init \
                    || log_warn "backup: the default backup place was not made; run ./openprocessor backup init"
            else
                log_warn "backup: no backup place yet; run ./openprocessor backup init once the stack is healthy"
            fi
        fi
        if [[ "$OP_DRY_RUN" != 1 && "$health_rc" == 0 && -n "$UPGRADE_BACKUP" ]]; then
            log_info "the upgrade from $(_short_ref "$UPGRADE_FROM_VERSION") is done: the database was migrated and the health check passed; the backup taken before it stays at ${OP_DIR}/${UPGRADE_BACKUP}"
            state_clear_upgrade
        else
            state_write
        fi
        print_summary "$(_health_host)"
        _op_print_timings
        if [[ "$OP_DRY_RUN" != 1 && "$OP_NO_START" != 1 && "$health_rc" == 0 ]] && ! _has_tier engine; then
            print_owner_setup_link "$(_health_host)" || failed_steps+=("owner setup link")
        fi
        if [[ "$OP_DRY_RUN" == 1 ]]; then
            dry_run_report
            log_info "dry-run finished: nothing was written, pulled, started or removed"
            return 0
        fi
        if ((${#failed_steps[@]})); then
            log_error "install failed at: ${failed_steps[*]}"
        fi
        if ((health_rc != 0 || group_rc != 0 || ${#failed_steps[@]})); then
            log_error "install finished with failures (see above); fix and run ./setup-openprocessor.sh --repair"
            exit "$EXIT_HEALTH"
        fi
        log_success "OpenProcessor $(_short_ref "$INSTALL_REF") is installed and healthy$([[ "$OP_SKIP_MODELS" == 1 ]] && echo " (--skip-models: inference stays 503 until ./openprocessor models install)")"
    }

    # make_service_keys -- the API keys of the services that call the API (the detection and VLM workers; the
    # backup gateway and the gate kits use the same keys): `./openprocessor user service-keys` writes each to
    # secrets/service_keys/<name> at mode 600 and prints only names, and keeps a key that is still live, so
    # a re-run changes nothing. A worker reads its file at start: one whose key was made or replaced restarts.
    make_service_keys() {
        local out
        out="$("${OP_DIR}/openprocessor" user service-keys)" || return 1
        printf '%s\n' "$out"
        if _has_tier curation && grep -Eq ': (made|rotated)$' <<< "$out"; then
            if compose_home_layout "$OP_DIR"; then
                # processes of the combined container: a member restart reads the new key file
                compose_reload_members "$OP_DIR" curation-detection curation-vlm || return 1
            else
                dc restart curation-detection-worker curation-vlm-worker || return 1 # layout-ok: scale only
            fi
        fi
    }

    # --- Main ---
    main() {
        # Nothing below may ever be traced: the HF token passes through here.
        { set +x; } 2> /dev/null
        set -Eeuo pipefail
        shopt -s inherit_errexit
        unset BASH_XTRACEFD
        # Secrets get explicit 600/700 modes; release files and data dirs stay
        # readable because containers running as other users bind-mount them.
        umask 022
        _OP_SCRATCH=""
        _OP_UNDO_DIR=""
        _OP_UNDO_VERSION=""
        _OP_SERVICES_STOPPED=0
        bootstrap_child_setup
        trap _op_cleanup EXIT
        _OP_MAIN_PID=$BASHPID
        trap '_op_on_error "$?" "$LINENO" "${FUNCNAME[0]:-}" "${BASH_SOURCE[0]}" "$BASH_COMMAND"' ERR
        trap '_op_on_signal INT 2' INT
        trap '_op_on_signal TERM 15' TERM

        _OP_ARGS=("$@")
        parse_args "$@"
        if needs_bootstrap "${_OP_SELF_PATH:-}"; then
            bootstrap_reexec "$@"
        fi

        if ((EUID == 0)); then
            log_warn "running as root: the install dir will be root-owned; prefer a user in the docker group"
        fi

        OP_PROJECT="${_OP_PROJECT_FLAG:-openprocessor}"
        OP_REAL_DIR="$(realpath -m -- "$OP_INSTALL_DIR")" || die "bad install dir: ${OP_INSTALL_DIR}"
        [[ "$OP_REAL_DIR" != / ]] || die "refusing to use '/' as the install dir"
        SELECTED_TIERS=""
        PORTS_SUMMARY=""
        TAKEN_PORTS=" "
        FORCED_REF=""
        FORCED_MODE=""
        INSTALLED_AT=""
        UPGRADE_FROM_VERSION=""
        UPGRADE_FROM_IMAGE_TAG=""
        UPGRADE_BACKUP=""
        HEALTH_RESULT="not-run"
        IMAGE_DIGESTS=()
        PINNED_IMAGES=()
        OP_CROPWRIGHT_PORT=""
        OP_CROPWRIGHT_BIND=""
        # shellcheck disable=SC2034 # OP_LAN_ADDRESS is read by scripts/lib/setup_access.sh
        OP_LAN_ADDRESS=""
        ACTIVE_IMAGES=()
        VLM_PICK=""
        RESOLVED_MODE=""
        INSTALL_REF=""
        IMAGE_MODE=""
        GPU_PLAN_SUMMARY=""
        DIR_STATE=""

        if [[ "$OP_ACTION" == uninstall || "$OP_ACTION" == rollback || "$OP_ACTION" == adopt ]]; then
            [[ -d "$OP_REAL_DIR" ]] || die "no install at ${OP_REAL_DIR}"
            OP_DIR="$OP_REAL_DIR"
            ENV_FILE="${OP_DIR}/.env"
            STATE_FILE="${OP_DIR}/.install/state.json"
            if [[ "$OP_ACTION" == adopt && ! -f "$STATE_FILE" ]]; then
                die "${OP_REAL_DIR} has no .install/state.json: not an installer-managed directory; nothing was changed" "$EXIT_COLLISION"
            fi
        else
            # Decide ownership before anything is created or written.
            STATE_FILE="${OP_REAL_DIR}/.install/state.json"
            ENV_FILE="${OP_REAL_DIR}/.env"
            classify_install_dir
            if [[ "$OP_DRY_RUN" == 1 ]]; then
                # A dry run writes nothing under the install dir (or anywhere
                # else that outlives it): it works on a private scratch copy.
                _OP_SCRATCH="$(mktemp -d)"
                if [[ "$DIR_STATE" != fresh ]]; then
                    tar -C "$OP_REAL_DIR" --exclude=./models --exclude=./pytorch_models --exclude=./data \
                        --exclude=./cache --exclude=./backups --exclude=./library-backup --exclude=./.git -cf - . | tar -C "$_OP_SCRATCH" -xf -
                fi
                OP_DIR="$_OP_SCRATCH"
            else
                mkdir -p "$OP_REAL_DIR" || die "cannot create ${OP_REAL_DIR}"
                OP_DIR="$OP_REAL_DIR"
                if [[ "$DIR_STATE" == forced ]]; then
                    backup_foreign_dir
                fi
            fi
            ENV_FILE="${OP_DIR}/.env"
            STATE_FILE="${OP_DIR}/.install/state.json"
            mkdir -p "${OP_DIR}/.install"
            chmod 700 "${OP_DIR}/.install"
            if [[ "$OP_DRY_RUN" != 1 ]]; then
                : >> "${OP_DIR}/.install/install.log"
                chmod 600 "${OP_DIR}/.install/install.log"
                exec {_OP_TTY_FD}>&2
                exec > >(_op_redact | tee >(_op_redact_setup_link >> "${OP_DIR}/.install/install.log")) \
                    2> >(_op_redact | tee >(_op_redact_setup_link >> "${OP_DIR}/.install/install.log") >&2)
            fi
        fi
        if [[ "$OP_DRY_RUN" != 1 ]] && command -v flock > /dev/null 2>&1; then
            exec {_OP_LOCK_FD}>> "${OP_DIR}/.install/lock" && { flock -n "$_OP_LOCK_FD" \
                || die "another installer run is working in ${OP_REAL_DIR}; wait for it to finish" "$EXIT_COLLISION"; }
        fi
        [[ "$OP_DRY_RUN" == 1 ]] && log_info "DRY-RUN: nothing is written, pulled, started or removed; state-changing commands are printed"
        log_info "setup-openprocessor ${SCRIPT_VERSION}: action ${OP_ACTION}$([[ "$OP_ACTION" == install && "$DIR_STATE" == owned ]] && echo " (this directory already holds an install: a re-run or an upgrade)"), dir ${OP_REAL_DIR}"

        case "$OP_ACTION" in
            install | repair) do_install "$OP_ACTION" ;;
            uninstall) do_uninstall ;;
            rollback) do_rollback ;;
            adopt) do_adopt ;;
        esac
    }

}

__op_define && {
    _OP_SELF_PATH="${BASH_SOURCE[0]:-}"
    [[ "${OP_SOURCE_ONLY:-0}" == 1 && -n "$_OP_SELF_PATH" && "$_OP_SELF_PATH" != "$0" ]] || main "$@"
}
