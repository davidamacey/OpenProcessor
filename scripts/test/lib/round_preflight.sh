# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# The preflight of scripts/test/round.sh (`round.sh --preflight`, and the first thing a real round does): about a
# minute of checks that would otherwise fail hours into a round. Every failure is one line `preflight: ...`; the
# round exits 3 when any check failed, having checked them all. It reads and links, it never installs or stops anything.
#
# Globals set by round.sh: ROOT, MAIN_ROOT, OUT, ONLY, INPUTS_FILE, MAC_HOST, DEVICE_UDID, TEAM_ID, PY, SEGMENTER_CARD.
# ROUND_MIN_FREE_GB (default 250, the floor of the data disk), ROUND_MIN_FREE_ROOT_GB (default 15), ROUND_MIN_FREE_MEMORY_GB
# (default 200, the test databases are in memory) and ROUND_MAX_LOAD (default five sixths of the cores) move the limits.

PREFLIGHT_FAILS=0

pf_fail() {
    printf 'preflight: %s\n' "$*" >&2
    PREFLIGHT_FAILS=$((PREFLIGHT_FAILS + 1))
}

# A limit that is not a number fails the preflight: a comparison with it would pass. The load may have decimals; the
# others are whole gigabytes (shell arithmetic reads no decimals). The checks after it then use the default.
pf_limits() {
    local name whole='^[0-9]+$'
    for name in ROUND_MIN_FREE_GB ROUND_MIN_FREE_ROOT_GB ROUND_MIN_FREE_MEMORY_GB; do
        [[ ${!name:-0} =~ $whole ]] || { pf_fail "$name is '${!name}', not a number" && unset "$name"; }
    done
    [[ ${ROUND_MAX_LOAD:-0} =~ ^[0-9]+(\.[0-9]+)?$ ]] \
        || { pf_fail "ROUND_MAX_LOAD is '$ROUND_MAX_LOAD', not a number" && unset ROUND_MAX_LOAD; }
}

# Does a selected tier (or every tier of a full round) carry this need?
pf_needed() {
    local pattern=$1 tier need
    while IFS= read -r tier; do
        tier_selected "$tier" && [[ -n $(tier_track "$tier") ]] || continue
        while IFS= read -r need; do
            [[ $need =~ $pattern ]] && return 0
        done < <(tier_get "$tier" needs)
    done < <(tier_names)
    return 1
}

pf_tier_selected_any() {
    local t
    for t in "$@"; do
        tier_selected "$t" && return 0
    done
    return 1
}

# A test with a time limit fails on a busy host with no fault of the product in it: a round starts on a host whose
# load leaves a sixth of the cores idle, unless `--loaded-host` says otherwise. `--phase 4` only judges and is not held back.
# PREFLIGHT_LOADAVG_FILE is the tests' stand-in for /proc/loadavg.
pf_load() {
    [[ ${LOADED_HOST:-0} != 1 && ${PHASE:-} != 4 ]] || return 0
    local load cores limit
    cores=$(getconf _NPROCESSORS_ONLN) # not `nproc --all`: that counts cores a virtual machine has not got online
    limit=${ROUND_MAX_LOAD:-$((cores * 5 / 6 > 0 ? cores * 5 / 6 : 1))}
    if ! read -r load _ < "${PREFLIGHT_LOADAVG_FILE:-/proc/loadavg}"; then
        pf_fail "the load of this host cannot be read"
        return 0
    fi
    # not a variable called `load`: gawk refuses that name, and an awk that fails must not read as "not loaded"
    case $(awk -v now="$load" -v limit="$limit" 'BEGIN { print (now > limit) ? "above" : "within" }') in
        within) return 0 ;;
        above) ;;
        *)
            pf_fail "the load $load cannot be compared with $limit: awk failed"
            return 0
            ;;
    esac
    pf_fail "the load is $load, more than $limit on $cores cores: tests with time limits fail on a loaded host (wait, or pass --loaded-host to go on)"
}

# pf_tool NAME [tier...]: the tool, when one of the tiers (any tier when none is named) is selected.
pf_tool() {
    local tool=$1
    shift
    (($# == 0)) || pf_tier_selected_any "$@" || return 0
    command -v "$tool" > /dev/null || pf_fail "$tool is not installed${*:+ (needed by: $*)}"
}

# The scan (build item `scan`) runs when images are needed, unless a kept --out already holds a passing one.
pf_scan_can_run() {
    pf_needed '^images$' || return 1
    [[ ${ROUND_SCAN:-} == always || ! -e $OUT/.built/scan ]]
}

pf_tools() {
    local t
    for t in docker jq python3 timeout taskset ss curl; do pf_tool "$t"; done
    docker compose version > /dev/null 2>&1 || pf_fail "docker compose is not available"
    for t in cargo cargo-nextest; do
        pf_tool "$t" rust-host rust-host-data rust-s3 rust-stack rust-gpu-device py-native
    done
    local want have
    want=$(sed -n 's/^nextest-version *= *"\(.*\)"/\1/p' "$ROOT/engine/.config/nextest.toml" 2> /dev/null)
    if [[ -n $want ]] && command -v cargo-nextest > /dev/null; then
        have=$(cargo nextest --version 2> /dev/null | sed -n 's/^cargo-nextest \([0-9.]*\).*/\1/p')
        [[ $(printf '%s\n%s\n' "$want" "$have" | sort -V | head -1) == "$want" ]] \
            || pf_fail "cargo-nextest $have is older than the nextest-version $want of engine/.config/nextest.toml"
    fi
    pf_tool cargo-deny rust-host
    pf_tool cargo-shear rust-host
    pf_tool xvfb-run fe-e2e
    pf_tool node fe-unit fe-e2e release-checks
    pf_tool npm fe-unit fe-e2e release-checks
    pf_scan_can_run && pf_tool trivy
    pf_tool exiftool rust-host-data py-host-data
    pf_tool setpriv rust-host-data py-host-data
    pf_tool nvidia-smi rust-gpu-device native-parity-real py-gpu py-export installs-small acceptance-small \
        vram-budget-small fresh-card-24 upgrade-card-48 upgrade-card-12 install-trt acceptance-upgrade
    pf_tool ssh ios-unit-ui ios-screens ios-device android-unit-core-device android-screens ios-gate android-gate
    # the phone gates make their seed here and take their Mac turns under a lock
    pf_tool ffmpeg ios-gate android-gate
    pf_tool exiftool ios-gate android-gate
    pf_tool flock ios-gate android-gate ios-unit-ui ios-screens ios-device android-unit-core-device android-screens
    if pf_tier_selected_any acceptance-upgrade; then
        pf_tool gh acceptance-upgrade
        gh auth status --active > /dev/null 2>&1 || pf_fail "gh is not signed in (the 0.7.0 release is downloaded with it)"
    fi
}

# pf_input_paths NAME VALUE: a value that starts with / is a path or a `:` list of them (OP_TEST_ICC_CORPUS=DIR:RECORD,
# LD_LIBRARY_PATH=/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}); each part must exist, a part that is a shell expansion
# (has a $) is the runner's to expand and is not checked.
pf_input_paths() {
    local name=$1 value=$2 part
    [[ $value == /* ]] || return 0
    local -a parts
    # a ${...} expansion has colons of its own (`${V:+:$V}`): drop it before the split
    while [[ $value == *'${'*'}'* ]]; do
        value=${value%%'${'*}${value#*'${'*'}'}
    done
    IFS=: read -ra parts <<< "$value"
    for part in "${parts[@]}"; do
        [[ -z $part || $part == *'$'* || -e $part ]] || pf_fail "input $name names $part, which does not exist"
    done
}

# The inputs file exists, no input is the owner key, and each input a selected tier needs is set; a value that is an
# absolute path must exist.
pf_inputs() {
    if [[ ! -f $INPUTS_FILE ]]; then
        pf_fail "the inputs file $INPUTS_FILE does not exist (--inputs FILE; scripts/test/test_inputs.env.example names each input)"
        return 0
    fi
    local name
    for name in "${INPUT_NAMES[@]}"; do
        [[ $name == OP_API_KEY ]] \
            && pf_fail "the inputs file sets OP_API_KEY: the round makes the owner key of each install itself (round_owner_key.py)"
        # the scan cache is written by the round: it need not exist yet
        [[ $name == OP_R3_SCAN_CACHE ]] || pf_input_paths "$name" "${INPUT_RAW[$name]:-}"
    done
    # Without it the acceptance run leaves these two phases out by name (_acceptance_omit); a release set requires them.
    if [[ $SET_NAME == release-* ]] && tier_selected acceptance && [[ -z $(input_value OP_R3_VLM_ID) ]]; then
        pf_fail "set $SET_NAME requires the acceptance phases vlm_switch and vlm_live: set OP_R3_VLM_ID (a catalog VLM id) in $INPUTS_FILE"
    fi
    local tier need
    while IFS= read -r tier; do
        tier_selected "$tier" && [[ -n $(tier_track "$tier") ]] || continue
        while IFS= read -r need; do
            [[ $need == input:* ]] || continue
            name=${need#input:}
            if [[ -z $(input_value "$name") ]]; then
                pf_fail "tier $tier needs input $name, which $INPUTS_FILE does not set"
                continue
            fi
            # the pool loop above checked the paths of the unsectioned names
            [[ $name != *.* ]] || pf_input_paths "$name" "${INPUT_RAW[$name]:-}"
            pf_input_links "$tier" "$name" "${INPUT_VALUES[$name]}"
        done < <(tier_get "$tier" needs)
    done < <(tier_names)
}

# pf_input_links TIER NAME VALUE: no link at or under a folder the tier reads points at nothing. A folder's own name
# says nothing about that: the parity weights were seven dangling links inside folders that existed.
PF_LINK_WALK_S=300
pf_input_links() {
    local tier=$1 name=$2 value=$3 part link broken rc
    [[ $value == /* ]] || return 0
    local -a parts
    IFS=: read -ra parts <<< "$value"
    for part in "${parts[@]}"; do
        [[ $part == /* && -d $part ]] || continue
        # -L follows linked folders, so what is still a link (-type l) has no target; an unreadable folder or a link
        # loop makes find exit 1 after it has listed the rest
        broken=$(timeout "$PF_LINK_WALK_S" find -L "$part" -type l 2> /dev/null) && rc=0 || rc=$?
        ((rc != 124)) || pf_fail "tier $tier: input $name ($part) could not be walked for broken links in ${PF_LINK_WALK_S} s"
        while IFS= read -r link; do
            [[ -z $link ]] || pf_fail "tier $tier reads input $name: broken link $link -> $(readlink "$link")"
        done <<< "$broken"
    done
}

# The engine build (round_build.sh) reads the source checkpoints from <cache>/pytorch_models, or from the model
# store's when OP_R3_MODEL_STORE names one.
pf_engine_cache() {
    pf_needed '^engines:' || return 0
    local cache store
    store=$(input_value OP_R3_MODEL_STORE)
    if [[ -n $store ]]; then
        [[ -d $store/pytorch_models ]] || pf_fail "the engine build needs $store/pytorch_models (OP_R3_MODEL_STORE)"
        return 0
    fi
    cache=$(input_value OP_TRT_TEST_CACHE)
    cache=${cache:-$MAIN_ROOT/cache}
    [[ -d $cache/pytorch_models ]] || pf_fail "the engine build needs $cache/pytorch_models (OP_TRT_TEST_CACHE names the folder that holds it)"
}

# The phone screen references are inputs outside git: each must match its committed checksum list before a tier uses it.
pf_phone_refs() {
    local dir
    if tier_selected ios-screens; then
        dir=$(input_value OP_PHONE_REFS_IOS)
        [[ -z $dir ]] || "$PY" scripts/dev/compare_screens.py --verify --references-root "$dir" > /dev/null \
            || pf_fail "OP_PHONE_REFS_IOS ($dir) does not match phone/ios/screens/reference.sha256"
    fi
    if tier_selected android-screens; then
        dir=$(input_value OP_PHONE_REFS_ANDROID)
        [[ -z $dir || ! -d $dir ]] || (cd "$dir" && sha256sum --check --quiet "$OLDPWD/phone/android/screens_reference.sha256" > /dev/null 2>&1) \
            || pf_fail "OP_PHONE_REFS_ANDROID ($dir) does not match phone/android/screens_reference.sha256"
    fi
}

# The wheel example's two photo sets, fetched by `make sample-coco-cars-train`, must be in the folder the tier mounts.
pf_wheel_inputs() {
    tier_selected example-wheel || return 0
    local dir
    dir=$(input_value OP_EXAMPLE_COCO_CARS_DIR)
    [[ -z $dir || $dir != /* ]] && return 0
    [[ -d $dir/train/images && -d $dir/heldout/images ]] \
        || pf_fail "OP_EXAMPLE_COCO_CARS_DIR ($dir) has no train/images and heldout/images (make sample-coco-cars-train)"
}

pf_disk() {
    local floor=${ROUND_MIN_FREE_GB:-250} root_floor=${ROUND_MIN_FREE_ROOT_GB:-15} free
    mkdir -p "$(dirname "$OUT")" 2> /dev/null || true
    free=$(df --output=avail -BG "$(dirname "$OUT")" 2> /dev/null | tail -1 | tr -dc '0-9')
    [[ -n $free ]] && ((free >= floor)) || pf_fail "$(dirname "$OUT") has ${free:-?} GB free, the round needs $floor GB"
    free=$(df --output=avail -BG / 2> /dev/null | tail -1 | tr -dc '0-9')
    [[ -n $free ]] && ((free >= root_floor)) || pf_fail "/ has ${free:-?} GB free, the round needs $root_floor GB"
}

pf_memory() {
    [[ ${PHASE:-} != 4 ]] || return 0
    local floor=${ROUND_MIN_FREE_MEMORY_GB:-200} free
    free=$(awk '$1 == "MemAvailable:" { print int($2 / 1048576) }' /proc/meminfo 2> /dev/null)
    [[ -n $free ]] && ((free >= floor)) || pf_fail "this host has ${free:-?} GB of memory available, the round needs $floor GB"
}

# Who holds a port: a container name from docker, else the ss line.
pf_holder() {
    local port=$1 held
    held=$(docker ps --format '{{.Names}} {{.Ports}}' 2> /dev/null | grep -F -- ":$port->" | head -1 | cut -d' ' -f1)
    [[ -n $held ]] || held=$(ss -ltnpH "sport = :$port" 2> /dev/null | head -1 | awk '{print $NF}')
    printf '%s' "${held:-an unknown process}"
}

pf_port_free() { [[ -z $(ss -ltnH "sport = :$1" 2> /dev/null) ]]; }

# pf_ports LABEL PORT...: each port free, or its holder named.
pf_ports() {
    local label=$1 port
    shift
    for port in "$@"; do
        pf_port_free "$port" || pf_fail "port $port ($label) is held by $(pf_holder "$port")"
    done
}

# The first candidate base whose block (base..base+19 and Cropwright at base+584) is free and is none of the words
# given; empty when none is.
pf_pick_base() {
    local avoid=" $* " base port ok
    for base in 4700 4900 5100 5300 5500 5700; do
        [[ $avoid == *" $base "* ]] && continue
        ok=1
        for port in $(seq "$base" $((base + 19))) $((base + 584)); do
            pf_port_free "$port" || {
                ok=0; break
            }
        done
        ((ok == 1)) && {
            printf '%s' "$base"; return 0
        }
    done
    return 1
}

# The port block of the saved 0.7.0 snapshot (its key holds it, v070_snapshot.sh), from the install's own record in
# the snapshot; nothing without a snapshot, non-zero when one is there and its block cannot be read.
pf_snapshot_base() {
    local store snap port
    store=$(input_value OP_R3_V070_SNAPSHOT)
    [[ -n $store ]] || return 0
    for snap in "$store"/*/complete; do
        [[ -f $snap ]] || continue
        snap=${snap%/complete}
        port=$(tar -xOf "$snap/install.tar" ./.install/state.json 2> /dev/null \
            | jq -r '.ports | split(",")[] | select(startswith("API_PORT=")) | ltrimstr("API_PORT=")' 2> /dev/null)
        [[ $port =~ ^[0-9]+$ ]] || return 1
        echo $((port - 3))
        return 0
    done
}

# The three install blocks and the port of the db-scale database are chosen here and kept in <out>/.bases (one line
# each), so a resumed round (--phase 3) uses the same ones.
pf_base_kept() { [[ -f $OUT/.bases ]] && grep -q "^$1=" "$OUT/.bases"; }

pf_install_bases() {
    pf_needed '^install:' || pf_tier_selected_any installs-small || return 0
    if pf_base_kept INST_BASE; then
        # shellcheck source=/dev/null
        source "$OUT/.bases"
        return 0
    fi
    local inst v070 small saved='' port
    # A saved 0.7.0 install is found by its key, which holds its port block: another block installs 0.7.0 again.
    if pf_needed '^install:op-r3-v070$'; then
        saved=$(pf_snapshot_base) || {
            pf_fail "the port block of the saved 0.7.0 snapshot in OP_R3_V070_SNAPSHOT cannot be read"; return 0
        }
        if [[ -n $saved ]]; then
            for port in $(seq "$saved" $((saved + 19))) $((saved + 584)); do
                pf_port_free "$port" \
                    || pf_fail "port $port is held by $(pf_holder "$port"): the saved 0.7.0 snapshot needs the block at $saved"
            done
        fi
    fi
    inst=$(pf_pick_base "$saved") || {
        pf_fail "no free block of 20 ports (and base+584) for the fresh install among 4700 4900 5100 5300 5500 5700"; return 0
    }
    v070=${saved:-$(pf_pick_base "$inst")} && [[ -n $v070 ]] || {
        pf_fail "no free block of 20 ports for the 0.7.0 install"; return 0
    }
    small=$(pf_pick_base "$inst" "$v070") || {
        pf_fail "no free block of 20 ports for the small install"; return 0
    }
    INST_BASE=$inst
    V070_BASE=$v070
    SMALL_BASE=$small
    [[ -d $OUT ]] && printf 'INST_BASE=%s\nV070_BASE=%s\nSMALL_BASE=%s\n' "$inst" "$v070" "$small" >> "$OUT/.bases"
    return 0
}

# The first free port of 14790..14799 is the host port of the db-scale postgres (docker/test/compose.scale-db.yml).
pf_scale_port() {
    pf_needed '^harness:op-r3-scale$' || return 0
    if pf_base_kept SCALE_PG_PORT; then
        # shellcheck source=/dev/null
        source "$OUT/.bases"
        return 0
    fi
    local port
    for port in $(seq 14790 14799); do
        pf_port_free "$port" || continue
        SCALE_PG_PORT=$port
        [[ -d $OUT ]] && printf 'SCALE_PG_PORT=%s\n' "$port" >> "$OUT/.bases"
        return 0
    done
    pf_fail "no free port among 14790 to 14799 for the database of tier db-scale"
}

pf_stack_ports() {
    pf_needed '^harness:op-r3-live$' && pf_ports op-r3-live 14725 14726 14761 14763 14764 14765
    pf_needed '^harness:op-r3-s3$' && pf_ports op-r3-s3 14771 14772 14774 14775
    pf_needed '^harness:op-r3-gpu$' && pf_ports op-r3-gpu 14781 14784 14785
    return 0
}

# _pf_stray_projects LISTCMD...: the op-r3-* compose projects that LISTCMD (a `docker ... --format` of the project label)
# names and that this round did not start (no marker, no teardown recipe in --out).
_pf_stray_projects() {
    local project
    while IFS= read -r project; do
        [[ $project == op-r3-* ]] || continue
        [[ -e $OUT/.up/$project || -e $OUT/.down/$project.sh || -e $OUT/.down/inst-$project.sh ]] && continue
        printf '%s\n' "$project"
    done < <("$@" 2> /dev/null | sort -u)
}

# A container of an op-r3-* project that this round did not start would be torn down with the round's own, or break it.
# A volume of one (an earlier round's install whose containers went without -v) would be mounted by this round's install of
# the same name: an old database whose passwords are not the new install's secrets (RR4's volumes, found before RR5).
pf_no_strays() {
    local project
    while IFS= read -r project; do
        pf_fail "a container of compose project $project is running and is not this round's (stop it, or use another --out)"
    done < <(_pf_stray_projects docker ps --format '{{.Label "com.docker.compose.project"}}')
    while IFS= read -r project; do
        pf_fail "a volume of compose project $project exists and is not this round's (docker compose -p $project down -v, or docker volume rm it)"
    done < <(_pf_stray_projects docker volume ls --format '{{.Label "com.docker.compose.project"}}')
}

# The folder of the SAM 3 files holds each file the installer pins, at its pinned size (the sha256 is the installer's
# own check: 3.4 GB are not hashed in a preflight).
pf_sam3_weights() {
    tier_selected py-gpu || return 0
    local dir entry name bytes
    dir=$(input_value OP_TEST_SAM3_DIR)
    # an unset input is named by pf_inputs
    [[ -n $dir ]] || return 0
    # shellcheck source=../../lib/segmenter_weights.sh
    source "${BASH_SOURCE[0]%/*}/../../lib/segmenter_weights.sh"
    for entry in "${SAM3_FILES[@]}"; do
        IFS='|' read -r name _ bytes <<< "$entry"
        [[ -f $dir/$name && $(stat -c %s "$dir/$name" 2> /dev/null) == "$bytes" ]] \
            || pf_fail "OP_TEST_SAM3_DIR ($dir) has no $name of $bytes bytes (scripts/lib/segmenter_weights.sh)"
    done
}

# The environments and public inputs a checkout shares with the main one (worktree rule): link them, never install.
# Each is needed by some tiers only. test_images/coco holds the public COCO photo frontend/e2e/live/test_writes.py
# uploads (git-ignored: COCO photos are never committed).
pf_link_shared() {
    local entry rel
    local -a want=(
        'frontend/node_modules:fe-unit fe-e2e'
        'frontend/e2e/.venv:fe-e2e fe-live fe-live-writes fe-ui-acceptance'
        'docs-site/node_modules:release-checks'
        'data/samples/coco_va:acceptance acceptance-upgrade example-wheel install-trt py-install-cli fe-live fe-live-writes fe-passkeys fe-ui-acceptance acceptance-small vram-budget-small fresh-card-24 upgrade-card-48 upgrade-card-12 ios-gate android-gate'
        'test_images/coco:fe-live-writes'
    )
    # how the main checkout gets a folder that is not an install of its own
    local -A fetch=(['test_images/coco']='make download-test-images')
    [[ -x $PY ]] || pf_fail "the Python $PY is missing (the main checkout's .venv, by absolute path)"
    for entry in "${want[@]}"; do
        rel=${entry%%:*}
        # shellcheck disable=SC2086  # the tier names are words
        pf_tier_selected_any ${entry#*:} || continue
        [[ -e $ROOT/$rel ]] && continue
        if [[ $ROOT != "$MAIN_ROOT" && -e $MAIN_ROOT/$rel ]]; then
            mkdir -p "$(dirname "$ROOT/$rel")"
            ln -s "$MAIN_ROOT/$rel" "$ROOT/$rel" || pf_fail "cannot link $rel from $MAIN_ROOT"
        else
            pf_fail "$ROOT/$rel is missing (a worktree links it from the main checkout; the main checkout sets it up${fetch[$rel]:+: ${fetch[$rel]}})"
        fi
    done
}

pf_secrets_dir() {
    [[ -d $OP_SECRETS_DIR ]] || pf_fail "OP_SECRETS_DIR $OP_SECRETS_DIR is not a folder"
}

# Every script a selected tier calls exists: the paths of scripts/, tools/, phone/ and docker/ in the plan's command lines.
pf_scripts() {
    local plan path
    plan=$( (
        DRY=1
        SEEN=()
        run_phases
    ) 2> /dev/null)
    while IFS= read -r path; do
        [[ -e $ROOT/$path ]] || pf_fail "the plan calls $path, which is not in the tree"
    done < <(printf '%s\n' "$plan" | grep -oE '(scripts|tools|phone|docker)/[A-Za-z0-9_./-]+\.(sh|py|toml)' | sort -u)
}

# The nextest profiles the selected Rust tiers run exist, with a JUnit path and report-skipped = "all", and the cargo
# features they build exist (cargo metadata, https://doc.rust-lang.org/cargo/commands/cargo-metadata.html).
pf_nextest() {
    pf_tier_selected_any rust-host rust-host-data rust-s3 rust-stack rust-gpu-device || return 0
    local tier select profile
    while IFS= read -r tier; do
        [[ $(tier_get "$tier" kind) == nextest ]] && tier_selected "$tier" && [[ -n $(tier_track "$tier") ]] || continue
        select=$(tier_get "$tier" select)
        profile=${select#profile=}
        profile=${profile%% *}
        python3 - "$ROOT/engine/.config/nextest.toml" "$profile" << 'EOF' || pf_fail "nextest profile $profile (tier $tier) is missing in engine/.config/nextest.toml, or lacks junit.path or report-skipped = \"all\""
import sys, tomllib
cfg = tomllib.load(open(sys.argv[1], 'rb'))
p = cfg.get('profile', {}).get(sys.argv[2])
sys.exit(0 if p and p.get('junit', {}).get('path') and p['junit'].get('report-skipped') == 'all' else 1)
EOF
    done < <(tier_names)
    local feature have
    command -v cargo > /dev/null || return 0
    have=$(cd "$ROOT/engine" && cargo metadata --no-deps --format-version 1 --locked 2> /dev/null | jq -r '.packages[] | .name as $n | .features | keys[] | "\($n)/\(.)"')
    for feature in $(cpu_features | tr ',' ' '); do
        grep -qx -- "$feature" <<< "$have" || pf_fail "the cargo feature $feature (tiers.toml) does not exist"
    done
}

pf_gpus() {
    local n
    while IFS= read -r n; do
        nvidia-smi -i "$n" --query-gpu=index --format=csv,noheader > /dev/null 2>&1 || pf_fail "GPU $n is not there"
    done < <(
        {
            for tier in $(tier_names); do
                tier_selected "$tier" || continue
                for n in $(tier_get "$tier" needs | sed -n 's/^gpu://p'); do need_card "$tier" "$n"; done
            done
        } | sort -u
    )
}

# The MiB free a tier needs on its card, checked while the card can still be freed. A card cell asks what the
# installer's GPU plan asks (engine, segmenter and VLM) and is otherwise refused hours into the round: with the VLM of
# 17 GB, which the upgrade's acceptance run switches to and a fresh install takes on a card with no more room, but the
# upgrade itself with the 23 GB one that the kept 0.7.0 install has (tests/scripts/test_round_card_plan.py holds them together). `small` is the free memory
# from which the installer picks the small footprint (SMALL_MIN_FREE_MIB): the real-engine stack, the small installs
# and the device tests load models on a card other programs may hold (503 model_memory_full), and the installer would
# pick a smaller footprint than the tier is there to test.
PF_ROOM_STANDARD=34816
PF_ROOM_FULL=39936
PF_ROOM_UPGRADE=40960
PF_ROOM_SEGMENTER=4096
pf_card_room() {
    local tier card need used total
    # an install of this round that is up already is on its card
    [[ -z $(compgen -G "$OUT/.up/op-r3-*") ]] || return 0
    while read -r tier card need; do
        tier_selected "$tier" || continue
        IFS=', ' read -r used total < <(nvidia-smi -i "$card" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2> /dev/null)
        [[ $used =~ ^[0-9]+$ && $total =~ ^[0-9]+$ ]] || continue
        if [[ $need == small ]]; then
            # shellcheck source=../../lib/footprint.sh
            source "${BASH_SOURCE[0]%/*}/../../lib/footprint.sh"
            need=$SMALL_MIN_FREE_MIB
        fi
        ((total - used >= need)) || {
            pf_fail "GPU $card has $((total - used)) MiB free and $tier needs $need: other programs hold $used MiB (free the card, or leave the tier out)"
            return 0
        }
    done << EOF
install-trt 2 $PF_ROOM_FULL
upgrade-card-48 $UPGRADE_CARD $PF_ROOM_FULL
fresh-card-24 2 $PF_ROOM_STANDARD
acceptance-upgrade $UPGRADE_CARD $PF_ROOM_UPGRADE
py-gpu ${SEGMENTER_CARD:-2} $PF_ROOM_SEGMENTER
py-gpu ${_GPU_STACK_CARD:-1} small
rust-stack ${_GPU_STACK_CARD:-1} small
vram-table ${_GPU_STACK_CARD:-1} small
installs-small ${SMALL_GPU:-1} small
acceptance-small ${SMALL_GPU:-1} small
vram-budget-small ${SMALL_GPU:-1} small
upgrade-card-12 ${SMALL_GPU:-1} small
rust-gpu-device ${DEVICE_CARD:-2} small
native-parity-real ${DEVICE_CARD:-2} small
EOF
}

# pf_mac_has WHAT SCRIPT: the Mac answers SCRIPT with success (run by its login shell; the words are for the failure).
pf_mac_has() {
    ssh -o BatchMode=yes -o ConnectTimeout=15 "$MAC_HOST" "$2" > /dev/null 2>&1 || pf_fail "the Mac $MAC_HOST has no $1"
}

pf_mac() {
    pf_tier_selected_any ios-unit-ui ios-screens ios-device android-unit-core-device android-screens ios-gate android-gate \
        || return 0
    ssh -o BatchMode=yes -o ConnectTimeout=15 "$MAC_HOST" true > /dev/null 2>&1 || pf_fail "the Mac $MAC_HOST is not reachable over ssh"
    # what the gates use there and no earlier tier proves (phone/ios/scripts/gate_e2e.sh, phone/android/scripts/gate_e2e.sh)
    if tier_selected ios-gate; then
        pf_mac_has 'xcodegen and iOS simulator runtime (ios-gate)' \
            'PATH=/opt/homebrew/bin:/usr/local/bin:$PATH; command -v xcodegen && xcrun simctl list runtimes | grep -q iOS'
    fi
    if tier_selected android-gate; then
        pf_mac_has 'Android emulator and arm64 Android 16 system image (android-gate)' \
            'sdk=${ANDROID_HOME:-$HOME/Android/Sdk}; test -x "$sdk/emulator/emulator" && test -x "$sdk/platform-tools/adb" && find "$sdk"/system-images/android-36* -maxdepth 2 -name arm64-v8a -path "*google*" | grep -q .'
    fi
    if tier_selected ios-device; then
        [[ -n $DEVICE_UDID && -n $TEAM_ID ]] || pf_fail "tier ios-device needs --device-udid and --team"
    fi
}

pf_release() {
    # the phone gates build the last release's apps from its tag
    if pf_tier_selected_any ios-gate android-gate; then
        git -C "$ROOT" rev-parse --verify --quiet 'v0.7.0^{commit}' > /dev/null \
            || pf_fail "this checkout has no tag v0.7.0 (git fetch --tags; needed by ios-gate and android-gate)"
    fi
    pf_tier_selected_any acceptance-upgrade || return 0
    command -v gh > /dev/null || return 0
    timeout 60 gh release view v0.7.0 > /dev/null 2>&1 || pf_fail "the release v0.7.0 cannot be read with gh"
}

# Chromium fails every pending request (net::ERR_NETWORK_CHANGED) when a new host-side veth gets an IPv6 link-local
# address, which happens whenever any container starts: the browser tiers that drive a live stack need the udev rule that
# turns that address off. ROUND_UDEV_RULES_DIR moves the folder (the tests use it), it does not switch the check off.
PF_BROWSER_LIVE_TIERS=(fe-live fe-live-writes fe-passkeys fe-ui-acceptance)
PF_VETH_RULE=99-openprocessor-veth-no-ipv6.rules

pf_veth_rule() {
    pf_tier_selected_any "${PF_BROWSER_LIVE_TIERS[@]}" || return 0
    local installed=${ROUND_UDEV_RULES_DIR:-/etc/udev/rules.d}/$PF_VETH_RULE
    cmp -s "$ROOT/scripts/test/host/$PF_VETH_RULE" "$installed" && return 0
    pf_fail "the udev rule $installed is missing or differs from scripts/test/host/$PF_VETH_RULE; without it every container start fails the browser tiers with ERR_NETWORK_CHANGED. Install: sudo install -m 0644 scripts/test/host/$PF_VETH_RULE /etc/udev/rules.d/ && sudo udevadm control --reload"
}

# The seed of the fresh install takes its person from the face set; without it a live browser tier finds no person.
pf_seed_faces() {
    pf_tier_selected_any "${PF_BROWSER_LIVE_TIERS[@]}" || return 0
    local dir
    dir=$(input_value OP_R3_SEED_FACES)
    [[ -n $dir && -s $dir/labels.jsonl ]] \
        || pf_fail "input OP_R3_SEED_FACES must name a folder holding a non-empty labels.jsonl (scripts/datasets/fetch_commons_faces.py); $INPUTS_FILE has ${dir:-nothing}"
}

# `--ui-judge` sends the contact sheets to a hosted model at the end of tier fe-ui-acceptance, an hour into the round:
# its permission and its key file are asked for at the start.
pf_ui_judge() {
    [[ -n ${UI_JUDGE:-} ]] && tier_selected fe-ui-acceptance || return 0
    [[ $(input_value OP_UI_ACCEPTANCE_PUBLIC_DATA) == 1 ]] \
        || pf_fail "--ui-judge $UI_JUDGE: set OP_UI_ACCEPTANCE_PUBLIC_DATA=1 in $INPUTS_FILE (it says the photos the judge is sent are public)"
    [[ -n $(input_value OP_UI_JUDGE_ENV_FILE) ]] \
        || pf_fail "--ui-judge $UI_JUDGE: set OP_UI_JUDGE_ENV_FILE in $INPUTS_FILE to a file that holds ANTHROPIC_API_KEY"
}

# Tier transcript-real first talks to the person's own OpenTranscribe at the end of the fresh install's track, hours in:
# its address, its token file (never read here), the DeepStream licence and the clips are asked for at the start. An
# input that is not set at all is named by pf_inputs.
pf_transcribe() {
    tier_selected transcript-real || return 0
    local url file licence set_v
    url=$(input_value OP_R3_TRANSCRIBE_URL)
    file=$(input_value OP_R3_TRANSCRIBE_TOKEN_FILE)
    licence=$(input_value OP_R3_ACCEPT_DEEPSTREAM_LICENCE)
    set_v=$(input_value OP_VIDEO_SET_V)
    [[ -z $url ]] || curl -fsS -o /dev/null --max-time 20 "${url%/}/health/ready" 2> /dev/null \
        || pf_fail "OP_R3_TRANSCRIBE_URL: ${url%/}/health/ready does not answer with 200"
    [[ -z $file ]] || [[ -f $file && -r $file && -s $file ]] \
        || pf_fail "OP_R3_TRANSCRIBE_TOKEN_FILE ($file) is not a readable, non-empty file"
    [[ -z $licence || $licence == 1 ]] \
        || pf_fail "tier transcript-real builds the video engine from NVIDIA's DeepStream container: set OP_R3_ACCEPT_DEEPSTREAM_LICENCE=1 in $INPUTS_FILE to accept its licence, or leave the tier out"
    [[ -z $set_v || -d $set_v/derived/speech ]] \
        || pf_fail "OP_VIDEO_SET_V ($set_v) has no derived/speech clips (scripts/datasets/video_set_v.py --fetch, then --derive)"
    command -v ffmpeg > /dev/null || pf_fail "tier transcript-real needs ffmpeg (it makes the silent clip)"
}

# The whole preflight; exit 3 when anything failed.
preflight() {
    PREFLIGHT_FAILS=0
    pf_host_lock
    pf_limits
    pf_load
    pf_memory
    pf_tools
    pf_inputs
    pf_ui_judge
    pf_engine_cache
    pf_phone_refs
    pf_wheel_inputs
    pf_sam3_weights
    pf_transcribe
    pf_disk
    pf_secrets_dir
    pf_link_shared
    pf_install_bases
    pf_scale_port
    pf_stack_ports
    pf_no_strays
    pf_scripts
    pf_nextest
    pf_gpus
    pf_card_room
    pf_mac
    pf_release
    pf_veth_rule
    pf_seed_faces
    # last: it is the only check that may fetch, and only for a round every other check lets start
    ((PREFLIGHT_FAILS > 0)) || pf_images
    if ((PREFLIGHT_FAILS > 0)); then
        printf 'preflight: %s check(s) failed\n' "$PREFLIGHT_FAILS" >&2
        return 3
    fi
    printf 'preflight: ok\n'
}
