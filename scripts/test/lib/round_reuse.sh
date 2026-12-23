# shellcheck shell=bash
# shellcheck disable=SC2034  # GREEN is read by round.sh and the other libraries
# The green results that outlive a round folder, for scripts/test/round.sh: before the round a tier whose result was
# proven on the same content is marked green and its report copied into the --out; after a tier its result is kept, or,
# on a red, an older green of the same content is dropped. What "the same content" is: scripts/test/tier_keys.py; the
# store: scripts/test/tier_reuse.py.
#
# Globals set by round.sh: ROOT, OUT, DRY, REUSE, KEEP (array), INPUTS_FILE, MAC_HOST, HEAD_SHA, UI_STAGE, PHASE.

# ROUND_REUSE_STORE: another store than .claude/cache/tiers of the main checkout
_tier_reuse() {
    local -a store=()
    [[ -z ${ROUND_REUSE_STORE:-} ]] || store=(--store "$ROUND_REUSE_STORE")
    python3 "$ROOT/scripts/test/tier_reuse.py" --root "$ROOT" --inputs "$INPUTS_FILE" --mac-host "$MAC_HOST" \
        "${store[@]}" "$@"
}

# reuse_facts TIER: what the round's own flags change in the tier's command, as --fact words, one per line.
reuse_facts() {
    local tier=$1 need
    if [[ $tier == precommit ]]; then printf '%s\n' --fact "$tier:skip=$(covered_hooks)"; fi
    while IFS= read -r need; do
        [[ $need != gpu:* ]] || printf '%s\n' --fact "$tier:$need=$(need_card "$tier" "${need#gpu:}")"
    done < <(tier_get "$tier" needs)
}

# A tier of an install that --keep leaves up runs: the install is there for what follows the round.
_reuse_kept_install() {
    local name
    for name in ${KEEP[@]+"${KEEP[@]}"}; do
        grep -qx -- "install:${name#inst-}" <<< "$(tier_get "$1" needs)" && return 0
    done
    return 1
}

declare -A REUSED=()

# _own_row TIER: the third field of the tier's last row in this --out (a time, `reused`, a reason), or nothing.
_own_row() {
    [[ ! -f $OUT/status.tsv ]] || awk -F'\t' -v tier="$1" '$1 == tier {last = $3 == "" ? "-" : $3} END {print last}' "$OUT/status.tsv"
}

# Every selected tier whose recorded result is of today's content becomes green, as --resume-green makes one of this
# --out. A tier this --out ran itself is not looked up: its own result counts, and --resume-green keeps it. Which hooks precommit skips depends on the tiers of the round, not on which of them are green.
mark_reused() {
    ((REUSE == 1)) || return 0
    local tier head at key plan own
    local -a names=() facts=() more=()
    while IFS= read -r tier; do
        tier_selected "$tier" && [[ -n $(tier_track "$tier") && -z $(known_red_reason "$tier") ]] || continue
        [[ -z $(tier_excluded_reason "$tier") ]] && ! _reuse_kept_install "$tier" || continue
        own=$(_own_row "$tier")
        [[ -z $own || $own == reused ]] || continue
        names+=("$tier")
        mapfile -t more < <(reuse_facts "$tier")
        facts+=("${more[@]}")
    done < <(tier_names)
    ((${#names[@]} > 0)) || return 0
    plan=$(_tier_reuse plan "${facts[@]}" "${names[@]}") || die "reading the recorded results failed (--no-reuse runs every tier)" 3
    while IFS=$'\t' read -r tier head at key; do
        [[ -n $tier ]] || continue
        GREEN[$tier]=1
        REUSED[$tier]="$head"$'\t'"$at"$'\t'"$key"
        say "reused: $tier is green on the same content since $at (head ${head:0:12}); not run"
    done <<< "$plan"
}

# The reports of the reused tiers, where the verdict reads them. One that cannot be brought back runs.
restore_reused() {
    local tier head at key
    for tier in "${!REUSED[@]}"; do
        [[ $(_own_row "$tier") != reused ]] || continue # an earlier call on this --out brought it
        IFS=$'\t' read -r head at key <<< "${REUSED[$tier]}"
        tier_clean "$tier"
        if _tier_reuse restore "$tier" --key "$key" --out "$OUT"; then
            printf '%s\t0\treused\t%s\t%s\n' "$tier" "$head" "$at" >> "$OUT/status.tsv"
            printf 'reused: green on the same content since %s (head %s)\nrc=0\n' "$at" "$head" > "$OUT/$tier.log"
        else
            unset "GREEN[$tier]" "REUSED[$tier]"
        fi
    done
}

# reuse_key TIER: its key before it runs, or nothing when its result cannot be kept (the reason is in its log).
reuse_key() {
    local -a facts=()
    mapfile -t facts < <(reuse_facts "$1")
    _tier_reuse key "${facts[@]}" "$1" 2>> "$OUT/$1.log" || true
}

# reuse_keep TIER KEY: after the run. A result that may not be kept is still this round's result.
reuse_keep() {
    local tier=$1 key=$2
    local -a facts=()
    [[ -n $key ]] || return 0
    if ((TIER_RC == 0)); then
        mapfile -t facts < <(reuse_facts "$tier")
        _tier_reuse record "${facts[@]}" "$tier" --key "$key" --out "$OUT" && return 0
    fi
    _tier_reuse forget "$tier" --key "$key"
}
