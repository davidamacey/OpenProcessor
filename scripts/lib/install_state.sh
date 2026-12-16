#!/bin/bash
# =============================================================================
# install_state.sh - edits of an install's .install/state.json that the CLI makes
# =============================================================================
# Sourced by `openprocessor`. The installer writes the file whole (state_write in setup-openprocessor.sh); the CLI
# has none of its variables, so it edits the one record it owns the end of.

[[ -n "${_INSTALL_STATE_SH_LOADED:-}" ]] && return 0
_INSTALL_STATE_SH_LOADED=1

# state_drop_upgrade_record FILE -- the upgrade is done: remove the three lines `_state_upgrade_lines` wrote
# (upgrade_from_version, upgrade_from_image_tag, upgrade_backup). Atomic, mode 600. Prints "dropped" when a record was
# there, nothing when there was none; the backup stays in backups/.
state_drop_upgrade_record() {
    local file="$1" tmp dir
    grep -qE '^  "upgrade_backup": ' "$file" 2> /dev/null || return 0
    [[ "$file" == */* ]] && dir="${file%/*}" || dir=.
    tmp="$(mktemp "${dir}/state.XXXXXX")" || return 1
    grep -vE '^  "upgrade_(from_version|from_image_tag|backup)": ' "$file" > "$tmp" || true
    mv -f "$tmp" "$file"
    echo dropped
}
