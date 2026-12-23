# shellcheck shell=bash
# What a card-size cell of the round is about, read from the install itself: the footprint and GPU profile the installer
# recorded (.install/state.json) and the executor setting compose reads (.env, that one line). A cell whose install runs
# something else proves nothing about its card size, however green its models and its memory are.
#
# Sourced inside a step's shell (round_install.sh); defines one function.

# cell_state INSTALL_DIR FOOTPRINT PROFILE EXECUTOR: `auto` also takes an install that sets no executor (the default).
cell_state() {
    local dir=$1 want_footprint=$2 want_profile=$3 want_executor=$4 footprint profile executor
    footprint=$(jq -r '.footprint // ""' "$dir/.install/state.json") || return 1
    profile=$(jq -r '.gpu_plan // "" | split(",") | map(select(startswith("profile="))) | .[0] // "" | ltrimstr("profile=")' \
        "$dir/.install/state.json") || return 1
    # the installer keeps what it computes in managed.env and a person's .env wins, the order compose reads them in
    executor=$(cat "$dir/.install/managed.env" "$dir/.env" | sed -n 's/^OP_FRAME_ENGINE_EXECUTOR=//p' | tail -1) || return 1
    echo "cell_state: footprint=$footprint profile=$profile executor=${executor:-auto}"
    [[ $footprint == "$want_footprint" && $profile == "$want_profile" && ${executor:-auto} == "$want_executor" ]] || {
        echo "cell_state: $dir records footprint=$footprint profile=$profile executor=${executor:-auto}," \
            "not footprint=$want_footprint profile=$want_profile executor=$want_executor" >&2
        return 1
    }
}
