# shellcheck shell=bash
# The expansion of the inputs file, shared by scripts/test/gpu_device_tests.sh and scripts/test/round.sh (one copy).
# The shell's ${NAME:-word}, ${NAME:+word}, ${NAME} and $NAME in a value, read from the environment only (the host's
# inputs file is the one a shell sources: `export LD_LIBRARY_PATH=/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`). No command
# or arithmetic expansion exists here; a value that keeps expanding stops after 20 rounds.
expand_value() {
    local text=$1 name op word rep n=0
    local rx='\$\{([A-Za-z_][A-Za-z0-9_]*)(:[-+])([^}]*)\}' rx2='\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?'
    while [[ $text =~ $rx && n -lt 20 ]]; do
        name=${BASH_REMATCH[1]} op=${BASH_REMATCH[2]} word=${BASH_REMATCH[3]}
        if [[ $op == ":-" ]]; then rep=${!name:-$word}; else rep=${!name:+$word}; fi
        text=${text/"${BASH_REMATCH[0]}"/$rep}
        n=$((n + 1))
    done
    while [[ $text =~ $rx2 && n -lt 20 ]]; do
        name=${BASH_REMATCH[1]}
        text=${text/"${BASH_REMATCH[0]}"/${!name:-}}
        n=$((n + 1))
    done
    printf '%s' "$text"
}
