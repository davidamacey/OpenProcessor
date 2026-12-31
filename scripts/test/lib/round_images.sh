# shellcheck shell=bash
# The images of other projects a round starts from (base images of the Dockerfiles, services of the test stacks), for the
# preflight of scripts/test/round.sh: each is pinned by digest, and one that is not on this host is fetched before the
# first build. A registry that refuses (Docker Hub counts pulls: https://docs.docker.com/docker-hub/usage/) then stops the
# round in its first minute and not in the middle of its builds.
#
# Globals set by round.sh: ROOT, OUT, PREFLIGHT_ONLY. From round_preflight.sh: pf_fail, pf_needed, pf_tier_selected_any.

# The Dockerfiles the round builds; tests/scripts/test_round_preflight_images.py names the others and why.
ROUND_DOCKERFILES=(Dockerfile frontend/Dockerfile docker/postgres/Dockerfile docker/op-server/Dockerfile
    docker/segmenter/Dockerfile docker/frame-engine/Dockerfile docker/test/Dockerfile.fake-vlm
    docker/test/Dockerfile.fake-segmenter)
_PINNED='[a-z0-9][a-z0-9./-]*:[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}'

# pinned_images: the pinned images the selected tiers need, one per line.
pinned_images() {
    local file
    {
        if pf_needed '^images$' && [[ ! -e $OUT/.built/images ]]; then
            for file in "${ROUND_DOCKERFILES[@]}"; do grep -shoE "$_PINNED" "$ROOT/$file"; done
        fi
        if pf_tier_selected_any transcript-real; then grep -shoE "$_PINNED" "$ROOT/docker/video-engine/Dockerfile"; fi
        if pf_needed '^(harness|install):'; then
            grep -shoE "$_PINNED" "$ROOT"/docker/test/compose*.yml
            # the other services of the product's compose file belong to profiles an install turns on itself
            grep -shoE "$_PINNED" "$ROOT/docker-compose.yml" | grep -E '^(valkey/valkey|tusproject/tusd):'
        fi
    } | sort -u
}

# _fetch_image REF: three tries; a refusal (the pull limit, no access, no such image) is final at once.
_fetch_image() {
    local try said
    for try in 1 2 3; do
        said=$(timeout 900 docker pull -q "$1" 2>&1) && return 0
        ! grep -qiE 'toomanyrequests|rate limit|unauthorized|denied|not found|manifest unknown' <<< "$said" || break
        ((try == 3)) || sleep "${ROUND_PULL_WAIT:-15}"
    done
    pf_fail "the image ${1%@*} is not on this host and cannot be fetched: $(tail -n 1 <<< "$said")"
    return 1
}

pf_images() {
    local ref
    local -a missing=()
    while IFS= read -r ref; do
        docker image inspect "$ref" > /dev/null 2>&1 || missing+=("$ref")
    done < <(pinned_images)
    ((${#missing[@]} > 0)) || return 0
    if ((PREFLIGHT_ONLY == 1)); then
        printf 'preflight: a round fetches %s image(s) first: %s\n' "${#missing[@]}" "${missing[*]%@*}"
        return 0
    fi
    for ref in "${missing[@]}"; do
        printf 'preflight: fetching %s\n' "${ref%@*}"
        _fetch_image "$ref" || return 0 # one refusal is enough to know
    done
}
