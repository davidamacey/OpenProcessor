# shellcheck shell=bash
# round_transcript.sh - tier transcript-real: video sound through the person's own OpenTranscribe, on the fresh install.
# Sourced by round.sh after round_install.sh (INST_DIR, inst_url, with_key, _fresh_args, seed_root). Not run on its own.
# shellcheck disable=SC2154

# tier_transcript_real: the last tier of the fresh install's track. A second installer run adds the video tier (a
# transcript starts when a video has been analysed) and connects the install to OpenTranscribe; the two clips go into a
# library of their own, and round_transcript.py judges them. The token file is named to the installer and to the check,
# never read here. Each run makes a new library: a clip erased from a library stays erased in it.
tier_transcript_real() {
    local url token slug truth
    local -a extra=() licence=()
    mapfile -t extra < <(_fresh_args)
    # the licence is the person's to accept: without it the installer leaves the video tier out
    [[ $(input_value OP_R3_ACCEPT_DEEPSTREAM_LICENCE) != 1 ]] || licence=(--accept-deepstream-licence)
    url=$(input_value OP_R3_TRANSCRIBE_URL)
    token=$(input_value OP_R3_TRANSCRIBE_TOKEN_FILE)
    slug="r3-ot-$(date -u +%m%d%H%M%S)"
    truth="$OUT/transcript-real.said.json"
    stepn clips 900 "$PY" scripts/test/lib/round_transcript.py clips --set-v "$(input_value OP_VIDEO_SET_V)" \
        --out "$(seed_root)/transcript" --truth "$truth"
    stepn connect 14400 env "OP_IMAGE_REPO=$LOCAL_REPO" "$OUT/release/setup-openprocessor.sh" --unattended \
        --dir "$(INST_DIR fresh)" --project op-r3-inst --port-base "$INST_BASE" --executor rust --layout home --footprint small \
        --tiers "$INST_TIERS,video" "${licence[@]}" --transcribe-url "$url" --transcribe-token-file "$token" \
        "${extra[@]}" --gpu-plan "$INST_GPU_PLAN,video=$INST_GPU" \
        --release-dir "$OUT/release" --version "v$(< "$ROOT/VERSION")" --image-tag "$ROUND_IMAGE_TAG"
    stepn health 900 curl -fsS -o /dev/null --max-time 60 --retry 10 --retry-delay 20 --retry-connrefused "$(inst_url)/ready"
    step_sh library 3600 "$(with_key op-r3-inst "$PY" scripts/validation/ch4_load_library.py --api "$(inst_url)" run \
        --project "$slug" --create library --folder /data/seed/transcript)"
    step_sh check 9000 "$(with_key op-r3-inst "$PY" scripts/test/lib/round_transcript.py check --api "$(inst_url)" \
        --library "$slug" --compose-project op-r3-inst --transcribe-url "$url" --token-file "$token" --truth "$truth" \
        --work "$OUT/transcript-real")"
    junit_steps
}
