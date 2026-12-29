#!/bin/bash
# =============================================================================
# model_groups.sh - the model install groups: which tiers run them, which
# models they install, which files prove they ran, which models /health requires,
# and which models the engine loads at start (model_start_list)
# =============================================================================
# Sourced by model_setup.sh and compose_files.sh. Tables only; no side effects.

[[ -n "${_MODEL_GROUPS_SH_LOADED:-}" ]] && return 0
_MODEL_GROUPS_SH_LOADED=1

MODEL_SETUP_ALL_GROUPS=(preflight yolo mobileclip faces ocr plate_detector plate_reader pose pe video engines)

# The library directory by expansion: no `dirname` process per sourced file (a bare name has no slash).
_MODEL_GROUPS_SH_DIR="${BASH_SOURCE[0]}"
[[ "$_MODEL_GROUPS_SH_DIR" == */* ]] && _MODEL_GROUPS_SH_DIR="${_MODEL_GROUPS_SH_DIR%/*}" || _MODEL_GROUPS_SH_DIR=.
# shellcheck source=bind_dirs.sh
source "${_MODEL_GROUPS_SH_DIR}/bind_dirs.sh"
# shellcheck source=footprint.sh
source "${_MODEL_GROUPS_SH_DIR}/footprint.sh"

# plate_detector is in the default list, but its model is the project's own and is not published: the
# group converts a detector the user supplies (export/model_sources.py) and is reported unavailable without one.
# plate_reader is in the default list too (owner, 5 Dec 2026): the plate reader (fast-plate-ocr's line
# reader) that reads each plate cut beside PP-OCR; the owner accepts its weights as published, and
# ATTRIBUTION.md states plainly that their licence and training data are not given by the publisher.

# pose is in the default list: Ultralytics' published YOLO26 small pose checkpoint (the photo engine's `pose`
# branch, off in every preset until a library or a file chooses it). It is never preloaded: the engine loads it
# on first use (src/clients/model_residency.py opt_in_models). The engines group builds its TensorRT engines as a
# detector's (plan 34, fam-roles).

# model_setup_faces_enabled -> 0 faces on, 1 faces off (OP_FACES_ENABLED), 2 not a boolean.
# The same vocabulary as src/config/env.py: a malformed value is an error, never a guess.
model_setup_faces_enabled() {
    local v="${OP_FACES_ENABLED:-true}"
    case "${v,,}" in
        1 | true | yes | on) return 0 ;;
        0 | false | no | off) return 1 ;;
        *)
            echo "OP_FACES_ENABLED=${v}: not a boolean (use true or false)" >&2; return 2
            ;;
    esac
}

# model_setup_core_encoder -> pe | mobileclip, the encoder of the core routes (OP_CORE_ENCODER,
# default pe). The same vocabulary as src/config/settings.py: any other value is an error.
model_setup_core_encoder() {
    local v="${OP_CORE_ENCODER:-pe}"
    case "$v" in
        pe | mobileclip) echo "$v" ;;
        *)
            echo "OP_CORE_ENCODER=${v}: not one of pe, mobileclip" >&2; return 2
            ;;
    esac
}

# model_start_list ENCODER FACES FREE_MIB -> OP_MODEL_PRELOAD (comma list): the models the engine loads at start.
# On a card with SMALL_MIN_FREE_MIB free the library ingest set (detector, faces and expressions unless FACES is
# false, the OCR pair, the image encoder and text tower of ENCODER), so one photo is processed in one pass; on a
# smaller card the text tower alone, so a search by words answers at once. Every other model loads on first use.
# Python twin: src/domain/model_sets.py start_list.
model_start_list() {
    local encoder="${1:-pe}" free="$3" tower image names="yolo26_small_trt" faces_rc=0
    [[ "$free" =~ ^[0-9]+$ ]] || return 1
    OP_CORE_ENCODER="$encoder" model_setup_core_encoder > /dev/null || return 2
    tower="$(OP_CORE_ENCODER="$encoder" footprint_text_tower)" || return 1
    if ((free < SMALL_MIN_FREE_MIB)); then
        echo "$tower"
        return 0
    fi
    image="${tower%_text_encoder}_image_encoder"
    OP_FACES_ENABLED="$2" model_setup_faces_enabled || faces_rc=$?
    ((faces_rc == 2)) && return 2
    ((faces_rc == 0)) && names+=" $(model_setup_group_models faces)"
    names+=" $(model_setup_group_models ocr) $image $tower"
    echo "${names// /,}"
}

# model_setup_engines_enabled -> 0 the TensorRT engines are built, 1 they are not (every family is on the rust
# executor), 2 not an executor. OP_FRAME_ENGINE_EXECUTOR is the installer's --executor (default auto, the engine's
# own default); with rust the build is skipped unless OP_FRAME_ENGINE_EXECUTOR_FAMILIES gives a family
# tensorrt or auto (plan 09 section 8: `engines needed` lists exactly what the settings ask for).
model_setup_engines_enabled() {
    local v="${OP_FRAME_ENGINE_EXECUTOR:-auto}"
    case "$v" in
        auto | tensorrt) return 0 ;;
        rust)
            [[ ",${OP_FRAME_ENGINE_EXECUTOR_FAMILIES:-}," == *=tensorrt,* || ",${OP_FRAME_ENGINE_EXECUTOR_FAMILIES:-}," == *=auto,* ]] && return 0
            return 1
            ;;
        *)
            echo "OP_FRAME_ENGINE_EXECUTOR=${v}: not one of auto, rust, tensorrt" >&2; return 2
            ;;
    esac
}

# model_setup_groups_for_tiers "core curation ..." -> ordered group names
# (the faces group is left out when OP_FACES_ENABLED is false). The library's image encoder is the
# core encoder (OP_CORE_ENCODER, the one that serves). The engine tier (the image engine alone) takes the core
# groups but the two plate models, which only the product turns on. The pe group runs when the curation tier is
# on (workspaces are PE) or the core tier has encoder pe, the mobileclip group when the core tier
# has encoder mobileclip (Apple's research licence, ATTRIBUTION.md). MODEL_SETUP_BOTH_ENCODERS=1
# (the installer's --encoder both, recorded in .install/state.json) builds both sets whichever serves.
model_setup_groups_for_tiers() {
    local tiers=" $1 " g faces_rc=0 encoder pe=0 mobileclip=0 core=0 curation=0 video=0
    local engines_rc=0 engine=0
    model_setup_faces_enabled || faces_rc=$?
    ((faces_rc == 2)) && return 2
    model_setup_engines_enabled || engines_rc=$?
    ((engines_rc == 2)) && return 2
    encoder="$(model_setup_core_encoder)" || return 2
    [[ "$tiers" == *" core "* ]] && core=1
    [[ "$tiers" == *" engine "* ]] && core=1 engine=1
    [[ "$tiers" == *" curation "* ]] && curation=1
    [[ "$tiers" == *" video "* ]] && video=1
    [[ "$encoder" == pe || "${MODEL_SETUP_BOTH_ENCODERS:-0}" == 1 ]] && pe=1
    [[ "$encoder" == mobileclip || "${MODEL_SETUP_BOTH_ENCODERS:-0}" == 1 ]] && mobileclip=1
    for g in "${MODEL_SETUP_ALL_GROUPS[@]}"; do
        [[ "$g" == faces && $faces_rc -eq 1 ]] && continue
        [[ "$g" == engines && $engines_rc -eq 1 ]] && continue
        case "$g" in
            pe) ((curation || (core && pe))) && echo "$g" ;;
            mobileclip) ((core && mobileclip)) && echo "$g" ;;
            video) ((core && video)) && echo "$g" ;;
            plate_detector | plate_reader) ((core && ! engine)) && echo "$g" ;;
            *) ((core)) && echo "$g" ;;
        esac
    done
    return 0
}

# The video group exports the video engine's detectors as ONNX files and a manifest; the engine builds
# its own TensorRT engines from them in its container, so the group installs no repository model. Its proof
# is the manifest under the weights folder (OP_MODEL_CACHE_DIR/pytorch_models).

# The engines group installs no repository model: it builds the TensorRT engines of the models the other
# groups installed (plan 09 section 4.3), from the frame engine's own list of what its settings need.

# model_setup_group_models NAME -> the repository models the group installs (and so the models OP_REQUIRED_MODELS
# names: the
# ones outside the start list (model_start_list) load on first use). The faces group installs the uint8 pair, which the frame engine runs (the FP32 pair has no caller), and the
# two models of the face landmarker (facemesh_v2 and blendshape_v2, the expression scores of the photo engine, served
# on its own executor); a feature that degrades, they are in the start list but do not gate readiness.
model_setup_group_models() {
    case "$1" in
        yolo) echo "yolov11_small_trt_end2end yolo26_small_trt" ;;
        mobileclip) echo "mobileclip2_s2_image_encoder mobileclip2_s2_text_encoder" ;;
        faces) echo "scrfd_10g_bnkps_uint8 arcface_w600k_r50_uint8 facemesh_v2 blendshape_v2" ;;
        ocr) echo "paddleocr_det_trt_uint8 paddleocr_rec_trt_uint8" ;;
        plate_reader) echo "plate_reader" ;;
        plate_detector) echo "plate_detector" ;;
        pose) echo "yolo26_small_pose" ;;
        pe) echo "pe_image_encoder pe_crop_encoder pe_text_encoder" ;;
        *) echo "" ;;
    esac
}

# model_setup_all_models "core curation ..." -> every model of the tiers' groups (the
# list the installer checks); the faces group's models drop out when faces are off.
model_setup_all_models() {
    local g groups
    groups="$(model_setup_groups_for_tiers "$1")" || return 2
    for g in $groups; do model_setup_group_models "$g"; done
}

# model_setup_opt_in_models -> models an install puts in the repository but never preloads: the engine loads them on
# first use (src/clients/model_residency.py), so they are neither in
# OP_MODEL_PRELOAD nor required: the pose model of the photo engine's `pose` branch (OP_POSE_MODEL), and the
# detector that was the default before yolo26_small_trt, loaded when an ingest profile or a call names it.
model_setup_opt_in_models() {
    echo "yolo26_small_pose yolov11_small_trt_end2end"
}

# model_setup_soft_models -> models an install preloads that never gate readiness: the face landmarker's two (a
# feature that degrades, like OCR and the plate models).
model_setup_soft_models() {
    echo "facemesh_v2 blendshape_v2"
}

# model_setup_required_models "core curation ..." -> comma list for OP_REQUIRED_MODELS, the
# models the API's /health waits on. OCR, the plate detector and the plate reader are installed on every profile
# but do not gate readiness (a feature that degrades or reports itself unavailable never turns /ready red; without
# the reader PP-OCR reads alone), the PE text tower stays optional, and the opt-in models (never preloaded, loaded
# on first use) are not required.
model_setup_required_models() {
    local g m out=() groups opt_in soft
    groups="$(model_setup_groups_for_tiers "$1")" || return 2
    opt_in=" $(model_setup_opt_in_models) "
    soft=" $(model_setup_soft_models) "
    for g in $groups; do
        [[ "$g" == ocr || "$g" == plate_detector || "$g" == plate_reader ]] && continue
        for m in $(model_setup_group_models "$g"); do
            [[ "$m" == pe_text_encoder || "$opt_in" == *" $m "* || "$soft" == *" $m "* ]] || out+=("$m")
        done
    done
    (
        IFS=,
        echo "${out[*]}"
    )
}
