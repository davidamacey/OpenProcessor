#!/bin/bash
# =============================================================================
# model_groups.sh - the model export groups: which tiers run them, which Triton
# models they load, which files prove they ran, which models /health requires
# =============================================================================
# Sourced by model_setup.sh. Tables only; no side effects.

[[ -n "${_MODEL_GROUPS_SH_LOADED:-}" ]] && return 0
_MODEL_GROUPS_SH_LOADED=1

MODEL_SETUP_ALL_GROUPS=(preflight base yolo mobileclip faces ocr identity_text_detector identity_text pe video)

# shellcheck source=bind_dirs.sh
source "$(dirname "${BASH_SOURCE[0]}")/bind_dirs.sh"

# identity_text_detector is in the default list: the plate detector, our own model, whose ONNX is a release
# asset (scripts/release/publish_onnx_assets.py) that export/export_identity_text_detector.py fetches.
# identity_text is in the default list too (owner, 5 Dec 2026): the plate reader (fast-plate-ocr's line
# reader) that reads each plate cut beside PP-OCR; the owner accepts its weights as published, and
# ATTRIBUTION.md states plainly that their licence and training data are not given by the publisher.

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

# model_setup_groups_for_tiers "core curation ..." -> ordered group names
# (the faces group is left out when OP_FACES_ENABLED is false). The library's image encoder is the
# core encoder (OP_CORE_ENCODER, the one that serves): the pe group runs when the curation tier is
# on (workspaces are PE) or the core tier has encoder pe, the mobileclip group when the core tier
# has encoder mobileclip (Apple's research licence, ATTRIBUTION.md). MODEL_SETUP_BOTH_ENCODERS=1
# (the installer's --encoder both, recorded in .install/state.json) builds both sets whichever serves.
model_setup_groups_for_tiers() {
    local tiers=" $1 " g faces_rc=0 encoder pe=0 mobileclip=0 core=0 curation=0 video=0
    model_setup_faces_enabled || faces_rc=$?
    ((faces_rc == 2)) && return 2
    encoder="$(model_setup_core_encoder)" || return 2
    [[ "$tiers" == *" core "* ]] && core=1
    [[ "$tiers" == *" curation "* ]] && curation=1
    [[ "$tiers" == *" video "* ]] && video=1
    [[ "$encoder" == pe || "${MODEL_SETUP_BOTH_ENCODERS:-0}" == 1 ]] && pe=1
    [[ "$encoder" == mobileclip || "${MODEL_SETUP_BOTH_ENCODERS:-0}" == 1 ]] && mobileclip=1
    for g in "${MODEL_SETUP_ALL_GROUPS[@]}"; do
        [[ "$g" == faces && $faces_rc -eq 1 ]] && continue
        case "$g" in
            pe) ((curation || (core && pe))) && echo "$g" ;;
            mobileclip) ((core && mobileclip)) && echo "$g" ;;
            video) ((core && video)) && echo "$g" ;;
            *) ((core)) && echo "$g" ;;
        esac
    done
    return 0
}

# The video group exports the video engine's detectors as ONNX files and a manifest; the engine builds
# its own TensorRT engines from them in its container, so the group loads no Triton model and stamps
# no engine. Its proof is the manifest under the weights folder (OP_MODEL_CACHE_DIR/pytorch_models).

# model_setup_group_models NAME -> Triton models loaded after the group (and so the models the group's
# health wait and OP_REQUIRED_MODELS name: each one is in docker-compose.yml's OP_TRITON_PRELOAD default, or
# a restart of Triton would leave it unloaded; the CLI leaves the family OP_CORE_ENCODER does not name out of
# that default, and its models load on demand). The faces group builds the FP32 pair too, but nothing calls
# it (the frame engine runs the uint8 builds), so only the uint8 pair is loaded; the FP32 pair loads on
# demand (`make load-face-models`).
model_setup_group_models() {
    case "$1" in
        yolo) echo "yolov11_small_trt_end2end" ;;
        mobileclip) echo "mobileclip2_s2_image_encoder mobileclip2_s2_text_encoder" ;;
        faces) echo "scrfd_10g_bnkps_uint8 arcface_w600k_r50_uint8" ;;
        ocr) echo "paddleocr_det_trt_uint8 paddleocr_rec_trt_uint8" ;;
        identity_text) echo "identity_text_reader" ;;
        identity_text_detector) echo "identity_text_detector" ;;
        pe) echo "pe_image_encoder pe_crop_encoder pe_text_encoder" ;;
        *) echo "" ;;
    esac
}

# model_setup_group_outputs NAME -> host paths that prove the group ran
model_setup_group_outputs() {
    local m="${OP_DIR:?OP_DIR not set}/models"
    case "$1" in
        yolo) echo "$m/yolov11_small_trt_end2end/1/model.plan" ;;
        mobileclip) echo "$m/mobileclip2_s2_image_encoder/1/model.plan $m/mobileclip2_s2_text_encoder/1/model.plan" ;;
        faces) echo "$m/scrfd_10g_bnkps/1/model.plan $m/arcface_w600k_r50/1/model.plan" \
            "$m/scrfd_10g_bnkps_uint8/1/model.plan $m/arcface_w600k_r50_uint8/1/model.plan" ;;
        ocr) echo "$m/paddleocr_det_trt_uint8/1/model.plan $m/paddleocr_rec_trt_uint8/1/model.plan" ;;
        identity_text) echo "$m/identity_text_reader/1/model.plan" ;;
        identity_text_detector) echo "$m/identity_text_detector/1/model.plan" ;;
        pe) echo "$m/pe_image_encoder/1/model.plan $m/pe_crop_encoder/1/model.plan" \
            "$m/pe_text_encoder/1/model.plan" ;;
        video) echo "$(model_cache_weights_dir "$OP_DIR")/video/manifest.json" ;;
        *) echo "" ;;
    esac
}

# model_setup_group_engines NAME -> one line per TensorRT engine the group builds, tab
# separated: model, the ONNX (relative to OP_DIR) it is built from, the precision the
# build is designed for. These are the engines that carry a build stamp
# (.install/precision.tsv, see model_setup.sh); the PE text tower plan is parity-gated at build (export/pe_text_engine.py) but has no stamp: a changed
# text-engine recipe is NOT detected by the stamp check; only the output-file check above rebuilds a missing plan.
model_setup_group_engines() {
    local t=$'\t'
    case "$1" in
        yolo) echo "yolov11_small_trt_end2end${t}models/yolov11_small_end2end/1/model.onnx${t}fp16" ;;
        mobileclip)
            echo "mobileclip2_s2_image_encoder${t}pytorch_models/mobileclip2_s2_image_encoder.onnx${t}fp16"
            echo "mobileclip2_s2_text_encoder${t}pytorch_models/mobileclip2_s2_text_encoder.onnx${t}fp32"
            ;;
        faces)
            echo "scrfd_10g_bnkps${t}pytorch_models/scrfd_10g_bnkps.onnx${t}fp16"
            echo "arcface_w600k_r50${t}pytorch_models/arcface_w600k_r50.onnx${t}fp16"
            echo "scrfd_10g_bnkps_uint8${t}pytorch_models/scrfd_10g_bnkps.onnx${t}fp16"
            echo "arcface_w600k_r50_uint8${t}pytorch_models/arcface_w600k_r50.onnx${t}fp16"
            ;;
        ocr)
            echo "paddleocr_det_trt_uint8${t}pytorch_models/paddleocr/ppocrv6_det_medium.onnx${t}fp32"
            echo "paddleocr_rec_trt_uint8${t}pytorch_models/paddleocr/ppocrv6_rec_medium.onnx${t}fp32"
            ;;
        identity_text)
            echo "identity_text_reader${t}pytorch_models/identity_text/cct_s_v2_global.onnx${t}fp32"
            ;;
        identity_text_detector)
            echo "identity_text_detector${t}pytorch_models/identity_text_detector/identity_text_detector.onnx${t}fp16"
            ;;
        pe)
            echo "pe_image_encoder${t}pytorch_models/pe_image_encoder.onnx${t}fp16"
            echo "pe_crop_encoder${t}pytorch_models/pe_crop_encoder.onnx${t}fp16"
            ;;
        *) return 0 ;;
    esac
}

# model_setup_all_models "core curation ..." -> every Triton model of the tiers' groups (the
# list the installer's health check waits on); the faces group's models drop out when faces are off.
model_setup_all_models() {
    local g groups
    groups="$(model_setup_groups_for_tiers "$1")" || return 2
    for g in $groups; do model_setup_group_models "$g"; done
}

# model_setup_required_models "core curation ..." -> comma list for OP_REQUIRED_MODELS, the
# models the API's /health waits on. OCR, the plate detector and the plate reader are installed on every profile
# but do not gate readiness (a feature that degrades or reports itself unavailable never turns /ready red; without
# the reader PP-OCR reads alone), and the PE text tower stays optional (the ONNX Runtime fallback build exists).
model_setup_required_models() {
    local g m out=() groups
    groups="$(model_setup_groups_for_tiers "$1")" || return 2
    for g in $groups; do
        [[ "$g" == ocr || "$g" == identity_text_detector || "$g" == identity_text ]] && continue
        for m in $(model_setup_group_models "$g"); do
            [[ "$m" == pe_text_encoder ]] || out+=("$m")
        done
    done
    (
        IFS=,
        echo "${out[*]}"
    )
}
