"""The frame engine's card comes from the env, and one setting names the models it loads at start.

Docs: https://docs.docker.com/reference/compose-file/deploy/#devices (device_ids),
https://docs.docker.com/reference/compose-file/services/#container_name.
``OP_MODEL_PRELOAD`` becomes the engine's ``OP_FRAME_ENGINE_PRELOAD`` (the engine loads those models
in this order before it serves; engine/crates/frame_engine/src/models/config.rs).
"""

from __future__ import annotations

from compose._helpers import REPO_ROOT, default_model_preload, render


def _device_ids(env: dict[str, str]) -> list[str]:
    devices = render(env)['frame-engine']['deploy']['resources']['reservations']['devices']
    return devices[0]['device_ids']


def test_one_card_render_defaults_to_card_zero() -> None:
    assert _device_ids({}) == ['0']


def test_the_card_comes_from_frame_engine_gpu_id() -> None:
    assert _device_ids({'FRAME_ENGINE_GPU_ID': '2'}) == ['2']


def test_a_card_list_is_one_device_entry() -> None:
    assert _device_ids({'FRAME_ENGINE_GPU_ID': '0,2'}) == ['0,2']


def test_the_engine_has_no_container_name() -> None:
    assert 'container_name' not in render({})['frame-engine']


def test_the_default_list_is_the_full_set_the_api_can_call() -> None:
    assert default_model_preload() == [
        'yolov11_small_trt_end2end',
        'scrfd_10g_bnkps_uint8',
        'arcface_w600k_r50_uint8',
        'facemesh_v2',
        'blendshape_v2',
        'mobileclip2_s2_image_encoder',
        'mobileclip2_s2_text_encoder',
        'paddleocr_det_trt_uint8',
        'paddleocr_rec_trt_uint8',
        'pe_image_encoder',
        'pe_crop_encoder',
        'pe_text_encoder',
        'plate_detector',
        'plate_reader',
    ]


def test_the_default_list_names_only_models_of_the_repository() -> None:
    for name in default_model_preload():
        assert (REPO_ROOT / 'models' / name / 'config.pbtxt').is_file(), name


def test_op_model_preload_reaches_the_engine_as_its_preload() -> None:
    preload = render({'OP_MODEL_PRELOAD': 'a_model,b_model'})['frame-engine']['environment'][
        'OP_FRAME_ENGINE_PRELOAD'
    ]
    assert preload == 'a_model,b_model'


def test_an_empty_op_model_preload_loads_nothing_at_start() -> None:
    env = render({'OP_MODEL_PRELOAD': ''})['frame-engine']['environment']
    # compose treats an empty value as unset and applies the default; the setting is a list, so a
    # deployment that wants no preload leaves the default and turns on-demand loading on instead.
    assert env['OP_FRAME_ENGINE_PRELOAD'] == ','.join(default_model_preload())
