"""The committed model configs: the detectors' match the renderer that writes a promoted model's
config; the encoders' are hand-maintained files that must stay readable."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[1]


def signature(text: str) -> dict[str, Any]:
    """Platform, batch size and the (block, name, datatype, dims) of every tensor."""
    text = re.sub(r'#.*', '', text)
    tensors = []
    for block in ('input', 'output'):
        match = re.search(rf'^{block}\s*\[(.*?)^\]', text, re.DOTALL | re.MULTILINE)
        assert match, block
        for entry in re.finditer(
            r'name:\s*"(\w+)"\s*data_type:\s*(TYPE_\w+)\s*dims:\s*\[([^\]]*)\]', match.group(1)
        ):
            dims = tuple(int(d) for d in entry.group(3).replace(' ', '').split(','))
            tensors.append((block, entry.group(1), entry.group(2), dims))
    platform = re.search(r'^platform:\s*"(\w+)"', text, re.MULTILINE)
    max_batch = re.search(r'^max_batch_size:\s*(\d+)', text, re.MULTILINE)
    assert platform is not None
    assert max_batch is not None
    return {
        'platform': platform.group(1),
        'max_batch': int(max_batch.group(1)),
        'tensors': tensors,
    }


def committed(model: str) -> dict[str, Any]:
    return signature((ROOT / 'models' / model / 'config.pbtxt').read_text())


@pytest.mark.parametrize(
    ('model', 'max_batch'),
    [('yolov11_small_trt_end2end', 64), ('yolo26_small_trt', 16), ('plate_detector', 8)],
)
def test_the_detector_configs_match_the_exporter(model: str, max_batch: int) -> None:
    """Both head kinds are served as the same fused tensor, so one renderer writes both."""
    from src.domain.fused_detector_config import render_fused_config

    rendered = signature(render_fused_config(model, max_batch, 'output0', [300, 6]))
    assert committed(model) == rendered


def test_the_pose_config_is_the_fused_detector_config_with_rows_of_17_key_points() -> None:
    """Rows of ``[x1, y1, x2, y2, score, class]`` and ``x, y, visibility`` of each of ``kpt_shape[0]`` = 17
    key points: 6 + 3 * 17 = 57 values; the committed file is the renderer's output for them."""
    from src.domain.fused_detector_config import render_fused_config

    rendered = signature(render_fused_config('yolo26_small_pose', 8, 'output0', [300, 6 + 3 * 17]))
    assert committed('yolo26_small_pose') == rendered
    assert (ROOT / 'models/yolo26_small_pose/labels.txt').read_text() == 'person\n'


def test_pe_crop_config_plans_the_measured_768_mib() -> None:
    assert 'string_value: "768"' in (ROOT / 'models/pe_crop_encoder/config.pbtxt').read_text()
    assert 'string_value: "1536"' in (ROOT / 'models/pe_image_encoder/config.pbtxt').read_text()


@pytest.mark.parametrize(
    'model',
    [
        'pe_image_encoder',
        'pe_crop_encoder',
        'pe_text_encoder',
        'mobileclip2_s2_image_encoder',
        'mobileclip2_s2_text_encoder',
    ],
)
def test_the_encoder_configs_are_committed_files(model: str) -> None:
    """No script writes them any more: the committed file is the model's config."""
    assert committed(model)['tensors']


def test_the_mobileclip_image_encoder_takes_uint8_like_every_model_the_engine_calls() -> None:
    text = (ROOT / 'models/mobileclip2_s2_image_encoder/config.pbtxt').read_text()
    assert text.count('TYPE_UINT8') == 1
    assert 'TYPE_FP32\n    dims: [ 3, 256, 256 ]' not in text


@pytest.mark.parametrize(
    ('model', 'size', 'width'),
    [
        ('pe_crop_encoder_168', 168, 1024),
        ('pe_crop_encoder_112', 112, 1024),
        ('pe_b16_crop_encoder', 224, 1024),
        ('pe_s16_crop_encoder', 224, 512),
        ('pe_t16_crop_encoder', 224, 512),
    ],
)
def test_a_pe_variant_crop_config_names_its_input_size_and_output_width(
    model: str, size: int, width: int
) -> None:
    """Plan 14 TK6a: the same uint8 letterboxed box as ``pe_crop_encoder`` at the size the model serves, and the
    output width of the tower (L14 and B16 project to 1024, S16 and T16 to 512)."""
    assert committed(model) == {
        'platform': 'tensorrt_plan',
        'max_batch': 32,
        'tensors': [
            ('input', 'images', 'TYPE_UINT8', (3, size, size)),
            ('output', 'image_embeddings', 'TYPE_FP32', (width,)),
        ],
    }
    assert 'GPU_MIB_PER_INSTANCE' in (ROOT / 'models' / model / 'config.pbtxt').read_text()


def test_the_b16_text_config_is_the_l14_text_contract_under_its_own_name() -> None:
    """B16 pairs with a text tower of L14's shape: the same tokens in, 1024 floats out."""
    assert committed('pe_b16_text_encoder') == committed('pe_text_encoder')
    assert (
        'name: "pe_b16_text_encoder"'
        in (ROOT / 'models/pe_b16_text_encoder/config.pbtxt').read_text()
    )


@pytest.mark.parametrize(
    ('model', 'max_batch', 'preferred'),
    [
        ('arcface_w600k_r50_uint8', 32, [8, 16, 32]),
        ('pe_text_encoder', 8, [1, 4, 8]),
        ('mobileclip2_s2_text_encoder', 8, [1, 4, 8]),
    ],
)
def test_the_committed_batch_caps_are_the_memory_sized_ones(
    model: str, max_batch: int, preferred: list[int]
) -> None:
    """The frame engine's arena is linear in the max batch: ArcFace takes 32 faces a call, and the text towers
    embed one query (or a handful of memory themes) a call, so the cap is 8 and the profile keeps it."""
    text = (ROOT / 'models' / model / 'config.pbtxt').read_text()
    cap = re.search(r'^max_batch_size:\s*(\d+)', text, re.MULTILINE)
    assert cap is not None
    assert int(cap.group(1)) == max_batch
    sizes = re.search(r'preferred_batch_size:\s*\[([^\]]*)\]', text)
    assert sizes is not None
    assert [int(s) for s in sizes.group(1).split(',')] == preferred
