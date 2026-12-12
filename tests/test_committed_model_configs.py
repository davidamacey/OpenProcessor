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
    return {
        'platform': re.search(r'^platform:\s*"(\w+)"', text, re.MULTILINE).group(1),  # type: ignore[union-attr]
        'max_batch': int(re.search(r'^max_batch_size:\s*(\d+)', text, re.MULTILINE).group(1)),  # type: ignore[union-attr]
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
