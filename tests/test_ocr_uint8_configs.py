"""The shipped ``config.pbtxt`` of the frame engine's two OCR models name the tensors the ``ocr`` branch
reads and carry the batch the wire accepts (``engine/crates/frame_engine/src/branches/ocr/mod.rs``)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

DET_MODEL = 'paddleocr_det_trt_uint8'
REC_MODEL = 'paddleocr_rec_trt_uint8'


def _branch_constant(name: str) -> str | int:
    """A ``pub const`` of the engine's ocr branch: its string or integer value."""
    text = (ROOT / 'engine/crates/frame_engine/src/branches/ocr/mod.rs').read_text()
    found = re.search(rf'pub const {name}: (?:&str|i64) = ("?)([\w]+)\1;', text)
    assert found, name
    return found.group(2) if found.group(1) else int(found.group(2))


def _shipped(model: str) -> str:
    return (ROOT / 'models' / model / 'config.pbtxt').read_text()


@pytest.mark.parametrize(
    ('model', 'tensors'),
    [
        (
            DET_MODEL,
            [str(_branch_constant('DET_INPUT')), str(_branch_constant('DET_OUTPUT'))],
        ),
        (
            REC_MODEL,
            [str(_branch_constant(n)) for n in ('REC_INPUT', 'REC_INDICES', 'REC_SCORES')],
        ),
    ],
)
def test_the_configs_name_the_tensors_the_branch_reads(model: str, tensors: list[str]) -> None:
    text = _shipped(model)
    assert f'name: "{model}"' in text
    assert all(f'name: "{t}"' in text for t in tensors)
    assert 'data_type: TYPE_UINT8' in text  # the engine sends uint8 pixels


def _shipped_max_batch(model: str) -> int:
    found = re.search(r'^max_batch_size: (\d+)$', _shipped(model), re.MULTILINE)
    assert found, model
    return int(found.group(1))


def test_the_wire_limit_is_the_recogniser_profile_batch() -> None:
    """A plan the wire accepts must be a call the recogniser's optimisation profile accepts."""
    from src.domain import frame_engine_wire as wire

    assert _shipped_max_batch(REC_MODEL) == wire.OCR_MAX_BATCH
