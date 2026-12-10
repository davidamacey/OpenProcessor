"""The restricted load of an uploaded checkpoint accepts every detection family, the original YOLOv5 included.

Untrained checkpoints built from the packaged YAMLs carry the same head modules as the official
weights, so these tests run offline; the ``families`` test uses the real downloads. What the
conversion then does with the head is tested in ``tests/export/test_yolo_converter.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from src.services.models.model_export import validate_pytorch_model


@pytest.mark.parametrize(
    'yaml_name',
    ['yolo26n.yaml', 'yolov10n.yaml', 'yolo11n.yaml', 'yolov5nu.yaml'],
)
def test_a_detection_checkpoint_of_every_family_loads_restricted(
    tmp_path: Path, yaml_name: str
) -> None:
    from ultralytics import YOLO

    ckpt = tmp_path / 'm.pt'
    YOLO(yaml_name).save(str(ckpt))

    ok, msg, info = validate_pytorch_model(ckpt)

    assert ok, msg
    assert info['task'] == 'detect'
    assert info['num_classes'] == 80
    assert 'end2end' not in info
    assert 'ultralytics_version' in info


ROOT = Path(__file__).resolve().parents[1]
for _dir in (ROOT / 'export', ROOT / 'tests' / 'export'):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))


def test_an_original_yolov5_checkpoint_is_read_by_the_converters_restricted_loader(
    tmp_path: Path,
) -> None:
    """The original repository's pickle is read with ``weights_only`` and a list of safe classes: nothing of
    that repository runs, and the checkpoint is a valid detector with its class names."""
    from yolov5_tiny import save, synthetic

    _, ckpt = synthetic()
    path = save(ckpt, tmp_path / 'yolov5n.pt')

    ok, msg, info = validate_pytorch_model(path)

    assert ok, msg
    assert info['task'] == 'detect'
    assert info['num_classes'] == 3
    assert info['class_names'] == ['class_0', 'class_1', 'class_2']


class Mystery(torch.nn.Module):
    """A module of a fork of the original yolov5 repo that this engine has no kernel for."""

    __module__ = 'models.common'


def test_an_original_yolov5_checkpoint_with_a_class_outside_the_list_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    pkg, mod = ModuleType('models'), ModuleType('models.common')
    mod.Mystery = Mystery  # type: ignore[attr-defined]
    pkg.common = mod  # type: ignore[attr-defined]
    sys.modules.update({'models': pkg, 'models.common': mod})
    ckpt = tmp_path / 'fork.pt'
    try:
        torch.save({'model': Mystery(), 'pad': torch.zeros(2000)}, ckpt)
    finally:
        del sys.modules['models'], sys.modules['models.common']

    ok, msg, info = validate_pytorch_model(ckpt)

    assert not ok
    assert info == {}
    assert 'Mystery' in msg


@pytest.mark.families
def test_official_original_yolov5_weights_are_accepted(op_weights) -> None:
    ok, msg, info = validate_pytorch_model(op_weights('yolov5n.pt'))

    assert ok, msg
    assert info['num_classes'] == 80
