"""The restricted load of an uploaded checkpoint accepts every detection family and refuses the original YOLOv5.

Untrained checkpoints built from the packaged YAMLs carry the same head modules as the official
weights, so these tests run offline; the ``families`` test uses the real downloads. What the
conversion then does with the head is tested in ``tests/export/test_yolo_converter.py``.
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import TYPE_CHECKING

import pytest
import torch

from src.services.models.model_export import validate_pytorch_model


if TYPE_CHECKING:
    from pathlib import Path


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


class DetectionModel(torch.nn.Module):
    """Stands in for the original yolov5 repo's class; pickled under its module name."""

    __module__ = 'models.yolo'


def _original_yolov5_checkpoint(path: Path) -> None:
    """A checkpoint that pickles a ``models.yolo`` class, as the original yolov5 repo writes."""
    pkg, mod = ModuleType('models'), ModuleType('models.yolo')
    mod.DetectionModel = DetectionModel  # type: ignore[attr-defined]
    pkg.yolo = mod  # type: ignore[attr-defined]
    sys.modules.update({'models': pkg, 'models.yolo': mod})
    try:
        torch.save({'model': DetectionModel(), 'pad': torch.zeros(2000)}, path)
    finally:
        del sys.modules['models'], sys.modules['models.yolo']


def test_original_yolov5_checkpoint_is_refused_with_the_yolov5u_message(tmp_path: Path) -> None:
    ckpt = tmp_path / 'yolov5n.pt'
    _original_yolov5_checkpoint(ckpt)

    ok, msg, info = validate_pytorch_model(ckpt)

    assert not ok
    assert info == {}
    assert 'YOLOv5u' in msg
    assert 'yolov5su.pt' in msg


@pytest.mark.families
def test_official_original_yolov5_weights_are_refused(op_weights) -> None:
    ok, msg, _ = validate_pytorch_model(op_weights('yolov5n.pt'))

    assert not ok
    assert 'YOLOv5u' in msg
