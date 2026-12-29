"""export/weights/yolo.py: the precision a torch source is checked in.

A ``.pt`` is compared in float64 on both sides, so the 1e-4 limit measures the written file and not the float32
rounding of the two forwards. Checked here on the tiny synthetic models of every task: the NumPy forward keeps
the type of its arrays, the source model is float32 again afterwards, a model that rounding alone would refuse
verifies, and a weight off by one thousandth is still refused.
"""
# ruff: noqa: E402

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from ultralytics.nn.tasks import (
    ClassificationModel,
    DetectionModel,
    OBBModel,
    PoseModel,
    SegmentationModel,
)


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from weights import common, reference, yolo, yolo_numpy
from yolo_tiny import images, save, synthetic


URL = 'https://example.test/synthetic.pt'
_CASES: dict[str, tuple[type, str, dict[str, Any]]] = {
    'yolo26n': (DetectionModel, 'detect', {}),
    'yolo11n': (DetectionModel, 'detect', {}),
    'yolo26n-obb': (OBBModel, 'obb', {}),
    'yolo11n-obb': (OBBModel, 'obb', {}),
    'yolo26n-cls': (ClassificationModel, 'classify', {}),
    'yolo11n-cls': (ClassificationModel, 'classify', {}),
    'yolo26n-seg': (SegmentationModel, 'segment', {}),
    'yolo11n-seg': (SegmentationModel, 'segment', {}),
    'yolo26n-pose': (PoseModel, 'pose', {'data_kpt_shape': (5, 3)}),
    'yolo11n-pose': (PoseModel, 'pose', {'data_kpt_shape': (4, 2)}),
}


@pytest.fixture(scope='module')
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp('yolo-precision')


@pytest.fixture(scope='module', params=list(_CASES))
def checkpoint(request: pytest.FixtureRequest, work: Path) -> Path:
    kind, task, kw = _CASES[request.param]
    model = synthetic(f'{request.param}.yaml', kind=kind, task=task, **kw)
    return save(model, work / f'{request.param}.pt')


def _converted(pt: Path, folder: Path) -> yolo.Loaded:
    src = yolo.load_pt(pt, URL)
    yolo.convert(src, folder, 'tiny', 1)
    return src


def _float_types(model: Any) -> set[torch.dtype]:
    """The floating types of a torch model, the head's plain tensor attributes included."""
    head = model.model[-1]
    plain = [getattr(head, n) for n in ('stride', 'anchors', 'strides') if hasattr(head, n)]
    tensors = [*model.parameters(), *model.buffers(), *plain]
    return {t.dtype for t in tensors if t.is_floating_point() and t.numel()}


def test_the_numpy_forward_keeps_the_type_of_its_arrays(checkpoint: Path, tmp_path: Path) -> None:
    src = _converted(checkpoint, tmp_path)
    for dtype in (np.float32, np.float64):
        tensors = {k: v.astype(dtype) for k, v in yolo._file_tensors(tmp_path).items()}
        record = yolo_numpy.YoloNumpy(src.spec, tensors).run(images()['img1'].astype(dtype))
        assert {k: v.dtype for k, v in record.items() if v.dtype != dtype} == {}


@pytest.mark.parametrize('checkpoint', ['yolo26n-obb', 'yolo11n-obb'], indirect=True)
def test_a_torch_source_is_compared_in_float64_and_left_in_float32(
    checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _converted(checkpoint, tmp_path)
    source: set[np.dtype[Any]] = set()
    compared: set[np.dtype[Any]] = set()
    real_reference, real_compare = yolo._torch_reference, reference.compare_modules

    def seen_reference(model: Any, spec: dict[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
        got = real_reference(model, spec, x)
        source.update([x.dtype, *(v.dtype for v in got.values())])  # the served rows too
        return got

    def seen_compare(expected: Any, actual: Any, **kw: Any) -> dict[str, float]:
        compared.update(v.dtype for v in (*expected.values(), *actual.values()))
        return real_compare(expected, actual, **kw)

    monkeypatch.setattr(yolo, '_torch_reference', seen_reference)
    monkeypatch.setattr(reference, 'compare_modules', seen_compare)
    assert yolo.verify(tmp_path, src, 'tiny', 1, images()).verification.passed
    assert source == compared == {np.dtype(np.float64)}
    assert _float_types(src.model) == {torch.float32}


@pytest.mark.parametrize('checkpoint', ['yolo26n', 'yolo11n'], indirect=True)
def test_the_model_is_float32_again_when_the_comparison_raises(
    checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _converted(checkpoint, tmp_path)
    during: set[torch.dtype] = set()

    def broken(model: Any, *_args: Any) -> dict[str, np.ndarray]:
        during.update(_float_types(model))
        raise RuntimeError('the source forward failed')

    monkeypatch.setattr(yolo, '_torch_reference', broken)
    with pytest.raises(RuntimeError, match='the source forward failed'):
        yolo.numeric_checks(tmp_path, src, images())
    assert during == {torch.float64}
    assert _float_types(src.model) == {torch.float32}


def _cancelling_classifier() -> Any:
    """A classifier whose logits lose digits in float32: two identical pooled features with large opposite
    linear weights, which cancel exactly and leave the rounding of the large terms behind."""
    model = synthetic('yolo26n-cls.yaml', nc=5, kind=ClassificationModel, task='classify')
    head = model.model[-1]
    norm = head.conv.bn
    for t in (head.conv.conv.weight, norm.weight, norm.bias, norm.running_mean, norm.running_var):
        t.data[-1] = t.data[0]
    head.linear.weight.data[:, 0] = 1e4
    head.linear.weight.data[:, -1] = -1e4
    return model


def test_a_model_that_float32_rounding_alone_would_refuse_verifies(
    work: Path, tmp_path: Path
) -> None:
    src = _converted(save(_cancelling_classifier(), work / 'cancel.pt'), tmp_path)
    assert yolo.verify(tmp_path, src, 'tiny', 1, images()).verification.passed
    # the premise: the source's own float32 logits are further than the limit from its float64 ones
    x = images()['img1']
    narrow = yolo._torch_reference(src.model, src.spec, x)['head.logits']
    with yolo._in_float64(src.model):
        wide = yolo._torch_reference(src.model, src.spec, x.astype(np.float64))['head.logits']
    assert reference.relative_error(wide, narrow) > reference.RTOL


def test_a_fault_of_one_thousandth_in_a_weight_is_refused(checkpoint: Path, tmp_path: Path) -> None:
    """Ten times the limit: the float64 comparison still refuses a wrong file."""
    src = yolo.load_pt(checkpoint, URL)
    name = 'model.0.conv.weight'
    planted = dataclasses.replace(
        src, tensors={**src.tensors, name: src.tensors[name] * np.float32(1.001)}
    )
    yolo.convert(planted, tmp_path, 'tiny', 1)
    with pytest.raises(common.VerificationError, match='above rtol'):
        yolo.verify(tmp_path, planted, 'tiny', 1, images())
