"""export/weights/yolov5_pt.py: original YOLOv5 checkpoints convert to verified FP32 safetensors.

The checkpoints are tiny synthetic ones in the pickle layout of the repository (``models.yolo.Model`` ...),
written without its code (``yolov5_tiny``). What is checked: the restricted load reads them and refuses a global
outside its list (naming it), the converter's NumPy forward built only from the written file reproduces the source
model per layer, on the decoded boxes and scores and on the served rows, ``Focus`` and ``SPP`` (the v5.0 layers)
are written as their exact equivalents, and the verifier fails closed on a planted wrong tensor and wrong anchors.
"""
# ruff: noqa: E402

from __future__ import annotations

import dataclasses
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from weights import common, reference, yolo, yolo_numpy, yolov5_pt
from yolov5_tiny import ANCHORS_P6, SIZE, save, synthetic

from src.domain.model_families import is_original_yolov5


URL = 'https://example.test/yolov5.pt'


def _images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    blocks = {i: rng.random((1, 3, 8, 8), dtype=np.float32) ** i for i in (1, 2)}
    return {
        f'img{i}': np.kron(b, np.ones((1, 1, SIZE // 8, SIZE // 8), np.float32))
        for i, b in blocks.items()
    }


def _convert(path: Path, folder: Path) -> common.ModelManifest:
    src = yolo.load_pt(path, URL)
    yolo.convert(src, folder, 'tiny_v5', 1)
    return yolo.verify(folder, src, 'tiny_v5', 1, _images())


@pytest.fixture(scope='module', params=['plain', 'v5'])
def checkpoint(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    _, ckpt = synthetic(v5=request.param == 'v5')
    return save(ckpt, tmp_path_factory.mktemp(request.param) / 'yolov5n.pt')


def test_an_original_checkpoint_is_recognised_and_converts_and_verifies(
    checkpoint: Path, tmp_path: Path
) -> None:
    assert is_original_yolov5(checkpoint)
    done = _convert(checkpoint, tmp_path)
    v5 = checkpoint.parent.name.startswith('v5')
    # the v5.0 graph (Focus stem, SPP, repeats 3/9/9) is its own family: it is not the yaml of the later releases
    assert (done.architecture, done.scale, done.task) == (
        'yolov5-v5' if v5 else 'yolov5',
        'n',
        'detect',
    )
    assert done.verification.passed
    assert done.class_names == ['class_0', 'class_1', 'class_2']
    assert done.spec['layers'][-1]['type'] == 'DetectV5'
    assert done.spec['layers'][0]['attrs']['k'] == [6, 6]  # the stem, or Focus written as it
    assert done.spec['layers'][8 if v5 else 9]['type'] == 'SPPF'  # SPP is written as SPPF
    assert set(done.tensors) == set(yolo_numpy.expected_shapes(done.spec))
    assert common.require_loadable(tmp_path) == done


def test_the_numpy_forward_reproduces_the_source_and_finds_boxes(
    checkpoint: Path, tmp_path: Path
) -> None:
    src = yolo.load_pt(checkpoint, URL)
    yolo.convert(src, tmp_path, 'tiny_v5', 1)
    modules, outputs = yolo.numeric_checks(tmp_path, src, _images())
    assert 'head.boxes' in modules
    assert max([*modules.values(), *outputs.values()]) < reference.RTOL
    served = yolo_numpy.YoloNumpy(src.spec, yolo._file_tensors(tmp_path)).run(_images()['img1'])
    assert (served['output'][0, :, 4] > 0).sum() >= 3


def test_the_comparison_is_in_float64_and_leaves_the_model_in_float32(
    checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = yolo.load_pt(checkpoint, URL)
    yolo.convert(src, tmp_path, 'tiny_v5', 1)
    seen: set[np.dtype] = set()
    real = src.torch_reference
    assert real is not None

    def recorded(x: np.ndarray) -> dict[str, np.ndarray]:
        got = real(x)
        seen.update([x.dtype, *(v.dtype for v in got.values())])  # the served rows too
        return got

    checked = dataclasses.replace(src, torch_reference=recorded)
    assert yolo.verify(tmp_path, checked, 'tiny_v5', 1, _images()).verification.passed
    assert seen == {np.dtype(np.float64)}
    assert {p.dtype for p in (*src.model.parameters(), *src.model.buffers())} - {torch.int64} == {
        torch.float32
    }


def test_the_forward_keeps_the_type_of_its_arrays(checkpoint: Path, tmp_path: Path) -> None:
    src = yolo.load_pt(checkpoint, URL)
    yolo.convert(src, tmp_path, 'tiny_v5', 1)
    for dtype in (np.float32, np.float64):
        tensors = {k: v.astype(dtype) for k, v in yolo._file_tensors(tmp_path).items()}
        record = yolo_numpy.YoloNumpy(src.spec, tensors).run(_images()['img1'].astype(dtype))
        assert {k: v.dtype for k, v in record.items() if v.dtype != dtype} == {}


def test_a_fault_of_one_thousandth_in_a_weight_is_refused(checkpoint: Path, tmp_path: Path) -> None:
    src = yolo.load_pt(checkpoint, URL)
    name = 'model.0.conv.weight'
    planted = dataclasses.replace(
        src, tensors={**src.tensors, name: src.tensors[name] * np.float32(1.001)}
    )
    yolo.convert(planted, tmp_path, 'tiny_v5', 1)
    with pytest.raises(common.VerificationError, match='above rtol'):
        yolo.verify(tmp_path, planted, 'tiny_v5', 1, _images())


def test_the_anchors_are_stored_in_input_pixels(checkpoint: Path) -> None:
    src = yolo.load_pt(checkpoint, URL)
    anchors = src.tensors['model.24.anchors']
    assert anchors.shape == (3, 3, 2)
    # half-precision storage of the stride-unit anchors rounds 373 / 32; the pixel values stay within it
    np.testing.assert_allclose(anchors[0, 0], [10, 13], rtol=2e-3)
    np.testing.assert_allclose(anchors[2, 2], [373, 326], rtol=2e-3)


def test_a_p6_checkpoint_has_four_levels_and_anchors_of_each(tmp_path: Path) -> None:
    """``yolov5s6.pt`` of the repository: a fourth level at stride 64 (``models/hub/yolov5s6.yaml``)."""
    _, ckpt = synthetic(p6=True)
    path = save(ckpt, tmp_path / 'yolov5n6.pt')
    done = _convert(path, tmp_path / 'out')
    assert done.verification.passed
    assert done.architecture == 'yolov5-p6'
    head = done.spec['layers'][-1]
    assert head['type'] == 'DetectV5'
    assert head['attrs']['nl'] == 4
    assert head['attrs']['strides'] == [8, 16, 32, 64]
    assert len(head['from']) == 4
    anchors = yolo.load_pt(path, URL).tensors[f'model.{head["index"]}.anchors']
    assert anchors.shape == (4, 3, 2)
    np.testing.assert_allclose(anchors[3, 2], ANCHORS_P6[3][2], rtol=2e-3)
    assert set(done.tensors) == set(yolo_numpy.expected_shapes(done.spec))


@pytest.mark.parametrize(
    'name', ['model.24.m.1.weight', 'model.24.anchors', 'model.2.cv3.conv.bias']
)
def test_a_planted_wrong_tensor_fails_the_numeric_check(
    checkpoint: Path, tmp_path: Path, name: str
) -> None:
    src = yolo.load_pt(checkpoint, URL)
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.3)}
    planted = dataclasses.replace(src, tensors=bad)
    yolo.convert(planted, tmp_path, 'tiny_v5', 1)
    with pytest.raises(common.VerificationError, match='above rtol'):
        yolo.verify(tmp_path, planted, 'tiny_v5', 1, _images())


def test_a_global_outside_the_list_is_refused_naming_it(tmp_path: Path) -> None:
    model, ckpt = synthetic()
    ckpt['model'] = model
    ckpt['extra'] = pathlib_global()
    path = save(ckpt, tmp_path / 'fork.pt')
    with pytest.raises(common.ConversionError, match='PosixPath'):
        yolov5_pt.load_checkpoint(path)


@pytest.mark.parametrize(('p6', 'size'), [(False, 640), (True, 1280)])
def test_a_checkpoint_that_records_no_training_size_gets_the_size_of_its_family(
    p6: bool, size: int, tmp_path: Path
) -> None:
    """The released ``yolov5s.pt`` and ``yolov5s6.pt`` keep no ``opt``: the 640 px of the repository's ``detect.py``
    default, and 1280 px for a P6 model (the repository's README trains and tests the P6 models at 1280)."""
    _, ckpt = synthetic(p6=p6)
    del ckpt['opt']
    src = yolo.load_pt(save(ckpt, tmp_path / 'released.pt'), URL)
    assert src.imgsz == size
    assert src.spec['input']['size'] == [size, size]


def test_a_numpy_global_other_than_the_array_rebuild_is_refused(tmp_path: Path) -> None:
    """The restricted load admits what rebuilds a float64 array (the v5.0 trainer's ``best_fitness``) and no other
    NumPy global: a NumPy scalar pickles through ``numpy._core.multiarray.scalar``."""
    model, ckpt = synthetic()
    ckpt['model'] = model
    ckpt['extra'] = np.float32(1.0)
    path = save(ckpt, tmp_path / 'scalar.pt')
    with pytest.raises(common.ConversionError, match='scalar'):
        yolov5_pt.load_checkpoint(path)


def pathlib_global() -> object:
    return Path('/tmp/x')


def test_a_module_the_engine_has_no_kernel_for_is_refused(tmp_path: Path) -> None:
    model, ckpt = synthetic()
    model.model[3].conv = torch.nn.Conv2d(
        model.model[3].conv.in_channels, model.model[3].conv.out_channels, 3, 2, 1, dilation=1
    )
    model.model[3].act = torch.nn.Hardswish()  # the activation of YOLOv3-era models
    path = save(ckpt, tmp_path / 'hardswish.pt')
    with pytest.raises(common.ConversionError, match=r'Hardswish'):
        _convert(path, tmp_path / 'out')


def test_a_plain_pickle_is_never_loaded(tmp_path: Path) -> None:
    class Evil:
        def __reduce__(self) -> tuple:
            return (pickle.loads, (b'',))

    path = tmp_path / 'evil.pt'
    torch.save({'model': Evil()}, path)
    with pytest.raises(common.ConversionError):
        yolov5_pt.load_checkpoint(path)
