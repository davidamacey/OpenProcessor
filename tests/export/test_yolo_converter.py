"""export/weights/yolo.py: Ultralytics detection checkpoints convert to verified FP32 safetensors.

The models are small synthetic ones (YOLO26 and YOLO11 ``n`` graphs at 64 px, two classes, random weights and
random batch-norm statistics so the fold is exercised), never the real weights. What is checked: the
architecture and tensors are read from the live modules, the NumPy forward built only from the written file
reproduces the source framework per layer and on the served rows (PyTorch for a ``.pt``, ONNX Runtime for an
Ultralytics ONNX export), the verifier fails closed on a planted wrong tensor, a wrong shape, a missing or an
extra tensor, an unknown module and an unreadable task, and the tie rules the NumPy post-processing follows
are the ones ONNX Runtime has (measured below, recorded in ``yolo_numpy``).
"""
# ruff: noqa: E402

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import jsonschema_rs
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper
from torch import nn
from ultralytics import YOLO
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

from weights import common, reference, yolo, yolo_numpy, yolo_onnx, yolo_spec

from scripts.native_parity import oracle_ort


SIZE = 64
SCHEMA = ROOT / 'contracts' / 'json' / 'model_manifest_v1.json'
URL = 'https://example.test/synthetic.pt'


def _synthetic(cfg: str, nc: int = 2, seed: int = 0) -> Any:
    """A tiny detection model with random weights, batch-norm statistics and class biases."""
    torch.manual_seed(seed)
    model: Any = DetectionModel(cfg, ch=3, nc=nc, verbose=False)
    gen = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        if 'dfl' in name:  # the integral weights are the fixed ramp 0..reg_max-1
            continue
        noise = torch.randn(p.shape, generator=gen)
        if p.ndim > 1:  # He scaling keeps the signal alive through the depth
            p.data = noise * (2.0 / p[0].numel()) ** 0.5
        else:  # batch-norm scales near one, shifts and conv biases small
            p.data = noise * 0.1 + (1.0 if name.endswith('bn.weight') else 0.0)
    for name, b in model.named_buffers():
        if name.endswith('running_mean'):
            b.data = torch.randn(b.shape, generator=gen) * 0.1
        elif name.endswith('running_var'):
            b.data = torch.rand(b.shape, generator=gen) + 0.5
    model.task = 'detect'
    return model.train(False)


def _save(model: nn.Module, path: Path) -> Path:
    torch.save({'model': model, 'train_args': {'imgsz': SIZE}}, path)
    return path


def _images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(
        5
    )  # blocky patches: a flat noise image gives every anchor the same answer
    blocks = {i: rng.random((1, 3, 8, 8), dtype=np.float32) ** i for i in (1, 2)}
    return {
        f'img{i}': np.kron(b, np.ones((1, 1, SIZE // 8, SIZE // 8), np.float32))
        for i, b in blocks.items()
    }


@pytest.fixture(scope='module')
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp('yolo')


@pytest.fixture(scope='module', params=['yolo26n', 'yolo11n'])
def pt_path(request: pytest.FixtureRequest, work: Path) -> Path:
    return _save(_synthetic(f'{request.param}.yaml'), work / f'{request.param}.pt')


def _convert_and_verify(src: yolo.Loaded, folder: Path) -> common.ModelManifest:
    yolo.convert(src, folder, 'tiny', 1)
    return yolo.verify(folder, src, 'tiny', 1, _images())


# ------------------------------------------------------------------------------------- the .pt route


def test_pt_converts_and_verifies(pt_path: Path, tmp_path: Path) -> None:
    src = yolo.load_pt(pt_path, URL)
    done = _convert_and_verify(src, tmp_path)
    assert done.verification.passed
    assert done.task == 'detect'
    assert done.architecture == pt_path.stem[:-1]
    assert done.scale == 'n'
    assert done.class_names == ['0', '1']
    assert done.spec['layers'][-1]['attrs']['end2end'] is (done.architecture == 'yolo26')
    assert done.spec['postprocess']['kind'] == ('topk' if done.architecture == 'yolo26' else 'nms')
    assert set(done.tensors) == set(yolo_numpy.expected_shapes(done.spec))
    assert common.require_loadable(tmp_path) == done


def test_manifest_with_spec_and_task_matches_the_schema(pt_path: Path, tmp_path: Path) -> None:
    _convert_and_verify(yolo.load_pt(pt_path, URL), tmp_path)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8'))).validate(
        json.loads(text)
    )
    assert json.loads(
        common.ModelManifest.model_validate_json(text).model_dump_json()
    ) == json.loads(text)


def test_numpy_forward_reproduces_the_source_per_layer(pt_path: Path, tmp_path: Path) -> None:
    src = yolo.load_pt(pt_path, URL)
    yolo.convert(src, tmp_path, 'tiny', 1)
    modules, outputs = yolo.numeric_checks(tmp_path, src, _images())
    assert (
        len(modules) == len(src.spec['layers']) - 1 + 2
    )  # every layer before the head, raw boxes, scores
    assert max([*modules.values(), *outputs.values()]) < reference.RTOL
    served = yolo_numpy.YoloNumpy(src.spec, yolo._file_tensors(tmp_path)).run(_images()['img1'])
    assert (served['output'][0, :, 4] > 0).sum() >= 3  # the served rows are not an empty comparison


@pytest.mark.parametrize('name', ['model.0.conv.weight', 'model.22.cv1.conv.bias'])
def test_planted_wrong_tensor_fails_the_numeric_check(
    pt_path: Path, tmp_path: Path, name: str
) -> None:
    src = yolo.load_pt(pt_path, URL)
    if name not in src.tensors:
        pytest.skip(f'{name} is not in this architecture')
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)
    assert not common.load_manifest(tmp_path).verification.passed


def test_planted_wrong_shape_fails_the_structure_check(pt_path: Path, tmp_path: Path) -> None:
    src = yolo.load_pt(pt_path, URL)
    name = 'model.0.conv.weight'
    bad = {**src.tensors, name: src.tensors[name][:, :, :1, :1].copy()}
    with pytest.raises(common.VerificationError, match=f'tensor {name}: shape'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


def test_missing_and_extra_tensors_fail_the_structure_check(pt_path: Path, tmp_path: Path) -> None:
    src = yolo.load_pt(pt_path, URL)
    first = next(iter(src.tensors))
    fewer = {k: v for k, v in src.tensors.items() if k != first}
    with pytest.raises(common.VerificationError, match=f'tensor {first}: missing from the file'):
        _convert_and_verify(dataclasses.replace(src, tensors=fewer), tmp_path / 'a')
    more = {**src.tensors, 'model.99.conv.weight': np.zeros(1, np.float32)}
    with pytest.raises(common.VerificationError, match=r'model\.99\.conv\.weight: not expected'):
        _convert_and_verify(dataclasses.replace(src, tensors=more), tmp_path / 'b')


def test_class_names_must_match_the_head(pt_path: Path, tmp_path: Path) -> None:
    src = yolo.load_pt(pt_path, URL)
    with pytest.raises(Exception, match='num_classes'):
        yolo.convert(dataclasses.replace(src, class_names=['only']), tmp_path, 'tiny', 1)


def test_unknown_module_is_refused_naming_it(tmp_path: Path) -> None:
    model = _synthetic('yolo26n.yaml')
    model.model[11] = nn.GELU()  # an op the engine has no kernel for
    model.model[11].i, model.model[11].f = 11, -1
    with pytest.raises(common.ConversionError, match=r'model\.11: module class torch.*GELU'):
        yolo.load_pt(_save(model, tmp_path / 'gelu.pt'), URL)


def test_restricted_load_refuses_a_foreign_pickle(tmp_path: Path) -> None:
    class Evil:
        def __reduce__(self) -> tuple[Any, ...]:
            return (print, ('owned',))

    path = tmp_path / 'evil.pt'
    torch.save({'model': Evil()}, path)
    with pytest.raises(
        Exception, match=r'outside the supported|Unsupported|not allowed|Weights only'
    ):
        yolo.load_pt(path, URL)


# --------------------------------------------------------------------------------------- the tasks


def _task_models() -> dict[str, tuple[Any, dict[str, Any]]]:
    kw: dict[str, Any] = {'ch': 3, 'verbose': False}
    return {
        'detect': (DetectionModel('yolo26n.yaml', nc=3, **kw), {}),
        'segment': (SegmentationModel('yolo26n-seg.yaml', nc=3, **kw), {'nm': 32, 'npr': 64}),
        'pose': (
            PoseModel('yolo26n-pose.yaml', nc=1, data_kpt_shape=(17, 3), **kw),
            {'kpt_shape': [17, 3]},
        ),
        'obb': (OBBModel('yolo26n-obb.yaml', nc=3, **kw), {'ne': 1}),
        'classify': (ClassificationModel('yolo26n-cls.yaml', nc=5, ch=3, verbose=False), {'nc': 5}),
    }


@pytest.mark.parametrize('task', ['detect', 'segment', 'pose', 'obb', 'classify'])
def test_task_is_read_from_the_head_class(task: str) -> None:
    model, attrs = _task_models()[task]
    info = yolo_spec.read_task(model)
    assert info.task == task
    for key, value in attrs.items():
        assert info.attrs[key] == value, key


@pytest.mark.parametrize('task', ['segment', 'pose', 'obb', 'classify'])
def test_a_task_other_than_detect_is_read_then_refused_by_the_converter(
    task: str, tmp_path: Path
) -> None:
    model, _ = _task_models()[task]
    with pytest.raises(common.ConversionError, match=f'task {task} .* only detect'):
        yolo.load_pt(_save(model.train(False), tmp_path / f'{task}.pt'), URL)


def test_a_task_that_disagrees_with_the_head_is_refused() -> None:
    model, _ = _task_models()['segment']
    model.task = 'detect'
    with pytest.raises(
        common.ConversionError, match=r"model\.task is 'detect' but the head class says"
    ):
        yolo_spec.read_task(model)


def test_an_unreadable_head_is_refused() -> None:
    class Odd(yolo_spec.Detect):  # a Detect subclass the table does not name
        pass

    model = _synthetic('yolo26n.yaml')
    odd = Odd(nc=2, ch=(64, 128, 256), reg_max=1)
    odd.i, odd.f = model.model[-1].i, model.model[-1].f
    model.model[-1] = odd
    with pytest.raises(common.ConversionError, match='no task the converter can read'):
        yolo_spec.read_task(model)


def test_the_task_is_part_of_the_structure_check(pt_path: Path, tmp_path: Path) -> None:
    src = yolo.load_pt(pt_path, URL)
    yolo.convert(src, tmp_path, 'tiny', 1)
    wrong = dataclasses.replace(yolo.model_spec(src, 'tiny', 1), task='pose')
    assert any(p.startswith('task:') for p in common.structure_problems(tmp_path, wrong))


# --------------------------------------------------------------------------------------- ONNX route


def _export_onnx(pt: Path, nms: bool) -> Path:
    kw: dict[str, Any] = {
        'format': 'onnx',
        'imgsz': SIZE,
        'dynamic': True,
        'simplify': False,
        'device': 'cpu',
        'batch': 1,
    }
    kw.update(
        {'nms': True, 'agnostic_nms': True, 'iou': 0.7, 'conf': 0.25, 'max_det': 300}
        if nms
        else {'nms': False}
    )
    return Path(YOLO(str(pt)).export(**kw))


@pytest.fixture(
    scope='module', params=[('yolo26n', False), ('yolo11n', True)], ids=['one2one', 'nms']
)
def onnx_path(request: pytest.FixtureRequest, work: Path) -> tuple[Path, Path]:
    stem, nms = request.param
    pt = _save(_synthetic(f'{stem}.yaml'), work / f'{stem}_x.pt')
    return pt, _export_onnx(pt, nms)


def test_onnx_export_converts_and_verifies_against_onnx_runtime(
    onnx_path: tuple[Path, Path], tmp_path: Path
) -> None:
    pt, onnx_file = onnx_path
    from_onnx = yolo.load_onnx(onnx_file, URL)
    done = _convert_and_verify(from_onnx, tmp_path / 'onnx')
    assert done.verification.passed
    assert done.verification.modules.keys() >= {'model.0', 'model.22'}
    # the same weights as the checkpoint they were exported from (BN folded by Ultralytics and by us)
    from_pt = yolo.load_pt(pt, URL)
    for name, array in from_pt.tensors.items():
        np.testing.assert_allclose(from_onnx.tensors[name], array, rtol=1e-5, atol=1e-6)
    assert from_onnx.spec == from_pt.spec


def test_nms_export_has_no_top_k_before_nms(work: Path) -> None:
    """Ultralytics 8.4.220's ONNX detect export filters by confidence only (the 5 x max_det top-k is the
    TensorFlow and OBB-ONNX path of ``NMSModel``); the NumPy post-processing has none either."""
    ops = {n.op_type for n in onnx.load(str(_export_onnx(work / 'yolo11n_x.pt', True))).graph.node}
    assert 'NonMaxSuppression' in ops
    assert 'TopK' not in ops


def test_onnx_with_another_task_or_no_task_is_refused(
    onnx_path: tuple[Path, Path], tmp_path: Path
) -> None:
    model = onnx.load(str(onnx_path[1]))
    for entry in model.metadata_props:
        if entry.key == 'task':
            entry.value = 'segment'
    seg = tmp_path / 'seg.onnx'
    onnx.save(model, str(seg))
    with pytest.raises(common.ConversionError, match="task is 'segment'"):
        yolo.load_onnx(seg, URL)
    kept = [e for e in model.metadata_props if e.key != 'task']
    del model.metadata_props[:]
    model.metadata_props.extend(kept)
    none = tmp_path / 'none.onnx'
    onnx.save(model, str(none))
    with pytest.raises(common.ConversionError, match='task is None'):
        yolo.load_onnx(none, URL)


def test_onnx_that_matches_no_architecture_is_refused(
    onnx_path: tuple[Path, Path], tmp_path: Path
) -> None:
    model = onnx.load(str(onnx_path[1]))
    model.graph.initializer.append(
        helper.make_tensor('model.0.conv.extra', TensorProto.FLOAT, [1], [0.0])
    )
    path = tmp_path / 'extra.onnx'
    onnx.save(model, str(path))
    with pytest.raises(common.ConversionError, match='no supported architecture'):
        yolo.load_onnx(path, URL)


def test_oracle_ort_family_yolo_writes_module_cut_points(
    onnx_path: tuple[Path, Path], tmp_path: Path
) -> None:
    onnx_file = onnx_path[1]
    x = _images()['img1']
    inputs = tmp_path / 'in.npz'
    oracle_ort_common = oracle_ort.save_npz
    oracle_ort_common(inputs, {'images': x})
    out = tmp_path / 'golden.npz'
    assert (
        oracle_ort.main(
            [
                '--model',
                str(onnx_file),
                '--inputs',
                str(inputs),
                '--family',
                'yolo',
                '--out',
                str(out),
            ]
        )
        == 0
    )
    golden = oracle_ort.load_npz(out)
    src = yolo.load_onnx(onnx_file, URL)
    layers = len(src.spec['layers']) - 1
    assert {f'model.{i}' for i in range(layers)} <= golden.keys()
    assert 'output0' in golden
    yolo.convert(src, tmp_path / 'm', 'tiny', 1)
    mine = yolo_numpy.YoloNumpy(src.spec, yolo._file_tensors(tmp_path / 'm')).run(x)
    for i in range(layers):
        assert reference.relative_error(golden[f'model.{i}'], mine[f'model.{i}']) < reference.RTOL
    record = json.loads((tmp_path / 'golden.npz.run.json').read_text(encoding='utf-8'))
    assert record['family'] == 'yolo'
    assert record['graph_optimization_level'] == 'ORT_DISABLE_ALL'


def test_oracle_ort_needs_an_input_map_without_a_family(tmp_path: Path) -> None:
    inputs = tmp_path / 'in.npz'
    oracle_ort.save_npz(inputs, {'images': _images()['img1']})
    code = oracle_ort.main(
        [
            '--model',
            str(tmp_path / 'm.onnx'),
            '--inputs',
            str(inputs),
            '--out',
            str(tmp_path / 'o.npz'),
        ]
    )
    assert code == 2


def test_cut_points_refuse_a_graph_that_is_not_an_ultralytics_export(tmp_path: Path) -> None:
    node = helper.make_node('Identity', ['x'], ['y'], name='/other/Identity')
    graph = helper.make_graph(
        [node],
        'g',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])],
    )
    with pytest.raises(common.ConversionError, match=r'no /model\.<i>/ nodes'):
        yolo_onnx.layers_before_head(helper.make_model(graph))


# ------------------------------------------------------------------------- tie order and operators


def _topk_model() -> bytes:
    graph = helper.make_graph(
        [helper.make_node('TopK', ['x', 'k'], ['v', 'i'], axis=-1, largest=1, sorted=1)],
        'g',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, None])],
        [
            helper.make_tensor_value_info('v', TensorProto.FLOAT, None),
            helper.make_tensor_value_info('i', TensorProto.INT64, None),
        ],
        [helper.make_tensor('k', TensorProto.INT64, [1], [3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)])
    model.ir_version = 9
    return model.SerializeToString()


def _nms_model() -> bytes:
    graph = helper.make_graph(
        [helper.make_node('NonMaxSuppression', ['b', 's', 'mo', 'iou', 'st'], ['sel'])],
        'g',
        [
            helper.make_tensor_value_info('b', TensorProto.FLOAT, [1, 4, 4]),
            helper.make_tensor_value_info('s', TensorProto.FLOAT, [1, 1, 4]),
        ],
        [helper.make_tensor_value_info('sel', TensorProto.INT64, [None, 3])],
        [
            helper.make_tensor('mo', TensorProto.INT64, [1], [10]),
            helper.make_tensor('iou', TensorProto.FLOAT, [1], [0.5]),
            helper.make_tensor('st', TensorProto.FLOAT, [1], [0.0]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)])
    model.ir_version = 9
    return model.SerializeToString()


def _session(payload: bytes) -> ort.InferenceSession:
    return ort.InferenceSession(payload, providers=['CPUExecutionProvider'])


@pytest.mark.parametrize(
    'values',
    [[1, 3, 3, 2, 3, 3, 0, 3], [0.0] * 8, [2, 2, 1, 1, 1, 0, 2, 2]],
    ids=['ties-in-the-middle', 'all-equal', 'two-groups'],
)
def test_top_k_ties_keep_the_lower_index_as_onnx_runtime_does(values: list[float]) -> None:
    """Measured on onnxruntime 1.30 (CPU): equal values leave TopK in index order. ``torch.topk`` does not
    promise that (it returned 4, 7, 5 for the first array), so the reference is ORT's order."""
    x = np.array([values], dtype=np.float32)
    ort_index = _session(_topk_model()).run(None, {'x': x})[1][0]
    _, mine = yolo_numpy._topk_lower_index(x[0], 3)
    assert list(mine) == list(ort_index)


def test_nms_ties_keep_the_lower_index_as_onnx_runtime_does() -> None:
    """Measured on onnxruntime 1.30 (CPU): of equal-score overlapping boxes the first one survives, in either
    input order; the NumPy suppression sorts stably, so it keeps the same one."""
    boxes = np.array(
        [[[0, 0, 10, 10], [0, 0, 10, 10.5], [0, 0, 10, 9.5], [50, 50, 60, 60]]], np.float32
    )
    scores = np.full((1, 1, 4), 0.5, np.float32)
    kept = _session(_nms_model()).run(None, {'b': boxes, 's': scores})[0][:, 2].tolist()
    post = {'max_det': 10, 'conf': 0.25, 'iou': 0.5}
    rows = yolo_numpy.nms_rows(boxes, scores.transpose(0, 2, 1), post, 64)[0]
    mine = [
        i
        for i in range(4)
        if ((np.abs(rows[:, :4] - boxes[0, i]).max(axis=1) < 1e-4) & (rows[:, 4] > 0)).any()
    ]
    assert kept == [0, 3] == mine


@pytest.mark.parametrize(
    ('groups', 'kernel', 'stride', 'pad'),
    [(1, 3, 2, 1), (1, 1, 1, 0), (4, 3, 1, 1), (8, 3, 2, 1), (2, 3, 1, 1)],
)
def test_numpy_convolution_matches_torch(groups: int, kernel: int, stride: int, pad: int) -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 8, 17, 13), dtype=np.float32)
    w = rng.standard_normal((8, 8 // groups, kernel, kernel), dtype=np.float32)
    b = rng.standard_normal(8, dtype=np.float32)
    want = torch.nn.functional.conv2d(
        torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b), stride, pad, 1, groups
    )
    got = yolo_numpy.conv2d(x, w, b, (stride, stride), (pad, pad), groups)
    assert reference.relative_error(want.numpy(), got) < 1e-5


def test_numpy_max_pool_and_top_k_rows() -> None:
    x = np.random.default_rng(2).standard_normal((1, 3, 9, 9), dtype=np.float32)
    want = torch.nn.functional.max_pool2d(torch.from_numpy(x), 5, 1, 2).numpy()
    np.testing.assert_array_equal(yolo_numpy.max_pool(x, 5), want)
    boxes = np.arange(24, dtype=np.float32).reshape(1, 6, 4)
    scores = np.array(
        [[[0.1, 0.9], [0.8, 0.2], [0.3, 0.3], [0.05, 0.6], [0.0, 0.0], [0.7, 0.7]]], np.float32
    )
    rows = yolo_numpy.topk_rows(boxes, scores, 4)[0]
    # anchors by best class: 0 (0.9), 1 (0.8), 5 (0.7), 3 (0.6); then pairs among them by score
    assert rows[:, 4].tolist() == pytest.approx([0.9, 0.8, 0.7, 0.7], rel=1e-6)
    assert rows[:, 5].tolist() == [1, 0, 0, 1]
