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
from yolo_tiny import SIZE, export_onnx as _export_onnx, save as _save, synthetic as _synthetic

from scripts.native_parity import oracle_ort, oracle_yolo_task


SCHEMA = ROOT / 'contracts' / 'json' / 'model_manifest_v1.json'
URL = 'https://example.test/synthetic.pt'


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
    validator = jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8')))
    assert list(validator.iter_errors(json.loads(text))) == []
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


def test_nms_export_has_no_top_k_before_nms(tmp_path: Path) -> None:
    """Ultralytics 8.4.220's ONNX detect export filters by confidence only (the 5 x max_det top-k is the
    TensorFlow and OBB-ONNX path of ``NMSModel``); the NumPy post-processing has none either."""
    pt = _save(_synthetic('yolo11n.yaml'), tmp_path / 'yolo11n_x.pt')
    ops = {n.op_type for n in onnx.load(str(_export_onnx(pt, True))).graph.node}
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


def test_onnx_with_external_data_is_refused_before_any_tensor_is_read(
    onnx_path: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An initializer whose bytes live in another file would be read from the converter's working folder
    (``numpy_helper.to_array`` resolves the location against ``''``): the file is refused up front instead."""
    model = onnx.load(str(onnx_path[1]))
    path = tmp_path / 'external.onnx'
    onnx.save(
        model,
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location='weights.data',
        size_threshold=0,
    )

    def never(*_args: Any, **_kw: Any) -> None:
        raise AssertionError('a tensor was read from an ONNX file that keeps its weights outside')

    monkeypatch.setattr(yolo_onnx.numpy_helper, 'to_array', never)
    with pytest.raises(
        common.ConversionError, match=r"tensor 'model\..*external data file"
    ) as refused:
        yolo.load_onnx(path, URL)
    assert 'weights inside the file' in str(refused.value)


def test_onnx_that_matches_no_architecture_is_refused(
    onnx_path: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The refusal comes after every family has been built at every scale; the x scales alone take 25 of the
    # 29 seconds, and an extra tensor matches no scale. The families and the scales n and s stay.
    monkeypatch.setattr(yolo, '_SCALES', 'ns')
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


# ------------------------------------------------------------------- oriented boxes and classification

_TASK_CASES = [
    ('yolo26n-obb.yaml', OBBModel, 'obb', 'OBB26', 'raw', True),
    ('yolo11n-obb.yaml', OBBModel, 'obb', 'OBB', 'sigmoid_shifted', False),
    ('yolo26n-cls.yaml', ClassificationModel, 'classify', 'Classify', None, None),
    ('yolo11n-cls.yaml', ClassificationModel, 'classify', 'Classify', None, None),
]
_TASK_IDS = [c[0].removesuffix('.yaml') for c in _TASK_CASES]
_TASK_BY_ID = dict(zip(_TASK_IDS, _TASK_CASES, strict=True))
_OBB_CASES = [c for c in _TASK_CASES if c[2] == 'obb']
_OBB_IDS = [c[0].removesuffix('.yaml') for c in _OBB_CASES]
# the head tensors each architecture has, by case id (a tensor an architecture lacks has no case)
_HEAD_TENSOR_CASES = [
    pytest.param(_TASK_BY_ID[case], suffix, id=f'{case}-{suffix}')
    for case, suffixes in {
        'yolo26n-obb': ['cv4.0.2.weight'],
        'yolo11n-obb': ['cv4.0.2.weight'],
        'yolo26n-cls': ['linear.weight', 'conv.conv.weight'],
        'yolo11n-cls': ['linear.weight', 'conv.conv.weight'],
    }.items()
    for suffix in suffixes
]


@pytest.fixture(scope='module', params=_TASK_CASES, ids=_TASK_IDS)
def task_pt(request: pytest.FixtureRequest, work: Path) -> tuple[Path, tuple[Any, ...]]:
    cfg, kind, task, *_ = request.param
    nc = 5 if task == 'classify' else 2
    model = _synthetic(cfg, nc=nc, kind=kind, task=task)
    return _save(model, work / f'{cfg}.pt'), request.param


def test_obb_and_classify_convert_and_verify(
    task_pt: tuple[Path, tuple[Any, ...]], tmp_path: Path
) -> None:
    pt, (cfg, _, task, head_type, angle, end2end) = task_pt
    src = yolo.load_pt(pt, URL)
    done = _convert_and_verify(src, tmp_path)
    assert done.verification.passed
    assert done.task == task
    assert done.architecture == cfg[:6]
    head = done.spec['layers'][-1]
    assert head['type'] == head_type
    assert set(done.tensors) == set(yolo_numpy.expected_shapes(done.spec))
    assert common.require_loadable(tmp_path) == done
    if task == 'obb':
        assert head['attrs']['angle'] == angle
        assert head['attrs']['end2end'] is end2end
        assert head['attrs']['angle_branch'] == ('one2one_cv4' if end2end else 'cv4')
        assert done.spec['postprocess']['kind'] == ('topk' if end2end else 'nms')
        assert done.spec['postprocess']['agnostic'] is False
        assert done.num_classes == 2
        assert {f'{i}.angle' for i in ('img1', 'img2')} <= set(done.verification.outputs)
    else:
        assert head['attrs'] == {'nc': 5, 'c_hidden': 1280}
        assert done.spec['postprocess']['kind'] == 'softmax'
        assert done.num_classes == 5
        assert 'head.logits' in done.verification.modules
        assert {'img1.probs', 'img2.probs'} <= set(done.verification.outputs)


def test_manifest_of_every_task_matches_the_schema(
    task_pt: tuple[Path, tuple[Any, ...]], tmp_path: Path
) -> None:
    _convert_and_verify(yolo.load_pt(task_pt[0], URL), tmp_path)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    validator = jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8')))
    assert list(validator.iter_errors(json.loads(text))) == []


@pytest.mark.parametrize(
    'task_pt', _OBB_CASES, indirect=True, ids=_OBB_IDS
)  # classification has no rows
def test_the_served_rows_of_an_oriented_model_are_not_an_empty_comparison(
    task_pt: tuple[Path, tuple[Any, ...]], tmp_path: Path
) -> None:
    pt, _ = task_pt
    src = yolo.load_pt(pt, URL)
    yolo.convert(src, tmp_path, 'tiny', 1)
    out = yolo_numpy.YoloNumpy(src.spec, yolo._file_tensors(tmp_path)).run(_images()['img1'])
    rows = out['output']
    # 64 px gives 84 anchors: the one-to-one head keeps min(300, anchors) rows, the NMS recipe pads to 300
    assert rows.shape == (1, 84 if src.spec['postprocess']['kind'] == 'topk' else 300, 7)
    assert (rows[0, :, 4] > 0).sum() >= 3
    assert np.isfinite(rows).all()


def _served(scores: list[float]) -> np.ndarray:
    rows = np.zeros((1, len(scores), 7), dtype=np.float32)
    rows[0, :, 4] = scores
    return rows


def test_an_image_the_source_finds_nothing_on_is_compared_as_empty_not_refused() -> None:
    """A pose or segmentation model on a photo with no person has no rows; the file's forward must also find
    none (the real yolo11s-pose found nothing on the converter's street photo and the whole check refused)."""
    head = {'type': 'Detect', 'attrs': {}}
    assert yolo._solid_rows(_served([0.0, 0.0, 0.0])) == 0
    errors = yolo._output_errors('street', _served([0.0] * 3), _served([0.0] * 3), head)
    assert errors
    assert set(errors.values()) == {0.0}
    found = yolo._output_errors('street', _served([0.0] * 3), _served([0.0, 0.0, 0.6]), head)
    assert found['street.scores'] > 0.5


def test_rows_under_the_detection_floor_are_not_compared_one_by_one() -> None:
    """A one-class plate model on a photo of faces: the top-k filler scores 1e-4 to 1e-3 and the float noise of the
    NumPy forward is 1.2e-4 of those scores. They are no detections, so the image is compared as empty (the real
    ``plate_detector`` stopped the whole conversion at ``faces.scores`` 1.24e-4 against 1e-4)."""
    head = {'type': 'Detect', 'attrs': {}}
    filler = [4.2e-4, 3.9e-4, 3.4e-4, 3.0e-4, 2.9e-4]
    noisy = [v * 1.000124 for v in filler]
    assert yolo._solid_rows(_served(filler)) == 0
    errors = yolo._output_errors('faces', _served(filler), _served(noisy), head)
    assert set(errors.values()) == {0.0}
    found = yolo._output_errors('faces', _served(filler), _served([0.6, *noisy[1:]]), head)
    assert found['faces.scores'] > 0.5


def test_a_detection_over_the_floor_is_still_compared_row_by_row() -> None:
    head = {'type': 'Detect', 'attrs': {}}
    ref = _served([0.80, 7.6e-4, 3.3e-4, 1.8e-4])
    assert yolo._solid_rows(ref) == 1
    off = _served([0.81, 7.6e-4, 3.3e-4, 1.8e-4])
    assert yolo._output_errors('street', ref, off, head)['street.scores'] > 1e-2


def test_rows_that_are_all_tied_are_not_compared_one_by_one_and_not_refused() -> None:
    """Tied rows have no order to compare; the raw head outputs carry the check instead."""
    head = {'type': 'Detect', 'attrs': {}}
    tied = _served([0.9, 0.9, 0.9])
    assert yolo._solid_rows(tied) == 0
    assert yolo._output_errors('street', tied, tied, head) == {}


def _silenced(model: Any) -> Any:
    """A detector whose class scores never reach the detection floor on any photo."""
    biases = [
        p
        for name, p in model.model[-1].named_parameters()
        if 'cv3' in name and name.endswith('.2.bias')
    ]
    for i, p in enumerate(
        biases
    ):  # distinct values: an ONNX export shares equal initialisers under one name
        p.data.fill_(-30.0 - i)
    return model


@pytest.fixture(scope='module', params=['yolo26n', 'yolo11n'])
def silent_pt(request: pytest.FixtureRequest, work: Path) -> Path:
    return _save(
        _silenced(_synthetic(f'{request.param}.yaml')), work / f'silent_{request.param}.pt'
    )


def test_a_model_that_detects_nothing_on_the_check_photos_converts_and_verifies(
    silent_pt: Path, tmp_path: Path
) -> None:
    """A custom detector whose classes are not in the public photos (a plate or vehicle model) must convert."""
    src = yolo.load_pt(silent_pt, URL)
    done = _convert_and_verify(src, tmp_path)
    assert done.verification.passed
    assert any('head.scores' in key or 'raw' in key for key in done.verification.outputs)


def test_a_corrupted_weight_still_fails_on_a_model_that_detects_nothing(
    silent_pt: Path, tmp_path: Path
) -> None:
    src = yolo.load_pt(silent_pt, URL)
    name = 'model.0.conv.weight'
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


@pytest.fixture(
    scope='module',
    params=[('yolo26n', False), ('yolo11n', True), ('yolo11n', False)],
    ids=['end2end_topk', 'end2end_nms', 'raw_head'],
)
def silent_onnx(request: pytest.FixtureRequest, work: Path) -> Path:
    stem, nms = request.param
    pt = _save(_silenced(_synthetic(f'{stem}.yaml')), work / f'silent_{stem}_{nms}_x.pt')
    return _export_onnx(pt, nms)


def test_an_onnx_that_detects_nothing_on_the_check_photos_converts_and_verifies(
    silent_onnx: Path, tmp_path: Path
) -> None:
    """The ONNX of a custom detector (a vehicle or plate model) is checked on its pre-selection head tensor."""
    src = yolo.load_onnx(silent_onnx, URL)
    done = _convert_and_verify(src, tmp_path)
    assert done.verification.passed
    assert any('.raw.' in key for key in done.verification.outputs)


def test_a_corrupted_weight_still_fails_on_an_onnx_that_detects_nothing(
    silent_onnx: Path, tmp_path: Path
) -> None:
    src = yolo.load_onnx(silent_onnx, URL)
    name = 'model.0.conv.weight'
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


# A raw head export serves the head itself: it has nothing to rewrite, so only the end2end exports.
@pytest.mark.parametrize(
    'silent_onnx',
    [('yolo26n', False), ('yolo11n', True)],
    indirect=True,
    ids=['end2end_topk', 'end2end_nms'],
)
def test_an_onnx_without_a_reachable_head_tensor_names_the_check_images_option(
    silent_onnx: Path, tmp_path: Path
) -> None:
    proto = onnx.load(str(silent_onnx))
    assert any(n.op_type in ('TopK', 'NonMaxSuppression') for n in proto.graph.node)
    for node in proto.graph.node:  # a graph rewritten after export: the head's own sigmoid renamed
        if node.op_type == 'Sigmoid' and node.name.endswith('model.23/Sigmoid'):
            node.name += '_renamed'
    path = tmp_path / 'renamed.onnx'
    onnx.save(proto, str(path))
    src = yolo.load_onnx(path, URL)
    with pytest.raises(common.ConversionError, match='--check-images'):
        _convert_and_verify(src, tmp_path / 'out')


def test_check_images_replace_the_public_photos(tmp_path: Path) -> None:
    import cv2
    from weights import public_images

    folder = tmp_path / 'mine'
    folder.mkdir()
    photo = public_images.load_bgr()['street']
    cv2.imwrite(str(folder / 'b.jpg'), photo)
    cv2.imwrite(str(folder / 'a.png'), photo)
    (folder / 'notes.txt').write_text('not an image')
    images = yolo.public_images(SIZE, folder)
    assert list(images) == ['a.png', 'b.jpg']
    assert images['a.png'].shape == (1, 3, SIZE, SIZE)
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(common.ConversionError, match=r'no \.jpg or \.png'):
        yolo.public_images(SIZE, empty)


def _head_tensor(src: yolo.Loaded, suffix: str) -> str:
    return next(n for n in src.tensors if n.endswith(suffix))


@pytest.mark.parametrize(('task_pt', 'suffix'), _HEAD_TENSOR_CASES, indirect=['task_pt'])
def test_planted_wrong_head_tensor_fails_the_numeric_check(
    task_pt: tuple[Path, tuple[Any, ...]], tmp_path: Path, suffix: str
) -> None:
    src = yolo.load_pt(task_pt[0], URL)
    names = [n for n in src.tensors if n.endswith(suffix) and n.startswith('model.')]
    names = [n for n in names if n.split('.')[1] == str(len(src.spec['layers']) - 1)]
    bad = {**src.tensors, names[0]: src.tensors[names[0]] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


def test_planted_wrong_linear_shape_fails_the_structure_check(tmp_path: Path, work: Path) -> None:
    pt = _save(
        _synthetic('yolo26n-cls.yaml', nc=5, kind=ClassificationModel, task='classify'),
        work / 'cls_shape.pt',
    )
    src = yolo.load_pt(pt, URL)
    name = _head_tensor(src, 'linear.weight')
    bad = {**src.tensors, name: src.tensors[name][:4].copy()}
    with pytest.raises(common.VerificationError, match=f'tensor {name}: shape'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


def test_a_wrong_angle_form_in_the_spec_fails_the_numeric_check(work: Path, tmp_path: Path) -> None:
    """The two families differ only in what the angle branch's output means: sigmoid shifted or raw."""
    src = yolo.load_pt(
        _save(_synthetic('yolo11n-obb.yaml', kind=OBBModel, task='obb'), work / 'a.pt'), URL
    )
    spec = json.loads(json.dumps(src.spec))
    spec['layers'][-1]['attrs']['angle'] = 'raw'
    yolo.convert(src, tmp_path, 'tiny', 1)
    with pytest.raises(common.VerificationError):
        yolo.verify(tmp_path, dataclasses.replace(src, spec=spec), 'tiny', 1, _images())


def test_a_classifier_with_dropout_or_two_extra_angles_is_refused(work: Path) -> None:
    cls = _synthetic('yolo26n-cls.yaml', nc=5, kind=ClassificationModel, task='classify')
    cls.model[-1].drop.p = 0.3
    with pytest.raises(common.ConversionError, match=r'dropout 0\.3 is not the identity'):
        yolo.load_pt(_save(cls, work / 'drop.pt'), URL)
    obb = _synthetic('yolo11n-obb.yaml', kind=OBBModel, task='obb')
    obb.model[-1].ne = 2
    with pytest.raises(common.ConversionError, match='2 extra values'):
        yolo.load_pt(_save(obb, work / 'ne.pt'), URL)


def test_classification_top_k_order_equals_torch(work: Path, tmp_path: Path) -> None:
    """Indices and order of the best classes, ties to the lower index (the engine's rule)."""
    model = _synthetic('yolo26n-cls.yaml', nc=12, kind=ClassificationModel, task='classify')
    src = yolo.load_pt(_save(model, work / 'topk.pt'), URL)
    yolo.convert(src, tmp_path, 'tiny', 1)
    net = yolo_numpy.YoloNumpy(src.spec, yolo._file_tensors(tmp_path))
    for x in _images().values():
        mine = net.run(x)['output'][0]
        with torch.no_grad():
            theirs = model(torch.from_numpy(x))[0][0]
        assert (
            np.argsort(-mine, kind='stable')[:5].tolist() == torch.topk(theirs, 5).indices.tolist()
        )
        assert abs(float(mine.sum()) - 1.0) < 1e-5


# ------------------------------------------------- rotated NMS and the box maths against Ultralytics


def _random_rboxes(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 40, (n, 2))
    wh = rng.uniform(4, 20, (n, 2))
    theta = rng.uniform(-0.8, 2.4, (n, 1))
    return np.concatenate([xy, wh, theta], axis=1).astype(np.float32)


def test_batch_probiou_and_dist2rbox_equal_ultralytics() -> None:
    from ultralytics.utils.metrics import batch_probiou
    from ultralytics.utils.tal import dist2rbox

    a, b = _random_rboxes(40, 1), _random_rboxes(30, 2)
    want = batch_probiou(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    assert np.abs(yolo_numpy.batch_probiou(a, b) - want).max() < 1e-5
    rng = np.random.default_rng(3)
    dist = rng.uniform(0.2, 6, (2, 4, 50)).astype(np.float32)
    angle = rng.uniform(-0.8, 2.4, (2, 1, 50)).astype(np.float32)
    points = rng.uniform(0, 20, (1, 2, 50)).astype(np.float32)
    got = yolo_numpy.dist2rbox(dist, angle, points)
    ref = dist2rbox(
        torch.from_numpy(dist), torch.from_numpy(angle), torch.from_numpy(points), dim=1
    )
    assert np.abs(got - ref.numpy()).max() < 1e-5


@pytest.mark.parametrize('agnostic', [True, False])
@pytest.mark.parametrize('seed', range(4))
def test_rotated_nms_keep_sets_equal_ultralytics(seed: int, agnostic: bool) -> None:
    """``non_max_suppression(rotated=True)``: same rows, same order, class offset or not."""
    from ultralytics.utils.nms import non_max_suppression

    rng = np.random.default_rng(seed)
    a, nc = 120, 3
    boxes = _random_rboxes(a, seed + 10)
    boxes[:, :2] = rng.uniform(0, 14, (a, 2))  # crowd them so suppression happens
    scores = rng.uniform(0, 0.9, (a, nc)).astype(np.float32)
    theta = boxes[:, 4:5].copy()
    pred = np.concatenate([boxes[:, :4], scores, theta], axis=1).T[None]
    want = non_max_suppression(
        torch.from_numpy(pred.copy()),
        0.25,
        0.7,
        agnostic=agnostic,
        max_det=300,
        nc=nc,
        rotated=True,
    )[0].numpy()
    post = {'max_det': 300, 'conf': 0.25, 'iou': 0.7, 'agnostic': agnostic}
    got = yolo_numpy.obb_nms_rows(boxes[None, :, :4], scores[None], theta[None], post)[0]
    kept = int((got[:, 4] > 0).sum())
    assert kept == len(want) > 2
    assert np.abs(got[:kept] - want).max() < 1e-5
    assert not got[kept:].any()


def test_fast_nms_drops_a_box_that_only_a_dropped_box_overlaps() -> None:
    """Fast-NMS is not greedy NMS: C overlaps B only, B is dropped by A, and C is dropped too."""
    boxes = np.array([[10, 10, 10, 4, 0], [14, 10, 10, 4, 0], [18, 10, 10, 4, 0]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    from ultralytics.utils.metrics import batch_probiou
    from ultralytics.utils.nms import TorchNMS

    want = TorchNMS.fast_nms(
        torch.from_numpy(boxes), torch.from_numpy(scores), 0.4, iou_func=batch_probiou
    ).tolist()
    got = yolo_numpy.fast_nms_rotated(boxes, scores, 0.4).tolist()
    assert got == want == [0]


def test_tie_order_is_the_lower_index_and_torchs_sort_is_unspecified() -> None:
    """The engine breaks equal scores toward the lower index; Ultralytics' ``argsort`` is unspecified for ties.

    Pinned: the source line (no ``stable=True``) and the engine's rule. On torch 2.x CPU equal scores come back
    in index order for a handful of boxes and in another order for a few hundred, so exact ties are excluded
    from the equality tests above (random float scores have none).
    """
    import inspect

    from ultralytics.utils.nms import TorchNMS

    assert 'torch.argsort(scores, descending=True)' in inspect.getsource(TorchNMS.fast_nms)
    boxes = np.array([[10, 10, 4, 4, 0], [10, 10, 4, 4, 0], [40, 40, 4, 4, 0]], dtype=np.float32)
    kept = yolo_numpy.fast_nms_rotated(boxes, np.array([0.5, 0.5, 0.5], dtype=np.float32), 0.7)
    assert kept.tolist() == [0, 2]


def test_regularize_rboxes_has_no_caller_in_ultralytics_8_4_220() -> None:
    """The card names ``regularize_rboxes``; 8.4.220 defines it and never calls it, so no engine step applies it."""
    import ultralytics

    root = Path(ultralytics.__file__).parent
    callers = [
        str(path.relative_to(root))
        for path in root.rglob('*.py')
        if 'regularize_rboxes(' in path.read_text(encoding='utf-8') and path.name != 'ops.py'
    ]
    assert callers == []
    ops_text = (root / 'utils' / 'ops.py').read_text(encoding='utf-8')
    assert ops_text.count('regularize_rboxes(') == 1  # the definition only


# ------------------------------------------------------------------------------- segmentation and pose

_HEAD_CASES = [
    ('yolo26n-seg.yaml', SegmentationModel, 'segment', 'Segment26', {}),
    ('yolo11n-seg.yaml', SegmentationModel, 'segment', 'Segment', {}),
    ('yolo26n-pose.yaml', PoseModel, 'pose', 'Pose26', {'data_kpt_shape': (5, 3)}),
    ('yolo11n-pose.yaml', PoseModel, 'pose', 'Pose', {'data_kpt_shape': (4, 2)}),
]
_HEAD_IDS = [c[0].removesuffix('.yaml') for c in _HEAD_CASES]
_HEAD_BY_ID = dict(zip(_HEAD_IDS, _HEAD_CASES, strict=True))
_PROTO = ['proto.cv3.conv.weight', 'proto.upsample.weight']
_REFINE = ['proto.feat_refine.0.conv.weight', 'proto.feat_fuse.conv.weight']
# the tensors each architecture has, by case id (a tensor an architecture lacks has no case)
_SEG_POSE_TENSOR_CASES = [
    pytest.param(_HEAD_BY_ID[case], suffix, id=f'{case}-{suffix}')
    for case, suffixes in {
        'yolo26n-seg': ['cv4.0.2.weight', *_PROTO, *_REFINE],
        'yolo11n-seg': ['cv4.0.2.weight', *_PROTO],
        'yolo26n-pose': ['cv4_kpts.0.weight'],
        'yolo11n-pose': ['cv4.0.2.weight'],
    }.items()
    for suffix in suffixes
]


@pytest.fixture(scope='module', params=_HEAD_CASES, ids=_HEAD_IDS)
def head_pt(request: pytest.FixtureRequest, work: Path) -> tuple[Path, tuple[Any, ...]]:
    cfg, kind, task, _, kw = request.param
    model = _synthetic(cfg, kind=kind, task=task, **kw)
    return _save(model, work / f'{cfg}.pt'), request.param


def test_segment_and_pose_convert_and_verify(
    head_pt: tuple[Path, tuple[Any, ...]], tmp_path: Path
) -> None:
    pt, (cfg, _, task, head_type, kw) = head_pt
    src = yolo.load_pt(pt, URL)
    done = _convert_and_verify(src, tmp_path)
    assert done.verification.passed
    assert done.task == task
    assert done.architecture == cfg[:6]
    head = done.spec['layers'][-1]
    assert head['type'] == head_type
    end2end = cfg.startswith('yolo26')
    assert head['attrs']['end2end'] is end2end
    assert done.spec['postprocess']['kind'] == ('topk' if end2end else 'nms')
    assert done.spec['postprocess']['agnostic'] is (not end2end)
    assert set(done.tensors) == set(yolo_numpy.expected_shapes(done.spec))
    assert common.require_loadable(tmp_path) == done
    prefix = 'one2one_' if end2end else ''
    if task == 'segment':
        assert head['attrs']['nm'] == 32
        assert head['attrs']['mask_branch'] == f'{prefix}cv4'
        assert head['children']['proto']['type'] == ('Proto26' if end2end else 'Proto')
        assert {'head.coeffs', 'head.protos'} <= set(done.verification.modules)
        assert {'img1.coeffs', 'img2.coeffs', 'img1.masks', 'img2.masks'} <= set(
            done.verification.outputs
        )
    else:
        assert head['attrs']['kpt_shape'] == list(kw['data_kpt_shape'])
        assert head['attrs']['kpt_form'] == ('plain' if end2end else 'scaled')
        assert (head['attrs']['kpt_tail'] is not None) is end2end
        assert 'head.kpts' in done.verification.modules
        assert {'img1.kpts', 'img2.kpts'} <= set(done.verification.outputs)
        assert ('img1.kpts_visible' in done.verification.outputs) is (kw['data_kpt_shape'][1] == 3)


def test_segment_and_pose_manifests_match_the_schema(
    head_pt: tuple[Path, tuple[Any, ...]], tmp_path: Path
) -> None:
    _convert_and_verify(yolo.load_pt(head_pt[0], URL), tmp_path)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    validator = jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8')))
    assert list(validator.iter_errors(json.loads(text))) == []


def test_the_served_rows_of_segment_and_pose_carry_their_extras(
    head_pt: tuple[Path, tuple[Any, ...]], tmp_path: Path
) -> None:
    pt, (_, _, task, *_) = head_pt
    src = yolo.load_pt(pt, URL)
    yolo.convert(src, tmp_path, 'tiny', 1)
    out = yolo_numpy.YoloNumpy(src.spec, yolo._file_tensors(tmp_path)).run(_images()['img1'])
    rows = out['output']
    head = src.spec['layers'][-1]['attrs']
    extra = head['nm'] if task == 'segment' else head['kpt_shape'][0] * head['kpt_shape'][1]
    assert rows.shape == (1, 84 if src.spec['postprocess']['kind'] == 'topk' else 300, 6 + extra)
    assert (rows[0, :, 4] > 0).sum() >= 3
    assert np.isfinite(rows).all()
    if task == 'segment':
        assert out['head.protos'].shape == (1, 32, SIZE // 4, SIZE // 4)
    else:
        assert np.abs(rows[0, :3, 6:]).max() > 0


@pytest.mark.parametrize(('head_pt', 'suffix'), _SEG_POSE_TENSOR_CASES, indirect=['head_pt'])
def test_planted_wrong_segment_or_pose_tensor_fails_the_numeric_check(
    head_pt: tuple[Path, tuple[Any, ...]], tmp_path: Path, suffix: str
) -> None:
    src = yolo.load_pt(head_pt[0], URL)
    last = str(len(src.spec['layers']) - 1)
    names = [n for n in src.tensors if n.endswith(suffix) and n.split('.')[1] == last]
    bad = {**src.tensors, names[0]: src.tensors[names[0]] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


def test_planted_wrong_prototype_upsample_shape_fails_the_structure_check(
    work: Path, tmp_path: Path
) -> None:
    src = yolo.load_pt(
        _save(
            _synthetic('yolo11n-seg.yaml', kind=SegmentationModel, task='segment'), work / 's.pt'
        ),
        URL,
    )
    name = _head_tensor(src, 'proto.upsample.weight')
    bad = {**src.tensors, name: src.tensors[name][:, :, :1].copy()}
    with pytest.raises(common.VerificationError, match=f'tensor {name}: shape'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


def test_a_wrong_keypoint_form_in_the_spec_fails_the_numeric_check(
    work: Path, tmp_path: Path
) -> None:
    """The two families differ in what the raw keypoint means: scaled around the cell, or an offset from it."""
    pt = _save(
        _synthetic('yolo11n-pose.yaml', kind=PoseModel, task='pose', data_kpt_shape=(4, 3)),
        work / 'k.pt',
    )
    src = yolo.load_pt(pt, URL)
    spec = json.loads(json.dumps(src.spec))
    spec['layers'][-1]['attrs']['kpt_form'] = 'plain'
    yolo.convert(src, tmp_path, 'tiny', 1)
    with pytest.raises(common.VerificationError):
        yolo.verify(tmp_path, dataclasses.replace(src, spec=spec), 'tiny', 1, _images())


def test_a_prototype_upsample_that_is_not_two_by_two_is_refused(work: Path) -> None:
    model = _synthetic('yolo11n-seg.yaml', kind=SegmentationModel, task='segment')
    proto = model.model[-1].proto
    proto.upsample = nn.ConvTranspose2d(
        proto.upsample.in_channels, proto.upsample.out_channels, 4, 2, 1
    )
    with pytest.raises(common.ConversionError, match=r'only ConvTranspose2d\(k=2, s=2'):
        yolo.load_pt(_save(model, work / 'ct.pt'), URL)


def test_inconsistent_keypoint_shapes_are_refused(work: Path) -> None:
    model = _synthetic('yolo11n-pose.yaml', kind=PoseModel, task='pose', data_kpt_shape=(4, 3))
    model.model[-1].nk = 11
    with pytest.raises(common.ConversionError, match='nk 11 disagrees with kpt_shape'):
        yolo.load_pt(_save(model, work / 'nk.pt'), URL)
    wide = _synthetic('yolo11n-pose.yaml', kind=PoseModel, task='pose', data_kpt_shape=(4, 3))
    wide.model[-1].kpt_shape = (4, 4)
    with pytest.raises(common.ConversionError, match=r'kpt_shape \[4, 4\]'):
        yolo.load_pt(_save(wide, work / 'dims.pt'), URL)


def test_a_head_subclass_is_refused_not_read_as_its_parent() -> None:
    class Odd(yolo_spec.Segment):
        pass

    model = _synthetic('yolo11n-seg.yaml', kind=SegmentationModel, task='segment')
    model.model[-1].__class__ = Odd
    with pytest.raises(common.ConversionError, match='no task the converter can read'):
        yolo_spec.describe_model(model, SIZE)


# ------------------------------------------------------------------------- masks against Ultralytics


def test_bilinear_resize_equals_torch() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(5, 16, 16)).astype(np.float32)
    want = torch.nn.functional.interpolate(torch.from_numpy(x)[None], (64, 64), mode='bilinear')[0]
    assert np.abs(yolo_numpy.bilinear_resize(x, (64, 64)) - want.numpy()).max() < 1e-5
    odd = rng.normal(size=(3, 7, 9)).astype(np.float32)
    want = torch.nn.functional.interpolate(torch.from_numpy(odd)[None], (30, 50), mode='bilinear')[
        0
    ]
    assert np.abs(yolo_numpy.bilinear_resize(odd, (30, 50)) - want.numpy()).max() < 1e-5


@pytest.mark.parametrize('seed', range(3))
def test_process_masks_equal_ultralytics(seed: int) -> None:
    """Coefficients times prototypes, bilinear resize, ``> 0``, crop: the same pixels as ``process_mask``."""
    from ultralytics.utils.ops import process_mask

    rng = np.random.default_rng(seed)
    nm, side, n = 8, 24, 6
    protos = rng.normal(size=(nm, side, side)).astype(np.float32)
    coeffs = rng.normal(size=(n, nm)).astype(np.float32)
    xy = rng.uniform(0, 60, (n, 2))
    boxes = np.concatenate([xy, xy + rng.uniform(8, 40, (n, 2))], axis=1).astype(np.float32)
    want = process_mask(
        torch.from_numpy(protos), torch.from_numpy(coeffs), torch.from_numpy(boxes.copy()),
        (96, 96), upsample=True,
    ).numpy()  # fmt: skip
    got = yolo_numpy.process_masks(protos, coeffs, boxes, (96, 96))
    assert want.sum() > 500
    assert (want == 0).any()
    assert (got != want).mean() < 1e-4
    assert (got <= 1).all()
    assert got.dtype == np.uint8


def test_a_mask_is_zero_outside_its_box_and_an_empty_set_is_empty() -> None:
    protos = np.ones((1, 8, 8), dtype=np.float32)
    got = yolo_numpy.process_masks(
        protos, np.ones((1, 1), np.float32), np.array([[16, 8, 40, 24]], np.float32), (32, 64)
    )
    assert got[0, 8:24, 16:40].all()
    assert got.sum() == 16 * 24
    assert yolo_numpy.process_masks(
        protos, np.zeros((0, 1), np.float32), np.zeros((0, 4), np.float32), (32, 64)
    ).shape == (0, 32, 64)


def test_nms_rows_carry_the_extras_of_their_own_box() -> None:
    boxes = np.array([[[0, 0, 10, 10], [1, 1, 10, 10], [30, 30, 50, 50]]], dtype=np.float32)
    scores = np.array([[[0.9], [0.8], [0.6]]], dtype=np.float32)
    extra = np.array([[[1, 2], [3, 4], [5, 6]]], dtype=np.float32)
    post = {'max_det': 300, 'conf': 0.25, 'iou': 0.7, 'agnostic': True}
    rows = yolo_numpy.nms_rows(boxes, scores, post, 64, extra=extra)
    assert rows.shape == (1, 300, 8)
    assert rows[0, :2, 6:].tolist() == [
        [1, 2],
        [5, 6],
    ]  # the second box is suppressed with its extras
    assert not rows[0, 2:].any()


def test_top_k_rows_carry_the_extras_of_their_own_anchor() -> None:
    boxes = np.arange(24, dtype=np.float32).reshape(1, 6, 4)
    scores = np.array([[[0.1], [0.9], [0.3], [0.7], [0.2], [0.5]]], dtype=np.float32)
    extra = np.arange(12, dtype=np.float32).reshape(1, 6, 2)
    rows = yolo_numpy.topk_rows(boxes, scores, 3, extra=extra)
    assert rows[0, :, 4].tolist() == pytest.approx([0.9, 0.7, 0.5])
    assert rows[0, :, 6:].tolist() == [[2, 3], [6, 7], [10, 11]]


# ------------------------------------------------------------------------ the segment and pose oracle


def test_oracle_yolo_task_writes_masks_equal_to_process_mask_for_a_segment_model(
    tmp_path: Path, work: Path
) -> None:
    from ultralytics.utils.ops import process_mask

    model = _synthetic('yolo26n-seg.yaml', kind=SegmentationModel, task='segment')
    for tower in model.model[-1].one2one_cv2:  # positive distances: boxes with an inside to crop to
        tower[-1].bias.data[:] = 2.0
    pt = _save(model, work / 'oracle_seg.pt')
    inputs = tmp_path / 'in.npz'
    images = np.concatenate(list(_images().values()))
    oracle_yolo_task.save_npz(inputs, {'images': images})
    out = tmp_path / 'golden.npz'
    code = oracle_yolo_task.main(
        ['--model', str(pt), '--inputs', str(inputs), '--max-masks', '5', '--out', str(out)]
    )
    assert code == 0
    golden = oracle_yolo_task.load_npz(out)
    assert golden['rows'].shape == (2, 84, 6 + 32)
    assert golden['masks'].shape == (2, 5, SIZE, SIZE)
    assert golden['masks'].dtype == np.uint8
    assert golden['masks'].any()
    for i in range(2):
        rows = golden['rows'][i]
        want = process_mask(
            torch.from_numpy(golden['protos'][i]),
            torch.from_numpy(rows[:5, 6:].copy()),
            torch.from_numpy(rows[:5, :4].copy()),
            (SIZE, SIZE),
            upsample=True,
        ).numpy()
        assert (golden['masks'][i] == want).all()
    record = json.loads((tmp_path / 'golden.npz.run.json').read_text(encoding='utf-8'))
    assert record['oracle'] == 'ultralytics-task-fp32'


def test_oracle_yolo_task_writes_decoded_keypoints_for_a_pose_model(
    tmp_path: Path, work: Path
) -> None:
    model = _synthetic('yolo26n-pose.yaml', kind=PoseModel, task='pose', data_kpt_shape=(5, 3))
    pt = _save(model, work / 'oracle_pose.pt')
    inputs = tmp_path / 'in.npz'
    oracle_yolo_task.save_npz(inputs, {'images': _images()['img1']})
    out = tmp_path / 'golden.npz'
    assert (
        oracle_yolo_task.main(['--model', str(pt), '--inputs', str(inputs), '--out', str(out)]) == 0
    )
    golden = oracle_yolo_task.load_npz(out)
    assert golden['keypoints'].shape == (1, 84, 5, 3)
    assert (golden['keypoints'][..., 2] >= 0).all()
    assert (golden['keypoints'][..., 2] <= 1).all()
    assert 'masks' not in golden


def test_oracle_yolo_task_refuses_a_detector_and_a_bad_input(tmp_path: Path, work: Path) -> None:
    pt = _save(_synthetic('yolo26n.yaml'), work / 'oracle_det.pt')
    inputs = tmp_path / 'in.npz'
    oracle_yolo_task.save_npz(inputs, {'images': _images()['img1']})
    argv = ['--model', str(pt), '--inputs', str(inputs), '--out', str(tmp_path / 'o.npz')]
    assert oracle_yolo_task.main(argv) == 2
    assert oracle_yolo_task.main([*argv, '--input-name', 'nothing']) == 2
    flat = tmp_path / 'flat.npz'
    oracle_yolo_task.save_npz(flat, {'images': np.zeros((3, 3), np.float32)})
    assert (
        oracle_yolo_task.main(
            ['--model', str(pt), '--inputs', str(flat), '--out', str(tmp_path / 'p.npz')]
        )
        == 2
    )


# ------------------------------------------------------------------------- YOLOv8 and YOLOv5u (older families)

_LEGACY = [
    ('yolov8n', 'yolov8', 'yolov8n.yaml'),
    ('yolov5nu', 'yolov5u', 'yolov5nu.yaml'),
    # the P6 variants: a fourth level at stride 64 (cfg/models/v8/yolov8-p6.yaml, v5/yolov5-p6.yaml)
    ('yolov8n-p6', 'yolov8-p6', 'yolov8n-p6.yaml'),
    ('yolov5n-p6', 'yolov5u-p6', 'yolov5n-p6.yaml'),
]


_LEGACY_BY_FAMILY = {c[1]: c for c in _LEGACY}
_LEGACY_TENSOR_CASES = [
    pytest.param(_LEGACY_BY_FAMILY[family], name, id=f'{family}-{name}')
    for family, names in {
        'yolov8': ['model.0.conv.weight', 'model.22.cv3.2.1.conv.bias'],
        'yolov5u': ['model.0.conv.weight'],
        'yolov8-p6': ['model.0.conv.weight'],
        'yolov5u-p6': ['model.0.conv.weight'],
    }.items()
    for name in names
]
_P6_CASES = [c for c in _LEGACY if c[1].endswith('-p6')]


@pytest.fixture(scope='module', params=_LEGACY, ids=[c[1] for c in _LEGACY])
def legacy(request: pytest.FixtureRequest, work: Path) -> tuple[Path, str]:
    stem, family, cfg = request.param
    return _save(_synthetic(cfg, seed=1), work / f'{stem}.pt'), family


def test_legacy_pt_converts_and_verifies(legacy: tuple[Path, str], tmp_path: Path) -> None:
    pt, family = legacy
    src = yolo.load_pt(pt, URL)
    done = _convert_and_verify(src, tmp_path)
    assert (done.architecture, done.scale, done.task) == (family, 'n', 'detect')
    assert done.verification.passed
    assert done.spec['postprocess']['kind'] == 'nms'
    assert done.spec['layers'][-1]['attrs']['end2end'] is False
    # the legacy class tower: two 3x3 convolutions, not the depthwise pair
    head = len(done.spec['layers']) - 1
    assert f'model.{head}.cv3.0.1.conv.weight' in done.tensors
    assert not any('cv3.0.0.0' in name for name in done.tensors)
    assert set(done.tensors) == set(yolo_numpy.expected_shapes(done.spec))
    assert len(done.spec['layers'][-1]['from']) == (4 if family.endswith('-p6') else 3)
    assert len(done.spec['layers'][-1]['attrs']['strides']) == len(done.spec['layers'][-1]['from'])


@pytest.mark.parametrize(
    ('yaml_file', 'family'),
    [
        ('/usr/src/app/ultralytics/models/v5/yolov5s6u.yaml', 'yolov5u-p6'),
        ('yolov5s-p6.yaml', 'yolov5u-p6'),
        ('yolov5-p6.yaml', 'yolov5u-p6'),
        ('yolov8s-p6.yaml', 'yolov8-p6'),
        ('yolov8-p6.yaml', 'yolov8-p6'),
        ('yolov8s.yaml', 'yolov8'),
        ('yolov5su.yaml', 'yolov5u'),
        ('yolo11s.yaml', 'yolo11'),
    ],
)
def test_the_family_is_named_from_the_yaml_file_with_its_p6_form(
    yaml_file: str, family: str
) -> None:
    model = type('M', (), {'yaml': {'yaml_file': yaml_file}})()
    assert yolo_spec.family_of(model) == family


@pytest.mark.parametrize(
    'yaml_file',
    ['yolov8s-seg-p6.yaml', 'yolov8-pose-p6.yaml', 'yolo11s-p6.yaml', 'yolov8s-p2.yaml'],
)
def test_a_p6_form_with_no_converted_architecture_is_refused(yaml_file: str) -> None:
    model = type('M', (), {'yaml': {'yaml_file': yaml_file}})()
    with pytest.raises(common.ConversionError, match='cannot name the family'):
        yolo_spec.family_of(model)


def test_a_checkpoint_that_records_no_yaml_or_task_is_read_from_its_run_arguments(
    work: Path, tmp_path: Path
) -> None:
    """Older Ultralytics checkpoints (the released YOLOv8 weights) keep no ``yaml_file`` and no ``task`` on the
    model; the run's ``model`` argument names the yaml and the head class the task."""
    model = _synthetic('yolov8n.yaml')
    del model.task
    model.yaml.pop('yaml_file')
    model.yaml.pop('scale')
    model.yaml.update(depth_multiple=0.33, width_multiple=0.25)
    path = work / 'old_yolov8n.pt'
    torch.save({'model': model, 'train_args': {'imgsz': SIZE, 'model': 'yolov8n.yaml'}}, path)
    done = _convert_and_verify(yolo.load_pt(path, URL), tmp_path)
    assert (done.architecture, done.scale) == ('yolov8', 'n')


def test_a_scale_that_is_none_of_the_familys_is_refused(work: Path) -> None:
    model = _synthetic('yolov8n.yaml')
    model.yaml.pop('scale')
    model.yaml.update(depth_multiple=0.5, width_multiple=0.5)
    path = work / 'odd_yolov8.pt'
    torch.save({'model': model, 'train_args': {'imgsz': SIZE}}, path)
    with pytest.raises(common.ConversionError, match='is not one of its scales'):
        yolo.load_pt(path, URL)


@pytest.mark.parametrize(('legacy', 'name'), _LEGACY_TENSOR_CASES, indirect=['legacy'])
def test_a_planted_wrong_legacy_tensor_fails_the_numeric_check(
    legacy: tuple[Path, str], tmp_path: Path, name: str
) -> None:
    src = yolo.load_pt(legacy[0], URL)
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


@pytest.mark.parametrize(
    'legacy', _P6_CASES, indirect=True, ids=[c[1] for c in _P6_CASES]
)  # only a P6 model has a fourth level
@pytest.mark.parametrize('branch', ['cv2', 'cv3'])
def test_a_planted_wrong_tensor_of_the_fourth_level_fails_the_numeric_check(
    legacy: tuple[Path, str], tmp_path: Path, branch: str
) -> None:
    pt, _ = legacy
    src = yolo.load_pt(pt, URL)
    head = len(src.spec['layers']) - 1
    name = f'model.{head}.{branch}.3.1.conv.weight'
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


def test_an_onnx_source_builds_only_models_of_the_families_with_its_layer_count(
    legacy: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model costs about half a second to build and an unmatched family's layer count is known from its yaml:
    the full scan of every family and scale ran 25 s here and passed 400 s on a loaded host (RR11)."""
    pt, family = legacy
    built: list[tuple[str, str]] = []
    real = yolo._skeleton

    def counted(fam: str, scale: str, nc: int, tower_nc: int) -> Any:
        built.append((fam, scale))
        return real(fam, scale, nc, tower_nc)

    monkeypatch.setattr(yolo, '_skeleton', counted)
    assert yolo.load_onnx(_export_onnx(pt, True), URL).family == family
    assert {f for f, _ in built} <= {
        f for f in yolo._FAMILIES if yolo._layer_count(f) == yolo._layer_count(family)
    }
    assert len(built) <= 2 * len(yolo._SCALES) * 2


def test_legacy_onnx_export_converts_and_verifies_against_onnx_runtime(
    legacy: tuple[Path, str], tmp_path: Path
) -> None:
    pt, family = legacy
    onnx_file = _export_onnx(pt, True)
    from_onnx = yolo.load_onnx(onnx_file, URL)
    assert from_onnx.family == family
    done = _convert_and_verify(from_onnx, tmp_path)
    assert done.verification.passed
    from_pt = yolo.load_pt(pt, URL)
    for name, array in from_pt.tensors.items():
        np.testing.assert_allclose(from_onnx.tensors[name], array, rtol=1e-5, atol=1e-6)
    assert from_onnx.spec == from_pt.spec
