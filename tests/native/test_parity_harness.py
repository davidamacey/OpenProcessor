"""The native parity harness (card P0.5): the gate, the oracles, the manifest. CPU only."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.native_parity import _common, capture_inputs, compare, oracle_ort, oracle_torch
from src.utils.http_download import sha256_file


if TYPE_CHECKING:
    from pathlib import Path

REPO = _common.REPO
SCRIPTS = ('capture_inputs', 'oracle_ort', 'oracle_torch', 'compare')

# Plan section 7, "Rung 3 starting tolerances": the numbers the profile must keep.
PLAN_BARS = {
    'N-det-box': ('detect.box_max_abs', '<=', 1e-3),
    'N-det-score': ('detect.score_max_abs', '<=', 1e-4),
    'N-det-keep': ('detect.keep_identical_share', '>=', 1.0),
    'N-scrfd-score': ('scrfd.score_max_abs', '<=', 1e-4),
    'N-scrfd-box': ('scrfd.box_max_abs', '<=', 1e-3),
    'N-embed-cos': ('embed.cosine_min', '>=', 0.99999),
    'N-ocrdet-map': ('ocr_det.map_max_abs', '<=', 1e-4),
    'N-ocrdet-db': ('ocr_det.db_boxes_identical_share', '>=', 1.0),
    'N-ocrrec-logits': ('ocr_rec.logits_max_abs', '<=', 1e-4),
    'N-ocrrec-text': ('ocr_rec.text_identical_share', '>=', 1.0),
    'N-bi1-repeat': ('bi1.repeat_identical_share', '>=', 1.0),
    'N-bi1-batch': ('bi1.batch_identical_share', '>=', 1.0),
}


def _arrays(family: str) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    if family == 'detect':
        boxes = np.array([[[10, 10, 50, 50], [60, 60, 90, 90]]] * 3, dtype=np.float32)
        return {
            'boxes': rng.random((3, 8, 4), dtype=np.float32),
            'scores': rng.random((3, 8), dtype=np.float32),
            'det_boxes': boxes,
            'det_classes': np.array([[1, 2]] * 3),
            'det_count': np.array([2, 2, 2]),
        }
    if family == 'scrfd':
        return {
            'scores': rng.random((4, 9), dtype=np.float32),
            'boxes': rng.random((4, 9, 4), dtype=np.float32),
        }
    if family == 'embed':
        return {'vectors': rng.standard_normal((6, 16)).astype(np.float32)}
    if family == 'ocr_det':
        boxes = np.array([[[0, 0, 20, 8]]] * 2, dtype=np.float32)
        return {
            'map': rng.random((2, 1, 8, 8), dtype=np.float32),
            'db_boxes': boxes,
            'db_count': np.array([1, 1]),
        }
    return {
        'logits': rng.random((3, 5, 7), dtype=np.float32),
        'texts': np.array(['abc', 'de', 'f']),
    }


def _gate(tmp_path: Path, family: str, golden: dict, cand: dict) -> int:
    g, c = tmp_path / 'g.npz', tmp_path / 'c.npz'
    _common.save_npz(g, golden)
    _common.save_npz(c, cand)
    return compare.main(['gate', '--family', family, '--golden', str(g), '--candidate', str(c)])


@pytest.mark.parametrize('family', ['detect', 'scrfd', 'embed', 'ocr_det', 'ocr_rec'])
def test_a_candidate_equal_to_its_golden_passes(tmp_path: Path, family: str) -> None:
    arrays = _arrays(family)
    assert _gate(tmp_path, family, arrays, dict(arrays)) == 0


@pytest.mark.parametrize(
    ('family', 'key'),
    [
        ('detect', 'boxes'),
        ('detect', 'scores'),
        ('scrfd', 'boxes'),
        ('embed', 'vectors'),
        ('ocr_det', 'map'),
        ('ocr_rec', 'logits'),
    ],
)
def test_a_planted_wrong_golden_fails(tmp_path: Path, family: str, key: str) -> None:
    cand = _arrays(family)
    golden = dict(cand)
    golden[key] = cand[key].copy()
    golden[key][0] = golden[key][0] + 0.5 if key != 'vectors' else -golden[key][0]
    assert _gate(tmp_path, family, golden, cand) == 1


def test_a_changed_keep_set_or_text_fails(tmp_path: Path) -> None:
    cand = _arrays('detect')
    golden = dict(cand)
    golden['det_classes'] = np.array([[1, 2], [1, 3], [1, 2]])
    assert _gate(tmp_path, 'detect', golden, cand) == 1
    cand = _arrays('ocr_rec')
    golden = dict(cand)
    golden['texts'] = np.array(['abc', 'dX', 'f'])
    assert _gate(tmp_path, 'ocr_rec', golden, cand) == 1


def test_nan_in_the_candidate_fails_not_passes(tmp_path: Path) -> None:
    cand = _arrays('scrfd')
    golden = dict(cand)
    cand = {**cand, 'scores': cand['scores'].copy()}
    cand['scores'][0, 0] = np.nan
    assert _gate(tmp_path, 'scrfd', golden, cand) == 1


def test_a_missing_metric_is_an_input_error_never_a_pass(tmp_path: Path) -> None:
    profile = _common.load_profile()
    with pytest.raises(_common.GateInputError, match='was not produced'):
        compare.evaluate(profile, 'embed', {'embed.cosine_median': 1.0})
    metrics = tmp_path / 'm.json'
    metrics.write_text(json.dumps({'embed.cosine_median': 1.0}))
    assert compare.main(['check', '--family', 'embed', '--metrics', str(metrics)]) == 2


def test_a_missing_array_or_file_is_an_input_error(tmp_path: Path) -> None:
    arrays = _arrays('embed')
    assert _gate(tmp_path, 'embed', arrays, {'other': arrays['vectors']}) == 2
    assert (
        compare.main(
            [
                'gate',
                '--family',
                'embed',
                '--golden',
                str(tmp_path / 'no.npz'),
                '--candidate',
                str(tmp_path / 'no.npz'),
            ]
        )
        == 2
    )


def test_a_family_with_no_checks_is_an_input_error() -> None:
    with pytest.raises(_common.GateInputError, match='no checks'):
        compare.evaluate(_common.load_profile(), 'nonesuch', {})


def test_the_profile_keeps_the_plan_tolerances_and_the_comparer_reads_them() -> None:
    profile = _common.load_profile()
    got = {c['id']: (c['metric'], c['op'], c['value']) for c in profile['checks']}
    assert got == PLAN_BARS
    # The comparer has no bar of its own: tightening the profile flips its verdict.
    tight = {
        **profile,
        'checks': [
            {**c, 'value': 2.0} if c['id'] == 'N-embed-cos' else c for c in profile['checks']
        ],
    }
    rows = compare.evaluate(tight, 'embed', {'embed.cosine_min': 1.0, 'embed.cosine_median': 1.0})
    assert [r['pass'] for r in rows] == [False]
    assert profile['iou_keep'] == compare.DEFAULT_IOU_KEEP


def test_every_profile_family_has_a_metric_function() -> None:
    families = {c['family'] for c in _common.load_profile()['checks']}
    assert families == set(compare.FAMILIES)


def test_bit_identity_between_runs_and_batches(tmp_path: Path) -> None:
    a = {'v': np.arange(12, dtype=np.float32).reshape(4, 3)}
    same = {k: v.copy() for k, v in a.items()}
    off = {'v': a['v'].copy()}
    off['v'][2, 1] = np.nextafter(off['v'][2, 1], np.float32(100))
    paths = {}
    for name, arrays in (('a', a), ('same', same), ('off', off)):
        paths[name] = tmp_path / f'{name}.npz'
        _common.save_npz(paths[name], arrays)
    base = ['gate', '--family', 'bi1', '--candidate', str(paths['a'])]
    assert (
        compare.main([*base, '--repeat', str(paths['same']), '--batch1', str(paths['same'])]) == 0
    )
    assert compare.main([*base, '--repeat', str(paths['same']), '--batch1', str(paths['off'])]) == 1
    assert compare.main(base) == 2


def test_npz_files_are_byte_deterministic(tmp_path: Path) -> None:
    arrays: dict[str, np.ndarray] = {
        'b': np.arange(6, dtype=np.float32),
        'a': np.ones((2, 2), dtype=np.uint8),
    }
    _common.save_npz(tmp_path / '1.npz', arrays)
    _common.save_npz(tmp_path / '2.npz', dict(reversed(list(arrays.items()))))
    assert sha256_file(tmp_path / '1.npz') == sha256_file(tmp_path / '2.npz')
    back = _common.load_npz(tmp_path / '1.npz')
    assert np.array_equal(back['b'], arrays['b'])


def test_the_committed_reference_manifest_is_valid() -> (
    None
):  # smoke: the committed reference manifest is valid
    _common.validate_reference_manifest(json.loads(_common.MANIFEST_PATH.read_text()))


@pytest.mark.parametrize(
    'mutate',
    [
        lambda d: d.update(schema=2),
        lambda d: d['sets'].update(s={'source': 'x', 'count': 2, 'entries': []}),
        lambda d: d['sets'].update(s={'source': 'x', 'count': 1, 'entries': [{'id': 'a'}]}),
    ],
)
def test_a_malformed_reference_manifest_is_refused(mutate: Any) -> None:
    doc: dict[str, Any] = {'schema': 1, 'sets': {}}
    mutate(doc)
    with pytest.raises(_common.GateInputError):
        _common.validate_reference_manifest(doc)


def test_capture_letterboxes_and_records_the_manifest(tmp_path: Path) -> None:
    from PIL import Image

    Image.new('RGB', (40, 20), (200, 10, 10)).save(tmp_path / 'a.png')
    rows = [{'file_name': 'a.png'}]
    arrays, entries = capture_inputs.letterbox_all(rows, tmp_path, 32)
    assert arrays['images'].shape == (1, 3, 32, 32)
    assert arrays['images'].dtype == np.uint8
    assert arrays['images'][0, 0, 0, 0] == 114  # the pad is the product's fill
    manifest = tmp_path / 'm.json'
    capture_inputs.update_manifest(manifest, 'unit', 'pin-hash', entries)
    doc = json.loads(manifest.read_text())
    assert doc['sets']['unit']['entries'][0]['shape'] == [3, 32, 32]
    _common.validate_reference_manifest(doc)


def _tiny_onnx(path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    weight = helper.make_tensor('w', TensorProto.FLOAT, [3, 2], [0.5, -1.0, 2.0, 0.25, 1.5, -0.75])
    nodes = [
        helper.make_node('MatMul', ['x', 'w'], ['mm'], name='mm'),
        helper.make_node('Relu', ['mm'], ['y'], name='act'),
    ]
    graph = helper.make_graph(
        nodes,
        'tiny',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, ['n', 3])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, ['n', 2])],
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


def test_ort_oracle_policy_and_reproducible_bytes(tmp_path: Path) -> None:
    import onnxruntime as ort

    opts = oracle_ort.make_session_options()
    assert opts.intra_op_num_threads == 1
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    model = tmp_path / 'm.onnx'
    _tiny_onnx(model)
    x = np.random.default_rng(1).standard_normal((5, 3)).astype(np.float32)
    inputs = tmp_path / 'in.npz'
    _common.save_npz(inputs, {'images': x})
    outs = []
    for i in range(2):
        out = tmp_path / f'out{i}.npz'
        argv = [
            '--model',
            str(model),
            '--inputs',
            str(inputs),
            '--input-map',
            'x=images',
            '--extra-output',
            'mm',
            '--out',
            str(out),
        ]
        assert oracle_ort.main(argv) == 0
        outs.append(out)
    assert sha256_file(outs[0]) == sha256_file(outs[1])
    got = _common.load_npz(outs[0])
    assert set(got) == {'y', 'mm'}
    assert np.allclose(got['y'], np.maximum(got['mm'], 0))
    record = json.loads((tmp_path / 'out0.npz.run.json').read_text())
    assert record['intra_op_num_threads'] == 1
    # Row-wise batch run gives the same rows as the whole-batch run for this model.
    assert np.array_equal(oracle_ort.run_model(model, {'x': x}, [], batch=1)['y'], got['y'])


def test_ort_oracle_refuses_an_unknown_cut_point_or_input(tmp_path: Path) -> None:
    model = tmp_path / 'm.onnx'
    _tiny_onnx(model)
    inputs = tmp_path / 'in.npz'
    _common.save_npz(inputs, {'images': np.zeros((1, 3), np.float32)})
    base = ['--model', str(model), '--inputs', str(inputs), '--out', str(tmp_path / 'o.npz')]
    assert oracle_ort.main([*base, '--input-map', 'x=images', '--extra-output', 'nope']) == 2
    assert oracle_ort.main([*base, '--input-map', 'x=missing']) == 2
    with pytest.raises(_common.GateInputError):
        oracle_ort.parse_input_map(['bad'])


def test_torch_oracle_runs_fp32_one_thread_and_is_repeatable() -> None:
    import torch

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.ReLU())
    x = np.random.default_rng(2).standard_normal((4, 3)).astype(np.float64)

    class Wrap(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = net

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.net(x), x.sum(dim=1)

    first = oracle_torch.run_module(Wrap(), {'x': x})
    again = oracle_torch.run_module(Wrap(), {'x': x}, batch=1)
    assert set(first) == {'out0', 'out1'}
    assert first['out0'].dtype == np.float32  # float64 input was cast to FP32
    assert torch.get_num_threads() == 1
    assert np.allclose(first['out0'], again['out0'], atol=1e-6)


def test_torch_factory_spec_is_checked() -> None:
    assert oracle_torch.load_factory('json:dumps') is json.dumps
    with pytest.raises(_common.GateInputError):
        oracle_torch.load_factory('no-colon')
    with pytest.raises(_common.GateInputError):
        oracle_torch.load_factory('json:nonesuch')


@pytest.mark.parametrize('script', SCRIPTS)
def test_every_script_answers_help_in_isolated_mode(script: str) -> None:
    result = subprocess.run(
        [sys.executable, '-I', str(REPO / 'scripts' / 'native_parity' / f'{script}.py'), '--help'],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert 'usage' in result.stdout.lower()
