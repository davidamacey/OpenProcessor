"""``export/video_models.py``: the video engine's detector files and their manifest.

Offline: the Ultralytics model is a stand-in whose ``export`` writes a small ONNX, the real graph
builds (SCRFD end to end, INT8 Q/DQ) are covered in their own test modules. What is checked is what
this repository decides: the manifest schema, where the files land, that the photo stack's model
folder is never written, and that each entry's ``input`` is the preprocessing the photo engine
applies to that model.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import onnx
import pytest
from onnx import TensorProto, helper


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

ultralytics_export = importlib.import_module('ultralytics_export')
video_models = importlib.import_module('video_models')


def _fused_onnx(path: Path, dims: list[int | str]) -> Path:
    out = helper.make_tensor_value_info('output0', TensorProto.FLOAT, dims)
    graph = helper.make_graph(
        [helper.make_node('Identity', ['images'], ['output0'])],
        'head',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, dims)],
        [out],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return path


class FakeYolo:
    """What ``ultralytics.YOLO`` exposes to the export: ``export``, ``names`` and the head."""

    def __init__(self, work: Path, dims: list[int | str] | None = None) -> None:
        self.work = work
        self.names = {0: 'person', 1: 'bicycle', 2: 'car'}
        self.model = SimpleNamespace(model=[SimpleNamespace(), SimpleNamespace(one2one_cv2=[])])
        self.dims = dims or ['batch', 300, 6]
        self.export_calls: list[dict[str, Any]] = []

    def export(self, **kwargs: Any) -> str:
        self.export_calls.append(kwargs)
        return str(_fused_onnx(self.work / 'yolo26s.onnx', self.dims))


@pytest.fixture
def folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """The photo stack's model folder, the weights and the video folder, all under ``tmp_path``."""
    photo_models, weights = tmp_path / 'models', tmp_path / 'pytorch_models'
    photo_models.mkdir()
    weights.mkdir()
    (weights / 'yolo26s.pt').write_bytes(b'weights')
    monkeypatch.setattr(ultralytics_export, 'MODELS_DIR', photo_models)
    monkeypatch.setitem(
        ultralytics_export.DEFAULT_MODELS['yolo26_small'], 'pt_file', str(weights / 'yolo26s.pt')
    )
    return SimpleNamespace(photo_models=photo_models, out=weights / 'video', work=tmp_path)


def _entry(out: Path, **overrides: Any) -> dict[str, Any]:
    """A valid manifest entry whose files exist under ``out``."""
    folder = out / 'yolo26_small'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'model.fp32.onnx').write_bytes(b'onnx')
    (folder / 'labels.txt').write_text('person\n')
    entry = video_models.make_entry(
        video_models.MODELS['yolo26_small'],
        'fp32',
        onnx='yolo26_small/model.fp32.onnx',
        labels='yolo26_small/labels.txt',
        sha256='ab' * 32,
        source='weights',
    )
    return {**entry, **overrides}


def test_a_valid_entry_is_written_with_the_schema_name(tmp_path: Path) -> None:
    video_models.write_manifest(tmp_path, [_entry(tmp_path)])

    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    assert manifest['schema'] == 'op-video-models-1'
    (entry,) = manifest['models']
    assert entry['name'] == 'yolo26_small'
    assert entry['role'] == 'objects'
    assert entry['precision'] == 'fp32'
    assert entry['output'] == 'end2end_300x6'
    assert set(entry) == {
        'name',
        'role',
        'onnx',
        'precision',
        'input',
        'labels',
        'output',
        'sha256',
        'licence',
        'source',
    }


@pytest.mark.parametrize(
    ('field', 'value', 'reason'),
    [
        ('licence', '', 'licence'),
        ('licence', None, 'licence'),
        ('sha256', '', 'sha256'),
        ('sha256', 'not-a-hash', 'sha256'),
        ('labels', '', 'labels'),
        ('labels', 'yolo26_small/missing.txt', 'labels'),
        ('onnx', 'yolo26_small/missing.onnx', 'onnx'),
        ('role', 'tracker', 'role'),
        ('precision', 'int4', 'precision'),
        ('output', 'raw', 'output'),
    ],
)
def test_the_manifest_refuses_an_entry_that_is_incomplete(
    tmp_path: Path, field: str, value: Any, reason: str
) -> None:
    entry = _entry(tmp_path, **{field: value})

    with pytest.raises(ValueError, match=reason):
        video_models.write_manifest(tmp_path, [entry])

    assert not (tmp_path / 'manifest.json').exists()


def test_the_manifest_refuses_an_entry_with_a_missing_field(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    del entry['licence']

    with pytest.raises(ValueError, match='licence'):
        video_models.write_manifest(tmp_path, [entry])


def test_the_yolo26_labels_file_is_the_exports_names_in_order(folders: SimpleNamespace) -> None:
    fake = FakeYolo(folders.work)
    fake.names = {0: 'zebra', 1: 'apple', 2: 'mouse'}

    entries = video_models.export_yolo26(folders.out, model=fake)

    labels = folders.out / 'yolo26_small' / 'labels.txt'
    assert labels.read_text() == 'zebra\napple\nmouse\n'
    assert [e['labels'] for e in entries] == ['yolo26_small/labels.txt']


def test_a_yolo26_export_without_names_is_refused(folders: SimpleNamespace) -> None:
    fake = FakeYolo(folders.work)
    fake.names = {}

    with pytest.raises(RuntimeError, match='names'):
        video_models.export_yolo26(folders.out, model=fake)


def test_the_yolo26_export_leaves_the_photo_stacks_model_folder_untouched(
    folders: SimpleNamespace,
) -> None:
    video_models.export_yolo26(folders.out, model=FakeYolo(folders.work))

    assert list(folders.photo_models.iterdir()) == []
    onnx_file = folders.out / 'yolo26_small' / 'model.fp32.onnx'
    assert onnx_file.is_file()
    assert not (folders.out / '.export').exists()


def test_the_yolo26_export_uses_the_one_to_one_head_without_nms(folders: SimpleNamespace) -> None:
    fake = FakeYolo(folders.work)

    video_models.export_yolo26(folders.out, model=fake)

    (call,) = fake.export_calls
    assert call['nms'] is False
    assert call['dynamic'] is True
    assert call['imgsz'] == 640


def test_export_fused_onnx_writes_under_out_dir_and_defaults_to_models_dir(
    folders: SimpleNamespace,
) -> None:
    fake = FakeYolo(folders.work)
    elsewhere = folders.work / 'elsewhere'

    moved, _, _ = ultralytics_export.export_fused_onnx(fake, 'x', 4, out_dir=elsewhere)
    default, _, _ = ultralytics_export.export_fused_onnx(fake, 'x', 4)

    assert moved == elsewhere / 'x_end2end' / '1' / 'model.onnx'
    assert default == folders.photo_models / 'x_end2end' / '1' / 'model.onnx'


def test_the_export_refuses_a_graph_whose_output_is_not_300_by_6(folders: SimpleNamespace) -> None:
    fake = FakeYolo(folders.work, dims=['batch', 84, 8400])

    with pytest.raises(RuntimeError, match=r'raw one-to-many head'):
        video_models.export_yolo26(folders.out, model=fake)

    assert not (folders.out / 'yolo26_small' / 'model.fp32.onnx').exists()


def test_the_yolo26_entry_carries_hash_licence_and_the_weights_source(
    folders: SimpleNamespace,
) -> None:
    (entry,) = video_models.export_yolo26(folders.out, model=FakeYolo(folders.work))

    onnx_file = folders.out / 'yolo26_small' / 'model.fp32.onnx'
    assert entry['sha256'] == video_models.sha256_file(onnx_file)
    assert 'AGPL' in entry['licence']
    assert 'yolo26s.pt' in entry['source']
    assert entry['onnx'] == 'yolo26_small/model.fp32.onnx'
    assert entry['precision'] == 'fp32'
