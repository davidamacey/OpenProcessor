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
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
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


def _scrfd_stub_download(path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'scrfd-source')
    return True


@pytest.fixture
def scrfd_folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The SCRFD export with the download and the batch patch replaced by the nine-tensor stand-in."""
    stand_in = importlib.import_module('test_scrfd_end2end')

    def batch_dynamic(onnx_path: Path, output_path: Path | None = None, **_kw: Any) -> Path:
        target = output_path or onnx_path.with_name('batched.onnx')
        onnx.save(stand_in._source(), str(target))
        return target

    monkeypatch.setattr(video_models, 'download_onnx', _scrfd_stub_download)
    monkeypatch.setattr(video_models, 'make_batch_dynamic', batch_dynamic)
    return tmp_path / 'video'


def test_the_scrfd_export_writes_the_end_to_end_graph_with_a_face_label(
    scrfd_folders: Path,
) -> None:
    (entry,) = video_models.export_scrfd(scrfd_folders)

    graph = scrfd_folders / 'scrfd_10g' / 'model.fp32.onnx'
    assert ultralytics_export.inspect_fused_output(graph) == ('output0', [300, 6])
    assert (scrfd_folders / 'scrfd_10g' / 'labels.txt').read_text() == 'face\n'
    assert entry['role'] == 'faces'
    assert entry['sha256'] == video_models.sha256_file(graph)
    assert 'non-commercial' in entry['licence']
    assert not (scrfd_folders / '.export').exists()


def test_both_models_go_into_one_manifest(scrfd_folders: Path, folders: SimpleNamespace) -> None:
    entries = video_models.export_scrfd(scrfd_folders)
    entries += video_models.export_yolo26(scrfd_folders, model=FakeYolo(folders.work))

    video_models.write_manifest(scrfd_folders, entries)

    manifest = json.loads((scrfd_folders / 'manifest.json').read_text())
    assert [m['name'] for m in manifest['models']] == ['scrfd_10g', 'yolo26_small']
    assert {m['output'] for m in manifest['models']} == {'end2end_300x6'}


def _nvinfer(spec: dict[str, Any], pixels: np.ndarray) -> np.ndarray:
    """What ``nvinfer`` feeds the network: ``net-scale-factor * (x - offsets)`` per channel."""
    offsets = np.asarray(spec['offsets'], np.float32).reshape(1, 3, 1, 1)
    return (pixels.astype(np.float32) - offsets) * np.float32(spec['net-scale-factor'])


def _photo_engine_prefix(
    mean: tuple[float, float, float] | None, std: tuple[float, float, float] | None
) -> Any:
    """The photo engine's in-graph uint8 prefix (``add_uint8_input``) as an onnxruntime session."""
    import onnxruntime as ort

    from src.utils.uint8_input import add_uint8_input

    pixels = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 2, 2])
    graph = helper.make_graph(
        [helper.make_node('Identity', ['images'], ['y'])],
        'prefix',
        [pixels],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3, 2, 2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    source = Path(tempfile.mkdtemp()) / 'in.onnx'
    onnx.save(model, str(source))
    out = add_uint8_input(source, source.with_name('out.onnx'), mean=mean, std=std)
    return ort.InferenceSession(str(out), providers=['CPUExecutionProvider'])


@pytest.mark.parametrize('name', ['yolo26_small', 'scrfd_10g'])
def test_each_models_input_is_what_the_photo_engine_feeds_that_model(name: str) -> None:
    scrfd_constants = importlib.import_module('scrfd_constants')
    spec = video_models.MODELS[name].input
    mean, std = (
        (scrfd_constants.UINT8_MEAN, scrfd_constants.UINT8_STD)
        if name == 'scrfd_10g'
        else (None, None)
    )
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (1, 3, 2, 2)).astype(np.uint8)

    (engine,) = _photo_engine_prefix(mean, std).run(None, {'images': pixels})

    np.testing.assert_allclose(_nvinfer(spec, pixels), engine, atol=1e-5)
    assert spec['model-color-format'] == 0  # RGB: the frame engine's planar RGB order
    assert spec['infer-dims'] == [3, 640, 640]
    assert set(spec) == set(video_models.INPUT_KEYS)


def test_the_padding_side_is_the_photo_engines_for_each_model() -> None:
    repo = Path(__file__).resolve().parents[2] / 'native' / 'frame_engine' / 'src'
    centred = 'let left = (target - new_w).div_euclid(2);' in (repo / 'geometry.rs').read_text()
    top_left = 'window: [0, 0, sw, sh]' in (repo / 'branches' / 'faces' / 'passes.rs').read_text()

    assert centred
    assert top_left
    assert video_models.MODELS['yolo26_small'].input['symmetric-padding'] == 1
    assert video_models.MODELS['scrfd_10g'].input['symmetric-padding'] == 0
    assert all(m.input['maintain-aspect-ratio'] == 1 for m in video_models.MODELS.values())
