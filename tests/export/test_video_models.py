"""``export/video_models.py``: the video engine's detector files and their manifest.

Offline: the Ultralytics model is a stand-in whose ``export`` writes a small ONNX, the real graph
builds (SCRFD end to end, INT8 Q/DQ) are covered in their own test modules. What is checked is what
this repository decides: the manifest schema, where the files land, and that each entry's ``input`` is the preprocessing the photo engine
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
from onnx import TensorProto, helper, numpy_helper

from src.utils.http_download import sha256_file


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

fused_onnx = importlib.import_module('fused_onnx')
model_store = importlib.import_module('model_store')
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
    """The weights and the video folder, both under ``tmp_path``."""
    weights = tmp_path / 'pytorch_models'
    weights.mkdir()
    (weights / 'yolo26s.pt').write_bytes(b'weights')
    monkeypatch.setattr(fused_onnx, 'YOLO26_SMALL_PT', str(weights / 'yolo26s.pt'))
    return SimpleNamespace(out=weights / 'video', work=tmp_path)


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


def test_the_yolo26_export_leaves_its_onnx_and_no_staging_folder(
    folders: SimpleNamespace,
) -> None:
    video_models.export_yolo26(folders.out, model=FakeYolo(folders.work))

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


def test_export_fused_onnx_writes_under_the_folder_it_is_given(folders: SimpleNamespace) -> None:
    fake = FakeYolo(folders.work)
    elsewhere = folders.work / 'elsewhere'

    moved, _, _ = fused_onnx.export_fused_onnx(fake, 'x', 4, elsewhere)

    assert moved == elsewhere / 'x' / '1' / 'model.onnx'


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
    assert entry['sha256'] == sha256_file(onnx_file)
    assert 'AGPL' in entry['licence']
    assert 'yolo26s.pt' in entry['source']
    assert entry['onnx'] == 'yolo26_small/model.fp32.onnx'
    assert entry['precision'] == 'fp32'


def _scrfd_stub_download(path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'scrfd-source')
    return True


def test_the_yolo26_export_never_writes_beside_the_weights(
    folders: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ultralytics writes the ONNX beside the file it loaded, and that folder is a read-only model store."""
    weights = Path(fused_onnx.YOLO26_SMALL_PT)
    loaded: list[Path] = []

    def load_model(path: str) -> FakeYolo:
        loaded.append(Path(path))
        assert Path(path).read_bytes() == weights.read_bytes()
        return FakeYolo(Path(path).parent)

    monkeypatch.setattr(fused_onnx, 'load_model', load_model)

    (entry,) = video_models.export_yolo26(folders.out)

    [copy] = loaded
    assert copy.parent != weights.parent
    assert sorted(p.name for p in weights.parent.iterdir()) == ['video', weights.name]
    assert not (folders.out / '.export').exists()
    assert sha256_file(weights) in entry['source']


@pytest.fixture
def scrfd_folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The SCRFD export with the download and the batch patch replaced by the nine-tensor stand-in."""
    stand_in = importlib.import_module('test_scrfd_end2end')

    def batch_dynamic(onnx_path: Path, output_path: Path | None = None, **_kw: Any) -> Path:
        target = output_path or onnx_path.with_name('batched.onnx')
        onnx.save(stand_in._source(), str(target))
        return target

    monkeypatch.setattr(model_store, 'SOURCE_DIR', tmp_path / 'sources')
    monkeypatch.setattr(video_models, 'download_onnx', _scrfd_stub_download)
    monkeypatch.setattr(video_models, 'make_batch_dynamic', batch_dynamic)
    return tmp_path / 'video'


def test_the_scrfd_export_writes_the_end_to_end_graph_with_a_face_label(
    scrfd_folders: Path,
) -> None:
    (entry,) = video_models.export_scrfd(scrfd_folders)

    graph = scrfd_folders / 'scrfd_10g' / 'model.fp32.onnx'
    assert fused_onnx.inspect_fused_output(graph) == ('output0', [300, 6])
    assert (scrfd_folders / 'scrfd_10g' / 'labels.txt').read_text() == 'face\n'
    assert entry['role'] == 'faces'
    assert entry['sha256'] == sha256_file(graph)
    assert 'non-commercial' in entry['licence']
    assert not (scrfd_folders / '.export').exists()


def test_the_scrfd_export_reads_the_file_of_the_source_folder(
    scrfd_folders: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One copy of the publisher's file: the video export downloads none of its own."""
    asked: list[Path] = []

    def download(path: Path) -> bool:
        asked.append(path)
        return _scrfd_stub_download(path)

    monkeypatch.setattr(video_models, 'download_onnx', download)

    video_models.export_scrfd(scrfd_folders)

    assert asked == [model_store.SOURCE_DIR / 'scrfd_10g_bnkps.onnx']
    assert asked[0].is_file(), 'the source file is kept'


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
    repo = Path(__file__).resolve().parents[2] / 'engine' / 'crates' / 'frame_engine' / 'src'
    # D2's per-axis letterbox centres on each axis (letterbox_rect; the square form is its target_w == target_h case)
    geometry = (repo / 'geometry.rs').read_text()
    centred = (
        'let left = (target_w - new_w).div_euclid(2);' in geometry
        and 'let top = (target_h - new_h).div_euclid(2);' in geometry
    )
    top_left = 'window: [0, 0, sw, sh]' in (repo / 'branches' / 'faces' / 'passes.rs').read_text()

    assert centred
    assert top_left
    assert video_models.MODELS['yolo26_small'].input['symmetric-padding'] == 1
    assert video_models.MODELS['scrfd_10g'].input['symmetric-padding'] == 0
    assert all(m.input['maintain-aspect-ratio'] == 1 for m in video_models.MODELS.values())


# ---- INT8 Q/DQ (export/video_quantize.py) -------------------------------------------------


video_quantize = importlib.import_module('video_quantize')


def _photo(path: Path, size: tuple[int, int], colour: tuple[int, int, int]) -> Path:
    from PIL import Image

    Image.new('RGB', size, colour).save(path)
    return path


def _yolo_stub(path: Path) -> Path:
    """A graph named like an Ultralytics export: a backbone node and the ``Detect`` module's."""
    nodes = [
        helper.make_node('Identity', ['images'], ['a'], name='/model.0/conv/Conv'),
        helper.make_node('Identity', ['a'], ['b'], name='/model.1/conv/Conv'),
        helper.make_node('Identity', ['b'], ['c'], name='/model.2/cv/Conv'),
        helper.make_node('Identity', ['c'], ['output0'], name='/model.2/TopK'),
    ]
    graph = helper.make_graph(
        nodes,
        'yolo_stub',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, ['batch', 3, 640, 640])],
        [helper.make_tensor_value_info('output0', TensorProto.FLOAT, ['batch', 300, 6])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    onnx.save(model, str(path))
    return path


class FakeQuantize:
    """``modelopt.onnx.quantization.quantize``: records its call, writes a graph with a Q node."""

    def __init__(self, *, leave_unquantised: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.leave_unquantised = leave_unquantised

    def __call__(self, onnx_path: str, **kwargs: Any) -> None:
        self.calls.append((onnx_path, kwargs))
        model = onnx.load(onnx_path)
        if not self.leave_unquantised:
            model.graph.node.insert(
                0, helper.make_node('QuantizeLinear', ['images'], ['q'], name='q0')
            )
        onnx.save(model, kwargs['output_path'])


def test_the_int8_step_excludes_every_yolo_head_node_and_passes_the_calibration_photos(
    tmp_path: Path,
) -> None:
    graph = _yolo_stub(tmp_path / 'model.fp32.onnx')
    photos = [_photo(tmp_path / f'p{i}.jpg', (80, 40), (255, 0, 0)) for i in range(3)]
    fake = FakeQuantize()
    spec = video_models.MODELS['yolo26_small']

    video_quantize.quantize_int8(
        graph,
        tmp_path / 'model.int8_qdq.onnx',
        name='yolo26_small',
        spec=spec.input,
        fill=spec.pad_fill,
        photos=photos,
        quantize=fake,
    )

    ((path, kwargs),) = fake.calls
    assert path == str(graph)
    assert kwargs['quantize_mode'] == 'int8'
    assert sorted(kwargs['nodes_to_exclude']) == ['/model.2/TopK', '/model.2/cv/Conv']
    assert kwargs['high_precision_dtype'] == 'fp32'
    (data,) = kwargs['calibration_data'].items()
    assert data[0] == 'images'
    assert data[1].shape == (3, 3, 640, 640)
    assert data[1].dtype == np.float32


def test_the_int8_step_excludes_every_node_the_scrfd_end_to_end_graph_appended(
    tmp_path: Path,
) -> None:
    stand_in = importlib.import_module('test_scrfd_end2end')
    scrfd_end2end = importlib.import_module('scrfd_end2end')
    model = scrfd_end2end.append_end2end(stand_in._source())
    # the real graph has one input: the stand-in's stride-tensor inputs become constants
    for tensor in [i for i in model.graph.input if i.name.startswith('raw_')]:
        dims = [1 if d.dim_param else d.dim_value for d in tensor.type.tensor_type.shape.dim]
        model.graph.initializer.append(
            numpy_helper.from_array(np.zeros(dims, np.float32), tensor.name)
        )
        model.graph.input.remove(tensor)
    graph = tmp_path / 'model.fp32.onnx'
    onnx.save(model, str(graph))
    appended = {n.name for n in model.graph.node if n.op_type != 'Identity'}
    photos = [_photo(tmp_path / 'p.jpg', (40, 80), (0, 255, 0))]
    fake = FakeQuantize()
    spec = video_models.MODELS['scrfd_10g']

    video_quantize.quantize_int8(
        graph,
        tmp_path / 'out.onnx',
        name='scrfd_10g',
        spec=spec.input,
        fill=spec.pad_fill,
        photos=photos,
        quantize=fake,
    )

    ((_, kwargs),) = fake.calls
    assert set(kwargs['nodes_to_exclude']) == appended
    assert len(appended) > 20


def test_a_graph_that_came_back_unquantised_is_refused(tmp_path: Path) -> None:
    graph = _yolo_stub(tmp_path / 'model.fp32.onnx')
    spec = video_models.MODELS['yolo26_small']

    with pytest.raises(RuntimeError, match='nothing was quantised'):
        video_quantize.quantize_int8(
            graph,
            tmp_path / 'out.onnx',
            name='yolo26_small',
            spec=spec.input,
            fill=spec.pad_fill,
            photos=[_photo(tmp_path / 'p.jpg', (8, 8), (1, 2, 3))],
            quantize=FakeQuantize(leave_unquantised=True),
        )


def test_a_head_node_whose_weights_were_quantised_is_refused() -> None:
    nodes = [
        helper.make_node('QuantizeLinear', ['w', 's'], ['wq'], name='q'),
        helper.make_node('DequantizeLinear', ['wq', 's'], ['wdq'], name='dq'),
        helper.make_node('Conv', ['x', 'wdq'], ['y'], name='/model.2/cv/Conv'),
    ]
    model = helper.make_model(helper.make_graph(nodes, 'g', [], []))

    with pytest.raises(RuntimeError, match='reads quantised'):
        video_quantize.check_quantised(model, ['/model.2/cv/Conv'])


def test_a_head_node_missing_from_the_quantised_graph_is_refused() -> None:
    nodes = [helper.make_node('QuantizeLinear', ['x', 's'], ['q'], name='q')]
    model = helper.make_model(helper.make_graph(nodes, 'g', [], []))

    with pytest.raises(RuntimeError, match='missing'):
        video_quantize.check_quantised(model, ['/model.2/cv/Conv'])


def test_a_yolo_graph_without_a_detect_module_has_no_head_to_protect(tmp_path: Path) -> None:
    graph = helper.make_graph(
        [helper.make_node('Identity', ['x'], ['y'], name='plain')], 'g', [], []
    )

    with pytest.raises(RuntimeError, match='no head node'):
        video_quantize.head_node_names('yolo26_small', helper.make_model(graph))


def test_the_calibration_set_is_the_people_photos_first_then_the_list_in_order() -> None:
    photos = [Path(f'p{i}') for i in range(6)]

    chosen = video_quantize.calibration_photos(photos, [photos[4], photos[2]], count=4)

    assert chosen == [photos[4], photos[2], photos[0], photos[1]]


def test_a_list_shorter_than_the_calibration_count_is_refused() -> None:
    with pytest.raises(ValueError, match='5 are needed'):
        video_quantize.calibration_photos([Path('a')], [], count=5)


def test_photos_with_a_person_are_found_by_class_id_and_the_scan_stops_at_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = [Path(f'p{i}') for i in range(6)]
    spec = video_models.MODELS['yolo26_small']
    answers = iter([1, 0, 1, 0, 0, 0])  # the class id the fake detector answers per photo
    calls: list[int] = []

    def run(_batch: np.ndarray) -> np.ndarray:
        rows = np.zeros((1, 300, 6), np.float32)
        rows[0, 0, 4], rows[0, 0, 5] = 0.9, next(answers)
        calls.append(1)
        return rows

    monkeypatch.setattr(
        video_quantize, 'preprocess', lambda *_a: np.zeros((3, 640, 640), np.float32)
    )

    found = video_quantize.photos_with_class(run, photos, spec.input, spec.pad_fill, 0, 2)

    assert found == [photos[1], photos[3]]
    assert len(calls) == 4


def test_a_photo_is_letterboxed_centred_for_yolo26_and_top_left_for_scrfd(tmp_path: Path) -> None:
    photo = _photo(tmp_path / 'wide.png', (100, 50), (255, 0, 0))
    yolo, scrfd = video_models.MODELS['yolo26_small'], video_models.MODELS['scrfd_10g']

    centred = video_quantize.preprocess(photo, yolo.input, yolo.pad_fill)
    top_left = video_quantize.preprocess(photo, scrfd.input, scrfd.pad_fill)

    assert centred.shape == top_left.shape == (3, 640, 640)
    # 100 x 50 fits as 640 x 320: centred puts 160 rows of padding above, top-left none.
    assert centred[0, 159, 320] == pytest.approx(114 / 255)
    assert centred[:, 160, 320].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert centred[:, 479, 320].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert centred[0, 480, 320] == pytest.approx(114 / 255)
    # SCRFD: (v - 127.5) / 128 on RGB, zero pixels below the 320 rows of photo
    assert top_left[:, 0, 0].tolist() == pytest.approx([127.5 / 128, -127.5 / 128, -127.5 / 128])
    assert top_left[0, 319, 639] == pytest.approx(127.5 / 128)
    assert top_left[0, 320, 0] == pytest.approx(-127.5 / 128)


def test_a_tall_photo_keeps_scrfds_truncated_fit(tmp_path: Path) -> None:
    photo = _photo(tmp_path / 'tall.png', (30, 100), (255, 255, 255))
    scrfd = video_models.MODELS['scrfd_10g']

    out = video_quantize.preprocess(photo, scrfd.input, scrfd.pad_fill)

    # int(640 / (100 / 30)) = 192 columns of photo, then padding
    assert out[0, 0, 191] == pytest.approx(127.5 / 128)
    assert out[0, 0, 192] == pytest.approx(-127.5 / 128)


@pytest.mark.parametrize(
    ('text', 'expected'),
    [('fp16', ['fp32']), ('fp16,int8', ['fp32', 'int8_qdq']), ('int8', ['fp32', 'int8_qdq'])],
)
def test_precision_words_map_to_the_manifests(text: str, expected: list[str]) -> None:
    assert video_models.parse_precisions(text) == expected


def test_an_unknown_precision_word_is_refused() -> None:
    with pytest.raises(ValueError, match='fp16 and int8'):
        video_models.parse_precisions('fp16,int4')


def test_the_int8_entry_lists_its_calibration_photos_beside_the_manifest(
    folders: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_models.export_yolo26(folders.out, model=FakeYolo(folders.work))
    _yolo_stub(folders.out / 'yolo26_small' / 'model.fp32.onnx')
    photos = [_photo(folders.work / f'p{i}.png', (20, 10), (9, 9, 9)) for i in range(3)]
    monkeypatch.setattr(video_models.metadata, 'version', lambda _name: '0.48.0')
    monkeypatch.setattr(
        video_models, 'calibration_photos', lambda cands, people, count=2: list(cands)[:count]
    )

    entry = video_models.export_int8(folders.out, 'yolo26_small', photos, quantize=FakeQuantize())

    assert (
        folders.out / 'calibration_yolo26_small.txt'
    ).read_text() == f'{photos[0]}\n{photos[1]}\n'
    assert entry['precision'] == 'int8_qdq'
    assert entry['onnx'] == 'yolo26_small/model.int8_qdq.onnx'
    assert entry['labels'] == 'yolo26_small/labels.txt'
    assert entry['sha256'] == sha256_file(folders.out / entry['onnx'])
    assert 'calibration_yolo26_small.txt' in entry['source']
    video_models.write_manifest(folders.out, [entry])


def test_int8_without_a_calibration_list_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / 'video'
    monkeypatch.setattr(
        sys,
        'argv',
        ['video_models.py', '--models', 'yolo26_small', '--precision', 'int8', '--out', str(out)],
    )

    assert video_models.main() == 1
    assert not out.exists()


def test_the_photo_list_is_read_relative_to_its_root(tmp_path: Path) -> None:
    listing = tmp_path / 'coco2k.txt'
    listing.write_text('images/a.jpg\n\nimages/b.jpg\n')

    assert video_models.read_photo_list(listing, Path('/data')) == [
        Path('/data/images/a.jpg'),
        Path('/data/images/b.jpg'),
    ]
    assert video_models.read_photo_list(listing, None) == [
        Path('images/a.jpg'),
        Path('images/b.jpg'),
    ]


def _constant_detector(path: Path, class_id: int) -> Path:
    """A YOLO26-shaped graph whose answer is always one 0.9 row of ``class_id``."""
    rows = np.zeros((1, 300, 6), np.float32)
    rows[0, 0, 4], rows[0, 0, 5] = 0.9, class_id
    graph = helper.make_graph(
        [helper.make_node('Constant', [], ['output0'], value=numpy_helper.from_array(rows))],
        'constant',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, ['batch', 3, 640, 640])],
        [helper.make_tensor_value_info('output0', TensorProto.FLOAT, [1, 300, 6])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize(('class_id', 'found'), [(1, 2), (0, 0)])
def test_people_are_the_labelled_person_class_not_a_fixed_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, class_id: int, found: int
) -> None:
    folder = tmp_path / 'out' / 'yolo26_small'
    folder.mkdir(parents=True)
    _constant_detector(folder / 'model.fp32.onnx', class_id)
    (folder / 'labels.txt').write_text('bicycle\nperson\n')
    photos = [_photo(tmp_path / f'p{i}.png', (16, 16), (5, 5, 5)) for i in range(3)]
    monkeypatch.setattr(video_models, 'CALIBRATION_COUNT', 2)

    people = video_models.people_photos(tmp_path / 'out', photos)

    assert people == photos[:found]
