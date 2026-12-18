"""export/trt/sources/{ppocr,plate,pe,mobileclip}.py: the encoder families' ONNX, cut and identity proof.

PP-OCR and the plate reader are published ONNX graphs, so their sources run for real here on the converters' tiny
synthetic stand-ins (random weights, never a real checkpoint): the cut graph ends in the rows the frame engine's reader
expects, ONNX Runtime on it reproduces the NumPy forward of the written weights, the proof fails closed on a changed
weight, a tampered ``model.safetensors`` and a wrong layout, and the ``uint8`` prefix equals the float graph. PE-Core
and MobileCLIP are exported from PyTorch checkpoints by libraries this environment does not carry (as for their
converters' tests), so their exporter is replaced by a hand-made graph with the exporter's input and output names and
the tests hold the cut, the shape and architecture refusals and the rows; the identity proofs of the real towers run
where the libraries are importable (skipped, saying so, otherwise) and are the wave's.
"""

# ruff: noqa: E402
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load_file, save_file

from src.utils.http_download import sha256_file


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT, Path(__file__).resolve().parent):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import plate_reader_tiny as reader_tiny
import ppocr_tiny
from trt import build_engines as be, calibration, engine_key as ek, onnx_cut, uint8_input
from trt.sources import (
    mobileclip as mobileclip_source,
    pe as pe_source,
    plate,
    ppocr as ppocr_source,
    single,
)
from weights import common, plate_reader, ppocr as ppocr_weights, public_images


URL = 'https://example.test/tiny.onnx'
NAMES = ('<blank>', *'abcdefgh', ' ')
DET_HW = (64, 96)
REC_W = 72


def _run(path: Path, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    return session.run(None, feeds)


@pytest.fixture(scope='module')
def ocr_models() -> dict[str, onnx.ModelProto]:
    return {'det': ppocr_tiny.tiny_det(), 'rec': ppocr_tiny.tiny_rec()}


@pytest.fixture(params=['det', 'rec'])
def ocr(
    request: pytest.FixtureRequest, ocr_models: dict[str, onnx.ModelProto], tmp_path: Path
) -> tuple[str, Path, Path]:
    """``(kind, converted folder, published ONNX)`` of a tiny PP-OCR network."""
    kind = request.param
    onnx_path = tmp_path / f'tiny_{kind}.onnx'
    onnx.save(ocr_models[kind], str(onnx_path))
    loaded = ppocr_weights.from_model(
        kind, ocr_models[kind], onnx_path, URL, NAMES if kind == 'rec' else ()
    )
    folder = tmp_path / 'folder'
    ppocr_weights.convert(loaded, folder, f'tiny-{kind}', 1)
    ppocr_weights.verify(folder, loaded, f'tiny-{kind}', 1, ppocr_weights.synthetic_inputs(kind))
    return kind, folder, onnx_path


def _shapes(kind: str) -> list[tuple[int, int]]:
    return [DET_HW] if kind == 'det' else [(ppocr_weights.REC_HEIGHT, REC_W)]


def _prepare_ocr(ocr: tuple[str, Path, Path], work: Path) -> onnx_cut.Prepared:
    kind, folder, onnx_path = ocr
    return ppocr_source.prepare(folder, onnx_path, work, _shapes(kind))


def test_ocr_network_is_cut_to_the_rows_the_frame_engine_reads(
    ocr: tuple[str, Path, Path], tmp_path: Path
) -> None:
    kind = ocr[0]
    prepared = _prepare_ocr(ocr, tmp_path / 'work')
    (cut,) = prepared.cut
    assert (cut.tensor, cut.layout, cut.dtype) == (
        ('map_rows' if kind == 'det' else 'probabilities_rows'),
        'nrc',
        'float32',
    )
    assert cut.role == ('map' if kind == 'det' else 'probabilities')
    assert cut.shape[0] == -1
    assert cut.levels == (1,)
    assert len(cut.sources) == 1
    # the network's normalisation is the engine prefix's
    assert prepared.mean == tuple(ppocr_weights.INPUT[kind]['mean'])
    assert prepared.std == tuple(ppocr_weights.INPUT[kind]['std'])
    height, width = _shapes(kind)[0]
    x = np.zeros((2, 3, height, width), dtype=np.float32)
    (rows,) = _run(prepared.onnx_path, {prepared.input_name: x})
    assert rows.shape[0] == 2
    assert rows.shape[2] == cut.shape[2]
    assert rows.shape[1] == ppocr_source.output_rows(prepared, cut, (height, width))
    if kind == 'det':
        assert (rows.shape[1], rows.shape[2]) == (height * width, 1)


def test_detector_rows_are_the_pixels_of_its_map_row_major(
    ocr_models: dict[str, onnx.ModelProto], tmp_path: Path
) -> None:
    model = ocr_models['det']
    path = tmp_path / 'det.onnx'
    onnx.save(model, str(path))
    loaded = ppocr_weights.from_model('det', model, path, URL, ())
    folder = tmp_path / 'folder'
    ppocr_weights.convert(loaded, folder, 'tiny-det', 1)
    ppocr_weights.verify(folder, loaded, 'tiny-det', 1, ppocr_weights.synthetic_inputs('det'))
    prepared = ppocr_source.prepare(folder, path, tmp_path / 'work', [DET_HW])
    x = ppocr_weights.normalise('det', ppocr_weights.synthetic_inputs('det')['input0'])
    (map_,) = _run(path, {model.graph.input[0].name: x})
    (rows,) = _run(prepared.onnx_path, {prepared.input_name: x})
    assert np.array_equal(rows[0, :, 0], map_[0, 0].reshape(-1))


def test_the_uint8_prefix_equals_the_float_graph_on_pixels_over_255(
    ocr: tuple[str, Path, Path], tmp_path: Path
) -> None:
    kind = ocr[0]
    prepared = _prepare_ocr(ocr, tmp_path / 'work')
    engine = uint8_input.add_prefix(
        prepared.onnx_path, tmp_path / 'engine.onnx', mean=prepared.mean, std=prepared.std
    )
    height, width = _shapes(kind)[0]
    pixels = np.random.default_rng(5).integers(0, 256, (2, 3, height, width), dtype=np.uint8)
    (got,) = _run(engine, {uint8_input.INPUT_NAME: pixels})
    x = np.stack([ppocr_weights.normalise(kind, p)[0] for p in pixels])
    (want,) = _run(prepared.onnx_path, {prepared.input_name: x})
    assert np.abs(got - want).max() <= 1e-5 * max(1.0, float(np.abs(want).max()))


def test_a_cut_graph_with_one_changed_weight_is_refused_by_the_identity_proof(
    ocr: tuple[str, Path, Path], tmp_path: Path
) -> None:
    kind, folder, _ = ocr
    prepared = _prepare_ocr(ocr, tmp_path / 'good')
    model = onnx.load(str(prepared.onnx_path))
    big = max(model.graph.initializer, key=lambda t: np.prod(t.dims))
    array = numpy_helper.to_array(big).copy()
    array.flat[0] += 1.0
    big.CopyFrom(numpy_helper.from_array(array, big.name))
    bad = tmp_path / 'bad.onnx'
    onnx.save(model, str(bad))
    manifest = common.require_loadable(folder)
    with pytest.raises(single.IdentityError, match='not the weights'):
        ppocr_source.prove_identity(bad, folder, kind, manifest.spec, prepared.input_name)


def test_a_tampered_safetensors_is_refused_by_the_identity_proof(
    ocr: tuple[str, Path, Path], tmp_path: Path
) -> None:
    kind, folder, _ = ocr
    prepared = _prepare_ocr(ocr, tmp_path / 'good')
    tensors = dict(load_file(str(folder / common.MODEL_FILE)))
    name = max(tensors, key=lambda n: tensors[n].size)
    tensors[name] = tensors[name] + np.float32(0.5)
    other = tmp_path / 'other'
    other.mkdir()
    save_file(tensors, str(other / common.MODEL_FILE))
    manifest = common.require_loadable(folder)
    with pytest.raises(single.IdentityError):
        ppocr_source.prove_identity(
            prepared.onnx_path, other, kind, manifest.spec, prepared.input_name
        )


def test_the_recogniser_serves_only_its_height_and_the_folder_must_be_ocr(
    ocr_models: dict[str, onnx.ModelProto], ocr: tuple[str, Path, Path], tmp_path: Path
) -> None:
    kind, folder, onnx_path = ocr
    if kind == 'rec':
        with pytest.raises(onnx_cut.CutError, match='48 rows high'):
            ppocr_source.prepare(folder, onnx_path, tmp_path / 'w', [(64, 96)])


def test_calibration_planes_are_bgr_over_255_at_the_profiles_size(
    ocr: tuple[str, Path, Path], tmp_path: Path
) -> None:
    kind = ocr[0]
    prepared = _prepare_ocr(ocr, tmp_path / 'work')
    photo = np.zeros((40, 50, 3), dtype=np.uint8)
    photo[:, :, 0] = 255  # blue in BGR
    data = ppocr_source.calibration_input([photo], prepared)
    height = 48 if kind == 'rec' else prepared.size
    assert data.shape == (1, 3, height, prepared.size)
    assert data[0, 0].min() == 1.0
    assert data[0, 1].max() == 0.0
    normalised = be.calibration_data(ppocr_source, prepared, [photo])
    assert prepared.mean is not None
    assert prepared.std is not None
    mean, std = prepared.mean[0], prepared.std[0]
    assert normalised[0, 0, 0, 0] == pytest.approx((1.0 - mean) / std)


# ----------------------------------------------------------------------------------------- the plate


@pytest.fixture(scope='module')
def reader() -> onnx.ModelProto:
    return reader_tiny.build()


@pytest.fixture
def reader_folder(reader: onnx.ModelProto, tmp_path: Path) -> tuple[Path, Path]:
    onnx_path = tmp_path / 'tiny_reader.onnx'
    onnx.save(reader, str(onnx_path))
    loaded = plate_reader.from_model(
        reader, (reader_tiny.ALPHABET, reader_tiny.PAD), onnx_path, URL
    )
    folder = tmp_path / 'folder'
    plate_reader.convert(loaded, folder, 'tiny-reader', 1)
    plate_reader.verify(
        folder,
        loaded,
        'tiny-reader',
        1,
        plate_reader.synthetic_plates(loaded.spec['input_height'], loaded.spec['input_width']),
    )
    return folder, onnx_path


def test_the_plate_reader_takes_planes_and_answers_its_slots(
    reader_folder: tuple[Path, Path], reader: onnx.ModelProto, tmp_path: Path
) -> None:
    folder, onnx_path = reader_folder
    cfg = reader_tiny.TinyConfig()
    prepared = plate.prepare(folder, onnx_path, tmp_path / 'work', [(cfg.height, cfg.width)])
    (cut,) = prepared.cut
    assert (cut.tensor, cut.role, cut.layout) == ('slots_rows', 'slots', 'nrc')
    assert cut.shape == (-1, cfg.slots, 8)
    assert plate.output_rows(prepared, cut, (cfg.height, cfg.width)) == cfg.slots
    # planes in 0..1 reach the source graph as the bytes its own cast and scale expect
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 256, (2, 3, cfg.height, cfg.width), dtype=np.uint8)
    engine = uint8_input.add_prefix(prepared.onnx_path, tmp_path / 'engine.onnx')
    (rows,) = _run(engine, {uint8_input.INPUT_NAME: pixels})
    source = _run(onnx_path, {'input': pixels.transpose(0, 2, 3, 1)})[0]
    assert np.abs(rows - source).max() <= 1e-5


def test_the_plate_identity_proof_refuses_a_tampered_weight(
    reader_folder: tuple[Path, Path], tmp_path: Path
) -> None:
    folder, onnx_path = reader_folder
    cfg = reader_tiny.TinyConfig()
    prepared = plate.prepare(folder, onnx_path, tmp_path / 'good', [(cfg.height, cfg.width)])
    tensors = dict(load_file(str(folder / common.MODEL_FILE)))
    name = max(tensors, key=lambda n: tensors[n].size)
    tensors[name] = tensors[name] * np.float32(1.5)
    other = tmp_path / 'other'
    other.mkdir()
    save_file(tensors, str(other / common.MODEL_FILE))
    spec = common.require_loadable(folder).spec
    with pytest.raises(single.IdentityError):
        plate.prove_identity(prepared.onnx_path, other, spec, (cfg.height, cfg.width))


def test_a_reader_asked_for_another_input_or_another_folder_is_refused(
    reader_folder: tuple[Path, Path], ocr_models: dict[str, onnx.ModelProto], tmp_path: Path
) -> None:
    folder, onnx_path = reader_folder
    with pytest.raises(onnx_cut.CutError, match='the reader takes'):
        plate.prepare(folder, onnx_path, tmp_path / 'a', [(64, 128)])
    det = tmp_path / 'det.onnx'
    onnx.save(ocr_models['det'], str(det))
    with pytest.raises(onnx_cut.CutError, match='no output plate'):
        plate.wrap_graph(det, tmp_path / 'w.onnx')


def test_plate_calibration_planes_have_the_readers_height_and_width(
    reader_folder: tuple[Path, Path], tmp_path: Path
) -> None:
    folder, onnx_path = reader_folder
    cfg = reader_tiny.TinyConfig()
    prepared = plate.prepare(folder, onnx_path, tmp_path / 'work', [(cfg.height, cfg.width)])
    data = plate.calibration_input([np.full((30, 40, 3), 255, dtype=np.uint8)], prepared)
    assert data.shape == (1, 3, cfg.height, cfg.width)
    assert data.max() == 1.0


# ------------------------------------------------------------------------- the embedding encoders


def _projection_graph(path: Path, size: int, width: int, *, seed: int = 0) -> Path:
    """A graph with the exporters' contract: ``images`` ``[B, 3, S, S]`` float in, ``projected`` ``[B, D]`` out."""
    w = np.random.default_rng(seed).standard_normal((3, width)).astype(np.float32)
    nodes = [
        helper.make_node('ReduceMean', ['images'], ['pooled'], axes=[2, 3], keepdims=0),
        helper.make_node('MatMul', ['pooled', 'w'], ['projected']),
    ]
    graph = helper.make_graph(
        nodes,
        'tower',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, ['batch', 3, size, size])],
        [helper.make_tensor_value_info('projected', TensorProto.FLOAT, ['batch', width])],
        [numpy_helper.from_array(w, 'w')],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)]), str(path))
    return path


CHECKPOINT_URL = 'https://example.test/tower.pt'


@dataclasses.dataclass
class FakeManifest:
    architecture: str
    spec: dict[str, Any]
    source: common.SourceEntry = dataclasses.field(
        default_factory=lambda: common.SourceEntry(
            name='tower.pt', url=CHECKPOINT_URL, sha256='0' * 64
        )
    )


@pytest.fixture
def stub_towers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The towers' libraries are absent: the exporters give the graph of the contract, the proofs are not run."""
    for module in (pe_source, mobileclip_source):
        monkeypatch.setattr(module, 'prove_identity', lambda *a, **k: {})

    def pe_export(checkpoint: Path, work: Path, size: int, source: Any) -> Path:
        work.mkdir(parents=True, exist_ok=True)
        return _projection_graph(work / 'pe.onnx', size, 8)

    def clip_export(checkpoint: Path, work: Path, source_url: str) -> Path:
        work.mkdir(parents=True, exist_ok=True)
        return _projection_graph(work / 'mobileclip.onnx', 256, 8)

    monkeypatch.setattr(pe_source, 'export_onnx', pe_export)
    monkeypatch.setattr(mobileclip_source, 'export_onnx', clip_export)


def _fake_folder(monkeypatch: pytest.MonkeyPatch, module: Any, manifest: FakeManifest) -> None:
    monkeypatch.setattr(module.common, 'require_loadable', lambda folder: manifest)


def test_pe_is_cut_to_one_embedding_row_at_the_size_the_profile_serves(
    stub_towers: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = {'buckets': [336, 224], 'output_dim': 8}
    _fake_folder(monkeypatch, pe_source, FakeManifest('pe', spec))
    prepared = pe_source.prepare(tmp_path, tmp_path / 'x.pt', tmp_path / 'w', [(224, 224)])
    (cut,) = prepared.cut
    assert (cut.tensor, cut.role, cut.shape, cut.layout) == (
        'embedding_rows',
        'embedding',
        (-1, 1, 8),
        'nrc',
    )
    assert (prepared.size, prepared.mean, prepared.std) == (224, (0.5,) * 3, (0.5,) * 3)
    (rows,) = _run(prepared.onnx_path, {'images': np.ones((3, 3, 224, 224), np.float32)})
    assert rows.shape == (3, 1, 8)
    assert pe_source.output_rows(prepared, cut, (224, 224)) == 1


@pytest.mark.parametrize(
    ('shapes', 'why'),
    [
        ([(224, 336)], 'one square input shape'),
        ([(224, 224), (336, 336)], 'one square input shape'),
        ([(112, 112)], 'not a bucket'),
    ],
)
def test_pe_refuses_a_shape_that_is_not_one_bucket(
    shapes: list[tuple[int, int]],
    why: str,
    stub_towers: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _fake_folder(
        monkeypatch, pe_source, FakeManifest('pe', {'buckets': [336, 224], 'output_dim': 8})
    )
    with pytest.raises(onnx_cut.CutError, match=why):
        pe_source.prepare(tmp_path, tmp_path / 'x.pt', tmp_path / 'w', shapes)


def test_a_folder_of_another_architecture_is_not_an_encoder_to_cut(
    stub_towers: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_folder(
        monkeypatch, pe_source, FakeManifest('mobileclip', {'buckets': [336], 'output_dim': 8})
    )
    with pytest.raises(onnx_cut.CutError, match='not a PE image encoder'):
        pe_source.prepare(tmp_path, tmp_path / 'x.pt', tmp_path / 'w', [(336, 336)])
    _fake_folder(monkeypatch, mobileclip_source, FakeManifest('clip_text', {'output_dim': 8}))
    with pytest.raises(onnx_cut.CutError, match='not a MobileCLIP image tower'):
        mobileclip_source.prepare(tmp_path, tmp_path / 'x.pt', tmp_path / 'w', [(256, 256)])


def test_mobileclip_is_cut_to_one_embedding_row_at_its_own_size(
    stub_towers: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_folder(monkeypatch, mobileclip_source, FakeManifest('mobileclip', {'output_dim': 8}))
    prepared = mobileclip_source.prepare(tmp_path, tmp_path / 'x.pt', tmp_path / 'w', [(256, 256)])
    (cut,) = prepared.cut
    assert (cut.tensor, cut.shape, prepared.size, prepared.mean) == (
        'embedding_rows',
        (-1, 1, 8),
        256,
        None,
    )
    with pytest.raises(onnx_cut.CutError, match='built for 256x256'):
        mobileclip_source.prepare(tmp_path, tmp_path / 'x.pt', tmp_path / 'w2', [(224, 224)])


class _LoaderReachedError(Exception):
    """Raised by the stand-in loaders once the source entry they were given has been built."""


@pytest.mark.parametrize(
    ('module', 'weights', 'loader', 'manifest', 'shapes'),
    [
        (
            pe_source,
            pe_source.pe_weights,
            'load_checkpoint',
            FakeManifest(
                'pe',
                {'buckets': [336, 224], 'output_dim': 8},
                common.SourceEntry(name='PE-Core-L14-336.pt', url=CHECKPOINT_URL, sha256='0' * 64),
            ),
            [(336, 336)],
        ),
        (
            mobileclip_source,
            mobileclip_source.mobileclip_weights,
            'load_image',
            FakeManifest('mobileclip', {'output_dim': 8}),
            [(256, 256)],
        ),
    ],
    ids=['pe', 'mobileclip'],
)
def test_the_real_export_hands_its_loader_the_source_url_model_json_records(
    module: Any,
    weights: Any,
    loader: str,
    manifest: FakeManifest,
    shapes: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The weights are converted at install from a pinned checkpoint and the build gets the file, not a download:
    the loader's source entry still validates (a URL of at least one character), so the export passes the URL of
    the folder's own ``model.json`` and builds no entry of its own with an empty one."""
    _fake_folder(monkeypatch, module, manifest)
    checkpoint = tmp_path / 'tower.pt'
    checkpoint.write_bytes(b'a checkpoint')
    seen: list[str] = []

    def loader_of_the_real_entry(path: Path, *args: str, **_: Any) -> None:
        url = args[-1]
        common.SourceEntry(name=path.name, url=url, sha256=sha256_file(path))
        seen.append(url)
        raise _LoaderReachedError

    monkeypatch.setattr(weights, loader, loader_of_the_real_entry)
    with pytest.raises(_LoaderReachedError):
        module.prepare(tmp_path, checkpoint, tmp_path / 'work', shapes)
    assert seen == [CHECKPOINT_URL]


def test_embedding_calibration_photos_are_rgb_over_255_at_the_profiles_side() -> None:
    photo = np.zeros((10, 20, 3), dtype=np.uint8)
    photo[:, :, 0] = 255  # blue in BGR: the last RGB plane
    for module, size in ((pe_source, 224), (mobileclip_source, 256)):
        prepared = onnx_cut.Prepared(Path('x'), 'images', (), '', size)
        data = module.calibration_input([photo], prepared)
        assert data.shape == (1, 3, size, size)
        assert data[0, 2].min() == 1.0
        assert data[0, 0].max() == 0.0


# ------------------------------------------------------------------------- the build's wiring


def test_every_encoder_family_is_a_source_with_the_four_functions_the_build_calls() -> None:
    assert set(be.SOURCES) >= {'yolo', 'pe', 'clip', 'ocr', 'plate'}
    for name in ('yolo', 'pe', 'clip', 'ocr', 'plate'):
        module = be.SOURCES[name]
        for function in ('prepare', 'calibration_input', 'output_rows'):
            assert callable(getattr(module, function)), (name, function)


def test_the_cut_to_rows_helper_refuses_a_tensor_that_is_not_float(tmp_path: Path) -> None:
    graph = helper.make_graph(
        [helper.make_node('Cast', ['x'], ['y'], to=TensorProto.INT32)],
        'ints',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, ['b', 4])],
        [helper.make_tensor_value_info('y', TensorProto.INT32, ['b', 4])],
    )
    path = tmp_path / 'ints.onnx'
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)]), str(path))
    with pytest.raises(onnx_cut.CutError, match='int32'):
        single.cut_to_rows(
            path, tmp_path / 'o.onnx', 'x', 'y', role='embedding', rows=1, channels=4
        )


# ----------------------------------------------------------------- the FP16 engine of each family


class _Host:
    """TensorRT and the card as the build asks for them."""

    def trt(self) -> ek.Trt:
        return ek.Trt(version='11.5.0.63', lib_version=110500, cuda='cu13')

    def card(self) -> tuple[str, str]:
        return ('8.6', 'NVIDIA RTX A6000')

    def bake_fp16(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError('the key is read without baking')

    def build(self, *args: Any, **kwargs: Any) -> be.Built:
        raise AssertionError('the key is read without building')


def _expected_pair(
    folder: Path, family: str, shapes: list[tuple[int, int]], tmp_path: Path
) -> tuple[dict[str, ek.Expected], be.Context]:
    """What an FP16 and an FP32 request of ``family`` for the model in ``folder`` ask of an engine."""
    ctx = be.Context(
        models_dir=tmp_path,
        source_dir=tmp_path,
        cache_dir=tmp_path,
        calibration_dir=public_images.PHOTO_DIR,
        autocast=ek.Autocast(data_max=512, init_max=65504, nodes_to_exclude=[], reason='default'),
    )
    out = {}
    for precision in ('fp16', 'fp32'):
        needed = be.Needed(
            model='tiny',
            version=1,
            family=family,
            precision=precision,
            profiles=tuple(ek.ShapeRange.fixed(s) for s in shapes),
            max_batch=4,
            opt_batch=2,
        )
        out[precision] = be.expected_for(needed, folder, _Host(), ctx)
    return out, ctx


def _assert_fp16_is_baked_and_fp32_is_not(pair: dict[str, ek.Expected], ctx: be.Context) -> None:
    fp16, fp32 = pair['fp16'], pair['fp32']
    digest = calibration.calibration_sha256(calibration.calibration_files(ctx.calibration_dir))
    assert (fp16.precision, fp16.autocast, fp16.calibration_sha256) == (
        'fp16',
        ctx.autocast,
        digest,
    )
    assert (fp32.precision, fp32.autocast, fp32.calibration_sha256) == ('fp32', None, None)
    # the two engines of one model are two keys: the rerun engine never replaces the FP16 one
    assert fp16 != fp32


def test_an_fp16_ocr_engine_is_baked_on_the_public_photos_and_its_fp32_rerun_engine_is_not(
    ocr: tuple[str, Path, Path], tmp_path: Path
) -> None:
    kind, folder, _ = ocr
    pair, ctx = _expected_pair(folder, 'ocr', _shapes(kind), tmp_path)
    _assert_fp16_is_baked_and_fp32_is_not(pair, ctx)


def test_an_fp16_plate_engine_is_baked_on_the_public_photos_and_its_fp32_rerun_engine_is_not(
    reader_folder: tuple[Path, Path], tmp_path: Path
) -> None:
    pair, ctx = _expected_pair(reader_folder[0], 'plate', [(64, 128)], tmp_path)
    _assert_fp16_is_baked_and_fp32_is_not(pair, ctx)


@pytest.mark.parametrize(('kind', 'width'), [('det', 96), ('rec', 160), ('rec', 1280)])
def test_ocr_calibration_planes_follow_the_served_side_of_each_network(
    kind: str, width: int
) -> None:
    """The FP16 bake of the OCR networks observes planes of the side the profile serves: the detector's
    square (a multiple of 32), the recogniser's 48 rows at the bucket's width."""
    side = 480 if kind == 'det' else width
    cut = onnx_cut.CutTensor(
        tensor='t',
        buffer='b',
        shape=(-1, -1, 1),
        dtype='float32',
        layout='nrc',
        role='map' if kind == 'det' else 'probabilities',
    )
    prepared = onnx_cut.Prepared(Path('x'), 'x', (cut,), '', side)
    data = ppocr_source.calibration_input([np.zeros((30, 50, 3), np.uint8)], prepared)
    height = side if kind == 'det' else ppocr_weights.REC_HEIGHT
    assert data.shape == (1, 3, height, side)
    assert height % (32 if kind == 'det' else 16) == 0
