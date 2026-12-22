"""export/trt/sources/faces.py: the face networks' ONNX cut, its row layout and the identity proof (plan 09
sections 3.2 and 4.1, card T6).

The graphs are the tiny synthetic stand-ins of ``face_tiny`` (the published exports' node order, operators and
attributes, random weights), converted by the real converters. Nothing here needs TensorRT, a GPU or a real
checkpoint.

What is held: the SCRFD cut ends in the layout the ``rust`` executor's program writes (``[batch][cells][anchors
* 15]``: per cell the scores, the box distances and the keypoints, levels one after another), proved against the
converter's NumPy forward of ``model.safetensors``; the ArcFace cut is one row of the raw embedding; both
engines read ``uint8`` planes and scale them as their source graph does; a graph of other weights builds no
engine.
"""

# ruff: noqa: E402
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT, Path(__file__).resolve().parent):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import face_tiny as tiny
from test_build_engines import FakeBackend
from trt import (
    backend as bk,
    build_engines as be,
    engine_cache as ecache,
    engine_key as ek,
    onnx_cut,
    uint8_input,
)
from trt.sources import faces as faces_source
from weights import arcface, common, public_images, scrfd


if TYPE_CHECKING:
    from collections.abc import Sequence

URL = 'https://example.test/tiny.onnx'
STRIDES = (8, 16, 32)
SHAPES = [(64, 64)]  # the profiles' shapes, which the face graphs (free in them) do not read
SCRFD_SIZE = 64  # the identity proof's side for the tiny detector (the manifest says 640)


def _images(size: int, count: int = 2, seed: int = 4) -> dict[str, np.ndarray]:
    """Structured uint8 images (gradients and noise), so every stage has non-trivial values."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    out = {}
    for i in range(count):
        planes = [
            127 + 120 * np.sin((xx + 3 * i) / (4.0 + c)) * np.cos((yy + i) / (5.0 + c))
            for c in range(3)
        ]
        noise = rng.integers(-20, 21, (3, size, size))
        out[f'img{i}'] = np.clip(np.stack(planes) + noise, 0, 255).astype(np.uint8)[None]
    return out


def _run(path: Path, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
    return ort.InferenceSession(str(path), providers=['CPUExecutionProvider']).run(None, feed)


def _scrfd_folder(root: Path, *, batched: bool, seed: int = 5, name: str = 'scrfd') -> Path:
    """A converted tiny detector in ``root/models/<name>/1`` and its source graph in ``root/source``."""
    model = tiny.build_scrfd(tiny.ScrfdConfig(seed=seed), batched=batched)
    source = root / 'source' / f'{name}.onnx'
    source.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(source))
    src = scrfd.load_source(source, URL)
    folder = root / 'models' / name / '1'
    scrfd.convert(src, folder, name, 1)
    scrfd.verify(folder, src, name, 1, _images(SCRFD_SIZE))
    return folder


def _arcface_folder(root: Path, name: str = 'arcface') -> Path:
    model = tiny.build_arcface()
    source = root / 'source' / f'{name}.onnx'
    source.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(source))
    src = arcface.load_source(source, URL)
    folder = root / 'models' / name / '1'
    arcface.convert(src, folder, name, 1)
    arcface.verify(folder, src, name, 1, _images(32))
    return folder


@pytest.fixture(scope='module', params=[False, True], ids=['original', 'batched'])
def scrfd_case(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _scrfd_folder(tmp_path_factory.mktemp('scrfd'), batched=request.param)


@pytest.fixture(scope='module')
def arcface_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _arcface_folder(tmp_path_factory.mktemp('arcface'))


def _source_of(folder: Path) -> Path:
    return folder.parents[2] / 'source' / f'{folder.parent.name}.onnx'


def _prepare_scrfd(folder: Path, work: Path) -> faces_source.Prepared:
    return faces_source.prepare(folder, _source_of(folder), work, SHAPES, identity_size=SCRFD_SIZE)


def _cells(heads: dict[str, np.ndarray], anchors: int = 2) -> np.ndarray:
    """The rows the ``rust`` executor's program writes: per cell the scores, the box distances and the
    keypoints of its anchors, the three levels one after another."""
    levels = []
    for stride in STRIDES:
        parts = [
            heads[f'{key}_{stride}'].reshape(heads[f'score_{stride}'].shape[0], -1, anchors * per)
            for key, per in (('score', 1), ('bbox', 4), ('kps', 10))
        ]
        levels.append(np.concatenate(parts, axis=2))
    return np.concatenate(levels, axis=1)


# ------------------------------------------------------------------------------------------- SCRFD


def test_the_detector_engine_has_one_output_of_cells_in_the_layout_the_program_writes(
    scrfd_case: Path, tmp_path: Path
) -> None:
    prepared = _prepare_scrfd(scrfd_case, tmp_path)
    (cut,) = prepared.cut
    assert (cut.tensor, cut.role, cut.layout, cut.dtype) == ('cells', 'cells', 'nrc', 'float32')
    assert cut.shape == (-1, -1, 30)
    assert cut.levels == STRIDES
    assert [s.split('_')[0] for s in cut.sources] == ['score', 'bbox', 'kps'] * 3
    assert [int(s.split('_')[1]) for s in cut.sources] == [8, 8, 8, 16, 16, 16, 32, 32, 32]
    assert prepared.size == 640  # the manifest's own size, which the calibration letterboxes to
    cut_graph = onnx.load(str(prepared.onnx_path)).graph
    assert [o.name for o in cut_graph.output] == ['cells']
    assert onnx_cut.TAIL_OPERATORS.isdisjoint(n.op_type for n in cut_graph.node)


def test_the_detector_cut_is_the_nine_heads_at_any_batch_and_any_input_shape(
    scrfd_case: Path, tmp_path: Path
) -> None:
    prepared = _prepare_scrfd(scrfd_case, tmp_path)
    source = onnx.load(str(_source_of(scrfd_case)))
    for batch, (height, width) in [(1, (64, 64)), (3, (64, 96)), (2, (96, 64))]:
        x = np.random.default_rng(batch).random((batch, 3, height, width), dtype=np.float32) - 0.5
        (cells,) = _run(prepared.onnx_path, {prepared.input_name: x})
        assert cells.shape == (batch, sum((height // s) * (width // s) for s in STRIDES), 30)
        if batch == 1 and (height, width) == (64, 64):
            reference = _reference_heads(source, x)
            np.testing.assert_allclose(cells, _cells(reference), rtol=1e-5, atol=1e-6)


def _reference_heads(source: onnx.ModelProto, x: np.ndarray) -> dict[str, np.ndarray]:
    """The nine heads of the source graph, batched or not, by ONNX Runtime on its own input."""
    outputs = [o.name for o in source.graph.output]
    graph_input = next(
        i.name
        for i in source.graph.input
        if i.name not in {t.name for t in source.graph.initializer}
    )
    session = ort.InferenceSession(source.SerializeToString(), providers=['CPUExecutionProvider'])
    got = session.run(None, {graph_input: x})
    named = {}
    for stride, order in zip(STRIDES, range(3), strict=True):
        for kind, base in (('score', 0), ('bbox', 3), ('kps', 6)):
            named[f'{kind}_{stride}'] = (
                got[base + order][None] if got[0].ndim == 2 else got[base + order]
            )
    assert len(outputs) == 9
    return named


def test_a_graph_of_other_weights_builds_no_engine(scrfd_case: Path, tmp_path: Path) -> None:
    other = _scrfd_folder(tmp_path / 'other', batched=True, seed=11, name='other')
    with pytest.raises(faces_source.IdentityError, match='not the weights'):
        faces_source.prepare(
            scrfd_case, _source_of(other), tmp_path / 'work', SHAPES, identity_size=SCRFD_SIZE
        )


def test_the_identity_proof_reads_the_level_order_from_the_cut_it_checks(
    scrfd_case: Path, tmp_path: Path
) -> None:
    prepared = _prepare_scrfd(scrfd_case, tmp_path)
    (cut,) = prepared.cut
    swapped = [type(cut)(**{**cut.__dict__, 'levels': tuple(reversed(cut.levels))})]
    with pytest.raises(faces_source.IdentityError):
        faces_source.prove_identity(prepared.onnx_path, swapped, scrfd_case, SCRFD_SIZE)


def test_the_detector_engine_reads_uint8_planes_and_scales_them_as_its_source_does(
    scrfd_case: Path, tmp_path: Path
) -> None:
    prepared = _prepare_scrfd(scrfd_case, tmp_path)
    engine = uint8_input.add_prefix(
        prepared.onnx_path, tmp_path / 'engine.onnx', mean=prepared.mean, std=prepared.std
    )
    image = _images(SCRFD_SIZE, 1)['img0']
    (from_bytes,) = _run(engine, {uint8_input.INPUT_NAME: image})
    scaled = ((image.astype(np.float32) - 127.5) / 128.0).astype(np.float32)
    (from_floats,) = _run(prepared.onnx_path, {prepared.input_name: scaled})
    np.testing.assert_allclose(from_bytes, from_floats, rtol=1e-4, atol=1e-5)


# ------------------------------------------------------------------------------------------ ArcFace


def test_the_recogniser_engine_has_one_row_of_the_raw_embedding(
    arcface_case: Path, tmp_path: Path
) -> None:
    prepared = faces_source.prepare(arcface_case, _source_of(arcface_case), tmp_path, SHAPES)
    (cut,) = prepared.cut
    assert (cut.tensor, cut.role, cut.layout) == ('embedding', 'embedding', 'nrc')
    assert cut.shape == (-1, 1, 12)
    # one level whose stride is the input's side: (32 / 32) * (32 / 32) = one row
    assert cut.levels == (32,)
    assert cut.sources == ('output',)
    assert prepared.size == 32
    image = _images(32, 2)['img1']
    scaled = ((image.astype(np.float32) - 127.5) / 127.5).astype(np.float32)
    (rows,) = _run(prepared.onnx_path, {prepared.input_name: np.concatenate([scaled, scaled])})
    assert rows.shape == (2, 1, 12)
    tensors = common.require_loadable(arcface_case)
    assert tensors.architecture == 'iresnet'
    engine = uint8_input.add_prefix(
        prepared.onnx_path, tmp_path / 'engine.onnx', mean=prepared.mean, std=prepared.std
    )
    (from_bytes,) = _run(engine, {uint8_input.INPUT_NAME: image})
    np.testing.assert_allclose(from_bytes, rows[:1], rtol=1e-4, atol=1e-4)


def test_a_recogniser_of_other_weights_builds_no_engine(arcface_case: Path, tmp_path: Path) -> None:
    other = _arcface_folder(tmp_path / 'other', 'other')
    source = _source_of(other)
    model = onnx.load(str(source))
    for init in model.graph.initializer:
        if init.name == model.graph.node[0].input[1]:  # the stem's weights
            init.raw_data = (np.frombuffer(init.raw_data, np.float32) * 1.5).tobytes()
    onnx.save(model, str(source))
    with pytest.raises(faces_source.IdentityError, match='not the weights'):
        faces_source.prepare(arcface_case, source, tmp_path / 'work', SHAPES)


# ----------------------------------------------------------------------------------- the build


def test_a_network_that_is_neither_face_network_is_refused(tmp_path: Path) -> None:
    folder = _scrfd_folder(tmp_path, batched=True)
    manifest = folder / common.MANIFEST_FILE
    manifest.write_text(
        manifest.read_text().replace('"architecture": "scrfd"', '"architecture": "pe"')
    )
    with pytest.raises(onnx_cut.CutError):
        faces_source.prepare(folder, _source_of(folder), tmp_path / 'work', SHAPES)


def test_the_calibration_photos_are_in_the_domain_of_the_source_graph() -> None:
    rng = np.random.default_rng(3)
    photos = [rng.integers(0, 256, (90, 120, 3), dtype=np.uint8) for _ in range(3)]
    detector = faces_source.scrfd_calibration(photos, 64)
    assert detector.shape == (3, 3, 64, 64)
    assert detector.dtype == np.float32
    assert detector.min() >= -1.0
    assert detector.max() <= 1.0
    recogniser = faces_source.arcface_calibration(photos, 32)
    assert recogniser.shape == (3, 3, 32, 32)
    assert recogniser.dtype == np.float32
    assert recogniser.min() >= -1.0
    assert recogniser.max() <= 1.0
    # an aligned face fills the frame: the crop is the photo's middle square, not a letterbox with bars
    flat = [np.full((40, 100, 3), 200, np.uint8)]
    assert faces_source.arcface_calibration(flat, 8).min() > 0.5


# ------------------------------------------------------------------------------- the install's build

DETECTOR, RECOGNISER = 'scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8'


def _everywhere(shapes: dict[str, list[int]]) -> bk.Resolved:
    """A context that resolves the same output shapes at every shape of the range (a size the shape does not set)."""
    return bk.Resolved(at_min=shapes, at_opt=shapes, at_max=shapes)


class _RowsBackend(FakeBackend):
    """``FakeBackend`` whose contexts resolve the recogniser's one row as TensorRT would."""

    @staticmethod
    def resolved(graph: Any, profiles: Sequence[bk.Profile]) -> list[bk.Resolved]:
        if graph.output[0].name == 'embedding':
            return [
                _everywhere(
                    {
                        'embedding': [
                            p.max_batch,
                            1,
                            graph.output[0].type.tensor_type.shape.dim[2].dim_value,
                        ]
                    }
                )
                for p in profiles
            ]
        return FakeBackend.resolved(graph, profiles)


@pytest.fixture
def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> be.Context:
    """``models/<served name>/1`` of both tiny networks and their pinned source names in ``pytorch_models``."""
    models, sources = tmp_path / 'models', tmp_path / 'pytorch_models'
    sources.mkdir()
    detector = _scrfd_folder(tmp_path / DETECTOR, batched=False, name=DETECTOR)
    recogniser = _arcface_folder(tmp_path / RECOGNISER, RECOGNISER)
    for served, source_name, made in (
        (DETECTOR, 'scrfd_10g_bnkps.onnx', detector),
        (RECOGNISER, 'arcface_w600k_r50.onnx', recogniser),
    ):
        shutil.copytree(made, models / served / '1')
        shutil.copy(_source_of(made), sources / source_name)
    # the tiny networks are small: the identity proof runs on 64 and 32 pixel sides
    real = faces_source.prepare
    monkeypatch.setattr(
        faces_source,
        'prepare',
        lambda folder, checkpoint, work, shapes: real(
            folder,
            checkpoint,
            work,
            shapes,
            identity_size=SCRFD_SIZE if 'scrfd' in folder.parent.name else None,
        ),
    )
    return be.Context(
        models_dir=models,
        source_dir=sources,
        cache_dir=tmp_path / 'cache',
        calibration_dir=public_images.PHOTO_DIR,
        autocast=ek.Autocast(data_max=512, init_max=65504, nodes_to_exclude=[], reason='default'),
    )


def _need(model: str, shapes: tuple[tuple[int, int], ...]) -> be.Needed:
    return be.Needed(
        model=model,
        version=1,
        family='faces',
        precision='fp16',
        profiles=tuple(ek.ShapeRange.fixed(s) for s in shapes),
        max_batch=4,
        opt_batch=2,
    )


def test_the_detector_engine_is_baked_on_its_own_input_domain_prefixed_and_recorded(
    install: be.Context,
) -> None:
    backend = _RowsBackend()
    needed = _need(DETECTOR, ((64, 64), (64, 96)))
    folder = be.build_one(needed, install, backend).folder
    # the calibration is in the source graph's domain, at the manifest's own side
    (bake,) = backend.bakes
    (data,) = bake['calibration'].values()
    assert data.shape[1:] == (3, 640, 640)
    assert data.min() >= -1.0
    assert data.max() <= 1.0
    engine = ek.read_engine_json(folder)
    (out,) = engine.io.outputs
    assert (out.name, out.role, out.levels, out.shape[2]) == ('cells', 'cells', [8, 16, 32], 30)
    assert engine.family == 'faces'
    assert [(p.shape_max, p.outputs[0].shape) for p in engine.profiles] == [
        ([64, 64], [4, 64 + 16 + 4, 30]),
        ([64, 96], [4, 96 + 24 + 6, 30]),
    ]
    # the plan is the engine graph: planar bytes in, the source's own scaling in front of the network
    graph = onnx.load_from_string((folder / ek.ENGINE_PLAN).read_bytes()[len(b'PLAN') :])
    assert graph.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8
    scaling = [n for n in graph.graph.node if n.op_type in {'Sub', 'Div'}]
    assert scaling, 'the prefix scales the bytes'


def test_the_recogniser_engine_is_one_row_per_image(install: be.Context) -> None:
    backend = _RowsBackend()
    folder = be.build_one(_need(RECOGNISER, ((32, 32),)), install, backend).folder
    (out,) = ek.read_engine_json(folder).io.outputs
    assert (out.name, out.role, out.levels, out.shape) == (
        'embedding',
        'embedding',
        [32],
        [-1, 1, 12],
    )
    (bake,) = backend.bakes
    (data,) = bake['calibration'].values()
    assert data.shape[1:] == (3, 32, 32)

    # an engine of another row count than its record says is refused, not recorded
    class _Wrong(_RowsBackend):
        @staticmethod
        def resolved(_graph: Any, profiles: Sequence[bk.Profile]) -> list[bk.Resolved]:
            return [_everywhere({'embedding': [p.max_batch, 2, 12]}) for p in profiles]

    rebuild = ecache.PreparedCache(
        install.cache_dir / ecache.PREPARED_DIR, fresh=True
    )  # not the kept engine
    with pytest.raises(be.BuildError, match='expected'):
        be.build_one(_need(RECOGNISER, ((32, 32),)), install, _Wrong(), rebuild)
