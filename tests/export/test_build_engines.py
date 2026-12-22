"""export/trt/build_engines.py: what an install builds, where it places it and when it rebuilds.

TensorRT and ModelOpt are replaced by a fake backend that records its calls and returns a plan made from the
graph it was given; everything else is real: the tiny synthetic detector is converted, exported to ONNX with
Ultralytics, cut, proved against the NumPy forward, given the ``uint8`` prefix and keyed. A real engine build is
the lane's one allowed card run, not a unit test.
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import pytest

from src.utils.http_download import sha256_file


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import (
    backend as bk,
    build_engines as be,
    calibration,
    engine_cache as ecache,
    engine_folders as folders,
    engine_key as ek,
)
from trt.sources import yolo as yolo_source
from weights import common, public_images, yolo
from yolo_tiny import SIZE, save as _save, synthetic as _synthetic


if TYPE_CHECKING:
    from collections.abc import Sequence

PHOTOS = public_images.PHOTO_DIR  # the two bundled photos: for tests only
MODEL = 'yolo26_small_trt'  # the recipe that names ``yolo26s.pt`` as its source
CARD = ('8.6', 'NVIDIA RTX A6000')


class FakeBackend:
    """TensorRT and ModelOpt as a recorder: the plan is the engine graph's bytes behind a marker."""

    def __init__(
        self, version: str = '11.5.0.63', card: tuple[str, str] = CARD, lib_version: int = 110500
    ) -> None:
        self.version, self._card, self.lib_version = version, card, lib_version
        self.bakes: list[dict[str, Any]] = []
        self.builds: list[dict[str, Any]] = []
        self.fail: BaseException | None = None
        self.fail_once = False

    def trt(self) -> ek.Trt:
        return ek.Trt(version=self.version, lib_version=self.lib_version, cuda='cu13')

    def card(self) -> tuple[str, str]:
        return self._card

    def bake_fp16(
        self,
        onnx_in: Path,
        onnx_out: Path,
        calibration: dict[str, np.ndarray],
        autocast: ek.Autocast,
    ) -> None:
        self.bakes.append({'calibration': calibration, 'autocast': autocast})
        shutil.copy(onnx_in, onnx_out)

    def build(
        self,
        onnx_path: Path,
        profiles: Sequence[bk.Profile],
        *,
        tf32: bool,
        optimization_level: int,
        timing_cache: Path,
    ) -> be.Built:
        if self.fail:
            failure, self.fail = self.fail, None if self.fail_once else self.fail
            raise failure
        graph = onnx.load(str(onnx_path)).graph
        self.builds.append(
            {
                'profiles': list(profiles),
                'tf32': tf32,
                'level': optimization_level,
                'cache': timing_cache,
            }
        )

        def tensor(value: Any, dtype: str) -> ek.IoTensor:
            dims = [
                d.dim_value if d.HasField('dim_value') else -1
                for d in value.type.tensor_type.shape.dim
            ]
            return ek.IoTensor(name=value.name, dtype=dtype, shape=dims)

        return be.Built(
            plan=b'PLAN' + onnx_path.read_bytes(),
            inputs=[tensor(i, 'uint8') for i in graph.input],
            outputs=[tensor(o, 'float32') for o in graph.output],
            device_memory_bytes=[1000 * (i + 1) for i in range(len(profiles))],
            weights_bytes=4096,
            resolved=self.resolved(graph, profiles),
        )

    @staticmethod
    def resolved(graph: Any, profiles: Sequence[bk.Profile]) -> list[bk.Resolved]:
        """What a context would say at the range's three shapes, at the largest batch: the rows of the three
        levels of a detector, strides 8, 16, 32."""

        def at(profile: bk.Profile, shape: tuple[int, int]) -> dict[str, list[int]]:
            rows = sum((shape[0] // s) * (shape[1] // s) for s in (8, 16, 32))
            return {
                o.name: [profile.max_batch, rows, o.type.tensor_type.shape.dim[2].dim_value]
                for o in graph.output
            }

        return [
            bk.Resolved(
                at_min=at(p, p.shapes.min), at_opt=at(p, p.shapes.opt), at_max=at(p, p.shapes.max)
            )
            for p in profiles
        ]


def _images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    blocks = {i: rng.random((1, 3, 8, 8), dtype=np.float32) ** i for i in (1, 2)}
    return {
        f'img{i}': np.kron(b, np.ones((1, 1, SIZE // 8, SIZE // 8), np.float32))
        for i, b in blocks.items()
    }


@pytest.fixture(scope='module')
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``models/yolo26_small_trt/1`` and ``pytorch_models/yolo26s.pt`` of a tiny synthetic YOLO26."""
    root = tmp_path_factory.mktemp('install')
    checkpoint = root / 'pytorch_models' / 'yolo26s.pt'
    checkpoint.parent.mkdir()
    _save(_synthetic('yolo26n.yaml'), checkpoint)
    src = yolo.load_pt(checkpoint, 'https://example.test/synthetic.pt')
    folder = root / 'models' / MODEL / '1'
    yolo.convert(src, folder, MODEL, 1)
    yolo.verify(folder, src, MODEL, 1, _images())
    return root


_REAL_EXPORT = yolo_source.export_onnx


@pytest.fixture(autouse=True)
def _one_export(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """The Ultralytics export is real once per module; later builds copy its file."""

    def export(checkpoint: Path, work: Path, size: int) -> Path:
        store = tmp_path_factory.getbasetemp() / 'onnx_cache' / f'{checkpoint.stat().st_size}.onnx'
        if not store.exists():
            store.parent.mkdir(exist_ok=True)
            shutil.copy(_REAL_EXPORT(checkpoint, work, size), store)
        work.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(store, work / 'export.onnx'))

    monkeypatch.setattr(yolo_source, 'export_onnx', export)


@pytest.fixture
def ctx(tiny: Path, tmp_path: Path) -> be.Context:
    shutil.copytree(tiny / 'models', tmp_path / 'models')
    shutil.copytree(tiny / 'pytorch_models', tmp_path / 'pytorch_models')
    return be.Context(
        models_dir=tmp_path / 'models',
        source_dir=tmp_path / 'pytorch_models',
        cache_dir=tmp_path / 'cache',
        calibration_dir=PHOTOS,
        autocast=ek.Autocast(data_max=512, init_max=65504, nodes_to_exclude=[], reason='default'),
    )


def need(precision: str = 'fp16', **kw: Any) -> be.Needed:
    return be.Needed(
        model=MODEL,
        version=1,
        family='yolo',
        precision=precision,
        profiles=kw.get('profiles', (ek.ShapeRange.fixed((64, 64)), ek.ShapeRange.fixed((32, 64)))),
        max_batch=kw.get('max_batch', 8),
        opt_batch=kw.get('opt_batch', 4),
        required=kw.get('required', False),
    )


def line_of(needed: be.Needed, **change: Any) -> str:
    """The request line the frame engine prints for ``needed``, with fields replaced by ``change``."""
    body: dict[str, Any] = {
        'model': needed.model,
        'version': needed.version,
        'family': needed.family,
        'precision': needed.precision,
        'profiles': [
            {'min': list(r.min), 'opt': list(r.opt), 'max': list(r.max)} for r in needed.profiles
        ],
        'max_batch': needed.max_batch,
        'opt_batch': needed.opt_batch,
        'required': needed.required,
    }
    return json.dumps({**body, **change})


def engines(ctx: be.Context) -> list[Path]:
    trt_dir = ctx.trt_dir(need())
    return sorted(p for p in trt_dir.iterdir()) if trt_dir.is_dir() else []


# --------------------------------------------------------------------------------------- building


def test_an_fp16_engine_is_baked_prefixed_built_and_keyed(ctx: be.Context) -> None:
    backend = FakeBackend()
    folder = be.build_one(need(), ctx, backend).folder
    engine = ek.read_engine_json(folder)
    assert folder.name == ek.key_name(engine)
    assert sorted(p.name for p in folder.iterdir()) == ['engine.json', 'engine.plan']
    assert engine.build.precision == 'fp16'
    assert engine.build.autocast == ctx.autocast
    assert engine.build.tf32
    assert engine.build.optimization_level == be.OPTIMIZATION_LEVEL
    assert engine.build.tool == be.tool_digest()
    assert engine.trt.version == '11.5.0.63'
    assert (engine.card.compute_capability, engine.card.name) == CARD
    # the bake saw the public photos at the model's own size, in 0..1
    (bake,) = backend.bakes
    (data,) = bake['calibration'].values()
    assert data.shape == (2, 3, SIZE, SIZE)
    assert data.min() >= 0.0
    assert data.max() <= 1.0
    # the engine takes planar uint8 named images and ends in the two row buffers of the three levels
    assert [(i.name, i.dtype) for i in engine.io.inputs] == [('images', 'uint8')]
    assert [o.name for o in engine.io.outputs] == [c.tensor for c in engine.cut]
    assert [c.buffer for c in engine.cut] == ['box', 'cls']
    assert [
        (p.shape_min, p.shape_opt, p.shape_max, p.min, p.opt, p.max) for p in engine.profiles
    ] == [
        ([64, 64], [64, 64], [64, 64], 1, 4, 8),
        ([32, 64], [32, 64], [32, 64], 1, 4, 8),
    ]
    assert [p.device_memory_bytes for p in engine.profiles] == [1000, 2000]
    assert engine.weights_bytes == 4096
    plan = (folder / 'engine.plan').read_bytes()
    assert (engine.plan_sha256, engine.plan_bytes) == (
        __import__('hashlib').sha256(plan).hexdigest(),
        len(plan),
    )
    assert backend.builds[0]['cache'] == ctx.cache_dir / 'tensorrt_timing' / '8.6_11.5.0.63.cache'


def test_io_holds_what_the_engine_reports_and_each_profile_what_a_context_resolves(
    ctx: be.Context,
) -> None:
    engine = ek.read_engine_json(be.build_one(need(), ctx, FakeBackend()).folder)
    assert all(o.shape[0] == -1 for o in engine.io.outputs)  # the engine's own view: batch is free
    # shapes 64x64 and 32x64: the rows are the anchors of strides 8, 16, 32 at the profile's shape, at its
    # largest batch: 64 + 16 + 4 and 32 + 8 + 2
    assert [[o.shape for o in p.outputs] for p in engine.profiles] == [
        [[8, 84, 4], [8, 84, 2]],
        [[8, 42, 4], [8, 42, 2]],
    ]


RANGE = ek.ShapeRange(min=(32, 64), opt=(64, 64), max=(96, 64))


def test_a_range_profile_is_built_with_its_three_shapes_and_recorded_at_the_largest(
    ctx: be.Context,
) -> None:
    backend = FakeBackend()
    folder = be.build_one(need(profiles=(RANGE,)), ctx, backend).folder
    (built,) = backend.builds[0]['profiles']
    assert (built.shapes, built.min_batch, built.opt_batch, built.max_batch) == (RANGE, 1, 4, 8)
    engine = ek.read_engine_json(folder)
    (profile,) = engine.profiles
    assert (profile.shape_min, profile.shape_opt, profile.shape_max) == (
        [32, 64],
        [64, 64],
        [96, 64],
    )
    # the rows recorded are the ones at shape_max and the largest batch: 12 * 8 + 6 * 4 + 3 * 2
    assert [o.shape for o in profile.outputs] == [[8, 126, 4], [8, 126, 2]]
    want = be.expected_for(need(profiles=(RANGE,)), folder.parents[1], backend, ctx)
    assert ek.check_engine(folder, want).model == MODEL


@pytest.mark.parametrize('point', ['at_min', 'at_opt', 'at_max'])
def test_an_output_that_is_wrong_at_any_of_a_ranges_three_shapes_is_refused(
    ctx: be.Context, point: str
) -> None:
    class Baked(FakeBackend):
        def build(self, *args: Any, **kw: Any) -> be.Built:
            built = super().build(*args, **kw)
            (resolved,) = built.resolved
            wrong = {name: [8, 7, shape[2]] for name, shape in getattr(resolved, point).items()}
            return dataclasses.replace(
                built, resolved=[dataclasses.replace(resolved, **{point: wrong})]
            )

    with pytest.raises(be.BuildError, match='resolves to') as refused:
        be.build_one(need(profiles=(RANGE,)), ctx, Baked())
    shape = {'at_min': '32x64', 'at_opt': '64x64', 'at_max': '96x64'}[point]
    assert f'at {shape}' in str(refused.value)
    assert engines(ctx) == []


def test_a_graph_that_fixes_a_side_cannot_serve_a_range(tmp_path: Path) -> None:
    def graph(height: int | str, width: int | str) -> Path:
        info = onnx.helper.make_tensor_value_info(
            'images', onnx.TensorProto.UINT8, ['n', 3, height, width]
        )
        out = onnx.helper.make_tensor_value_info(
            'y', onnx.TensorProto.UINT8, ['n', 3, height, width]
        )
        model = onnx.helper.make_model(
            onnx.helper.make_graph(
                [onnx.helper.make_node('Identity', ['images'], ['y'])], 'g', [info], [out]
            )
        )
        path = tmp_path / f'g_{height}_{width}.onnx'
        onnx.save(model, str(path))
        return path

    ranged, fixed = need(profiles=(RANGE,)), need(profiles=(ek.ShapeRange.fixed((64, 64)),))
    be.require_free_sides(graph('h', 'w'), ranged)
    be.require_free_sides(graph(64, 64), fixed)
    with pytest.raises(be.BuildError, match='fixes its input height') as refused:
        be.require_free_sides(graph(64, 'w'), ranged)
    assert MODEL in str(refused.value)
    wide = need(profiles=(ek.ShapeRange(min=(64, 32), opt=(64, 64), max=(64, 96)),))
    with pytest.raises(be.BuildError, match='fixes its input width'):
        be.require_free_sides(graph('h', 64), wide)
    # a side the range holds constant (width 64 at all three shapes) may be fixed in the graph
    be.require_free_sides(graph('h', 64), ranged)


def test_an_output_that_keeps_one_profiles_size_in_another_is_refused(ctx: be.Context) -> None:
    class Baked(FakeBackend):
        def build(self, *args: Any, **kw: Any) -> be.Built:
            built = super().build(*args, **kw)
            first = built.resolved[0]
            return dataclasses.replace(built, resolved=[first, first])

    with pytest.raises(be.BuildError, match='resolves to'):
        be.build_one(
            need(profiles=(ek.ShapeRange.fixed((64, 64)), ek.ShapeRange.fixed((96, 64)))),
            ctx,
            Baked(),
        )
    assert engines(ctx) == []


def test_the_built_engine_passes_the_checks_it_will_meet(ctx: be.Context) -> None:
    backend = FakeBackend()
    folder = be.build_one(need(), ctx, backend).folder
    want = be.expected_for(need(), folder.parents[1], backend, ctx)
    assert ek.check_engine(folder, want).model == MODEL
    assert ek.verdict(folder.parent, want).current == folder


def test_an_fp32_engine_has_no_bake_and_no_calibration(ctx: be.Context) -> None:
    backend = FakeBackend()
    engine = ek.read_engine_json(be.build_one(need('fp32'), ctx, backend).folder)
    assert backend.bakes == []
    assert (engine.build.precision, engine.build.autocast, engine.build.calibration_sha256) == (
        'fp32',
        None,
        None,
    )
    assert backend.builds[0]['tf32']


def test_a_strict_fp32_engine_is_never_taken_for_a_product_engine(ctx: be.Context) -> None:
    backend = FakeBackend()
    strict = be.Context(**{**ctx.__dict__, 'tf32': False})
    folder = be.build_one(need('fp32'), strict, backend).folder
    assert backend.builds[0]['tf32'] is False
    product = be.expected_for(need('fp32'), folder.parents[1], backend, ctx)
    with pytest.raises(ek.EngineRefusalError) as refusal:
        ek.check_engine(folder, product)
    assert refusal.value.field == 'build.tf32'


def test_a_named_calibration_set_is_digested_and_a_changed_set_makes_the_engine_stale(
    ctx: be.Context, tmp_path: Path
) -> None:
    backend = FakeBackend()
    first = ek.read_engine_json(be.build_one(need(), ctx, backend).folder)
    photos = tmp_path / 'photos'
    photos.mkdir()
    shutil.copy(next(iter(PHOTOS.glob('*.jpg'))), photos / 'a.jpg')
    named = be.Context(**{**ctx.__dict__, 'calibration_dir': photos})
    lines, _ = be.run([need()], named, backend, check_only=True)
    assert lines[0]['status'] == 'stale'
    assert 'build.calibration_sha256' in lines[0]['reason']
    lines, whole = be.run([need()], named, backend)
    assert whole
    assert lines[0]['status'] == 'built'
    second = max((ek.read_engine_json(p) for p in engines(ctx)), key=lambda e: e.built_at)
    assert first.build.calibration_sha256 != second.build.calibration_sha256
    assert second.build.calibration_sha256 == calibration.calibration_sha256(
        calibration.calibration_files(photos)
    )


def test_a_changed_autocast_setting_makes_the_engine_stale(ctx: be.Context) -> None:
    backend = FakeBackend()
    be.run([need()], ctx, backend)
    changed = be.Context(
        **{
            **ctx.__dict__,
            'autocast': ek.Autocast(
                data_max=65504, init_max=65504, nodes_to_exclude=[], reason='box maps'
            ),
        }
    )
    lines, _ = be.run([need()], changed, backend, check_only=True)
    assert lines[0]['status'] == 'stale'
    assert 'build.autocast' in lines[0]['reason']


def test_the_install_default_is_the_64_pinned_photos_and_fails_closed_without_them(
    ctx: be.Context, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = calibration.pinned_photos()
    assert len(rows) == 64
    assert len({name for name, _ in rows}) == 64
    assert all(len(digest) == 64 and int(digest, 16) >= 0 for _, digest in rows)
    licences = {
        line.split('\t')[3]
        for line in calibration.PHOTO_LIST.read_text().splitlines()
        if line and not line.startswith('#')
    }
    assert licences == {'4'}  # COCO licence id 4: CC BY 2.0
    monkeypatch.setattr(calibration, 'DEFAULT_DIR', tmp_path / 'not_fetched')
    default = be.Context(**{**ctx.__dict__, 'calibration_dir': None})
    lines, whole = be.run([need()], default, FakeBackend())
    assert not whole
    assert lines[0]['status'] == 'failed'
    assert 'CalibrationError' in lines[0]['reason']
    assert 'is missing' in lines[0]['reason']
    # a photo that is not the pinned bytes is refused too
    fetched = tmp_path / 'fetched'
    fetched.mkdir()
    (fetched / rows[0][0]).write_bytes(b'not the photo')
    monkeypatch.setattr(calibration, 'DEFAULT_DIR', fetched)
    with pytest.raises(calibration.CalibrationError, match='SHA-256 is not'):
        calibration.default_files()


def test_a_changed_autocast_setting_is_recorded_with_its_reason(ctx: be.Context) -> None:
    changed = be.Context(
        **{
            **ctx.__dict__,
            'autocast': ek.Autocast(
                data_max=65504, init_max=65504, nodes_to_exclude=[], reason='box maps exceed 512'
            ),
        }
    )
    engine = ek.read_engine_json(be.build_one(need(), changed, FakeBackend()).folder)
    assert engine.build.autocast is not None
    assert (engine.build.autocast.data_max, engine.build.autocast.reason) == (
        65504,
        'box maps exceed 512',
    )


def test_a_family_that_names_nodes_bakes_with_them_kept_in_fp32(
    ctx: be.Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(yolo_source, 'AUTOCAST_EXCLUDE', ('.*/Add$',), raising=False)
    monkeypatch.setattr(yolo_source, 'AUTOCAST_EXCLUDE_WHY', 'a test rule', raising=False)
    backend = FakeBackend()
    engine = ek.read_engine_json(be.build_one(need(), ctx, backend).folder)
    (bake,) = backend.bakes
    assert bake['autocast'].nodes_to_exclude == ['.*/Add$']
    assert engine.build.autocast == bake['autocast']
    assert bake['autocast'].reason == 'a test rule'
    assert bake['autocast'].data_max == ctx.autocast.data_max


def test_a_family_rule_is_added_to_the_install_setting_and_changes_the_key(
    ctx: be.Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend()
    be.run([need()], ctx, backend)
    monkeypatch.setattr(yolo_source, 'AUTOCAST_EXCLUDE', ('.*/Add$',), raising=False)
    monkeypatch.setattr(yolo_source, 'AUTOCAST_EXCLUDE_WHY', 'a test rule', raising=False)
    lines, _ = be.run([need()], ctx, backend, check_only=True)
    assert lines[0]['status'] == 'stale'
    assert 'build.autocast' in lines[0]['reason']
    kept = be.Context(
        **{
            **ctx.__dict__,
            'autocast': ek.Autocast(
                data_max=65504, init_max=65504, nodes_to_exclude=['.*/Mul$'], reason='box maps'
            ),
        }
    )
    mixed = be.autocast_for(need(), kept)
    assert mixed.nodes_to_exclude == ['.*/Mul$', '.*/Add$']
    assert mixed.reason == 'box maps; a test rule'


def test_a_family_without_a_rule_keeps_the_install_setting_untouched(ctx: be.Context) -> None:
    assert be.autocast_for(need(), ctx) is ctx.autocast


def test_the_pe_rule_keeps_the_patch_embedding_and_the_mlp_output_projection_in_fp32() -> None:
    from trt.sources import pe

    # ModelOpt AutoCast matches a pattern with re.match (nodeclassifier, DisabledNodeNameRegex)
    def hit(name: str) -> bool:
        return any(re.match(rule, name) for rule in pe.AUTOCAST_EXCLUDE)

    assert hit('/model/conv1/Conv')
    assert hit('/model/transformer/resblocks.0/mlp/c_proj/MatMul')
    assert hit('/model/transformer/resblocks.23/mlp/c_proj/MatMul')
    for kept in (
        '/model/transformer/resblocks.5/mlp/c_fc/MatMul',
        '/model/transformer/resblocks.5/mlp/c_proj/Add',
        '/model/transformer/resblocks.5/attn/MatMul',
        '/model/transformer/resblocks.5/attn/MatMul_3',
        '/model/transformer/resblocks.5/ln_1/LayerNormalization',
        '/model/Add',
    ):
        assert not hit(kept), kept
    assert pe.AUTOCAST_EXCLUDE_WHY


# ------------------------------------------------------------------------------------- refusals


def test_a_failed_build_leaves_nothing_behind(ctx: be.Context) -> None:
    backend = FakeBackend()
    backend.fail = be.BuildError('the builder returned no plan')
    with pytest.raises(be.BuildError, match='no plan'):
        be.build_one(need(), ctx, backend)
    assert engines(ctx) == []


def test_an_interrupted_build_leaves_no_scratch_folder_and_no_engine(ctx: be.Context) -> None:
    backend = FakeBackend()
    backend.fail = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        be.build_one(need(), ctx, backend)
    assert engines(ctx) == []


def test_a_checkpoint_that_is_not_the_one_converted_is_refused(ctx: be.Context) -> None:
    (ctx.source_dir / 'yolo26s.pt').write_bytes(b'another file')
    with pytest.raises(be.BuildError, match='is not the'):
        be.build_one(need(), ctx, FakeBackend())
    assert engines(ctx) == []


def test_a_missing_checkpoint_and_an_unknown_recipe_are_refused(
    ctx: be.Context, tmp_path: Path
) -> None:
    empty = be.Context(**{**ctx.__dict__, 'source_dir': tmp_path / 'none'})
    with pytest.raises(be.BuildError, match='not in'):
        be.build_one(need(), empty, FakeBackend())
    with pytest.raises(be.BuildError, match='no recipe'):
        be.source_checkpoint('no_such_model', tmp_path / 'none', ctx.source_dir, 'a' * 64)


def _copy_model(
    ctx: be.Context,
    name: str,
    url: str | None = None,
    *,
    keep: str | None = '.pt',
    required: bool = False,
) -> be.Needed:
    """The test model again under ``name``, its manifest naming the source ``url`` (as a promote records it), with
    its checkpoint kept beside the weights as ``source<keep>`` (none when ``keep`` is ``None``), as
    ``model_folder.keep_source`` leaves a promoted or uploaded model."""
    folder = ctx.models_dir / name / '1'
    shutil.copytree(ctx.models_dir / MODEL / '1', folder)
    manifest = common.load_manifest(folder)
    source = manifest.source if url is None else manifest.source.model_copy(update={'url': url})
    common.store_manifest(folder, manifest.model_copy(update={'name': name, 'source': source}))
    if keep is not None:
        shutil.copy(ctx.source_dir / 'yolo26s.pt', folder / f'source{keep}')
    return dataclasses.replace(need('fp32', required=required), model=name)


@pytest.mark.parametrize('url', ['training-run:weights', 'upload:mine', 'upgrade:mine'])
def test_a_model_made_on_the_install_is_built_from_its_kept_checkpoint_like_a_product_model(
    ctx: be.Context, url: str
) -> None:
    """Owner decision 18 Dec: a promoted or uploaded model gets its engine through the product's own build. RR11
    install-trt: the model the acceptance run promoted (acc-r3__acc_acc_r3) failed the engines group with "no
    recipe names its source"; a stopgap then skipped such models, leaving them without an engine."""
    (ctx.source_dir / 'yolo26s.pt').rename(
        ctx.source_dir / 'moved.pt'
    )  # the recipe's file plays no part
    shutil.copy(ctx.source_dir / 'moved.pt', ctx.source_dir / 'yolo26s.pt')
    promoted = _copy_model(ctx, 'acc-r3__acc_acc_r3', url)
    (ctx.source_dir / 'yolo26s.pt').unlink()

    lines, whole = be.run([promoted], ctx, FakeBackend())

    assert whole, lines
    assert [line['status'] for line in lines] == ['built']
    trt_dir = ctx.trt_dir(promoted)
    [engine] = [p for p in trt_dir.iterdir() if not p.name.startswith('.')]
    record = json.loads((engine / ek.ENGINE_JSON).read_text())
    assert record['model'] == 'acc-r3__acc_acc_r3'
    assert record['source_sha256'] == sha256_file(trt_dir.parent / 'source.pt')
    ek.check_engine(engine, be.expected_for(promoted, trt_dir.parent, FakeBackend(), ctx))


@pytest.mark.parametrize('suffix', ['.pt', '.onnx'])
def test_the_kept_checkpoint_is_the_source_and_must_be_the_file_converted(
    tmp_path: Path, suffix: str
) -> None:
    (tmp_path / f'source{suffix}').write_bytes(b'the users detector')
    digest = sha256_file(tmp_path / f'source{suffix}')
    assert (
        be.source_checkpoint('mine', tmp_path, tmp_path / 'none', digest)
        == tmp_path / f'source{suffix}'
    )
    with pytest.raises(be.BuildError, match='is not the'):
        be.source_checkpoint('mine', tmp_path, tmp_path / 'none', 'b' * 64)


@pytest.mark.parametrize(
    ('url', 'how'),
    [
        ('training-run:weights', 'promote the run again'),
        ('upload:mine', 'upload its weights again'),
        ('upgrade:mine', 'upload its weights again'),
    ],
)
def test_a_users_model_whose_source_is_gone_fails_naming_the_file_and_how_to_make_it_again(
    ctx: be.Context, url: str, how: str
) -> None:
    gone = _copy_model(ctx, 'mine', url, keep=None, required=True)

    lines, whole = be.run([need('fp32'), gone], ctx, FakeBackend())

    assert not whole, 'the settings require the engine (tensorrt): the run fails'
    assert [line['status'] for line in lines] == ['built', 'failed']
    reason = lines[1]['reason']
    assert str(ctx.models_dir / 'mine' / '1' / 'source') + '.pt' in reason
    assert url in reason
    assert how in reason
    assert not any((ctx.models_dir / 'mine' / '1' / be.TRT_DIR).glob('[!.]*'))


def test_a_users_engine_auto_only_prefers_fails_its_line_but_not_the_run(ctx: be.Context) -> None:
    """Under ``auto`` the frame engine serves the model on rust without the engine: the failure is named (the
    installer warns), and a re-run or repair of the install does not fail for it."""
    gone = _copy_model(ctx, 'mine', 'upload:mine', keep=None, required=False)

    lines, whole = be.run([gone], ctx, FakeBackend())

    assert whole, lines
    assert lines[0]['status'] == 'failed'
    assert lines[0]['reason'].endswith('the auto executor serves this model on rust')


def test_a_product_models_failure_fails_the_run_even_under_auto(ctx: be.Context) -> None:
    backend = FakeBackend()
    backend.fail = be.BuildError('the builder returned no plan')
    lines, whole = be.run([need('fp32', required=False)], ctx, backend)
    assert not whole
    assert lines[0]['status'] == 'failed'
    assert 'serves this model on rust' not in lines[0]['reason']


def test_a_supplied_models_missing_source_says_where_to_put_it(tmp_path: Path) -> None:
    # the plate detector is the project's own: no publisher, so "run the weights step" cannot fetch it
    with pytest.raises(be.BuildError) as refused:
        be.source_checkpoint('plate_detector', tmp_path / '1', tmp_path, 'a' * 64)
    text = str(refused.value)
    assert str(tmp_path / 'plate_detector' / 'plate_detector.pt') in text
    assert 'plate_detector.onnx' in text
    assert 'not published' in text
    assert 'models install --only plate_detector' in text


@pytest.mark.parametrize('name', ['plate_detector.pt', 'plate_detector.onnx'])
def test_a_supplied_models_file_is_its_source_checkpoint(tmp_path: Path, name: str) -> None:
    folder = tmp_path / 'plate_detector'
    folder.mkdir()
    (folder / name).write_bytes(b'the users detector')
    digest = sha256_file(folder / name)
    assert be.source_checkpoint('plate_detector', tmp_path / '1', tmp_path, digest) == folder / name
    with pytest.raises(be.BuildError, match='is not the'):
        be.source_checkpoint('plate_detector', tmp_path / '1', tmp_path, 'b' * 64)


def test_a_cut_graph_that_does_not_carry_the_weights_builds_no_engine(
    ctx: be.Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: Any, **_kw: Any) -> None:
        raise yolo_source.IdentityError('planted')

    monkeypatch.setattr(yolo_source, 'prove_identity', refuse)
    lines, whole = be.run([need()], ctx, FakeBackend())
    assert not whole
    assert lines[0]['status'] == 'failed'
    assert 'planted' in lines[0]['reason']
    assert engines(ctx) == []


def test_an_engine_whose_outputs_are_not_the_cut_is_refused(ctx: be.Context) -> None:
    class Wrong(FakeBackend):
        def build(self, *args: Any, **kw: Any) -> be.Built:
            built = super().build(*args, **kw)
            return be.Built(
                built.plan,
                built.inputs,
                [ek.IoTensor(name='other', dtype='float32', shape=[1])],
                built.device_memory_bytes,
                built.weights_bytes,
                built.resolved,
            )

    with pytest.raises(be.BuildError, match='are not the cut'):
        be.build_one(need(), ctx, Wrong())
    assert engines(ctx) == []


FIXED_LINE = {'min': [64, 64], 'opt': [64, 64], 'max': [64, 64]}


@pytest.mark.parametrize(
    'line',
    [
        '{not json',
        '{"model": "m"}',
        line_of(need(), precision='int8'),
        line_of(need(), profiles=[]),
        line_of(need(), profiles=[FIXED_LINE, FIXED_LINE]),
        line_of(need(), opt_batch=99),
        line_of(need(), family='nonesuch'),
        line_of(need(), profiles=[{'min': [64, 64], 'opt': [32, 64], 'max': [96, 64]}]),
        json.dumps({**json.loads(line_of(need())), 'shapes': [[64, 64]]}),
    ],
)
def test_a_request_that_is_not_an_engine_is_refused(line: str) -> None:
    with pytest.raises(be.BuildError):
        be.parse_needed(line)


def test_a_request_line_round_trips() -> None:
    assert be.parse_needed(line_of(need()) + '\n\n') == [need()]
    ranged = need(profiles=(ek.ShapeRange(min=(32, 64), opt=(64, 64), max=(96, 64)),))
    assert be.parse_needed(line_of(ranged)) == [ranged]


# --------------------------------------------------------------------------- idempotence and prune


def test_a_second_run_builds_nothing(ctx: be.Context) -> None:
    backend = FakeBackend()
    first, whole = be.run([need(), need('fp32')], ctx, backend)
    assert whole
    assert [line['status'] for line in first] == ['built', 'built']
    second, whole = be.run([need(), need('fp32')], ctx, backend)
    assert whole
    assert [line['status'] for line in second] == ['current', 'current']
    assert len(backend.builds) == 2
    assert [line['key'] for line in second] == [line['key'] for line in first]


def test_both_precisions_of_a_model_share_one_export_and_proof(
    ctx: be.Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    real = yolo_source.prepare

    def counted(*args: Any, **kw: Any) -> Any:
        calls.append(args[0])
        return real(*args, **kw)

    monkeypatch.setattr(yolo_source, 'prepare', counted)
    lines, whole = be.run([need(), need('fp32')], ctx, FakeBackend())
    assert whole
    assert [line['status'] for line in lines] == ['built', 'built']
    assert len(calls) == 1
    assert [p.name for p in ctx.trt_dir(need()).iterdir() if p.name.startswith('.')] == []


def test_check_with_rebuild_reports_a_current_engine_as_current(ctx: be.Context) -> None:
    backend = FakeBackend()
    be.run([need()], ctx, backend)
    lines, whole = be.run([need()], ctx, backend, check_only=True, rebuild=True)
    assert whole
    assert lines[0]['status'] == 'current'
    assert len(backend.builds) == 1


def test_check_only_reports_missing_and_builds_nothing(ctx: be.Context) -> None:
    backend = FakeBackend()
    lines, whole = be.run([need()], ctx, backend, check_only=True)
    assert not whole
    assert lines[0]['status'] == 'missing'
    assert backend.builds == []
    be.run([need()], ctx, backend)
    lines, whole = be.run([need()], ctx, backend, check_only=True)
    assert whole
    assert lines[0]['status'] == 'current'


def test_a_converted_model_changed_since_makes_the_engine_stale_and_it_is_replaced(
    ctx: be.Context,
) -> None:
    backend = FakeBackend()
    be.run([need()], ctx, backend)
    manifest = ctx.models_dir / MODEL / '1' / common.MANIFEST_FILE
    manifest.write_text(manifest.read_text() + '\n')
    lines, _ = be.run([need()], ctx, backend, check_only=True)
    assert lines[0]['status'] == 'stale'
    assert 'model_json_sha256' in lines[0]['reason']
    lines, whole = be.run([need()], ctx, backend)
    assert whole
    # model.json is no input of the plan: the model cache's engine is copied, recording the new hash
    assert lines[0]['status'] == 'reused'
    assert len(backend.builds) == 1
    (only,) = engines(ctx)  # the same key: the old folder was replaced, not kept beside it
    assert ek.read_engine_json(only).model_json_sha256 == sha256_file(manifest)


def test_another_trt_build_gets_its_own_key_and_prune_removes_the_old_one(ctx: be.Context) -> None:
    old = FakeBackend(version='11.4.0.106')
    be.run([need()], ctx, old)
    new = FakeBackend()
    lines, _ = be.run([need()], ctx, new, prune_after=True)
    assert lines[0]['status'] == 'built'
    assert lines[1]['status'] == 'pruned'
    (kept,) = engines(ctx)
    assert ek.read_engine_json(kept).trt.version == '11.5.0.63'


def test_prune_keeps_another_cards_engine_unless_told_and_removes_scratch_and_broken(
    ctx: be.Context,
) -> None:
    be.run([need()], ctx, FakeBackend(card=('8.9', 'NVIDIA GeForce RTX 4090')))
    be.run([need()], ctx, FakeBackend())
    trt_dir = ctx.trt_dir(need())
    left = trt_dir / '.tmp-4194999-1-left-behind'  # its builder is gone
    left.mkdir()
    os.utime(left, (time.time() - 7200,) * 2)
    (trt_dir / 'deadbeefdeadbeef').mkdir()
    lines, _ = be.run([need()], ctx, FakeBackend(), prune_after=True)
    pruned = {Path(line['path']).name for line in lines if line['status'] == 'pruned'}
    assert pruned == {left.name, 'deadbeefdeadbeef'}
    assert len(engines(ctx)) == 2
    lines, _ = be.run([need()], ctx, FakeBackend(), prune_after=True, drop_other_cards=True)
    assert sum(line['status'] == 'pruned' for line in lines) == 1
    (kept,) = engines(ctx)
    assert ek.read_engine_json(kept).card.name == CARD[1]


def test_prune_keeps_each_precision_that_is_needed(ctx: be.Context) -> None:
    backend = FakeBackend()
    lines, _ = be.run([need(), need('fp32')], ctx, backend, prune_after=True)
    assert [line['status'] for line in lines] == ['built', 'built']
    assert len(engines(ctx)) == 2


def test_a_tampered_engine_is_rebuilt_not_trusted(ctx: be.Context) -> None:
    backend = FakeBackend()
    first = be.build_one(need(), ctx, backend).folder
    (first / 'engine.plan').write_bytes(b'tampered')
    lines, whole = be.run([need()], ctx, backend)
    assert whole
    assert lines[0]['status'] == 'reused'  # replaced by the whole copy the model cache holds
    assert len(backend.builds) == 1
    (only,) = engines(ctx)
    assert ek.check_engine(only, be.expected_for(need(), only.parents[1], backend, ctx))


def _work(trt_dir: Path, plan: str, text: str = '{}') -> Path:
    work = trt_dir / '.tmp-1-2-work'
    work.mkdir(parents=True)
    work.chmod(0o700)
    (work / 'engine.json').write_text(text)
    (work / 'engine.plan').write_text(plan)
    return work


def test_place_replaces_an_engine_of_the_same_key_whole(tmp_path: Path) -> None:
    trt_dir = tmp_path / 'trt'
    (trt_dir / 'k').mkdir(parents=True)
    (trt_dir / 'k' / 'engine.plan').write_text('old plan')
    (trt_dir / 'k' / 'old').write_text('old')
    target = folders.place(_work(trt_dir, 'new plan'), trt_dir, 'k')
    assert sorted(p.name for p in target.iterdir()) == ['engine.json', 'engine.plan']
    assert (target / 'engine.plan').read_text() == 'new plan'
    assert sorted(p.name for p in trt_dir.iterdir()) == ['k']


def test_place_publishes_a_folder_anyone_can_read(tmp_path: Path) -> None:
    trt_dir = tmp_path / 'trt'
    trt_dir.mkdir()
    target = folders.place(_work(trt_dir, 'plan'), trt_dir, 'k')
    assert target.stat().st_mode & 0o777 == 0o755
    assert {(target / n).stat().st_mode & 0o777 for n in ('engine.json', 'engine.plan')} == {0o644}


def test_place_keeps_the_plan_it_already_has_and_replaces_only_engine_json(tmp_path: Path) -> None:
    trt_dir = tmp_path / 'trt'
    (trt_dir / 'k').mkdir(parents=True)
    (trt_dir / 'k' / 'engine.plan').write_text('same plan')
    (trt_dir / 'k' / 'engine.json').write_text('{"built_at": "old"}')
    inode = (trt_dir / 'k' / 'engine.plan').stat().st_ino
    target = folders.place(_work(trt_dir, 'same plan', '{"built_at": "new"}'), trt_dir, 'k')
    assert target.joinpath('engine.json').read_text() == '{"built_at": "new"}'
    assert target.joinpath('engine.plan').stat().st_ino == inode
    assert sorted(p.name for p in trt_dir.iterdir()) == ['k']


# ------------------------------------------------------------------- scratch folders and prune


def test_a_scratch_folder_names_its_owner_and_a_live_one_is_not_pruned(ctx: be.Context) -> None:
    prefix = folders.scratch_prefix()
    pid = os.getpid()
    assert prefix == f'.tmp-{pid}-{folders.process_start(pid)}-'
    assert folders.process_start(pid) is not None
    trt_dir = ctx.trt_dir(need())
    trt_dir.mkdir(parents=True)
    mine = trt_dir / f'{prefix}running'
    mine.mkdir()
    old = time.time() - 3 * 3600
    os.utime(mine, (old, old))  # old, but its builder (this process) is alive
    assert folders.scratch_in_use(mine)
    # a dead owner (a pid that cannot exist) and a pid reused by another process
    dead = trt_dir / '.tmp-4194999-123-gone'
    reused = trt_dir / f'.tmp-{pid}-1-reused'
    for folder in (dead, reused):
        folder.mkdir()
        os.utime(folder, (old, old))
    assert not folders.scratch_in_use(dead)
    assert not folders.scratch_in_use(reused)
    removed = be.prune(trt_dir, [])
    assert sorted(p.name for p in removed) == sorted([dead.name, reused.name])
    assert mine.is_dir()


def test_a_young_scratch_folder_is_never_pruned_whoever_owns_it(ctx: be.Context) -> None:
    trt_dir = ctx.trt_dir(need())
    young = trt_dir / '.tmp-4194999-123-fresh'
    young.mkdir(parents=True)
    assert folders.scratch_in_use(young)
    assert be.prune(trt_dir, []) == []
    assert young.is_dir()
    assert folders.scratch_in_use(young, now=time.time() + folders.SCRATCH_GRACE_S + 5) is False


def test_a_symlinked_engine_folder_is_removed_by_prune_without_following_it(
    ctx: be.Context, tmp_path: Path
) -> None:
    trt_dir = ctx.trt_dir(need())
    trt_dir.mkdir(parents=True)
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'precious').write_text('keep')
    (trt_dir / 'abcdabcdabcdabcd').symlink_to(outside)
    removed = be.prune(trt_dir, [])
    assert [p.name for p in removed] == ['abcdabcdabcdabcd']
    assert (outside / 'precious').read_text() == 'keep'


# ------------------------------------------------------- one failing engine does not stop the rest


@pytest.mark.parametrize(
    ('failure', 'kind'),
    [
        (RuntimeError('onnxruntime says no'), 'RuntimeError'),
        (IndexError('tuple index out of range'), 'IndexError'),
        (common.ConversionError('no such module'), 'ConversionError'),
        # ModelOpt AutoCast raised a bare KeyError from its precision converter and ended the whole run
        (KeyError('/model/layers.0/attn/Add_output_0'), 'KeyError'),
        (AttributeError("'NoneType' object has no attribute 'op_type'"), 'AttributeError'),
        (TypeError('unsupported operand'), 'TypeError'),
    ],
)
def test_a_library_failure_is_a_failed_line_with_its_type_and_the_next_engine_still_builds(
    ctx: be.Context, failure: Exception, kind: str
) -> None:
    backend = FakeBackend()
    backend.fail, backend.fail_once = failure, True
    lines, whole = be.run([need(), need('fp32')], ctx, backend)
    assert not whole
    assert [line['status'] for line in lines] == ['failed', 'built']
    assert lines[0]['reason'] == f'{kind}: {failure}'
    assert lines[0]['precision'] == 'fp16'
    assert len(engines(ctx)) == 1


# --------------------------------------------------------------------- the card and the library


def test_the_card_is_the_cuda_device_after_nvml_agrees() -> None:
    assert bk.cross_check(('8.6', 'RTX A6000'), ('8.6', 'RTX A6000')) == ('8.6', 'RTX A6000')
    with pytest.raises(be.BuildError, match='NVML reports'):
        bk.cross_check(('8.6', 'RTX A6000'), ('8.6', 'RTX 3080 Ti'))
    with pytest.raises(be.BuildError, match='NVML reports'):
        bk.cross_check(('8.6', 'RTX A6000'), ('8.9', 'RTX A6000'))


def test_the_pci_bus_id_is_the_text_nvml_takes() -> None:
    assert bk.pci_bus_id(0, 0x81, 0) == '00000000:81:00.0'
    assert bk.pci_bus_id(1, 0x0A, 0x1F) == '00000001:0A:1F.0'


def test_the_gpu_is_chosen_by_pci_bus_order_before_cuda_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setenv('CUDA_DEVICE_ORDER', 'FASTEST_FIRST')
    bk.select_gpu(None)
    assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
    assert 'CUDA_VISIBLE_DEVICES' not in os.environ
    bk.select_gpu(1)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'


def test_the_library_version_and_the_cuda_flavour() -> None:
    assert bk.lib_version_of('11.5.0.63') == 110500
    assert bk.lib_version_of('10.13.3.9') == 101303
    assert bk.cuda_flavour(['numpy', 'tensorrt_cu13', 'tensorrt-cu13-libs']) == 'cu13'
    for names in (['numpy'], ['tensorrt-cu12', 'tensorrt_cu13']):
        with pytest.raises(be.BuildError, match='expected one tensorrt-cu'):
            bk.cuda_flavour(names)


def test_another_library_or_cuda_build_makes_the_engine_stale(ctx: be.Context) -> None:
    be.run([need()], ctx, FakeBackend())
    lines, _ = be.run([need()], ctx, FakeBackend(lib_version=110600), check_only=True)
    assert 'trt.lib_version' in lines[0]['reason']


def test_every_output_is_a_row_buffer_that_says_which_map_it_fills(ctx: be.Context) -> None:
    engine = ek.read_engine_json(be.build_one(need(), ctx, FakeBackend()).folder)
    assert [i.layout for i in engine.io.inputs] == ['nchw']
    assert {o.layout for o in engine.io.outputs} == {'nrc'}
    assert [(o.role, o.levels) for o in engine.io.outputs] == [
        ('box', [8, 16, 32]),
        ('cls', [8, 16, 32]),
    ]
    assert [o.shape for o in engine.io.outputs] == [[-1, -1, 4], [-1, -1, 2]]
    assert [c.shape for c in engine.cut] == [[-1, -1, 4], [-1, -1, 2]]
    assert [o.name for o in engine.io.outputs] == ['box_rows', 'cls_rows']
    # every level's source map is named: what a reader binds by, not by size
    assert all(len(o.sources) == 3 and len(set(o.sources)) == 3 for o in engine.io.outputs)


def test_the_engine_records_when_and_with_what_it_was_built(ctx: be.Context) -> None:
    engine = ek.read_engine_json(be.build_one(need(), ctx, FakeBackend()).folder)
    assert engine.build.recipe == ek.RECIPE_VERSION
    assert (engine.trt.lib_version, engine.trt.cuda) == (110500, 'cu13')
    assert engine.built_at.endswith('Z')
    assert engine.profiles[0].outputs[0].shape == [
        8,
        84,
        4,
    ]  # batch 8, a 64 px input: 8*8 + 4*4 + 2*2
    assert [o.name for o in engine.profiles[1].outputs] == [o.name for o in engine.io.outputs]


# ------------------------------------------------------------------------------------------ the CLI


def _main(
    ctx: be.Context, needed: Path, *flags: str, backend: FakeBackend | None = None
) -> tuple[int, list[dict]]:
    out = io.StringIO()
    real, sys.stdout = sys.stdout, out
    try:
        code = be.main(
            [
                '--needed',
                str(needed),
                '--models-dir',
                str(ctx.models_dir),
                '--source-dir',
                str(ctx.source_dir),
                '--cache-dir',
                str(ctx.cache_dir),
                '--calibration-dir',
                str(PHOTOS),
                *flags,
            ],
            backend=backend or FakeBackend(),
        )
    finally:
        sys.stdout = real
    return code, [json.loads(line) for line in out.getvalue().splitlines()]


def test_the_command_line_checks_builds_and_checks_again(ctx: be.Context, tmp_path: Path) -> None:
    needed = tmp_path / 'needed.jsonl'
    needed.write_text(line_of(need()) + '\n')
    assert _main(ctx, needed, '--check')[0] == 1
    code, lines = _main(ctx, needed)
    assert (code, lines[0]['status']) == (0, 'built')
    code, lines = _main(ctx, needed, '--check')
    assert (code, lines[0]['status']) == (0, 'current')


def test_the_command_line_exits_1_when_a_build_fails_and_2_on_a_bad_request(
    ctx: be.Context, tmp_path: Path
) -> None:
    needed = tmp_path / 'needed.jsonl'
    needed.write_text(line_of(need(), profiles=[FIXED_LINE]) + '\n')
    broken = FakeBackend()
    broken.fail = be.BuildError('no plan')
    code, lines = _main(ctx, needed, backend=broken)
    assert (code, lines[0]['status']) == (1, 'failed')
    needed.write_text('{bad')
    assert _main(ctx, needed)[0] == 2
    needed.write_text(line_of(need('fp16'), profiles=[FIXED_LINE]) + '\n')
    assert _main(ctx, needed, '--strict-fp32')[0] == 2
    assert _main(ctx, needed, '--data-max', '65504')[0] == 2


def test_the_tool_digest_is_a_sha256_of_the_recipe() -> None:
    digest = be.tool_digest()
    assert len(digest) == 64
    assert digest == be.tool_digest()


# ------------------------------------------------------------- prepared graphs and engines kept between runs


@dataclasses.dataclass
class Counts:
    """What a run did: graph preparations, AutoCast bakes and TensorRT builds."""

    backend: FakeBackend
    prepares: list[Any]

    def __call__(self) -> tuple[int, int, int]:
        return len(self.prepares), len(self.backend.bakes), len(self.backend.builds)


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> Counts:
    prepares: list[Any] = []
    real = yolo_source.prepare

    def prepare(*args: Any, **kw: Any) -> Any:
        prepares.append(args[0])
        return real(*args, **kw)

    monkeypatch.setattr(yolo_source, 'prepare', prepare)
    return Counts(FakeBackend(), prepares)


def fresh_install(ctx: be.Context) -> None:
    """The install's engines gone, the model cache kept: a reinstall."""
    shutil.rmtree(ctx.trt_dir(need()))


def cached(ctx: be.Context) -> list[Path]:
    """The engine folders in the model cache."""
    return sorted(p.parent for p in (ctx.cache_dir / 'engines').rglob(ek.ENGINE_PLAN))


def test_a_second_build_of_the_same_line_prepares_bakes_and_builds_nothing(
    ctx: be.Context, counted: Counts
) -> None:
    first, _ = be.run([need(), need('fp32')], ctx, counted.backend)
    assert counted() == (1, 1, 2)
    fresh_install(ctx)

    lines, whole = be.run([need(), need('fp32')], ctx, counted.backend)

    assert whole, lines
    assert [line['status'] for line in lines] == ['reused', 'reused']
    assert [line['key'] for line in lines] == [line['key'] for line in first]
    assert counted() == (1, 1, 2)
    backend = counted.backend
    for precision in ('fp16', 'fp32'):
        want = be.expected_for(need(precision), ctx.trt_dir(need()).parent, backend, ctx)
        assert ek.verdict(ctx.trt_dir(need()), want).current is not None


def test_the_prepared_graph_and_the_bake_are_kept_without_the_engine(
    ctx: be.Context, counted: Counts
) -> None:
    be.run([need()], ctx, counted.backend)
    fresh_install(ctx)
    shutil.rmtree(ctx.cache_dir / 'engines')

    lines, _ = be.run([need()], ctx, counted.backend)

    assert lines[0]['status'] == 'built'
    assert counted() == (1, 1, 2)


@pytest.mark.parametrize(
    ('change', 'redone'),
    [
        ('calibration', (0, 1, 1)),
        ('recipe', (1, 1, 1)),
        ('capability', (0, 1, 1)),
        ('trt', (0, 0, 1)),
        ('modelopt', (0, 1, 1)),
    ],
)
def test_a_changed_input_builds_the_engine_again(
    ctx: be.Context,
    counted: Counts,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    change: str,
    redone: tuple[int, int, int],
) -> None:
    photos = tmp_path / 'photos'
    photos.mkdir()
    first, second = sorted(PHOTOS.glob('*.jpg'))[:2]
    shutil.copy(first, photos / 'a.jpg')
    ctx = be.Context(**{**ctx.__dict__, 'calibration_dir': photos})
    be.run([need()], ctx, counted.backend)
    before = counted()
    fresh_install(ctx)
    backend = counted.backend
    if change == 'calibration':
        shutil.copy(second, photos / 'a.jpg')
    elif change == 'recipe':
        monkeypatch.setattr(be, 'tool_digest', lambda: 'f' * 64)
    elif change == 'capability':
        backend._card = ('8.9', 'NVIDIA GeForce RTX 4090')
    elif change == 'trt':
        backend.version, backend.lib_version = '11.6.0.1', 110600
    else:
        real = ecache.onnx_cache.library_version
        monkeypatch.setattr(
            ecache.onnx_cache,
            'library_version',
            lambda name: '9.9' if name == 'nvidia-modelopt' else real(name),
        )

    lines, whole = be.run([need()], ctx, backend)

    assert whole, lines
    assert lines[0]['status'] == 'built'
    assert tuple(n - m for n, m in zip(counted(), before, strict=True)) == redone


def test_a_model_json_that_differs_only_in_what_was_measured_reuses_the_engine(
    ctx: be.Context, counted: Counts
) -> None:
    """Another install converts the weights again: the verification's measured errors need not repeat."""
    be.run([need()], ctx, counted.backend)
    fresh_install(ctx)
    folder = ctx.models_dir / MODEL / '1'
    manifest = common.load_manifest(folder)
    measured = manifest.verification.model_copy(
        update={'outputs': dict.fromkeys(manifest.verification.outputs, 0.0)}
    )
    common.store_manifest(folder, manifest.model_copy(update={'verification': measured}))

    lines, _ = be.run([need()], ctx, counted.backend)

    assert lines[0]['status'] == 'reused'
    assert counted() == (1, 1, 1)
    (engine,) = engines(ctx)
    assert ek.read_engine_json(engine).model_json_sha256 == sha256_file(folder / 'model.json')
    ek.check_engine(engine, be.expected_for(need(), folder, counted.backend, ctx))


def test_another_opt_batch_does_not_take_the_cached_engine(
    ctx: be.Context, counted: Counts
) -> None:
    be.run([need()], ctx, counted.backend)
    fresh_install(ctx)

    lines, _ = be.run([need(opt_batch=2)], ctx, counted.backend)

    assert lines[0]['status'] == 'built'
    assert counted() == (1, 1, 2)


def test_each_cards_engine_stays_in_the_cache(ctx: be.Context, counted: Counts) -> None:
    backend = counted.backend
    be.run([need()], ctx, backend)
    fresh_install(ctx)
    backend._card = ('8.9', 'NVIDIA GeForce RTX 4090')
    be.run([need()], ctx, backend)
    assert len(cached(ctx)) == 2
    fresh_install(ctx)
    backend._card = CARD

    lines, _ = be.run([need()], ctx, backend)

    assert lines[0]['status'] == 'reused'
    assert len(cached(ctx)) == 2
    assert len(backend.builds) == 2


@pytest.mark.parametrize('damage', ['plan', 'json', 'absent'])
def test_a_broken_cache_entry_is_removed_and_the_engine_built_again(
    ctx: be.Context, counted: Counts, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    be.run([need()], ctx, counted.backend)
    fresh_install(ctx)
    (entry,) = cached(ctx)
    if damage == 'plan':
        (entry / ek.ENGINE_PLAN).write_bytes(b'another plan')
    elif damage == 'json':
        (entry / ek.ENGINE_JSON).write_text('{cut off')
    else:
        (entry / ek.ENGINE_JSON).unlink()

    def build(*args: Any, **kw: Any) -> be.Built:
        assert not entry.exists(), 'the broken entry is gone before the build'
        return FakeBackend.build(counted.backend, *args, **kw)

    monkeypatch.setattr(counted.backend, 'build', build)
    lines, whole = be.run([need()], ctx, counted.backend)

    assert whole, lines
    assert lines[0]['status'] == 'built'
    assert counted() == (1, 1, 2)
    assert cached(ctx) == [entry]
    ek.check_engine(entry, be.expected_for(need(), ctx.trt_dir(need()).parent, FakeBackend(), ctx))


def test_a_broken_prepared_graph_is_removed_and_made_again(
    ctx: be.Context, counted: Counts
) -> None:
    be.run([need()], ctx, counted.backend)
    fresh_install(ctx)
    (graph,) = (ctx.cache_dir / 'prepared').rglob('cut-*.onnx')
    graph.write_bytes(b'x' * graph.stat().st_size)

    lines, whole = be.run([need()], ctx, counted.backend)

    assert whole, lines
    assert counted()[0] == 2
    (engine,) = engines(ctx)
    assert sha256_file(graph) == ek.read_engine_json(engine).onnx_sha256


@pytest.mark.parametrize('step', ['prepare', 'bake'])
def test_an_interrupted_cache_write_is_not_reused(
    ctx: be.Context, counted: Counts, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    backend = counted.backend
    with monkeypatch.context() as killed:
        if step == 'prepare':

            def prepare(folder: Path, checkpoint: Path, work: Path, shapes: Any) -> Any:
                work.mkdir(parents=True, exist_ok=True)
                (work / 'cut.onnx').write_bytes(b'half')
                raise KeyboardInterrupt

            killed.setattr(yolo_source, 'prepare', prepare)
        else:

            def bake(onnx_in: Path, onnx_out: Path, *_args: Any) -> None:
                onnx_out.write_bytes(b'half')
                raise KeyboardInterrupt

            killed.setattr(backend, 'bake_fp16', bake)
        with pytest.raises(KeyboardInterrupt):
            be.build_one(need(), ctx, backend)
    left = [p for p in (ctx.cache_dir / 'prepared').rglob('*') if p.is_file()]
    assert not [p for p in left if p.read_bytes() == b'half']

    lines, whole = be.run([need()], ctx, backend)

    assert whole, lines
    assert lines[0]['status'] == 'built'
    assert len(backend.bakes) == 1


def test_rebuild_reads_neither_cache_and_refills_them(ctx: be.Context, counted: Counts) -> None:
    be.run([need(), need('fp32')], ctx, counted.backend)

    lines, whole = be.run([need(), need('fp32')], ctx, counted.backend, rebuild=True)

    assert whole, lines
    assert [line['status'] for line in lines] == ['built', 'built']
    assert counted() == (2, 2, 4)


def test_one_line_of_progress_per_engine(ctx: be.Context, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level('INFO', logger=be.logger.name)
    backend = FakeBackend()
    be.run([need()], ctx, backend)
    assert re.search(rf'engine 1 of 1 {MODEL}: built in \d+ s', caplog.text)
    be.run([need()], ctx, backend)
    assert f'engine 1 of 1 {MODEL}: current' in caplog.text
    fresh_install(ctx)
    be.run([need()], ctx, backend)
    assert f'engine 1 of 1 {MODEL}: reused' in caplog.text
