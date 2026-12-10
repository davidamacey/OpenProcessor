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
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import build_engines as be, engine_key as ek
from trt.sources import yolo as yolo_source
from weights import common, yolo
from yolo_tiny import SIZE, save as _save, synthetic as _synthetic


if TYPE_CHECKING:
    from collections.abc import Sequence

MODEL = 'yolo26_small_trt'  # the recipe that names ``yolo26s.pt`` as its source
CARD = ('8.6', 'NVIDIA RTX A6000')


class FakeBackend:
    """TensorRT and ModelOpt as a recorder: the plan is the engine graph's bytes behind a marker."""

    def __init__(self, version: str = '11.5.0.63', card: tuple[str, str] = CARD) -> None:
        self.version, self._card = version, card
        self.bakes: list[dict[str, Any]] = []
        self.builds: list[dict[str, Any]] = []
        self.fail: BaseException | None = None

    def trt_version(self) -> str:
        return self.version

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
        profiles: Sequence[be.Profile],
        *,
        tf32: bool,
        optimization_level: int,
        timing_cache: Path,
    ) -> be.Built:
        if self.fail:
            raise self.fail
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
    def resolved(graph: Any, profiles: Sequence[be.Profile]) -> list[dict[str, list[int]]]:
        """What a context would say: level ``i % 3`` of a detector has stride 8, 16 or 32."""
        out = []
        for p in profiles:
            maps = {}
            for index, o in enumerate(graph.output):
                dims = o.type.tensor_type.shape.dim
                stride = 8 << (index % 3)
                maps[o.name] = [
                    p.max_batch,
                    dims[1].dim_value,
                    p.shape[0] // stride,
                    p.shape[1] // stride,
                ]
            out.append(maps)
        return out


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
        calibration_dir=None,
        autocast=ek.Autocast(data_max=512, init_max=65504, nodes_to_exclude=[], reason='default'),
    )


def need(precision: str = 'fp16', **kw: Any) -> be.Needed:
    return be.Needed(
        model=MODEL,
        version=1,
        family='yolo',
        precision=precision,
        shapes=kw.get('shapes', ((64, 64), (32, 64))),
        max_batch=kw.get('max_batch', 8),
        opt_batch=kw.get('opt_batch', 4),
    )


def engines(ctx: be.Context) -> list[Path]:
    trt_dir = ctx.trt_dir(need())
    return sorted(p for p in trt_dir.iterdir()) if trt_dir.is_dir() else []


# --------------------------------------------------------------------------------------- building


def test_an_fp16_engine_is_baked_prefixed_built_and_keyed(ctx: be.Context) -> None:
    backend = FakeBackend()
    folder = be.build_one(need(), ctx, backend)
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
    # the engine takes planar uint8 named images and ends in the six cut maps
    assert [(i.name, i.dtype) for i in engine.io.inputs] == [('images', 'uint8')]
    assert [o.name for o in engine.io.outputs] == [c.tensor for c in engine.cut]
    assert [c.buffer for c in engine.cut] == ['box.0', 'box.1', 'box.2', 'cls.0', 'cls.1', 'cls.2']
    assert [(p.shape, p.min, p.opt, p.max) for p in engine.profiles] == [
        ([64, 64], 1, 4, 8),
        ([32, 64], 1, 4, 8),
    ]
    assert [p.device_memory_bytes for p in engine.profiles] == [1000, 2000]
    assert engine.weights_bytes == 4096
    plan = (folder / 'engine.plan').read_bytes()
    assert (engine.plan_sha256, engine.plan_bytes) == (
        __import__('hashlib').sha256(plan).hexdigest(),
        len(plan),
    )
    assert backend.builds[0]['cache'] == ctx.cache_dir / 'tensorrt_timing' / '8.6_11.5.0.63.cache'


def test_an_output_axis_is_free_only_where_the_profiles_differ(ctx: be.Context) -> None:
    engine = ek.read_engine_json(be.build_one(need(), ctx, FakeBackend()))
    # shapes 64x64 and 32x64: height differs, width does not; batch is always free
    assert [o.shape[0] for o in engine.io.outputs] == [-1] * 6
    assert all(o.shape[2] == -1 for o in engine.io.outputs)
    assert [o.shape[3] for o in engine.io.outputs] == [8, 4, 2] * 2


def test_an_output_that_keeps_one_profiles_size_in_another_is_refused(ctx: be.Context) -> None:
    class Baked(FakeBackend):
        def build(self, *args: Any, **kw: Any) -> be.Built:
            built = super().build(*args, **kw)
            first = built.resolved[0]
            return dataclasses.replace(built, resolved=[first, first])

    with pytest.raises(be.BuildError, match='resolves to'):
        be.build_one(need(shapes=((64, 64), (96, 64))), ctx, Baked())
    assert engines(ctx) == []


def test_the_built_engine_passes_the_checks_it_will_meet(ctx: be.Context) -> None:
    backend = FakeBackend()
    folder = be.build_one(need(), ctx, backend)
    want = be.expected_for(need(), folder.parents[1], backend)
    assert ek.check_engine(folder, want).model == MODEL
    assert ek.verdict(folder.parent, want).current == folder


def test_an_fp32_engine_has_no_bake_and_no_calibration(ctx: be.Context) -> None:
    backend = FakeBackend()
    engine = ek.read_engine_json(be.build_one(need('fp32'), ctx, backend))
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
    folder = be.build_one(need('fp32'), strict, backend)
    assert backend.builds[0]['tf32'] is False
    product = be.expected_for(need('fp32'), folder.parents[1], backend)
    with pytest.raises(ek.EngineRefusalError) as refusal:
        ek.check_engine(folder, product)
    assert refusal.value.field == 'build.tf32'


def test_the_public_photos_are_the_default_calibration_and_a_named_set_is_digested(
    ctx: be.Context, tmp_path: Path
) -> None:
    default = ek.read_engine_json(be.build_one(need(), ctx, FakeBackend()))
    photos = tmp_path / 'photos'
    photos.mkdir()
    shutil.copy(
        next(iter(__import__('weights').public_images.PHOTO_DIR.glob('*.jpg'))), photos / 'a.jpg'
    )
    named = be.Context(**{**ctx.__dict__, 'calibration_dir': photos})
    other = ek.read_engine_json(be.build_one(need(), named, FakeBackend()))
    assert default.build.calibration_sha256 != other.build.calibration_sha256
    assert default.build.calibration_sha256 is not None


def test_a_changed_autocast_setting_is_recorded_with_its_reason(ctx: be.Context) -> None:
    changed = be.Context(
        **{
            **ctx.__dict__,
            'autocast': ek.Autocast(
                data_max=65504, init_max=65504, nodes_to_exclude=[], reason='box maps exceed 512'
            ),
        }
    )
    engine = ek.read_engine_json(be.build_one(need(), changed, FakeBackend()))
    assert engine.build.autocast is not None
    assert (engine.build.autocast.data_max, engine.build.autocast.reason) == (
        65504,
        'box maps exceed 512',
    )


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
        be.source_checkpoint('no_such_model', ctx.source_dir, 'a' * 64)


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


@pytest.mark.parametrize(
    'line',
    [
        '{not json',
        '{"model": "m"}',
        json.dumps({**need().__dict__, 'precision': 'int8', 'shapes': [[64, 64]]}),
        json.dumps({**need().__dict__, 'shapes': []}),
        json.dumps({**need().__dict__, 'shapes': [[64, 64], [64, 64]]}),
        json.dumps({**need().__dict__, 'opt_batch': 99, 'shapes': [[64, 64]]}),
        json.dumps({**need().__dict__, 'family': 'faces', 'shapes': [[64, 64]]}),
    ],
)
def test_a_request_that_is_not_an_engine_is_refused(line: str) -> None:
    with pytest.raises(be.BuildError):
        be.parse_needed(line)


def test_a_request_line_round_trips() -> None:
    line = json.dumps({**need().__dict__, 'shapes': [[64, 64], [32, 64]]})
    assert be.parse_needed(line + '\n\n') == [need()]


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
    assert lines[0]['status'] == 'built'
    (only,) = engines(ctx)  # the same key: the old folder was replaced, not kept beside it
    assert ek.read_engine_json(only).model_json_sha256 == ek.sha256_file(manifest)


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
    (trt_dir / '.tmp-left-behind').mkdir()
    (trt_dir / 'deadbeefdeadbeef').mkdir()
    lines, _ = be.run([need()], ctx, FakeBackend(), prune_after=True)
    pruned = {Path(line['path']).name for line in lines if line['status'] == 'pruned'}
    assert pruned == {'.tmp-left-behind', 'deadbeefdeadbeef'}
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
    (first,) = [Path(p) for p in [be.build_one(need(), ctx, backend)]]
    (first / 'engine.plan').write_bytes(b'tampered')
    lines, whole = be.run([need()], ctx, backend)
    assert whole
    assert lines[0]['status'] == 'built'
    (only,) = engines(ctx)
    assert ek.check_engine(only, be.expected_for(need(), only.parents[1], backend))


def test_place_replaces_an_engine_of_the_same_key_whole(tmp_path: Path) -> None:
    trt_dir = tmp_path / 'trt'
    (trt_dir / 'k').mkdir(parents=True)
    (trt_dir / 'k' / 'old').write_text('old')
    work = trt_dir / '.tmp-1'
    work.mkdir()
    for name in ('engine.json', 'engine.plan'):
        (work / name).write_text('new')
    target = be.place(work, trt_dir, 'k')
    assert sorted(p.name for p in target.iterdir()) == ['engine.json', 'engine.plan']
    assert sorted(p.name for p in trt_dir.iterdir()) == ['k']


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
                *flags,
            ],
            backend=backend or FakeBackend(),
        )
    finally:
        sys.stdout = real
    return code, [json.loads(line) for line in out.getvalue().splitlines()]


def test_the_command_line_checks_builds_and_checks_again(ctx: be.Context, tmp_path: Path) -> None:
    needed = tmp_path / 'needed.jsonl'
    needed.write_text(json.dumps({**need().__dict__, 'shapes': [[64, 64], [32, 64]]}) + '\n')
    assert _main(ctx, needed, '--check')[0] == 1
    code, lines = _main(ctx, needed)
    assert (code, lines[0]['status']) == (0, 'built')
    code, lines = _main(ctx, needed, '--check')
    assert (code, lines[0]['status']) == (0, 'current')


def test_the_command_line_exits_1_when_a_build_fails_and_2_on_a_bad_request(
    ctx: be.Context, tmp_path: Path
) -> None:
    needed = tmp_path / 'needed.jsonl'
    needed.write_text(json.dumps({**need().__dict__, 'shapes': [[64, 64]]}) + '\n')
    broken = FakeBackend()
    broken.fail = be.BuildError('no plan')
    code, lines = _main(ctx, needed, backend=broken)
    assert (code, lines[0]['status']) == (1, 'failed')
    needed.write_text('{bad')
    assert _main(ctx, needed)[0] == 2
    needed.write_text(json.dumps({**need('fp16').__dict__, 'shapes': [[64, 64]]}) + '\n')
    assert _main(ctx, needed, '--strict-fp32')[0] == 2
    assert _main(ctx, needed, '--data-max', '65504')[0] == 2


def test_the_tool_digest_is_a_sha256_of_the_recipe() -> None:
    digest = be.tool_digest()
    assert len(digest) == 64
    assert digest == be.tool_digest()
