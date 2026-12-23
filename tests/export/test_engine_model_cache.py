"""export/trt/engine_cache.py: what a build keeps in the model cache and when a later one may use it.

The install, the fake TensorRT and ModelOpt and the tiny detector are those of ``test_build_engines.py``.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import test_build_engines as build_tests
from test_build_engines import CARD, MODEL, PHOTOS, FakeBackend, engines, need
from trt import build_engines as be, engine_cache as ecache, engine_key as ek
from trt.sources import yolo as yolo_source
from weights import common

from src.utils.http_download import sha256_file


# Fixtures of the build tests (``one_export`` is autouse).
tiny, ctx, one_export = build_tests.tiny, build_tests.ctx, build_tests.one_export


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


def add_distribution(monkeypatch: pytest.MonkeyPatch, name: str, version: str) -> None:
    """One more installed distribution than there is."""
    real = importlib.metadata.distributions
    extra = SimpleNamespace(
        metadata={'Name': name}, version=version, entry_points=[], read_text=lambda _name: None
    )
    monkeypatch.setattr(importlib.metadata, 'distributions', lambda **kw: [*real(**kw), extra])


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
        ('weights', (1, 1, 1)),
        ('library', (1, 1, 1)),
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
    elif change == 'weights':
        digest = be._text_digest
        monkeypatch.setattr(
            be, '_text_digest', lambda root: 'e' * 64 if root.name == 'weights' else digest(root)
        )
    else:
        add_distribution(monkeypatch, 'onnx-graphsurgeon', '9.9')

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


def test_the_recipe_digest_covers_the_uint8_prefix_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    writer = Path(__file__).resolve().parents[2] / 'src' / 'utils' / 'uint8_input.py'
    before = be.tool_digest()
    real = Path.read_bytes
    monkeypatch.setattr(
        Path, 'read_bytes', lambda self: real(self) + (b'#' if self == writer else b'')
    )

    assert be.tool_digest() != before


def test_a_bake_that_is_not_the_bytes_written_is_made_again(
    ctx: be.Context, counted: Counts
) -> None:
    be.run([need()], ctx, counted.backend)
    fresh_install(ctx)
    shutil.rmtree(ctx.cache_dir / 'engines')
    (baked,) = (ctx.cache_dir / 'prepared').rglob('fp16-*.onnx')
    good = baked.read_bytes()
    baked.write_bytes(b'x' * len(good))

    lines, whole = be.run([need()], ctx, counted.backend)

    assert whole, lines
    assert counted() == (1, 2, 2)
    assert baked.read_bytes() == good


@pytest.mark.parametrize('change', ['entry gone', 'plan gone', 'plan bytes'])
def test_a_cache_entry_changed_between_its_check_and_its_copy_is_built_again(
    ctx: be.Context, counted: Counts, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    be.run([need()], ctx, counted.backend)
    fresh_install(ctx)
    real = ecache.cached_engine

    def changed(*args: Any, **kw: Any) -> Path | None:
        folder = real(*args, **kw)
        assert folder is not None
        plan = folder / ek.ENGINE_PLAN
        if change == 'entry gone':
            shutil.rmtree(folder)
        elif change == 'plan gone':
            plan.unlink()
        else:
            plan.write_bytes(b'x' * plan.stat().st_size)
        return folder

    monkeypatch.setattr(ecache, 'cached_engine', changed)

    lines, whole = be.run([need()], ctx, counted.backend)

    assert whole, lines
    assert lines[0]['status'] == 'built'
    assert counted() == (1, 1, 2)
    (engine,) = engines(ctx)
    ek.check_engine(engine, be.expected_for(need(), engine.parents[1], counted.backend, ctx))


def test_a_copy_that_does_not_read_back_is_not_kept_in_the_cache(
    ctx: be.Context, counted: Counts, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = shutil.copyfile

    def torn(src: Any, dst: Any, **kw: Any) -> Any:
        real(src, dst, **kw)
        if Path(dst).name == ek.ENGINE_PLAN:
            Path(dst).write_bytes(b'torn')
        return dst

    monkeypatch.setattr(shutil, 'copyfile', torn)

    lines, whole = be.run([need()], ctx, counted.backend)

    assert whole, lines
    assert lines[0]['status'] == 'built'
    assert cached(ctx) == []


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


def test_an_engine_that_starts_is_said_in_the_words_the_export_page_is_fed_from(
    ctx: be.Context, caplog: pytest.LogCaptureFixture
) -> None:
    from src.services.models.engine_build import EngineStarted, started

    caplog.set_level('INFO', logger=be.logger.name)
    be.run([need(), need()], ctx, FakeBackend())
    said = [found for message in caplog.messages if (found := started(message)) is not None]
    assert said[0] == EngineStarted(1, 2, need().precision)
