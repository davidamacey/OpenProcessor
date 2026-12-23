"""An import ingests each dataset image by its file's key: the front fingerprints it, the engine
sizes (or detects) it, and no byte of the picture is read in the API."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from curation.engine_fakes import engine_service
from curation.ingest_fakes import _jpeg_bytes
from src.config import curation_accessors
from src.services.curation import engine_detect
from src.services.curation.dataset_import import chunk
from src.services.curation.dataset_import.scan import ScanEntry


SIZE = (64, 48)


def _ctx(svc: Any, tmp_path: Path, *, detector: bool = False) -> Any:
    return SimpleNamespace(
        service=svc,
        options=SimpleNamespace(source_tag='import'),
        uses_detector=detector,
        import_id='imp-1',
        upload_root=tmp_path / 'state' / 'projects' / 'p' / 'uploads',
        source_sha='a' * 64,
        seen_images={},
    )


def _entry(path: Path, rel: str, declared: tuple[int, int] | None = None) -> ScanEntry:
    return ScanEntry(
        rel_path=rel,
        source_stem=path.stem,
        abs_image_path=path,
        split='train',
        label_state='labeled',
        declared_size=declared,
    )


async def _ingest(ctx: Any, entry: ScanEntry) -> chunk._Loaded | chunk._Rejected:
    photo = await chunk._load(ctx, entry)
    if isinstance(photo, chunk._Rejected):
        return photo
    return await chunk._ingest_entry_image(ctx, entry, photo, None)


@pytest.fixture
def world(tmp_path: Path, photo_front: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    svc, _frame_engine, engine, _sizes = engine_service(tmp_path)
    engine.read_sizes = True

    async def ready(_service: Any) -> None:
        return None

    monkeypatch.setattr(engine_detect, 'require_ready_engine', ready)
    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    curation_accessors.base_curation_config.cache_clear()
    return SimpleNamespace(svc=svc, engine=engine, front=photo_front, tmp=tmp_path)


@pytest.mark.asyncio
async def test_five_images_are_fingerprinted_and_sized_by_key_with_no_byte_path(
    world: Any,
) -> None:
    paths = [world.front.put(f'i{n}.jpg', _jpeg_bytes(SIZE, seed=n)) for n in range(5)]
    ctx = _ctx(world.svc, world.tmp)

    loaded = [await _ingest(ctx, _entry(Path(p), p)) for p in paths]

    assert all(isinstance(item, chunk._Loaded) for item in loaded)
    assert [(i.img.width, i.img.height) for i in loaded if isinstance(i, chunk._Loaded)] == [
        SIZE
    ] * 5
    fingerprints = [keys[0] for name, keys in world.front.calls if name == 'fingerprint']
    assert len(fingerprints) == 5
    assert all(key.startswith('source/') for key in fingerprints)
    assert [c['key'] for c in world.engine.calls] == fingerprints  # one engine call per photo
    assert all(not c['plan'].branches for c in world.engine.calls)  # a size call only


@pytest.mark.asyncio
async def test_a_declared_size_that_differs_from_the_engines_skips_the_image(world: Any) -> None:
    path = world.front.put('a.jpg', _jpeg_bytes(SIZE))
    ctx = _ctx(world.svc, world.tmp)
    rejected = await _ingest(ctx, _entry(Path(path), 'a.jpg', (99, 99)))
    assert isinstance(rejected, chunk._Rejected)
    assert (rejected.outcome, rejected.kind) == ('skipped', 'image_size_mismatch')
    ok = await _ingest(ctx, _entry(Path(path), 'a.jpg', SIZE))
    assert isinstance(ok, chunk._Loaded)


@pytest.mark.asyncio
async def test_an_image_the_front_cannot_find_is_a_failed_image(world: Any) -> None:
    ctx = _ctx(world.svc, world.tmp)
    gone = Path(world.front.root) / 'gone.jpg'
    rejected = await _ingest(ctx, _entry(gone, 'gone.jpg'))
    assert isinstance(rejected, chunk._Rejected)
    assert (rejected.outcome, rejected.kind) == ('failed', 'image_unreadable')
    assert world.engine.calls == []


@pytest.mark.asyncio
async def test_an_export_root_image_is_copied_once_then_ingested_by_its_key(world: Any) -> None:
    export = world.tmp / 'export'
    export.mkdir()
    source = export / 'x.jpg'
    source.write_bytes(_jpeg_bytes(SIZE))
    ctx = _ctx(world.svc, world.tmp)
    entry = _entry(source, 'x.jpg')

    first = await _ingest(ctx, entry)
    assert isinstance(first, chunk._Loaded)
    copy = ctx.upload_root / 'datasets' / ('a' * 16) / 'x.jpg'
    assert copy.is_file()
    assert first.img.image_path == str(copy)
    assert (
        world.engine.calls[0]['key']
        == 'source/project_state/p/uploads/datasets/' + 'a' * 16 + '/x.jpg'
    )
    stamp = copy.stat().st_mtime_ns

    again = await _ingest(ctx, entry)
    assert isinstance(again, chunk._Loaded)
    assert copy.stat().st_mtime_ns == stamp  # copied once


@pytest.mark.asyncio
async def test_with_a_detector_the_detect_call_sizes_the_image_and_gives_its_boxes(
    world: Any,
) -> None:
    path = world.front.put('d.jpg', _jpeg_bytes(SIZE))
    world.engine.detections = np.array([[16, 16, 192, 192, 0.9, 1]], np.float32)
    ctx = _ctx(world.svc, world.tmp, detector=True)
    loaded = await _ingest(ctx, _entry(Path(path), 'd.jpg'))
    assert isinstance(loaded, chunk._Loaded)
    assert (loaded.img.width, loaded.img.height) == SIZE
    assert len(loaded.detections) == 1
    [call] = world.engine.calls
    assert call['plan'].runs('detect')
