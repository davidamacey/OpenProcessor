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


@pytest.fixture
def world(tmp_path: Path, photo_front: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    svc, _os, _triton, engine, _sizes = engine_service(tmp_path)
    engine.read_sizes = True

    async def ready(_service: Any) -> bool:
        return True

    monkeypatch.setattr(engine_detect, 'engine_ready', ready)
    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setattr(curation_accessors, '_default_curation_config', None)
    return SimpleNamespace(svc=svc, engine=engine, front=photo_front, tmp=tmp_path)


@pytest.mark.asyncio
async def test_five_images_are_fingerprinted_and_sized_by_key_with_no_byte_path(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_bytes(*_a: Any, **_k: Any) -> None:
        raise AssertionError('the import handed bytes to the ingest service')

    monkeypatch.setattr(type(world.svc), 'ingest_image', no_bytes)
    paths = [world.front.put(f'i{n}.jpg', _jpeg_bytes(SIZE, seed=n)) for n in range(5)]
    ctx = _ctx(world.svc, world.tmp)

    loaded = [await chunk._ingest_entry_image(ctx, _entry(Path(p), p), None) for p in paths]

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
    rejected = await chunk._ingest_entry_image(ctx, _entry(Path(path), 'a.jpg', (99, 99)), None)
    assert isinstance(rejected, chunk._Rejected)
    assert (rejected.outcome, rejected.kind) == ('skipped', 'image_size_mismatch')
    ok = await chunk._ingest_entry_image(ctx, _entry(Path(path), 'a.jpg', SIZE), None)
    assert isinstance(ok, chunk._Loaded)


@pytest.mark.asyncio
async def test_an_image_the_front_cannot_find_is_a_failed_image(world: Any) -> None:
    ctx = _ctx(world.svc, world.tmp)
    gone = Path(world.front.root) / 'gone.jpg'
    rejected = await chunk._ingest_entry_image(ctx, _entry(gone, 'gone.jpg'), None)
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

    first = await chunk._ingest_entry_image(ctx, entry, None)
    assert isinstance(first, chunk._Loaded)
    copy = ctx.upload_root / 'datasets' / ('a' * 16) / 'x.jpg'
    assert copy.is_file()
    assert first.img.image_path == str(copy)
    assert (
        world.engine.calls[0]['key']
        == 'source/project_state/p/uploads/datasets/' + 'a' * 16 + '/x.jpg'
    )
    stamp = copy.stat().st_mtime_ns

    again = await chunk._ingest_entry_image(ctx, entry, None)
    assert isinstance(again, chunk._Loaded)
    assert copy.stat().st_mtime_ns == stamp  # copied once


@pytest.mark.asyncio
async def test_with_a_detector_the_detect_call_sizes_the_image_and_gives_its_boxes(
    world: Any,
) -> None:
    path = world.front.put('d.jpg', _jpeg_bytes(SIZE))
    world.engine.detections = np.array([[16, 16, 192, 192, 0.9, 1]], np.float32)
    ctx = _ctx(world.svc, world.tmp, detector=True)
    loaded = await chunk._ingest_entry_image(ctx, _entry(Path(path), 'd.jpg'), None)
    assert isinstance(loaded, chunk._Loaded)
    assert (loaded.img.width, loaded.img.height) == SIZE
    assert len(loaded.detections) == 1
    [call] = world.engine.calls
    assert call['plan'].runs('detect')
