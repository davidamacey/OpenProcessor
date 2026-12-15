"""``redetect_image``: a stored photo is read by its key and goes through the ingest write path with
the detectors' earlier output marked for replacement (slice S8d, step 1).

Offline, on seams: the engine and ``index_items`` are replaced. What the write path does with the
``Replaces`` is ``tests/curation/test_redetect_vectors.py`` (offline) and
``tests/db/test_rerun_restores_state.py`` (the statements).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.rerun_reads import StoredPhoto
from src.services.curation import reprocess_detect as svc
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_index import IndexOutcome
from src.services.curation.ingest_models import IngestResult
from src.services.curation.ingest_rerun import Replaces
from tests._fake_args import fake_as


PHOTO = StoredPhoto(5, 'a' * 32, 'source/photos/a.jpg')
REAL_KEY_PATH = svc.photo_path_keys.key_path


class Seams:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, file: object | None = object()) -> None:
        self.keys: list[str] = []
        self.named: list[str] = []
        self.indexed: list[tuple[list[Any], Replaces | None]] = []
        self.status = 'success'
        self.items = [SimpleNamespace(name='one'), SimpleNamespace(name='two')]
        self.file = file
        monkeypatch.setattr(svc.photo_path_keys, 'key_path', lambda key: f'/lib/{key}')
        monkeypatch.setattr(svc, 'photo_file_for_key', self.photo_file)
        monkeypatch.setattr(svc, 'detect_file', self.detect)
        monkeypatch.setattr(svc, 'reprocess_context', self.context)
        monkeypatch.setattr(svc, 'frame_for_items', self.frame)
        monkeypatch.setattr(svc, 'index_items', self.index)

    async def photo_file(self, key: str) -> object | None:
        self.keys.append(key)
        return self.file

    async def detect(self, _service: Any, _file: Any) -> Any:
        return SimpleNamespace(items=self.items, width=400, height=300, decode_route='gpu')

    async def context(self, _service: Any, image_id: str, path: str, *_a: Any, **_k: Any) -> Any:
        self.named.append(path)
        return SimpleNamespace(image_id=image_id, width=400, height=300, gpu_frame=None)

    async def frame(self, _service: Any, _file: Any, items: Any, **_k: Any) -> str:
        return f'frame-of-{len(items)}'

    async def index(
        self, _service: Any, ctx: Any, items: Any, *, replaces: Replaces | None = None
    ) -> IndexOutcome:
        assert ctx.gpu_frame == 'frame-of-2'
        self.indexed.append((list(items), replaces))
        result = IngestResult(status=self.status, image_path='p', error='boom')
        return IndexOutcome(result, ['k1', 'k2', 'k3'], ['k3'], removed=2)


@pytest.mark.asyncio
async def test_a_stored_photo_is_read_by_its_key_and_replaces_the_detectors_earlier_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seams = Seams(monkeypatch)

    counts = await svc.redetect_image(fake_as(CurationIngestService, object()), PHOTO)

    assert seams.keys == [PHOTO.storage_key]
    assert seams.named == [f'/lib/{PHOTO.storage_key}']
    assert seams.indexed == [(seams.items, Replaces(detectors=True))]
    assert counts == {'refreshed': 2, 'created': 1, 'removed': 2}


@pytest.mark.asyncio
async def test_an_unreadable_photo_is_an_error_naming_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seams = Seams(monkeypatch, file=None)

    with pytest.raises(ValueError, match=r'source/photos/a\.jpg'):
        await svc.redetect_image(fake_as(CurationIngestService, object()), PHOTO)

    assert seams.indexed == []


@pytest.mark.asyncio
async def test_a_failed_write_is_raised_so_the_photo_counts_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seams = Seams(monkeypatch)
    seams.status = 'failed'

    with pytest.raises(RuntimeError, match='boom'):
        await svc.redetect_image(fake_as(CurationIngestService, object()), PHOTO)


@pytest.mark.asyncio
async def test_a_photo_kept_in_a_bucket_store_is_read_by_its_key_and_named_by_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bucket object has no file path: the photo is read by its key and the key names it."""
    seams = Seams(monkeypatch)
    monkeypatch.setattr(svc.photo_path_keys, 'key_path', REAL_KEY_PATH)
    monkeypatch.setenv('OP_STORAGE_URL', 's3://op-store-test')
    kept = StoredPhoto(6, 'b' * 32, f'store/projects/3/originals/ab/{"ab" * 32}')

    counts = await svc.redetect_image(fake_as(CurationIngestService, object()), kept)

    assert seams.keys == [kept.storage_key]
    assert seams.named == [kept.storage_key]
    assert counts == {'refreshed': 2, 'created': 1, 'removed': 2}
