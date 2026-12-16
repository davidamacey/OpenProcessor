"""What a client sent with a photo (the core library's ``metadata`` and ``image_path``) reaches the
photo row's ``client_metadata`` through the ingest flow's own record, never a second write."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.content_ref import PhotoFile
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_batch import run_ingest_batch
from src.services.curation.ingest_finish import PhotoJob
from src.services.curation.ingest_index import _new_photo
from tests._fake_args import fake_as


def _prepared(client_metadata: dict[str, Any] | None) -> Any:
    frame = SimpleNamespace(frame=1, storage_key='landing/k', photo_size=(2, 2))
    ctx = SimpleNamespace(
        image_id='a' * 32,
        content=SimpleNamespace(imohash='b' * 32, sha256='c' * 64, size=3),
        width=2,
        height=2,
        decode_route='gpu',
        source='upload',
        source_identifier='mine',
        ingest_run_id=None,
        client_metadata=client_metadata,
        source_version=None,
        require_frame=lambda: frame,
    )
    return SimpleNamespace(ctx=ctx)


def test_a_new_photo_row_carries_the_clients_metadata() -> None:
    row = _new_photo(_prepared({'image_path': '/a/1.jpg', 'camera': 'x'}))
    assert row is not None
    assert row.client_metadata == {'image_path': '/a/1.jpg', 'camera': 'x'}


def test_a_photo_without_metadata_stores_none() -> None:
    row = _new_photo(_prepared(None))
    assert row is not None
    assert row.client_metadata is None


def test_a_photo_job_carries_the_metadata_by_default_none() -> None:
    assert PhotoJob(file=fake_as(PhotoFile, None), image_path='p').client_metadata is None


@pytest.mark.asyncio
async def test_a_metadata_list_must_match_the_files() -> None:
    with pytest.raises(ValueError, match='client_metadata'):
        await run_ingest_batch(
            fake_as(CurationIngestService, None),
            [fake_as(PhotoFile, object())],
            ['p'],
            client_metadata=[None, None],
        )
