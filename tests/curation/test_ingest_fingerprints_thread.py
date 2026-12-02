"""``file_key`` resolves a path (``Path.resolve`` touches the file system), so the async ingest
routes call it off the event loop; the internal upload wire model keeps the front's per-call bound."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from src.clients import photo_path, photo_path_errors, photo_path_keys
from src.routers.curation import ingest
from src.schemas.curation.internal_ingest import MAX_UPLOADED_PHOTOS


@pytest.mark.asyncio
async def test_file_key_runs_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    threads: list[int] = []

    def file_key(path: str) -> str:
        threads.append(threading.get_ident())
        return f'source/source_root/{path}'

    class Client:
        async def fingerprint(self, keys: Any) -> list[Any]:
            return [photo_path_errors.PhotoPathError(k, 'not_found', 'gone') for k in keys]

    monkeypatch.setattr(photo_path_keys, 'file_key', file_key)
    monkeypatch.setattr(photo_path, 'get_photo_path_client', Client)
    await ingest._fingerprints(['a', 'b'])
    assert len(threads) == 2
    assert threading.get_ident() not in threads


def test_the_upload_wire_bound_is_the_fronts_per_call_bound() -> None:
    assert MAX_UPLOADED_PHOTOS == photo_path.MAX_ITEMS
