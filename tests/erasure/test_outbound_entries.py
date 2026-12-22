"""The erasure of a photo's burned copies (``outbound:<image id>``, plan 15 section 4.10): the entry a chunk adds, how
the file step removes the folder of every copy of the photo, and that a malformed entry is refused. Offline: an
in-memory pending list and a fake store."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import pytest

from src.clients.storage.roots import RootedStore
from src.db.repos.erasure import JobRow
from src.services.erasure import files, pending as pending_step
from tests._fake_args import fake_as


PROJECT = uuid.UUID(int=3)
IMAGE = uuid.UUID(int=21)
OTHER = uuid.UUID(int=22)
KEY = 7


class Store:
    def __init__(self) -> None:
        self.removed: list[str] = []

    def delete_prefix(self, prefix: str) -> int:
        self.removed.append(prefix)
        return 1


@pytest.fixture
def pending(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    entries: list[str] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    @contextlib.asynccontextmanager
    async def tx(_s: Any, _p: Any) -> Any:
        yield

    async def clear(_s: Any, _p: Any, _row: Any, done: list[str], _removed: int) -> Any:
        entries[:] = [e for e in entries if e not in done]
        return tuple(entries), {}

    monkeypatch.setattr(pending_step, 'async_session_factory', lambda: session)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: object())
    monkeypatch.setattr(pending_step, 'project_tx', tx)
    monkeypatch.setattr(files.repo, 'clear_pending', clear)
    return entries


def test_every_erased_photo_gets_an_outbound_entry_beside_its_derived_one() -> None:
    entries = files.chunk_entries([IMAGE, OTHER], [], [], project_key=KEY, project_slug='lib')
    assert entries == [
        f'derived:{IMAGE.hex}',
        f'derived:{OTHER.hex}',
        f'outbound:{IMAGE.hex}',
        f'outbound:{OTHER.hex}',
    ]


def test_the_entry_is_sorted_with_its_image_id_and_a_path_or_a_dashed_id_is_refused() -> None:
    split = files.split_entries([f'outbound:{IMAGE.hex}'], KEY)
    assert split.outbound == {f'outbound:{IMAGE.hex}': IMAGE.hex}
    for bad in (
        'outbound:../../x',
        f'outbound:{IMAGE}',
        'outbound:',
        f'outbound:{IMAGE.hex}/x',
        f'outbound:{uuid.UUID(int=0xABC).hex.upper()}',
    ):
        with pytest.raises(ValueError, match='not a pending file entry'):
            files.split_entries([bad], KEY)


@pytest.mark.usefixtures('nothing_held')
def test_the_file_step_removes_the_folder_of_every_copy_of_the_photo_and_clears_the_entry(
    pending: list[str],
) -> None:
    pending[:] = [f'outbound:{IMAGE.hex}', f'outbound:{OTHER.hex}']
    store = Store()
    project = type('P', (), {'id': PROJECT, 'lock_key': KEY, 'slug': 'lib'})()
    row = JobRow(uuid.uuid4(), PROJECT, 'running', {}, tuple(pending))
    after = asyncio.run(files.remove_pending(project, row, store=fake_as(RootedStore, store)))
    assert store.removed == [
        f'store/projects/{KEY}/derived/exports/outbound/{IMAGE.hex}',
        f'store/projects/{KEY}/derived/exports/outbound/{OTHER.hex}',
    ]
    assert pending == []
    assert after.pending_files == ()
