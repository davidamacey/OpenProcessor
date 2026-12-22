"""An erased photo's link in the readable tree goes before its original does (offline, fake store and front)."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import pytest

from src.clients.photo_path_errors import PhotoPathError
from src.db.repos.erasure import JobRow
from src.services.erasure import files, pending as pending_step


PROJECT_KEY = 7
SHA = 'aa' * 32
ORIGINAL = f'store/projects/{PROJECT_KEY}/originals/aa/{SHA}'


class Front:
    def __init__(self, log: list[tuple[str, Any]], refuse: bool = False) -> None:
        self.log, self.refuse = log, refuse

    async def remove_links(self, _key: int, slug: str, paths: list[str]) -> list[Any]:
        self.log.append(('remove_links', (slug, list(paths))))
        return [PhotoPathError(p, 'failed', 'x') if self.refuse else True for p in paths]

    async def forget_originals(self, _key: int, keys: list[str]) -> int:
        self.log.append(('forget_originals', list(keys)))
        return len(keys)


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    calls: list[tuple[str, Any]] = []
    pending: list[str] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    @contextlib.asynccontextmanager
    async def tx(_s: Any, _p: Any) -> Any:
        yield

    async def clear(_s: Any, _p: Any, _row: Any, done: list[str], removed: int) -> Any:
        calls.append(('clear', (sorted(done), removed)))
        pending[:] = [e for e in pending if e not in done]
        return tuple(pending), {}

    async def lock(*_a: Any) -> None:
        return None

    async def count(_s: Any, _p: Any, hexes: list[str]) -> dict[str, int]:
        return dict.fromkeys(hexes, 0)

    for module in (files, pending_step):
        monkeypatch.setattr(module, 'async_session_factory', lambda: session)
        monkeypatch.setattr(module, 'project_tx', tx)
    monkeypatch.setattr(files, 'lock_original_hashes', lock)
    monkeypatch.setattr(files.repo, 'clear_pending', clear)
    monkeypatch.setattr(files.repo, 'count_rows_naming_original', count)
    calls.append(('pending', pending))
    return calls


def _run(log: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch, refuse: bool = False) -> None:
    entries = [f'original:{ORIGINAL}', *files.link_entries(['2024/a.jpg', '2024/a.jpg', 'b/c.jpg'])]
    log[0][1][:] = entries
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: Front(log, refuse))
    project = type('P', (), {'id': uuid.uuid4(), 'lock_key': PROJECT_KEY, 'slug': 'cars'})()
    asyncio.run(
        files.remove_pending(
            project, JobRow(uuid.uuid4(), project.id, 'running', {}, tuple(entries))
        )
    )


def test_a_link_entry_is_the_path_once_and_is_sorted_with_the_others() -> None:
    entries = files.link_entries(['b/c.jpg', 'a.jpg', 'a.jpg'])
    assert entries == ['link:b/c.jpg', 'link:a.jpg']
    split = files.split_entries([*entries, f'original:{ORIGINAL}'], PROJECT_KEY)
    assert split.links == {'link:b/c.jpg': 'b/c.jpg', 'link:a.jpg': 'a.jpg'}
    assert list(split.originals) == [f'original:{ORIGINAL}']


@pytest.mark.usefixtures('nothing_held')
def test_the_links_go_before_the_original_and_are_cleared_without_a_file_count(
    log: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(log, monkeypatch)
    steps = [k for k, _ in log[1:]]
    assert steps.index('remove_links') < steps.index('forget_originals')
    assert ('remove_links', ('cars', ['2024/a.jpg', 'b/c.jpg'])) in log
    assert ('clear', (['link:2024/a.jpg', 'link:b/c.jpg'], 0)) in log
    assert log[0][1] == [], 'every entry was cleared'


@pytest.mark.usefixtures('nothing_held')
def test_a_link_that_cannot_be_removed_stops_before_the_original_is_touched(
    log: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match='links of an erased photo'):
        _run(log, monkeypatch, refuse=True)
    assert 'forget_originals' not in [k for k, _ in log]
    assert f'original:{ORIGINAL}' in log[0][1]
