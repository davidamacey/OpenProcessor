"""Reading the server settings: cached under the counter, fresh when it moves, never the defaults for an unreadable
row, and never from the cache while the counter is not known."""

from __future__ import annotations

from typing import Any

import pytest

from src.db.repos import server_settings as repo
from src.services.server_settings import store
from src.services.server_settings.model import UnreadableServerSettingsError


SESSION: Any = None
"""The row reads are replaced; none of them uses the session."""


class Watch:
    def __init__(self) -> None:
        self.value: int | None = 1

    async def revision(self, name: str) -> int | None:
        assert name == repo.COUNTER == 'server_settings'
        return self.value


class Rows:
    def __init__(self) -> None:
        self.stored: repo.Stored | None = repo.Stored({'exports': {'keep_last': 2}}, 4)
        self.reads = 0

    async def read(self, _session: Any) -> repo.Stored | None:
        self.reads += 1
        return self.stored


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> tuple[Watch, Rows]:
    watch, rows = Watch(), Rows()
    store._CACHE.clear()
    store._SIGN_IN_CACHE.clear()
    monkeypatch.setattr(store, 'get_counter_watch', lambda: watch)
    monkeypatch.setattr(store.repo, 'read', rows.read)
    return watch, rows


@pytest.mark.asyncio
async def test_a_read_is_kept_until_the_counter_moves(world: tuple[Watch, Rows]) -> None:
    watch, rows = world
    first = await store.read_loaded(SESSION)
    assert (first.settings.exports.keep_last, first.revision) == (2, 4)
    await store.read_loaded(SESSION)
    assert rows.reads == 1
    watch.value = 2
    rows.stored = repo.Stored({'exports': {'keep_last': 8}}, 5)
    assert (await store.read(SESSION)).exports.keep_last == 8
    assert rows.reads == 2


@pytest.mark.asyncio
async def test_a_counter_that_cannot_be_read_serves_nothing_from_the_cache(
    world: tuple[Watch, Rows],
) -> None:
    watch, rows = world
    await store.read_loaded(SESSION)
    watch.value = None
    await store.read_loaded(SESSION)
    await store.read_loaded(SESSION)
    assert rows.reads == 3


@pytest.mark.asyncio
async def test_no_row_is_every_default_at_revision_zero(world: tuple[Watch, Rows]) -> None:
    _watch, rows = world
    rows.stored = None
    loaded = await store.read_loaded(SESSION)
    assert loaded.revision == 0
    assert loaded.settings.exports.keep_last == 5


@pytest.mark.asyncio
async def test_an_unreadable_row_is_an_error_and_is_not_cached(world: tuple[Watch, Rows]) -> None:
    _watch, rows = world
    rows.stored = repo.Stored({'sign_in': {'password_min_length': 1}}, 2)
    for _ in range(2):
        with pytest.raises(UnreadableServerSettingsError):
            await store.read(SESSION)
    assert rows.reads == 2


def test_the_sync_read_is_never_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = iter([repo.Stored({'phones': {'hints': False}}, 1), None])
    monkeypatch.setattr(store.repo, 'read_sync', lambda _s: next(seen))
    assert store.read_sync(SESSION).phones.hints is False
    assert store.read_sync(SESSION).phones.hints is True


@pytest.mark.asyncio
async def test_the_sign_in_read_ignores_every_other_section_and_is_kept_until_the_counter_moves(
    world: tuple[Watch, Rows],
) -> None:
    """Review finding 1: a stored section that is not ``sign_in`` is neither read nor validated for sign-in."""
    watch, rows = world
    rows.stored = repo.Stored(
        {'email': {'port': 9_999_999}, 'sign_in': {'password_min_length': 12}}, 6
    )
    first = await store.read_sign_in(SESSION)
    assert (first.sign_in.password_min_length, first.revision) == (12, 6)
    await store.read_sign_in(SESSION)
    assert rows.reads == 1
    with pytest.raises(UnreadableServerSettingsError):
        await store.read_loaded(SESSION)
    watch.value = 2
    rows.stored = None
    assert (await store.read_sign_in(SESSION)).revision == 0


@pytest.mark.asyncio
async def test_an_unreadable_sign_in_section_is_an_error_with_its_revision_and_is_not_cached(
    world: tuple[Watch, Rows],
) -> None:
    _watch, rows = world
    rows.stored = repo.Stored({'sign_in': {'password_min_length': 1}}, 2)
    for _ in range(2):
        with pytest.raises(
            UnreadableServerSettingsError, match=r'sign_in\.password_min_length'
        ) as caught:
            await store.read_sign_in(SESSION)
        assert caught.value.revision == 2
    assert rows.reads == 2
