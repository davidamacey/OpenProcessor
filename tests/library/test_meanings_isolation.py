"""One library's things are invisible and untouchable from another (pending the wave run: the ``db`` marker).

Library A has a thing with three matches. Library B calls the service behind each ``{L}/meanings`` route that
takes an id (the thing, its photos, a photo's things, the removal of a match, the photo ids of a build)
with A's ids: every one answers 404 or finds nothing, B's list holds only B's own things, and A's matches
are unchanged after every call. The generic route sweep skips this family (``POSTGRES_BACKED_PREFIXES``): it
cannot seed a thing for each request, so this file is where the isolation of the family is proven.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import psycopg
import pytest
from _meanings_world import MeaningWorld, meaning_world
from test_meanings_browse import _body, _entry

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.services.library.meanings import browse, build, document, remove, status


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def libraries(pg: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[MeaningWorld, MeaningWorld]:
    monkeypatch.setattr(
        status.embedding_spaces,
        'get_primary_space',
        AsyncMock(return_value=SimpleNamespace(model_version_id='v')),
    )
    monkeypatch.setattr(
        status.embedding_spaces,
        'get_model_version_by_id',
        AsyncMock(return_value=SimpleNamespace(model_key='pe_core_l14_336', version=1)),
    )
    loaded = document.LoadedSet(_body(_entry('beach'), _entry('snow')), 2)
    monkeypatch.setattr(document, 'load_set', AsyncMock(return_value=loaded))
    a = meaning_world(pg, 'things-iso-a')
    a.meaning('beach')
    a.match('beach', [0, 1, 2])
    b = meaning_world(pg, 'things-iso-b')
    b.meaning('snow')
    b.match('snow', [0, 1])
    return a, b


def _call[T](fn: Callable[[Any], Awaitable[T]]) -> T:
    async def go() -> T:
        async with async_session_factory()() as session:
            return await fn(session)

    return asyncio.run(go())


def _refused(fn: Callable[[Any], Awaitable[Any]]) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        _call(fn)
    assert caught.value.status_code == 404


def _meaning_id(w: MeaningWorld, name: str) -> str:
    with psycopg.connect(w.base.conninfo, autocommit=True) as conn:
        row = conn.execute(
            'SELECT entity_id FROM entities WHERE entity_key = %s', (w.keys[name],)
        ).fetchone()
    assert row is not None
    return str(row[0])


def _held(w: MeaningWorld, name: str) -> list[Any]:
    """The matches of a thing and the count its state row serves."""
    with psycopg.connect(w.base.conninfo, autocommit=True) as conn:
        return conn.execute(
            'SELECT m.subject_key, s.member_count FROM membership_state m '
            'JOIN entity_state s ON s.entity_key = m.entity_key WHERE m.entity_key = %s '
            'ORDER BY m.subject_key',
            (w.keys[name],),
        ).fetchall()


def test_another_librarys_thing_is_not_found_by_any_meanings_route(
    libraries: tuple[MeaningWorld, MeaningWorld],
) -> None:
    a, b = libraries
    thing = _meaning_id(a, 'beach')
    photo = a.base.ids[a.photo(0)]
    before = _held(a, 'beach')
    assert len(before) == 3
    _refused(lambda s: browse.read_meaning(s, b.project, thing))
    _refused(lambda s: browse.list_meaning_photos(s, b.project, thing, cursor=None, limit=50))
    _refused(lambda s: browse.meanings_of_photo(s, b.project, photo, None))
    with pytest.raises(RequestRejectedError) as removed:
        asyncio.run(remove.remove_match(b.project, thing, photo))
    assert removed.value.status_code == 404
    assert _held(a, 'beach') == before


def test_the_list_of_things_holds_only_the_librarys_own(
    libraries: tuple[MeaningWorld, MeaningWorld],
) -> None:
    a, b = libraries

    def names(w: MeaningWorld) -> list[str]:
        page = _call(
            lambda s: browse.list_meanings(s, w.project, kinds=None, cursor=None, limit=50)
        )
        return [i.name for i in page.items]

    assert names(a) == ['beach']
    assert names(b) == ['snow']


def test_a_build_that_names_another_librarys_photos_finds_none_of_them(
    libraries: tuple[MeaningWorld, MeaningWorld],
) -> None:
    a, b = libraries
    foreign = [a.base.ids[a.photo(n)] for n in range(3)]
    assert asyncio.run(build._keys_of(b.project, foreign)) == []
    assert asyncio.run(build._keys_of(a.project, foreign)) == sorted(a.photo(n) for n in range(3))
