"""Every ``{L}`` route that serves a list of photos builds it through ``query.build()``.

Offline: each such route's handler is called with a session that holds no transaction and with
``query.build`` replaced by a probe that stops the call; a route that reads its photos any other
way never reaches the probe. A later lane's list route is found the same way (its answer serves
``PhotoTile`` rows, or is one of the photo-list answers named below), so it is checked without a
line here.
"""

from __future__ import annotations

import datetime as dt
import inspect
import sys
import typing
import uuid
from collections.abc import Iterator, Mapping
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _route_walk import ELIGIBILITY_LISTS, LIBRARY, list_routes
from fastapi import Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.queries.library_filter import LibraryScope
from src.db.repos import library_event_reads
from src.services.library import query
from src.services.library.memories import eligibility


PROJECT = uuid.uuid4()


class BuildCalled(BaseException):
    """Raised by the probe in place of ``query.build``."""


class EveryPerson(Mapping[str, int | None]):
    """The people of a scope when the route's random person id must resolve (the person's photos route
    answers 404 for an unknown person before it builds the list)."""

    def __getitem__(self, key: str) -> int | None:
        return 1

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


def _argument(name: str, annotation: Any, session: Any) -> Any:
    base = (
        typing.get_args(annotation)[0]
        if typing.get_origin(annotation) is typing.Annotated
        else annotation
    )
    if base is AsyncSession:
        return session
    if base is Request:
        return MagicMock(spec=Request)
    if isinstance(base, type) and issubclass(base, BaseModel):
        extra = base.model_config.get('json_schema_extra')
        examples = extra.get('examples') if isinstance(extra, dict) else None
        return base.model_validate(examples[0]) if isinstance(examples, list) else base()
    if name == 'colour':
        return 'red'
    if name == 'image_id':
        return (
            uuid.uuid4().hex
        )  # a photo's wire id is 32 hex digits; the other entities' ids are dashed
    if name.endswith('_id'):
        return str(uuid.uuid4())
    msg = f'no test value for the parameter {name!r}'
    raise AssertionError(msg)


def test_the_library_has_list_routes() -> None:
    paths = {r.path.removeprefix(LIBRARY) for r in list_routes()}
    assert {
        'timeline/buckets',
        'timeline/photos',
        'timeline/locate',
        'photos/{image_id}/neighbours',
        'smart_albums/preview',
        'smart_albums/{smart_album_id}/photos',
        'facets',
    } <= paths


def _a_calendar_album(monkeypatch: pytest.MonkeyPatch) -> None:
    """The candidates of a calendar album read the album and its scope before the list is built."""
    from src.db.queries.library_filter.objects import CalendarAlbumScope
    from src.db.repos import calendar_albums as album_repo
    from src.services.library.calendar import albums

    wanted = uuid.uuid4()
    ref = album_repo.AlbumRef(1, 'calendar_album', 'saved', 'sync')
    monkeypatch.setattr(albums, '_calendar_album', AsyncMock(return_value=(wanted, ref)))
    scope = LibraryScope(
        project_id=PROJECT,
        smart_album_rules={str(wanted): None},
        calendar_albums={str(wanted): CalendarAlbumScope(1, {}, meanings_on=False)},
    )
    monkeypatch.setattr(query, 'library_scope', AsyncMock(return_value=scope))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'route',
    [r for r in list_routes() if r.response_model.__name__ not in ELIGIBILITY_LISTS],
    ids=lambda r: f'{sorted(r.original_route.methods)[0]} {r.path}',
)
async def test_every_library_list_route_builds_through_query_build(
    route: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def probe(*_a: Any, **_k: Any) -> Any:
        raise BuildCalled

    monkeypatch.setattr(query, 'build', probe)
    monkeypatch.setattr(
        query,
        'library_scope',
        AsyncMock(
            return_value=LibraryScope(project_id=PROJECT, blur_max=0.0, person_keys=EveryPerson())
        ),
    )
    # the event's photos route answers 404 for an unknown event before it builds the list
    monkeypatch.setattr(
        library_event_reads,
        'event_row',
        AsyncMock(
            return_value=library_event_reads.EventRow(
                1,
                PROJECT,
                'event',
                dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
                dt.datetime(2026, 1, 2, tzinfo=dt.UTC),
                None,
            )
        ),
    )
    module = sys.modules[route.endpoint.__module__]
    if hasattr(module, 'current_project_id'):
        monkeypatch.setattr(module, 'current_project_id', lambda: PROJECT)
    if module.__name__ == 'src.routers.curation.library_calendar_albums':
        _a_calendar_album(monkeypatch)
    # the candidates read whether meanings are on (a settings document) before the list is built
    monkeypatch.setattr(eligibility, 'meanings_on', AsyncMock(return_value=False))
    session = MagicMock(spec=AsyncSession)
    session.in_transaction.return_value = False
    hints = typing.get_type_hints(route.endpoint, include_extras=True)
    kwargs = {
        name: _argument(name, hints[name], session)
        for name in inspect.signature(route.endpoint).parameters
    }
    with pytest.raises(BuildCalled):
        await route.endpoint(**kwargs)
