"""The trash: move in, restore, and the list (newest trashed first, days left, retention)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import psycopg
import pytest

from src.config.retention import TRASH_RETENTION_DAYS
from src.db.session import async_session_factory
from src.schemas.curation.library_organise import LibrarySelection
from src.services.library import tiles, trash
from src.services.library.annotations import restore_act, run_photo_act, trash_act


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_organise_seed import OrganiseWorld, organise_world


pytestmark = [pytest.mark.db]


@pytest.fixture
def world(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> OrganiseWorld:
    monkeypatch.setattr(tiles, 'project_api_base', lambda: '/curation/projects/shelf')
    return organise_world(pg, 'trash', 6)


def _move(world: OrganiseWorld, act: Any, *indexes: int) -> Any:
    sel = LibrarySelection(image_ids=world.image_ids(*indexes))
    return asyncio.run(run_photo_act(world.project, act, sel, dry=False))


def _list(world: OrganiseWorld, **kw: Any) -> Any:
    async def go() -> Any:
        async with async_session_factory()() as session:
            return await trash.list_trash(session, world.project, cursor=None, limit=100, **kw)

    return asyncio.run(go())


def _trashed_at(world: OrganiseWorld, offsets_days: dict[int, int]) -> None:
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        for index, days in offsets_days.items():
            conn.execute(
                'UPDATE photo_state SET trashed_at = now() - make_interval(days => %s) '
                'WHERE photo_key = %s',
                (days, world.keys[index]),
            )


def test_trash_then_restore_moves_photos_out_of_and_back_into_the_library(
    world: OrganiseWorld,
) -> None:
    gone = _move(world, trash_act(), 0, 1)
    assert gone.n_photos == 2
    assert world.state(world.keys[0])[4] is True
    assert _move(world, trash_act(), 0).n_photos == 0, 'a photo already in the trash is skipped'
    back = _move(world, restore_act(), 0)
    assert back.n_photos == 1
    assert world.state(world.keys[0])[4] is False
    assert [t.image_id for t in _list(world).photos] == world.image_ids(1)


def test_the_list_is_newest_trashed_first_with_days_left_and_the_retention(
    world: OrganiseWorld,
) -> None:
    _move(world, trash_act(), 0, 1, 2)
    _trashed_at(world, {0: 10, 1: TRASH_RETENTION_DAYS + 10, 2: 0})
    page = _list(world)
    assert page.retention_days == TRASH_RETENTION_DAYS
    assert [t.image_id for t in page.photos] == world.image_ids(2, 0, 1)
    assert [t.days_left for t in page.photos] == [
        TRASH_RETENTION_DAYS,
        TRASH_RETENTION_DAYS - 10,
        0,
    ]
    assert page.total == 3
    assert all('trashed' in t.badges for t in page.photos)
