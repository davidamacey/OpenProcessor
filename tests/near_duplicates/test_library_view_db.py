"""A library's near-duplicate routes against rows: its trashed and hidden photos are left out (pending the
wave run: PostgreSQL).

The groups are built by the production run (``full_build``) over seeded photos; the project is then made a
library (``projects.kind``) with a ``photo_state`` row on every photo, some trashed or hidden. The same
reads before the change are the workspace's: they list everything. The statements' plans are in
``tests/db/test_near_dup_visibility_plans.py``.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
import pytest_asyncio

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.schemas.curation import near_duplicates as wire
from src.services.near_duplicates import status as service
from src.services.near_duplicates.build import full_build

from .engine import make_env, patch_space_resolution, seed_images


if TYPE_CHECKING:
    from .engine import Library

pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@pytest_asyncio.fixture(autouse=True)
async def _space(project, monkeypatch: pytest.MonkeyPatch) -> None:
    await patch_space_resolution(monkeypatch, project)


def _make_library(pg: Any, lib: Library, *, trashed: list[str], hidden: list[str]) -> None:
    """The project becomes a library: a ``photo_state`` row on every photo, the named ones trashed or
    hidden."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (lib.project,))
        for name, key in lib.photos.items():
            conn.execute(
                'INSERT INTO photo_state (photo_key, project_id, trashed_at, hidden, revision, '
                'updated_at) VALUES (%s, %s, CASE WHEN %s THEN now() END, %s, 1, now())',
                (key, lib.project, name in trashed, name in hidden),
            )


async def _groups(project: uuid.UUID, *, limit: int = 10, cursor: str | None = None):
    async with async_session_factory()() as session:
        return await service.groups(
            session, project, level='image', purpose='dedup', min_size=2, has_holdout=None,
            cursor=cursor, limit=limit,
        )  # fmt: skip


async def _built(pg, project) -> Library:
    lib = await seed_images(
        pg, project, {'big': ['a1', 'a2', 'a3', 'a4'], 'small': ['b1', 'b2']}, ['s1']
    )
    assert await full_build(await make_env(pg, lib)) is not None
    return lib


async def test_a_workspace_lists_every_member_and_a_library_only_the_shown_ones(
    pg, project
) -> None:
    lib = await _built(pg, project)
    before = await _groups(project)
    assert [g.size for g in before.items] == [4, 2]
    _make_library(pg, lib, trashed=['a1'], hidden=['b1'])
    after = await _groups(project)
    # the big group keeps its three shown members; the small one is left with b2 alone
    assert [g.size for g in after.items] == [3]
    hidden = {lib.wire('a1'), lib.wire('b1')}
    assert after.items[0].representative_id not in hidden
    async with async_session_factory()() as session:
        detail = await service.group(session, project, 'image', uuid.UUID(after.items[0].group_id))
    assert {m.member_id for m in detail.members} == {lib.wire(n) for n in ('a2', 'a3', 'a4')}
    assert sum(m.is_representative for m in detail.members) == 1
    assert detail.group.size == 3


async def test_a_group_left_with_one_shown_member_is_not_found(pg, project) -> None:
    lib = await _built(pg, project)
    small = (await _groups(project)).items[1]
    _make_library(pg, lib, trashed=[], hidden=['b1'])
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as gone:
            await service.group(session, project, 'image', uuid.UUID(small.group_id))
    assert (gone.value.status_code, gone.value.detail['error']) == (404, 'group_not_found')


async def test_a_page_is_filled_past_a_group_the_library_hides(pg, project) -> None:
    lib = await _built(pg, project)
    _make_library(pg, lib, trashed=['a1', 'a2', 'a3'], hidden=[])
    page = await _groups(project, limit=1)
    assert [g.size for g in page.items] == [2]
    assert page.next_cursor is None


async def test_a_pin_on_a_hidden_photo_is_not_listed(pg, project) -> None:
    lib = await _built(pg, project)
    async with async_session_factory()() as session:
        await service.decide(
            session, project,
            wire.NearDupDecisionIn(
                level='image', a_id=lib.wire('a1'), b_id=lib.wire('a2'), decision='same'
            ),
        )  # fmt: skip
    async with async_session_factory()() as session:
        await service.decide(
            session, project,
            wire.NearDupDecisionIn(
                level='image', a_id=lib.wire('a3'), b_id=lib.wire('a4'), decision='different'
            ),
        )  # fmt: skip
    async with async_session_factory()() as session:
        everything = await service.decisions(
            session, project, level=None, member_id=None, cursor=None, limit=10
        )
    assert len(everything.items) == 2
    _make_library(pg, lib, trashed=['a1'], hidden=[])
    async with async_session_factory()() as session:
        shown = await service.decisions(
            session, project, level=None, member_id=None, cursor=None, limit=10
        )
    assert [(d.a_id, d.b_id) for d in shown.items] == [
        tuple(sorted((lib.wire('a3'), lib.wire('a4'))))
    ]
