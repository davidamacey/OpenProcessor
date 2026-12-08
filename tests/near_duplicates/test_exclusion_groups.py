"""The Duplicates page under an exclusion rule, on a real near-duplicate run: a member a hide rule
covers leaves its group, the group's size counts the members in view, and a group left with one
member is gone from the list and by id."""

from __future__ import annotations

import uuid

import psycopg
import pytest
import pytest_asyncio

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.schemas.curation.near_duplicates import NearDupDecisionIn
from src.services import core_duplicates
from src.services.library import exclusions
from src.services.near_duplicates import status as service
from src.services.near_duplicates.build import full_build

from .engine import Library, make_env, patch_space_resolution, seed_images


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@pytest_asyncio.fixture(autouse=True)
async def _space(project, monkeypatch: pytest.MonkeyPatch) -> None:
    await patch_space_resolution(monkeypatch, project)


async def _groups(project: uuid.UUID) -> list[tuple[str, int]]:
    async with async_session_factory()() as session:
        page = await service.groups(
            session, project, level='image', purpose='dedup', min_size=2, has_holdout=None,
            cursor=None, limit=10,
        )  # fmt: skip
    return [(g.group_id, g.size) for g in page.items]


async def _library(pg, project: uuid.UUID) -> Library:
    """Groups ``big`` (a1, a2, a3) and ``small`` (b1, b2) and a single s1 in a built run, in a library
    (a workspace has no exclusion rules, so its groups are not filtered by them); every photo has its
    ``photo_state`` row, a1 and b1 dated 2019-06-01."""
    lib = await seed_images(pg, project, {'big': ['a1', 'a2', 'a3'], 'small': ['b1', 'b2']}, ['s1'])
    await full_build(await make_env(pg, lib))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
        # the seed writes photos only; a library photo has its photo_state row
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
            'SELECT photo_key, project_id, 1, now() FROM photos WHERE project_id = %s '
            'ON CONFLICT DO NOTHING',
            (project,),
        )
        conn.execute(
            "UPDATE photo_state SET taken_local = '2019-06-01 12:00' WHERE photo_key = ANY(%s)",
            ([lib.photos['a1'], lib.photos['b1']],),
        )
    return lib


async def _hide_june_first_2019(project: uuid.UUID) -> None:
    request = ExclusionRuleCreate.model_validate(
        {
            'subject_kind': 'date_range',
            'subject': {'from': '2019-06-01', 'to': '2019-06-01'},
            'level': 'hide',
        }
    )
    async with async_session_factory()() as session:
        await exclusions.create_rule(session, project, request)


async def test_a_hidden_member_leaves_its_group_and_a_group_of_one_is_gone(pg, project) -> None:
    lib = await _library(pg, project)
    big, small = await _groups(project)
    assert (big[1], small[1]) == (3, 2)
    await _hide_june_first_2019(project)
    assert await _groups(project) == [(big[0], 2)]
    async with async_session_factory()() as session:
        detail = await service.group(session, project, 'image', uuid.UUID(big[0]))
    assert {m.member_id for m in detail.members} == {lib.wire('a2'), lib.wire('a3')}
    assert sum(m.is_representative for m in detail.members) == 1
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as gone:
            await service.group(session, project, 'image', uuid.UUID(small[0]))
    assert gone.value.status_code == 404


async def test_a_pinned_pair_with_a_hidden_member_leaves_the_decisions_list(pg, project) -> None:
    lib = await _library(pg, project)
    for a, b in (('a1', 'a2'), ('a2', 'a3')):
        body = NearDupDecisionIn(level='image', a_id=lib.wire(a), b_id=lib.wire(b), decision='same')
        async with async_session_factory()() as session:
            await service.decide(session, project, body)

    async def pairs() -> list[set[str]]:
        async with async_session_factory()() as session:
            page = await service.decisions(
                session, project, level=None, member_id=None, cursor=None, limit=10
            )
        return [{d.a_id, d.b_id} for d in page.items]

    assert len(await pairs()) == 2
    await _hide_june_first_2019(project)
    assert await pairs() == [{lib.wire('a2'), lib.wire('a3')}]


async def test_the_duplicate_totals_leave_out_the_photos_a_rule_hides(
    pg, project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /duplicates/stats`` under the rule: two photos fewer, the group of one gone with both its
    members, and the big group kept with the two members in view."""
    monkeypatch.setattr(core_duplicates, 'embedding_space', service.embedding_space)
    monkeypatch.setattr(core_duplicates, 'current_project_id', lambda: project)
    await _library(pg, project)
    async with async_session_factory()() as session:
        before = await core_duplicates.stats(session)
    assert (before.grouped_images, before.duplicate_groups) == (5, 2)
    await _hide_june_first_2019(project)
    async with async_session_factory()() as session:
        after = await core_duplicates.stats(session)
    assert (after.total_images, after.grouped_images, after.duplicate_groups) == (
        before.total_images - 2,
        2,
        1,
    )
