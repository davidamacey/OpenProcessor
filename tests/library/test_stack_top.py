"""The top of a stack: its ranking after a run, a person's pick, keep-top, making and breaking a stack.

Offline: the ranking assembled from stored facts (``top_of_each``), the lineage a hand-made stack keeps
from run to run, the one verdict writer, the unstack limit and the operation sentences. Database tests
(``db`` mark, pending the wave run) prove a pick survives a re-run, a second pick withdraws the first,
keep-top is undone, a stack made by hand is answered at once and a hidden photo is in no stack and no count.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import psycopg
import pytest
from _exclusion_worlds import _analyser, _sql, create_person_rule
from _research_seed import make_profile
from sqlalchemy import text

from src.core.exceptions import RequestRejectedError
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_stacks as repo
from src.db.repos.near_dup import GroupToWrite, StoredGroup
from src.db.session import async_session_factory, project_tx
from src.domain.library_operations import OPERATION_SENTENCES
from src.domain.stack_pick import PICKED_LABEL
from src.schemas.curation.library_curate import (
    StackKeepTopRequest,
    StackMakeRequest,
    StacksQuery,
    StackTopRequest,
)
from src.services.library import operations, stacks
from src.services.library.stack_ranking import top_of_each
from src.services.near_duplicates import status
from src.services.near_duplicates.grouping import copied, with_lineage


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

PROJECT = uuid.uuid4()
RUN = uuid.uuid4()
NOON = dt.datetime(2026, 1, 1, 12, tzinfo=dt.UTC)


def _facts(key: int, **kw: Any) -> repo.MemberFacts:
    base: dict[str, Any] = {
        'photo_key': key,
        'pixels': 1_000,
        'taken': NOON,
        'sharpness': None,
        'exposure': None,
        'face_sharpness': None,
        'face_side_px': None,
        'shown': True,
        'pick_group': None,
    }
    return repo.MemberFacts(**{**base, **kw})


def _by_key(*facts: repo.MemberFacts) -> dict[int, repo.MemberFacts]:
    return {f.photo_key: f for f in facts}


# --- the ranking after a run ---------------------------------------------------------------------


def test_the_top_of_each_group_is_its_best_shown_member() -> None:
    a, b = uuid.uuid4(), uuid.uuid4()
    facts = _by_key(
        _facts(1, sharpness=10.0),
        _facts(2, sharpness=90.0),
        _facts(3, sharpness=50.0),
        _facts(4, sharpness=20.0),
        _facts(5, sharpness=80.0),
    )
    tops = top_of_each([(a, [1, 2, 3]), (b, [4, 5])], facts, set(), {})
    assert tops == {a: 2, b: 5}


def test_a_trashed_member_never_stands_for_the_group_while_another_is_shown() -> None:
    gone = _facts(1, sharpness=999.0, shown=False)
    kept = _facts(2, sharpness=1.0)
    group = uuid.uuid4()
    assert top_of_each([(group, [1, 2])], _by_key(gone, kept), set(), {}) == {group: 2}


def test_a_group_with_no_member_shown_is_ranked_among_all_its_members() -> None:
    group = uuid.uuid4()
    facts = _by_key(_facts(1, sharpness=5.0, shown=False), _facts(2, sharpness=9.0, shown=False))
    assert top_of_each([(group, [1, 2])], facts, set(), {}) == {group: 2}


def test_a_utility_photo_never_stands_for_a_group_that_has_another() -> None:
    group = uuid.uuid4()
    facts = _by_key(_facts(1, sharpness=900.0), _facts(2, sharpness=1.0))
    assert top_of_each([(group, [1, 2])], facts, {1}, {}) == {group: 2}


def test_a_tier_with_weight_zero_is_skipped_by_the_stored_top() -> None:
    group = uuid.uuid4()
    facts = _by_key(_facts(1, sharpness=900.0, pixels=10), _facts(2, sharpness=1.0, pixels=99))
    assert top_of_each([(group, [1, 2])], facts, set(), {}) == {group: 1}
    assert top_of_each([(group, [1, 2])], facts, set(), {'sharpness': 0}) == {group: 2}


def test_a_group_none_of_whose_members_has_a_row_is_left_out() -> None:
    assert top_of_each([(uuid.uuid4(), [7, 8])], {}, set(), {}) == {}


# --- a stack made by hand keeps its id ------------------------------------------------------------


def _stored(lineage: uuid.UUID, members: tuple[int, ...], top: int | None = None) -> StoredGroup:
    return StoredGroup(
        lineage_id=lineage,
        representative_id=members[0],
        members=members,
        cosine_to_rep=dict.fromkeys(members, 1.0),
        min_edge_cosine=1.0,
        min_cosine_to_rep=1.0,
        auto_top_key=top,
    )


def _grouped(members: tuple[int, ...]) -> Any:
    from src.domain.near_dup import Group

    return Group(
        members=members,
        representative=members[0],
        cosine_to_rep=dict.fromkeys(members, 0.97),
        min_edge_cosine=0.96,
        min_cosine_to_rep=0.97,
    )


def test_the_next_run_gives_a_hand_made_stack_the_lineage_it_was_answered_with() -> None:
    manual = uuid.uuid4()
    parent = [_stored(manual, (3, 5, 9))]
    written = with_lineage([_grouped((3, 5, 9))], parent, [uuid.uuid4()])
    assert written[0].lineage_id == manual
    assert written[0].members == (3, 5, 9)


def test_a_hand_made_stack_that_gains_a_photo_keeps_its_lineage() -> None:
    manual = uuid.uuid4()
    written = with_lineage([_grouped((3, 5, 9, 11))], [_stored(manual, (3, 5, 9))], [uuid.uuid4()])
    assert written[0].lineage_id == manual


def test_an_untouched_group_carries_its_stored_top_and_a_regrouped_one_is_ranked_anew() -> None:
    lineage = uuid.uuid4()
    carried = copied(_stored(lineage, (1, 2, 3), top=2))
    assert (carried.lineage_id, carried.auto_top_key) == (lineage, 2)
    regrouped = with_lineage([_grouped((1, 2, 3, 4))], [_stored(lineage, (1, 2, 3), top=2)], [])
    assert regrouped[0].auto_top_key is None
    assert isinstance(regrouped[0], GroupToWrite)


# --- one verdict writer, one limit --------------------------------------------------------------


def test_a_stack_writes_its_verdicts_with_the_duplicates_page_writer() -> None:
    assert stacks.write_verdict is status.write_verdict


@asynccontextmanager
async def _transaction(*_a: Any) -> AsyncIterator[None]:
    yield


@pytest.mark.asyncio
async def test_a_stack_over_the_limit_is_refused_with_a_served_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = repo.GroupRow(uuid.uuid4(), uuid.uuid4(), 31, None, 0)
    monkeypatch.setattr(stacks, 'project_tx', _transaction)
    monkeypatch.setattr(
        stacks.timeline,
        'scope_for',
        AsyncMock(return_value=LibraryScope(project_id=PROJECT, stack_run_id=RUN)),
    )
    monkeypatch.setattr(repo, 'group_of_lineage', AsyncMock(return_value=group))
    monkeypatch.setattr(
        repo, 'group_members', AsyncMock(return_value=list(range(stacks.MAX_UNSTACK_MEMBERS + 1)))
    )
    with pytest.raises(RequestRejectedError) as refused:
        await stacks.unstack(AsyncMock(), PROJECT, str(group.lineage_id))
    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'stack_too_large'
    assert str(stacks.MAX_UNSTACK_MEMBERS) in refused.value.detail['message']


def test_the_pick_is_a_stack_operation_with_its_own_sentence() -> None:
    assert OPERATION_SENTENCES['stack_edit']({'step': 'top', 'n_photos': 1}) == (
        'Set the best pick of a stack'
    )


# --- database tests (pending the wave run) --------------------------------------------------------

GROUP_A, GROUP_B = (0, 1, 2), (3, 4, 5)
"""Positions in ``world['keys']``: A holds Ana's two photos and one more, B three others."""


def _seed_run(world: dict[str, Any], groups: list[tuple[int, ...]]) -> list[uuid.UUID]:
    """A current image run holding ``groups`` (positions in ``world['keys']``); their lineage ids."""
    pg, project, keys = world['pg'], world['project'], world['keys']
    lineages = []
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        profile = make_profile(conn, project, 'near_dup_profile')
        made = conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
            "algorithm_version, profile_config_id, profile_revision, finished_at) VALUES (%s, 'image', "
            "'full', 'current', '{}'::jsonb, 'frame', 'v1', %s, %s, now()) RETURNING id",
            (project, *profile),
        ).fetchone()
        assert made is not None
        run = made[0]
        for members in groups:
            lineage = uuid.uuid4()
            lineages.append(lineage)
            row = conn.execute(
                'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
                "member_count, min_edge_cosine, min_cosine_to_rep) VALUES (%s, 'dedup', %s, %s, %s, "
                '0.97, 0.97) RETURNING id',
                (run, lineage, keys[members[0]], len(members)),
            ).fetchone()
            assert row is not None
            group = row[0]
            for m in members:
                conn.execute(
                    'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, '
                    "is_representative, cosine_to_rep) VALUES (%s, 'dedup', %s, %s, %s, 0.97)",
                    (run, keys[m], group, m == members[0]),
                )
    return lineages


def _sharpness(world: dict[str, Any], values: Mapping[int, float]) -> None:
    analyser = _analyser(world['pg'], 'signals')
    for position, value in values.items():
        _sql(
            world['pg'],
            'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness) '
            'VALUES (%s, %s, %s, %s)',
            world['keys'][position], world['project'], analyser, value,
        )  # fmt: skip


async def _open(world: dict[str, Any], lineage: uuid.UUID) -> Any:
    async with async_session_factory()() as session:
        return await stacks.get_stack(session, world['project'], str(lineage))


async def _pick(world: dict[str, Any], lineage: uuid.UUID, position: int, revision: int) -> Any:
    async with async_session_factory()() as session:
        return await stacks.set_top(
            session,
            world['project'],
            str(lineage),
            StackTopRequest(
                image_id=world['ids'][world['keys'][position]], expected_revision=revision
            ),
        )


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_persons_top_survives_a_re_run(world: dict[str, Any]) -> None:
    """The pick is keyed by the stack's lineage id, so a run that rewrites the group (a new group row, a
    new automatic top) leaves the person's pick on top."""
    (lineage, _) = _seed_run(world, [GROUP_A, GROUP_B])
    ids, keys = world['ids'], world['keys']
    _sharpness(world, {0: 10.0, 1: 90.0, 2: 50.0})
    first = await _open(world, lineage)
    assert (first.top_source, first.members[0].image_id) == ('auto', ids[keys[1]])
    picked = await _pick(world, lineage, 2, first.revision)
    assert (picked.top_source, picked.top_image_id) == ('human', ids[keys[2]])
    assert picked.members[0].reasons[0] == PICKED_LABEL
    async with async_session_factory()() as session, project_tx(session, world['project']):
        group = await repo.group_of_lineage(session, await _run_of(session, lineage), lineage)
        assert group is not None
        await repo.set_auto_tops(session, {group.group_id: keys[0]})
    again = await _open(world, lineage)
    assert (again.top_source, again.top_image_id) == ('human', ids[keys[2]])


async def _run_of(session: Any, lineage: uuid.UUID) -> uuid.UUID:
    found = await session.execute(
        text('SELECT run_id FROM near_dup_groups WHERE lineage_id = :l'), {'l': lineage}
    )
    return found.scalar_one()


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_second_pick_withdraws_the_first(world: dict[str, Any]) -> None:
    (lineage, _) = _seed_run(world, [GROUP_A, GROUP_B])
    ids, keys = world['ids'], world['keys']
    first = await _open(world, lineage)
    one = await _pick(world, lineage, 0, first.revision)
    two = await _pick(world, lineage, 2, one.revision)
    assert two.top_image_id == ids[keys[2]]
    marked = _sql(
        world['pg'],
        'SELECT photo_key FROM photo_state WHERE project_id = %s AND stack_pick_group = %s',
        world['project'], lineage,
    )  # fmt: skip
    assert marked == [(keys[2],)]
    async with async_session_factory()() as session, project_tx(session, world['project']):
        live = await repo.live_pick_claims(session, [keys[0], keys[1], keys[2]], lineage)
    assert len(live) == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_pick_made_against_a_stale_revision_is_refused(world: dict[str, Any]) -> None:
    (lineage, _) = _seed_run(world, [GROUP_A, GROUP_B])
    first = await _open(world, lineage)
    await _pick(world, lineage, 1, first.revision)
    with pytest.raises(RequestRejectedError) as refused:
        await _pick(world, lineage, 2, first.revision)
    assert (refused.value.status_code, refused.value.detail['error']) == (409, 'revision_conflict')


@pytest.mark.db
@pytest.mark.asyncio
async def test_keep_top_trashes_the_others_and_the_undo_brings_them_back(
    world: dict[str, Any],
) -> None:
    (lineage, _) = _seed_run(world, [GROUP_B, GROUP_A])
    keys, project = world['keys'], world['project']
    _sharpness(world, {3: 10.0, 4: 90.0, 5: 50.0})
    async with async_session_factory()() as session:
        dry = await stacks.keep_top(
            session, project, str(lineage), StackKeepTopRequest(dry_run=True)
        )
    assert (dry.dry_run, dry.n_photos) == (True, 2)
    async with async_session_factory()() as session:
        done = await stacks.keep_top(session, project, str(lineage), StackKeepTopRequest())
    assert done.op_id is not None

    def trashed() -> set[int]:
        rows = _sql(
            world['pg'],
            'SELECT photo_key FROM photo_state WHERE project_id = %s AND trashed_at IS NOT NULL',
            project,
        )
        return {int(r[0]) for r in rows}

    assert trashed() == {keys[3], keys[5]}
    assert _sql(world['pg'], 'SELECT count(*) FROM photos WHERE project_id = %s', project) == [(8,)]
    await operations.undo_operation(project, done.op_id)
    assert trashed() == set()


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stack_made_by_hand_is_answered_at_once(world: dict[str, Any]) -> None:
    _seed_run(world, [GROUP_A])
    ids, keys, project = world['ids'], world['keys'], world['project']
    async with async_session_factory()() as session:
        made = await stacks.make_stack(
            session, project, StackMakeRequest(image_ids=[ids[keys[6]], ids[keys[7]]])
        )
    assert {m.image_id for m in made.members} == {ids[keys[6]], ids[keys[7]]}
    async with async_session_factory()() as session:
        listed = await stacks.list_stacks(session, project, StacksQuery())
    assert made.group_id in {s.group_id for s in listed.stacks}
    async with async_session_factory()() as session:
        gone = await stacks.unstack(session, project, made.group_id)
    assert gone.changes == {'unstacked': 2}
    async with async_session_factory()() as session:
        after = await stacks.list_stacks(session, project, StacksQuery())
    assert made.group_id not in {s.group_id for s in after.stacks}


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_hidden_photo_is_in_no_stack_and_no_count(world: dict[str, Any]) -> None:
    """``stacks``, ``stacks/{group_id}`` and ``stacks/{group_id}/top`` read through the view clauses: a
    stack holding two photos a hide rule covers has one photo in view, so it is no stack and is not
    counted; a pick of the hidden photo is refused."""
    lineage_a, lineage_b = _seed_run(world, [GROUP_A, GROUP_B])
    ids, keys, project = world['ids'], world['keys'], world['project']
    async with async_session_factory()() as session:
        before = await stacks.list_stacks(session, project, StacksQuery())
    assert (before.total, {s.size for s in before.stacks}) == (2, {3})
    await create_person_rule(world, 'hide')
    async with async_session_factory()() as session:
        after = await stacks.list_stacks(session, project, StacksQuery())
    assert [s.group_id for s in after.stacks] == [str(lineage_b)]
    assert after.total == 1
    opened = await _open(world, lineage_a)
    assert [m.image_id for m in opened.members] == [ids[keys[2]]]
    with pytest.raises(RequestRejectedError) as refused:
        await _pick(world, lineage_a, 0, opened.revision)
    assert refused.value.status_code == 422
