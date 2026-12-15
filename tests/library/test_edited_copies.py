"""The edited-copy pass: which pairs are found, what is written, what a second pass writes.

Offline: the matching of candidate pairs by cosine (:func:`matches`), the plan of what to write for the groups
the photos are in (:func:`plan_stacks`) and the refusal of an encoder with no cut. The statements (the window,
the camera, no capture time, trashed photos) and the writes are in the ``db`` tests at the end, pending the
wave run: ``.venv/bin/python -m pytest tests/library/test_edited_copies.py tests/db/test_library9_plans.py -m db``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _exclusion_worlds import _sql
from _stack_worlds import seed_run

from src.db.repos import library_edited_copies as edited_repo
from src.db.repos.library_edited_copies import CandidatePair, Held
from src.db.session import async_session_factory, project_tx
from src.domain import edited_copies as rule, raw_pairs
from src.domain.edited_copies import EditedCopyCutMissingError
from src.services.library import (
    edited_copies as service,
    raw_pairs as raw_pair_pass,
    stack_chain,
    stack_pass,
)
from src.services.near_duplicates.runs import Env
from src.services.near_duplicates.vectors import MemberDoc
from tests._fake_args import fake_active_profile, fake_env


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


CUT = 0.90
CAMERA = ('SONY', 'ILCE-7M3')
G1, G2 = uuid.UUID(int=1), uuid.UUID(int=2)


def pair(
    edit: int,
    other: int,
    software: str | None = 'Snapseed 2.0',
    other_sw: str | None = None,
    gap_s: float = 0.0,
) -> CandidatePair:
    return CandidatePair(edit, other, software, other_sw, CAMERA[1], gap_s)


def test_an_edit_matches_its_original() -> None:
    found = service.matches([pair(100, 1)], {(100, 1): 0.95}, CUT, {})
    assert found == {100: (1, 0.95)}


def test_a_burst_of_one_software_is_no_pair() -> None:
    frames = [pair(1, 2, None, None), pair(2, 1, None, None), pair(1, 3, 'Ver.1.0', 'Ver.1.0')]
    assert service.matches(frames, {(1, 2): 0.99, (2, 1): 0.99, (1, 3): 0.99}, CUT, {}) == {}


def test_the_edit_of_burst_frame_k_matches_frame_k_not_the_next() -> None:
    pairs = [pair(100, 10), pair(100, 11), pair(100, 12)]
    cosines = {(100, 10): 0.96, (100, 11): 0.93, (100, 12): 0.91}
    assert service.matches(pairs, cosines, CUT, {}) == {100: (10, 0.96)}


def test_the_edit_of_burst_frame_k_matches_the_frame_taken_at_its_own_time() -> None:
    pairs = [pair(100, 10), pair(100, 11, gap_s=0.4)]
    cosines = {(100, 10): 0.959, (100, 11): 0.971}
    assert service.matches(pairs, cosines, CUT - 0.05, {}) == {100: (10, 0.959)}


def test_the_unedited_side_never_looks_for_an_original() -> None:
    reverse = pair(1, 100, None, 'Snapseed 2.0')
    assert service.matches([reverse], {(1, 100): 0.99}, CUT, {}) == {}


def test_a_pair_under_the_cut_or_without_a_vector_is_not_stacked() -> None:
    pairs = [pair(100, 1), pair(101, 2)]
    assert service.matches(pairs, {(100, 1): 0.85}, CUT, {}) == {}


def test_an_edit_the_person_unstacked_is_not_matched_again() -> None:
    pairs = [pair(100, 1), pair(101, 2)]
    cosines = {(100, 1): 0.96, (101, 2): 0.96}
    # the verdict is keyed as order_pair orders the two photos, whichever of them is the edit
    found = service.matches(pairs, cosines, CUT, {(1, 100): 'different', (2, 101): 'same'})
    assert found == {101: (2, 0.96)}


def test_an_edit_whose_best_original_was_unstacked_falls_to_the_next_original() -> None:
    pairs = [pair(100, 10), pair(100, 11, gap_s=0.4)]
    cosines = {(100, 10): 0.97, (100, 11): 0.96}
    assert service.matches(pairs, cosines, CUT, {(10, 100): 'different'}) == {100: (11, 0.96)}


@pytest.mark.asyncio
async def test_the_pass_reads_the_live_verdicts_and_never_stacks_an_unstacked_edit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read: list[Any] = []
    written: list[Any] = []

    async def verdicts(env: Any) -> dict[tuple[int, int], str]:
        read.append(env)
        return {(1, 100): 'different'}

    async def pairs(_env: Any, page: Any) -> list[CandidatePair]:
        return [pair(100, 1)]

    async def cosines(_env: Any, _pairs: Any) -> dict[tuple[int, int], float]:
        return {(100, 1): 0.99}

    async def one_page(_env: Any, _touched: Any, _full: Any) -> AsyncIterator[list[int]]:
        yield [100]

    async def apply(*args: Any) -> stack_pass.Outcome:
        written.append(args)
        return stack_pass.Outcome()

    monkeypatch.setattr(rule, 'EDITED_COPY_CUT_BY_ENCODER', {'pe': CUT})
    monkeypatch.setattr(stack_pass, 'live_verdicts', verdicts)
    monkeypatch.setattr(stack_pass, 'page_keys', one_page)
    monkeypatch.setattr(stack_pass, 'apply', apply)
    monkeypatch.setattr(service, '_edit_pairs', pairs)
    monkeypatch.setattr(service, '_cosines', cosines)
    env: Any = SimpleNamespace(plan=SimpleNamespace(space_key='pe_core_l14_336_v1'))
    done = await service.stack_edited_copies(env, uuid.uuid4(), {100})
    assert read == [env]
    assert written == []
    assert (done.stacks, done.joined, done.edits) == (0, 0, 0)


def held(group: uuid.UUID, reason: str, rep: int, count: int = 2) -> Held:
    return Held(group, reason, rep, count)


def test_two_loose_photos_make_one_stack_with_all_the_edits_of_the_original() -> None:
    plan = stack_pass.plan_stacks({100: (1, 0.95), 101: (1, 0.92)}, {})
    assert plan.stacks == (stack_pass.NewStack(1, ((100, 0.95), (101, 0.92))),)
    assert plan.joins == ()


def test_an_original_in_a_group_takes_its_edit_in_and_the_reason_stays() -> None:
    plan = stack_pass.plan_stacks({100: (1, 0.95)}, {1: held(G1, 'near_copy', 1)})
    assert plan.stacks == ()
    assert plan.joins == (stack_pass.Join(100, 1, G1, 0.95),)


def test_an_edit_in_a_near_copy_group_takes_its_original_in() -> None:
    plan = stack_pass.plan_stacks({100: (1, 0.95)}, {100: held(G1, 'near_copy', 100)})
    assert plan.joins == (stack_pass.Join(1, 100, G1, 0.95),)


def test_an_edit_already_stacked_with_another_original_keeps_that_stack() -> None:
    plan = stack_pass.plan_stacks({100: (1, 0.95)}, {100: held(G1, 'edited_copy', 2)})
    assert plan.empty


def test_photos_in_two_different_groups_are_left_alone() -> None:
    plan = stack_pass.plan_stacks(
        {100: (1, 0.95)}, {1: held(G1, 'near_copy', 1), 100: held(G2, 'near_copy', 100)}
    )
    assert plan.empty


def test_a_second_pass_writes_nothing() -> None:
    best = {100: (1, 0.95), 101: (1, 0.92)}
    first = stack_pass.plan_stacks(best, {})
    assert not first.empty
    both = held(G1, 'edited_copy', 1, 3)
    again = stack_pass.plan_stacks(best, {1: both, 100: both, 101: both})
    assert again.empty


def test_an_original_joins_only_one_group() -> None:
    plan = stack_pass.plan_stacks(
        {100: (1, 0.95), 101: (1, 0.94)},
        {100: held(G1, 'near_copy', 100), 101: held(G2, 'near_copy', 101)},
    )
    assert [j.photo_key for j in plan.joins] == [1]


@pytest.mark.asyncio
async def test_an_encoder_without_a_cut_refuses_before_any_read() -> None:
    env: Any = SimpleNamespace(plan=SimpleNamespace(space_key='some_other_encoder_v1'))
    with pytest.raises(EditedCopyCutMissingError):
        await service.stack_edited_copies(env, uuid.uuid4(), None)


@pytest.mark.asyncio
@pytest.mark.parametrize('space_key', ['pe_core_l14_336_v1', 'mobileclip2_s2_v2'])
async def test_each_core_encoder_has_a_cut_so_its_pass_runs(
    space_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_pages(*_a: Any) -> AsyncIterator[list[int]]:
        empty: list[list[int]] = []
        for page in empty:
            yield page

    async def no_verdicts(_env: Any) -> dict[tuple[int, int], str]:
        return {}

    monkeypatch.setattr(stack_pass, 'page_keys', no_pages)
    monkeypatch.setattr(stack_pass, 'live_verdicts', no_verdicts)
    env: Any = SimpleNamespace(plan=SimpleNamespace(space_key=space_key))
    assert await service.stack_edited_copies(env, uuid.uuid4(), None) == stack_pass.Outcome()


T1 = dt.datetime.fromisoformat('2024-05-01T10:00:00')
T2 = dt.datetime.fromisoformat('2024-05-01T11:30:00')


def _set(
    world: dict[str, Any], position: int, taken: dt.datetime | None, software: str | None
) -> None:
    key = world['keys'][position]
    _sql(
        world['pg'],
        'UPDATE photo_capture SET taken_local = %s, camera_make = %s, camera_model = %s, software = %s '
        'WHERE photo_key = %s',
        taken, CAMERA[0], CAMERA[1], software, key,
    )  # fmt: skip
    _sql(world['pg'], 'UPDATE photo_state SET taken_local = %s WHERE photo_key = %s', taken, key)


def _vector(angle: float) -> np.ndarray:
    return np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)


def _env(world: dict[str, Any]) -> Env:
    @asynccontextmanager
    async def scope() -> AsyncIterator[Any]:
        async with async_session_factory()() as session, project_tx(session, world['project']):
            yield session

    plan: Any = SimpleNamespace(space_key='pe_core_l14_336_v1')
    return Env(
        scope=scope,
        project_id=world['project'],
        profile=fake_active_profile(),
        plan=plan,
        job_id=None,
    )


def _groups(world: dict[str, Any]) -> dict[tuple[int, ...], str]:
    rows = _sql(
        world['pg'],
        'SELECT g.reason, array_agg(m.member_id ORDER BY m.member_id) FROM near_dup_groups g '
        'JOIN near_dup_members m ON m.group_id = g.id WHERE g.project_id = %s GROUP BY g.id, g.reason',
        world['project'],
    )
    index = {k: i for i, k in enumerate(world['keys'])}
    return {tuple(index[k] for k in members): reason for reason, members in rows}


@pytest.fixture
def pass_world(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Photo 0 and its edit 1 at T1; burst frames 2 and 3 and the edit 4 of frame 3 at T2; photo 5, an
    edit with no capture time, whose vector is as near as the others."""
    monkeypatch.setattr(rule, 'EDITED_COPY_CUT_BY_ENCODER', {'pe': 0.90})
    for position, taken, software in (
        (0, T1, None), (1, T1, 'Snapseed 2.0'),
        (2, T2, None), (3, T2, None), (4, T2, 'Snapseed 2.0'),
        (5, None, 'Snapseed 2.0'),
    ):  # fmt: skip
        _set(world, position, taken, software)
    vectors = {
        0: _vector(0.0), 1: _vector(0.2), 2: _vector(1.0), 3: _vector(1.8), 4: _vector(1.7), 5: _vector(0.1),
    }  # fmt: skip

    async def fetch(_env: Env, keys: Any) -> dict[int, MemberDoc]:
        by_key = {k: vectors[i] for i, k in enumerate(world['keys']) if i in vectors}
        return {k: MemberDoc(k, by_key[k]) for k in keys if k in by_key}

    monkeypatch.setattr(service, 'fetch_members', fetch)
    monkeypatch.setattr(
        stack_pass, 'fetch_members', fetch
    )  # the joins of the shared writer read the same vectors
    seed_run(world, [])
    return world


def _current_run(world: dict[str, Any]) -> uuid.UUID:
    rows = _sql(
        world['pg'],
        "SELECT id FROM near_dup_runs WHERE project_id = %s AND status = 'current'",
        world['project'],
    )
    return rows[0][0]


async def _run_pass(world: dict[str, Any]) -> stack_pass.Outcome:
    return await service.stack_edited_copies(_env(world), _current_run(world), None)


@pytest.mark.db
@pytest.mark.asyncio
async def test_pairs_are_stacked_and_a_burst_frame_is_not(pass_world: dict[str, Any]) -> None:
    done = await _run_pass(pass_world)
    assert (done.stacks, done.joined) == (2, 0)
    assert _groups(pass_world) == {(0, 1): 'edited_copy', (3, 4): 'edited_copy'}
    top = _sql(
        pass_world['pg'],
        'SELECT auto_top_key FROM near_dup_groups WHERE project_id = %s AND representative_id = %s',
        pass_world['project'], pass_world['keys'][3],
    )  # fmt: skip
    assert top == [(pass_world['keys'][3],)]


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_edit_the_person_unstacked_is_not_stacked_again(
    pass_world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = pass_world['keys']

    async def verdicts(_env: Env) -> dict[tuple[int, int], str]:
        return {(min(keys[0], keys[1]), max(keys[0], keys[1])): 'different'}

    monkeypatch.setattr(stack_pass, 'live_verdicts', verdicts)
    await _run_pass(pass_world)
    assert _groups(pass_world) == {(3, 4): 'edited_copy'}


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_second_run_of_the_pass_writes_nothing(pass_world: dict[str, Any]) -> None:
    await _run_pass(pass_world)
    before = _groups(pass_world)
    again = await _run_pass(pass_world)
    assert (again.stacks, again.joined) == (0, 0)
    assert _groups(pass_world) == before


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_with_no_capture_time_is_never_a_candidate(
    pass_world: dict[str, Any],
) -> None:
    await _run_pass(pass_world)
    assert all(5 not in members for members in _groups(pass_world))
    async with _env(pass_world).scope() as session:
        pairs = await edited_repo.candidate_pairs(
            session, pass_world['project'], [pass_world['keys'][5]]
        )
    assert pairs == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_in_a_near_copy_stack_is_joined_and_the_reason_stays(
    pass_world: dict[str, Any],
) -> None:
    run = _current_run(pass_world)
    keys = pass_world['keys']
    group = _sql(
        pass_world['pg'],
        'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, member_count, '
        "min_edge_cosine, min_cosine_to_rep, auto_top_key) VALUES (%s, 'dedup', gen_random_uuid(), %s, 2, 0.99, 0.99, %s) "
        'RETURNING id',
        run, keys[0], keys[0],
    )[0]  # fmt: skip
    for key in (keys[0], keys[6]):
        _sql(
            pass_world['pg'],
            "INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, cosine_to_rep) "
            "VALUES (%s, 'dedup', %s, %s, %s, 0.99)",
            run, key, group[0], key == keys[0],
        )  # fmt: skip
    await _run_pass(pass_world)
    reasons = _groups(pass_world)
    assert reasons[(0, 1, 6)] == 'near_copy'
    assert 'edited_copy' not in [r for m, r in reasons.items() if 0 in m]


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_encoder_without_a_cut_writes_nothing(
    pass_world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rule, 'EDITED_COPY_CUT_BY_ENCODER', {})
    with pytest.raises(EditedCopyCutMissingError):
        await _run_pass(pass_world)
    assert _groups(pass_world) == {}


# --- the call after an image-level run -------------------------------------------------------------


@pytest.fixture
def pass_calls(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    calls: list[Any] = []

    async def stack(env: Any, run: Any, touched: Any) -> stack_pass.Outcome:
        calls.append((run, touched))
        return stack_pass.Outcome()

    async def no_raw_pairs(*_a: Any) -> raw_pair_pass.Result:
        return raw_pair_pass.Result()

    monkeypatch.setattr(service, 'stack_edited_copies', stack)
    monkeypatch.setattr(raw_pair_pass, 'stack_raw_pairs', no_raw_pairs)
    return calls


@pytest.mark.asyncio
async def test_a_library_run_stacks_the_edited_copies_of_the_photos_it_touched(
    bound_library: Any, pass_calls: list[Any]
) -> None:
    run = uuid.uuid4()
    await stack_chain.after_image_run(fake_env(SimpleNamespace()), run, {3, 4})
    assert pass_calls == [(run, {3, 4})]


@pytest.mark.asyncio
async def test_a_refused_pass_leaves_the_run_standing(
    bound_library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_a: Any) -> stack_pass.Outcome:
        raise EditedCopyCutMissingError('no cut')

    monkeypatch.setattr(service, 'stack_edited_copies', refuse)
    done = await stack_chain.after_image_run(fake_env(SimpleNamespace()), uuid.uuid4(), None)
    assert done is not None
    assert done.refused == 'no cut'


@pytest.mark.asyncio
async def test_any_other_failure_of_the_pass_ends_the_job(
    bound_library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*_a: Any) -> stack_pass.Outcome:
        raise RuntimeError('db')

    monkeypatch.setattr(service, 'stack_edited_copies', fail)
    with pytest.raises(RuntimeError):
        await stack_chain.after_image_run(fake_env(SimpleNamespace()), uuid.uuid4(), None)


@pytest.mark.asyncio
async def test_a_curation_project_has_no_stacks_to_complete(
    workspace_record: Any, pass_calls: list[Any]
) -> None:
    from src.config.project_context import bind_project

    with bind_project(workspace_record):
        await stack_chain.after_image_run(fake_env(SimpleNamespace()), uuid.uuid4(), None)
    assert pass_calls == []


# --- the reason a run carries -----------------------------------------------------------------------


def test_an_untouched_group_keeps_its_reason_into_an_incremental_run() -> None:
    from src.db.repos.near_dup import StoredGroup
    from src.services.near_duplicates.grouping import copied

    stored = StoredGroup(G1, 1, (1, 2), {1: 1.0, 2: 0.9}, 0.9, 0.9, 1, 'edited_copy')
    assert copied(stored).reason == 'edited_copy'
    assert copied(StoredGroup(G1, 1, (1, 2), {}, 1.0, 1.0)).reason == 'near_copy'


def test_a_snapshot_of_an_edited_stack_puts_it_back_as_one() -> None:
    from src.db.repos.library_stacks import GroupSnapshot

    snap = GroupSnapshot(G1, 1, (1, 2), (1.0, 0.9), 0.9, 0.9, 1, 'edited_copy')
    again = GroupSnapshot.from_json(snap.to_json())
    assert again == snap
    assert again.to_write().reason == 'edited_copy'


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_group_written_with_a_reason_is_read_back_with_it(
    pass_world: dict[str, Any],
) -> None:
    from src.db.repos.near_dup import load_groups

    await _run_pass(pass_world)
    async with _env(pass_world).scope() as session:
        groups = await load_groups(session, _current_run(pass_world), 'dedup')
    assert sorted(g.reason for g in groups) == ['edited_copy', 'edited_copy']


# --- the stack answer ----------------------------------------------------------------------------------


def test_every_reason_a_stack_can_have_has_a_served_label() -> None:
    from typing import get_args

    from src.db.models.near_dup import STACK_REASONS
    from src.domain.stack_words import REASON_LABELS, reason_label
    from src.schemas.curation.library_curate import StackReason

    assert set(get_args(StackReason)) == set(STACK_REASONS) == set(REASON_LABELS)
    assert reason_label('edited_copy') == 'Edited copy'
    with pytest.raises(KeyError):
        reason_label('burst')


def test_the_stack_reason_check_and_the_rule_agree() -> None:
    from src.db.models.near_dup import STACK_REASONS

    assert {rule.NEAR_COPY, rule.EDITED_COPY, raw_pairs.RAW_PAIR} == set(STACK_REASONS)


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_edited_stack_is_served_with_its_reason_and_the_original_on_top(
    pass_world: dict[str, Any],
) -> None:
    from src.schemas.curation.library_curate import StacksQuery
    from src.services.library import stacks

    await _run_pass(pass_world)
    project, ids, keys = pass_world['project'], pass_world['ids'], pass_world['keys']
    async with async_session_factory()() as session:
        listed = await stacks.list_stacks(session, project, StacksQuery())
        assert {s.reason for s in listed.stacks} == {'edited_copy'}
        assert {s.reason_label for s in listed.stacks} == {'Edited copy'}
        by_top = {s.top.image_id: s.group_id for s in listed.stacks}
        assert set(by_top) == {ids[keys[0]], ids[keys[3]]}
        one = await stacks.get_stack(session, project, by_top[ids[keys[0]]])
    assert (one.reason, one.top_image_id, one.top_source) == ('edited_copy', ids[keys[0]], 'auto')
    assert one.members[0].reasons[0] == 'The unedited original'


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_ranking_never_picks_a_top_for_an_edited_stack(
    pass_world: dict[str, Any],
) -> None:
    from src.db.repos import library_stacks as stack_repo

    await _run_pass(pass_world)
    async with _env(pass_world).scope() as session:
        run = _current_run(pass_world)
        redo = await stack_repo.groups_needing_a_top(session, run, None, 100, redo=True)
    assert redo == []
