"""The RAW+JPEG pass and its call after a run (plan 17 section 7, lane CQ10).

Offline first: the pass over stubbed reads (what it asks the repository, what it writes, what it counts, what
it refuses) and the chain (the order of the passes, ``after_time_change``). The statements and the writes
against the database are the ``db`` tests at the end, pending the wave run:
``.venv/bin/python -m pytest tests/library/test_raw_pair_pass.py tests/db/test_library9_plans.py -m db``.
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

from src.db.repos import library_raw_pairs as repo
from src.db.session import async_session_factory, project_tx
from src.domain import edited_copies as edit_rule, raw_pairs as rule
from src.domain.edited_copies import EditedCopyCutMissingError
from src.services.library import edited_copies, raw_pairs as service, stack_chain, stack_pass
from src.services.near_duplicates.runs import Env
from src.services.near_duplicates.vectors import MemberDoc
from tests._fake_args import fake_active_profile, fake_env


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

T1 = dt.datetime.fromisoformat('2024-05-01T10:00:00')
T2 = dt.datetime.fromisoformat('2024-05-01T11:30:00')
CAMERA = ('SONY', 'ILCE-7M3')


def facts(key: int, name: str, taken: dt.datetime = T1, model: str = CAMERA[1]) -> rule.Facts:
    return rule.Facts(key, name, taken, False, None, CAMERA[0], model, 6000, 4000)


@asynccontextmanager
async def _scope() -> AsyncIterator[Any]:
    yield SimpleNamespace()


def _env(space_key: str = 'pe_core_l14_336_v1') -> Env:
    plan: Any = SimpleNamespace(space_key=space_key)
    return Env(
        scope=_scope, project_id=uuid.uuid4(), profile=fake_active_profile(), plan=plan, job_id=None
    )


class _Stubs:
    """The reads of one pass, and the writes it asks for."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.pairs: list[tuple[int, int]] = []
        self.known: dict[int, rule.Facts] = {}
        self.vectors: dict[int, np.ndarray] = {}
        self.decisions: dict[tuple[int, int], str] = {}
        self.neighbour_calls: list[list[int]] = []
        self.written: list[tuple[str, dict[int, tuple[int, float]]]] = []
        monkeypatch.setattr(edit_rule, 'EDITED_COPY_CUT_BY_ENCODER', {'pe': 0.90})
        monkeypatch.setattr(repo, 'neighbours', self.neighbours)
        monkeypatch.setattr(repo, 'facts', self.facts)
        monkeypatch.setattr(service, 'fetch_members', self.fetch)
        monkeypatch.setattr(stack_pass, 'live_verdicts', self.broken)
        monkeypatch.setattr(stack_pass, 'apply', self.apply)

    async def neighbours(self, _s: Any, _p: Any, keys: Any) -> list[tuple[int, int]]:
        self.neighbour_calls.append(list(keys))
        return [p for p in self.pairs if p[0] in keys]

    async def facts(self, _s: Any, _p: Any, keys: Any) -> dict[int, rule.Facts]:
        return {k: self.known[k] for k in keys if k in self.known}

    async def fetch(self, _e: Any, keys: Any) -> dict[int, MemberDoc]:
        return {k: MemberDoc(k, self.vectors[k]) for k in keys if k in self.vectors}

    async def broken(self, _e: Any) -> dict[tuple[int, int], str]:
        return self.decisions

    async def apply(
        self, _e: Any, _r: Any, reason: str, best: dict[int, tuple[int, float]]
    ) -> stack_pass.Outcome:
        self.written.append((reason, best))
        return stack_pass.Outcome(stacks=len(best), edits=len(best))


def _pair_world(stubs: _Stubs) -> None:
    stubs.known = {1: facts(1, 'a/DSC_1.ARW'), 2: facts(2, 'b/DSC_1.JPG')}
    stubs.pairs = [(1, 2), (2, 1)]
    stubs.vectors = {1: np.array([1.0, 0.0]), 2: np.array([0.6, 0.8])}


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch) -> _Stubs:
    found = _Stubs(monkeypatch)

    async def one_page(_env: Any, touched: Any, _full: Any) -> AsyncIterator[list[int]]:
        yield sorted(touched)

    monkeypatch.setattr(stack_pass, 'page_keys', one_page)
    return found


@pytest.mark.asyncio
async def test_a_raw_and_its_still_are_written_as_a_raw_pair_with_their_cosine(
    stubs: _Stubs,
) -> None:
    _pair_world(stubs)
    # equal aspect confirms the pair; the stored cosine is what the group is written with
    done = await service.stack_raw_pairs(_env(), uuid.uuid4(), {1})
    ((reason, best),) = stubs.written
    assert (reason, list(best)) == ('raw_pair', [1])
    assert best[1][0] == 2
    assert best[1][1] == pytest.approx(0.6)
    assert (done.written.stacks, done.ambiguous, done.unscored) == (1, 0, 0)


@pytest.mark.asyncio
async def test_the_partner_of_a_touched_photo_is_read_for_its_own_neighbours(stubs: _Stubs) -> None:
    _pair_world(stubs)
    await service.stack_raw_pairs(_env(), uuid.uuid4(), {1})
    assert stubs.neighbour_calls == [[1], [2]]


@pytest.mark.asyncio
async def test_a_still_claimed_by_two_raws_is_ambiguous_even_when_only_one_was_touched(
    stubs: _Stubs,
) -> None:
    _pair_world(stubs)
    stubs.known[3] = facts(3, 'c/DSC_2.ARW')
    stubs.pairs += [(2, 3), (3, 2)]
    stubs.vectors[3] = np.array([1.0, 0.0])
    done = await service.stack_raw_pairs(_env(), uuid.uuid4(), {1})
    assert stubs.written == []
    assert done.ambiguous == 2


@pytest.mark.asyncio
async def test_a_pair_a_person_broke_is_not_written(stubs: _Stubs) -> None:
    _pair_world(stubs)
    stubs.decisions = {(1, 2): 'different'}
    await service.stack_raw_pairs(_env(), uuid.uuid4(), {1})
    assert stubs.written == []


@pytest.mark.asyncio
async def test_another_body_is_no_pair(stubs: _Stubs) -> None:
    _pair_world(stubs)
    stubs.known[2] = facts(2, 'b/DSC_1.JPG', model='ILCE-9')
    await service.stack_raw_pairs(_env(), uuid.uuid4(), {1})
    assert stubs.written == []


@pytest.mark.asyncio
async def test_a_pair_with_no_stored_vector_is_counted_and_not_written(stubs: _Stubs) -> None:
    _pair_world(stubs)
    del stubs.vectors[2]
    done = await service.stack_raw_pairs(_env(), uuid.uuid4(), {1})
    assert stubs.written == []
    assert done.unscored == 1


@pytest.mark.asyncio
async def test_an_encoder_with_no_cut_refuses_the_pass_before_any_read(
    stubs: _Stubs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(edit_rule, 'EDITED_COPY_CUT_BY_ENCODER', {})
    with pytest.raises(EditedCopyCutMissingError):
        await service.stack_raw_pairs(_env(), uuid.uuid4(), {1})
    assert stubs.neighbour_calls == []


# --- the call after a run ------------------------------------------------------------------------------


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    seen: list[tuple[str, Any]] = []

    async def edited(env: Any, run: Any, touched: Any) -> stack_pass.Outcome:
        seen.append(('edited', touched))
        return stack_pass.Outcome()

    async def raw(env: Any, run: Any, touched: Any) -> service.Result:
        seen.append(('raw', touched))
        return service.Result()

    monkeypatch.setattr(edited_copies, 'stack_edited_copies', edited)
    monkeypatch.setattr(service, 'stack_raw_pairs', raw)
    return seen


@pytest.mark.asyncio
async def test_a_run_stacks_the_edited_copies_then_the_raw_pairs(
    bound_library: Any, calls: list[tuple[str, Any]]
) -> None:
    await stack_chain.after_image_run(fake_env(SimpleNamespace()), uuid.uuid4(), {3, 4})
    assert calls == [('edited', {3, 4}), ('raw', {3, 4})]


@pytest.mark.asyncio
async def test_a_refused_edited_pass_leaves_the_raw_pass_unrun(
    bound_library: Any, calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_a: Any) -> stack_pass.Outcome:
        raise EditedCopyCutMissingError('no cut')

    monkeypatch.setattr(edited_copies, 'stack_edited_copies', refuse)
    await stack_chain.after_image_run(fake_env(SimpleNamespace()), uuid.uuid4(), None)
    assert calls == []


@pytest.mark.asyncio
async def test_a_failure_of_the_raw_pass_ends_the_job(
    bound_library: Any, calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*_a: Any) -> service.Result:
        raise RuntimeError('db')

    monkeypatch.setattr(service, 'stack_raw_pairs', fail)
    with pytest.raises(RuntimeError):
        await stack_chain.after_image_run(fake_env(SimpleNamespace()), uuid.uuid4(), None)


@pytest.mark.asyncio
async def test_a_time_change_with_no_photo_runs_nothing(
    bound_library: Any, calls: list[tuple[str, Any]]
) -> None:
    assert not await stack_chain.after_time_change(uuid.uuid4(), set())
    assert calls == []


@pytest.mark.asyncio
async def test_a_time_change_of_a_library_with_no_current_run_runs_nothing(
    bound_library: Any, calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none(*_a: Any) -> None:
        return None

    @asynccontextmanager
    async def scope(_project: Any) -> AsyncIterator[Any]:
        yield SimpleNamespace()

    monkeypatch.setattr(stack_chain, '_project_scope', scope)
    monkeypatch.setattr(stack_chain.repo, 'current_run', none)
    assert not await stack_chain.after_time_change(uuid.uuid4(), {1, 2})
    assert calls == []


@pytest.mark.asyncio
async def test_a_time_change_runs_both_passes_for_the_photos_and_ranks_the_run(
    bound_library: Any, calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = SimpleNamespace(id=uuid.uuid4())
    ranked: list[Any] = []

    async def current(*_a: Any) -> Any:
        return run

    async def yes(*_a: Any) -> bool:
        return True

    async def profile(*_a: Any) -> Any:
        return SimpleNamespace()

    async def plan(*_a: Any) -> Any:
        return SimpleNamespace(space_key='pe_core_l14_336_v1')

    async def rank(scope: Any, project: Any, run_id: Any) -> int:
        ranked.append(run_id)
        return 0

    @asynccontextmanager
    async def scope(_project: Any) -> AsyncIterator[Any]:
        yield SimpleNamespace()

    monkeypatch.setattr(stack_chain, '_project_scope', scope)
    monkeypatch.setattr(stack_chain.repo, 'current_run', current)
    monkeypatch.setattr(stack_chain.profiles, 'has_active_profile', yes)
    monkeypatch.setattr(stack_chain.profiles, 'active_profile', profile)
    monkeypatch.setattr(stack_chain, 'level_plan', plan)
    monkeypatch.setattr(stack_chain, 'rank_stacks', rank)
    assert await stack_chain.after_time_change(uuid.uuid4(), {1, 2})
    assert calls == [('edited', {1, 2}), ('raw', {1, 2})]
    assert ranked == [run.id]


@pytest.mark.asyncio
async def test_a_curation_project_has_no_raw_pairs_to_complete(
    workspace_record: Any, calls: list[tuple[str, Any]]
) -> None:
    from src.config.project_context import bind_project

    with bind_project(workspace_record):
        await stack_chain.after_image_run(fake_env(SimpleNamespace()), uuid.uuid4(), None)
        assert not await stack_chain.after_time_change(uuid.uuid4(), {1})
    assert calls == []


# --- the database (pending the wave run) ----------------------------------------------------------------


def _db_env(world: dict[str, Any]) -> Env:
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


def _shot(
    world: dict[str, Any],
    position: int,
    name: str,
    taken: dt.datetime | None,
    model: str = CAMERA[1],
) -> None:
    key = world['keys'][position]
    _sql(
        world['pg'],
        'UPDATE photo_capture SET taken_local = %s, camera_make = %s, camera_model = %s, '
        'camera_serial = NULL, time_precision = NULL WHERE photo_key = %s',
        taken, CAMERA[0], model, key,
    )  # fmt: skip
    _sql(world['pg'], 'UPDATE photo_state SET taken_local = %s WHERE photo_key = %s', taken, key)
    _sql(
        world['pg'],
        'UPDATE photos SET source_identifier = %s, width = 6000, height = 4000 WHERE photo_key = %s',
        name, key,
    )  # fmt: skip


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
    """RAW 0 and its still 1 (another folder) at T1; RAW 2 and its still 3 at T2; photo 4, a still of another
    body in the second of 2 and 3; photo 5, a RAW with no capture time; photo 6, a RAW that no still matches."""
    monkeypatch.setattr(edit_rule, 'EDITED_COPY_CUT_BY_ENCODER', {'pe': 0.90})
    _shot(world, 0, 'card_a/DSC_0001.ARW', T1)
    _shot(world, 1, 'card_b/renamed_0001.JPG', T1)
    _shot(world, 2, 'card_a/DSC_0002.ARW', T2)
    _shot(world, 3, 'card_b/renamed_0002.JPG', T2)
    _shot(world, 4, 'phone/IMG_9.HEIC', T2, model='iPhone 15')
    _shot(world, 5, 'card_a/DSC_0005.ARW', None)
    _shot(world, 6, 'card_a/DSC_0006.ARW', dt.datetime.fromisoformat('2024-05-02T08:00:00'))
    vectors = {0: [1.0, 0.0], 1: [0.99, 0.1], 2: [0.0, 1.0], 3: [0.1, 0.99], 4: [0.0, 1.0]}

    async def fetch(_env: Env, keys: Any) -> dict[int, MemberDoc]:
        by_key = {
            k: np.array(vectors[i], dtype=np.float32)
            for i, k in enumerate(world['keys'])
            if i in vectors
        }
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


async def _run_pass(world: dict[str, Any]) -> service.Result:
    return await service.stack_raw_pairs(_db_env(world), _current_run(world), None)


@pytest.mark.db
@pytest.mark.asyncio
async def test_each_raw_is_stacked_with_its_still_and_the_still_is_the_cover(
    pass_world: dict[str, Any],
) -> None:
    done = await _run_pass(pass_world)
    assert (done.written.stacks, done.written.joined) == (2, 0)
    assert _groups(pass_world) == {(0, 1): 'raw_pair', (2, 3): 'raw_pair'}
    tops = _sql(
        pass_world['pg'],
        'SELECT representative_id, auto_top_key FROM near_dup_groups WHERE project_id = %s ORDER BY 1',
        pass_world['project'],
    )
    keys = pass_world['keys']
    assert sorted(tops) == sorted([(keys[1], keys[1]), (keys[3], keys[3])])


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_second_pass_writes_nothing(pass_world: dict[str, Any]) -> None:
    await _run_pass(pass_world)
    before = _groups(pass_world)
    again = await _run_pass(pass_world)
    assert (again.written.stacks, again.written.joined) == (0, 0)
    assert _groups(pass_world) == before


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_with_no_capture_time_and_a_lone_raw_are_never_stacked(
    pass_world: dict[str, Any],
) -> None:
    await _run_pass(pass_world)
    assert all(5 not in m and 6 not in m for m in _groups(pass_world))


@pytest.mark.db
@pytest.mark.asyncio
async def test_two_stills_of_one_second_for_one_raw_are_no_stack(
    pass_world: dict[str, Any],
) -> None:
    _shot(pass_world, 4, 'card_b/renamed_0003.JPG', T1)
    done = await _run_pass(pass_world)
    assert (0, 1) not in _groups(pass_world)
    assert all(not {0, 1} & set(m) for m in _groups(pass_world))
    assert done.ambiguous == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_pair_a_person_broke_is_not_stacked_again(
    pass_world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = pass_world['keys']

    async def broken(_env: Env) -> dict[tuple[int, int], str]:
        return {(min(keys[0], keys[1]), max(keys[0], keys[1])): 'different'}

    monkeypatch.setattr(stack_pass, 'live_verdicts', broken)
    await _run_pass(pass_world)
    assert _groups(pass_world) == {(2, 3): 'raw_pair'}


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_still_in_a_near_copy_stack_takes_its_raw_in_and_the_reason_stays(
    pass_world: dict[str, Any],
) -> None:
    run = _current_run(pass_world)
    keys = pass_world['keys']
    group = _sql(
        pass_world['pg'],
        'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, member_count, '
        "min_edge_cosine, min_cosine_to_rep, auto_top_key) VALUES (%s, 'dedup', gen_random_uuid(), %s, 2, 0.99, 0.99, %s) "
        'RETURNING id',
        run, keys[1], keys[1],
    )[0]  # fmt: skip
    for key in (keys[1], keys[7]):
        _sql(
            pass_world['pg'],
            "INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, cosine_to_rep) "
            "VALUES (%s, 'dedup', %s, %s, %s, 0.99)",
            run, key, group[0], key == keys[1],
        )  # fmt: skip
    await _run_pass(pass_world)
    reasons = _groups(pass_world)
    assert reasons[(0, 1, 7)] == 'near_copy'


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_neighbours_are_the_photos_of_the_same_second_only(
    pass_world: dict[str, Any],
) -> None:
    keys = pass_world['keys']
    async with _db_env(pass_world).scope() as session:
        found = await repo.neighbours(session, pass_world['project'], [keys[0], keys[5]])
    assert found == [(keys[0], keys[1])]


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_raw_keys_are_the_raw_originals_with_a_capture_time(
    pass_world: dict[str, Any],
) -> None:
    keys = pass_world['keys']
    async with _db_env(pass_world).scope() as session:
        found = await repo.raw_keys_page(session, pass_world['project'], None, 100)
    assert found == sorted([keys[0], keys[2], keys[6]], reverse=True)
