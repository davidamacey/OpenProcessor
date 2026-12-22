"""Keep the best, merge the rest: ``POST {L}/cleanup/merge``.

Offline: the claims a planned stack writes (only what changes the keeper, then the trash), the tally the
answer and the operation carry, the operation's line, and the served sentence of a job. Database tests
(``db`` mark, pending the wave run): a merge carries the favourite and the captions onto the keeper and
trashes the rest, and its undo gives back the state before exactly; an ``edited_copy`` stack is never
merged by "all stacks", nor a near-copy stack an edit joined; a stack in the holdout, one whose spare holds a person's pick, one a trained model
used and one another transaction holds are skipped whole, with their reason, and left untouched.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import psycopg
import pytest
from _exclusion_worlds import _analyser, _sql
from _library_gf_seed import builder_for
from _stack_worlds import GROUP_A, GROUP_B, seed_run

from src.domain import cleanup as rules
from src.domain.claim_payloads import FlagSet, TextSet
from src.domain.claims import ClaimKind
from src.domain.cleanup_words import job_sentence
from src.domain.library_operations import LIBRARY_OPERATION_KINDS, OPERATION_SENTENCES
from src.schemas.curation.library_tidy import CleanupMergeRequest
from src.services.erasure import kept
from src.services.library import cleanup_merge as merge, operations
from src.services.record import human
from tests._fake_args import fake_job_context, fake_session


NOON = dt.datetime(2024, 5, 1, 12, tzinfo=dt.UTC)


def _m(key: int, **kw: Any) -> rules.Member:
    base: dict[str, Any] = {
        'photo_key': key,
        'taken': NOON,
        'favourite': False,
        'caption': None,
        'location': None,
        'pick': 'none',
        'collections': frozenset(),
    }
    return rules.Member(**{**base, **kw})


def _plan(keeper: rules.Member, *spares: rules.Member) -> Any:
    view = rules.StackView(False, keeper, spares)
    group = merge.repo.MergeGroup(
        uuid.uuid4(), uuid.uuid4(), 'near_copy', False, (keeper.photo_key,)
    )
    return merge._Plan(group, view, rules.gains(keeper, spares), None)


# --- offline -------------------------------------------------------------------------------


def test_a_planned_stack_writes_the_keepers_gains_then_trashes_every_spare() -> None:
    keeper = _m(1, collections=frozenset({7}))
    plan = _plan(
        keeper,
        _m(
            2, favourite=True, caption='Beach', collections=frozenset({7, 8}), location=(38.7, -9.1)
        ),
        _m(3, location=(38.7001, -9.1001)),
    )
    drafts = merge._drafts(plan, 'ab' * 16, 'op-1')
    kinds = [d.kind for d in drafts]
    assert kinds == [
        ClaimKind.MEMBER_ADDED,
        ClaimKind.FAVOURITE_SET,
        ClaimKind.TEXT_SET,
        ClaimKind.CAPTURE_CORRECTED,
        ClaimKind.TRASHED,
        ClaimKind.TRASHED,
    ]
    assert all(d.op_id == 'op-1' for d in drafts)


def test_a_keeper_that_already_has_everything_only_trashes_the_spares() -> None:
    keeper = _m(1, favourite=True, caption='Beach', location=(1.0, 2.0))
    drafts = merge._drafts(_plan(keeper, _m(2, caption='Beach')), 'ab' * 16, 'op-1')
    assert [d.kind for d in drafts] == [ClaimKind.TRASHED]


def test_the_tally_counts_stacks_trash_and_fields_and_lists_at_most_a_hundred_skips() -> None:
    tally = merge._Tally()
    tally.merged(_plan(_m(1), _m(2, favourite=True), _m(3)))
    for _ in range(150):
        tally.skip(uuid.uuid4(), 'in_holdout')
    answer = tally.result(dry_run=True, op_id=None, job_id=None)
    assert (answer.n_stacks, answer.n_trashed, answer.n_photos) == (1, 2, 3)
    assert answer.changes == {'trashed': 2, 'favourite': 1}
    assert (answer.n_skipped, len(answer.skipped)) == (150, 100)
    assert answer.skipped[0].reason_label.startswith('A photo of this stack is in the test holdout')
    assert answer.sentence.startswith('1 stack keep their best photo; 2 photos go to the trash.')
    assert merge._Tally.from_json(tally.to_json()) == tally


def test_the_merge_is_a_library_operation_with_its_own_line() -> None:
    assert merge.MERGE_KIND in LIBRARY_OPERATION_KINDS
    line = OPERATION_SENTENCES[merge.MERGE_KIND]({'n_stacks': 3, 'n_trashed': 7, 'n_photos': 10})
    assert line == 'Kept the best of 3 stacks, 7 photos to the trash'


def test_a_job_answers_its_own_sentence() -> None:
    assert 'background' in job_sentence()


def test_an_id_that_is_no_lineage_names_no_stack() -> None:
    good = uuid.uuid4()
    assert merge._lineages([good.hex, 'nope', str(good)]) == [good]


def test_a_stack_holding_an_edit_and_its_original_is_skipped_whatever_its_reason() -> None:
    from src.db.repos.library_edited_copies import CandidatePair

    plan = _plan(_m(1), _m(2), _m(3))
    view = plan.view
    assert rules.skip_reason(view, locked=False, protected=(), holds_edit=True) == 'edited_copy'
    assert rules.skip_reason(view, locked=False, protected=(), holds_edit=False) is None
    group = merge.repo.MergeGroup(uuid.uuid4(), uuid.uuid4(), 'near_copy', False, (1, 2, 3))
    other = merge.repo.MergeGroup(uuid.uuid4(), uuid.uuid4(), 'near_copy', False, (4, 5))
    pairs = [
        CandidatePair(2, 1, 'Adobe Lightroom Classic 13.0', None, 'X100V', 0.0),
        CandidatePair(4, 9, 'Adobe Lightroom Classic 13.0', None, 'X100V', 0.0),
        CandidatePair(5, 4, 'Adobe Photoshop 25.0', 'Adobe Lightroom Classic 13.0', 'X100V', 0.0),
    ]
    assert merge._groups_with_edits([group, other], pairs) == {group.group_id}


@pytest.mark.asyncio
async def test_a_dry_run_over_all_stacks_stops_at_its_cap_and_says_at_least(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    seen: list[Any] = []

    async def pages(project: Any, lists: Any, params: Any, after: Any) -> Any:
        for n in range(merge.DRY_RUN_PAGES + 3):
            seen.append(n)
            yield [], n

    async def plans(session: Any, project: Any, lists: Any, groups: Any) -> list[Any]:
        return [_plan(_m(1), _m(2))]

    class _Session:
        async def __aenter__(self) -> _Session:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

    @contextlib.asynccontextmanager
    async def tx(session: Any, project: Any) -> Any:
        yield

    async def lists(session: Any, project: Any) -> Any:
        return None

    monkeypatch.setattr(merge, '_pages', pages)
    monkeypatch.setattr(merge, '_plans', plans)
    monkeypatch.setattr(merge, '_lists', lists)
    monkeypatch.setattr(merge, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(merge, 'project_tx', tx)
    answer = await merge.merge(
        uuid.uuid4(), CleanupMergeRequest(all_near_copies=True, dry_run=True)
    )
    assert answer.capped is True
    assert answer.n_stacks == merge.DRY_RUN_PAGES
    assert len(seen) == merge.DRY_RUN_PAGES + 1
    assert answer.sentence.startswith(f'At least {merge.DRY_RUN_PAGES} stacks keep')


def test_an_uncapped_answer_says_its_counts_as_they_are() -> None:
    answer = merge._Tally().result(dry_run=True, op_id=None, job_id=None)
    assert answer.capped is False


class _Ctx:
    """The parts of a job context ``run_merge_job`` reads."""

    def __init__(self, *, cancel_after: int | None = None) -> None:
        self.resume_from: Any = None
        self.op_id = str(uuid.uuid4())
        self.params: dict[str, Any] = {'op_id': self.op_id, 'all': True}
        self.project_id = uuid.uuid4()
        self.project_slug: str | None = None
        self.pages = 0
        self.cancel_after = cancel_after
        self.saved: Any = None

    async def checkpoint(self, value: Any) -> None:
        self.pages += 1
        self.saved = value

    async def progress(self, *args: Any) -> None:
        return None

    def cancelled(self) -> bool:
        return self.cancel_after is not None and self.pages >= self.cancel_after


def _job_world(monkeypatch: pytest.MonkeyPatch, walk: Any) -> list[tuple[uuid.UUID, Any]]:
    import contextlib

    closed: list[tuple[uuid.UUID, Any]] = []

    @contextlib.asynccontextmanager
    async def bound(ctx: Any) -> Any:
        yield ctx.project_id

    class _Session:
        async def __aenter__(self) -> _Session:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

    @contextlib.asynccontextmanager
    async def tx(session: Any, project: Any) -> Any:
        yield

    async def lists(session: Any, project: Any) -> Any:
        return None

    async def close(project: uuid.UUID, op_id: uuid.UUID, tally: Any) -> None:
        closed.append((op_id, tally.to_json()))

    monkeypatch.setattr(merge, 'bound_job_project', bound)
    monkeypatch.setattr(merge, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(merge, 'project_tx', tx)
    monkeypatch.setattr(merge, '_lists', lists)
    monkeypatch.setattr(merge, '_walk', walk)
    monkeypatch.setattr(merge, '_close', close)
    return closed


@pytest.mark.asyncio
async def test_a_cancelled_merge_job_closes_its_operation_with_the_partial_tally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def walk(project: Any, lists: Any, params: Any, tally: Any, **kw: Any) -> bool:
        tally.merged(_plan(_m(1), _m(2)))
        return False

    closed = _job_world(monkeypatch, walk)
    ctx = _Ctx()
    out = await merge.run_merge_job(fake_job_context(ctx))
    assert out['complete'] is False
    assert [(str(op), t['n_stacks'], t['n_trashed']) for op, t in closed] == [
        (ctx.params['op_id'], 1, 1)
    ]


@pytest.mark.asyncio
async def test_a_failed_merge_job_closes_its_operation_with_the_partial_tally_and_still_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def walk(project: Any, lists: Any, params: Any, tally: Any, **kw: Any) -> bool:
        tally.merged(_plan(_m(1), _m(2), _m(3)))
        msg = 'the database went away'
        raise RuntimeError(msg)

    closed = _job_world(monkeypatch, walk)
    ctx = _Ctx()
    with pytest.raises(RuntimeError, match='went away'):
        await merge.run_merge_job(fake_job_context(ctx))
    assert [(t['n_stacks'], t['n_trashed']) for _, t in closed] == [(1, 2)]


@pytest.mark.asyncio
async def test_a_merge_job_stopped_at_its_time_limit_closes_its_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    async def walk(project: Any, lists: Any, params: Any, tally: Any, **kw: Any) -> bool:
        tally.merged(_plan(_m(1), _m(2)))
        raise asyncio.CancelledError

    closed = _job_world(monkeypatch, walk)
    with pytest.raises(asyncio.CancelledError):
        await merge.run_merge_job(fake_job_context(_Ctx()))
    assert [t['n_stacks'] for _, t in closed] == [1]


def _op_row(**kw: Any) -> Any:
    from src.db.repos.records import LabelOperationRow

    base: dict[str, Any] = {
        'id': uuid.uuid4(),
        'project_id': uuid.uuid4(),
        'kind': merge.MERGE_KIND,
        'status': 'writing',
        'params': {'all': True},
        'member_count': 0,
        'job_id': None,
        'created_at': dt.datetime.now(dt.UTC)
        - operations.ABANDONED_AFTER
        - dt.timedelta(seconds=1),
        'created_by': 'library',
        'undone_at': None,
    }
    return LabelOperationRow(**{**base, **kw})


def test_an_inline_merge_left_writing_past_its_deadline_is_abandoned_and_nothing_else_is() -> None:
    now = dt.datetime.now(dt.UTC)
    assert dt.timedelta(seconds=merge.INLINE_DEADLINE_S) < operations.ABANDONED_AFTER
    assert operations.abandoned(_op_row(), now)
    assert not operations.abandoned(_op_row(created_at=now), now)
    assert not operations.abandoned(_op_row(job_id=uuid.uuid4()), now)
    assert not operations.abandoned(_op_row(status='written'), now)


@pytest.mark.asyncio
async def test_the_undo_of_an_abandoned_inline_merge_closes_it_and_runs_as_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    from types import SimpleNamespace

    row = _op_row()
    closed: list[uuid.UUID] = []
    started: list[dict[str, Any]] = []

    async def operation(project: Any, op_id: str) -> Any:
        return row

    async def close_abandoned(project: Any, found: Any) -> None:
        closed.append(found.id)

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield None

    async def start(session: Any, kind: str, project: Any, **kw: Any) -> Any:
        started.append(kw['params'])
        return SimpleNamespace(job=SimpleNamespace(id=uuid.uuid4()))

    monkeypatch.setattr(operations, '_operation', operation)
    monkeypatch.setattr(operations, 'close_abandoned', close_abandoned)
    monkeypatch.setattr(operations, 'async_session_factory', lambda: session)
    monkeypatch.setattr(operations, 'start_job', start)
    answer = await operations.undo_operation(row.project_id, str(row.id))
    assert closed == [row.id]
    assert started == [{'op_id': str(row.id), 'action': 'undo'}]
    assert answer.job_id is not None


def _writer_world(monkeypatch: pytest.MonkeyPatch, status: str) -> list[str]:
    """The merge's two writers over fakes, the operation's row reading ``status``."""
    import contextlib

    done: list[str] = []

    @contextlib.asynccontextmanager
    async def scope(*_args: Any) -> Any:
        yield fake_session()

    async def locked(*_args: Any) -> str:
        return status

    async def lock_gallery(*_args: Any) -> None:
        done.append('locked')
        raise AssertionError('the stack must not be touched')

    async def save(*_args: Any, **_kw: Any) -> None:
        done.append('saved')

    monkeypatch.setattr(merge, 'async_session_factory', lambda: scope)
    monkeypatch.setattr(merge, 'project_tx', scope)
    monkeypatch.setattr(merge, 'lock_gallery', lock_gallery)
    monkeypatch.setattr(merge, 'save_label_operation', save)
    monkeypatch.setattr(human, 'lock_label_operation_status', locked)
    return done


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['undoing', 'undone'])
async def test_a_merge_writes_no_stack_and_does_not_close_once_it_is_undone(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    done = _writer_world(monkeypatch, status)
    op = uuid.uuid4()
    plan = _plan(_m(1), _m(2, favourite=True))
    lists: Any = None  # read only after the guard
    assert await merge._write_stack(uuid.uuid4(), lists, plan, str(op)) is None
    await merge._close(uuid.uuid4(), op, merge._Tally())
    assert done == []


@pytest.mark.asyncio
async def test_a_merge_that_nobody_undid_still_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    done = _writer_world(monkeypatch, 'writing')
    await merge._close(uuid.uuid4(), uuid.uuid4(), merge._Tally())
    assert done == ['saved']


def test_the_undo_sentence_names_the_stacks_a_person_changed_after_the_merge() -> None:
    from src.domain.cleanup_words import undo_changed_sentence

    one = undo_changed_sentence(['IMG_1.jpg'], more=False)
    assert 'The stack of IMG_1.jpg was changed after the merge' in one
    assert 'taken back' in one
    many = undo_changed_sentence(['IMG_1.jpg', 'IMG_2.jpg'], more=True)
    assert 'the stacks of IMG_1.jpg, IMG_2.jpg and more' in many


@pytest.mark.asyncio
async def test_the_undo_of_a_merge_serves_the_sentence_that_names_the_changed_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    row = _op_row(status='written', created_at=dt.datetime.now(dt.UTC), params={'n_photos': 3})

    async def operation(project: Any, op_id: str) -> Any:
        return row

    async def changed(project: Any, op_id: Any) -> str:
        return 'The stack of IMG_7.jpg was changed after the merge.'

    async def walk(project: Any, op_id: Any, **kw: Any) -> Any:
        return SimpleNamespace(withdrawn=3)

    async def nothing(*args: Any) -> None:
        return None

    monkeypatch.setattr(operations, '_operation', operation)
    monkeypatch.setattr(operations, '_undo_by_kind', nothing)
    monkeypatch.setattr(operations.cleanup_merge, 'changed_after_sentence', changed)
    monkeypatch.setattr(operations, 'undo_gallery_operation', walk)
    answer = await operations.undo_operation(row.project_id, str(row.id))
    assert (answer.n_media, answer.sentence) == (
        3,
        'The stack of IMG_7.jpg was changed after the merge.',
    )

    async def nobody(project: Any, op_id: Any) -> None:
        return None

    monkeypatch.setattr(operations.cleanup_merge, 'changed_after_sentence', nobody)
    assert (await operations.undo_operation(row.project_id, str(row.id))).sentence is None


class _Sent:
    """A session that records each statement and the values bound to it, and answers no row."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        self.sent.append((str(statement), dict(params or {})))
        return self

    def first(self) -> None:
        return None

    def __iter__(self) -> Any:
        return iter(())


@pytest.mark.asyncio
async def test_every_merge_read_names_the_project_and_does_not_rely_on_row_security_alone() -> None:
    """Audit F11: the predicate and the bound project of each statement (row-level security stays on top)."""
    project, run, group = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    session = _Sent()
    where = ['s.trashed_at IS NULL']
    await merge.repo.near_copy_groups(fake_session(session), project, run, where, {}, None, 10)
    await merge.repo.groups_of_lineages(fake_session(session), project, run, [uuid.uuid4()])
    await merge.repo.lock_group(fake_session(session), project, group)
    await merge.repo.keys_kept(fake_session(session), project, [1, 2], where, {})
    assert len(session.sent) == 4
    for statement, params in session.sent:
        assert 'project_id' in statement, statement
        assert project in params.values(), params


# --- database tests (pending the wave run) --------------------------------------------------


async def _favourite(project: uuid.UUID, keys: list[int]) -> None:
    """Mark the photos favourite the way a person does: a claim each, folded into ``photo_state``. A mark
    written into ``photo_state`` alone would not survive the undo's refold from the claims."""
    await human.run_gallery_act(
        project,
        kind='annotate',
        params={},
        photo_keys=keys,
        build_for=builder_for(ClaimKind.FAVOURITE_SET, FlagSet(value=True)),
    )


async def _caption(project: uuid.UUID, key: int, caption: str) -> None:
    await human.run_gallery_act(
        project,
        kind='annotate',
        params={},
        photo_keys=[key],
        build_for=builder_for(ClaimKind.TEXT_SET, TextSet(caption=caption)),
    )


def _state(world: dict[str, Any], keys: list[int]) -> list[tuple[Any, ...]]:
    return _sql(
        world['pg'],
        'SELECT photo_key, favourite, caption, trashed_at IS NOT NULL FROM photo_state '
        'WHERE photo_key = ANY(%s) ORDER BY photo_key',
        keys,
    )


def _stack(world: dict[str, Any], *, top: int, reason: str = 'near_copy') -> uuid.UUID:
    (lineage, _) = seed_run(world, [GROUP_A, GROUP_B])
    _sql(
        world['pg'],
        'UPDATE near_dup_groups SET auto_top_key = %s, reason = %s WHERE lineage_id = %s',
        world['keys'][top], reason, lineage,
    )  # fmt: skip
    return lineage


async def _merge(world: dict[str, Any], **body: Any) -> Any:
    return await merge.merge(world['project'], CleanupMergeRequest(**body))


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_merge_carries_the_marks_onto_the_keeper_and_its_undo_gives_back_the_state_before(
    world: dict[str, Any],
) -> None:
    keys = world['keys']
    lineage = _stack(world, top=1)
    await _favourite(world['project'], [keys[0]])
    await _caption(world['project'], keys[0], 'Beach')
    await _caption(world['project'], keys[2], 'Sunset')
    stack = [keys[0], keys[1], keys[2]]
    before = _state(world, stack)
    dry = await _merge(world, stack_ids=[str(lineage)], dry_run=True)
    assert (dry.n_stacks, dry.n_trashed, dry.op_id) == (1, 2, None)
    assert _state(world, stack) == before
    done = await _merge(world, stack_ids=[str(lineage)], dry_run=False)
    assert (done.n_stacks, done.n_trashed) == (1, 2)
    after = {r[0]: r[1:] for r in _state(world, stack)}
    assert after[keys[1]][:2] == (True, 'Beach\n\nSunset')
    assert after[keys[0]][2]
    assert after[keys[2]][2]
    assert done.op_id is not None
    await operations.undo_operation(world['project'], done.op_id)
    assert _state(world, stack) == before


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_edited_copy_stack_is_never_merged_by_all_stacks(world: dict[str, Any]) -> None:
    keys = world['keys']
    _stack(world, top=1, reason='edited_copy')
    before = _state(world, [keys[0], keys[1], keys[2]])
    done = await _merge(world, all_near_copies=True, dry_run=False)
    # _stack seeds GROUP_B beside it as a plain near-copy stack: that one is the only stack merged
    assert done.n_stacks == 1
    assert _state(world, [keys[0], keys[1], keys[2]]) == before


async def _skipped(world: dict[str, Any], lineage: uuid.UUID, reason: str) -> None:
    keys = world['keys']
    before = _state(world, [keys[0], keys[1], keys[2]])
    done = await _merge(world, stack_ids=[str(lineage)], dry_run=False)
    assert (done.n_stacks, done.n_skipped) == (0, 1)
    assert done.skipped[0].reason == reason
    assert _state(world, [keys[0], keys[1], keys[2]]) == before


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_edit_that_joined_a_near_copy_stack_keeps_the_stack_whole(
    world: dict[str, Any],
) -> None:
    """The edited-copy pass joins an edit to its original's near-copy group and the reason stays
    ``near_copy``: the merge tests the pair, not the reason."""
    keys = world['keys']
    lineage = _stack(world, top=1)
    _sql(
        world['pg'],
        'UPDATE photo_state SET taken_local = %s WHERE photo_key = ANY(%s)',
        NOON.replace(tzinfo=None), [keys[0], keys[1], keys[2]],
    )  # fmt: skip
    parser = _analyser(world['pg'], 'capture_parser')
    for key, software in ((keys[0], None), (keys[1], 'Adobe Lightroom Classic 13.0')):
        _sql(
            world['pg'],
            'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, camera_make, '
            "camera_model, software) VALUES (%s, %s, %s, 'ok', 'FUJIFILM', 'X100V', %s) "
            'ON CONFLICT (photo_key) DO UPDATE SET camera_make = EXCLUDED.camera_make, '
            'camera_model = EXCLUDED.camera_model, software = EXCLUDED.software',
            key, world['project'], parser, software,
        )  # fmt: skip
    await _skipped(world, lineage, 'edited_copy')


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stack_in_the_holdout_is_skipped_whole(world: dict[str, Any]) -> None:
    lineage = _stack(world, top=1)
    _sql(
        world['pg'], 'UPDATE near_dup_groups SET has_holdout = true WHERE lineage_id = %s', lineage
    )
    await _skipped(world, lineage, 'in_holdout')


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stack_whose_spare_holds_a_persons_pick_is_skipped_whole(
    world: dict[str, Any],
) -> None:
    lineage = _stack(world, top=1)
    _sql(world['pg'], "UPDATE photo_state SET pick = 'pick' WHERE photo_key = %s", world['keys'][2])
    await _skipped(world, lineage, 'person_pick')


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stack_a_trained_model_used_is_skipped_whole(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    lineage = _stack(world, top=1)
    used = world['keys'][0]

    async def protected(_s: Any, _p: Any, keys: Any) -> set[int]:
        return {used} & set(keys)

    monkeypatch.setattr(kept, 'protected_keys', protected)
    await _skipped(world, lineage, 'model_used')


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stack_whose_copy_in_another_project_a_trained_model_saw_is_skipped_whole(
    world: dict[str, Any],
) -> None:
    """The real cross-project path, nothing patched: a workspace holds a combine copy of a spare and a
    model trained on it."""
    from _research_seed import make_project
    from test_training_protection_record import _export, _run_and_model

    lineage = _stack(world, top=1)
    pg, spare = world['pg'], world['keys'][2]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        workspace = make_project(conn, f'cu-ws-{uuid.uuid4().hex[:8]}')
    ((slug, image_id),) = _sql(
        pg,
        'SELECT pr.slug, ph.image_id FROM photos ph JOIN projects pr ON pr.id = ph.project_id '
        'WHERE ph.photo_key = %s',
        spare,
    )
    ((copy,),) = _sql(
        pg,
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source) VALUES (%s, %s, %s, 'k/copy.jpg', 1, 1, 1, 1, 'x', 'camera') "
        'RETURNING photo_key',
        workspace, image_id, uuid.uuid4().bytes,
    )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO photo_provenance (photo_key, project_id, kind, origin_project_slug, '
        "origin_image_id) VALUES (%s, %s, 'combine', %s, %s)",
        copy, workspace, slug, image_id,
    )  # fmt: skip
    export = await _export(workspace, [copy])
    await _run_and_model(pg, workspace, export, 'cu_v1')
    await _skipped(world, lineage, 'model_used')


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stack_another_transaction_holds_is_skipped_as_locked(
    world: dict[str, Any],
) -> None:
    lineage = _stack(world, top=1)
    with psycopg.connect(world['pg'].conninfo('super')) as held:
        held.execute('SELECT id FROM near_dup_groups WHERE lineage_id = %s FOR UPDATE', (lineage,))
        await _skipped(world, lineage, 'locked')


async def _cancelled_job(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch, *, cancel_after: int
) -> tuple[_Ctx, dict[str, Any]]:
    """The merge job over every stack, one stack a page, cancelled after ``cancel_after`` pages."""
    import contextlib

    from src.db.session import async_session_factory, project_tx
    from src.services.record.human import LIBRARY_WRITER, open_operation

    @contextlib.asynccontextmanager
    async def bound(ctx: Any) -> Any:
        yield ctx.project_id

    monkeypatch.setattr(merge, 'PAGE', 1)
    monkeypatch.setattr(merge, 'bound_job_project', bound)
    ctx = _Ctx(cancel_after=cancel_after)
    ctx.project_id = world['project']
    async with async_session_factory()() as session, project_tx(session, world['project']):
        await open_operation(
            session,
            world['project'],
            kind=merge.MERGE_KIND,
            created_by=LIBRARY_WRITER,
            params={'all': True},
            op_id=uuid.UUID(ctx.op_id),
        )
    out = await merge.run_merge_job(fake_job_context(ctx))
    return ctx, out


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_merge_job_cancelled_after_its_first_page_can_be_undone(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = world['keys']
    a, b = seed_run(world, [GROUP_A, GROUP_B])
    for lineage, top in ((a, 1), (b, 4)):
        _sql(
            world['pg'],
            "UPDATE near_dup_groups SET auto_top_key = %s, reason = 'near_copy' WHERE lineage_id = %s",
            keys[top], lineage,
        )  # fmt: skip
    every = [keys[i] for i in (*GROUP_A, *GROUP_B)]
    before = _state(world, every)
    ctx, out = await _cancelled_job(world, monkeypatch, cancel_after=1)
    assert (out['complete'], out['n_stacks']) == (False, 1)
    assert sum(1 for r in _state(world, every) if r[3]) == 2
    status = _sql(
        world['pg'], 'SELECT status FROM label_operations WHERE id = %s', ctx.params['op_id']
    )
    assert status == [('written',)]
    await operations.undo_operation(world['project'], ctx.op_id)
    assert _state(world, every) == before


# --- scripted merges at scale and the job's resume (pending the wave run) -------------------------


async def _scripted_world(pg: Any, stacks: int) -> tuple[dict[str, Any], list[uuid.UUID]]:
    """``stacks`` stacks of three photos in a library: the middle photo is each stack's top; the first
    is a favourite in every even stack and the last has a caption in every third."""
    from _library_gf_seed import library_photos, library_project

    project = library_project(pg, 'cu-many')
    keys = await library_photos(project, 3 * stacks)
    world: dict[str, Any] = {'pg': pg, 'project': project, 'keys': keys}
    lineages = seed_run(world, [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(stacks)])
    _sql(
        pg,
        "UPDATE near_dup_groups g SET auto_top_key = u.top, reason = 'near_copy' "
        'FROM unnest(%s::uuid[], %s::bigint[]) AS u(lin, top) WHERE g.lineage_id = u.lin',
        lineages, [keys[3 * i + 1] for i in range(stacks)],
    )  # fmt: skip
    await _favourite(project, [keys[3 * i] for i in range(0, stacks, 2)])
    for i in range(0, stacks, 3):
        await _caption(project, keys[3 * i + 2], f'cap {i}')
    return world, lineages


def _all_state(world: dict[str, Any]) -> list[tuple[Any, ...]]:
    return _state(world, list(world['keys']))


@pytest.mark.db
@pytest.mark.asyncio
async def test_fifty_scripted_stacks_merge_as_scripted_and_one_undo_gives_the_state_before(
    pg: Any, bound_async_engine: Any
) -> None:
    world, _ = await _scripted_world(pg, 50)
    keys = world['keys']
    before = _all_state(world)
    done = await _merge(world, all_near_copies=True, dry_run=False)
    assert (done.n_stacks, done.n_trashed, done.n_skipped) == (50, 100, 0)
    after = {r[0]: r[1:] for r in _all_state(world)}
    for i in range(50):
        top = after[keys[3 * i + 1]]
        assert top[0] is (i % 2 == 0), i
        assert (top[1] == f'cap {i}') if i % 3 == 0 else top[1] is None, i
        assert after[keys[3 * i]][2], i
        assert after[keys[3 * i + 2]][2], i
        assert not top[2], i
    assert done.op_id is not None
    await operations.undo_operation(world['project'], done.op_id)
    assert _all_state(world) == before


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_merge_of_two_hundred_stacks_is_undone_in_one_call(
    pg: Any, bound_async_engine: Any
) -> None:
    world, _ = await _scripted_world(pg, merge.INLINE_MAX_STACKS)
    before = _all_state(world)
    done = await _merge(world, all_near_copies=True, dry_run=False)
    assert done.n_stacks == merge.INLINE_MAX_STACKS
    assert done.op_id is not None
    answer = await operations.undo_operation(world['project'], done.op_id)
    if answer.job_id is not None:
        # 400 trashed photos are over the inline undo size: the same walk runs as the bulk job
        ctx = _Ctx()
        ctx.project_id = world['project']
        # the bulk job binds its project by slug through the project registry, as a worker's job context
        # does; the autouse registry of tests/conftest.py knows only ``default``
        from src.services.projects.registry import ProjectRegistry, set_project_registry

        ((ctx.project_slug,),) = _sql(pg, 'SELECT slug FROM projects WHERE id = %s', ctx.project_id)
        registry = ProjectRegistry()
        set_project_registry(registry)
        await registry.refresh_strict()
        ctx.params = {'op_id': done.op_id, 'action': 'undo'}
        out = await operations.run_bulk_job(fake_job_context(ctx))
        assert out['complete'] is True
    assert _all_state(world) == before


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_killed_merge_job_resumes_from_its_checkpoint_and_counts_every_stack_once(
    pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, _ = await _scripted_world(pg, 3)
    ctx, first = await _cancelled_job(world, monkeypatch, cancel_after=1)
    assert (first['complete'], first['n_stacks']) == (False, 1)
    again = _Ctx()
    again.project_id, again.op_id, again.params = world['project'], ctx.op_id, ctx.params
    again.resume_from = ctx.saved
    out = await merge.run_merge_job(fake_job_context(again))
    assert (out['complete'], out['n_stacks'], out['n_trashed']) == (True, 3, 6)
    assert sum(1 for r in _all_state(world) if r[3]) == 6
