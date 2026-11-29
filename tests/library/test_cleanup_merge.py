"""Keep the best, merge the rest: ``POST {L}/cleanup/merge``.

Offline: the claims a planned stack writes (only what changes the keeper, then the trash), the tally the
answer and the operation carry, the operation's line, and the served sentence of a job. Database tests
(``db`` mark, pending the wave run): a merge carries the favourite and the captions onto the keeper and
trashes the rest, and its undo gives back the state before exactly; an ``edited_copy`` stack is never
merged by "all stacks"; a stack in the holdout, one whose spare holds a person's pick, one a trained model
used and one another transaction holds are skipped whole, with their reason, and left untouched.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import psycopg
import pytest
from _exclusion_worlds import _sql
from _stack_worlds import GROUP_A, GROUP_B, seed_run

from src.domain import cleanup as rules
from src.domain.claims import ClaimKind
from src.domain.cleanup_words import job_sentence
from src.domain.library_operations import LIBRARY_OPERATION_KINDS, OPERATION_SENTENCES
from src.schemas.curation.library_tidy import CleanupMergeRequest
from src.services.erasure import kept
from src.services.library import cleanup_merge as merge, operations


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


# --- database tests (pending the wave run) --------------------------------------------------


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
    _sql(
        world['pg'],
        "UPDATE photo_state SET favourite = true, caption = 'Beach' WHERE photo_key = %s",
        keys[0],
    )
    _sql(world['pg'], "UPDATE photo_state SET caption = 'Sunset' WHERE photo_key = %s", keys[2])
    stack = [keys[0], keys[1], keys[2]]
    before = _state(world, stack)
    dry = await _merge(world, stack_ids=[lineage.hex], dry_run=True)
    assert (dry.n_stacks, dry.n_trashed, dry.op_id) == (1, 2, None)
    assert _state(world, stack) == before
    done = await _merge(world, stack_ids=[lineage.hex], dry_run=False)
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
    assert done.n_stacks == 0
    assert _state(world, [keys[0], keys[1], keys[2]]) == before


async def _skipped(world: dict[str, Any], lineage: uuid.UUID, reason: str) -> None:
    keys = world['keys']
    before = _state(world, [keys[0], keys[1], keys[2]])
    done = await _merge(world, stack_ids=[lineage.hex], dry_run=False)
    assert (done.n_stacks, done.n_skipped) == (0, 1)
    assert done.skipped[0].reason == reason
    assert _state(world, [keys[0], keys[1], keys[2]]) == before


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
async def test_a_stack_another_transaction_holds_is_skipped_as_locked(
    world: dict[str, Any],
) -> None:
    lineage = _stack(world, top=1)
    with psycopg.connect(world['pg'].conninfo('super')) as held:
        held.execute('SELECT id FROM near_dup_groups WHERE lineage_id = %s FOR UPDATE', (lineage,))
        await _skipped(world, lineage, 'locked')
