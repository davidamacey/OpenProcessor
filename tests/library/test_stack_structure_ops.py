"""Making and breaking a stack are operations of kind ``stack_edit`` the library's undo takes back.

Offline: the verdict claims carry the operation's id, the operation records what the undo needs (the
groups the run held, the verdicts replaced), and the undo withdraws the claims, writes the replaced
verdicts again and puts the groups back only while the run is the one the edit was made in. The
database cases (make then undo, unstack then undo) are in ``test_stack_top.py``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_stacks as repo
from src.db.repos.claims import OperationClaim
from src.db.repos.duplicate_verdicts import VerdictRow
from src.domain import claim_builders
from src.domain.claims import ClaimKind, SubjectKind
from src.schemas.curation.library_curate import StackMakeRequest
from src.services.library import operations, stacks
from src.services.near_duplicates import status


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
RUN = uuid.uuid4()
OP = uuid.uuid4()
A, B, C = (uuid.uuid4().hex for _ in range(3))
THE_STACK: Any = object()


def test_a_verdict_draft_carries_the_operation_that_wrote_it() -> None:
    (draft,) = claim_builders.duplicate_verdict(
        A, B, verdict_id=uuid.uuid4(), level='image', decision='same', op_id=str(OP)
    )
    assert draft.op_id == str(OP)
    (plain,) = claim_builders.duplicate_verdict(
        A, B, verdict_id=uuid.uuid4(), level='image', decision='same'
    )
    assert plain.op_id is None


def _prior() -> VerdictRow:
    return VerdictRow(
        claim_id=41,
        verdict_id=uuid.uuid4(),
        level='image',
        first=A,
        second=B,
        decision='different',
        actor='human',
        at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
    )


@pytest.mark.asyncio
async def test_the_shared_verdict_writer_puts_the_operation_on_both_claims_and_names_what_it_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prior = _prior()
    appended = AsyncMock(return_value=[1, 2])
    monkeypatch.setattr(status.verdicts, 'verdicts_of_pair', AsyncMock(return_value=[prior]))
    monkeypatch.setattr(status.claims, 'append_claims', appended)
    monkeypatch.setattr(status.pending, 'enqueue_keys', AsyncMock())
    written = await status.write_verdict(
        AsyncMock(), PROJECT, 'image', (A, B), 'same', {A: 1, B: 2}, op_id=str(OP)
    )
    drafts = appended.await_args_list[0].args[2]
    assert [d.op_id for d in drafts] == [str(OP), str(OP)]
    assert {d.kind for d in drafts} == {ClaimKind.WITHDRAW, ClaimKind.DUPLICATE_VERDICT}
    assert written.verdict_id == prior.verdict_id
    assert written.replaced == [prior]


@pytest.mark.asyncio
async def test_the_duplicates_page_writes_no_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    appended = AsyncMock(return_value=[1])
    monkeypatch.setattr(status.verdicts, 'verdicts_of_pair', AsyncMock(return_value=[]))
    monkeypatch.setattr(status.claims, 'append_claims', appended)
    monkeypatch.setattr(status.pending, 'enqueue_keys', AsyncMock())
    await status.write_verdict(AsyncMock(), PROJECT, 'image', (A, B), 'same', {A: 1, B: 2})
    assert [d.op_id for d in appended.await_args_list[0].args[2]] == [None]


def _snapshot(lineage: uuid.UUID, members: tuple[int, ...]) -> repo.GroupSnapshot:
    return repo.GroupSnapshot(
        lineage_id=lineage,
        representative_id=members[0],
        members=members,
        cosines=tuple(1.0 - 0.01 * i for i in range(len(members))),
        min_edge_cosine=0.96,
        min_cosine_to_rep=0.97,
        auto_top_key=members[-1],
    )


def test_a_group_is_recorded_whole_and_comes_back_as_it_was() -> None:
    lineage = uuid.uuid4()
    snap = _snapshot(lineage, (3, 5, 9))
    again = repo.GroupSnapshot.from_json(snap.to_json())
    assert again == snap
    written = again.to_write()
    assert (written.lineage_id, written.representative_id, list(written.members)) == (
        lineage,
        3,
        [3, 5, 9],
    )
    assert written.auto_top_key == 9
    assert written.cosine_to_rep == dict(zip((3, 5, 9), snap.cosines, strict=True))


@asynccontextmanager
async def _transaction(*_a: Any) -> AsyncIterator[None]:
    yield


class _Edit:
    """The collaborators of ``make_stack`` and ``unstack``, replaced; what they were asked is kept."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, run: uuid.UUID | None = RUN) -> None:
        self.opened = AsyncMock(return_value=OP)
        self.saved = AsyncMock()
        self.verdicts = AsyncMock(side_effect=lambda *a, **k: status.VerdictWrite(uuid.uuid4(), []))
        self.group = _snapshot(uuid.uuid4(), (1, 2, 3))
        monkeypatch.setattr(stacks, 'project_tx', _transaction)
        monkeypatch.setattr(stacks, 'open_operation', self.opened)
        monkeypatch.setattr(stacks, 'save_label_operation', self.saved)
        monkeypatch.setattr(stacks, 'write_verdict', self.verdicts)
        monkeypatch.setattr(
            stacks.timeline,
            'scope_for',
            AsyncMock(return_value=LibraryScope(project_id=PROJECT, stack_run_id=run)),
        )
        monkeypatch.setattr(stacks.photo_locks, 'lock_photos', AsyncMock(return_value=[1, 2, 3]))
        monkeypatch.setattr(
            stacks.photos, 'photo_keys_by_image_id', AsyncMock(return_value={A: 1, B: 2})
        )
        monkeypatch.setattr(stacks, 'pin_image_ids', AsyncMock(return_value={1: A, 2: B, 3: C}))
        monkeypatch.setattr(
            repo, 'groups_holding', AsyncMock(return_value={uuid.uuid4(): [1, 2, 3]})
        )
        monkeypatch.setattr(repo, 'groups_snapshot', AsyncMock(return_value=[self.group]))
        monkeypatch.setattr(repo, 'delete_groups', AsyncMock())
        monkeypatch.setattr(repo, 'write_manual_group', AsyncMock(return_value=uuid.UUID(int=77)))
        monkeypatch.setattr(
            repo,
            'group_of_lineage',
            AsyncMock(return_value=repo.GroupRow(uuid.uuid4(), self.group.lineage_id, 3, None, 1)),
        )
        monkeypatch.setattr(repo, 'group_members', AsyncMock(return_value=[1, 2, 3]))
        monkeypatch.setattr(stacks.pending, 'enqueue_keys', AsyncMock())
        monkeypatch.setattr(stacks, '_stack', AsyncMock(return_value=(THE_STACK, [1, 2])))


@pytest.mark.asyncio
async def test_making_a_stack_opens_one_stack_edit_operation_and_records_what_undo_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    edit = _Edit(monkeypatch)
    answer = await stacks.make_stack(AsyncMock(), PROJECT, StackMakeRequest(image_ids=[A, B]))
    assert answer is THE_STACK
    kwargs = edit.opened.await_args_list[0].kwargs
    assert (kwargs['kind'], kwargs['params']['step']) == ('stack_edit', 'make')
    assert all(call.kwargs['op_id'] == str(OP) for call in edit.verdicts.await_args_list)
    done = edit.saved.await_args_list[0].kwargs
    assert (done['status'], done['params']['step']) == ('written', 'make')
    assert done['params']['run_id'] == str(RUN)
    assert done['params']['lineage'] == str(uuid.UUID(int=77))
    assert done['params']['replaced'] == [edit.group.to_json()]


@pytest.mark.asyncio
async def test_breaking_a_stack_opens_one_stack_edit_operation_and_records_the_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    edit = _Edit(monkeypatch)
    monkeypatch.setattr(repo, 'groups_snapshot', AsyncMock(return_value=[edit.group]))
    answer = await stacks.unstack(AsyncMock(), PROJECT, str(edit.group.lineage_id))
    assert answer.op_id == str(OP)
    assert edit.opened.await_args_list[0].kwargs['params']['step'] == 'unstack'
    assert all(call.kwargs['op_id'] == str(OP) for call in edit.verdicts.await_args_list)
    assert edit.verdicts.await_count == 3  # the pairs of three photos
    done = edit.saved.await_args_list[0].kwargs['params']
    assert (done['run_id'], done['replaced']) == (str(RUN), [edit.group.to_json()])


class _Undo:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, run: uuid.UUID | None) -> None:
        self.appended = AsyncMock(return_value=[9])
        self.restored = AsyncMock()
        self.saved = AsyncMock()
        live = [MagicMock(claim_id=11), MagicMock(claim_id=12)]
        monkeypatch.setattr(stacks, 'project_tx', _transaction)
        monkeypatch.setattr(
            stacks.claims_repo, 'live_claims_of_operation', AsyncMock(side_effect=[live, []])
        )
        monkeypatch.setattr(stacks.claims_repo, 'append_claims', self.appended)
        monkeypatch.setattr(stacks.photo_locks, 'lock_photos', AsyncMock(return_value=[1, 2]))
        monkeypatch.setattr(
            stacks.timeline,
            'scope_for',
            AsyncMock(return_value=LibraryScope(project_id=PROJECT, stack_run_id=run)),
        )
        monkeypatch.setattr(stacks.pending, 'enqueue_keys', AsyncMock())
        monkeypatch.setattr(stacks, '_put_back', self.restored)
        monkeypatch.setattr(stacks, 'save_label_operation', self.saved)


def _params(step: str) -> dict[str, Any]:
    group = _snapshot(uuid.uuid4(), (1, 2)).to_json()
    return {
        'step': step,
        'run_id': str(RUN),
        'lineage': str(uuid.UUID(int=77)),
        'photo_keys': [1, 2],
        'replaced': [group],
        'prior_verdicts': [
            {
                'level': 'image',
                'first': A,
                'second': B,
                'decision': 'different',
                'verdict_id': str(uuid.uuid4()),
            }
        ],
    }


@pytest.mark.asyncio
async def test_the_undo_withdraws_the_operations_claims_and_writes_the_replaced_verdict_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    undo = _Undo(monkeypatch, RUN)
    n = await stacks.undo_edit(AsyncMock(), PROJECT, OP, _params('make'))
    assert n == 2
    first, second = (c.args[2] for c in undo.appended.await_args_list)
    assert [(d.kind, d.withdraws_claim_id, d.op_id) for d in first] == [
        (ClaimKind.WITHDRAW, 11, str(OP)),
        (ClaimKind.WITHDRAW, 12, str(OP)),
    ]
    (again,) = second
    assert (again.kind, again.op_id) == (ClaimKind.DUPLICATE_VERDICT, None)
    assert undo.saved.await_args_list[0].kwargs['status'] == 'undone'


@pytest.mark.asyncio
async def test_the_groups_come_back_only_while_the_run_is_the_one_the_edit_was_made_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    same = _Undo(monkeypatch, RUN)
    await stacks.undo_edit(AsyncMock(), PROJECT, OP, _params('unstack'))
    same.restored.assert_awaited_once()
    later = _Undo(monkeypatch, uuid.uuid4())
    await stacks.undo_edit(AsyncMock(), PROJECT, OP, _params('unstack'))
    later.restored.assert_not_awaited()


def test_the_library_undo_sends_every_stack_edit_to_the_stack_undo() -> None:
    assert all(operations.is_stack_edit({'step': s}) for s in ('make', 'unstack', 'top'))
    assert not operations.is_stack_edit({'step': 'other'})
    assert not operations.is_stack_edit({})


# --- a pick: the undo brings back the pick the operation replaced ------------------------------------

LINEAGE = uuid.UUID(int=5)


def _pick_claim(claim_id: int, photo_key: int) -> OperationClaim:
    return OperationClaim(claim_id, photo_key, None, None, SubjectKind.PHOTO)


class _PickUndo:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, live: list[OperationClaim]) -> None:
        self.applied = AsyncMock()
        self.saved = AsyncMock()
        monkeypatch.setattr(stacks, 'project_tx', _transaction)
        monkeypatch.setattr(
            stacks.claims_repo, 'live_claims_of_operation', AsyncMock(return_value=live)
        )
        monkeypatch.setattr(stacks, 'lock_gallery', AsyncMock())
        monkeypatch.setattr(stacks, 'apply_gallery', self.applied)
        monkeypatch.setattr(stacks, 'save_label_operation', self.saved)


PICK_PARAMS = {
    'step': 'top',
    'n_photos': 1,
    'lineage': str(LINEAGE),
    'replaced': [{'photo_key': 5}],
}


@pytest.mark.asyncio
async def test_undoing_a_pick_withdraws_it_and_writes_the_pick_it_replaced_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    undo = _PickUndo(monkeypatch, [_pick_claim(21, 7)])
    assert await stacks.undo_edit(AsyncMock(), PROJECT, OP, PICK_PARAMS) == 1
    call = undo.applied.await_args_list[0].kwargs
    withdraw, again = call['claims']
    assert (withdraw.kind, withdraw.withdraws_claim_id, withdraw.op_id) == (
        ClaimKind.WITHDRAW,
        21,
        str(OP),
    )
    assert (again.kind, again.subject.photo_key, again.payload.group_id, again.op_id) == (
        ClaimKind.STACK_PICK_SET,
        5,
        LINEAGE,
        None,
    )
    assert call['scope'].photos == (5, 7)
    assert undo.saved.await_args_list[0].kwargs['status'] == 'undone'


@pytest.mark.asyncio
async def test_a_pick_a_later_pick_already_replaced_leaves_the_one_live_pick_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    undo = _PickUndo(monkeypatch, [])
    assert await stacks.undo_edit(AsyncMock(), PROJECT, OP, PICK_PARAMS) == 0
    undo.applied.assert_not_awaited()
    assert undo.saved.await_args_list[0].kwargs['status'] == 'undone'


@pytest.mark.asyncio
async def test_a_pick_records_the_picks_it_withdraws_on_its_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stacks.photo_locks, 'lock_photos', AsyncMock())
    monkeypatch.setattr(repo, 'live_pick_claims', AsyncMock(return_value=[(31, 5), (32, 6)]))
    params: dict[str, Any] = {'step': 'top', 'n_photos': 1}
    build = await stacks._pick_builder([1, 2, 3], LINEAGE, 2, 7, params)(AsyncMock(), str(OP))
    drafts = build(SimpleNamespace(photos={1: 3, 2: 4}))  # type: ignore[arg-type]
    assert [d.withdraws_claim_id for d in drafts[:2]] == [31, 32]
    assert drafts[2].kind == ClaimKind.STACK_PICK_SET
    assert params['replaced'] == [{'photo_key': 5}, {'photo_key': 6}]
    assert params['lineage'] == str(LINEAGE)
