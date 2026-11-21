"""The explicit apply of an assist proposal: a person's action, written as one recorded label
operation of ``class_set`` claims for the members whose class is not locked.

The claims, the fold and the undo are the record's (``tests/db/test_assist_apply_record.py`` runs them);
here the seams are recorders, so what is asserted is which members are written, as what, and when the
apply refuses.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.services.curation.assist import apply as apply_mod
from src.services.curation.assist.proposal_models import (
    AssistApplyRequest,
    AssistApplyResponse,
    ScopeNow,
)


MEMBERS = ['c1', 'c2', 'c3', 'c4']
LOCKED = ['c3']


class _Record:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, jaccard: float = 1.0) -> None:
        self.written: list[dict[str, Any]] = []

        async def current_members(_os: Any, _request: Any) -> list[str]:
            return MEMBERS

        async def scope_now(_os: Any, _request: Any, *, before: Any, members: Any) -> ScopeNow:
            return ScopeNow(count=4, overlap=4, jaccard=jaccard, changed=jaccard < 1)

        async def registry_item_class(name: str) -> tuple[int, str] | None:
            return (7, name) if name == 'widget' else None

        async def split(ids: Any) -> tuple[list[str], list[str]]:
            return [i for i in ids if i not in LOCKED], [i for i in ids if i in LOCKED]

        async def write_recorded(
            ids: Any, *, op: Any, build_for: Any, job_id: Any
        ) -> dict[str, Any]:
            self.written.append({'ids': list(ids), 'op': op, 'job_id': job_id})
            return {'updated': len(ids), 'updated_ids': list(ids), 'op_id': 'op-1'}

        monkeypatch.setattr(apply_mod, 'current_members', current_members)
        monkeypatch.setattr(apply_mod, 'scope_now', scope_now)
        monkeypatch.setattr(apply_mod, 'registry_item_class', registry_item_class)
        monkeypatch.setattr(apply_mod, 'split_by_class_lock', split)
        monkeypatch.setattr(apply_mod, 'write_recorded', write_recorded)


async def _apply(**body: Any) -> AssistApplyResponse:
    state = SimpleNamespace(request=object())
    return await apply_mod.apply_proposal(
        None,  # type: ignore[arg-type]
        'run-1',
        state,  # type: ignore[arg-type]
        AssistApplyRequest(class_name='widget', **body),
        before=MEMBERS,
    )


@pytest.mark.asyncio
async def test_the_apply_labels_the_unlocked_members_as_one_human_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record(monkeypatch)

    response = await _apply(dry_run=False)

    (call,) = record.written
    assert call['ids'] == ['c1', 'c2', 'c4'], 'a locked member is never written'
    assert call['job_id'] is None
    op = call['op']
    assert (op.kind, op.label_source, op.class_id, op.class_name) == ('label', 'human', 7, 'widget')
    assert (op.writer, op.target, op.selected) == (apply_mod.WRITER, 'crop_ids', 3)
    assert (response.selected, response.skipped_locked, response.updated) == (3, 1, 3)
    assert response.updated_ids == ['c1', 'c2', 'c4']


@pytest.mark.asyncio
async def test_a_dry_run_counts_and_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _Record(monkeypatch)

    response = await _apply()

    assert record.written == []
    assert (response.dry_run, response.selected, response.skipped_locked, response.updated) == (
        True,
        3,
        1,
        0,
    )


@pytest.mark.asyncio
async def test_a_changed_scope_is_refused_unless_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _Record(monkeypatch, jaccard=0.5)

    with pytest.raises(RequestRejectedError) as refused:
        await _apply(dry_run=False)
    assert refused.value.status_code == 409
    assert record.written == []

    await _apply(dry_run=False, allow_changed_scope=True)
    assert len(record.written) == 1


@pytest.mark.asyncio
async def test_a_class_that_is_not_in_the_registry_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record(monkeypatch)

    with pytest.raises(RequestRejectedError) as refused:
        await apply_mod.apply_proposal(
            None,  # type: ignore[arg-type]
            'run-1',
            SimpleNamespace(request=object()),  # type: ignore[arg-type]
            AssistApplyRequest(class_name='nope', dry_run=False),
            before=MEMBERS,
        )
    assert refused.value.status_code == 409
    assert record.written == []


@pytest.mark.asyncio
async def test_a_run_without_a_cluster_scope_cannot_be_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record(monkeypatch)

    async def no_scope(_os: Any, _request: Any) -> None:
        return None

    monkeypatch.setattr(apply_mod, 'current_members', no_scope)

    with pytest.raises(RequestRejectedError) as refused:
        await _apply(dry_run=False)
    assert (refused.value.status_code, refused.value.detail['error']) == (409, 'run_has_no_scope')
    assert record.written == []


def test_only_a_person_can_apply_and_the_response_has_no_conflict_lists() -> None:
    with pytest.raises(ValidationError):
        AssistApplyRequest(class_name='widget', label_source='propagated')
    assert not {'conflicts', 'failed'} & set(AssistApplyResponse.model_fields)
