"""The pure parts of a label operation: its id and kinds, the per-item undo outcome decided from
the item's claims, and the history stack of ``src.domain.history`` that lane S9 deletes. No route,
no database."""

from __future__ import annotations

import itertools
from datetime import UTC, datetime
from typing import Any

from src.domain.audit_math import AUDIT_HUMAN, AUDIT_OUTCOME, AUDIT_SAMPLE
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import (
    ClassCleared,
    ClassProfile,
    ClassSet,
    Empty,
    Excluded,
    HoldoutFrozen,
)
from src.domain.claims import Claim, Subject
from src.domain.history import (
    CLASS_STATE_FIELDS,
    HUMAN_UNLABEL_WRITER,
    find_undo_snapshot,
    op_write_undone,
    record_class_snapshot,
    restore_class_state,
)
from src.domain.label_ops import (
    LABEL_OP_ID_RE,
    UndoOutcome,
    competing_kinds,
    live_claims_of,
    undo_outcome,
)


OP = '01a1b00f-8d37-77d2-a545-50e87fe15f52'
OTHER = '01a1b00f-8d37-77d2-a545-50e87fe15f53'
AT = '2026-03-01T12:00:00.000000+00:00'
AFTER = '2026-03-01T13:00:00.000000+00:00'
WRITER = 'human:batch_label_crops'
_IDS = itertools.count(1)
_SUBJECT = Subject(
    SubjectKind.ITEM, photo_key=1, crop_id='a' * 32, bbox=(0.1, 0.1, 0.5, 0.5), frame=0
)


def _claim(
    kind: ClaimKind,
    payload: Any,
    *,
    op: str | None = OP,
    actor: ActorKind = ActorKind.HUMAN,
    withdraws: int | None = None,
    subject: Subject = _SUBJECT,
    carried: ActorKind | None = None,
) -> Claim:
    return Claim(
        next(_IDS),
        datetime(2026, 3, 1, tzinfo=UTC),
        actor,
        'api',
        op,
        kind,
        subject if kind is not ClaimKind.WITHDRAW else Subject(SubjectKind.CLAIM),
        payload,
        withdraws,
        carried,
    )


def _label(
    op: str | None = OP, actor: ActorKind = ActorKind.HUMAN, carried: ActorKind | None = None
) -> Claim:
    payload = ClassSet(
        class_name='widget',
        class_id_hint=1,
        label_source='human',
        via='batch',
        labeler='human',
        profile=ClassProfile(),
    )
    return _claim(ClaimKind.CLASS_SET, payload, op=op, actor=actor, carried=carried)


def _withdraw(target: Claim) -> Claim:
    return _claim(ClaimKind.WITHDRAW, Empty(), op=None, withdraws=target.claim_id)


def test_op_id_is_a_lowercase_uuid() -> None:
    assert LABEL_OP_ID_RE.fullmatch(OP)
    for bad in (
        '',
        '../x',
        'lop_20260301T120000123456_abc123',
        OP.upper(),
        f'{OP}/..',
        f'{OP}\n',
        'x' + OP,
    ):
        assert LABEL_OP_ID_RE.fullmatch(bad) is None, bad


def test_the_listed_kinds_are_label_operation_kinds() -> None:
    from typing import get_args

    from src.db.repos.records import LABEL_OPERATION_KINDS
    from src.domain.label_ops import LabelOpKind

    assert set(get_args(LabelOpKind)) <= set(LABEL_OPERATION_KINDS)


def test_a_label_nobody_touched_since_is_restored() -> None:
    assert undo_outcome([_label()], OP, unresolved_without=False) is UndoOutcome.RESTORED


def test_every_claim_withdrawn_is_already_undone() -> None:
    mine = _label()
    claims = [mine, _withdraw(mine)]
    assert live_claims_of(claims, OP) == []
    assert undo_outcome(claims, OP, unresolved_without=False) is UndoOutcome.ALREADY_UNDONE


def test_a_newer_human_label_of_another_operation_is_kept_changed() -> None:
    claims = [_label(), _label(OTHER)]
    assert undo_outcome(claims, OP, unresolved_without=False) is UndoOutcome.KEPT_CHANGED


def test_an_older_or_withdrawn_decision_does_not_hold_the_undo() -> None:
    newer = _label(OTHER)
    older = _label(OTHER)
    mine = _label()
    assert undo_outcome([older, mine], OP, unresolved_without=False) is UndoOutcome.RESTORED
    assert (
        undo_outcome([mine, newer, _withdraw(newer)], OP, unresolved_without=False)
        is UndoOutcome.RESTORED
    )


def test_an_import_after_a_human_label_does_not_decide_so_the_undo_restores() -> None:
    claims = [_label(), _label(OTHER, ActorKind.IMPORT)]
    assert undo_outcome(claims, OP, unresolved_without=False) is UndoOutcome.RESTORED


def test_a_carried_person_label_after_a_human_label_keeps_it_changed() -> None:
    claims = [_label(), _label(OTHER, ActorKind.COMBINE, ActorKind.HUMAN)]
    assert undo_outcome(claims, OP, unresolved_without=False) is UndoOutcome.KEPT_CHANGED


def test_an_import_after_a_carried_person_label_does_not_decide_so_the_undo_restores() -> None:
    claims = [
        _label(OP, ActorKind.COMBINE, ActorKind.HUMAN),
        _label(OTHER, ActorKind.IMPORT),
    ]
    assert undo_outcome(claims, OP, unresolved_without=False) is UndoOutcome.RESTORED


def test_a_later_holdout_freeze_keeps_the_class() -> None:
    mine = _label()
    freeze = _claim(
        ClaimKind.HOLDOUT_FROZEN, HoldoutFrozen(freeze_id='f1', machine_class=None), op=OTHER
    )
    assert undo_outcome([mine, freeze], OP, unresolved_without=False) is UndoOutcome.KEPT_HOLDOUT


def test_a_freeze_older_than_the_label_does_not_keep_it() -> None:
    freeze = _claim(
        ClaimKind.HOLDOUT_FROZEN, HoldoutFrozen(freeze_id='f1', machine_class=None), op=OTHER
    )
    assert undo_outcome([freeze, _label()], OP, unresolved_without=False) is UndoOutcome.RESTORED


def test_a_class_that_no_longer_resolves_is_kept_stale() -> None:
    assert undo_outcome([_label()], OP, unresolved_without=True) is UndoOutcome.KEPT_STALE_CLASS


def test_an_exclusion_after_a_label_is_another_layer_and_the_undo_restores() -> None:
    claims = [_label(), _claim(ClaimKind.EXCLUDED, Excluded(reason='blur'), op=OTHER)]
    assert undo_outcome(claims, OP, unresolved_without=False) is UndoOutcome.RESTORED


def test_an_exclusion_is_changed_by_a_later_restore_but_not_by_a_dismissal() -> None:
    mine = _claim(ClaimKind.EXCLUDED, Excluded(reason='blur'))
    restored = _claim(ClaimKind.RESTORED, Empty(), op=OTHER)
    dismissed = _claim(ClaimKind.REVIEW_DISMISSED, Empty(), op=OTHER)
    assert undo_outcome([mine, restored], OP, unresolved_without=False) is UndoOutcome.KEPT_CHANGED
    assert undo_outcome([mine, dismissed], OP, unresolved_without=False) is UndoOutcome.RESTORED


def test_the_rule_order_is_undone_then_holdout_then_changed_then_stale() -> None:
    first = _label()
    freeze = _claim(
        ClaimKind.HOLDOUT_FROZEN, HoldoutFrozen(freeze_id='f1', machine_class=None), op=OTHER
    )
    newer = _label(OTHER)
    both = [first, freeze, newer]
    assert undo_outcome(both, OP, unresolved_without=True) is UndoOutcome.KEPT_HOLDOUT
    assert undo_outcome([first, newer], OP, unresolved_without=True) is UndoOutcome.KEPT_CHANGED
    assert undo_outcome([first, _withdraw(first)], OP, unresolved_without=True) is (
        UndoOutcome.ALREADY_UNDONE
    )


def test_competing_kinds_split_the_flag_layer_and_group_the_class_layer() -> None:
    assert competing_kinds(ClaimKind.EXCLUDED) == {ClaimKind.EXCLUDED, ClaimKind.RESTORED}
    assert competing_kinds(ClaimKind.NEEDS_NEW_CLASS) == {ClaimKind.NEEDS_NEW_CLASS}
    assert ClaimKind.CLASS_MOVED in competing_kinds(ClaimKind.CLASS_SET)
    assert ClaimKind.CLASS_CLEARED in competing_kinds(ClaimKind.CLASS_SET)
    assert _claim(ClaimKind.CLASS_CLEARED, ClassCleared(hidden=())).kind in competing_kinds(
        ClaimKind.CLASS_SET
    )


def _written(prior: dict[str, Any] | None = None, op_id: str = OP) -> dict[str, Any]:
    """An item as a bulk label of 'widget' left it, over ``prior`` (an unlabeled proposal)."""
    before = {'class_id': 2, 'class_name': 'gadget', 'class_source': 'vlm', **(prior or {})}
    history = record_class_snapshot(
        before, writer=WRITER, restorable=True, op_id=op_id, now='2026-03-01T12:00:01+00:00'
    )
    return {
        **before,
        'class_id': 1,
        'class_name': 'widget',
        'class_source': 'human',
        'class_validated': True,
        'label_op_id': op_id,
        'class_id_history': history,
    }


def test_op_write_undone_follows_the_stack() -> None:
    doc = _written()
    assert op_write_undone(doc['class_id_history'], OP) is False
    h = record_class_snapshot(
        doc, writer=HUMAN_UNLABEL_WRITER, restorable=False, op_id=OP, now=AFTER
    )
    assert op_write_undone(h, OP) is True
    assert op_write_undone(h, OTHER) is False
    # Redone by the same op id after an undo (A, B, undo B, undo A): A's unlabel entry counts.
    # An unlabel entry that belongs to another op does not.
    h2 = record_class_snapshot(
        doc, writer=HUMAN_UNLABEL_WRITER, restorable=False, op_id=OTHER, now=AFTER
    )
    assert op_write_undone(h2, OP) is False
    # A later write of the same op id after the unlabel makes it live again.
    h3 = record_class_snapshot(
        {**doc, 'class_id_history': h}, writer=WRITER, restorable=True, op_id=OP, now=AFTER
    )
    assert op_write_undone(h3, OP) is False
    assert op_write_undone(None, OP) is False


def test_snapshot_records_and_restore_returns_the_tag_and_audit_verdict() -> None:
    current = {
        'class_id': 2,
        'class_name': 'gadget',
        'class_source': 'vlm',
        'label_op_id': OTHER,
        AUDIT_SAMPLE: True,
        AUDIT_OUTCOME: 'agree',
        AUDIT_HUMAN: 'gadget',
    }
    history = record_class_snapshot(current, writer=WRITER, restorable=True, op_id=OP, now=AT)
    entry = history[-1]
    assert entry['op_id'] == OP
    assert entry['label_op_id'] == OTHER
    assert (entry[AUDIT_OUTCOME], entry[AUDIT_HUMAN]) == ('agree', 'gadget')
    restored = restore_class_state(entry)
    assert restored['label_op_id'] == OTHER
    assert (restored[AUDIT_OUTCOME], restored[AUDIT_HUMAN]) == ('agree', 'gadget')
    assert 'label_op_id' in CLASS_STATE_FIELDS

    # No verdict on the item before the write: the restore clears the one the write stamped.
    sampled = {**current, AUDIT_OUTCOME: None, AUDIT_HUMAN: None}
    entry = record_class_snapshot(sampled, writer=WRITER, restorable=True, now=AT)[-1]
    assert restore_class_state(entry)[AUDIT_OUTCOME] is None

    # An item outside the audit records nothing and a restore never touches the verdict fields.
    plain = record_class_snapshot({'class_id': 2}, writer=WRITER, restorable=True, now=AT)[-1]
    assert AUDIT_OUTCOME not in plain
    assert AUDIT_OUTCOME not in restore_class_state(plain)
    assert find_undo_snapshot([plain]) is plain
