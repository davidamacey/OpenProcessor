"""The pure parts of a label operation: its id and kinds, the per-item undo outcome decided from
the item's claims, and the history stack of ``src.domain.history`` that lane S9 deletes. No route,
no database."""

from __future__ import annotations

import itertools
from datetime import UTC, datetime
from typing import Any

from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import ClassProfile, ClassSet, Empty, HoldoutFrozen
from src.domain.claims import Claim, Subject
from src.domain.label_ops import UndoOutcome, opinion_undo_outcome, undo_outcome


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


def test_an_import_after_a_human_label_does_not_decide_so_the_undo_restores() -> None:
    claims = [_label(), _label(OTHER, ActorKind.IMPORT)]
    assert undo_outcome(claims, OP, unresolved_without=False) is UndoOutcome.RESTORED


def test_an_opinion_operation_is_restored_on_an_item_nobody_decided() -> None:
    assert opinion_undo_outcome([]) is UndoOutcome.RESTORED


def test_a_person_label_over_an_opinion_is_kept_not_restored() -> None:
    assert opinion_undo_outcome([_label(OTHER)]) is UndoOutcome.KEPT_CHANGED


def test_a_withdrawn_person_label_no_longer_keeps_the_item() -> None:
    label = _label(OTHER)
    withdraw = _claim(ClaimKind.WITHDRAW, Empty(), op=OTHER, withdraws=label.claim_id)
    assert opinion_undo_outcome([label, withdraw]) is UndoOutcome.RESTORED


def test_a_holdout_freeze_over_an_opinion_is_kept_holdout() -> None:
    freeze = _claim(
        ClaimKind.HOLDOUT_FROZEN, HoldoutFrozen(freeze_id='f1', machine_class=None), op=OTHER
    )
    assert opinion_undo_outcome([_label(OTHER), freeze]) is UndoOutcome.KEPT_HOLDOUT
