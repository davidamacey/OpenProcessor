"""What a combine carries of a source item's claims, and how (pure, no database)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.domain import (
    claim_builders as cb,
    claim_builders_combine as cbc,
    claim_builders_import as cbi,
)
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import (
    AuditSampled,
    ClassMoved,
    HoldoutFrozen,
    MachineClass,
    ProbeDismissed,
    VlmDismissed,
)
from src.domain.claims import Claim, ClaimDraft, ClaimError, Subject, commit
from src.domain.results import RegistryClass, RegistrySnapshot
from src.services.curation.dataset_import.mapping import MapTarget
from src.services.projects.combine.item_copy import hint_borrower, renamer
from tests.domain.fold_support import VIEW, Log, t


JOB = 'job1'
SLUG = 'src'
OP = 'op1'
TARGET_PHOTO = 99


def rename(name: str, _hint: int | None) -> tuple[str, int | None] | None:
    return {'car': ('automobile', 10), 'bus': ('bus', 11), 'dropped': None}.get(name, (name, None))


def carry(log: Log, **kw: Any) -> list[Any]:
    """The drafts (typed ``Any``: a test reads the payload field of the kind it expects)."""
    args: dict[str, Any] = {
        'job_id': JOB,
        'source_slug': SLUG,
        'op_id': OP,
        'photo_key': TARGET_PHOTO,
        'rename': rename,
        'class_claim_id': None,
        'freeze': False,
        'borrow_hint': lambda _name, _at: None,
    }
    return cbc.carry_item_claims(log.claims, **(args | kw))


def kinds(drafts: list[ClaimDraft]) -> list[ClaimKind]:
    return [d.kind for d in drafts]


def test_a_carried_claim_is_the_combines_with_the_source_decider_in_its_own_column() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='h'))
    log.add(cbi.import_item(VIEW, import_id='i1', class_name='bus', class_id_hint=3, op_id='i')[:1])
    (drawn,) = [d for d in carry(log, class_claim_id=1) if d.kind is ClaimKind.ITEM_DRAWN]
    (label,) = [d for d in carry(log, class_claim_id=1) if d.kind is ClaimKind.CLASS_SET]
    assert (label.actor_kind, label.actor, label.carried_actor_kind) == (
        ActorKind.COMBINE,
        'combine:job1:src',
        ActorKind.HUMAN,
    )
    assert (drawn.actor_kind, drawn.carried_actor_kind) == (ActorKind.COMBINE, ActorKind.IMPORT)
    assert label.op_id == OP
    assert label.subject.photo_key == TARGET_PHOTO
    assert label.subject.bbox == VIEW.bbox


def test_the_combines_own_actor_has_no_source_slug() -> None:
    assert cbc.combine_actor(JOB) == 'combine:job1'
    assert cbc.combine_actor(JOB, SLUG) == 'combine:job1:src'


def test_a_twice_combined_label_stays_a_persons_and_a_combine_decided_one_carries_nothing() -> None:
    log = Log()
    (first,) = cb.label(VIEW, class_name='car', class_id_hint=1, op_id='h')
    log.add([first])
    once = cbc.carry_item_claims(
        log.claims,
        job_id='j0',
        source_slug='mid',
        op_id='o0',
        photo_key=5,
        rename=rename,
        borrow_hint=lambda _name, _at: None,
        class_claim_id=1,
        freeze=False,
    )
    middle = Log()
    middle.add(once)
    twice = cbc.carry_item_claims(
        middle.claims,
        job_id=JOB,
        source_slug=SLUG,
        op_id=OP,
        photo_key=6,
        rename=lambda n, _hint: (n, None),
        borrow_hint=lambda _name, _at: None,
        class_claim_id=1,
        freeze=False,
    )
    assert [d.carried_actor_kind for d in twice] == [ActorKind.HUMAN]
    own = Log()
    own.add(cbc.combine_merge_record(VIEW, job_id='j0', merged_origins=['x:y'], op_id='o'))
    (record,) = cbc.carry_item_claims(
        own.claims,
        job_id=JOB,
        source_slug=SLUG,
        op_id=OP,
        photo_key=6,
        rename=rename,
        borrow_hint=lambda _name, _at: None,
        class_claim_id=None,
        freeze=False,
    )
    assert (record.actor, record.carried_actor_kind) == ('combine:job1:src', None)


def test_per_kind_and_subject_only_the_highest_source_order_is_kept_in_claim_order() -> None:
    log = Log()
    log.add(cb.exclude(VIEW, reason='a', op_id='1'))  # claim 1
    log.add(cbi.import_dropped(VIEW, import_id='i1', op_id='2'))  # claim 2: an import exclusion
    log.add(cb.exclude(VIEW, reason='b', op_id='3'))  # claim 3: the person's, newer
    (only,) = carry(log)
    assert only.payload.reason == 'b'
    assert only.carried_actor_kind is ActorKind.HUMAN


def test_a_withdrawn_claim_is_not_carried() -> None:
    log = Log()
    log.add(cb.exclude(VIEW, reason='a', op_id='1'))
    log.add(cb.withdraw_operation(VIEW, cb.LiveOperation('1', 'exclude', (1,)), op_id='u'))
    assert carry(log) == []


def test_only_the_class_claim_the_item_state_names_is_carried_and_it_is_renamed() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='bus', class_id_hint=3, op_id='1'))  # claim 1
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='2'))  # claim 2
    (label,) = carry(log, class_claim_id=2)
    assert (label.payload.class_name, label.payload.class_id_hint) == ('automobile', 10)
    assert label.payload.via == 'combine'
    assert carry(log, class_claim_id=None) == []


def test_a_label_of_a_dropped_class_is_not_carried() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='dropped', class_id_hint=9, op_id='1'))
    assert carry(log, class_claim_id=1) == []


def test_a_class_moved_decider_is_carried_as_a_class_set_of_the_folded_class() -> None:
    log = Log()
    log.add(
        [
            cb.human_draft(
                ClaimKind.CLASS_MOVED,
                VIEW,
                ClassMoved(partition_id='p', cluster_uid='c'),
                op_id='m',
            )
        ]
    )
    (moved,) = carry(log, class_claim_id=1, class_name='car', label_source='human_confirmed')
    assert moved.kind is ClaimKind.CLASS_SET
    assert (moved.payload.class_name, moved.payload.label_source) == (
        'automobile',
        'human_confirmed',
    )
    (fallback,) = carry(log, class_claim_id=1, class_name='car', label_source='machine_x')
    assert fallback.payload.label_source == 'human'
    assert carry(log, class_claim_id=1, class_name=None) == []


def test_duplicate_verdicts_are_not_carried() -> None:
    pair = Subject(SubjectKind.PAIR, crop_id='c1', pair_id='c2')
    import uuid

    from src.domain.claim_payloads import DuplicateVerdict

    verdict = ClaimDraft(
        ActorKind.HUMAN,
        'api',
        'o',
        ClaimKind.DUPLICATE_VERDICT,
        pair,
        DuplicateVerdict(id=uuid.uuid4(), level='crop', decision='same'),
    )
    claim = commit(verdict, claim_id=1, at=t(1))
    assert (
        cbc.carry_item_claims(
            [claim],
            job_id=JOB,
            source_slug=SLUG,
            op_id=OP,
            photo_key=1,
            rename=rename,
            borrow_hint=lambda _name, _at: None,
            class_claim_id=None,
            freeze=True,
        )
        == []
    )


def test_names_in_flag_payloads_go_through_the_rename_and_dropped_ones_go() -> None:
    log = Log()
    log.add(
        [
            cb.human_draft(
                ClaimKind.VLM_DISMISSED,
                VIEW,
                VlmDismissed(class_name='car', class_id_hint=1),
                op_id='1',
            )
        ]
    )
    log.add(
        [
            cb.human_draft(
                ClaimKind.PROBE_DISMISSED,
                VIEW,
                ProbeDismissed(class_name='bus', probe_analyser_id=4),
                op_id='2',
            )
        ]
    )
    log.add(
        [
            cb.human_draft(
                ClaimKind.AUDIT_SAMPLED,
                VIEW,
                AuditSampled(batch_id='b', label_name='car', label_source='human'),
                op_id='3',
            )
        ]
    )
    out = {d.kind: d.payload for d in carry(log)}
    assert (
        out[ClaimKind.VLM_DISMISSED].class_name,
        out[ClaimKind.VLM_DISMISSED].class_id_hint,
    ) == ('automobile', 10)
    assert out[ClaimKind.PROBE_DISMISSED].class_name == 'bus'
    assert out[ClaimKind.AUDIT_SAMPLED].label_name == 'automobile'
    gone = Log()
    gone.add(
        [
            cb.human_draft(
                ClaimKind.VLM_DISMISSED, VIEW, VlmDismissed(class_name='dropped'), op_id='1'
            )
        ]
    )
    assert carry(gone) == []


def test_a_freeze_is_carried_last_with_the_job_as_its_id_and_only_when_asked() -> None:
    log = Log()
    frozen = HoldoutFrozen(
        freeze_id='old', machine_class=MachineClass(class_name='car', source='detector')
    )
    log.add([cb.human_draft(ClaimKind.HOLDOUT_FROZEN, VIEW, frozen, op_id='f')])
    log.add(cb.exclude(VIEW, reason='a', op_id='e'))
    assert kinds(carry(log)) == [ClaimKind.EXCLUDED]
    out = carry(log, freeze=True)
    assert kinds(out) == [ClaimKind.EXCLUDED, ClaimKind.HOLDOUT_FROZEN]
    assert out[-1].payload.freeze_id == JOB
    assert out[-1].payload.machine_class.class_name == 'automobile'


def test_a_freeze_of_a_dropped_machine_class_is_frozen_as_no_class() -> None:
    log = Log()
    frozen = HoldoutFrozen(
        freeze_id='old', machine_class=MachineClass(class_name='dropped', source='detector')
    )
    log.add([cb.human_draft(ClaimKind.HOLDOUT_FROZEN, VIEW, frozen, op_id='f')])
    (out,) = carry(log, freeze=True)
    assert out.payload.machine_class is None


def test_a_freeze_of_an_item_cleared_after_it_is_carried_with_no_class() -> None:
    """The merge of a duplicate re-points the incoming freeze to the item the target already has."""
    log = Log()
    frozen = HoldoutFrozen(
        freeze_id='old', machine_class=MachineClass(class_name='car', source='detector')
    )
    log.add([cb.human_draft(ClaimKind.HOLDOUT_FROZEN, VIEW, frozen, op_id='f')])
    log.add(cb.clear_class(VIEW, hidden=[], op_id='c'))
    onto: list[Any] = cbc.carry_freeze_onto(
        log.claims,
        VIEW,
        job_id=JOB,
        source_slug=SLUG,
        op_id=OP,
        rename=rename,
        borrow_hint=lambda _name, _at: None,
    )
    assert [d.payload.machine_class for d in onto] == [None]


def test_a_merge_record_names_merged_origins_and_no_origins() -> None:
    records: list[Any] = cbc.combine_merge_record(
        VIEW, job_id=JOB, merged_origins=['src:c1'], op_id=OP
    )
    (record,) = records
    assert (record.payload.origins, record.payload.merged_origins) == ((), ('src:c1',))
    assert (record.actor_kind, record.actor, record.carried_actor_kind) == (
        ActorKind.COMBINE,
        'combine:job1',
        None,
    )


def test_a_claim_that_carries_a_decider_must_be_a_combine_claim_of_a_person_or_import() -> None:
    (draft,) = cb.exclude(VIEW, reason='a', op_id='1')
    with pytest.raises(ClaimError):
        ClaimDraft(
            ActorKind.HUMAN,
            'api',
            '1',
            draft.kind,
            draft.subject,
            draft.payload,
            carried_actor_kind=ActorKind.HUMAN,
        )
    with pytest.raises(ClaimError):
        ClaimDraft(
            ActorKind.COMBINE,
            'combine:j',
            '1',
            draft.kind,
            draft.subject,
            draft.payload,
            carried_actor_kind=ActorKind.COMBINE,
        )


def test_the_carried_decider_ranks_but_a_person_in_the_target_beats_it() -> None:
    carried = _carried_claim(ActorKind.HUMAN, claim_id=9)
    person = _person_claim(claim_id=2)
    assert carried.rank == person.rank == 2
    assert carried.decider is ActorKind.HUMAN
    assert carried.actor_kind is ActorKind.COMBINE
    assert person.order > carried.order
    assert _carried_claim(ActorKind.IMPORT, claim_id=9).rank == 1


def _person_claim(*, claim_id: int) -> Claim:
    (draft,) = cb.exclude(VIEW, reason='a', op_id='1')
    return commit(draft, claim_id=claim_id, at=t(1))


def _carried_claim(decider: ActorKind, *, claim_id: int) -> Claim:
    (draft,) = cb.exclude(VIEW, reason='a', op_id='1')
    carried = ClaimDraft(
        ActorKind.COMBINE,
        'combine:j:s',
        '1',
        draft.kind,
        draft.subject,
        draft.payload,
        carried_actor_kind=decider,
    )
    return commit(carried, claim_id=claim_id, at=t(1))


# A source that renamed ``car`` to ``automobile`` and then made a new class ``car``.
RENAMED_SOURCE = RegistrySnapshot(
    (RegistryClass(1, 'automobile', former_keys=('car',)), RegistryClass(9, 'car'))
)
RENAMED_RENAME = renamer(
    {'automobile': MapTarget('item', None, 'sedan'), 'car': MapTarget('item', None, 'toy')},
    {'sedan': 20, 'toy': 21},
    RENAMED_SOURCE,
)


def test_a_name_a_source_cannot_place_is_not_carried_as_the_class_that_holds_it_now() -> None:
    log = Log()
    frozen = HoldoutFrozen(
        freeze_id='old', machine_class=MachineClass(class_name='car', source='detector')
    )
    log.add([cb.human_draft(ClaimKind.HOLDOUT_FROZEN, VIEW, frozen, op_id='f')])
    [freeze] = carry(log, freeze=True, rename=RENAMED_RENAME)
    assert freeze.payload.machine_class is None


@pytest.mark.parametrize(('hint', 'meant'), [(1, ('sedan', 20)), (9, ('toy', 21))])
def test_a_carried_label_goes_to_the_class_its_hint_names(
    hint: int, meant: tuple[str, int]
) -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=hint, op_id='h'))
    [label] = carry(log, class_claim_id=1, rename=RENAMED_RENAME)
    assert (label.payload.class_name, label.payload.class_id_hint) == meant


def test_a_moved_item_is_carried_by_the_id_of_the_class_it_is_in() -> None:
    """The item sits in a retired ``car`` while an active class has the name too: without the id
    the name alone cannot tell which, and the decision would be dropped."""
    source = RegistrySnapshot((RegistryClass(1, 'car', active=False), RegistryClass(9, 'car')))
    rename = renamer({'car': MapTarget('item', None, 'toy')}, {'toy': 21}, source)
    log = Log()
    moved = ClassMoved(partition_id='p', cluster_uid='c')
    log.add([cb.human_draft(ClaimKind.CLASS_MOVED, VIEW, moved, op_id='m')])
    [draft] = carry(log, class_claim_id=1, class_name='car', class_id=1, rename=rename)
    assert (draft.payload.class_name, draft.payload.class_id_hint) == ('toy', 21)


@pytest.mark.parametrize(
    ('opinions', 'meant'),
    [
        ([('car', 1, 0)], ('sedan', 20)),  # seen before the freeze, under the renamed class's id
        ([('car', 9, 0)], None),  # the id of the class that holds the name now
        ([('car', 1, 500)], None),  # written after the freeze
        ([], None),
    ],
)
def test_a_carried_old_freeze_borrows_its_id_from_the_items_own_opinions(
    opinions: list[tuple[str, int, int]], meant: tuple[str, int] | None
) -> None:
    log = Log()
    frozen = HoldoutFrozen(
        freeze_id='old', machine_class=MachineClass(class_name='car', source='detector')
    )
    log.add([cb.human_draft(ClaimKind.HOLDOUT_FROZEN, VIEW, frozen, op_id='f')])
    rows = [{'class_name': n, 'class_id_hint': h, 'created_at': t(at)} for n, h, at in opinions]
    item = cast('Any', SimpleNamespace(results={'class_opinions': rows}))
    [freeze] = carry(
        log, freeze=True, rename=RENAMED_RENAME, borrow_hint=hint_borrower(item, RENAMED_SOURCE)
    )
    found = freeze.payload.machine_class
    assert (None if found is None else (found.class_name, found.class_id_hint)) == meant
