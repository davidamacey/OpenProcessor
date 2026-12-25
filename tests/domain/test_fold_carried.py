"""The fold of a combine's carried claims: a decision a person made in a source stays a person's."""

from __future__ import annotations

from src.domain import (
    claim_builders as cb,
    claim_builders_combine as cbc,
    claim_builders_import as cbi,
    claim_builders_region as cbr,
)
from src.domain.claim_kinds import ClaimKind
from src.domain.claims import Claim, ClaimDraft
from src.domain.region_boxes import RegionBox
from src.domain.region_edit_rules import BoxEdit
from tests.domain.fold_support import BOX, VIEW, Log, folded, inputs


JOB = 'job1'
MOVED = (0.2, 0.2, 0.6, 0.6)


def source_log(*steps: list[ClaimDraft]) -> Log:
    log = Log()
    for step in steps:
        log.add(step)
    return log


def carried(log: Log, *, class_claim_id: int | None = None) -> list[ClaimDraft]:
    """What the combine writes in the target for the source item's claims in ``log``."""
    return cbc.carry_item_claims(
        log.claims,
        job_id=JOB,
        source_slug='src',
        op_id='c',
        photo_key=VIEW.photo_key,
        rename=lambda name, _hint: (name, {'car': 1, 'truck': 2, 'bus': 3}.get(name)),
        borrow_hint=lambda _name, _at: None,
        class_claim_id=class_claim_id,
        freeze=False,
    )


def carried_label(name: str, hint: int, *, by: str) -> list[ClaimDraft]:
    if by == 'human':
        source = cb.label(VIEW, class_name=name, class_id_hint=hint, op_id='s')
    else:
        source = cbi.import_label(
            VIEW, import_id='i0', class_name=name, class_id_hint=hint, op_id='s'
        )
    return carried(source_log(source), class_claim_id=1)


def test_a_carried_person_label_beats_a_later_import_claim_and_locks_the_item() -> None:
    log = Log()
    log.add(carried_label('truck', 2, by='human'))
    log.add(cbi.import_label(VIEW, import_id='i1', class_name='car', class_id_hint=1, op_id='i'))
    fold = folded(inputs(log.claims))
    assert (fold.state.class_name, fold.state.class_source) == ('truck', 'human')
    assert fold.state.label_locked
    assert [c.kind for c in fold.conflicts] == ['locked_conflict']


def test_a_carried_import_label_is_an_import_label_and_loses_to_a_later_import() -> None:
    log = Log()
    log.add(carried_label('truck', 2, by='import'))
    assert folded(inputs(log.claims)).state.class_source != 'human'
    log.add(cbi.import_label(VIEW, import_id='i1', class_name='car', class_id_hint=1, op_id='i'))
    assert folded(inputs(log.claims)).state.class_name == 'car'


def test_a_person_in_the_target_beats_a_carried_person_label_written_after_it() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='h'))
    log.add(carried_label('truck', 2, by='human'))
    fold = folded(inputs(log.claims))
    assert fold.state.class_name == 'car'
    assert [c.kind for c in fold.conflicts] == ['combine_conflict']


def test_a_carried_label_that_loses_to_a_person_in_the_target_is_a_combine_conflict() -> None:
    log = Log()
    log.add(carried_label('truck', 2, by='human'))
    log.add(cb.label(VIEW, class_name='bus', class_id_hint=3, op_id='h'))
    fold = folded(inputs(log.claims))
    assert fold.state.class_name == 'bus'
    assert [c.kind for c in fold.conflicts] == ['combine_conflict']


def test_of_two_carried_person_labels_the_later_decides() -> None:
    log = Log()
    log.add(carried_label('truck', 2, by='human'))
    log.add(carried_label('bus', 3, by='human'))
    fold = folded(inputs(log.claims))
    assert (fold.state.class_name, fold.state.class_source) == ('bus', 'human')


def test_a_merge_record_does_not_flag_the_item_and_a_conflict_does() -> None:
    log = Log()
    log.add(cbc.combine_merge_record(VIEW, job_id=JOB, merged_origins=['src:c1'], op_id='m'))
    assert not folded(inputs(log.claims)).state.combine_conflict
    log.add(
        cbi.combine_conflict(
            VIEW, job_id=JOB, origins=['a:c1', 'b:c1'], merged_origins=[], op_id='m'
        )
    )
    assert folded(inputs(log.claims)).state.combine_conflict


def test_a_merge_record_after_a_conflict_leaves_the_conflict_standing() -> None:
    log = Log()
    log.add(
        cbi.combine_conflict(
            VIEW, job_id=JOB, origins=['a:c1', 'b:c1'], merged_origins=[], op_id='m'
        )
    )
    log.add(cbc.combine_merge_record(VIEW, job_id=JOB, merged_origins=['c:c1'], op_id='m2'))
    assert folded(inputs(log.claims)).state.combine_conflict


def test_carried_geometry_and_exclusion_fold_as_a_persons() -> None:
    geometry = Log()
    geometry.add(cbr.set_geometry(VIEW, MOVED, region_seq=0, op_id='g'))
    log = Log()
    log.add(carried(geometry))
    state = folded(inputs(log.claims)).state
    assert (state.geometry_source, state.bbox) == ('human', MOVED)

    exclusion = Log()
    exclusion.add(cb.exclude(VIEW, reason='not_an_object', op_id='x'))
    other = Log()
    other.add(carried(exclusion))
    deleted = folded(inputs(other.claims)).state
    assert deleted.excluded
    assert deleted.geometry_source == 'human'


def test_a_carried_import_exclusion_is_not_a_persons_delete() -> None:
    source = Log()
    source.add(cbi.import_dropped(VIEW, import_id='i0', op_id='x'))
    log = Log()
    log.add(carried(source))
    state = folded(inputs(log.claims)).state
    assert state.excluded
    assert state.geometry_source != 'human'


def test_carried_boxes_and_a_region_verdict_fold_as_a_persons() -> None:
    boxes = Log()
    boxes.add(
        cbr.put_regions(
            VIEW, [], [BoxEdit(bbox=(0.2, 0.2, 0.3, 0.3))], box_seq=0, region_seq=0, op_id='b'
        ).drafts
    )
    log = Log()
    log.add(carried(boxes))
    fold = folded(inputs(log.claims))
    assert [b.source for b in fold.boxes] == ['human']

    verdict = Log()
    shown = [RegionBox('b1', (0.1, 0.1, 0.2, 0.2), 'proposed')]
    verdict.add(
        cbr.set_region_status(
            VIEW, shown, 'no_region_visible', box_seq=1, region_seq=1, op_id='v'
        ).drafts
    )
    other = Log()
    other.add(carried(verdict))
    state = folded(inputs(other.claims)).state
    assert state.region_status == 'no_region_visible'
    assert state.region_verifier == 'human'


def test_carried_claims_keep_their_kind_set() -> None:
    source = Log()
    source.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='h'))
    source.add(cb.exclude(VIEW, reason='x', op_id='e'))
    kinds = [d.kind for d in carried(source, class_claim_id=1)]
    assert kinds == [ClaimKind.CLASS_SET, ClaimKind.EXCLUDED]
    assert VIEW.bbox == BOX
    assert all(isinstance(c, Claim) for c in source.claims)
