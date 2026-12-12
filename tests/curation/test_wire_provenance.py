"""The item wire's provenance keys come from the record's provenance rows, never null by omission
(lane FX-WR): the answering model, prompt pack and endpoint, what labelled the class, the open-
vocabulary set, the probe and scorer versions, the flag note, the audit draw, the proposal chain and
the serving cluster."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from src.config.region_state import NO_PROFILE_ANALYSER
from src.db.repos.item_provenance import (
    AnalyserRecord,
    AuditDrawRecord,
    ClassClaimRecord,
    ClusterPlacement,
    ItemProvenance,
)
from src.db.repos.item_records import (
    AssistRecord,
    DetectionRecord,
    NoteRecord,
    ProbeRecord,
    RegionResultRecord,
    ScoreRecord,
)
from src.routers.curation._item_models import ClusterRef
from src.services.curation.wire import serialize_record
from tests.curation.test_wire_record import NOW, _record, _state, _vlm_opinion


VLM = AnalyserRecord('vlm', 'qwen-vl', '1', {'prompt_pack': 'plates@3', 'vlm_endpoint': 'local@2'})


def _wire(**over: Any) -> dict[str, Any]:
    return serialize_record(_record(**over), api_prefix='')


def test_a_vlm_answer_names_its_model_prompt_pack_and_endpoint() -> None:
    wired = _wire(
        opinions=(_vlm_opinion(analyser_id=7),),
        provenance=ItemProvenance(analysers={7: VLM}),
    )
    assert wired['vlm_model'] == 'qwen-vl'
    assert wired['vlm_prompt_pack'] == 'plates@3'
    assert wired['vlm_endpoint'] == 'local@2'


def test_an_item_with_no_vlm_answer_names_none() -> None:
    wired = _wire()
    assert (wired['vlm_model'], wired['vlm_prompt_pack'], wired['vlm_endpoint']) == (None,) * 3


def test_a_class_a_person_set_carries_the_claims_labeler_and_profile() -> None:
    state = _state(class_id=3, class_source='human', class_validated=True, class_claim_id=55)
    wired = _wire(
        state=state,
        provenance=ItemProvenance(class_claim=ClassClaimRecord('human', 'human_label', '2')),
    )
    assert wired['class_labeler'] == 'human'
    assert wired['class_detector'] == 'human_label'
    assert wired['class_detector_version'] == '2'


def test_a_machine_class_carries_the_analyser_that_decided_it() -> None:
    state = _state(class_id=3, class_source='vlm', class_opinion_source='vlm')
    wired = _wire(
        state=state,
        opinions=(_vlm_opinion(analyser_id=7),),
        provenance=ItemProvenance(analysers={7: VLM}),
    )
    assert wired['class_detector'] == 'qwen-vl'
    assert wired['class_detector_version'] == '1'
    assert wired['class_labeler'] == 'qwen-vl'


def test_a_class_nobody_set_has_no_class_provenance() -> None:
    wired = _wire()
    assert (wired['class_detector'], wired['class_detector_version']) == (None, None)
    assert wired['class_labeler'] is None


def _found(analyser_id: int, prompt: str | None) -> DetectionRecord:
    return DetectionRecord(
        analyser_id, [0, 0, 1, 1], 'car', 3, 0.8, 'Car', None, None, None, prompt, None, None, None
    )


def test_an_open_vocabulary_object_names_the_set_and_revision_that_found_it() -> None:
    sam = AnalyserRecord('open_vocab', 'street_scene', '4', {})
    wired = _wire(detections=(_found(9, 'a red car'),), provenance=ItemProvenance({9: sam}))
    assert wired['open_vocab_set'] == 'street_scene'
    assert wired['open_vocab_revision'] == 4
    assert wired['source_prompt'] == 'a red car'


def test_a_detector_object_names_no_open_vocabulary_set() -> None:
    detector = AnalyserRecord('detector', 'yolo', '11', {})
    wired = _wire(detections=(_found(9, None),), provenance=ItemProvenance({9: detector}))
    assert (wired['open_vocab_set'], wired['open_vocab_revision']) == (None, None)


def test_the_probe_and_the_scorer_name_their_versions() -> None:
    names = {
        4: AnalyserRecord('probe', 'probe', 'probe-v7', {}),
        5: AnalyserRecord('score', 'mistakenness', 'v1', {}),
    }
    wired = _wire(
        probe=ProbeRecord(4, 'bus', None, 1.2, 0.95, 0.5, NOW),
        scores=(ScoreRecord('mistakenness', 5, 0.6, NOW),),
        provenance=ItemProvenance(analysers=names),
    )
    assert wired['probe_model_version'] == 'probe-v7'
    assert wired['mistakenness_version'] == 'v1'
    assert wired['mistakenness_method'] == 'mistakenness'


def test_the_assist_block_names_the_run_that_answered() -> None:
    run = AnalyserRecord(
        'assist',
        'qwen-vl',
        '1',
        {'vlm_endpoint': 'local@2', 'prompt_pack': 'plates', 'prompt_pack_revision': 4},
    )
    assist = AssistRecord(6, uuid.UUID(int=3), NOW, 'car', 'high', [], [])
    wired = _wire(assist=assist, provenance=ItemProvenance(analysers={6: run}))
    block = wired['assist']
    assert (block['vlm_endpoint'], block['vlm_model']) == ('local@2', 'qwen-vl')
    assert (block['prompt_pack'], block['prompt_pack_revision']) == ('plates', 4)


def test_a_flagged_item_serves_the_note_of_its_flag() -> None:
    state = _state(needs_new_class=True)
    wired = _wire(state=state, provenance=ItemProvenance(new_class_note='a gizmo'))
    assert wired['needs_new_class_note'] == 'a gizmo'
    assert _wire()['needs_new_class_note'] is None


def test_an_audited_item_serves_its_draw_and_the_class_a_person_gave() -> None:
    drawn = dt.datetime(2026, 2, 3, 4, 5, 6, tzinfo=dt.UTC)
    draw = AuditDrawRecord('audit-1', drawn, 'truck', 'vlm')
    state = _state(audit_sample=True, audit_outcome='detector_wrong', class_validated=True)
    wired = _wire(state=state, provenance=ItemProvenance(audit_draw=draw))
    assert wired['audit_sample'] is True
    assert wired['audit_batch_id'] == 'audit-1'
    assert wired['audit_sampled_at'] == drawn.isoformat()
    assert (wired['audit_label_name'], wired['audit_label_source']) == ('truck', 'vlm')
    assert wired['audit_human_name'] == 'car'
    open_draw = _wire(state=_state(audit_sample=True), provenance=ItemProvenance(audit_draw=draw))
    assert open_draw['audit_human_name'] is None


def test_an_item_in_the_serving_partition_serves_its_cluster() -> None:
    partition, cluster = uuid.UUID(int=40), uuid.UUID(int=41)
    placed = ClusterPlacement(partition, cluster, 'review', 0.7, 0.2, 5, moved=False)
    wired = _wire(provenance=ItemProvenance(cluster=placed))
    assert wired['cluster'] == {
        'uid': str(cluster),
        'partition_id': str(partition),
        'state': 'review',
        'score': 0.7,
        'margin': 0.2,
        'display_no': 5,
    }
    assert ClusterRef.model_validate(wired['cluster']).display_no == 5
    unplaced = ClusterPlacement(partition, None, 'unassigned', None, None, None, moved=False)
    assert _wire(provenance=ItemProvenance(cluster=unplaced))['cluster']['uid'] is None
    assert _wire()['cluster'] is None


def test_the_proposal_chain_is_the_notes_of_the_proposal_rows() -> None:
    def note(kind: str, body: Any) -> NoteRecord:
        return NoteRecord(kind, 1, None, body, NOW)

    notes = (
        note('proposal', {'note': 'import:imp-2'}),
        note('class_mismatch', {'note': 'ignored'}),
        note('proposal', {'note': 'vlm:pack'}),
        note('proposal', {'note': 'import:imp-2'}),
    )
    assert _wire(notes=notes)['proposal_chain'] == ['import:imp-2', 'vlm:pack']
    assert _wire()['proposal_chain'] == []


def _region(analyser_id: int) -> RegionResultRecord:
    return RegionResultRecord(
        analyser_id, 'detected', None, None, None, None, None, None, None, None, None, [], None, NOW
    )


def test_the_region_result_names_the_profile_and_revision_that_produced_it() -> None:
    stage = AnalyserRecord('region_stage', 'plates', '6', {})
    wired = _wire(region_result=_region(8), provenance=ItemProvenance({8: stage}))
    assert (wired['region_profile'], wired['region_profile_revision']) == ('plates', 6)


def test_a_region_stage_that_ran_under_no_profile_names_none() -> None:
    stage = AnalyserRecord('region_stage', NO_PROFILE_ANALYSER, '0', {})
    wired = _wire(region_result=_region(8), provenance=ItemProvenance({8: stage}))
    assert (wired['region_profile'], wired['region_profile_revision']) == (None, None)
    assert _wire()['region_profile'] is None


def test_the_embedding_states_are_the_states_read_per_space() -> None:
    states = {'pe_core_v1_1024': 'embedded', 'mobileclip_v1_512': 'deferred'}
    wired = _wire(provenance=ItemProvenance(embedding_states=states))
    assert wired['embedding_states'] == states
    assert _wire()['embedding_states'] == {}


def test_an_imported_item_serves_the_time_of_its_import() -> None:
    state = _state(import_ids=[uuid.UUID(int=60)])
    wired = _wire(state=state, provenance=ItemProvenance(imported_at=NOW))
    assert wired['imported_at'] == NOW.isoformat()
    assert _wire()['imported_at'] is None


def test_an_item_an_import_drew_with_no_parent_says_so() -> None:
    state = _state(import_ids=[uuid.UUID(int=60)])
    assert _wire(state=state, provenance=ItemProvenance(standalone_region=True))[
        'import_standalone_region'
    ]
    assert _wire(state=state)['import_standalone_region'] is False


def test_a_machine_class_is_labeled_when_the_opinion_that_decided_it_was_made() -> None:
    state = _state(class_id=3, class_source='vlm', class_opinion_source='vlm')
    wired = _wire(state=state, opinions=(_vlm_opinion(analyser_id=7, created_at=NOW),))
    assert wired['class_labeled_at'] == NOW.isoformat()


def test_a_class_a_person_set_keeps_the_time_of_the_claim() -> None:
    claimed = dt.datetime(2026, 3, 4, 5, 6, 7, tzinfo=dt.UTC)
    state = _state(
        class_id=3,
        class_source='human',
        class_validated=True,
        class_claim_id=55,
        class_labeled_at=claimed,
    )
    wired = _wire(state=state, opinions=(_vlm_opinion(analyser_id=7, created_at=NOW),))
    assert wired['class_labeled_at'] == claimed.isoformat()


def test_an_item_with_no_class_has_no_labeled_time() -> None:
    state = _state(class_opinion_source='vlm')
    wired = _wire(
        state=state, class_name=None, opinions=(_vlm_opinion(analyser_id=7, created_at=NOW),)
    )
    assert wired['class_labeled_at'] is None
