"""Who pauses the VLM workers: a card-holding claim, or a live ``vlm use`` model swap."""

from __future__ import annotations

from src.domain import gpu_arbiter_state as state
from src.domain.queue_words import PAUSABLE_QUEUES


NOW = 1_000_000.0


def test_an_empty_or_missing_document_pauses_nothing() -> None:
    assert not state.is_paused(None, now=NOW)
    assert not state.is_paused({}, now=NOW)
    assert not state.is_paused({state.ARBITER: state.ArbiterRecord().to_json()}, now=NOW)


def test_a_claim_pauses_the_workers_until_it_is_gone() -> None:
    held = {state.ARBITER: state.ArbiterRecord(claims=('job-1',)).to_json()}
    assert state.is_paused(held, now=NOW)
    # a record that only still lists a stopped service is not a claim: the run has ended
    assert not state.is_paused(
        {state.ARBITER: state.ArbiterRecord(stopped=('vlm',)).to_json()}, now=NOW
    )


def test_a_fresh_model_swap_pauses_the_workers() -> None:
    assert state.is_paused({state.VLM_SWITCH: {'at': NOW - 60}}, now=NOW)


def test_a_swap_that_crashed_stops_counting_after_the_ttl() -> None:
    stale = {state.VLM_SWITCH: {'at': NOW - state.SWITCH_TTL_S - 1}}
    assert not state.is_paused(stale, now=NOW)
    assert state.is_paused({state.VLM_SWITCH: {'at': NOW - state.SWITCH_TTL_S + 1}}, now=NOW)


def test_a_malformed_document_is_not_a_pause() -> None:
    """The key's CHECK allows any jsonb; a stray scalar must not crash a worker."""
    assert not state.is_paused(True, now=NOW)
    assert not state.is_paused({state.ARBITER: 'x', state.VLM_SWITCH: 3}, now=NOW)


def test_the_arbiter_record_round_trips() -> None:
    record = state.ArbiterRecord(
        claims=('a', 'b'), stopped=('vlm',), acknowledged=('a',), error='stop vlm: refused', at=5.0
    )
    assert state.arbiter_record({state.ARBITER: record.to_json()}) == record


def test_the_sequencer_record_round_trips_and_is_active_while_it_holds_or_has_unloaded() -> None:
    record = state.SequencerRecord(held_queues=('library',), unloaded=('pe_image_encoder',), at=7.0)
    assert state.sequencer_record({state.SEQUENCER: record.to_json()}) == record
    assert record.active
    assert state.SequencerRecord(unloaded=('pe_image_encoder',)).active
    assert not state.SequencerRecord().active


def test_a_missing_or_malformed_sequencer_section_holds_nothing() -> None:
    for value in (None, True, {}, {state.SEQUENCER: 'x'}, {state.SEQUENCER: {'held_queues': 3}}):
        assert not state.sequencer_record(value).active
        assert not state.sequencer_holds(value, 'library')


def test_the_sequencer_holds_exactly_the_queues_it_names() -> None:
    value = {state.SEQUENCER: state.SequencerRecord(held_queues=('library',)).to_json()}
    assert state.sequencer_holds(value, 'library')
    assert not state.sequencer_holds(value, 'media_analyse')


def test_the_sequencer_never_holds_a_queue_a_person_cannot_hold() -> None:
    """``periodic`` carries the beat and ``interactive`` what a person waits for; both stay free."""
    assert set(state.SEQUENCER_QUEUES) <= set(PAUSABLE_QUEUES)
    assert 'periodic' not in state.SEQUENCER_QUEUES
    assert 'interactive' not in state.SEQUENCER_QUEUES


def test_the_sequencer_section_is_the_one_the_sql_reads() -> None:
    """The two hold statements spell the path ``{sequencer,held_queues}`` as text."""
    assert f'{{{state.SEQUENCER},{state.HELD_QUEUES}}}' == '{sequencer,held_queues}'
    assert state.KEY == 'vlm_paused_for_training'


def test_a_claim_confirmed_stays_confirmed_and_a_new_one_waits_for_its_unloads() -> None:
    previous = state.ArbiterRecord(claims=('a',), acknowledged=('a',))
    record = state.sequenced_record(('a', 'b'), previous, confirmed=False, error='unload x: no')
    assert record.claims == ('a', 'b')
    assert record.acknowledged == ('a',)
    assert record.error == 'unload x: no'
    done = state.sequenced_record(('a', 'b'), previous, confirmed=True, error=None)
    assert done.acknowledged == ('a', 'b')


def test_an_acknowledgement_of_a_claim_that_ended_is_dropped() -> None:
    previous = state.ArbiterRecord(claims=('a', 'b'), acknowledged=('a', 'b'))
    record = state.sequenced_record(('b',), previous, confirmed=False, error=None)
    assert record.acknowledged == ('b',)
