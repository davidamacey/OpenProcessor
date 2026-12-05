"""Rules with a closed list of actions: the pure half (offline).

The closed lists are the wire's own and hold no webhook and no trash; an action keeps its id across revisions only
while it is the same action; the words are served; and every statement a run reads names each guard (the project,
trashed, held out, the person's earlier decision, "not acted on yet").
"""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from src.db.repos import automation_runs as runs
from src.domain import automation_words as words
from src.domain.automations import (
    ACTION_KINDS,
    LEDGER_KIND_OF_TRIGGER,
    NEEDS,
    TRIGGER_KINDS,
    Action,
    AutomationError,
    album_uuid,
    assign_action_ids,
    parse_actions,
)
from src.domain.library_operations import LIBRARY_OPERATION_KINDS, OPERATION_SENTENCES
from src.schemas.curation import library_tidy as wire


ALBUM = '6f1d2c3b-4a59-4e68-9b7a-1c2d3e4f5a6b'
OTHER = '0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d'


def test_the_domain_lists_are_the_wires_own() -> None:
    assert get_args(wire.AutomationTriggerKind) == TRIGGER_KINDS
    assert get_args(wire.AutomationActionKind) == ACTION_KINDS
    assert set(NEEDS) == set(ACTION_KINDS)
    assert set(LEDGER_KIND_OF_TRIGGER) <= set(TRIGGER_KINDS)


@pytest.mark.parametrize('kind', ['webhook', 'trash', 'delete', 'merge', 'cleanup_merge', 'http'])
def test_no_action_reaches_outside_the_gallery_or_deletes(kind: str) -> None:
    """INTERFACE N5: there is no trash action, so there is no pair "trash over clean-up" to refuse; no webhook
    either (owner question 4)."""
    assert kind not in ACTION_KINDS
    with pytest.raises(ValidationError):
        wire.AutomationAction.model_validate({'kind': kind})


def test_the_run_services_hold_no_outside_call() -> None:
    for name in ('automation_run.py', 'automations.py'):
        source = (
            (Path(wire.__file__).parents[2] / 'services' / 'library' / name).read_text().lower()
        )
        assert 'http' not in source, name
        assert 'webhook' not in source, name


def _held(*actions: Action) -> dict[str, Action]:
    return {a.action_id: a for a in actions}


def test_a_new_action_gets_an_id_and_two_album_actions_get_two() -> None:
    made = iter(['a1', 'a2'])
    got = assign_action_ids(
        [
            {'kind': 'add_to_album', 'action_id': None, 'album_id': ALBUM, 'keyword': None},
            {'kind': 'add_to_album', 'action_id': None, 'album_id': OTHER, 'keyword': None},
        ],
        {},
        lambda: next(made),
    )
    assert [a['action_id'] for a in got] == ['a1', 'a2']


def test_an_action_that_is_the_same_thing_keeps_its_id() -> None:
    before = Action('keep', 'add_to_album', ALBUM, None)
    got = assign_action_ids(
        [{'kind': 'add_to_album', 'action_id': 'keep', 'album_id': ALBUM, 'keyword': None}],
        _held(before),
        lambda: 'fresh',
    )
    assert got[0]['action_id'] == 'keep'


@pytest.mark.parametrize(
    'changed',
    [
        {'kind': 'add_to_album', 'album_id': OTHER, 'keyword': None},
        {'kind': 'add_keyword', 'album_id': None, 'keyword': 'Paperwork'},
    ],
)
def test_an_action_whose_target_changed_is_a_new_action(changed: dict[str, object]) -> None:
    """The photos the old album already took must not stop the new album from taking them."""
    before = Action('old', 'add_to_album', ALBUM, None)
    got = assign_action_ids([{'action_id': 'old', **changed}], _held(before), lambda: 'fresh')
    assert got[0]['action_id'] == 'fresh'


def test_an_id_the_rule_does_not_hold_is_refused_and_so_is_one_used_twice() -> None:
    held = _held(Action('x', 'archive', None, None))
    with pytest.raises(AutomationError):
        assign_action_ids([{'kind': 'archive', 'action_id': 'invented'}], held)
    with pytest.raises(AutomationError):
        assign_action_ids(
            [{'kind': 'archive', 'action_id': 'x'}, {'kind': 'archive', 'action_id': 'x'}], held
        )


@pytest.mark.parametrize(
    'raw',
    [
        {'kind': 'webhook', 'action_id': 'a'},
        {'kind': 'archive'},
        {'kind': 'add_to_album', 'action_id': 'a'},
        {'kind': 'add_to_album', 'action_id': 'a', 'album_id': ALBUM, 'keyword': 'k'},
        {'kind': 'add_keyword', 'action_id': 'a', 'album_id': ALBUM},
        {'kind': 'archive', 'action_id': 'a', 'keyword': 'k'},
    ],
)
def test_a_stored_action_outside_the_list_or_without_its_target_does_not_load(
    raw: dict[str, object],
) -> None:
    with pytest.raises(AutomationError):
        parse_actions([raw])


def test_a_stored_action_of_each_kind_loads() -> None:
    got = parse_actions(
        [
            {'kind': 'add_to_album', 'action_id': 'a', 'album_id': ALBUM, 'keyword': None},
            {'kind': 'add_keyword', 'action_id': 'b', 'album_id': None, 'keyword': 'Paperwork'},
            {'kind': 'set_favourite', 'action_id': 'c'},
            {'kind': 'archive', 'action_id': 'd'},
        ]
    )
    assert [a.kind for a in got] == list(ACTION_KINDS)


def test_an_album_id_is_a_uuid() -> None:
    assert album_uuid(ALBUM) == ALBUM
    for bad in (ALBUM.upper(), ALBUM.replace('-', ''), 'not an id'):
        with pytest.raises(AutomationError):
            album_uuid(bad)


def test_the_words_are_served_for_every_trigger_and_action() -> None:
    assert [k for k, _ in words.trigger_options()] == list(TRIGGER_KINDS)
    assert all(label for _, label in words.trigger_options())
    assert [(k, n) for k, _, n in words.action_options()] == list(NEEDS.items())
    assert (
        words.preview_sentence(0, capped=False, unknown=False)
        == 'The rule would act on no photo now.'
    )
    assert (
        words.preview_sentence(1, capped=False, unknown=False)
        == 'The rule would act on 1 photo now.'
    )
    assert 'at least 10,000' in words.preview_sentence(10_000, capped=True, unknown=False)


def test_a_run_is_one_library_operation_with_a_sentence_for_each_action() -> None:
    assert 'automation_run' in LIBRARY_OPERATION_KINDS
    line = OPERATION_SENTENCES['automation_run']
    base = {'rule_title': 'Receipts', 'n_photos': 12}
    assert line({**base, 'action': 'add_to_album', 'target': 'Paperwork'}) == (
        'Rule Receipts: Added 12 photos to Paperwork'
    )
    assert line({**base, 'action': 'add_keyword', 'target': 'Paperwork'}).endswith(
        'keyword Paperwork'
    )
    assert line({**base, 'action': 'set_favourite'}).endswith('Made 12 photos favorites')
    assert line({'n_photos': 1, 'action': 'archive'}) == 'Rule: Archived 1 photo'


# --- the statements ------------------------------------------------------------------------------

FILTER = ('s.project_id = CAST(:ar0 AS uuid)', 's.archived IS FALSE')


@pytest.mark.parametrize('trigger', TRIGGER_KINDS)
@pytest.mark.parametrize('action', ACTION_KINDS)
def test_every_candidate_statement_names_every_guard(trigger: str, action: str) -> None:
    sql = runs.candidate_statement(
        FILTER,
        trigger=trigger,
        action=action,
        entity_param='ar_entity' if NEEDS[action] else None,
    )
    assert 's.photo_key = ANY(CAST(:keys AS bigint[]))' in sql
    assert all(test in sql for test in FILTER)
    assert 's.trashed_at IS NULL' in sql  # a trashed photo
    assert runs.NOT_HELD_OUT in sql  # a photo of the frozen holdout
    assert 'NOT EXISTS (SELECT 1 FROM automation_runs ar0' in sql  # acted once: the primary key
    assert 'ar0.rule_id = CAST(:rule AS uuid) AND ar0.action_id = :action_id' in sql
    assert 'ORDER BY s.photo_key LIMIT :lim' in sql


def test_a_trigger_waits_for_the_state_it_names() -> None:
    assert runs.trigger_clause('ingested') == 'TRUE'
    assert "tl.kind = 'text_reader' AND tl.state = 'done'" in runs.trigger_clause('text_read')
    assert "tl.kind = 'meanings' AND tl.state = 'done'" in runs.trigger_clause('meanings_done')
    assert "kind = 'face_confirmed'" in runs.trigger_clause('person_confirmed')
    assert 'withdraws_claim_id' in runs.trigger_clause('person_confirmed')


def test_a_persons_earlier_decision_locks_the_photo_for_that_action() -> None:
    album = runs.lock_clause('add_to_album', entity_param='e')
    assert 'membership_state' in album
    assert "kind = 'member_removed'" in album
    assert ':e' in album
    assert "kind = 'favourite_set'" in runs.lock_clause('set_favourite', entity_param=None)
    assert "kind = 'archived_set'" in runs.lock_clause('archive', entity_param=None)
    assert runs.lock_clause('add_keyword', entity_param=None) == 'TRUE'
    with pytest.raises(ValueError, match='closed list'):
        runs.lock_clause('webhook', entity_param=None)


def test_the_preview_counts_a_photo_any_action_would_act_on() -> None:
    sql = runs.preview_statement(
        FILTER, trigger='ingested', branches=['NOT s.favourite', 'NOT s.archived']
    )
    assert '((NOT s.favourite) OR (NOT s.archived))' in sql
    assert 'LIMIT :cap' in sql
    assert sql.startswith('SELECT count(*) FROM (')
