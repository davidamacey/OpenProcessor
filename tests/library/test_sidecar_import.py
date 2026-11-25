"""Importing an OpenProcessor sidecar into another library: the claims it becomes and the guards.

These offline tests hold the pure rules (what claims, whose export is ignored, how keywords group);
``test_sidecar_import_db.py`` writes the claims through the real act path and reads the folded values.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from src.domain.claim_builders_sidecar_import import IMPORT_ACTOR, exported_edit_claims
from src.domain.claim_kinds import ActorKind, ClaimKind
from src.domain.claim_payloads import CaptureCorrected, TextSet
from src.domain.library_operations import LIBRARY_OPERATION_KINDS, OPERATION_SENTENCES
from src.services.library.metadata import sidecar_import


ORIGIN = '6f1d0c1e-2b0a-4c53-9a53-0d5f4b7c9e11'
EDITS: dict[str, Any] = {
    'origin': ORIGIN,
    'taken_local': '2020-01-02T03:04:05',
    'offset_minutes': 120,
    'lat': 48.5,
    'lon': -122.25,
    'altitude_m': 12.5,
    'title': 'Sunset',
    'caption': 'Line one\nline two',
    'keywords': ['Places/Coast/Pier', 'Trip'],
}


def test_the_edits_become_one_capture_claim_and_one_text_claim_of_the_import_actor() -> None:
    drafts = exported_edit_claims(7, EDITS, op_id='op-1')
    assert [d.kind for d in drafts] == [ClaimKind.CAPTURE_CORRECTED, ClaimKind.TEXT_SET]
    assert {(d.actor_kind, d.actor, d.op_id) for d in drafts} == {
        (ActorKind.IMPORT, IMPORT_ACTOR, 'op-1')
    }
    capture, text = (d.payload for d in drafts)
    assert isinstance(capture, CaptureCorrected)
    assert capture.taken_local == dt.datetime.fromisoformat('2020-01-02T03:04:05')
    assert (capture.offset_minutes, capture.lat, capture.lon) == (120, 48.5, -122.25)
    assert capture.altitude_m == 12.5
    assert isinstance(text, TextSet)
    assert (text.title, text.caption) == ('Sunset', 'Line one\nline two')
    assert {d.subject.photo_key for d in drafts} == {7}


def test_only_what_the_sidecar_carried_is_claimed() -> None:
    assert exported_edit_claims(1, {'origin': ORIGIN, 'keywords': ['a']}, op_id=None) == []
    only_title = exported_edit_claims(1, {'title': 'T'}, op_id=None)
    assert [d.kind for d in only_title] == [ClaimKind.TEXT_SET]
    only_place = exported_edit_claims(1, {'lat': 1.0, 'lon': 2.0}, op_id=None)
    payload = only_place[0].payload
    assert isinstance(payload, CaptureCorrected)
    assert payload.taken_local is None
    assert (payload.lat, payload.lon) == (1.0, 2.0)


def test_a_library_ignores_the_sidecar_of_its_own_export() -> None:
    me = uuid.UUID(ORIGIN)
    mine = {1: {**EDITS}, 2: {**EDITS, 'origin': str(uuid.uuid4())}, 3: {**EDITS, 'origin': None}}
    assert sorted(sidecar_import.foreign_edits(me, mine)) == [2, 3]


def test_keywords_are_tagged_one_act_per_distinct_set() -> None:
    edits: dict[int, dict[str, Any]] = {
        5: {'keywords': ['A/B', 'C']},
        4: {'keywords': ['A/B', 'C']},
        6: {'keywords': ['D']},
        7: {'keywords': []},
    }
    assert sidecar_import.keyword_groups(edits) == {('A/B', 'C'): [4, 5], ('D',): [6]}


def test_the_operation_has_a_kind_and_a_served_sentence() -> None:
    assert sidecar_import.KIND in LIBRARY_OPERATION_KINDS
    assert OPERATION_SENTENCES[sidecar_import.KIND]({'n_photos': 2}).startswith('Imported')
