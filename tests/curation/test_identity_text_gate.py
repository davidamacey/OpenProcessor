"""The box wire carries the reading's tier, reader and vote fields, and carries no reading field at all
while the mode of text on an object is off for a profile that marks its regions as identity text."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.repos.item_records import BoxRecord, BoxTextRecord
from src.domain.wire_ids import to_wire
from src.services.curation import wire_record
from src.services.curation.wire_record import record_box, serialize_record, text_shown
from src.services.detection.region_text import TEXT_BOX_ATTRS

from .test_wire_record import NOW, _record


READING = 'QW3RT7YU1OP9'
VOTE = uuid.UUID(int=11)


def _box(**over: Any) -> BoxRecord:
    base: dict[str, Any] = {
        'box_id': 'b1', 'box_key': 70, 'bbox': [0.1, 0.1, 0.2, 0.2], 'state': 'accepted',
        'score': 0.9, 'detector': 'd', 'detector_version': '1', 'source': None,
        'bbox_correct': None, 'confidence': None, 'rejection_reason': None, 'text': READING,
        'text_source': 'vote', 'text_choice': 'vote', 'text_disagreement': None,
        'text_fold': READING, 'text_frame': READING, 'text_tier': 'partial',
        'text_reader': 'frame_engine_reader', 'text_reader_version': '2',
        'text_conf_char_min': 0.8, 'text_frames': 3, 'text_frames_agree': 2, 'text_vote_id': VOTE,
        'ordinal': 0, 'detected_at': NOW,
        'texts': (
            BoxTextRecord('vote', 3, READING, READING, READING, None, 0.9, 0.8, None, None),
        ),
    }  # fmt: skip
    return BoxRecord(**(base | over))


def test_a_box_serves_the_tier_the_reader_and_the_vote_fields_of_its_winning_reading() -> None:
    served = record_box(_box(), text_shown=True)

    assert (served.text_tier, served.text_reader, served.text_reader_version) == (
        'partial',
        'frame_engine_reader',
        '2',
    )
    assert (served.text_frames, served.text_frames_agree) == (3, 2)
    assert served.text_vote_id == to_wire(VOTE)
    assert (served.text_frame, served.text_conf_char_min) == (READING, 0.8)


def test_a_box_with_no_vote_serves_no_vote_id() -> None:
    served = record_box(
        _box(text_vote_id=None, text_frames=None, text_frames_agree=None), text_shown=True
    )

    assert (served.text_vote_id, served.text_frames, served.text_frames_agree) == (None, None, None)


def test_no_reading_field_is_served_while_the_mode_is_off() -> None:
    served = record_box(_box(), text_shown=False)

    assert {name: getattr(served, name) for name in TEXT_BOX_ATTRS} == dict.fromkeys(TEXT_BOX_ATTRS)
    assert (served.box_id, served.state, served.bbox_norm) == (
        'b1',
        'accepted',
        (0.1, 0.1, 0.2, 0.2),
    )


@pytest.mark.parametrize(
    ('mode', 'marked', 'shown'),
    [('off', True, False), ('raw', True, True), ('off', False, True), ('raw', False, True)],
)
def test_a_record_shows_its_readings_unless_off_for_identity_text(
    monkeypatch: pytest.MonkeyPatch, mode: str, marked: bool, shown: bool
) -> None:
    monkeypatch.setattr(wire_record, 'active_profile_marks_identity_text', lambda: marked)

    assert text_shown(_record(boxes=(_box(),), text_mode=mode)) is shown


def test_a_record_built_by_hand_serves_no_reading_under_a_marked_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wire_record, 'active_profile_marks_identity_text', lambda: True)

    wired = serialize_record(_record(boxes=(_box(),)), api_prefix='/p', label='Box')

    [served] = wired['region_boxes']
    assert all(served[name] is None for name in TEXT_BOX_ATTRS if name in served)
    assert served['box_id'] == 'b1'


def test_the_wire_of_a_raw_record_carries_the_vote_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wire_record, 'active_profile_marks_identity_text', lambda: True)

    wired = serialize_record(
        _record(boxes=(_box(),), text_mode='raw'), api_prefix='/p', label='Box'
    )

    [served] = wired['region_boxes']
    assert (served['text'], served['text_tier'], served['text_frames']) == (READING, 'partial', 3)
    assert served['text_vote_id'] == to_wire(VOTE)
    assert 'text_fold' not in served
    assert 'text_norm' not in served
