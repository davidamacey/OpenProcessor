"""The motion-photo vocabulary shared with the front; the range rules are tested beside their one
copy, ``engine/crates/op_media/src/motion_photo.rs``."""

from __future__ import annotations

import re
from pathlib import Path

from src.domain.motion_photo import NOT_MOTION, REFUSAL_CODES, REFUSAL_NOTES, motion_note


RUST = Path(__file__).resolve().parents[2] / 'engine/crates/op_api/src/photo_path/motion_photo.rs'


def test_every_code_the_front_can_answer_is_a_known_code() -> None:
    text = RUST.read_text()
    body = text.split('fn code_of', 1)[1].split('\n}\n', 1)[0]
    codes = set(re.findall(r'=> "([a-z_]+)"', body))
    codes |= set(re.findall(r'const LOCATION_REMAINS: &str = "([a-z_]+)"', text))
    assert codes == REFUSAL_CODES | {NOT_MOTION}


def test_every_refusal_has_a_plain_sentence_and_a_photo_with_no_video_has_none() -> None:
    assert set(REFUSAL_NOTES) == REFUSAL_CODES
    assert all(note.endswith('.') and len(note) > 20 for note in REFUSAL_NOTES.values())
    assert motion_note(NOT_MOTION) is None
    assert motion_note(None) is None
    assert motion_note('no_ftyp') == REFUSAL_NOTES['no_ftyp']
    assert motion_note('made_up') is None
