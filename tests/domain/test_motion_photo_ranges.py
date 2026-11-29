"""The motion-photo vocabulary shared with the front; the range rules are tested beside their one
copy, ``native/op_media/src/motion_photo.rs``."""

from __future__ import annotations

import re
from pathlib import Path

from src.domain.motion_photo import NOT_MOTION, REFUSAL_CODES


RUST = Path(__file__).resolve().parents[2] / 'native/op_api/src/photo_path/motion_photo.rs'


def test_every_code_the_front_can_answer_is_a_known_code() -> None:
    body = RUST.read_text().split('fn code_of', 1)[1].split('\n}\n', 1)[0]
    codes = set(re.findall(r'=> "([a-z_]+)"', body))
    assert codes == REFUSAL_CODES | {NOT_MOTION}
