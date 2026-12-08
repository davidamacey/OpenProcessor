"""The segmenter fact is served with its sentence and next step, never a bare flag."""

from __future__ import annotations

from src.services.detection.segmenter_health import segmenter_words


def test_not_set_up_says_who_can_fix_it() -> None:
    message, step = segmenter_words(configured=False, reachable=False)
    assert 'No segmenter is set up' in message
    assert step is not None
    assert 'OP_' not in message + step


def test_configured_but_silent_says_what_to_check() -> None:
    _, step = segmenter_words(configured=True, reachable=False)
    assert step is not None
    assert 'running' in step


def test_ready_has_no_next_step() -> None:
    assert segmenter_words(configured=True, reachable=True)[1] is None
