"""Pure helpers of run RV4 (scripts/research/video/speech_eval.py): caption cleaning, speed, intervals, windows."""

from __future__ import annotations

import pytest

from scripts.research.video import speech_eval as se


def test_clean_cue_text_keeps_only_spoken_words() -> None:
    raw = '<i>Look</i> Celia, {\\an8}we have to go\n- [door slams]\n♪ la la ♪ (laughs) now'
    assert se.clean_cue_text(raw) == 'Look Celia, we have to go la la now'


def test_clean_cue_text_drops_speaker_dashes_per_line() -> None:
    assert se.clean_cue_text('- Hello.\n- Hi there.') == 'Hello. Hi there.'


def test_clean_cue_text_of_a_sound_only_cue_is_empty() -> None:
    assert se.clean_cue_text('[music]\n♪♪') == ''


def test_real_time_factor_and_gpu_minutes() -> None:
    rtf = se.real_time_factor(3600.0, 60.0)
    assert rtf == 60.0
    assert se.gpu_minutes_per_video_hour(rtf) == 1.0
    with pytest.raises(ValueError, match='wall time'):
        se.real_time_factor(10.0, 0.0)


def test_pooled_ratio_weights_by_words_not_by_clip() -> None:
    assert se.pooled_ratio([1, 0], [2, 8]) == pytest.approx(0.1)
    assert se.pooled_ratio([], []) == 0.0


def test_bootstrap_interval_contains_the_point_and_is_seeded() -> None:
    errors, words = [1, 0, 2, 0, 1, 3, 0, 1], [10, 12, 9, 11, 10, 14, 8, 12]
    lo, hi = se.bootstrap_pooled_ratio(errors, words, n_boot=2000) or (0, 0)
    point = se.pooled_ratio(errors, words)
    assert lo <= point <= hi
    assert se.bootstrap_pooled_ratio(errors, words, n_boot=2000) == (lo, hi)
    assert se.bootstrap_pooled_ratio([1], [10]) is None


def test_group_by_window_uses_the_span_middle() -> None:
    spans = [(0.0, 10.0, 'a'), (115.0, 130.0, 'b'), (118.0, 119.0, 'c'), (200.0, 210.0, 'd')]
    got = se.group_by_window(spans, window_s=120.0)
    assert got == {0: 'a c', 1: 'b d'}
