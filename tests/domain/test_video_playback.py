"""The playback decision (INTERFACE 15.4 item 2): its order, its closed reasons and its sentences.

Jellyfin's modes: direct play, direct stream (remux), transcode
(<https://jellyfin.org/docs/general/clients/codec-support/>).
"""

from __future__ import annotations

from dataclasses import replace
from typing import get_args

import pytest

from src.domain.video_codec import VideoFacts
from src.domain.video_playback import (
    MEDIA_TRANSCODE_MAX_DURATION_S,
    MEDIA_TRANSCODE_MIN_SPEED,
    Decision,
    Mode,
    Reason,
    State,
    Workers,
    decide,
    state_note,
    unavailable_note,
)


IPHONE = VideoFacts(
    container='mov',
    codec='hev1',
    codec_string='hev1.1.6.L93.B0',
    audio_codec='mp4a.40.2',
    bit_depth=8,
    transfer='sdr',
    width=1920,
    height=1080,
    rotation_deg=0,
    frame_rate=30.0,
    size_bytes=50_000_000,
    duration_s=245.0,
)
PRORES = replace(IPHONE, codec='apch', codec_string='apch', container='mov')
ALL_UP = Workers(remux=True, nvenc=True)
FITS = {'remux': True, 'transcode': True}


def pick(
    supported: list[str],
    *,
    failed: list[str] | None = None,
    facts: VideoFacts = IPHONE,
    present: bool = True,
    workers: Workers = ALL_UP,
    fits: dict[str, bool] | None = None,
) -> Decision:
    return decide(facts, present, supported, failed or [], workers, FITS if fits is None else fits)


def test_a_browser_that_plays_the_original_gets_direct_play() -> None:
    assert pick(['original', 'remux', 'transcode']) == Decision('direct', 'video')


def test_an_original_that_gave_no_picture_is_skipped_for_the_remux() -> None:
    assert pick(['original', 'remux'], failed=['original']) == Decision('remux', 'video')


def test_a_remux_is_chosen_only_with_a_live_remux_worker() -> None:
    down = Workers(remux=False, nvenc=True)
    assert pick(['remux'], workers=ALL_UP) == Decision('remux', 'video')
    assert pick(['remux'], workers=down) == Decision('none', reason='media_service_down')


def test_a_remux_that_cannot_be_made_falls_to_the_transcode_when_the_browser_takes_it() -> None:
    down = Workers(remux=False, nvenc=True)
    assert pick(['remux', 'transcode'], workers=down) == Decision('transcode', 'hls')


def test_a_remux_that_failed_goes_to_the_transcode() -> None:
    assert pick(['remux', 'transcode'], failed=['remux']) == Decision('transcode', 'hls')


def test_a_transcode_needs_a_proven_encoder() -> None:
    assert pick(['transcode']) == Decision('transcode', 'hls')
    none = Workers(remux=True, nvenc=False)
    assert pick(['transcode'], workers=none) == Decision('none', reason='no_encoder')


def test_a_video_over_the_duration_bound_is_too_long() -> None:
    five_hours = replace(IPHONE, duration_s=5 * 3600.0)
    assert pick(['transcode'], facts=five_hours) == Decision('none', reason='too_long')
    edge = replace(IPHONE, duration_s=MEDIA_TRANSCODE_MAX_DURATION_S)
    assert pick(['transcode'], facts=edge) == Decision('transcode', 'hls')


def test_the_duration_bound_is_the_soft_limit_times_the_assumed_speed() -> None:
    assert MEDIA_TRANSCODE_MIN_SPEED == 2.0
    assert MEDIA_TRANSCODE_MAX_DURATION_S == 7_200 * 2.0


def test_a_version_that_does_not_fit_the_cache_is_refused_for_its_mode() -> None:
    assert pick(['remux'], fits={'remux': False}) == Decision('none', reason='too_large_for_cache')
    assert pick(['transcode'], fits={'transcode': False}) == Decision(
        'none', reason='too_large_for_cache'
    )


def test_a_missing_source_beats_every_other_rule() -> None:
    assert pick(['original', 'remux', 'transcode'], present=False) == Decision(
        'none', reason='source_missing'
    )


def test_every_key_failed_is_all_failed() -> None:
    assert pick(['original', 'transcode'], failed=['original', 'transcode']) == Decision(
        'none', reason='all_failed'
    )


def test_nothing_supported_is_browser_cannot_play() -> None:
    assert pick([]) == Decision('none', reason='browser_cannot_play')


def test_prores_is_never_remuxed_even_when_a_client_says_it_can_play_one() -> None:
    assert pick(['remux'], facts=PRORES) == Decision('none', reason='browser_cannot_play')
    assert pick(['remux', 'transcode'], facts=PRORES) == Decision('transcode', 'hls')


def test_when_nothing_works_the_reason_is_the_first_preferred_mode_that_was_refused() -> None:
    nothing = Workers(remux=False, nvenc=False)
    assert pick(['remux', 'transcode'], workers=nothing) == Decision(
        'none', reason='media_service_down'
    )


def test_a_file_the_scan_read_no_container_from_is_never_prepared() -> None:
    """A text file saved as ``x.mp4`` is stored with no container: ``ffmpeg.input_args`` refuses it,
    so no remux or transcode may be offered (it would start a job that can only fail)."""
    unread = replace(IPHONE, container=None, codec=None, codec_string=None, audio_codec=None)
    refused = Decision('none', reason='unsupported_input')
    assert pick(['remux'], facts=unread) == refused
    assert pick(['transcode'], facts=unread) == refused
    assert pick(['remux', 'transcode'], facts=unread) == refused
    assert pick(['original', 'remux', 'transcode'], failed=['original'], facts=unread) == refused
    assert pick(['original', 'remux', 'transcode'], facts=unread) == Decision('direct', 'video')
    assert unavailable_note('unsupported_input', unread) == (
        'This video file could not be read for conversion.'
    )


def test_the_unsupported_modes_never_win_over_a_supported_one_later_in_the_order() -> None:
    assert pick(['transcode', 'original']) == Decision('direct', 'video')


# --- sentences ----------------------------------------------------------------------------------


def test_each_reason_has_its_own_sentence_without_a_path() -> None:
    sentences = {reason: unavailable_note(reason, IPHONE) for reason in get_args(Reason)}
    assert len(set(sentences.values())) == len(sentences)
    for sentence in sentences.values():
        assert '/' not in sentence
        assert sentence.endswith('.')


def test_the_served_sentences_are_the_owner_s_words() -> None:
    assert unavailable_note('no_encoder', IPHONE) == (
        "This browser cannot play this video's format (HEVC (H.265)), and this server has no "
        'working video encoder to convert it.'
    )
    assert unavailable_note('too_long', IPHONE) == (
        'This video is too long to convert here (4 hours at most).'
    )
    assert state_note('remux', 'preparing') == 'Preparing this video for your browser'
    assert state_note('transcode', 'preparing', ready_s=80.0, duration_s=245.0) == (
        'Preparing this video for your browser: 1:20 of 4:05 ready'
    )
    assert state_note('transcode', 'preparing', ready_s=None, duration_s=245.0) == (
        'Waiting for another video to finish preparing'
    )
    assert state_note('transcode', 'failed', failure='unsupported_input') == (
        'This video file could not be read for conversion.'
    )
    assert state_note('transcode', 'failed', failure='timeout') == (
        'Preparing this video took too long. Try again.'
    )


@pytest.mark.parametrize('mode', ['direct', 'remux', 'transcode'])
def test_every_state_and_failure_sentence_is_free_of_paths(mode: Mode) -> None:
    failures = [
        'unsupported_input',
        'timeout',
        'source_unreadable',
        'out_of_space',
        'encoder_unavailable',
        'cancelled',
        'job_lost',
        None,
    ]
    notes = [state_note(mode, 'failed', failure=f) for f in failures]
    notes += [state_note(mode, s, ready_s=3.0, duration_s=9.0) for s in get_args(State)]
    assert all('/' not in note for note in notes)
