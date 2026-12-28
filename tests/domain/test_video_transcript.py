"""The transcript rules of chapter 14 (``src/domain/video_transcript.py``): the served words of every state and
reason, the state a video shows (the order of the card's decision 11) and how OpenTranscribe's captions become
stored cues. Pure functions; the VTT is the shape OpenTranscribe's own renderer writes."""

from __future__ import annotations

from typing import Any, get_args

import pytest
from clients._fake_opentranscribe import VTT

from src.domain import video_transcript as rules, video_words
from src.domain.webvtt import MAX_BYTES, MAX_CUES, CaptionRefusedError
from src.schemas.curation.library_video_analysis import TranscriptState


def facts(**kw: Any) -> rules.TranscriptFacts:
    base: dict[str, object] = {
        'switch_on': True,
        'configured': True,
        'link_state': 'connected',
        'link_code': None,
        'ledger_state': None,
        'ledger_reason': None,
        'speech_row': False,
        'analysis_missing': False,
    }
    return rules.TranscriptFacts(**{**base, **kw})


# --- words ----------------------------------------------------------------------------------


def test_every_transcript_state_every_reason_every_link_state_and_every_code_has_a_sentence() -> (
    None
):
    assert set(video_words.TRANSCRIPT_STATE_WORDS) == set(get_args(TranscriptState))
    assert set(video_words.TRANSCRIPT_REASON_WORDS) == set(rules.REASONS)
    assert set(video_words.LINK_STATE_WORDS) == set(rules.LINK_STATES)
    for sentence in (
        *video_words.TRANSCRIPT_STATE_WORDS.values(),
        *video_words.TRANSCRIPT_REASON_WORDS.values(),
        *video_words.LINK_STATE_WORDS.values(),
        *video_words.LINK_CODE_WORDS.values(),
    ):
        assert sentence.endswith('.')


def test_the_speech_track_is_said_to_come_from_opentranscribe_not_from_this_server() -> None:
    assert video_words.CAPTION_SOURCE_WORDS['speech'] == 'Transcript from OpenTranscribe'


# --- the state a video shows ----------------------------------------------------------------

DERIVATION = [
    # switch off wins over everything
    ({'switch_on': False, 'ledger_state': 'done'}, 'off'),
    # no address: not connected, even with a ledger row that says failed
    (
        {'configured': False, 'ledger_state': 'failed', 'ledger_reason': 'ot_failed'},
        'not_connected',
    ),
    # a finished transcript stays served while OpenTranscribe is down or refuses
    ({'ledger_state': 'done', 'link_state': 'unreachable'}, 'done'),
    ({'ledger_state': 'done', 'link_state': 'refused', 'speech_row': True}, 'done'),
    ({'ledger_state': 'skipped', 'ledger_reason': 'no_audio'}, 'no_audio'),
    (
        {'ledger_state': 'skipped', 'ledger_reason': 'no_audio', 'link_state': 'unreachable'},
        'no_audio',
    ),
    ({'ledger_state': 'failed', 'ledger_reason': 'too_large'}, 'failed'),
    (
        {'ledger_state': 'failed', 'ledger_reason': 'ot_stuck', 'link_state': 'unreachable'},
        'failed',
    ),
    ({'link_state': 'unreachable'}, 'not_connected'),
    ({'link_state': 'refused', 'link_code': 'transcribe_login'}, 'not_connected'),
    ({'link_state': None}, 'not_connected'),
    ({'ledger_state': 'pending', 'ledger_reason': 'submitted', 'speech_row': True}, 'transcribing'),
    ({'ledger_state': 'pending', 'ledger_reason': 'uploading', 'speech_row': True}, 'transcribing'),
    ({'ledger_state': 'pending', 'ledger_reason': 'not_connected'}, 'waiting'),
    ({'ledger_state': 'pending', 'ledger_reason': 'ot_busy'}, 'waiting'),
    ({'ledger_state': 'pending', 'ledger_reason': 'ot_busy', 'speech_row': True}, 'waiting'),
    ({}, 'waiting'),
    ({'ledger_state': 'skipped', 'ledger_reason': 'locked'}, 'waiting'),
]


@pytest.mark.parametrize(('given', 'state'), DERIVATION)
def test_the_state_a_video_shows_follows_the_order_of_the_card(
    given: dict[str, object], state: str
) -> None:
    shown, words = rules.transcript_view(facts(**given))
    assert shown == state
    assert words


def test_the_words_of_a_failure_are_its_reasons_not_the_generic_sentence() -> None:
    _, words = rules.transcript_view(facts(ledger_state='failed', ledger_reason='too_large'))
    assert words == video_words.TRANSCRIPT_REASON_WORDS['too_large']
    _, generic = rules.transcript_view(facts(ledger_state='failed', ledger_reason=None))
    assert generic == video_words.TRANSCRIPT_STATE_WORDS['failed']


def test_a_connection_that_refused_says_why_and_a_missing_login_names_the_variable() -> None:
    _, why = rules.transcript_view(facts(link_state='refused', link_code='transcribe_login'))
    assert 'OP_TRANSCRIBE_PASSWORD_FILE' in why
    _, missing = rules.transcript_view(
        facts(link_state='not_configured', link_code='missing_login')
    )
    assert 'OP_TRANSCRIBE_PASSWORD_FILE' in missing


def test_a_transcript_kept_after_its_file_was_deleted_in_opentranscribe_says_so() -> None:
    state, words = rules.transcript_view(facts(ledger_state='done', ledger_reason='ot_deleted'))
    assert state == 'done'
    assert words == video_words.TRANSCRIPT_DONE_WORDS['ot_deleted']


# --- the cue rule ---------------------------------------------------------------------------


def test_the_cues_of_opentranscribes_vtt_have_their_speaker_no_name_label_and_unescaped_words() -> (
    None
):
    track = rules.speech_track(VTT)
    assert [(c.start_ms, c.end_ms) for c in track.cues] == [
        (1000, 3500),
        (3500, 6000),
        (6250, 8000),
    ]
    assert [c.speaker for c in track.cues] == ['Ana Souza', 'Ana Souza', 'Speaker 2']
    assert [c.text for c in track.cues] == [
        'Tom & Jerry say hi',
        'and then it rained',
        'what a day',
    ]
    assert track.vtt.startswith('WEBVTT')


def test_a_name_on_a_line_of_its_own_and_an_ampersand_in_the_name_are_cut_cleanly() -> None:
    vtt = (
        'WEBVTT\n\n1\n00:00:00.000 --> 00:00:02.000\n'
        '<v Ana &amp; Bo><c.speaker>Ana &amp; Bo</c>:\nhello there</v>\n'
    )
    (cue,) = rules.speech_track(vtt).cues
    assert cue.speaker == 'Ana & Bo'
    assert cue.text == 'hello there'


def test_a_cue_with_no_words_is_dropped_and_the_rest_keep_a_gapless_sequence() -> None:
    vtt = (
        'WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v A>A:</v>\n\n'
        '00:00:01.000 --> 00:00:02.000\n<v A>   </v>\n\n'
        '00:00:02.000 --> 00:00:03.000\n<v A>spoken</v>\n'
    )
    assert [c.text for c in rules.speech_track(vtt).cues] == ['spoken']
    assert rules.speech_track('WEBVTT\n').cues == ()
    assert rules.speech_track('').cues == ()
    assert rules.speech_track('WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v A>A:</v>\n').cues == ()


def test_a_vtt_over_the_bounds_or_not_vtt_at_all_is_refused_with_its_reason() -> None:
    with pytest.raises(CaptionRefusedError) as unreadable:
        rules.speech_track('this is not a caption file')
    assert unreadable.value.reason == 'caption_unreadable'
    with pytest.raises(CaptionRefusedError) as large:
        rules.speech_track('WEBVTT\n\n' + 'x' * (MAX_BYTES + 1))
    assert large.value.reason == 'caption_too_large'
    many = 'WEBVTT\n\n' + ''.join(
        f'00:00:{i % 60:02d}.000 --> 00:00:{i % 60:02d}.500\nw\n\n' for i in range(MAX_CUES + 1)
    )
    with pytest.raises(CaptionRefusedError) as cues:
        rules.speech_track(many)
    assert cues.value.reason == 'caption_too_many_cues'
