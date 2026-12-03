"""Transcripts of videos from the person's OpenTranscribe server (chapter 14): the vocabulary and the rules.

OpenProcessor runs no speech model. It sends the sound of a video to the OpenTranscribe server the person
connected, and stores the captions that come back. This module holds the pure parts: what OpenTranscribe
calls a file's progress, the ledger reasons of a video's transcript, which state a video shows, and how a
caption cue of OpenTranscribe becomes a stored cue.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Final

import webvtt
from webvtt.errors import MalformedCaptionError, MalformedFileError

from src.domain.video_words import (
    LINK_CODE_WORDS,
    LINK_STATE_WORDS,
    TRANSCRIPT_DONE_WORDS,
    TRANSCRIPT_REASON_WORDS,
    TRANSCRIPT_STATE_WORDS,
)


FILE_STATUSES: Final = (
    'pending',
    'queued',
    'downloading',
    'processing',
    'completed',
    'error',
    'cancelling',
    'cancelled',
    'orphaned',
    'quarantined',
)
"""OpenTranscribe's ``FileStatus`` (OpenTranscribe backend/app/core/enums.py:14-31)."""
FILE_COMPLETED: Final = 'completed'
FILE_FAILED: Final = frozenset({'error', 'cancelled', 'orphaned', 'quarantined'})
"""The statuses of a file that will never complete: its transcript cannot come."""
FILE_FINISHED: Final = frozenset({FILE_COMPLETED}) | FILE_FAILED
"""The statuses after which asking again changes nothing."""


LINK_STATES: Final = ('connected', 'not_configured', 'unreachable', 'refused')
"""The state of the connection to OpenTranscribe, as the sweep last found it."""
LINK_RETRY_AFTER_S: Final = 3_600
"""After a refused sign-in nothing signs in again until the address or the user changes or this long has passed
(OpenTranscribe locks an account after five failures)."""

REASON_UPLOADING: Final = 'uploading'
REASON_SUBMITTED: Final = 'submitted'
REASON_NO_AUDIO: Final = 'no_audio'
REASON_LOCKED: Final = 'locked'
REASON_NOT_CONNECTED: Final = 'not_connected'
REASON_TOO_LARGE: Final = 'too_large'
REASON_NOT_ALLOWED: Final = 'not_allowed'
REASON_FAILED: Final = 'ot_failed'
REASON_DELETED: Final = 'ot_deleted'
REASON_STUCK: Final = 'ot_stuck'
REASONS: Final = (
    REASON_UPLOADING,
    REASON_SUBMITTED,
    REASON_NO_AUDIO,
    REASON_LOCKED,
    REASON_NOT_CONNECTED,
    REASON_TOO_LARGE,
    REASON_NOT_ALLOWED,
    REASON_FAILED,
    REASON_DELETED,
    REASON_STUCK,
)
"""The closed reasons of an ``analysis_ledger`` row of kind ``video_transcript``. A reason marks the step, so a
restart knows whether bytes may have landed (``uploading``: send again with the same file id)."""

STUCK_AFTER_S: Final = 48 * 3_600
"""A file OpenTranscribe has not finished this long after it was sent fails (``ot_stuck``)."""
REFRESH_AFTER_S: Final = 7 * 24 * 3_600
"""A transcript is read again (speakers may have been named since) when last read this long ago."""
SWEEP_BATCH: Final = 200
SWEEP_POLL_BUDGET_S: Final = 90
REFRESH_PER_PROJECT: Final = 2_000
LINK_WRITE_EVERY_S: Final = 600
"""The link row is written again after this long even when nothing changed (its ``checked_at`` is the heartbeat)."""

MAX_CUES: Final = 20_000
MAX_VTT_BYTES: Final = 2 * 1024 * 1024
MAX_SPEAKERS: Final = 50
TAG: Final = 'OpenProcessor'
"""The tag the sent file carries in OpenTranscribe, so the person finds it there."""


class SpeechRefusedError(ValueError):
    """A caption file OpenTranscribe returned that is stored as no track; ``reason`` is one of
    ``caption_too_large``, ``caption_too_many_cues``, ``caption_unreadable``."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class SpeechCue:
    """One stored cue of a transcript: the words without the name label or tags, and who said them."""

    seq: int
    start_s: float
    end_s: float
    text: str
    speaker: str | None


def _cue_words(text: str, voice: str | None) -> str:
    """The words of a cue as OpenTranscribe's VTT shows them (``render.py``: the name is shown first on a speaker
    change as ``Name: ``, or ``Name:`` on a line of its own); entities are unescaped after the label is cut, so
    a name with an ampersand still matches."""
    if voice and text.startswith(f'{voice}:'):
        text = text[len(voice) + 1 :].removeprefix(' ').removeprefix('\n')
    return html.unescape(text).strip()


def speech_cues(vtt: str) -> tuple[SpeechCue, ...]:
    """The cues of OpenTranscribe's ``/captions`` text, parsed by webvtt-py 0.8.0 (``Caption.voice``,
    ``Caption.text``, times in milliseconds). A cue with no words is dropped; no cues at all is an empty tuple.

    Raises:
        SpeechRefusedError: the text is over :data:`MAX_VTT_BYTES`, holds more than :data:`MAX_CUES` cues, or
            is not WebVTT.
    """
    if len(vtt.encode()) > MAX_VTT_BYTES:
        raise SpeechRefusedError('caption_too_large')
    try:
        captions = webvtt.from_string(vtt).captions
    except (MalformedFileError, MalformedCaptionError):
        raise SpeechRefusedError('caption_unreadable') from None
    if len(captions) > MAX_CUES:
        raise SpeechRefusedError('caption_too_many_cues')
    cues: list[SpeechCue] = []
    for caption in captions:
        voice = caption.voice or None
        words = _cue_words(caption.text, voice)
        if words:
            speaker = None if voice is None else html.unescape(voice)
            cues.append(
                SpeechCue(
                    len(cues),
                    caption.start_in_milliseconds / 1000,
                    caption.end_in_milliseconds / 1000,
                    words,
                    speaker,
                )
            )
    return tuple(cues)


@dataclass(frozen=True)
class TranscriptFacts:
    """What decides the state a video's transcript shows; every field is a read, none is a guess."""

    switch_on: bool
    configured: bool
    link_state: str | None
    """The connection's state from the link row; ``None`` before the first sweep."""
    link_code: str | None
    ledger_state: str | None
    """The ``video_transcript`` ledger row's state, ``None`` when it has none."""
    ledger_reason: str | None
    speech_row: bool
    """Whether the video has a ``speech`` caption row that names an OpenTranscribe file."""


def link_words(state: str | None, code: str | None) -> str:
    """The sentence for the connection: its code's when it has one, else its state's."""
    if code in LINK_CODE_WORDS:
        return LINK_CODE_WORDS[code]
    return LINK_STATE_WORDS.get(state or '', TRANSCRIPT_STATE_WORDS['not_connected'])


def transcript_view(facts: TranscriptFacts) -> tuple[str, str]:
    """``(state, words)`` of a video's transcript, in the order the card fixes: the switch, the address, the
    stored result (a finished transcript stays served while OpenTranscribe is down), a video with no sound, a
    failure, the connection, then whether the file was sent."""
    if not facts.switch_on:
        return 'off', TRANSCRIPT_STATE_WORDS['off']
    if not facts.configured:
        return 'not_connected', link_words('not_configured', None)
    state, reason = facts.ledger_state, facts.ledger_reason
    if state == 'done':
        return 'done', TRANSCRIPT_DONE_WORDS.get(reason or '', TRANSCRIPT_STATE_WORDS['done'])
    if state == 'skipped' and reason == REASON_NO_AUDIO:
        return 'no_audio', TRANSCRIPT_REASON_WORDS[REASON_NO_AUDIO]
    if state == 'failed':
        return 'failed', TRANSCRIPT_REASON_WORDS.get(reason or '', TRANSCRIPT_STATE_WORDS['failed'])
    if facts.link_state != 'connected':
        return 'not_connected', link_words(facts.link_state, facts.link_code)
    if facts.speech_row:
        return 'transcribing', TRANSCRIPT_STATE_WORDS['transcribing']
    held = TRANSCRIPT_REASON_WORDS.get(reason or '') if reason == REASON_LOCKED else None
    return 'waiting', held or TRANSCRIPT_STATE_WORDS['waiting']
