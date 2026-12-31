"""Transcripts of videos from the person's OpenTranscribe server (chapter 14): the vocabulary and the rules.

OpenProcessor runs no speech model. It sends the sound of a video to the OpenTranscribe server the person
connected, and stores the captions that come back. This module holds the pure parts: what OpenTranscribe
calls a file's progress, the ledger reasons of a video's transcript, which state a video shows, and how a
caption cue of OpenTranscribe becomes a stored cue.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final

from src.domain.video_words import (
    LINK_CODE_WORDS,
    LINK_STATE_WORDS,
    TRANSCRIPT_DONE_WORDS,
    TRANSCRIPT_NO_ANALYSIS_WORDS,
    TRANSCRIPT_REASON_WORDS,
    TRANSCRIPT_STATE_WORDS,
)
from src.domain.webvtt import CaptionRefusedError, Cue, Track, normalise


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
FILE_PENDING: Final = 'pending'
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
REASON_BUSY: Final = 'ot_busy'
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
    REASON_BUSY,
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
READ_AGAIN_AFTER_S: Final = 600
"""A finished file whose transcript could not be read yet (its redaction scan still runs) is asked again this
often, until :data:`STUCK_AFTER_S`."""
REFRESH_AFTER_S: Final = 7 * 24 * 3_600
"""A transcript is read again (speakers may have been named since) when last read this long ago."""
SWEEP_BATCH: Final = 200
SEND_PER_SWEEP: Final = 8
"""The videos OpenTranscribe had no place for that one sweep starts again in a library, newest first. While this
many wait, the sweep queues no video that was not sent yet."""
MAX_QUEUED: Final = 20
"""The transcript jobs of a library the sweep's work list fills the media queue up to (playback remux waits on the
same queue)."""
SWEEP_POLL_BUDGET_S: Final = 90
UNREACHABLE_BEFORE_STOP: Final = 3
"""Files in a row with no answer after which the sweep asks the server whether it is ready."""
REFRESH_PER_PROJECT: Final = 2_000
LINK_WRITE_EVERY_S: Final = 600
"""The link row is written again after this long even when nothing changed (its ``checked_at`` is the heartbeat)."""

MAX_SPEAKERS: Final = 50
TAG: Final = 'OpenProcessor'
"""The tag the sent file carries in OpenTranscribe, so the person finds it there."""


def speech_words(cue: Cue) -> Cue | None:
    """The cue as OpenTranscribe's VTT shows it with its name label cut (``render.py``: the name is shown first on
    a speaker change as ``Name: ``, or ``Name:`` on a line of its own), or ``None`` when no words are left."""
    text = cue.text
    if cue.speaker and text.startswith(f'{cue.speaker}:'):
        text = text[len(cue.speaker) + 1 :].removeprefix(' ').removeprefix('\n').strip()
    return replace(cue, text=text) if text else None


def speech_track(vtt: str) -> Track:
    """The WebVTT and the cues of OpenTranscribe's ``/captions`` text: the one caption parser, then the label cut.
    A transcript with no speech (no text, a bare ``WEBVTT`` header, only blank cues) is a track with no cue.

    Raises:
        CaptionRefusedError: the text is over the bounds of :mod:`src.domain.webvtt` or is not WebVTT.
    """
    if not vtt.strip():
        return Track('', ())
    try:
        track = normalise(vtt.encode(), 'vtt')
    except CaptionRefusedError as refused:
        if refused.reason == 'caption_empty':
            return Track('', ())
        raise
    cues = tuple(c for c in map(speech_words, track.cues) if c is not None)
    return Track(track.vtt if cues else '', cues)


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
    analysis_missing: bool
    """Whether the video was never analysed and no analysis runs here: only analysed videos are sent."""


def link_words(state: str | None, code: str | None) -> str:
    """The sentence for the connection: its code's when it has one, else its state's."""
    if code in LINK_CODE_WORDS:
        return LINK_CODE_WORDS[code]
    return LINK_STATE_WORDS.get(state or '', TRANSCRIPT_STATE_WORDS['not_connected'])


def _waiting_words(facts: TranscriptFacts) -> str:
    """What a video that was not sent waits for."""
    if facts.ledger_reason in (REASON_LOCKED, REASON_BUSY):
        return TRANSCRIPT_REASON_WORDS[facts.ledger_reason]
    if facts.analysis_missing:
        return TRANSCRIPT_NO_ANALYSIS_WORDS
    return TRANSCRIPT_STATE_WORDS['waiting']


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
    if (
        facts.speech_row and reason != REASON_BUSY
    ):  # a video to send again still has the row of its old file
        return 'transcribing', TRANSCRIPT_STATE_WORDS['transcribing']
    return 'waiting', _waiting_words(facts)
