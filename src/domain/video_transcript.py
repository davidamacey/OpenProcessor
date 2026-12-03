"""Transcripts of videos from the person's OpenTranscribe server (chapter 14): the vocabulary and the rules.

OpenProcessor runs no speech model. It sends the sound of a video to the OpenTranscribe server the person
connected, and stores the captions that come back. This module holds the pure parts: what OpenTranscribe
calls a file's progress, the ledger reasons of a video's transcript, which state a video shows, and how a
caption cue of OpenTranscribe becomes a stored cue.
"""

from __future__ import annotations

from typing import Final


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
