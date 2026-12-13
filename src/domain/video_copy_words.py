"""The sentences a share answers with while the copy of a video is not ready, or could not be made (plan 15 section
4.12). A share never plays or sends the video's own file in its place: it says what is happening and when to ask
again. US English; the reason of a failed copy is the closed code the job stored, so an unknown code gets the generic
sentence."""

from __future__ import annotations

from typing import Final

from src.domain.redaction import PENDING_ANALYSIS, PENDING_RENDER


RETRY_AFTER_S: Final = 5
"""Seconds a viewer waits before it asks again while a copy is being made."""

PENDING_WORDS: Final = {
    PENDING_ANALYSIS: 'This video is still being checked for faces and plates. Try again in a moment.',
    PENDING_RENDER: 'This video is being prepared for sharing. Try again in a moment.',
}
FAILED_WORDS: Final = {
    'source_unreadable': 'This video could not be prepared because its file could not be read.',
    'unsupported_input': 'This video could not be prepared because its format is not supported.',
    'out_of_space': 'This video could not be prepared because the server has no room left.',
    'timeout': 'This video could not be prepared because it took too long. It will be tried again later.',
    'encoder_unavailable': "This video could not be prepared because the server's video encoder is not available.",
}
FAILED_GENERIC: Final = 'This video could not be prepared. It will be tried again later.'


def failed_words(reason: str) -> str:
    """The sentence of a copy that failed with ``reason``."""
    return FAILED_WORDS.get(reason, FAILED_GENERIC)
