"""The normalised form of a caption file: WebVTT, with its cues, inside fixed bounds (chapter 14).

A subtitle stream of a video, a ``.srt`` or a ``.vtt`` beside it, and later a transcript all end as one
WebVTT text and one list of cues. The parsing and the writing are webvtt-py's (MIT,
https://webvtt-py.readthedocs.io/en/latest/, 0.8.0: ``WebVTT.from_buffer`` reads SRT and WebVTT, takes a
byte order mark into account and keeps the colours of ``font`` tags as cue classes; ``to_string`` writes;
``Caption.voice`` is the name of the voice span ``<v Name>`` at the start of a cue, W3C WebVTT section 4.2.2,
https://webvtt-py.readthedocs.io/en/latest/usage.html). This module adds the bounds and the closed refusals, and nothing of its own parsing.
"""

from __future__ import annotations

import html
import io
from dataclasses import dataclass
from typing import Final, Literal

import webvtt
from webvtt.errors import MalformedCaptionError, MalformedFileError

from src.domain.video_words import CAPTION_REFUSAL_WORDS


MAX_TRACKS: Final = 20
"""Caption tracks one video keeps (the wire bound of ``VideoDetail.captions``)."""
MAX_CUES: Final = 20_000
MAX_BYTES: Final = 2 * 1024 * 1024
"""The size of one caption file, as read: a longer one is refused before it is parsed."""

_BLANK: Final = b' \t\r\n'
"""Bytes dropped before the first line: a file some tool wrote with blank lines ahead of its byte order mark."""
CaptionFormat = Literal['srt', 'vtt']
REFUSALS: Final = (
    'caption_too_large',
    'caption_too_many_cues',
    'caption_unreadable',
    'caption_empty',
)
"""The closed reasons a file is refused; each has a sentence in ``video_words.CAPTION_REFUSAL_WORDS``."""


class CaptionRefusedError(ValueError):
    """A caption file that is stored as no track; the message is the served sentence of ``reason``."""

    def __init__(self, reason: str) -> None:
        super().__init__(CAPTION_REFUSAL_WORDS[reason])
        self.reason = reason


@dataclass(frozen=True)
class Cue:
    """One cue: its times in milliseconds, its words without tags (entities unescaped) for search, and who
    speaks them (the name of its voice span, entities unescaped; ``None`` when the cue has none)."""

    start_ms: int
    end_ms: int
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class Track:
    """A caption file as WebVTT text and its cues, in file order."""

    vtt: str
    cues: tuple[Cue, ...]


def normalise(data: bytes, file_format: CaptionFormat) -> Track:
    """The WebVTT and the cues of ``data``, a ``.srt`` or ``.vtt`` file.

    A cue with no words is dropped. Bytes that are not valid in the file's encoding (UTF-8 unless a byte
    order mark says otherwise) are read as U+FFFD, so a file in an old code page keeps its cues.

    Raises:
        CaptionRefusedError: the file is over :data:`MAX_BYTES` or :data:`MAX_CUES`, is no caption file
            of its format, or holds no cue with words.
    """
    if len(data) > MAX_BYTES:
        raise CaptionRefusedError('caption_too_large')
    try:
        parsed = webvtt.WebVTT.from_buffer(
            io.BytesIO(data.lstrip(_BLANK)), format=file_format, errors='replace'
        )
    except (MalformedFileError, MalformedCaptionError):
        raise CaptionRefusedError('caption_unreadable') from None
    if len(parsed.captions) > MAX_CUES:
        raise CaptionRefusedError('caption_too_many_cues')
    parsed.captions[:] = [c for c in parsed.captions if c.text.strip()]
    if not parsed.captions:
        raise CaptionRefusedError('caption_empty')
    cues = tuple(
        Cue(
            c.start_in_milliseconds,
            c.end_in_milliseconds,
            html.unescape(c.text).strip(),
            (html.unescape(c.voice).strip() or None) if c.voice else None,
        )
        for c in parsed.captions
    )
    return Track(parsed.to_string(), cues)
