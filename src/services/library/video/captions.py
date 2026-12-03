"""A video's caption tracks: how a track is named, labelled and keyed (chapter 14).

A track is one row of ``video_captions`` and one WebVTT file in the store. Its wire id is derived from the
video, the source and the language (the table keeps no public id and an integer key never leaves the
server), so a track written again keeps its id and a player that holds a track url keeps a good one.

The file of a track lives under the video's own folder (``derived/video/<video id>/captions/``), which the
erasure of the video and the orphan sweep of the prepared-video cache both remove as a whole.
"""

from __future__ import annotations

import re
import uuid
from typing import Final

from src.domain import video_keys, video_words
from src.domain.storage_keys import store_kind_key
from src.domain.wire_ids import to_wire


_NAMESPACE: Final = uuid.UUID('c0e5b2a8-6f0e-4d57-9b1a-3a7d4e2f81c6')
CAPTIONS_FOLDER: Final = 'captions'
_LANGUAGE: Final = re.compile(r'[a-z]{2,3}')
_UNDETERMINED: Final = 'und'


def caption_wire_id(image_id: uuid.UUID, source: str, language: str | None) -> uuid.UUID:
    """The public id of the track of ``source`` and ``language`` of a video (the table's unique key)."""
    return uuid.uuid5(_NAMESPACE, f'{image_id}/{source}/{language or ""}')


def vtt_key(project_key: int, image_id: uuid.UUID, caption_id: uuid.UUID) -> str:
    """``store/projects/<key>/derived/video/<video id>/captions/<caption id>.vtt``.

    Raises:
        TypeError: ``image_id`` is not a ``uuid.UUID``.
    """
    if not isinstance(image_id, uuid.UUID):
        raise TypeError(f'video id must be a uuid.UUID: {image_id!r}')
    return store_kind_key(
        str(project_key),
        video_keys.VIDEO_KIND,
        to_wire(image_id),
        CAPTIONS_FOLDER,
        f'{caption_id}.vtt',
    )


def language_of(tag: str | None) -> str | None:
    """The language subtag of a stream's ``language`` tag (ISO 639-2: ``eng``), or ``None`` when the file
    says none (``und``, empty, or anything that is not two or three lower-case letters)."""
    found = (tag or '').strip().lower()
    return found if _LANGUAGE.fullmatch(found) and found != _UNDETERMINED else None


def track_label(source: str, language: str | None) -> str:
    """The name the captions menu shows: where the track came from, then its language."""
    words = video_words.CAPTION_SOURCE_WORDS[source]
    return words if language is None else f'{words} ({language})'
