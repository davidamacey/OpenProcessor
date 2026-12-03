"""A video's caption tracks and their cues as the database keeps them (chapter 14).

- the tracks of a video: ``uq_video_captions_track`` (``photo_key`` leads), at most 20 rows; the served
  list asks for ``cue_count`` above 0 (a ``speech`` row exists while its transcript is still coming);
- a track is written in the caller's one transaction: the row first (insert, or update of the row the caller
  names: its label, file, language and ``external_ref`` follow), then its cues, with their speakers, replaced
  by key (``pk_video_caption_text``, the caption key leads), in chunks that stay under the wire protocol's parameter limit;
- a track no source names any more is deleted with its cues (``ON DELETE CASCADE``).

Every function takes a session inside ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, delete, insert, text, update

from src.db.models.library_video import VideoCaption, VideoCaptionText
from src.domain.storage_keys import make_key


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.webvtt import Cue

TRACKS_SQL = text(
    'SELECT caption_key, source, language, label, cue_count, vtt_key FROM video_captions '
    'WHERE project_id = :project AND photo_key = :photo AND cue_count >= :min_cues '
    'ORDER BY source, language NULLS FIRST, caption_key'
)
"""A video's tracks (``uq_video_captions_track``); ``min_cues`` is 1 for what is served, 0 for the writer."""
IMAGE_IDS_SQL = text(
    "SELECT image_id FROM photos WHERE project_id = :project AND media_kind = 'video' "
    'AND photo_key = ANY(:keys) ORDER BY photo_key'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
"""The wire ids of the videos among a set of photo keys (``pk_photos``)."""
_CUE_CHUNK = 5_000
"""Cue rows per statement: 6 parameters each, far under the 65,535 of the wire protocol."""
_DROP = text(
    'DELETE FROM video_captions WHERE project_id = :project AND caption_key = ANY(:keys) '
    'RETURNING vtt_key'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


@dataclass(frozen=True)
class TrackRow:
    """One ``video_captions`` row as the readers and the writer use it."""

    caption_key: int
    source: str
    language: str | None
    label: str
    cue_count: int
    vtt_key: str


async def tracks_of(
    session: AsyncSession, project: uuid.UUID, photo_key: int, *, min_cues: int
) -> list[TrackRow]:
    """The caption tracks of the video, in a fixed order; the ones with fewer than ``min_cues`` cues are left out.

    Whoever serves tracks asks for 1: a ``speech`` row exists, with no cue, while its transcript is coming."""
    rows = await session.execute(
        TRACKS_SQL, {'project': project, 'photo': photo_key, 'min_cues': min_cues}
    )
    return [TrackRow(*r) for r in rows]


async def write_track(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    *,
    existing: TrackRow | None,
    source: str,
    language: str | None,
    label: str,
    vtt_key: str,
    cues: Sequence[Cue],
    external_ref: str | None = None,
) -> int:
    """Store a track and replace its cues; the caption key. ``existing`` is the row to write over
    (:func:`tracks_of`: the row of the same source and language, or a ``speech`` row whatever its language,
    as a video has one), or ``None`` for a new track. ``external_ref`` names the file of the service the
    track came from (OpenTranscribe's file id)."""
    if existing is None:
        inserted = await session.execute(
            insert(VideoCaption)
            .values(
                project_id=project,
                photo_key=photo_key,
                source=source,
                language=language,
                label=label,
                vtt_key=make_key(*vtt_key.split('/')),
                cue_count=len(cues),
                external_ref=external_ref,
            )
            .returning(VideoCaption.caption_key)
        )
        key = int(inserted.scalar_one())
    else:
        key = existing.caption_key
        await session.execute(
            update(VideoCaption)
            .where(VideoCaption.caption_key == key)
            .values(
                language=language,
                label=label,
                vtt_key=make_key(*vtt_key.split('/')),
                cue_count=len(cues),
                external_ref=external_ref,
            )
        )
        await session.execute(delete(VideoCaptionText).where(VideoCaptionText.caption_key == key))
    rows = [
        {
            'caption_key': key,
            'project_id': project,
            'seq': seq,
            'start_s': cue.start_ms / 1000,
            'end_s': cue.end_ms / 1000,
            'text': cue.text,
            'speaker': cue.speaker,
        }
        for seq, cue in enumerate(cues)
    ]
    for start in range(0, len(rows), _CUE_CHUNK):
        await session.execute(insert(VideoCaptionText), rows[start : start + _CUE_CHUNK])
    return key


async def drop_tracks(
    session: AsyncSession, project: uuid.UUID, caption_keys: Sequence[int]
) -> list[str]:
    """Delete the tracks (their cues go with them); the store keys of their WebVTT files, to be removed."""
    if not caption_keys:
        return []
    result = await session.execute(_DROP, {'project': project, 'keys': list(caption_keys)})
    return [r.vtt_key for r in result]


async def video_image_ids(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[uuid.UUID]:
    """The ``image_id`` of each of ``photo_keys`` that is a video of the project, in key order."""
    rows = await session.execute(IMAGE_IDS_SQL, {'project': project, 'keys': list(photo_keys)})
    return [r.image_id for r in rows]
