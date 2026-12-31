"""The statements of the OpenTranscribe transcripts (chapter 14, lane L-OT): a video's transcript ledger row, its
``speech`` caption row and cues as they are read, the lists the sweep walks and the erasure entries that name
OpenTranscribe files. The caption rows are written by ``video_captions`` only (D-F2-6).

Every function takes a session inside ``project_tx`` (the erasure reads too: ``erasure_jobs`` is read by its project).
Wire ids (``image_id``) are turned into ``photo_key`` once, by :func:`video_row`; every other statement is by key.

- a video by its image id: ``uq_photos_image_id``, then ``pk_photo_state`` and ``uq_library_videos_photo``;
- a video's ledger row: ``pk_analysis_ledger``; its ``speech`` row: ``uq_video_captions_track`` (leading ``photo_key``);
- the files waiting for OpenTranscribe, oldest first: ``ix_analysis_ledger_open`` (the partial index of rows not done),
  then the photo by ``pk_photos`` and the ``speech`` row by ``uq_video_captions_track``;
- the videos to send: the newest ``2 * n`` of ``ix_library_videos_recent`` with an anti-join to ``pk_analysis_ledger``,
  then the rows waiting for the connection through ``ix_analysis_ledger_open``;
- the older videos to send: the next ``n`` of ``ix_library_videos_recent`` below a cursor, each ledger row by
  ``pk_analysis_ledger``;
- the transcripts to read again: ``ix_video_captions_speech`` (the partial index of ``speech`` rows), the ledger by ``pk_analysis_ledger``;
- the speakers of a video: the video's ``speech`` rows by ``uq_video_captions_track``, their cues by
  ``pk_video_caption_text``;
- the pending erasure entries of the project: ``ix_erasure_jobs_project_id``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.repos.erasure import JobRow
from src.domain.video_transcript import REASONS


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

KIND: Final = 'video_transcript'
"""The ``analysis_ledger`` kind of a video's transcript."""

_KEYS = ARRAY(BigInteger())


@dataclass(frozen=True)
class VideoRow:
    photo_key: int
    image_id: uuid.UUID
    path: str
    source_state: str
    container: str | None
    audio_codec: str | None
    trashed: bool
    locked: bool


@dataclass(frozen=True)
class LedgerRow:
    state: str
    reason: str | None
    updated_at: dt.datetime


@dataclass(frozen=True)
class SpeechRow:
    caption_key: int
    external_ref: str
    cue_count: int
    language: str | None


@dataclass(frozen=True)
class Waiting:
    """A video whose sound is with OpenTranscribe."""

    photo_key: int
    image_id: uuid.UUID
    external_ref: str
    updated_at: dt.datetime


@dataclass(frozen=True)
class DetailRow:
    """What a video's page needs to say where its transcript stands, in one read."""

    ledger_state: str | None
    ledger_reason: str | None
    speech_row: bool
    analysed: bool


_VIDEO = text(
    """SELECT ph.photo_key, ph.image_id, v.path, v.source_state, v.container, v.audio_codec,
  s.trashed_at IS NOT NULL AS trashed, s.locked
FROM photos ph
JOIN photo_state s ON s.photo_key = ph.photo_key
JOIN library_videos v ON v.photo_key = ph.photo_key
WHERE ph.project_id = :project AND ph.image_id = :image_id"""
)


async def video_row(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID
) -> VideoRow | None:
    """The video, trashed and locked ones included (the job decides what each means), or ``None``."""
    row = (await session.execute(_VIDEO, {'project': project_id, 'image_id': image_id})).first()
    return None if row is None else VideoRow(**row._mapping)


_LEDGER = text(
    """SELECT state, reason, updated_at FROM analysis_ledger WHERE photo_key = :photo AND kind = :kind"""
)


async def ledger_row(session: AsyncSession, photo_key: int) -> LedgerRow | None:
    row = (await session.execute(_LEDGER, {'photo': photo_key, 'kind': KIND})).first()
    return None if row is None else LedgerRow(**row._mapping)


# upsert kept as written: updated_at moves on every write, which the unchanged-row guard would skip
_SET_LEDGER = text(
    """INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state, reason, updated_at)
VALUES (:photo, :project, :kind, :analyser, :state, :reason, now())
ON CONFLICT (photo_key, kind) DO UPDATE SET
  analyser_id = EXCLUDED.analyser_id, state = EXCLUDED.state, reason = EXCLUDED.reason, updated_at = now()"""
)


async def set_ledger(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_key: int,
    analyser_id: int,
    state: str,
    reason: str | None,
) -> None:
    """Set the transcript row of a video; ``updated_at`` moves with every write, because the sweep reads it as
    "since when the file has been waiting" and "when the transcript was last read".

    Raises:
        ValueError: ``reason`` is not one of the closed :data:`~src.domain.video_transcript.REASONS`.
    """
    if reason is not None and reason not in REASONS:
        raise ValueError(f'not a transcript ledger reason: {reason!r}')
    await session.execute(
        _SET_LEDGER,
        {
            'photo': photo_key,
            'project': project_id,
            'kind': KIND,
            'analyser': analyser_id,
            'state': state,
            'reason': reason,
        },
    )


_SPEECH = text(
    """SELECT caption_key, external_ref, cue_count, language FROM video_captions
WHERE photo_key = :photo AND source = 'speech' AND external_ref IS NOT NULL
ORDER BY caption_key LIMIT 1"""
)


async def speech_row(session: AsyncSession, photo_key: int) -> SpeechRow | None:
    row = (await session.execute(_SPEECH, {'photo': photo_key})).first()
    return None if row is None else SpeechRow(**row._mapping)


_DETAIL = text(
    """SELECT l.state AS ledger_state, l.reason AS ledger_reason,
  EXISTS (SELECT 1 FROM video_captions c WHERE c.photo_key = :photo AND c.source = 'speech'
          AND c.external_ref IS NOT NULL) AS speech_row,
  EXISTS (SELECT 1 FROM library_videos v WHERE v.photo_key = :photo AND v.analysed_at IS NOT NULL) AS analysed
FROM (SELECT CAST(:photo AS bigint) AS photo_key) k
LEFT JOIN analysis_ledger l ON l.photo_key = k.photo_key AND l.kind = :kind"""
)


async def detail_row(session: AsyncSession, photo_key: int) -> DetailRow:
    row = (await session.execute(_DETAIL, {'photo': photo_key, 'kind': KIND})).one()
    return DetailRow(**row._mapping)


_SPEAKERS = text(
    """SELECT t.speaker FROM video_captions c
JOIN video_caption_text t ON t.caption_key = c.caption_key
WHERE c.photo_key = :photo AND c.source = 'speech' AND t.speaker IS NOT NULL
GROUP BY t.speaker ORDER BY min(t.seq), t.speaker LIMIT :n"""
)


async def speakers(session: AsyncSession, photo_key: int, limit: int) -> list[str]:
    """The speaker names of a video's transcript in order of first speech, at most ``limit``."""
    rows = await session.execute(_SPEAKERS, {'photo': photo_key, 'n': limit})
    return [r.speaker for r in rows]


# The sound sent and not yet answered: the open rows of the kind, oldest write first; the photo and the file id by key.
WAITING_SQL: Final = """SELECT l.photo_key, ph.image_id, c.external_ref, l.updated_at
FROM analysis_ledger l
JOIN photos ph ON ph.photo_key = l.photo_key
JOIN video_captions c ON c.photo_key = l.photo_key AND c.source = 'speech' AND c.external_ref IS NOT NULL
WHERE l.project_id = :project AND l.kind = 'video_transcript' AND l.state = 'pending'
  AND l.reason = 'submitted'
ORDER BY l.updated_at, l.photo_key LIMIT :n"""


async def waiting(session: AsyncSession, project_id: uuid.UUID, n: int) -> list[Waiting]:
    rows = await session.execute(text(WAITING_SQL), {'project': project_id, 'n': n})
    return [Waiting(**r._mapping) for r in rows]


# The analysed videos with no transcript row yet, newest first, among the project's ``2 * :n`` newest videos: the
# subquery reads that window of ``ix_library_videos_recent`` (an index-only scan: the key alone, so the planner
# cannot prefer the primary key's walk over every project's videos) whatever the library holds, so the cost of a
# sweep does not grow with the videos already sent; the rows of the window are then read by primary key. Not in
# the trash and not in a locked folder (a locked video is never sent). The follow-up job of an analysed video
# writes its ledger row as its first act, so a video this list finds is one whose analysis ended while the
# library's switch was off or whose job was lost.
TO_SEND_SQL: Final = """SELECT w.video_key, ph.image_id
FROM (SELECT k.video_key FROM library_videos k WHERE k.project_id = :project
      ORDER BY k.video_key DESC LIMIT :n * 2) w
JOIN library_videos v ON v.video_key = w.video_key
JOIN photos ph ON ph.photo_key = v.photo_key
JOIN photo_state s ON s.photo_key = v.photo_key
WHERE v.analysed_at IS NOT NULL AND s.trashed_at IS NULL AND NOT s.locked
  AND NOT EXISTS (SELECT 1 FROM analysis_ledger l
                  WHERE l.photo_key = v.photo_key AND l.kind = 'video_transcript')
ORDER BY w.video_key DESC LIMIT :n"""

# The same videos further down the library: the window of ``:n`` videos of ``ix_library_videos_recent`` below
# ``:before``, every one of them with whether it is still to be sent, so the caller moves ``:before`` past a window
# with nothing to send. One call reads ``:n`` videos whatever the library holds.
UNSENT_BELOW_SQL: Final = """SELECT w.video_key, ph.image_id,
  v.analysed_at IS NOT NULL AND s.trashed_at IS NULL AND NOT s.locked AND l.photo_key IS NULL AS unsent
FROM (SELECT k.video_key FROM library_videos k WHERE k.project_id = :project AND k.video_key < :before
      ORDER BY k.video_key DESC LIMIT :n) w
JOIN library_videos v ON v.video_key = w.video_key
JOIN photos ph ON ph.photo_key = v.photo_key
JOIN photo_state s ON s.photo_key = v.photo_key
LEFT JOIN analysis_ledger l ON l.photo_key = v.photo_key AND l.kind = 'video_transcript'
ORDER BY w.video_key DESC"""

_ABOVE_EVERY_KEY: Final = 2**63 - 1


# The analysed videos whose transcript row waits for the connection, or whose upload was interrupted before
# ``:stale``: the open rows of the project (``ix_analysis_ledger_open``), each video, photo and state by key; the
# rows are in the index's order, so the page stops at ``:n`` rows. Not in the trash and not in a locked folder.
TO_RETRY_SQL: Final = """SELECT v.video_key, ph.image_id
FROM analysis_ledger l
JOIN library_videos v ON v.photo_key = l.photo_key
JOIN photos ph ON ph.photo_key = l.photo_key
JOIN photo_state s ON s.photo_key = l.photo_key
WHERE l.project_id = :project AND l.kind = 'video_transcript' AND l.state = 'pending'
  AND (l.reason = 'not_connected' OR (l.reason = 'uploading' AND l.updated_at < :stale))
  AND v.analysed_at IS NOT NULL AND s.trashed_at IS NULL AND NOT s.locked
ORDER BY l.photo_key LIMIT :n"""


# The videos OpenTranscribe had no free place for: the walk of the rows that wait for the connection, backwards, so a
# new video does not wait behind the older ones.
HELD_SQL: Final = """SELECT v.video_key, ph.image_id
FROM analysis_ledger l
JOIN library_videos v ON v.photo_key = l.photo_key
JOIN photos ph ON ph.photo_key = l.photo_key
JOIN photo_state s ON s.photo_key = l.photo_key
WHERE l.project_id = :project AND l.kind = 'video_transcript' AND l.state = 'pending'
  AND l.reason = 'ot_busy' AND s.trashed_at IS NULL AND NOT s.locked
ORDER BY l.photo_key DESC LIMIT :n"""


async def held(session: AsyncSession, project_id: uuid.UUID, n: int) -> list[tuple[int, uuid.UUID]]:
    """``(video_key, image_id)`` of up to ``n`` videos that wait for a free place in OpenTranscribe, newest first."""
    rows = await session.execute(text(HELD_SQL), {'project': project_id, 'n': n})
    return [(r.video_key, r.image_id) for r in rows]


async def to_send(
    session: AsyncSession, project_id: uuid.UUID, stale: dt.datetime, n: int
) -> list[tuple[int, uuid.UUID]]:
    """``(video_key, image_id)`` of up to ``n`` videos to send: the newest ones with no transcript row, then the
    rows that wait for the connection or whose upload stopped."""
    fresh = await session.execute(text(TO_SEND_SQL), {'project': project_id, 'n': n})
    found = [(r.video_key, r.image_id) for r in fresh]
    if len(found) < n:
        retry = await session.execute(
            text(TO_RETRY_SQL), {'project': project_id, 'stale': stale, 'n': n - len(found)}
        )
        found.extend((r.video_key, r.image_id) for r in retry)
    return found


async def unsent_below(
    session: AsyncSession, project_id: uuid.UUID, before: int, n: int
) -> tuple[list[tuple[int, uuid.UUID]], int]:
    """``(video_key, image_id)`` of the videos still to send among the next ``n`` below ``before`` (``0``: from the
    newest), and the ``before`` of the next call: ``0`` once the oldest video was read."""
    rows = (
        await session.execute(
            text(UNSENT_BELOW_SQL),
            {'project': project_id, 'before': before or _ABOVE_EVERY_KEY, 'n': n},
        )
    ).all()
    found = [(r.video_key, r.image_id) for r in rows if r.unsent]
    return found, rows[-1].video_key if len(rows) == n else 0


# Transcripts read more than a week ago, by ``caption_key`` after the last page; one that OpenTranscribe no longer
# holds (``ot_deleted``) keeps its local copy and is not read again.
TO_REFRESH_SQL: Final = """SELECT c.caption_key, ph.image_id
FROM video_captions c
JOIN analysis_ledger l ON l.photo_key = c.photo_key AND l.kind = 'video_transcript'
JOIN photos ph ON ph.photo_key = c.photo_key
WHERE c.project_id = :project AND c.source = 'speech' AND c.external_ref IS NOT NULL
  AND c.caption_key > :after AND l.state = 'done' AND l.reason IS NULL AND l.updated_at < :before
ORDER BY c.caption_key LIMIT :n"""


async def to_refresh(
    session: AsyncSession, project_id: uuid.UUID, after: int, before: dt.datetime, n: int
) -> list[tuple[int, uuid.UUID]]:
    """``(caption_key, image_id)`` of up to ``n`` transcripts to read again."""
    rows = await session.execute(
        text(TO_REFRESH_SQL), {'project': project_id, 'after': after, 'before': before, 'n': n}
    )
    return [(r.caption_key, r.image_id) for r in rows]


_SPEECH_REFS = text(
    """SELECT external_ref FROM video_captions
WHERE project_id = :project AND photo_key = ANY(:keys) AND source = 'speech' AND external_ref IS NOT NULL"""
).bindparams(bindparam('keys', type_=_KEYS))


async def speech_refs(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[str]:
    """The OpenTranscribe file ids of the ``speech`` rows of these photos, read before the rows go."""
    if not photo_keys:
        return []
    rows = await session.execute(_SPEECH_REFS, {'project': project_id, 'keys': list(photo_keys)})
    return [r.external_ref for r in rows]


PENDING_ROWS_SQL: Final = """SELECT id, project_id, state, counts, pending_files
FROM erasure_jobs
WHERE project_id = :project
  AND EXISTS (SELECT 1 FROM unnest(pending_files) AS e WHERE e LIKE 'transcript:%')
ORDER BY created_at, id LIMIT :n"""


async def pending_rows(session: AsyncSession, project_id: uuid.UUID, n: int) -> list[JobRow]:
    """The ``erasure_jobs`` rows of the project that still hold OpenTranscribe files to delete."""
    rows = await session.execute(text(PENDING_ROWS_SQL), {'project': project_id, 'n': n})
    return [
        JobRow(r.id, r.project_id, r.state, dict(r.counts or {}), tuple(r.pending_files or ()))
        for r in rows
    ]
