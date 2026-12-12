"""The reads of the moment search: where in a video the words, the meaning or a caption match (chapter 14).

Every function takes a session inside ``project_tx``. Three arms find evidence, each as the video and the second:

* the picture: frames of the ``video_frame`` vector space (searched by :mod:`src.services.vector_index.search`,
  which this module only feeds a filter and reads the frames of);
* the words read in the picture: ``text_lines`` of a sampled frame, through ``ix_text_lines_video_words`` and the
  definer key reader ``op_video_frames_matching`` (``@@`` is not leakproof under row-level security);
* the captions: ``video_caption_text`` through ``ix_video_caption_text_words`` and ``op_video_cues_matching``.

The library-wide arms keep only the videos the library filter keeps (:func:`keeps`: one primary-key probe of
``photo_state`` per candidate video, the filter's own conjuncts, so a hidden, trashed or locked video never
surfaces). The per-video reads (:func:`frames_with_words`, :func:`cues_with_words`) start from the video's key and
need no definer function: a video's frames are read by ``uq_video_frames_time`` and its cues by
``uq_video_captions_track``. The words go through ``websearch_to_tsquery('op_simple', ...)``, the configuration the
indexes are made with (PostgreSQL 18, "Controlling Text Search").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger

from src.db.search_config import SEARCH_CONFIG
from src.domain.video_analysis import SAMPLE_EVERY_S


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_QUERY = f"websearch_to_tsquery('{SEARCH_CONFIG}', CAST(:moment_words AS text))"


def step_of(photo_key_column: str) -> str:
    """The sample step of the video whose key is in ``photo_key_column``: its own ``sample_every_s`` (``NULL``
    reads as the default, a video analysed before the step was recorded). One probe of ``uq_library_videos_photo``
    per row the statement returns, which every statement bounds."""
    column = photo_key_column
    return (
        '(SELECT COALESCE(v.sample_every_s, '
        f'{SAMPLE_EVERY_S!r}) FROM library_videos v WHERE v.photo_key = {column})'  # nosec B608  constant fragments
    )


@dataclass(frozen=True)
class FrameAt:
    """One sampled frame of a video: its key, the video's ``photo_key``, its second and the video's sample step."""

    video_frame_key: int
    photo_key: int
    t_s: float
    step_s: float


@dataclass(frozen=True)
class CueAt:
    """One caption cue of a video: its span and how well the words fit it (``ts_rank_cd``, bigger is better)."""

    photo_key: int
    start_s: float
    end_s: float
    rank: float
    step_s: float
    """The sample step of the video: a cue with no length is shown for one."""


def keeps(photo_key_column: str, where: Sequence[str]) -> str:
    """The test that the photo key in ``photo_key_column`` is one the filter conjuncts ``where`` (over
    ``photo_state s``) keep: an ``EXISTS`` probe of the primary key, correlated to the outer column, so the
    planner starts from the few candidate videos and never reads the library's ``photo_state``.

    Nothing outside this statement may use alias ``s``: the filter's conjuncts and the probe own it."""
    conjuncts = ' AND '.join(['s.photo_key = ' + photo_key_column, *where])
    return f'EXISTS (SELECT 1 FROM photo_state s WHERE {conjuncts})'  # nosec B608  constant fragments; values are bound


_FRAMES_OF = text(
    f'SELECT video_frame_key, photo_key, t_s, {step_of("video_frames.photo_key")} FROM video_frames '  # nosec B608  constant fragment
    'WHERE project_id = :project AND video_frame_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def frames_by_key(
    session: AsyncSession, project_id: uuid.UUID, frame_keys: Sequence[int]
) -> dict[int, FrameAt]:
    """The video and the second of each frame key, by the primary key (one statement for the set)."""
    if not frame_keys:
        return {}
    rows = await session.execute(
        _FRAMES_OF, {'project': project_id, 'keys': sorted(set(frame_keys))}
    )
    return {int(r[0]): FrameAt(int(r[0]), int(r[1]), float(r[2]), float(r[3])) for r in rows}


def frames_matching_sql(where: Sequence[str]) -> str:
    """The frames whose read text matches ``:moment_words`` among the videos ``where`` keeps, at most
    ``:moment_cap`` of the index's answer (one text, so the plan test reads the statement the search runs)."""
    return (
        f'SELECT f.video_frame_key, f.photo_key, f.t_s, {step_of("f.photo_key")} '  # nosec B608  constant fragments; values are bound
        f'FROM public.op_video_frames_matching({_QUERY}, :moment_cap) AS m(video_frame_key) '
        'JOIN video_frames f ON f.video_frame_key = m.video_frame_key '
        f'WHERE f.project_id = :moment_project AND {keeps("f.photo_key", where)} '
        'ORDER BY f.photo_key DESC, f.t_s'
    )


async def frames_matching(
    session: AsyncSession,
    project_id: uuid.UUID,
    words: str,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    cap: int,
) -> list[FrameAt]:
    """The frames of the videos the filter keeps whose read text matches ``words``."""
    rows = await session.execute(
        text(frames_matching_sql(where)),
        {**params, 'moment_words': words, 'moment_cap': cap, 'moment_project': project_id},
    )
    return [FrameAt(int(r[0]), int(r[1]), float(r[2]), float(r[3])) for r in rows]


def cues_matching_sql(where: Sequence[str]) -> str:
    """The caption cues that match ``:moment_words`` in the videos ``where`` keeps, best first, at most
    ``:moment_cap`` of the index's answer."""
    return (
        'SELECT cap.photo_key, c.start_s, c.end_s, '  # nosec B608  constant fragments; values are bound
        f'ts_rank_cd(c.text_fold, {_QUERY}) AS rank, {step_of("cap.photo_key")} AS step_s '
        f'FROM public.op_video_cues_matching({_QUERY}, :moment_cap) AS m(caption_key, seq) '
        'JOIN video_caption_text c ON c.caption_key = m.caption_key AND c.seq = m.seq '
        'JOIN video_captions cap ON cap.caption_key = c.caption_key '
        f'WHERE cap.project_id = :moment_project AND {keeps("cap.photo_key", where)} '
        'ORDER BY rank DESC, cap.photo_key DESC, c.start_s'
    )


async def cues_matching(
    session: AsyncSession,
    project_id: uuid.UUID,
    words: str,
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    cap: int,
) -> list[CueAt]:
    """The caption cues of the videos the filter keeps that match ``words``, best first."""
    rows = await session.execute(
        text(cues_matching_sql(where)),
        {**params, 'moment_words': words, 'moment_cap': cap, 'moment_project': project_id},
    )
    return [CueAt(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in rows]


FRAMES_WITH_WORDS = text(
    f'SELECT DISTINCT f.video_frame_key, f.photo_key, f.t_s, {step_of("f.photo_key")} AS step_s FROM video_frames f '  # nosec B608  constant fragments
    'JOIN text_lines l ON l.video_frame_key = f.video_frame_key '
    'WHERE f.project_id = :moment_project AND f.photo_key = :moment_video '
    f"AND to_tsvector('{SEARCH_CONFIG}', l.text) @@ {_QUERY} "
    'ORDER BY f.t_s LIMIT :moment_cap'
)
"""The frames of one video whose read text matches ``:moment_words``, in time order: its frames by
``uq_video_frames_time``, their lines by ``ix_text_lines_video_frame_key``."""


async def frames_with_words(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int, words: str, *, cap: int
) -> list[FrameAt]:
    """The frames of the video ``photo_key`` whose read text matches ``words``, in time order."""
    rows = await session.execute(
        FRAMES_WITH_WORDS,
        {
            'moment_project': project_id,
            'moment_video': photo_key,
            'moment_words': words,
            'moment_cap': cap,
        },
    )
    return [FrameAt(int(r[0]), int(r[1]), float(r[2]), float(r[3])) for r in rows]


CUES_WITH_WORDS = text(
    'SELECT cap.photo_key, c.start_s, c.end_s, '  # nosec B608  constant fragments
    f'ts_rank_cd(c.text_fold, {_QUERY}) AS rank, {step_of("cap.photo_key")} AS step_s '
    'FROM video_captions cap JOIN video_caption_text c ON c.caption_key = cap.caption_key '
    'WHERE cap.project_id = :moment_project AND cap.photo_key = :moment_video '
    f'AND c.text_fold @@ {_QUERY} ORDER BY c.start_s LIMIT :moment_cap'
)
"""The cues of one video's caption tracks that match ``:moment_words``, in time order: the tracks by
``uq_video_captions_track``, the cues by their primary key."""


async def cues_with_words(
    session: AsyncSession, project_id: uuid.UUID, photo_key: int, words: str, *, cap: int
) -> list[CueAt]:
    """The caption cues of the video ``photo_key`` that match ``words``, in time order."""
    rows = await session.execute(
        CUES_WITH_WORDS,
        {
            'moment_project': project_id,
            'moment_video': photo_key,
            'moment_words': words,
            'moment_cap': cap,
        },
    )
    return [CueAt(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in rows]
