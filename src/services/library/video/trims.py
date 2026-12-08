"""``PUT`` and ``DELETE {L}/videos/{image_id}/trim``: the part of a video a person keeps (chapter 14, D10).

A trim is a ``video_trim`` claim, so the original is never changed and the claim log keeps every earlier span.
``photo_state.trim`` holds the newest live one (:mod:`src.domain.fold_photo`) with the trim's revision, the number a
later edit must name (``VideoTrimEdit.expected_revision``; ``0`` while the video has no trim). A set is one library
operation (``video_trim``) that undo takes back; taking the trim off withdraws every live ``video_trim`` claim in one
transaction and so leaves no span at all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.core.exceptions import RequestRejectedError
from src.db.repos import claims as claims_repo, library_video_reads as reads, photo_locks
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_builders_library_advanced import video_trim_set
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import split_claims
from src.domain.fold_photo import trim_revision
from src.domain.library_operations import VIDEO_TRIM
from src.domain.video_words import TRIM_BUSY_WORDS, TRIM_RANGE_WORDS, trim_words
from src.schemas.curation.library_video_analysis import VideoTrim
from src.services.record.apply import GalleryScope, apply_gallery
from src.services.record.human import GallerySubjects, RevisionConflictError, run_gallery_one
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft
    from src.schemas.curation.library_video_analysis import VideoTrimEdit
    from src.services.record.human import GalleryBuilder, GalleryBuilderFor, GallerySeen

MIN_TRIM_S: Final = 1.0
"""The shortest part a person may keep."""
_DURATION_SLACK_S: Final = 0.01
"""A trim's end may exceed the stored duration by the rounding of the stored real."""


def range_refused(start_s: float, end_s: float, duration_s: float | None) -> bool:
    """Whether the span is not one a video of ``duration_s`` seconds can keep: it starts before 0, ends after the
    video, is shorter than :data:`MIN_TRIM_S`, or the video has no known duration (fail closed)."""
    if duration_s is None or duration_s <= 0:
        return True
    return start_s < 0 or end_s > duration_s + _DURATION_SLACK_S or end_s - start_s < MIN_TRIM_S


def trim_wire(stored: Mapping[str, Any] | None) -> VideoTrim | None:
    """The folded ``photo_state.trim`` as served, with its sentence; ``None`` for a video with no trim."""
    if stored is None:
        return None
    start_s, end_s = float(stored['start_s']), float(stored['end_s'])
    return VideoTrim(
        start_s=start_s,
        end_s=end_s,
        revision=int(stored['revision']),
        words=trim_words(start_s, end_s),
    )


def _set_builder(photo_key: int, body: VideoTrimEdit) -> GalleryBuilderFor:
    """The claim of a set, checked against the trim's revision under the photo's lock."""

    async def build_for(session: AsyncSession, op_id: str) -> GalleryBuilder:
        await photo_locks.lock_photos(session, [photo_key])
        seen_claims = (await claims_repo.load_photo_claims(session, [photo_key])).get(photo_key, [])
        actual = trim_revision(seen_claims)

        def build(_seen: GallerySeen) -> list[ClaimDraft]:
            if actual != body.expected_revision:
                raise RevisionConflictError('trim', photo_key, body.expected_revision, actual)
            return [video_trim_set(photo_key, start_s=body.start_s, end_s=body.end_s, op_id=op_id)]

        return build

    return build_for


async def _video(project: uuid.UUID, image_id: uuid.UUID) -> Mapping[str, Any] | None:
    async with async_session_factory()() as session, project_tx(session, project):
        return await reads.video_by_image_id(session, project, image_id)


async def set_trim(project: uuid.UUID, image_id: uuid.UUID, body: VideoTrimEdit) -> bool:
    """Keep ``body``'s span of the video. ``False`` for a video this library does not show (trashed, locked,
    unknown).

    Raises:
        RequestRejectedError: 422 ``video_trim_range`` for a span outside the video or under a second; 409
            ``revision_conflict`` (with ``current_revision``) when the trim changed since the person saw it.
    """
    video = await _video(project, image_id)
    if video is None:
        return False
    if range_refused(body.start_s, body.end_s, video['duration_s']):
        raise RequestRejectedError(422, {'error': 'video_trim_range', 'message': TRIM_RANGE_WORDS})
    try:
        done = await run_gallery_one(
            project,
            kind=VIDEO_TRIM,
            params={'n_photos': 1},
            subjects=GallerySubjects(photo_keys=(video['photo_key'],)),
            build_for=_set_builder(video['photo_key'], body),
        )
    except RevisionConflictError as exc:
        raise rejection(
            409, 'revision_conflict', TRIM_BUSY_WORDS, current_revision=exc.actual
        ) from exc
    return done.status != 'missing'


async def clear_trim(project: uuid.UUID, image_id: uuid.UUID) -> bool:
    """Take the trim off: every live ``video_trim`` claim of the video is withdrawn and the photo refolded, so the
    video plays whole again. A video with no trim is left as it is. ``False`` for a video this library does not
    show."""
    video = await _video(project, image_id)
    if video is None:
        return False
    key = video['photo_key']
    async with async_session_factory()() as session, project_tx(session, project):
        await photo_locks.lock_photos(session, [key])
        claims = (await claims_repo.load_photo_claims(session, [key])).get(key, [])
        live = [c.claim_id for c in split_claims(claims).live if c.kind is ClaimKind.VIDEO_TRIM]
        if live:
            await apply_gallery(
                session,
                project,
                claims=[withdraw_claim(claim_id, op_id=None) for claim_id in live],
                scope=GalleryScope(photos=(key,)),
            )
    return True
