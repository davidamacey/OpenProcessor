"""The one tile builder of every library grid: a page of photo keys to ``PhotoTile`` rows.

One statement per page: ``photo_state`` by its primary key, joined to ``photos`` (the wire id),
``photo_derivatives`` (aspect, ThumbHash), ``photo_places`` (the locality of the alt text) and one
lateral aggregate over the photo's files (``photo_files`` primary key, led by ``photo_key``). Every
grid route (timeline, trash, album, smart album, search, place, person) builds its rows here; a
``TrashTile`` or ``SearchTile`` adds its own fields to the answer.

While the in-app display action of faces or plates is ``blur`` or ``hide`` the page also carries the boxes to
cover and no motion clip (:mod:`src.services.privacy.redact_boxes`: one batched read per kind, after one read
of the privacy row).
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.config.project_context import project_api_base
from src.domain.derived_keys import cache_key
from src.domain.photo_alt import photo_alt
from src.domain.video_analysis import analysis_state
from src.domain.video_words import ANALYSIS_TILE_WORDS, format_duration
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_organise import PhotoTile
from src.services.curation.image_facts import thumbnail_url
from src.services.library.video.engine_state import analysis_running
from src.services.privacy.redact_boxes import PhotoRedaction, redact_for_photos, surface_styles


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.engine import RowMapping
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope

TILES_SQL = (
    'SELECT s.photo_key, p.image_id, p.content_sha256, p.imohash, s.taken_local, s.favourite, s.pick, s.hidden, s.archived, '
    's.trashed_at IS NOT NULL AS trashed, s.lat IS NOT NULL AS located, '
    'COALESCE(d.aspect, p.width::real / p.height) AS aspect, d.thumbhash, pl.locality, '
    'COALESCE(f.edited, false) AS edited, COALESCE(f.live, false) AS live, '
    'COALESCE(f.raw, false) AS raw, st.member_count AS stack_size, pc.projection, '
    's.media_kind, lv.duration_s, lv.analysed_at IS NOT NULL AS analysed, '
    'COALESCE(lv.analysed_to_s, 0) > 0 AS analysis_started, al.state AS analysis_state, '
    'vp.playable_key IS NOT NULL AS preview_ready '
    'FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key '
    'LEFT JOIN photo_derivatives d ON d.photo_key = s.photo_key '
    'LEFT JOIN photo_capture pc ON pc.photo_key = s.photo_key '
    'LEFT JOIN library_videos lv ON lv.photo_key = s.photo_key '
    'LEFT JOIN video_playables vp ON vp.project_id = s.project_id AND vp.photo_key = s.photo_key '
    "AND vp.mode = 'preview' AND vp.state = 'ready' "
    "LEFT JOIN analysis_ledger al ON al.photo_key = s.photo_key AND al.kind = 'video_analysis' "
    'LEFT JOIN photo_places pl ON pl.photo_key = s.photo_key '
    'LEFT JOIN LATERAL (SELECT g.member_count FROM near_dup_runs r '
    'JOIN near_dup_members nm ON nm.run_id = r.id '
    'JOIN near_dup_groups g ON g.id = nm.group_id WHERE r.project_id = s.project_id '
    "AND r.level = 'image' AND r.status = 'current' AND nm.purpose = 'dedup' "
    'AND nm.member_id = s.photo_key) st ON true '
    "LEFT JOIN LATERAL (SELECT bool_or(pf.role = 'edited' OR pf.recipe IS NOT NULL) AS edited, "
    "bool_or(pf.role = 'motion') AS live, bool_or(pf.role = 'raw') AS raw "
    'FROM photo_files pf WHERE pf.photo_key = s.photo_key) f ON true '
    'WHERE s.photo_key = ANY(:keys) AND s.project_id = :project'
)


def _badges(row: RowMapping, *, serves_positions: bool) -> list[Any]:
    flags = (
        ('archived', row['archived']),
        ('hidden', row['hidden']),
        ('trashed', row['trashed']),
        ('location', row['located'] and serves_positions),
        ('edited', row['edited']),
        ('live', row['live']),
        ('raw', row['raw']),
        ('stack', row['stack_size'] is not None),
    )
    return [name for name, on in flags if on]


def _analysis_words(row: RowMapping, *, analysing_on: bool) -> str | None:
    """Why a video tile has no poster yet, in served words; ``None`` for a photo and for an analysed video."""
    if row['media_kind'] != 'video':
        return None
    state = analysis_state(
        on=analysing_on,
        analysed=row['analysed'],
        started=row['analysis_started'],
        ledger_state=row['analysis_state'],
    )
    return ANALYSIS_TILE_WORDS.get(state)


def _tile(
    row: RowMapping,
    prefix: str,
    *,
    serves_positions: bool,
    analysing_on: bool = True,
    redaction: PhotoRedaction | None = None,
) -> PhotoTile:
    image_id = to_wire(row['image_id'])
    taken = row['taken_local']
    thumbhash = row['thumbhash']
    duration = row['duration_s']
    covered = redaction is not None
    return PhotoTile(
        image_id=image_id,
        aspect=float(row['aspect']),
        thumbhash=None if thumbhash is None else base64.b64encode(thumbhash).decode(),
        thumbnail_url=thumbnail_url(
            prefix, image_id, cache_key(row['content_sha256'], row['imohash'])
        ),
        taken_local=None if taken is None else taken.isoformat(),
        favourite=row['favourite'],
        pick=row['pick'],
        badges=_badges(row, serves_positions=serves_positions),
        alt=photo_alt(taken, row['locality']),
        stack_size=row['stack_size'],
        motion_url=f'{prefix}/library/photos/{image_id}/files/motion'
        if row['live'] and not covered
        else None,
        panorama=row['projection'],
        media_kind=row['media_kind'],
        duration_s=duration,
        duration_words=None if duration is None else format_duration(duration),
        analysis_words=_analysis_words(row, analysing_on=analysing_on),
        preview_url=f'{prefix}/library/videos/{image_id}/preview' if row['preview_ready'] else None,
        redact=[] if redaction is None else list(redaction.boxes),
        redact_pending=redaction is not None and redaction.pending,
    )


async def keyed_tiles_for(
    session: AsyncSession, scope: FilterScope, photo_keys: Sequence[int]
) -> list[tuple[int, PhotoTile]]:
    """``(photo key, tile)`` of ``photo_keys`` in the input order (a key of another project or with no
    row is left out), read in one statement. ``scope`` carries the project and its
    ``location_policy``: the ``location`` badge is served only where the policy serves positions
    (not ``drop``)."""
    project = scope.project_id
    if not photo_keys or project is None:
        return []
    rows = await session.execute(
        text(TILES_SQL), {'keys': sorted(set(photo_keys)), 'project': project}
    )
    by_key = {r['photo_key']: r for r in rows.mappings()}
    prefix = project_api_base()
    serves = scope.location_policy != 'drop'
    # one read of the engines' state per call, and none for a page of photos
    on = (
        await analysis_running()
        if any(r['media_kind'] == 'video' for r in by_key.values())
        else True
    )
    styles = await surface_styles(session, project)
    redactions = await redact_for_photos(session, project, list(by_key), styles) if styles else {}
    return [
        (
            k,
            _tile(
                by_key[k],
                prefix,
                serves_positions=serves,
                analysing_on=on,
                redaction=redactions.get(k),
            ),
        )
        for k in photo_keys
        if k in by_key
    ]


async def tiles_for(
    session: AsyncSession, scope: FilterScope, photo_keys: Sequence[int]
) -> list[PhotoTile]:
    """The tiles of ``photo_keys`` in the input order: :func:`keyed_tiles_for` without the keys."""
    return [tile for _key, tile in await keyed_tiles_for(session, scope, photo_keys)]


__all__ = ['TILES_SQL', 'keyed_tiles_for', 'tiles_for']
