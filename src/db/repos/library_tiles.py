"""The one statement of the library grids' tiles: a page of photo keys to the rows a ``PhotoTile`` is built from.

``photo_state`` by its primary key, joined to ``photos`` (the wire id), ``photo_derivatives`` (aspect,
ThumbHash), ``photo_places`` (the locality of the alt text) and one lateral aggregate over the photo's files
(``photo_files`` primary key, led by ``photo_key``). The builder is :mod:`src.services.library.tiles`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

TILES_SQL = (
    'SELECT s.photo_key, p.image_id, p.content_sha256, p.imohash, s.taken_local, s.favourite, s.pick, s.hidden, s.archived, '
    's.trashed_at IS NOT NULL AS trashed, s.lat IS NOT NULL AS located, '
    'COALESCE(d.aspect, p.width::real / p.height) AS aspect, d.thumbhash, pl.locality, '
    'COALESCE(f.edited, false) AS edited, COALESCE(f.live, false) AS live, '
    'COALESCE(f.raw, false) AS raw, st.member_count AS stack_size, pc.projection, '
    's.media_kind, lv.duration_s, lv.analysed_at IS NOT NULL AS analysed, '
    'COALESCE(lv.analysed_to_s, 0) > 0 AS analysis_started, al.state AS analysis_state, '
    'lv.poster_t_s IS NOT NULL AS has_poster, '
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
_TILES = text(TILES_SQL)


async def tile_rows(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, Any]:
    """The tile row of each of ``photo_keys`` the project holds, by photo key, in one statement."""
    rows = await session.execute(_TILES, {'keys': sorted(set(photo_keys)), 'project': project})
    return {r['photo_key']: r for r in rows.mappings()}
