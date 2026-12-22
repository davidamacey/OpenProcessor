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

from src.config.project_context import project_api_base
from src.db.repos.library_tiles import tile_rows
from src.domain.derived_keys import cache_key
from src.domain.location_policy import serves_places, serves_towns
from src.domain.photo_alt import photo_alt
from src.domain.video_analysis import analysis_state
from src.domain.video_words import ANALYSIS_TILE_WORDS, NO_PREVIEW_TILE_WORDS, format_duration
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
    """Why a video tile has no poster, in served words; ``None`` for a photo and for a video with its poster."""
    if row['media_kind'] != 'video':
        return None
    state = analysis_state(
        on=analysing_on,
        analysed=row['analysed'],
        started=row['analysis_started'],
        ledger_state=row['analysis_state'],
    )
    if state == 'done':
        return None if row['has_poster'] else NO_PREVIEW_TILE_WORDS
    return ANALYSIS_TILE_WORDS[state]


def _tile(
    row: RowMapping,
    prefix: str,
    *,
    serves_positions: bool,
    names_towns: bool,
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
        alt=photo_alt(taken, row['locality'] if names_towns else None),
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
    (not ``drop``) and the alt text names the town only where it serves towns (``store``)."""
    project = scope.project_id
    if not photo_keys or project is None:
        return []
    by_key = await tile_rows(session, project, photo_keys)
    prefix = project_api_base()
    serves = serves_places(scope.location_policy)
    towns = serves_towns(scope.location_policy)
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
                names_towns=towns,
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


__all__ = ['keyed_tiles_for', 'tiles_for']
