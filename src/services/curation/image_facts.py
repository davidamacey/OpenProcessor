"""The served facts of a photo row: the name to show, the position under the location policy and
the URLs of its pixels. Shared by the gallery card, the single-image view and the map."""

from __future__ import annotations

import posixpath
from typing import TYPE_CHECKING

from src.domain.location_policy import COARSE_DECIMALS
from src.schemas.curation.images import ImageLocation, ImageNearDup


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.db.repos.near_dup import PhotoGroup


def stored_file_name(source_identifier: str | None, storage_key: str) -> str:
    """The name to show for a photo row: the uploader's own file name when there is one, else the
    last part of its storage key."""
    return posixpath.basename((source_identifier or storage_key).replace('\\', '/'))


def served_location(
    lat: float | None, lon: float | None, precision: str | None, policy: str
) -> ImageLocation | None:
    """The stored position as the project's location policy lets it be served: nothing under
    ``drop``, rounded to 0.01 degree (and marked ``coarse``) under ``store_coarse``."""
    if lat is None or lon is None or policy == 'drop':
        return None
    if policy == 'store_coarse':
        lat, lon, precision = round(lat, COARSE_DECIMALS), round(lon, COARSE_DECIMALS), 'coarse'
        if lat == 0 and lon == 0:
            return None
    return ImageLocation(latitude=lat, longitude=lon, precision=precision)


def thumbnail_url(prefix: str, image_id: str) -> str:
    return f'{prefix}/images/{image_id}/thumbnail'


def file_url(prefix: str, image_id: str) -> str:
    return f'{prefix}/images/{image_id}/file'


def near_dup_of(groups: Mapping[str, PhotoGroup] | None) -> ImageNearDup | None:
    """The card's near-duplicate block: the dedup group when the photo is in one, else the leak
    group; ``None`` for a photo in neither. A leak group serves no size or role."""
    if not groups:
        return None
    if (dedup := groups.get('dedup')) is not None:
        return ImageNearDup(
            group_id=str(dedup.lineage_id),
            purpose='dedup',
            size=dedup.group_size,
            is_representative=dedup.is_representative,
        )
    if (leak := groups.get('leak')) is not None:
        return ImageNearDup(group_id=str(leak.lineage_id), purpose='leak')
    return None
