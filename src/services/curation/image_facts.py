"""The served facts of a photo row: the name to show, the position under the location policy and
the URLs of its pixels. Shared by the gallery card, the single-image view and the map."""

from __future__ import annotations

import posixpath

from src.domain.location_policy import COARSE_DECIMALS
from src.schemas.curation.images import ImageLocation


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
