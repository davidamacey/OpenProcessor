"""Read the served facts of one images-index document: name, capture time, position, near-dup
group and the URLs of its pixels. Shared by the gallery card and the single-image view."""

from __future__ import annotations

import posixpath
from typing import Any

from src.clients.curation_opensearch.capture_fields import block_within_policy
from src.domain.location_policy import COARSE_DECIMALS
from src.schemas.curation.images import ImageLocation, ImageNearDup


#: The images-index fields both views read.
IMAGE_SOURCE_FIELDS: tuple[str, ...] = (
    'image_id',
    'image_path',
    'source_identifier',
    'width',
    'height',
    'source',
    'indexed_at',
    'capture',
    'dataset_split',
    'near_dup_group_id',
    'near_dup_leak_group_id',
    'near_dup_is_representative',
    'near_dup_group_size',
)


def file_name(src: dict[str, Any]) -> str:
    """The name to show: the uploader's own file name (``source_identifier``) when the bytes were
    uploaded and stored under a content hash, else the stored path's name."""
    original = str(src.get('source_identifier') or '')
    stored = str(src.get('image_path') or '')
    return posixpath.basename((original or stored).replace('\\', '/'))


def served_capture(src: dict[str, Any], policy: str) -> dict[str, Any]:
    """The stored ``capture`` block as the project's location policy lets it be served."""
    block = src.get('capture')
    return block_within_policy(block, policy) if isinstance(block, dict) else {}


def taken_at(capture: dict[str, Any]) -> str | None:
    value = capture.get('taken_utc') or capture.get('taken_local')
    return None if value is None else str(value)


def near_dup_of(src: dict[str, Any]) -> ImageNearDup | None:
    """The image's dedup group, else its leak group; ``None`` when it is in neither."""
    if group := src.get('near_dup_group_id'):
        return ImageNearDup(
            group_id=str(group),
            purpose='dedup',
            size=src.get('near_dup_group_size'),
            is_representative=src.get('near_dup_is_representative'),
        )
    if leak := src.get('near_dup_leak_group_id'):
        return ImageNearDup(group_id=str(leak), purpose='leak')
    return None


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
