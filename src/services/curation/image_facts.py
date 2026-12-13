"""The served facts of a photo row: the name to show, the position under the location policy and
the URLs of its pixels. Shared by the gallery card, the single-image view and the map.

This module builds **every** url of a photo's pictures (a photo, a face, a crop, a share picture, a
near-duplicate member), and each carries ``c=<key>``: the key is ``cache_key`` of the photo's
content (``src/domain/derived_keys.py``). A photo edited in place keeps its id, so a url built from
the id alone would let a browser show the old, immutable picture. ``tests/codegen/test_photo_url_builders.py``
fails on any other module that builds such a url. The key is read with the photo (one join of
``content_sha256`` and ``imohash``, never a query per tile): callers hand the builder what they read."""

from __future__ import annotations

import posixpath
import re
from typing import TYPE_CHECKING, Final

from src.domain.location_policy import COARSE_DECIMALS
from src.schemas.curation.images import ImageLocation, ImageNearDup


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping

    from src.db.repos.near_dup import PhotoGroup
    from src.db.repos.photo_reads import PictureRef


_CONTENT_HASH: Final = re.compile(r'[0-9a-f]{64}(\..*)?')
"""A name that is a content hash (a stored original's key, a phone's local reference hash), with or without a
suffix: the name of nobody's photo."""


def stored_file_name(
    source_identifier: str | None,
    storage_key: str,
    *,
    client_name: str | None = None,
    taken: dt.datetime | None = None,
) -> str:
    """The name to show for a photo row: the name the uploader sent (``client_name``), else the last part of
    its source identifier or storage key, and never a content hash: a photo with no real name of its own is named
    by when it was taken (``Photo 2026-12-06 13.15``), else just ``Photo``."""
    if client_name:
        return posixpath.basename(client_name.replace('\\', '/'))
    name = posixpath.basename((source_identifier or storage_key).replace('\\', '/'))
    if not _CONTENT_HASH.fullmatch(name):
        return name
    return f'Photo {taken:%Y-%m-%d %H.%M}' if taken is not None else 'Photo'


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


def thumbnail_url(prefix: str, image_id: str, key: str) -> str:
    """``GET /images/{id}/thumbnail`` of a photo, with the cache key of its content."""
    return f'{prefix}/images/{image_id}/thumbnail?c={key}'


def preview_url(prefix: str, image_id: str, key: str) -> str:
    """``GET /library/photos/{id}/preview`` of a photo, with the cache key of its content."""
    return f'{prefix}/library/photos/{image_id}/preview?c={key}'


def crop_thumbnail_url(prefix: str, crop_id: str, key: str, revision: int) -> str:
    """``GET /crops/{id}/thumbnail`` of an item, with the digest of its box (``v``) and the cache key of
    its photo's content (``c``)."""
    return f'{prefix}/crops/{crop_id}/thumbnail?v={revision}&c={key}'


def crop_preview_url(prefix: str, crop_id: str, key: str, revision: int) -> str:
    """``GET /crops/{id}/preview`` of an item (the caller adds ``pad``), with the digest of its box (``v``) and
    the cache key of its photo's content (``c``)."""
    return f'{prefix}/crops/{crop_id}/preview?v={revision}&c={key}'


def region_thumbnail_url(prefix: str, crop_id: str, box_id: str, key: str) -> str:
    """``GET /crops/{id}/region_thumbnail`` of one region box, with the cache key of its photo's content."""
    return f'{prefix}/crops/{crop_id}/region_thumbnail?box_id={box_id}&c={key}'


def member_thumbnail_url(prefix: str, level: str, member_id: str, key: str) -> str:
    """The picture of a near-duplicate member: an image thumbnail at the image level, a crop thumbnail at the
    item level, with the cache key of the photo's content."""
    if level == 'image':
        return thumbnail_url(prefix, member_id, key)
    return f'{prefix}/crops/{member_id}/thumbnail?c={key}'


def shared_picture_url(base: str, image_id: str, kind: str, key: str) -> str:
    """A picture of a shared photo (``thumbnail``, ``preview``, ``full`` or ``download``) under a share's
    route ``base``, with the cache key of the photo's content."""
    return f'{base}/photos/{image_id}/{kind}?c={key}'


def face_thumbnail_url(prefix: str, face_id: str, key: str) -> str:
    """``GET /library/faces/{id}/thumbnail`` of a face, with the cache key of its photo's content (the
    crop is cut from that photo)."""
    return f'{prefix}/library/faces/{face_id}/thumbnail?c={key}'


def picture_thumbnail_url(prefix: str, picture: PictureRef) -> str:
    """:func:`thumbnail_url` of a photo read as a :class:`~src.db.repos.photo_reads.PictureRef`
    (a cover, a neighbour)."""
    return thumbnail_url(prefix, picture.image_id, picture.cache_key)


def picture_preview_url(prefix: str, picture: PictureRef) -> str:
    """:func:`preview_url` of a photo read as a :class:`~src.db.repos.photo_reads.PictureRef`."""
    return preview_url(prefix, picture.image_id, picture.cache_key)


def file_url(prefix: str, image_id: str, key: str) -> str:
    """``GET /images/{id}/file`` of a photo, with the cache key of its content."""
    return f'{prefix}/images/{image_id}/file?c={key}'


def level_url(prefix: str, image_id: str, max_dim: int, key: str) -> str:
    """``GET /images/{id}/file?max_dim=`` of a photo: the whole frame cut to ``max_dim`` px, with the cache key
    of its content."""
    return f'{prefix}/images/{image_id}/file?max_dim={max_dim}&c={key}'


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
