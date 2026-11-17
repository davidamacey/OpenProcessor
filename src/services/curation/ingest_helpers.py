"""Ingest helpers: the host stage's file read, the upright decode and the item id.

Split out of :mod:`src.services.curation.ingest` so the service module holds the
orchestration only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.clients import photo_path
from src.config.env import env_int
from src.services.detection.geometry import crop_id as _crop_id_fn
from src.utils.image_decode import DecodedImage, decode_image
from src.utils.stage_timing import stage_timer


if TYPE_CHECKING:
    from src.domain.content_ref import PhotoFile


# Photos of a batch in flight in each per-photo step of the finish phase. Triton's own dynamic batching
# coalesces the actual GPU work; this cap just keeps the request
# pipeline from swamping Triton's queue. Override with
# OP_MAX_INGEST_CONCURRENCY (no rebuild required).
MAX_INGEST_CONCURRENCY = env_int('OP_MAX_INGEST_CONCURRENCY', 16)


class PhotoFileChangedError(OSError):
    """The file under a photo's key no longer has the size the photo was hashed at."""


def read_photo_bytes(photo: PhotoFile) -> bytes:
    """The bytes of a photo's file, for the host stage alone (it decodes in the API; the engine
    stage never holds them). Blocking: run it on a thread. Raises :class:`OSError` for a file
    that cannot be read or whose size changed since it was hashed."""
    with stage_timer('file_read'):
        image_bytes = photo_path.key_path(photo.key).read_bytes()
    if len(image_bytes) != photo.content.size:
        msg = f'{photo.key}: {len(image_bytes)} bytes, hashed at {photo.content.size}'
        raise PhotoFileChangedError(msg)
    return image_bytes


def _decode_image(image_bytes: bytes) -> DecodedImage:
    """Decode bytes into the upright RGB frame (:func:`~src.utils.image_decode.decode_image`)."""
    with stage_timer('decode', nbytes=len(image_bytes)):
        return decode_image(image_bytes)


def _crop_id(image_id: str, bbox_norm: list[float]) -> str:
    """Stable item id = sha256(image_id + bbox)[:32].

    Delegates to :func:`src.services.detection.geometry.crop_id` — the
    same function :mod:`src.services.curation.label_import` uses, so
    detector-created and label-created items for the same (image, bbox)
    always collide onto the same document.
    """
    return _crop_id_fn(image_id, bbox_norm)
