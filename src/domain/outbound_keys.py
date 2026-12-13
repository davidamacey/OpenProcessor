"""Where a burned copy's files live in the store (plan 15 section 4.10).

``store/projects/<key>/derived/exports/outbound/<image id>/<copy id>/<file>`` in the writable ``exports`` kind. A
picture copy holds the whole frame (``full.jpg``) and one file per thumbnail of the share
(:data:`~src.domain.derived_keys.RENDITIONS`), all made from the burned frame. A video copy holds ``video.mp4``;
while it is made, its burned parts are staged under ``parts/`` (a job delivered again reuses them). The erasure entry
``outbound:<image id>`` removes the folder of every copy of one photo.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.domain.derived_keys import RENDITIONS
from src.domain.storage_keys import store_kind_key
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid

EXPORTS: Final = 'exports'
FOLDER: Final = 'outbound'
FULL: Final = 'full'
PICTURE_FILES: Final = (f'{FULL}.jpg', *(f'{r.name}.jpg' for r in RENDITIONS))
MEDIA_TYPE: Final = 'image/jpeg'
VIDEO_FILE: Final = 'video.mp4'
PARTS: Final = 'parts'


def photo_folder(project_key: int, image_id: str) -> str:
    """The folder of every copy of one photo (``image_id`` is its wire id)."""
    return store_kind_key(str(project_key), EXPORTS, FOLDER, image_id)


def copy_folder(project_key: int, image_id: str, copy_id: uuid.UUID) -> str:
    """The folder of one copy."""
    return store_kind_key(str(project_key), EXPORTS, FOLDER, image_id, to_wire(copy_id))


def picture_key(project_key: int, image_id: str, copy_id: uuid.UUID, file_name: str) -> str:
    """The key of one file of a picture copy.

    Raises:
        ValueError: ``file_name`` is not one of :data:`PICTURE_FILES`.
    """
    if file_name not in PICTURE_FILES:
        raise ValueError(f'not a file of a picture copy: {file_name!r}')
    return store_kind_key(str(project_key), EXPORTS, FOLDER, image_id, to_wire(copy_id), file_name)


def video_key(project_key: int, image_id: str, copy_id: uuid.UUID) -> str:
    """The key of a video copy's file."""
    return store_kind_key(str(project_key), EXPORTS, FOLDER, image_id, to_wire(copy_id), VIDEO_FILE)


def parts_folder(project_key: int, image_id: str, copy_id: uuid.UUID) -> str:
    """The folder a video copy's burned parts are staged in while it is made."""
    return store_kind_key(str(project_key), EXPORTS, FOLDER, image_id, to_wire(copy_id), PARTS)


def part_key(project_key: int, image_id: str, copy_id: uuid.UUID, name: str) -> str:
    """The key of one staged part (``name`` is ``<first packet>-<end packet>.mp4``)."""
    return store_kind_key(
        str(project_key), EXPORTS, FOLDER, image_id, to_wire(copy_id), PARTS, name
    )
