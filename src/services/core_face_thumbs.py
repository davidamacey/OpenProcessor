"""The face thumbnails the stored ``/persons`` routes embed (``thumbnail_b64``, ``reference_thumbnail``).

They are the crops the library's face thumbnail route writes
(:mod:`src.services.library.people.faces`): the same box, margin and size, so the same store key.
This module only reads them: no image engine is called, and a face whose crop was never written
has no thumbnail (``None``). The reads of one page run in one worker thread, bounded by the page.
"""

from __future__ import annotations

import asyncio
import base64
from typing import TYPE_CHECKING

from src.config.project_context import current_project_key
from src.domain.storage_keys import crop_key
from src.services.curation.derived_files import CropCut, derived_bytes
from src.services.library.people.faces import FACE_CROP_PAD


if TYPE_CHECKING:
    from collections.abc import Sequence

FACE_THUMBNAIL_SIDE = 160
"""The long side of the crop: the default of the library face thumbnail route."""


def _crop_name(box: Sequence[float]) -> str:
    cut = CropCut(
        (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
        FACE_CROP_PAD,
        0,
        FACE_THUMBNAIL_SIDE,
    )
    return cut.name


def _read_all(keys: Sequence[tuple[str, str]]) -> dict[str, str]:
    found: dict[str, str] = {}
    for face, key in keys:
        try:
            found[face] = base64.b64encode(derived_bytes(key)).decode('ascii')
        except FileNotFoundError:
            continue
    return found


async def stored_thumbnails(faces: Sequence[tuple[str, str, Sequence[float]]]) -> dict[str, str]:
    """``face wire id -> base64 JPEG`` of the faces whose crop is in the store.

    ``faces`` are ``(face wire id, photo wire id, box)``; a face without a stored crop is absent.
    """
    project = current_project_key()
    keys = [(face, crop_key(project, image, _crop_name(box))) for face, image, box in faces]
    if not keys:
        return {}
    return await asyncio.to_thread(_read_all, keys)
