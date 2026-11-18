"""The pictures a region stage cuts inside one object, as derived files of the photo.

A box inside an object (a region, a text hint, a text reading) is one more cut of the stored photo:
its box in the photo's own frame is a ``cuts`` request of the engine, which writes the file once
(``INTERFACE.md`` section 7). The stage reads the file's bytes and passes them on; it opens, cuts
and encodes no picture. All the cuts one object needs are asked in one call
(:func:`~src.services.curation.derived_files.crop_store_keys`).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.services.curation.derived_files import (
    CropCut,
    DerivedPhoto,
    DerivedRenderError,
    crop_store_keys,
    derived_bytes,
)
from src.services.detection.cascade_detect.sanity import crop_norm_to_source_norm


if TYPE_CHECKING:
    from collections.abc import Sequence

    from scripts.curation.worker.state import _ItemTask

logger = get_logger('curation_worker')

Box = tuple[float, float, float, float]

#: What one unreadable cut is: the photo or the file is gone, or the engine could not render it.
_CUT_ERRORS = (FileNotFoundError, DerivedRenderError, ValueError, OSError)


def _usable(box: Box) -> bool:
    return box[2] > box[0] and box[3] > box[1]


@dataclass
class ItemCuts:
    """The cuts of one object's photo, loaded by region (a box in the object's own frame)."""

    photo: DerivedPhoto
    item_bbox_norm: Box
    _jpegs: dict[Box, bytes | None] = field(default_factory=dict)

    async def load(self, regions_in_crop: Sequence[Box]) -> None:
        """Have the cuts of ``regions_in_crop`` ready: one engine call for the ones not loaded.

        A cut that cannot be made is loaded as ``None`` (the caller then reads nothing from it).
        A busy engine raises :class:`~src.services.curation.derived_files.DerivedBusyError`: the
        object is retried later, not judged on a missing picture.
        """
        wanted = [r for r in dict.fromkeys(regions_in_crop) if r not in self._jpegs]
        usable = [r for r in wanted if _usable(r)]
        self._jpegs.update(dict.fromkeys(wanted))
        if not usable:
            return
        cuts = [CropCut(crop_norm_to_source_norm(r, self.item_bbox_norm)) for r in usable]
        try:
            keys = await crop_store_keys(self.photo, cuts)
            for region, key in zip(usable, keys, strict=True):
                self._jpegs[region] = await asyncio.to_thread(derived_bytes, key)
        except _CUT_ERRORS as exc:
            logger.warning(
                'region_cut_unreadable',
                image_id=self.photo.image_id,
                regions=len(usable),
                error_type=type(exc).__name__,
                error=str(exc),
            )

    def jpeg(self, region_in_crop: Box) -> bytes | None:
        """The loaded cut of ``region_in_crop``, ``None`` when it was not loaded or is unreadable."""
        return self._jpegs.get(region_in_crop)


def cuts_of(task: _ItemTask) -> ItemCuts:
    """The cuts of ``task``'s object, made on first use and kept on the task."""
    if task.cuts is None:
        task.cuts = ItemCuts(DerivedPhoto(task.image_id, task.image_path), task.item_bbox_norm)
    return task.cuts


__all__ = ['Box', 'ItemCuts', 'cuts_of']
