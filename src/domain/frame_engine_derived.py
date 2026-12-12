"""The ``derived`` input of the frame engine request and the renditions of its plan: which crops,
variant cuts and thumbnails of one photo the engine writes to the store
(:mod:`src.domain.frame_engine_wire` parses the plan around them and re-exports these).
Pure dataclasses over :mod:`src.domain.derived_keys`, standard library only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.domain import derived_keys


RENDITION_FORMATS = ('jpeg',)
RENDITION_SIDE_RANGE = (16, 4096)
DEFAULT_RENDITION_QUALITY = 85


@dataclass(frozen=True)
class RenditionSpec:
    """One stored rendition: the long side fits ``side`` (Pillow ``thumbnail``, never enlarged)."""

    name: str
    side: int
    quality: int = DEFAULT_RENDITION_QUALITY
    format: str = RENDITION_FORMATS[0]

    def to_json(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'side': self.side,
            'quality': self.quality,
            'format': self.format,
        }


@dataclass(frozen=True)
class CutSpec:
    """One crop of the ``derived`` input's ``cuts``: a normalised box (``x1, y1, x2, y2``, each 0
    to 1) with the three numbers of its file name (:func:`src.domain.derived_keys.variant`)."""

    box: tuple[float, float, float, float]
    pad: float = 0.0
    min_side: int = 0
    max_side: int = 0

    def __post_init__(self) -> None:
        derived_keys.check_cut(self.pad, self.min_side, self.max_side)
        x1, y1, x2, y2 = self.box
        if not all(0 <= v <= 1 for v in self.box) or x1 >= x2 or y1 >= y2:
            raise ValueError(f'a cut box is normalized with x1 < x2 and y1 < y2, got {self.box!r}')

    def to_json(self) -> dict[str, Any]:
        return {
            'box': list(self.box),
            'max_side': self.max_side,
            'min_side': self.min_side,
            'pad': float(self.pad),
        }

    @property
    def name(self) -> str:
        return derived_keys.crop_name(self.box, self.pad, self.min_side, self.max_side)


@dataclass(frozen=True)
class DerivedSpec:
    """The ``derived`` input: which derived files of one photo the engine writes to the store.

    ``crops`` writes the plain crop of each detected object, ``cuts`` one variant crop each, and
    ``renditions`` the named thumbnails (:data:`src.domain.derived_keys.RENDITIONS`) in the JPEG settings
    of ``jpeg_class`` (:data:`src.domain.derived_keys.JPEG_CLASSES`: a photo's, or a video poster's).
    """

    project_key: int
    image_id: str
    crops: bool = False
    cuts: tuple[CutSpec, ...] = ()
    renditions: tuple[str, ...] = ()
    jpeg_class: str = derived_keys.PHOTO_JPEG

    def __post_init__(self) -> None:
        derived_keys.derived_dir(self.project_key)
        derived_keys.check_image_id(self.image_id)
        for name in self.renditions:
            derived_keys.rendition(name)
        derived_keys.check_jpeg_class(self.jpeg_class)

    def to_json(self) -> str:
        return json.dumps(
            {
                'crops': self.crops,
                'cuts': [c.to_json() for c in self.cuts],
                'dir': derived_keys.derived_dir(self.project_key),
                'image_id': self.image_id,
                'jpeg_class': self.jpeg_class,
                'renditions': list(self.renditions),
            },
            sort_keys=True,
        )
