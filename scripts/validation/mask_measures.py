"""How a mask is measured against a true one (plan 39, section G): COCO run lengths, the click point of
an object and the overlap of two masks. Masks are boolean arrays of ``height`` rows by ``width``
columns."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pycocotools import mask as coco_mask
from scipy.ndimage import distance_transform_edt


if TYPE_CHECKING:
    from numpy.typing import NDArray


def decode(rle: dict[str, Any]) -> NDArray[np.bool_]:
    """An uncompressed COCO mask (``{'size': [height, width], 'counts': [...]}``), by pycocotools."""
    packed = coco_mask.frPyObjects(rle, *rle['size'])
    return np.asarray(coco_mask.decode(packed), dtype=bool)


def coco_runs(mask: NDArray[np.bool_]) -> list[int]:
    """The mask as COCO's uncompressed run lengths: down each column, the first run background."""
    pixels = mask.ravel(order='F')
    changes = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs = np.diff(np.concatenate(([0], changes, [pixels.size]))).tolist()
    return [0, *runs] if pixels[0] else runs


def farthest_point(mask: NDArray[np.bool_]) -> tuple[float, float]:
    """``(x, y)``, as fractions of the width and the height, of the middle of the mask's pixel that is
    farthest from any edge of the mask. The picture's edge is an edge too; of several such pixels the
    first in row order.

    Raises:
        ValueError: the mask is empty.
    """
    if not mask.any():
        raise ValueError('an empty mask has no point')
    # one background pixel around the picture, so that its edge counts
    distances = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    row, column = np.unravel_index(int(np.argmax(distances)), mask.shape)
    height, width = mask.shape
    return (int(column) + 0.5) / width, (int(row) + 0.5) / height


def overlap(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> float:
    """Intersection over union; 0.0 when both are empty.

    Raises:
        ValueError: the masks differ in size.
    """
    if a.shape != b.shape:
        raise ValueError(f'the masks differ in size: {a.shape} and {b.shape}')
    union = int(np.logical_or(a, b).sum())
    return int(np.logical_and(a, b).sum()) / union if union else 0.0
