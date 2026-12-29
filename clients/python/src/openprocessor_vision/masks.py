"""A mask of ``SegmentPrompt`` (``MaskRuns``) as what other tools take.

The runs are COCO's uncompressed run lengths: the pixels are numbered down each column, columns from
left to right, and the runs alternate, the first one background.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from openprocessor_vision._pb import vision_pb2 as pb


def mask_to_coco(mask: pb.MaskRuns) -> dict[str, Any]:
    """``{'size': [height, width], 'counts': [...]}``, the uncompressed run lengths of COCO.

    pycocotools takes it with ``mask.frPyObjects(rle, *rle['size'])``.
    """
    return {'size': [mask.height_px, mask.width_px], 'counts': list(mask.runs)}


def mask_to_array(mask: pb.MaskRuns) -> NDArray[np.bool_]:
    """The mask as a boolean array of ``height`` rows by ``width`` columns (extra ``masks``).

    Raises:
        ValueError: the runs do not add up to the pixels of the size the mask states.
    """
    import numpy as np

    height, width = mask.height_px, mask.width_px
    runs = np.asarray(mask.runs, dtype=np.int64)
    if height <= 0 or width <= 0 or int(runs.sum()) != height * width:
        raise ValueError(f'the runs are no mask of {width} x {height} pixels')
    # every second run, from the second on, is set
    pixels = np.repeat(np.arange(runs.size) % 2 == 1, runs)
    return pixels.reshape((height, width), order='F')
