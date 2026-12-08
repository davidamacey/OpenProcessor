"""
MobileCLIP CPU preprocessing for the near-duplicate research scripts.

The product feeds MobileCLIP from the frame engine; this copy is what ``encode.py`` uses to
reproduce that recipe on the host.

Preprocessing function:
- center_crop_cpu: MobileCLIP resize + center crop (256x256, BILINEAR per Apple/OpenCLIP)

All tensors are CHW format, FP32, normalized to [0, 1] range.
"""

import cv2
import numpy as np


# A resized intermediate longer than this many output sides is never built.
_SLIVER_FACTOR = 4


def center_crop_cpu(
    img_rgb: np.ndarray,
    target_size: int = 256,
) -> np.ndarray:
    """
    CPU preprocessing for MobileCLIP (matches Apple's OpenCLIP MobileCLIP config).

    Uses BILINEAR interpolation (cv2.INTER_LINEAR) per OpenCLIP _mccfg which sets
    interpolation='bilinear' for all MobileCLIP variants. Normalization is simple
    /255 (mean=0, std=1) per Apple's MobileCLIP2-S2 config.

    Pipeline: resize shortest edge → center crop → normalize [0,1] → CHW

    Args:
        img_rgb: HWC, RGB, uint8 numpy array
        target_size: Target crop size (default 256 for MobileCLIP)

    Returns:
        tensor: [3, target_size, target_size] FP32 normalized [0,1]
    """
    orig_h, orig_w = img_rgb.shape[:2]

    # Resize shortest edge to target_size. round() (not int()/truncate)
    # and a max(target_size, ...) floor -- on a small detection crop (common
    # on ordinary COCO images: a distant person/object a few dozen px wide),
    # scale * min(orig_h, orig_w) is mathematically target_size but float
    # rounding can land a hair under it (e.g. 255.9999...), and int()
    # truncates that to target_size - 1. The undershoot then made new_h (or
    # new_w) < target_size, so start_y/start_x went negative and the
    # subsequent slice silently returned a smaller (sometimes near-empty,
    # e.g. 1x1) crop instead of erroring -- np.stack across a batch of such
    # crops then failed with "all input arrays must have the same shape"
    # once one image's boxes happened to round differently than another's.
    scale = target_size / min(orig_h, orig_w)
    new_w = max(target_size, round(orig_w * scale))
    new_h = max(target_size, round(orig_h * scale))
    # Center crop to target_size x target_size. new_w/new_h >= target_size
    # is now guaranteed, so start_x/start_y are always >= 0 and the crop is
    # always exactly (target_size, target_size).
    start_x = max(0, (new_w - target_size) // 2)
    start_y = max(0, (new_h - target_size) // 2)

    if max(new_w, new_h) > _SLIVER_FACTOR * target_size:
        # A sliver (e.g. 3000x1) would resize to hundreds of MB only to keep a 256x256 window.
        # Sample just that window with the same half-pixel-centred bilinear mapping.
        sx, sy = new_w / orig_w, new_h / orig_h
        matrix = np.array(
            [
                [1 / sx, 0.0, (start_x + 0.5) / sx - 0.5],
                [0.0, 1 / sy, (start_y + 0.5) / sy - 0.5],
            ],
            dtype=np.float64,
        )
        window = cv2.warpAffine(
            img_rgb,
            matrix,
            (target_size, target_size),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.transpose(window.astype(np.float32) / 255.0, (2, 0, 1))

    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    cropped = resized[start_y : start_y + target_size, start_x : start_x + target_size]

    # Normalize to [0, 1]
    normalized = cropped.astype(np.float32) / 255.0

    # HWC -> CHW
    return np.transpose(normalized, (2, 0, 1))
