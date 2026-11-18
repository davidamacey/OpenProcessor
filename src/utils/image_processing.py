"""
Optimized image decoding and validation utilities.

Industry best practices for fast, secure image handling in production inference APIs.
"""

import numpy as np


#: Longest accepted side, in pixels, of an uploaded image (16K: OOM guard).
MAX_IMAGE_DIMENSION = 16384


def validate_image(
    img: np.ndarray,
    filename: str = 'unknown',
    max_dimension: int = MAX_IMAGE_DIMENSION,
    min_dimension: int = 16,
) -> None:
    """
    Fast validation for security and early error detection.

    **Design Philosophy:**
    - Minimal checks: Only validate what could cause security/resource issues
    - YOLO validates: Format, channels, etc. are checked by YOLO internally
    - Fail fast: Catch issues before expensive preprocessing
    - Clear errors: Help users fix problems quickly

    **What we check:**
    - Image exists and is valid numpy array
    - Dimensions within safe bounds (prevent OOM attacks)

    **What we DON'T check:**
    - Channel count (YOLO handles this)
    - Dtype (YOLO handles this)
    - Color space (YOLO handles this)
    - Aspect ratio (YOLO handles this)

    Args:
        img: Image array
        filename: Filename for error messages
        max_dimension: Maximum width/height (security limit)
        min_dimension: Minimum width/height (sanity check)

    Raises:
        ValueError: If image is invalid or poses security risk

    **Security bounds:**
    - Default max: 16384 (16K resolution) → 768MB uncompressed
    - Default min: 16 pixels → prevents degenerate cases
    - Prevents: Memory exhaustion attacks, integer overflows

    Example:
        >>> validate_image(img)  # Fast security check
        >>> results = model(img)  # YOLO does full validation
    """
    # Fast null/empty checks (most common errors)
    if img is None or not isinstance(img, np.ndarray):
        raise ValueError(f"Image '{filename}' is not a valid numpy array")

    if img.size == 0:
        raise ValueError(f"Image '{filename}' is empty (zero size)")

    # Dimension bounds checking (security + sanity)
    height, width = img.shape[:2]

    # Security: Prevent OOM attacks from extremely large images
    # 16K x 16K x 3 x 4 bytes = 3GB (for float32 after preprocessing)
    if height > max_dimension or width > max_dimension:
        raise ValueError(
            f"Image '{filename}' dimensions too large: {width}x{height}. "
            f'Maximum supported: {max_dimension}x{max_dimension}. '
            f'This limit prevents memory exhaustion attacks.'
        )

    # Sanity: Reject tiny images (likely corrupt or test data)
    if height < min_dimension or width < min_dimension:
        raise ValueError(
            f"Image '{filename}' dimensions too small: {width}x{height}. "
            f'Minimum supported: {min_dimension}x{min_dimension}. '
            f'Check if image is corrupt or incorrectly formatted.'
        )

    # All checks passed - image is safe to process
    # YOLO will handle format validation (channels, dtype, etc.)
