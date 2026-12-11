"""Primary-subject blur scoring for detected item crops.

Laplacian crop/full-image sharpness ratio, used at ingest to gate which crops surface for
labeling and (optionally) clustering. The engine computes the Laplacian sums on the GPU; this
module turns them into the variance and the ratio.

Definitions (2-decimal rounding matches the reference calibration):

    full_var = round(Laplacian(gray_full).var(), 2)
    box_var  = round(Laplacian(gray_crop).var(), 2)
    ratio    = round(box_var / full_var, 2)
"""

from __future__ import annotations

from src.core.logging import get_logger


logger = get_logger(__name__)

# Below this Laplacian variance the source frame is effectively flat/blank;
# the ratio is undefined (divide-by-zero) so we report it as unknown.
_FULL_VAR_EPS = 1e-6


def variance_from_sums(n: int, total: int, squares: int) -> float:
    """The Laplacian variance from its exact integer sums (pixel count, sum, sum of squares),
    rounded to 2 decimals; the GPU decode reports these sums."""
    return round((n * squares - total * total) / (n * n), 2)


def blur_ratio(box_var: float | None, full_var: float | None) -> float | None:
    """Crop/full Laplacian-variance ratio, or ``None`` when undefined.

    Args:
        box_var: Crop Laplacian variance (or ``None``).
        full_var: Full-image Laplacian variance (``None`` when the frame was not measured).

    Returns:
        ``round(box_var / full_var, 2)`` or ``None`` if ``box_var`` is missing,
        ``full_var`` is missing or ``full_var`` is ~0 (flat frame).
    """
    if box_var is None or full_var is None or full_var <= _FULL_VAR_EPS:
        return None
    return round(box_var / full_var, 2)
