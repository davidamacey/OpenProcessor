"""Where a grown face lands on a printed page, and why it is cut (the ``faces`` row of the print kit).

All lengths are millimetres from the top-left corner of the trim box (``INTERFACE.md`` section 5); a face is
the stored box grown for hair and chin by ``grow_face`` (one copy, imported). A face is cut when its placed box:

* leaves the page's trim box (``bleed``: it lies in the bleed that a shop trims away),
* leaves the slot's visible box, the slot's box clipped to the trim box (``slot_edge``),
* touches the gutter band of the inner side of a book page (``gutter``),
* leaves the safe area, the trim box minus the safe margin and the gutter (``safe_area``),
* lies under a text box that holds text (``text``).

A face wholly outside the slot's visible box is not printed, so it is not cut: when its stored box touches an
edge of the original photo (a face the photo itself cut, which the layout leaves out on purpose) it is dropped
at the original's edge and counts as info; anywhere else it is a whole person lost by the layout (``dropped``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.framing import grow_face


if TYPE_CHECKING:
    from collections.abc import Sequence

Rect = tuple[float, float, float, float]
EPS_MM = 0.01  # a box inside another within this slack is inside
EDGE_EPS = 0.006  # the gate's settlement tolerance: a stored box value this near 0 or 1 touches the photo's edge


def inside(inner: Rect, outer: Rect, eps: float = EPS_MM) -> bool:
    return (
        inner[0] >= outer[0] - eps
        and inner[1] >= outer[1] - eps
        and inner[2] <= outer[2] + eps
        and inner[3] <= outer[3] + eps
    )


def overlaps(a: Rect, b: Rect, eps: float = EPS_MM) -> bool:
    """Whether the two boxes share an area wider than ``eps`` on both axes."""
    return min(a[2], b[2]) - max(a[0], b[0]) > eps and min(a[3], b[3]) - max(a[1], b[1]) > eps


def _rect(values: Sequence[float]) -> Rect:
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def trim_rect(page: dict[str, Any]) -> Rect:
    width, height = page['trim_mm']
    return (0.0, 0.0, float(width), float(height))


def visible_box(slot_box: Rect, page: dict[str, Any]) -> Rect:
    """The part of a slot that stays on the finished page: a slot that touches a trim edge reaches into the bleed."""
    trim = trim_rect(page)
    return (
        max(slot_box[0], trim[0]),
        max(slot_box[1], trim[1]),
        min(slot_box[2], trim[2]),
        min(slot_box[3], trim[3]),
    )


def safe_rect(page: dict[str, Any]) -> Rect:
    """The trim box minus the safe margin on every side and the gutter on the inner side."""
    width, height = page['trim_mm']
    safe, gutter = float(page['safe_mm']), float(page['gutter_mm'])
    left = safe + (gutter if page['side'] == 'right' else 0.0)
    right = float(width) - safe - (gutter if page['side'] == 'left' else 0.0)
    return (left, safe, right, float(height) - safe)


def gutter_band(page: dict[str, Any]) -> Rect | None:
    """The strip along the inner edge of a book page (the right edge of a left page, the left edge of a right page)."""
    width, height = page['trim_mm']
    gutter = float(page['gutter_mm'])
    if page['side'] == 'left' and gutter > 0:
        return (float(width) - gutter, 0.0, float(width), float(height))
    if page['side'] == 'right' and gutter > 0:
        return (0.0, 0.0, gutter, float(height))
    return None


def placed_face(face_box: Sequence[float], slot: dict[str, Any], aspect: float) -> Rect:
    """The grown face box on the page: the photo's crop stretched over the slot (``fill``), or the whole photo centred (``whole``).

    ``aspect`` is the oriented photo's width over its height; ``face_box`` is the stored normalised box.
    """
    fx0, fy0, fx1, fy1 = grow_face(face_box)
    x0, y0, x1, y1 = _rect(slot['box_mm'])
    box_w, box_h = x1 - x0, y1 - y0
    if slot['fit'] == 'whole':
        width = min(box_w, box_h * aspect)
        height = width / aspect
        ox, oy = x0 + (box_w - width) / 2, y0 + (box_h - height) / 2
        return (ox + fx0 * width, oy + fy0 * height, ox + fx1 * width, oy + fy1 * height)
    cx0, cy0, cx1, cy1 = _rect(slot['crop'])
    sx, sy = box_w / (cx1 - cx0), box_h / (cy1 - cy0)
    return (
        x0 + (fx0 - cx0) * sx,
        y0 + (fy0 - cy0) * sy,
        x0 + (fx1 - cx0) * sx,
        y0 + (fy1 - cy0) * sy,
    )


def _touches_original_edge(face_box: Sequence[float]) -> bool:
    return any(v <= EDGE_EPS or v >= 1 - EDGE_EPS for v in face_box)


def _cropped_out(placed: Rect, slot: dict[str, Any], page: dict[str, Any]) -> bool:
    return not overlaps(placed, visible_box(_rect(slot['box_mm']), page))


def dropped_at_edge(
    face_box: Sequence[float], slot: dict[str, Any], page: dict[str, Any], aspect: float
) -> bool:
    """Whether the face is wholly cropped out of the slot and its stored box touches an edge of the original photo."""
    placed = placed_face(face_box, slot, aspect)
    return _cropped_out(placed, slot, page) and _touches_original_edge(face_box)


def cut_reasons(
    face_box: Sequence[float], slot: dict[str, Any], page: dict[str, Any], aspect: float
) -> list[str]:
    """Why the grown face is cut on this page, in a fixed order; an empty list is a face placed whole and clear.

    A face wholly cropped out is not printed: ``[]`` at the original's edge (see ``dropped_at_edge``), else ``['dropped']``.
    """
    placed = placed_face(face_box, slot, aspect)
    if _cropped_out(placed, slot, page):
        return [] if _touches_original_edge(face_box) else ['dropped']
    reasons: list[str] = []
    if not inside(placed, trim_rect(page)):
        reasons.append('bleed')
    elif not inside(placed, visible_box(_rect(slot['box_mm']), page)):
        reasons.append('slot_edge')
    band = gutter_band(page)
    if band is not None and overlaps(placed, band):
        reasons.append('gutter')
    elif 'bleed' not in reasons and not inside(placed, safe_rect(page)):
        reasons.append('safe_area')
    if any(
        overlaps(placed, _rect(text['box_mm']))
        for text in page.get('texts', [])
        if text.get('text')
    ):
        reasons.append('text')
    return reasons
