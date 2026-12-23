"""The contact-sheet form of a class call: four crops on one image, at their own size, in numbered cells.

An alternative to one image per crop (``crop_layout`` of the VLM endpoint). It is used only where the served
model takes the whole sheet without resizing it: :func:`documented_image_limit` says what is documented for a
model, and crops whose sheet would be above it go as separate images. A reply must answer each cell once.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Final

from src.domain.vlm_image_budget import CLAUDE_HIGH, CLAUDE_STANDARD, QWEN_VL, ImageLimit
from src.services.labeling.vlm_catalog import catalog_entry, catalog_entry_for_root


if TYPE_CHECKING:
    from src.services.labeling.vlm_endpoint_body import VlmEndpointBody

SHEET_CELLS: Final = 4
#: The long side of a crop on a sheet. Four square ones make 1884 x 1948 px: 4,760 of the 4,784 tokens a
#: high-resolution Claude model takes unresized.
SHEET_CROP_PX: Final = 936
#: The sheet of four such squares, the largest there is.
FULL_SHEET: Final = (1884, 1948)

_CLAUDE_VERSION = re.compile(r'claude-[a-z]+-(\d{1,2})(?:-(\d{1,2}))?(?!\d)')
_HIGH_RESOLUTION_FROM = (4, 7)


def documented_image_limit(body: VlmEndpointBody, model_id: str) -> ImageLimit | None:
    """The largest image ``model_id`` is documented to take without resizing it; ``None`` when that is not
    known, or when the model resizes every image to one small budget, which leaves a sheet's cells a
    quarter of it each."""
    entry = catalog_entry(body.catalog_id) or catalog_entry_for_root(model_id)
    if entry is not None:
        return QWEN_VL if entry.fixed_image_tokens is None else None
    if body.provider != 'anthropic':
        return None
    version = _CLAUDE_VERSION.search(model_id)
    if version is None:
        return CLAUDE_STANDARD
    high = (int(version[1]), int(version[2] or 0)) >= _HIGH_RESOLUTION_FROM
    return CLAUDE_HIGH if high else CLAUDE_STANDARD


def sheet_text(n: int, columns: int) -> str:
    """What the prompt says about the sheet, before the text written for separate images."""
    return (
        f'The one image is a contact sheet of {n} numbered cells, {columns} across; each number is printed '
        f'above its cell. Every cell is a separate crop: where the text below says image or crop k, it '
        f'means cell k, and "img" in your answer is the cell number. Judge each cell only by what it '
        f'shows, and answer each of the cells 1 to {n} exactly once.\n\n'
    )


def answers_each_cell_once(entries: list[Any], n: int) -> bool:
    """Whether a reply names each of the cells 1 to ``n`` once and no other. An entry without a number is
    not matched by its position: on a sheet that would be a guess."""
    numbers: list[int] = []
    for entry in entries:
        raw = entry.get('img') if isinstance(entry, dict) else None
        if isinstance(raw, bool) or not isinstance(raw, int | str):
            return False
        try:
            numbers.append(int(raw))
        except ValueError:
            return False
    return sorted(numbers) == list(range(1, n + 1))
