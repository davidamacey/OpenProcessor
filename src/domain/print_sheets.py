"""Prints, collage and contact sheets (chapter 12, ``INTERFACE.md`` section 6, rules 6 to 8).

Pure arithmetic over photos' stored subjects and a print profile; no picture, no database, no clock. A
print is one page of the size's paper with the photo cropped to it (``frame_to_aspect``, the one crop
rule of slideshows, books and prints); a collage is one page of justified rows; a contact sheet is
the photographer's proof sheet: equal cells, each photo whole, its name and date under it. Every page,
slot and text is the same type a book uses (``print_geometry``), so the export and the screens treat all
kinds alike.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.print_calendar import PagesLayout, template_by_id
from src.domain.print_geometry import PPI_OK, Box, Page, PageFrame, inches
from src.domain.print_layout import (
    LayoutWarning,
    Template,
    TemplateSlot,
    _PageBuilder,
    load_templates,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.print_geometry import PrintCatalogue
    from src.domain.print_layout import BookPhoto


@dataclass(frozen=True)
class PrintsLayout(PagesLayout):
    """One page per photo and size, and the pixel target of each page's picture (width, height) at
    300 ppi, in the order of the pages."""

    targets: tuple[tuple[int, int], ...]


def _print_pixels(box: Box) -> tuple[int, int]:
    return (
        round(inches(box[2] - box[0]) * PPI_OK),
        round(inches(box[3] - box[1]) * PPI_OK),
    )


def layout_prints(
    photos: Sequence[BookPhoto],
    catalogue: PrintCatalogue,
    size_ids: Sequence[str],
    border_mm: float,
    *,
    templates: Sequence[Template] | None = None,
) -> PrintsLayout:
    """One page per photo and print size (photos in order, sizes in the order given): the paper of the
    size, portrait or landscape as the photo (a square photo takes portrait), one slot filling it or,
    with ``border_mm``, inset by that much on every side, the crop by ``frame_to_aspect``."""
    if not photos:
        msg = 'a set of prints needs at least one photo'
        raise ValueError(msg)
    sizes = [catalogue.print_size(size_id) for size_id in size_ids]
    base = template_by_id(templates if templates is not None else load_templates(), 'prints_one')
    pages: list[Page] = []
    warnings: list[LayoutWarning] = []
    targets: list[tuple[int, int]] = []
    for photo in photos:
        for size in sizes:
            short, long = sorted((size.width_mm, size.height_mm))
            landscape = photo.subject.aspect > 1.0
            width, height = (long, short) if landscape else (short, long)
            if border_mm < 0 or 2 * border_mm >= short:
                msg = f'a border of {border_mm} mm leaves nothing of a {size.title} print'
                raise ValueError(msg)
            slot = TemplateSlot(
                (
                    border_mm / width,
                    border_mm / height,
                    1 - border_mm / width,
                    1 - border_mm / height,
                )
            )
            template = dataclasses.replace(base, slots=(slot,))
            builder = _PageBuilder(
                f'page-{len(pages) + 1:04d}',
                template,
                PageFrame(width, height, 0.0, 0.0, 0.0, 'single'),
            )
            builder.add_photo(0, photo)
            page = builder.page()
            pages.append(page)
            warnings.extend(builder.warnings)
            targets.append(_print_pixels(page.slots[0].box_mm))
    return PrintsLayout(tuple(pages), tuple(warnings), tuple(targets))
