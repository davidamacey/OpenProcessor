"""What an export says about itself: the report stored on the output, read again when the output is served.

The report holds counts, resolution levels, page ids and slot ids only, never a file name, a caption or a
place: a photo that is erased later leaves nothing in it (``INTERFACE.md`` section 4). The sentences are
looked up by code when the output is served (``print_words.EXPORT_WARNING_WORDS``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.services.library.prints import render_document


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.clients.print_engine import PdfReport

MAX_WARNINGS: Final = 1_000
"""The served list is bounded (``PrintOutput.warnings``); the counts say how many there were."""


def _page_id(pages: Sequence[Mapping[str, Any]], page: int) -> str | None:
    return str(pages[page - 1]['page_id']) if 1 <= page <= len(pages) else None


def report_of(
    layout: Mapping[str, Any],
    needs: Sequence[render_document.SlotNeed],
    sizes: Mapping[int, tuple[int, int]],
    program: PdfReport | None,
) -> dict[str, Any]:
    """The report of an export of ``layout``: every slot below 300 ppi, and what the program did to texts
    (``program`` is the PDF report; a pack of print JPEGs has no texts)."""
    pages = layout['pages']
    levels = {'ok': 0, 'soft': 0, 'low': 0}
    warnings: list[dict[str, Any]] = []
    for need in needs:
        _ppi, level = render_document.resolution(need, sizes[need.photo_key])
        levels[level] += 1
        if level != 'ok':
            warnings.append(
                {
                    'code': f'print_resolution_{level}',
                    'page_id': _page_id(pages, need.page),
                    'slot_id': need.slot_id,
                }
            )
    texts = {'shrunk': 0, 'cut': 0, 'unprintable': 0}
    if program is not None:
        for code, key, found in (
            ('print_text_shrunk', 'shrunk', program.texts_shrunk),
            ('print_text_cut', 'cut', program.texts_cut),
            ('print_glyph_missing', 'unprintable', program.texts_unprintable),
        ):
            texts[key] = len(found)
            warnings.extend(
                {'code': code, 'page_id': _page_id(pages, item.page), 'slot_id': None}
                for item in found
            )
    return {
        'pages': len(pages),
        'images': len(needs),
        'levels': levels,
        'texts': texts,
        'warnings': warnings[:MAX_WARNINGS],
    }
