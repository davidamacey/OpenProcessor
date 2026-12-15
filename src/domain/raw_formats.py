"""The names of camera RAW files: the files that may be a RAW, which the front then decides by content, and the
rule that decides whether the JPEG a RAW carries is picture enough or the RAW is decoded in full.

A name is only a candidate. ExifTool's ``File:FileType`` of the content decides whether a file is a
camera RAW (``engine/crates/op_media/src/preview.rs``, ``raw_preview`` call): a ``.TIF`` of a Phase One back
is an ``IIQ`` and a plain TIFF is none. The suffixes (the table's ``raw`` rows, ``examples/formats/accepted.tsv``) are the lower-case
``FileType`` names of ExifTool's camera RAW formats (https://exiftool.org/#supported), so a file the list misses is a file
the library never lists, and a name the list has that ExifTool refuses is reported by name.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final

from src.domain.accepted_formats import extensions_of_decoder, extensions_of_kind
from src.domain.photo_refresh import ASPECT_TOLERANCE


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.frame_engine_derived import CutSpec


#: A camera RAW's own suffixes (ExifTool ``FileType`` names, lower case): the table's ``raw`` rows.
RAW_SUFFIXES: Final[tuple[str, ...]] = extensions_of_kind('raw')
#: Suffixes of files that are a RAW only sometimes: a TIFF is a RAW when its content says so. A
#: Sinar back's ``.sti`` is a TIFF by ExifTool's ``File:FileType`` (the sensor image sits in a later
#: directory), so it is named in the table and decoded as the TIFF it is. The table's rows whose
#: decoder is ``tiff``.
TIFF_SUFFIXES: Final[tuple[str, ...]] = extensions_of_decoder('tiff')
RAW_CANDIDATE_SUFFIXES: Final[tuple[str, ...]] = (*RAW_SUFFIXES, *TIFF_SUFFIXES)


def is_raw_candidate(key: str) -> bool:
    """Whether the file named ``key`` may be a camera RAW, by its last suffix in either case."""
    return PurePosixPath(key).suffix.lower() in RAW_CANDIDATE_SUFFIXES


RAW_PREVIEW_MIN_LONG_SIDE: Final = 3000
"""The shortest long side, in pixels, of an embedded JPEG that serves as a RAW's picture (owner, 10 Dec 2026).
Smaller or missing previews, and requests for more pixels than the preview has, decode the RAW in full."""

#: The reasons a camera RAW goes to the engine as the RAW itself (``op_raw_decode_source_total{source="full"}``),
#: and the one for a preview that serves.
PREVIEW_SERVED: Final = 'served'
PREVIEW_SMALL: Final = 'preview_small'
NO_EMBEDDED_JPEG: Final = 'no_embedded_jpeg'
NOT_A_JPEG: Final = 'not_a_jpeg'
PREVIEW_ASPECT: Final = 'preview_aspect'
PREVIEW_UNREADABLE: Final = 'preview_unreadable'
CUT_TOO_LARGE: Final = 'cut_too_large'
FULL_DECODE_REASONS: Final = frozenset(
    {
        PREVIEW_SMALL,
        NO_EMBEDDED_JPEG,
        NOT_A_JPEG,
        PREVIEW_ASPECT,
        PREVIEW_UNREADABLE,
        CUT_TOO_LARGE,
    }
)


def _cut_long_side(preview: tuple[int, int], cut: CutSpec) -> float:
    """The long side, in preview pixels, of the box ``cut`` reads: the box grown by ``pad`` of its own size on
    every side and clamped to the frame (``variant_rect`` of ``engine/crates/frame_engine/src/photo/cut.rs``)."""
    x1, y1, x2, y2 = cut.box
    grow_x, grow_y = (x2 - x1) * cut.pad, (y2 - y1) * cut.pad
    width = min(1.0, x2 + grow_x) - max(0.0, x1 - grow_x)
    height = min(1.0, y2 + grow_y) - max(0.0, y1 - grow_y)
    return max(width * preview[0], height * preview[1])


def preview_serves(
    preview: tuple[int, int], full: tuple[int, int], cuts: Sequence[CutSpec]
) -> str | None:
    """``None`` when the embedded JPEG of ``preview`` pixels (upright) serves as the picture of a RAW that
    develops to ``full`` pixels; else the reason the RAW is decoded in full.

    In this order: :data:`PREVIEW_SMALL` (the preview's long side is under :data:`RAW_PREVIEW_MIN_LONG_SIDE`),
    :data:`PREVIEW_ASPECT` (its aspect differs from the frame's by more than the bar a refreshed photo keeps its
    boxes by, :data:`~src.domain.photo_refresh.ASPECT_TOLERANCE`: a differently cropped preview's normalised boxes
    would not map onto a later full decode), :data:`CUT_TOO_LARGE` (a cut of the call wants more pixels than the
    preview has: a cut with ``max_side`` 0 is source size, which for a RAW is the sensor's, and one whose box,
    padded, is shorter in preview pixels than its ``max_side``). Renditions (at most 1,600 px) and the plain
    crops of an ingest never force a full decode: they are not ``cuts``.
    """
    if max(preview) < RAW_PREVIEW_MIN_LONG_SIDE:
        return PREVIEW_SMALL
    full_aspect = full[0] / full[1]
    if abs(preview[0] / preview[1] - full_aspect) > ASPECT_TOLERANCE * full_aspect:
        return PREVIEW_ASPECT
    for cut in cuts:
        if cut.max_side == 0 or _cut_long_side(preview, cut) + 1e-6 < cut.max_side:
            return CUT_TOO_LARGE
    return None
