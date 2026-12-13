"""Wire models of the focus overlay: ``GET {L}/photos/{image_id}/focus`` (plan 17 section 6).

The grid is data, not a picture: the viewer draws the cells itself, in the colours of its design tokens. A region is
a box the blur-cause rule judged, with its served label; the cause and the two ends of the scale are served words.
``WIRE_MODELS`` is every model of the file; the exporter writes them into ``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import BOX, WIRE_BASES, collect_wire_models
from src.schemas.curation.library_photo_detail import FocusKind
from src.schemas.curation.wire_base import LibraryResponse, example, sample


class FocusRegion(LibraryResponse):
    """A box the blur-cause rule judged: a main face, or the photo's main subject."""

    model_config = example(kind='face', box=BOX, label='Face 1')

    kind: FocusKind
    box: list[float] = Field(min_length=4, max_length=4, description='Normalized x1, y1, x2, y2.')
    label: str = Field(description='Served words that name the region.')


class FocusCause(LibraryResponse):
    """Why the photo is soft, from its grid."""

    model_config = example(
        code='faces_soft',
        sentence='The faces are soft and the background is sharp: the focus missed the faces',
    )

    code: Literal['faces_soft', 'subject_soft', 'all_soft']
    sentence: str = Field(description='The served sentence for `code`.')


class FocusLegend(LibraryResponse):
    """The words for the two ends of the cell scale."""

    model_config = example(soft='Soft', sharp='Sharp')

    soft: str
    sharp: str


class FocusMap(LibraryResponse):
    """One photo's focus grid with the regions and cause read from it."""

    model_config = example(
        cols=32,
        rows=24,
        cells=[0, 255],
        regions=[sample(FocusRegion)],
        cause=sample(FocusCause),
        legend=sample(FocusLegend),
    )

    cols: int = Field(gt=0, description='Cells across.')
    rows: int = Field(gt=0, description='Cells down.')
    cells: list[int] = Field(
        description='`rows` x `cols` sharpness bytes (0 soft to 255 sharp), row by row from the top left.'
    )
    regions: list[FocusRegion] = Field(
        description='The boxes the cause judged; no face while faces are off or covered in the app.'
    )
    cause: FocusCause | None = Field(
        description='Why the photo is soft; null when it has no cause.'
    )
    legend: FocusLegend


WIRE_MODELS = collect_wire_models(__name__, globals(), WIRE_BASES)
