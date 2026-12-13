"""Wire models of the compare view: ``GET {L}/compare`` (plan 17 section 5).

Split out of ``library_organise`` by concern. A member carries what a compare pane needs and nothing it would have
to compute: the picture pyramid, where to look, the measured facts in words, and the boxes the in-app privacy
action covers (the pane mounts the same redaction layer as the viewer). ``WIRE_MODELS`` is every model of the file;
the exporter writes them into ``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from pydantic import Field

from src.schemas.curation.library_organise import IMAGE_ID, WIRE_BASES, collect_wire_models
from src.schemas.curation.library_photo_detail import FocusTarget, ImageLevel
from src.schemas.curation.privacy_display import RedactBox
from src.schemas.curation.wire_base import LibraryResponse, example, sample


class CompareFact(LibraryResponse):
    """One measured signal of a photo, in words."""

    model_config = example(label='Sharpness', value='412', text='Sharpness of the whole photo: 412')

    label: str = Field(description='What is measured; the same label on every member that has it.')
    value: str = Field(description='The value as printed, with its unit.')
    text: str = Field(description='The fact as one sentence.')


class CompareMember(LibraryResponse):
    """One photo of a compare, in the order it was asked for."""

    model_config = example(
        image_id=IMAGE_ID,
        width=4000,
        height=3000,
        levels=[sample(ImageLevel)],
        focus=[sample(FocusTarget)],
        taken='2019-06-14T18:22:05',
        facts=[sample(CompareFact)],
        redact=[],
        redact_pending=False,
    )

    image_id: str
    width: int = Field(gt=0, description="The photo's width in pixels.")
    height: int = Field(gt=0, description="The photo's height in pixels.")
    levels: list[ImageLevel] = Field(description='The picture pyramid, as `PhotoDetail.levels`.')
    focus: list[FocusTarget] = Field(
        description='Where to look, as `PhotoDetail.focus`: no face while faces are off or covered.'
    )
    taken: str | None = Field(
        description='The effective capture time (local, ISO 8601); null when unknown.'
    )
    facts: list[CompareFact] = Field(
        description='The measured signals of the photo in words; a signal nobody measured is absent, and no face '
        'fact is served while faces are off or covered.'
    )
    redact: list[RedactBox] = Field(
        description='The boxes to blur or cover while the in-app display action of faces or plates is `blur` or '
        '`hide`, as `PhotoDetail.redact`.'
    )
    redact_pending: bool = Field(
        description='True while the analysis that finds those boxes has not settled: draw a placeholder instead of '
        'the picture.'
    )


class CompareResponse(LibraryResponse):
    """``GET {L}/compare``: the asked photos, in the order asked."""

    model_config = example(members=[sample(CompareMember)])

    members: list[CompareMember]


WIRE_MODELS = collect_wire_models(__name__, globals(), WIRE_BASES)
