"""Wire models of the phone's cover read: what to draw over the thumbnails of a grid.

The phone's grid is fed by the sync feed, whose rows carry no boxes (they would go stale the moment a privacy
setting or an analysis changed, and the feed does not resend a row for either). So a grid asks, for the photos its
cells show, what to draw over each: the same ``redact`` and ``redact_pending`` the photo's detail serves, read from
the library's privacy settings at the time of the call.
"""

from __future__ import annotations

from pydantic import Field

from src.schemas.curation.library_organise import (
    IMAGE_ID,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.privacy_display import PictureRedaction


MAX_COVER_IDS = 200


class PhoneCoverRequest(LibraryWire):
    """``POST {L}/phone/photos/redaction``: the covers of the photos a grid shows."""

    model_config = example(image_ids=[IMAGE_ID])

    image_ids: list[str] = Field(
        min_length=1,
        max_length=MAX_COVER_IDS,
        description='The wire ids of the photos of the visible cells; at most 200 (422 above), repeats allowed.',
    )


class PhoneCover(PictureRedaction):
    """What to draw over one photo's thumbnail."""

    model_config = example(image_id=IMAGE_ID, redact=[], redact_pending=False)

    image_id: str = Field(description='The photo asked about, as it was sent.')


class PhoneCoverAnswer(LibraryResponse):
    """One entry per distinct id asked, in the order first asked."""

    model_config = example(items=[sample(PhoneCover)])

    items: list[PhoneCover]


WIRE_MODELS = collect_wire_models(__name__, globals())
