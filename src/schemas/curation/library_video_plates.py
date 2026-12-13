"""Wire models of the plates read in one video, for the video's detail panel.

``GET {L}/videos/{image_id}/plates`` answers ``VideoPlates``: the vehicle tracks of the video that hold a plate reading,
one row per track and reading, each with the second to seek the player to and the kept still the plate was read on
(``GET {L}/videos/{image_id}/still?t_ms=``). Every route refuses with 400 `plate_text_off` while the library's
effective plate mode is `off`.
"""

from __future__ import annotations

from pydantic import Field

from src.schemas.curation.library_organise import collect_wire_models, example, sample
from src.schemas.curation.library_photo_plate_text import Agreement, Tier
from src.schemas.curation.privacy_display import PictureRedaction
from src.schemas.curation.wire_base import LibraryResponse


STILL_URL = (
    '/curation/projects/holiday/library/videos/3fa85f6457174562b3fc2c963f66afa6/still?t_ms=4000'
)


class VideoPlateReading(LibraryResponse):
    """What was read on a plate in a video: the text, how sure the readers are and whether they agree."""

    model_config = example(
        text='AB-123-CD',
        tier='confident',
        agreement='agree',
        texts=None,
        reader='line_reader',
    )

    text: str = Field(description='The reading to show: plain text, never markup.')
    tier: Tier | None
    agreement: Agreement = Field(
        description='`agree`: both readers read the same text. `disagree`: they differ, `texts` holds both. '
        '`single`: one reader read it.'
    )
    texts: dict[str, str] | None = Field(
        description="Each reader's text, by reader id, when `agreement` is `disagree`; else null."
    )
    reader: str | None


class VideoPlate(PictureRedaction):
    """One plate of one vehicle track. `redact` and `redact_pending` are what the in-app display action draws over the
    kept still (`still_url`); empty when there is no still."""

    model_config = example(
        track_no=3,
        class_name='car',
        start_s=3.5,
        end_s=11.0,
        reading=sample(VideoPlateReading),
        still_url=STILL_URL,
        box=[0.42, 0.55, 0.61, 0.63],
        redact=[],
        redact_pending=False,
    )

    track_no: int = Field(description='The vehicle track the plate was read on.')
    class_name: str = Field(description='The class of the vehicle as the registry spells it.')
    start_s: float = Field(
        description='When the vehicle came into view, seconds from the start: seek here.'
    )
    end_s: float
    reading: VideoPlateReading
    still_url: str | None = Field(
        description='The kept still the plate was read on; null when the still is not kept.'
    )
    box: list[float] = Field(
        min_length=4, max_length=4, description='[x1, y1, x2, y2] normalized 0..1 in the still.'
    )


class VideoPlates(LibraryResponse):
    """``GET {L}/videos/{image_id}/plates``: the plates read in the video, by track."""

    model_config = example(tracks=[sample(VideoPlate)])

    tracks: list[VideoPlate]


WIRE_MODELS = collect_wire_models(__name__, globals())
