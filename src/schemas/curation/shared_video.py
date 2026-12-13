"""Wire models of a shared video: how a link visitor, a person with a shared album and a partner play one (plan 15
section 4.12).

``SharedVideoPlayback`` is what the three ``.../videos/{image_id}/playback`` routes answer. A share never receives
the stored boxes or a track to draw: what it plays is a server-made file with the blur or cover in its pixels while a
redaction applies, so ``file_url`` names that copy (or ``original`` when the share's own rules let the original go).
``preparing`` says the copy is being made and when to ask again, ``failed`` that it could not be made; neither holds a
file address, so no path plays an unburned video. ``WIRE_MODELS`` is every model of the file; the exporter writes
them into ``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import (
    IMAGE_ID,
    LibraryResponse,
    collect_wire_models,
    example,
)
from src.schemas.curation.sharing import LINK_ID


SharedVideoState = Literal['ready', 'preparing', 'failed']

_BASE = f'/curation/s/{LINK_ID}/videos/{IMAGE_ID}'


class SharedVideoPlayback(LibraryResponse):
    """``GET .../videos/{image_id}/playback`` of a link, a shared album or a partner share."""

    model_config = example(
        state='ready',
        file_url=f'{_BASE}/file?copy=4f1e0e0a3c7d4d79a9d1c6a2b6d0a1e5',
        poster_url=f'/curation/s/{LINK_ID}/photos/{IMAGE_ID}/preview',
        duration_s=42.5,
        width=1920,
        height=1080,
        mime='video/mp4',
        words=None,
        retry_after_s=None,
    )

    state: SharedVideoState = Field(
        description='`ready`: play `file_url`. `preparing`: the file is being made, ask again after '
        '`retry_after_s`. `failed`: it could not be made; `words` says why.'
    )
    file_url: str | None = Field(
        description="The file of the video under the share's own prefix, with `copy` naming the burned copy by "
        'its id or `original`. Null unless `state` is `ready`.'
    )
    poster_url: str = Field(description='The poster picture, burned like any picture of the share.')
    duration_s: float | None = Field(description='Null when the scan did not read it.')
    width: int | None = Field(ge=1)
    height: int | None = Field(ge=1)
    mime: str | None = Field(description='The content type of the file; null unless `ready`.')
    words: str | None = Field(
        description='A served sentence for `preparing` and `failed`; null for `ready`.'
    )
    retry_after_s: int | None = Field(
        ge=1, description='Seconds to wait before asking again; only for `preparing`.'
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
