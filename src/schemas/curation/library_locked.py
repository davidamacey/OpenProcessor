"""Wire models of the locked folder of a library (chapter 13, INTERFACE sections 8 and 10).

Routes: ``{L}/locked/photos``, ``{L}/locked/move_in`` and ``{L}/locked/move_out``, with
``{L}`` = ``/curation/projects/{project}/library``. The PIN and the unlock are in ``accounts``.
Only photos can be locked; videos have no hidden state (section 17).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import (
    CountedPage,
    LibraryResponse,
    LibrarySelection,
    LibraryWire,
    PhotoTile,
    collect_wire_models,
    example,
    page_example,
    sample,
)


class LockedPage(CountedPage):
    """``GET {L}/locked/photos``: the library's photo tiles, in the locked folder. `elevated_until`
    is the only clock the screen counts down from."""

    model_config = page_example(
        media='photo', photos=[sample(PhotoTile)], elevated_until='2026-12-01T09:40:00Z'
    )

    media: Literal['photo'] = 'photo'
    photos: list[PhotoTile]
    elevated_until: str | None = Field(description='The folder is open until then.')


class LockedMoveRequest(LibraryWire):
    """``POST {L}/locked/move_in`` and ``move_out``."""

    model_config = example(selection=sample(LibrarySelection), dry_run=False)

    selection: LibrarySelection
    dry_run: bool = False


class LockedMoveAnswer(LibraryResponse):
    """The photos moved (or that a dry run would move) and the words for the toast."""

    model_config = example(
        count=3,
        dry_run=False,
        op_id=None,
        sentence='3 photos moved to the locked folder.',
    )

    count: int
    dry_run: bool
    op_id: str | None = Field(
        description='The recorded operation (undo it by id); null on a dry run.'
    )
    sentence: str


WIRE_MODELS = collect_wire_models(__name__, globals())
