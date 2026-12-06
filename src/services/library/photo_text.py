"""``GET {L}/photos/{image_id}/text``: the lines of text of a photo with their boxes, for copy text.

The lines are the whole-photo OCR rows (``text_lines`` with no item), each with the box the engine read
it in. The engine turns the pixels by the EXIF orientation before it reads (``photos.frame`` is the turn
it applied), so a stored box is already in the oriented photo the viewer shows, the frame of the faces'
boxes too: it is served as stored, never turned a second time. While text on objects is off and the
project's regions are marked as such text (a library always, by its kind:
:func:`~src.services.curation.identity_text_mode.region_text_marked`), a line that lies on a region
box is left out (the rule of :mod:`src.services.curation.identity_text_scrub`, applied as a read).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.db.repos import library_photo_reads as reads
from src.schemas.curation.library_organise import PhotoTextLine, PhotoTextLines
from src.services.curation.identity_text_gate import texts_admitted
from src.services.engine_inference import OCR_MAX_LINES


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

_POINTS: Final = 4


def _unit(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def text_line_wire(row: Mapping[str, Any]) -> PhotoTextLine | None:
    """One stored line on the wire: the box clamped to the photo, the flat eight-number outline as four
    points. ``None`` for a line whose box has no area inside the photo (it cannot be drawn or picked)."""
    x1, y1, x2, y2 = (_unit(v) for v in row['box_norm'])
    if not (x1 < x2 and y1 < y2):
        return None
    flat = row['polygon']
    polygon = (
        None
        if flat is None or len(flat) != 2 * _POINTS
        else [[_unit(flat[2 * i]), _unit(flat[2 * i + 1])] for i in range(_POINTS)]
    )
    score = row['rec_score']
    return PhotoTextLine(
        seq=row['seq'],
        text=row['text'],
        box=[x1, y1, x2, y2],
        polygon=polygon,
        score=None if score is None else float(score),
    )


async def _visible_rows(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> list[Mapping[str, Any]]:
    """The stored lines of the photo under the library's text-on-objects policy, at most the engine's
    line cap: the one read behind the route and the info panel, so neither can show a line the other hides."""
    hide = not await texts_admitted(session, project)
    return await reads.photo_text_lines(
        session, project, photo_key, hide_marked=hide, cap=OCR_MAX_LINES
    )


async def info_text(session: AsyncSession, project: uuid.UUID, photo_key: int) -> tuple[str, bool]:
    """``(the lines joined by newlines, whether a line with a box can be had)`` for the info panel, under
    the same policy as :func:`photo_text_lines`."""
    rows = await _visible_rows(session, project, photo_key)
    return '\n'.join(r['text'] for r in rows), any(text_line_wire(r) for r in rows)


async def photo_text_lines(
    session: AsyncSession, project: uuid.UUID, image_id: str, photo_key: int
) -> PhotoTextLines:
    """The photo's lines in reading order, at most the engine's line cap. The session is inside the
    project's ``project_tx``."""
    rows = await _visible_rows(session, project, photo_key)
    lines = [line for row in rows if (line := text_line_wire(row)) is not None]
    return PhotoTextLines(image_id=image_id, lines=lines)
