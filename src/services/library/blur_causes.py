"""The words that say why each of a page of blurry photos is blurry (plan 17 section 6): reads, then the pure rule.

Three batch reads for the whole page, never one per photo: the focus grids, the faces and the main detections. The
faces are read only while the library serves what faces show (:func:`expressions_access.served`: faces on and not
covered in the app); with faces off a photo is judged by its main detection alone. A photo with no grid (stored before
the grid, not yet reprocessed) has no cause: unknown is never guessed. The causes are words; they decide no reject.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import library_culling as repo, library_focus_reads as focus_reads
from src.domain.blur_cause import Box, Cause, blur_cause
from src.domain.face_expressions import MAIN_FACE_SHARE


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.focus_targets import FaceFacts


def main_faces(faces: Sequence[FaceFacts]) -> list[Box]:
    """The boxes of the faces whose side is at least :data:`MAIN_FACE_SHARE` of the photo's largest measured face (a
    stranger in the background does not decide); faces with no measured side are left out."""
    sized = [f for f in faces if f.side_px is not None]
    if not sized:
        return []
    least = MAIN_FACE_SHARE * max(f.side_px or 0 for f in sized)
    return [f.box for f in sized if (f.side_px or 0) >= least]


async def causes_of(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    blur_max: float,
    *,
    faces_shown: bool,
) -> dict[int, Cause]:
    """The cause of each of ``photo_keys`` that has one; a photo with no grid or no cause is left out. Inside
    ``project_tx``."""
    grids = await repo.focus_grids_of(session, photo_keys)
    if not grids:
        return {}
    keys = sorted(grids)
    faces = await focus_reads.focus_faces(session, project, keys) if faces_shown else {}
    subjects = await focus_reads.main_subjects(session, project, keys)
    found: dict[int, Cause] = {}
    for key, grid in grids.items():
        subject = subjects.get(key)
        cause = blur_cause(
            grid, main_faces(faces.get(key, [])), None if subject is None else subject.box, blur_max
        )
        if cause is not None:
            found[key] = cause
    return found
