"""``GET {L}/photos/{image_id}/focus``: a photo's focus grid with the regions and the cause read from it (plan 17
section 6).

Nothing is computed on demand: a photo with no stored grid (not processed, or stored before the grid) is the 404
``grid_absent``. The faces are read only while the library serves what faces show
(:func:`~src.services.library.viewer_facts.faces_are_shown`): with faces off or covered in the app no face region is
served and the cause falls back to the subject rule, exactly as :mod:`~src.services.library.blur_causes` judges it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.repos import library_culling as repo, library_focus_reads as reads
from src.domain.blur_cause import blur_cause, judged_boxes
from src.domain.focus_targets import MAIN_SUBJECT
from src.schemas.curation.library_focus import FocusCause, FocusLegend, FocusMap, FocusRegion
from src.services.library import culling_profile
from src.services.library.blur_causes import main_faces
from src.services.library.viewer_facts import faces_are_shown
from src.services.privacy.redact_boxes import surface_styles
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

LEGEND: Final = FocusLegend(soft='Soft', sharp='Sharp')


async def read_focus(session: AsyncSession, project: uuid.UUID, photo_key: int) -> FocusMap:
    """The focus map of one photo (inside the caller's ``project_tx``).

    Raises:
        RequestRejectedError: 404 ``grid_absent`` for a photo with no stored grid.
    """
    grid = (await repo.focus_grids_of(session, [photo_key])).get(photo_key)
    if grid is None:
        raise rejection(
            404, 'grid_absent', 'This photo has no focus grid: it is not processed yet.'
        )
    shown = await faces_are_shown(session, project, await surface_styles(session, project))
    faces = (
        (await reads.focus_faces(session, project, [photo_key])).get(photo_key, []) if shown else []
    )
    subject = (await reads.main_subjects(session, project, [photo_key])).get(photo_key)
    boxes = main_faces(faces)
    subject_box = None if subject is None else subject.box
    judged = judged_boxes(grid, boxes, subject_box)
    regions = []
    if judged is not None:
        code, found = judged
        for place, box in enumerate(found, start=1):
            if code == 'faces_soft':
                regions.append(FocusRegion(kind='face', box=list(box), label=f'Face {place}'))
            else:
                name = (
                    MAIN_SUBJECT
                    if not subject or not subject.class_name
                    else f'{MAIN_SUBJECT}: {subject.class_name}'
                )
                regions.append(FocusRegion(kind='subject', box=list(box), label=name))
    blur_max = await culling_profile.blur_limit(session, project)
    cause = None if not blur_max else blur_cause(grid, boxes, subject_box, blur_max)
    return FocusMap(
        cols=grid.cols,
        rows=grid.rows,
        cells=list(grid.cells),
        regions=regions,
        cause=None if cause is None else FocusCause(code=cause.code, sentence=cause.sentence),
        legend=LEGEND,
    )
