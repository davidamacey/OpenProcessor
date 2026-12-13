"""What the photo viewer and the compare view are served about where to look in a photo and which pictures to load.

``levels_of`` is the picture pyramid of one photo (:mod:`src.domain.picture_levels` says which levels, this module
puts the served paths on them). ``focus_of`` reads the faces and the main detection of a few photos in two
statements and hands them to the pure :func:`~src.domain.focus_targets.focus_targets`. Whether faces are shown is the
caller's decision, made once from the privacy styles (:func:`faces_are_shown`): a covered or switched-off face is
never read here, so it cannot be a target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import library_focus_reads as reads
from src.domain.focus_targets import focus_targets, shown_faces
from src.domain.picture_levels import picture_levels
from src.schemas.curation.library_photo_detail import FocusTarget, ImageLevel
from src.services.curation.image_facts import level_url, preview_url
from src.services.library import settings
from src.services.library.people.face_switch import faces_on


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.redaction_track import Kind, Style


async def faces_are_shown(
    session: AsyncSession, project: uuid.UUID, styles: Mapping[Kind, Style]
) -> bool:
    """Whether a face of the project may be a place to look: faces are on for the library and the in-app action of
    faces is ``show`` (``styles`` is the answer of ``surface_styles``, which holds no ``face`` then)."""
    return 'face' not in styles and faces_on(await settings.read_values(session, project))


def levels_of(prefix: str, image_id: str, key: str, width: int, height: int) -> list[ImageLevel]:
    """The picture pyramid of a photo, smallest first, with the cache key of its content on every path."""
    return [
        ImageLevel(
            url=preview_url(prefix, image_id, key)
            if level.max_dim is None
            else level_url(prefix, image_id, level.max_dim, key),
            width=level.width,
            height=level.height,
        )
        for level in picture_levels(width, height)
    ]


@dataclass(frozen=True)
class Focus:
    """Where to look in one photo, and how sharp its sharpest shown face is (``None``: no face is shown)."""

    targets: list[FocusTarget]
    face_sharpness: float | None


async def focus_of(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    faces_shown: bool,
) -> dict[int, Focus]:
    """The focus of each photo asked about (a key is always in the answer); no face is read while
    ``faces_shown`` is false."""
    faces = await reads.focus_faces(session, project, photo_keys) if faces_shown else {}
    subjects = await reads.main_subjects(session, project, photo_keys)
    found: dict[int, Focus] = {}
    for key in photo_keys:
        mine = faces.get(key, [])
        found[key] = Focus(
            targets=[
                FocusTarget(kind=t.kind, box=list(t.box), label=t.label)
                for t in focus_targets(mine, subjects.get(key), faces_shown=faces_shown)
            ],
            face_sharpness=next((f.sharpness for f in shown_faces(mine)), None),
        )
    return found
