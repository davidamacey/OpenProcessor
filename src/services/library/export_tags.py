"""What a file that leaves the app may say about people and its owner: the reads behind the tags of exported copies and
sidecars (plan 17 section 9, plan 15 section 4.10).

One read per job (:func:`read_context`) gets the three things that do not change from photo to photo: the library's face
switch, the ``exports`` faces action of the privacy settings and the export template. One read per chunk
(:func:`read_people`) gets the names and face regions of the photos of the chunk, and only when the rules allow them:
face recognition on, the ``exports`` faces action ``show``, and a location choice other than ``strip``
(:func:`~src.domain.sidecar_tags.people_may_be_written`); otherwise nothing is read and nothing is written. Face
regions additionally need the library setting ``face_regions_export``. A plate is never read here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.repos import face_regions as faces_repo, privacy_policies
from src.domain.face_regions import export_regions
from src.domain.privacy_display import PrivacyValues
from src.domain.redaction import outbound_action
from src.domain.sidecar_tags import ExportTemplate, people_may_be_written
from src.services.library import export_template, settings
from src.services.library.people.face_switch import faces_on


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class ExportContext:
    """What one export job reads once."""

    faces_on: bool
    faces_action: str
    """The ``exports`` action of the privacy settings for faces: ``show``, ``blur`` or ``hide``."""
    face_regions_export: bool
    template: ExportTemplate = field(default_factory=ExportTemplate)

    def people_allowed(self, choice: str) -> bool:
        """Whether a copy made under the location ``choice`` may name the people in it."""
        return people_may_be_written(
            faces_on=self.faces_on, faces_action=self.faces_action, choice=choice
        )


@dataclass(frozen=True)
class People:
    """The names and the MWG region structure of the named faces, by photo key."""

    names: Mapping[int, Sequence[str]] = field(default_factory=dict)
    regions: Mapping[int, Mapping[str, Any]] = field(default_factory=dict)


async def read_context(session: AsyncSession, project: uuid.UUID) -> ExportContext:
    """The context of an export job (inside ``project_tx``).

    Raises:
        PrivacyRowError: a stored privacy action is not one of the three; nothing is guessed.
        StoredTemplateError: the stored export template no longer fits its model.
    """
    row = await privacy_policies.read_policy(session, project)
    actions = PrivacyValues() if row is None else row.actions
    library = await settings.read_values(session, project)
    template = await export_template.load(session, project)
    return ExportContext(
        faces_on=faces_on(library),
        faces_action=outbound_action(actions, 'face', 'exports'),
        face_regions_export=library.face_regions_export,
        template=template.texts,
    )


async def read_people(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    context: ExportContext,
    choice: str,
) -> People:
    """The names (and, with ``face_regions_export``, the regions) of the confirmed, named faces of the photos; empty
    when the rules do not allow people in a copy made under ``choice``. Two set reads, never one per photo."""
    if not context.people_allowed(choice) or not photo_keys:
        return People()
    faces = await faces_repo.named_faces(session, project, photo_keys)
    names = {key: sorted({name for name, _box in named}) for key, named in faces.items()}
    if not context.face_regions_export:
        return People(names)
    sizes = await faces_repo.photo_sizes(session, project, list(faces))
    regions: dict[int, Mapping[str, Any]] = {}
    for key, named in faces.items():
        width, height, frame = sizes[key]
        info = export_regions(named, width=width, height=height, frame=frame)
        if info is not None:
            regions[key] = info
    return People(names, regions)
