"""The detector choice an export is cut with: one resolution per export, shared by every read.

An export, its preview, the readiness counts and the training preflight all select the objects
whose box is not from a detector the person switched off. The choice is the project's saved one
(:func:`~src.db.repos.training_set.read_choice`, never cached) or, for one export, the request's
own ``excluded_detectors``; either way it is resolved to analyser ids once and the same ids go to
the manifest and to every count, so one export holds one choice.

Fail closed: a stored choice that does not parse raises ``TrainingChoiceInvalidError`` out of
here, and the export, the status and the counts refuse. Nothing falls back to "every detector".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos.analysers import detector_analyser_ids
from src.db.repos.training_set import detectors_with_counts, read_choice
from src.domain.detector_ids import detector_id
from src.domain.list_totals import TOTAL_CAP
from src.domain.training_choice import detector_ref
from src.services.curation.training_set import UnknownDetectorError


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class ExportChoice:
    """The detectors switched off for one export: their served ``ids`` (recorded in the export's
    manifest) and every analyser id they mean (what the statements compare against)."""

    ids: tuple[str, ...]
    analyser_ids: tuple[int, ...]


async def resolve_export_choice(
    session: AsyncSession, project_id: uuid.UUID, override: Sequence[str] | None
) -> ExportChoice:
    """The choice an export uses; ``session`` is inside the caller's ``project_tx``.

    ``override`` (the request's ``excluded_detectors``) wins for one request; an id that names no
    detector analyser is :class:`UnknownDetectorError`. With ``None`` the saved choice is used,
    and a saved id with no analyser excludes nothing (no object can carry it).
    """
    if override is None:
        refs = (await read_choice(session, project_id)).excluded
    else:
        refs = tuple({ref.id: ref for ref in map(detector_ref, override)}.values())
    found = await detector_analyser_ids(session, refs)
    if override is not None:
        unknown = [ref.id for ref in refs if ref.id not in found]
        if unknown:
            known = await detectors_with_counts(session, project_id, TOTAL_CAP)
            raise UnknownDetectorError(unknown, [detector_id(d.name, d.version) for d in known])
    return ExportChoice(
        tuple(sorted(ref.id for ref in refs)),
        tuple(sorted({a for ids in found.values() for a in ids})),
    )


__all__ = ['ExportChoice', 'resolve_export_choice']
