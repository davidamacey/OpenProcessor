"""Import what an OpenProcessor sidecar carried into the library that is ingesting its photo.

A sidecar OpenProcessor exported holds a person's edits (time, place, title, caption, keywords). The
capture reader returns them apart from the file's own values (``CaptureMetadata.exported_edits``);
this turns them into claims of the ``import`` actor in one operation (``sidecar_import``) and the
keywords into keyword tags (``keyword_tag``). Only the ingest of a *new* photo calls it, so a library
never re-reads the sidecar of a photo it already holds, and a sidecar that names this very library
(its own export, copied back beside a source) is ignored: edits travel to another library, never back.
Nothing is written to a source folder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain.claim_builders_sidecar_import import exported_edit_claims
from src.services.library.metadata import edits as edits_service, keywords


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft

KIND = 'sidecar_import'


@dataclass(frozen=True)
class ImportOutcome:
    """What an import did: photos with claims written, photos skipped as this library's own export."""

    imported: int
    own_export: int


def foreign_edits(
    project: uuid.UUID, edits: Mapping[int, Mapping[str, Any]]
) -> dict[int, Mapping[str, Any]]:
    """The edits of the sidecars another library exported: the ones that do not name ``project``."""
    return {key: found for key, found in edits.items() if found.get('origin') != str(project)}


def keyword_groups(edits: Mapping[int, Mapping[str, Any]]) -> dict[tuple[str, ...], list[int]]:
    """The photos that carry each distinct set of keyword paths (a tag is one act per set)."""
    groups: dict[tuple[str, ...], list[int]] = {}
    for key, found in sorted(edits.items()):
        paths = tuple(found.get('keywords') or ())
        if paths:
            groups.setdefault(paths, []).append(key)
    return groups


def _claims(
    loaded: Mapping[int, Mapping[str, Any]], page: Sequence[int], op_id: str
) -> list[ClaimDraft]:
    return [
        draft
        for key in page
        if key in loaded
        for draft in exported_edit_claims(key, loaded[key], op_id=op_id)
    ]


async def import_exported_edits(
    project: uuid.UUID, edits: Mapping[int, Mapping[str, Any]]
) -> ImportOutcome:
    """Write the claims and keyword tags of the photos of ``edits`` (photo key to the reader's block),
    each in its own transactions. Idempotent per operation: a replayed act appends nothing twice."""
    foreign = foreign_edits(project, edits)
    own = len(edits) - len(foreign)
    if not foreign:
        return ImportOutcome(0, own)

    async def load(_session: AsyncSession, _page: list[int]) -> Mapping[int, Mapping[str, Any]]:
        return foreign

    await edits_service.run_photo_edit(
        project,
        kind=KIND,
        params={'n_photos': len(foreign)},
        photo_keys=sorted(foreign),
        build_for=edits_service.paged_builder_for(sorted(foreign), load, _claims),
    )
    for paths, photo_keys in keyword_groups(foreign).items():
        await keywords.tag_photos(project, photo_keys, add=paths, remove=[])
    return ImportOutcome(len(foreign), own)
