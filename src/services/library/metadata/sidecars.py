"""The export of XMP sidecars: the route's start and the job ``library_sidecar_export``.

A person exports what they changed (times, places, keywords, titles, captions) as ``.xmp`` files other
photo software reads. The originals are never touched, and nothing is written beside them: the files
are made by ExifTool in the Rust front (call ``sidecar``, never a hand-written serializer) and kept
under the project's derived folder, ``sidecars/<root name>/<relative path>.xmp`` (the one key rule,
:func:`~src.domain.sidecar_tags.sidecar_key`, the erasure runner removes them by). The destination
``beside_original`` is refused (409 ``sidecars_beside_disabled``): sources are read-only.

With no selection the job walks every *edited* photo: one with a live capture-time, position, title or
caption correction of an operation, or a keyword a person put on it (``library_sidecars.edited_photo_keys``).
With the library setting ``face_regions_export`` on, the walk also takes the photos that hold a confirmed,
named face, and each sidecar gets those faces as one Metadata Working Group region list
(:func:`~src.domain.face_regions.export_regions`). A selection exports exactly the photos it names.
Sidecars are for photos: a video id of a selection
counts as missing (:mod:`~src.services.library.metadata.selection`). A photo of the upload folder of a
store or one in the trash has no sidecar and is counted skipped, as is one with nothing to say.

The job is pausable and resumable: it works in lists of :data:`CHUNK` photos, one call of the front per
list, and checkpoints the last photo key after each, so a resumed delivery starts after it. A written
sidecar is overwritten by the next export, so a repeated list is harmless.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import SidecarItem, get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.db.repos import (
    face_regions as faces_repo,
    library_metadata as metadata_repo,
    library_sidecars as repo,
)
from src.db.repos.projects import get_by_id
from src.db.session import project_tx
from src.domain.face_regions import export_regions
from src.domain.sidecar_tags import NotASourceKeyError, sidecar_key, sidecar_tags, tags_wire
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_metadata import MediaSelection, SidecarExportRequest
from src.services.curation.location_policy_store import read_location_policy
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import query
from src.services.library.metadata import selection
from src.services.library.settings import read_values
from src.services.rejections import rejection
from src.tasks.runtime.context import JobResult, Paused


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_sidecar_export'
CHUNK: Final = 512
"""Photos per call of the front (its limit per call)."""


def build_items(
    project_key: int,
    rows: Sequence[repo.SidecarRow],
    keyword_paths: Mapping[int, Sequence[str]],
    policy: str,
    origin: str,
    regions: Mapping[int, Mapping[str, Any]] | None = None,
) -> tuple[list[SidecarItem], int]:
    """The items of the photos that have a sidecar to write, and how many of ``rows`` do not (the
    photo is not in a source folder, or has no value to write). ``origin`` is the library's public
    id, written into every sidecar so the library that imports it elsewhere knows whose it is. ``regions``
    holds the MWG region structure of the photos that have named faces (only with the export on)."""
    items: list[SidecarItem] = []
    for row in rows:
        try:
            destination = sidecar_key(project_key, row.storage_key)
        except NotASourceKeyError:
            continue
        tags = sidecar_tags(
            taken_local=row.taken_local,
            taken_utc=row.taken_utc,
            lat=row.lat,
            lon=row.lon,
            altitude_m=row.altitude_m,
            title=row.title,
            caption=row.caption,
            keyword_paths=keyword_paths.get(row.photo_key, ()),
            location_policy=policy,
            origin=origin,
            region_info=None if regions is None else regions.get(row.photo_key),
        )
        if tags:
            items.append(SidecarItem(row.storage_key, destination, tags_wire(tags)))
    return items, len(rows) - len(items)


async def start_export(
    session: AsyncSession, project: uuid.UUID, body: SidecarExportRequest
) -> JobRefWire:
    """Queue the export; ``session`` has no transaction open. 409 ``sidecars_beside_disabled`` for
    ``beside_original``; 409 ``job_busy`` while another export of the project runs."""
    if body.destination != 'mirror':
        raise rejection(
            409,
            'sidecars_beside_disabled',
            'sidecars are written under the library, never beside an original: sources are read-only',
        )
    async with project_tx(session, project):
        watermark = await query.selection_watermark(session, project)
    started = await start_job(
        session,
        JOB_KIND,
        project,
        params={
            'selection': None if body.selection is None else body.selection.model_dump(mode='json'),
            'max_key': watermark,
        },
    )
    return JobRefWire(
        kind=JOB_KIND,
        kind_label='XMP sidecar export',
        id=str(started.job.id),
        label='Export XMP sidecars',
    )


@dataclass
class _State:
    after: int = 0
    written: int = 0
    skipped: int = 0
    failed: int = 0

    @classmethod
    def restore(cls, saved: Mapping[str, Any]) -> _State:
        return cls(**{k: int(saved.get(k, 0)) for k in ('after', 'written', 'skipped', 'failed')})

    def cursor(self) -> dict[str, Any]:
        return {
            'after': self.after,
            'written': self.written,
            'skipped': self.skipped,
            'failed': self.failed,
        }

    def tally(self) -> dict[str, Any]:
        return {'written': self.written, 'skipped': self.skipped, 'failed': self.failed}


async def _chunk(
    session: AsyncSession,
    project: uuid.UUID,
    named: Sequence[int] | None,
    after: int,
    max_key: int | None,
    *,
    with_faces: bool = False,
) -> list[int]:
    """The next list of photo keys above ``after``: the selection's, or the edited ones (and, with
    ``with_faces``, the ones that hold a named confirmed face); none past the watermark the job
    started with."""
    if named is None:
        found = await repo.edited_photo_keys(session, project, after, CHUNK)
        if with_faces:
            more = await faces_repo.named_photo_keys(session, project, after, CHUNK)
            found = sorted({*found, *more})[:CHUNK]
    else:
        start = bisect_right(named, after)
        found = list(named[start : start + CHUNK])
    return [k for k in found if max_key is None or k <= max_key]


async def _regions(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, Mapping[str, Any]]:
    """The MWG region structure of each photo of ``keys`` that has a named, confirmed face."""
    faces = await faces_repo.named_faces(session, project, keys)
    sizes = await faces_repo.photo_sizes(session, project, list(faces))
    out: dict[int, Mapping[str, Any]] = {}
    for key, named in faces.items():
        width, height, frame = sizes[key]
        info = export_regions(named, width=width, height=height, frame=frame)
        if info is not None:
            out[key] = info
    return out


async def _named_keys(
    ctx: JobContext, project: uuid.UUID, params: Mapping[str, Any]
) -> list[int] | None:
    if params.get('selection') is None:
        return None
    target = selection.target_of(
        MediaSelection.model_validate(params['selection']), max_key=params.get('max_key')
    )
    async with ctx.session() as session:
        keys, _missing = await selection.resolve_media(session, project, target)
    return keys


async def run_job(ctx: JobContext) -> JobResult | Paused:
    """``library_sidecar_export``: a sidecar for every photo of the export, in lists of 512."""
    state = _State.restore(ctx.resume_from or {})
    client = get_photo_path_client()
    async with bound_job_project(ctx) as project:
        policy, _revision = await read_location_policy(fresh=True)
        named = await _named_keys(ctx, project, ctx.params)
        async with ctx.session() as session:
            record = await get_by_id(session, project)
            with_faces = (await read_values(session, project)).face_regions_export
        if record is None:
            msg = f'project {project} is gone'
            raise LookupError(msg)
        while True:
            if ctx.cancelled():
                return JobResult({'cancelled': True, **state.tally()})
            if ctx.paused():
                return Paused()
            async with ctx.session() as session:
                keys = await _chunk(
                    session,
                    project,
                    named,
                    state.after,
                    ctx.params.get('max_key'),
                    with_faces=with_faces,
                )
                if not keys:
                    break
                rows = await repo.sidecar_rows(session, keys)
                paths = await metadata_repo.keyword_paths(session, project, keys)
                regions = await _regions(session, project, keys) if with_faces else None
            items, skipped = build_items(
                record.lock_key, rows, paths, policy, str(project), regions
            )
            results = await client.sidecar(record.lock_key, items) if items else []
            failed = sum(isinstance(r, PhotoPathError) for r in results)
            state.written += len(results) - failed
            state.failed += failed
            state.skipped += skipped + len(keys) - len(rows)
            state.after = keys[-1]
            await ctx.checkpoint(state.cursor())
            await ctx.progress(
                state.written + state.failed + state.skipped, None, None, state.tally()
            )
    return JobResult(state.tally(), with_errors=state.failed > 0)
