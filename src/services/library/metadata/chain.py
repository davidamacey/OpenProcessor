"""Start the ``library_metadata_scan`` job: after a folder source's photo run and on the beat.

The photo pass of a library (``bulk_ingest_run``) takes photos only; the videos, GPX files and
members of a source are read by ``library_metadata_scan``. It starts

* when a library's run ends (:func:`start_after_run`): the idempotency key is the run's job id, so a
  redelivered run starts one scan, and the run is its parent;
* on the hourly source-scan tick (:func:`start_on_tick`), which also finds media added to a folder
  that holds no new photo and starts the scan again when a start after a run was refused.

A start is refused with ``job_busy`` while a scan of the project is live; that scan walks the folders
again and skips what is stored and unchanged, so nothing is lost. Start-up errors other than
``job_busy`` propagate to the caller.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project
from src.services.curation.bulk_ingest.sources import list_sources
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import uuid

    from src.config.projects import ProjectRecord

KIND = 'library_metadata_scan'
REQUESTER = 'library-metadata-chain'


async def library_has_folder_source(record: ProjectRecord) -> bool:
    """``True`` for a library project with a folder source (the project is bound by the caller)."""
    if record.kind != 'library':
        return False
    return any(s.backend == 'folder' for s in await list_sources())


async def start_after_run(project_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    """Start the metadata scan after the photo run ``run_id`` of the bound project ended; ``True``
    when a job was started."""
    if not await library_has_folder_source(current_project().record):
        return False
    return await start_job_or_busy(
        project_id,
        KIND,
        f'{KIND}:run:{run_id}',
        requested_by=REQUESTER,
        parent_job_id=run_id,
    )


async def start_on_tick(project_id: uuid.UUID, slug: str, slot: int) -> bool:
    """Start the metadata scan of a library that passed :func:`library_has_folder_source`."""
    return await start_job_or_busy(project_id, KIND, f'{KIND}:{slug}:{slot}')
