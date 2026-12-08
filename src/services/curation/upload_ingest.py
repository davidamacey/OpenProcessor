"""Run landed or kept photo files through the ingest pipeline.

:func:`ingest_landed` is the one flow for photos that are already files on a mounted folder (an
upload the Rust front landed and kept, an object fetched into the landing folder): the batch
ingest on the files. The open-vocabulary pass after ingest returns on the record with lane S8d.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.services.config_store.bound_project import bound_project_id
from src.services.library.erased_originals import readd


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.content_ref import PhotoFile
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_models import BatchIngestResult


async def ingest_landed(
    service: CurationIngestService,
    files: Sequence[PhotoFile],
    *,
    image_paths: Sequence[str],
    source: str,
    identifiers: Sequence[str | None],
    run_id: str | None,
    client_metadata: list[dict[str, Any] | None] | None = None,
) -> BatchIngestResult:
    """Ingest landed or kept files (one result per file, in order). ``image_paths`` are what each
    result echoes; ``identifiers`` are the caller's names for the photos, recorded as
    ``source_identifier``; ``client_metadata`` is what each photo's client sent with it. A landed file is
    added on purpose, so its content's tombstone (an earlier erase from a source folder, owner ruling
    M13) is cleared first."""
    await readd(await bound_project_id(), [f.content.sha256 for f in files])
    return await service.ingest_batch(
        files,
        image_paths,
        source=source,
        source_identifiers=list(identifiers),
        ingest_run_id=run_id,
        client_metadata=client_metadata,
    )
