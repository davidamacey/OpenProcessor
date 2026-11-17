"""Run landed or kept photo files through the ingest pipeline.

:func:`ingest_landed` is the one flow for photos that are already files on a mounted folder (an
upload the Rust front landed and kept, an object fetched into the landing folder): the batch
ingest on the files, then the one index refresh of the call and the open-vocabulary scheduling.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.services.curation.open_vocab_ingest import schedule_open_vocab_after_ingest


if TYPE_CHECKING:
    from collections.abc import Sequence

    from opensearchpy import AsyncOpenSearch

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
) -> BatchIngestResult:
    """Ingest landed or kept files (one result per file, in order), then refresh the indexes once
    and schedule the open-vocabulary pass for the new photos. ``image_paths`` are the paths stored
    on the images documents (``key_path(file.key)`` for a kept original); ``identifiers`` are the
    caller's names for the photos, recorded as ``source_identifier``."""
    result = await service.ingest_batch(
        files,
        image_paths,
        source=source,
        source_identifiers=list(identifiers),
        ingest_run_id=run_id,
    )
    if files:
        await _after_ingest(service.opensearch, service, result)
    return result


async def _after_ingest(
    opensearch: AsyncOpenSearch, service: CurationIngestService, result: BatchIngestResult
) -> None:
    # A person waits for this answer and then reads the library: the one refresh of the call
    # (``ingest_batch`` refreshes nothing).
    await service.refresh_indexes()
    await schedule_open_vocab_after_ingest(
        opensearch,
        [r.image_id for r in result.results if r.status == 'success' and r.image_id],
    )
