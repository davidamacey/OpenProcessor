"""The ``library_health`` job: read the folder sources, then run the checks.

"Check now" and the nightly run must tell a person about every file problem of the library, so the job starts
with the source scan step (:func:`source_scan.scan_sources`: the files no photo holds, the photos with no file,
the folders that are not connected) and goes on with the checks of :mod:`health_report`. Nothing is reported
differently from the hourly ``library_source_scan`` job: it is the same step over the same folder sources.

A front that is down or does not resolve (a stack restart) is waited out for a bounded time (``front_outage``).

The two kinds share one exclusive group (``src/config/job_kinds/library_health.py``), so the database never holds
two active scans of a library: while this job runs the hourly scan answers busy, and the other way round.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.clients.photo_path import get_photo_path_client
from src.services.curation.bulk_ingest.sources import list_sources
from src.services.jobs.bound import bound_job_project
from src.services.jobs.front_outage import through_front_outage
from src.services.library import health_report, source_scan


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext, JobResult


async def run(ctx: JobContext) -> JobResult:
    """``library_health``: the scan step of the library's folder sources, then the checks."""
    async with bound_job_project(ctx) as project:
        sources = [s for s in await list_sources() if s.backend == 'folder']
        scanned = await through_front_outage(
            lambda: source_scan.scan_sources(ctx, get_photo_path_client(), project, sources)
        )
        if scanned.result is not None and scanned.result.get('cancelled'):
            return scanned
        return await through_front_outage(lambda: health_report.check_project(ctx, project))
