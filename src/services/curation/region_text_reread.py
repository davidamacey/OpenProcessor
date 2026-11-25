"""The re-read job (``region_text_reread``): read the boxes of a library again with the profile's
reader.

The region worker owns reading: it reads a box when its item is queued for verification. This job
does not read anything itself. It selects the items of the filter whose region set a person or an
import has not validated, puts them back to ``pending_verification`` in keyset pages of
:data:`src.services.curation.region_requeue.PAGE_SIZE` items (each page one transaction: lock, new
``region_stage`` analyser, one ledger row per photo, refold), and records the pass as a
``region_text_runs`` row of trigger ``reread``. A person's boxes and typed readings are never
touched, and a killed job resumes by selecting again: an item already queued is no longer in the
cohort. The filter never carries text: the route refuses the text fields, so no job row holds a
reading.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config import RegionStatus
from src.db.repos.region_text import finish_run, open_run
from src.db.repos.rerun_reads import RegionCohort
from src.domain.item_filter import ItemFilter
from src.services.curation.identity_text_mode import (
    marks_identity_text,
    project_mode,
    text_admitted,
)
from src.services.curation.item_selection import ItemSelection, selection_where
from src.services.curation.region_requeue import requeue_cohort
from src.services.curation.region_text_vote import mark_votes_stale
from src.services.jobs.bound import bound_job_project
from src.services.record.context import active_region_profile


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext

TEXT_FIELDS = ('region_text', 'item_text')
"""Filter fields that hold a reading; a job row never carries one."""

_COHORT = RegionCohort(
    status=RegionStatus.DETECTED,
    target=RegionStatus.PENDING_VERIFICATION,
    allow_detected=True,
)


def filter_has_text(item_filter: ItemFilter) -> bool:
    """Whether the filter would put a reading into the job's parameters."""
    return any(getattr(item_filter, f) for f in TEXT_FIELDS)


async def run_reread_job(ctx: JobContext) -> dict[str, int]:
    """``region_text_reread``: queue the filter's items for a new read, then close the run."""
    async with bound_job_project(ctx) as project:
        item_filter = ItemFilter.model_validate(ctx.params.get('filter') or {})
        if filter_has_text(item_filter):
            return {'skipped': 1}
        async with ctx.session() as session:
            profile = await active_region_profile(session, project)
            mode = await project_mode(session, project)
            if profile is None or not text_admitted(mode, marked=marks_identity_text(profile)):
                return {'skipped': 1}
            base = await selection_where(session, project, ItemSelection(filter=item_filter))
            reader = profile.text_line_reader_model or profile.ocr_rec_model
            version = profile.text_line_reader_version or profile.ocr_rec_version
            run_id = await open_run(
                session,
                project,
                trigger='reread',
                reader=reader,
                reader_version=version,
                created_by='job',
                job_id=ctx.job_id,
                params={'target': RegionStatus.PENDING_VERIFICATION.value},
            )
        totals = await requeue_cohort(_COHORT, base)
        counts = {'queued': totals.updated, 'skipped': totals.skipped}
        async with ctx.session() as session:
            await finish_run(session, project, run_id, counts)
            if totals.updated:
                await mark_votes_stale(session, project)
    return counts
