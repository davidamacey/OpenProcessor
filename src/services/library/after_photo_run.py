"""What follows a photo run of a library, whoever sent the photos: a folder run (``bulk_ingest_run``) or a phone's
uploads (``phone_upload_process``).

Its videos, GPX files and members are read next, a library with faces and no full grouping run gets one, a library with
no stacks yet gets its first near-duplicate build, a library that reads the names files gave faces applies them, the
video inside each new motion photo becomes its clip, a library with meanings on and photos waiting gets its meanings
build (so a photo that arrived by day reaches the albums and memories without the night's build), a library that reads
plates gets its plate pass, and a library with no statistics snapshot or health check yet gets the first of each. Each
job walks its own work list, so a start that meets a live one loses nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.services.library import first_reports, plate_job, stack_chain
from src.services.library.meanings import chain as meanings_chain
from src.services.library.metadata import chain as metadata_chain, face_regions, motion_photos
from src.services.library.people import chain as people_chain


if TYPE_CHECKING:
    import uuid

logger = get_logger(__name__)


async def start_follow_ups(project_id: uuid.UUID, run_id: uuid.UUID) -> None:
    """Start each job of the module text for the finished run ``run_id``. A start that fails does not fail the run: the
    ticks start the first two and the meanings build again, and the next run's end the others."""
    for name, start in (
        ('library_metadata_scan', metadata_chain.start_after_run),
        ('library_people_group', people_chain.start_after_run),
        ('near_dup_score', stack_chain.start_after_run),
        ('library_face_regions', face_regions.start_after_run),
        ('library_motion_photos', motion_photos.start_after_run),
        ('library_meanings_build', meanings_chain.start_after_run),
        ('library_plates', plate_job.start_after_run),
        ('library_first_reports', first_reports.start_after_run),
    ):
        try:
            await start(project_id, run_id)
        except (RequestRejectedError, SQLAlchemyError, OSError) as exc:
            logger.warning('library_chain_not_started', job=name, run=str(run_id), error=str(exc))


__all__ = ['start_follow_ups']
