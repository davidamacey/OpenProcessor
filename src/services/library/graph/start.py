"""Starting the graph build of scope ``people`` when the persons its people stages read changed.

The stages of :data:`~src.services.library.graph.stages.PEOPLE_STAGES` (presence, co-presence, groups) read which
person each face belongs to. A grouping run that changed memberships, a merge, a split and a yes, a no or a move of
faces change that; a name does not (the graph reads names when it serves a fact). The events job starts its own
build (scope ``full``) only when an event's photos changed, so a full events rebuild that finds the same events
does not stand in for this start.

A start while a graph build is live is refused as busy (the exclusive group ``library_graph``): the live build may
have read the persons before the change, and the nightly build (local hour 2) reads them again. A start that fails
does not fail the change, which is committed before it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.services.library.graph.job import JOB_KIND
from src.services.library.graph.stages import PEOPLE
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import uuid

logger = get_logger(__name__)


async def start_people_build(
    project_id: uuid.UUID,
    key: str,
    *,
    requested_by: str,
    parent_job_id: uuid.UUID | None = None,
) -> bool:
    """Start the graph build of scope ``people`` for the change named by ``key`` (a job or an operation id, so a
    message delivered twice starts one build); ``True`` when a job was started."""
    try:
        return await start_job_or_busy(
            project_id,
            JOB_KIND,
            f'{JOB_KIND}:people:{key}',
            params={'scope': PEOPLE},
            requested_by=requested_by,
            parent_job_id=parent_job_id,
        )
    except (RequestRejectedError, SQLAlchemyError, OSError) as exc:
        logger.warning('graph_people_build_not_started', change=key, error=str(exc))
        return False
