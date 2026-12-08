"""Tasks of the library's people service: thin registrations over ``services/face_identity``."""

from __future__ import annotations

from typing import Any

from src.services.face_identity import assignment, grouping
from src.services.library.people import face_thumbs
from src.tasks.runtime.register import register_job


async def _frame_engine() -> Any:
    """The image engine's pool for this job's event loop (a gRPC channel belongs to the loop that opened
    it); the runtime closes it with the job. The face tiles are cut through it, every photo of the run."""
    from src.clients.frame_engine import open_pool

    return await open_pool(pool_size=1, max_concurrent=2)


register_job('library_people_group', grouping.run_group_job)
register_job('library_people_assign', assignment.run_assign_job)
register_job(
    'library_face_thumbs',
    face_thumbs.run_job,
    client_factories={face_thumbs.ENGINE_CLIENT: _frame_engine},
)
