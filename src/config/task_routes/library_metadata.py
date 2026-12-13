"""Task routes of the library's metadata jobs."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_metadata.edit': TaskQueues.LIBRARY,
    'op.library_metadata.gpx_geotag': TaskQueues.LIBRARY,
    'op.library_metadata.keyword_import': TaskQueues.LIBRARY,
    'op.library_metadata.camera_clock_apply': TaskQueues.LIBRARY,
    'op.library_metadata.report': TaskQueues.LIBRARY,
    'op.library_metadata.face_regions': TaskQueues.LIBRARY,
    'op.library_metadata.motion_photos': TaskQueues.LIBRARY,
}
