"""Task routes of the library's people service."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.library_people.group': TaskQueues.LIBRARY,
    'op.library_people.assign': TaskQueues.LIBRARY,
    'op.library_people.face_thumbs': TaskQueues.LIBRARY,
}
