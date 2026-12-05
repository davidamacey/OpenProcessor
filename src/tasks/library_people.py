"""Tasks of the library's people service: thin registrations over ``services/face_identity``."""

from __future__ import annotations

from src.services.face_identity import assignment, grouping
from src.services.library.people import face_thumbs
from src.tasks.runtime.register import register_job


register_job('library_people_group', grouping.run_group_job)
register_job('library_people_assign', assignment.run_assign_job)
register_job('library_face_thumbs', face_thumbs.run_job)
