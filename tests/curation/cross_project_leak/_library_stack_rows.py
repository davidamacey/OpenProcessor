"""A stack and the revisions the library world's edit routes are made against.

The stack holds the world's third and fourth photos in a current image run, so the stack routes answer a
real group; the first two are the memory's and the last two are the ones ``POST {L}/stacks`` joins.
"""

from __future__ import annotations

import uuid
from typing import Any

from curation.cross_project_leak._pg_rows import seed_stack


STACK_FIRST = 2
"""The position in the world's photos of the first of the two a stack holds."""


def seed_library_stack(conn: Any, project: uuid.UUID, keys: list[int]) -> tuple[str, int, int]:
    """Write the stack and read the revisions an edit is made against: the stack's group id (its lineage),
    the stack's revision (the sum of its photos' revisions, which only a claim on one of them moves) and
    the library settings' revision."""
    members = keys[STACK_FIRST : STACK_FIRST + 2]
    lineage = uuid.uuid4()
    seed_stack(conn, project, lineage, members)
    stack_revision = conn.execute(
        'SELECT coalesce(sum(revision), 0) FROM photo_state WHERE photo_key = ANY(%s)', (members,)
    ).fetchone()[0]
    stored = conn.execute(
        'SELECT revision FROM project_settings WHERE project_id = %s', (project,)
    ).fetchone()
    return str(lineage), int(stack_revision), 0 if stored is None else int(stored[0])
