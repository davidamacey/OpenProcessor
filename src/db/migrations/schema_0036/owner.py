"""The install owner: one ``users`` row and a membership of it in every project that exists.

The row is ``pending`` with no email and no credential: the first sign-in sets one (a setup link, INTERFACE
section 6), so the revision creates no default account and no default password. Every existing project, the
built-in library included, gets the owner as its one ``owner`` member, so nothing that existed is lost. On an
empty database the row is made the same way and the built-in library made at first start gets its member
then. Nothing is copied or moved: the seam columns that name people were all NULL.
"""

from __future__ import annotations

from alembic import op


UPSERT_OWNER = (
    "INSERT INTO users (role, is_owner, state) VALUES ('admin', true, 'pending') "
    'ON CONFLICT DO NOTHING'
)
MEMBER_EVERY_PROJECT = (
    'INSERT INTO project_members (project_id, user_key, role) '
    "SELECT p.id, u.user_key, 'owner' FROM projects p CROSS JOIN users u WHERE u.is_owner "
    'ON CONFLICT DO NOTHING'
)


def create_owner() -> None:
    op.execute(UPSERT_OWNER)
    op.execute(MEMBER_EVERY_PROJECT)
