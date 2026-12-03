"""Row security of the user tables of revision 0038 (the library tables take ``schema_0010.security``'s policy).

Written as ``schema_0036.security`` writes the account tables: ``ENABLE`` and ``FORCE``, the function calls in
``(SELECT ...)`` so each runs once per statement, and only leakproof operators (``bigint`` equality) in a
qual (PostgreSQL 18, https://www.postgresql.org/docs/18/ddl-rowsecurity.html). The deployment branch needs the
system actor, as chapter 13's own-row policy does, so a person's request that opens a deployment transaction
never sees another person's groups or mail.

* ``user_groups``: the owner's, or the system's.
* ``user_group_members``: read by the member, the group's owner and the system; written by the group's owner and
  the system, so nobody puts themselves into another person's group.
* ``notification_outbox``: read, changed and deleted by the person it is for and the system; any bound scope may
  insert (an event writes a row for another person, the ``audit_events`` pattern), and nobody reads it back.
* ``notification_prefs``: the person's, or the system's.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0036.security import AUDIT_WRITE, SYSTEM_IN_DEPLOYMENT


_USER = '(SELECT op_scope_user())'
_OWN = f'{SYSTEM_IN_DEPLOYMENT} OR user_key = {_USER}'
_OWNER = f'{SYSTEM_IN_DEPLOYMENT} OR owner_user_key = {_USER}'
_OF_GROUP_OWNER = (
    f'{SYSTEM_IN_DEPLOYMENT} OR EXISTS (SELECT 1 FROM user_groups g '  # nosec B608  the parts are this module's constants
    f'WHERE g.group_key = user_group_members.group_key AND g.owner_user_key = {_USER})'
)
_MEMBER_READ = f'{_OF_GROUP_OWNER} OR user_key = {_USER}'

POLICIES: tuple[tuple[str, str, str, str], ...] = (
    # (table, policy name, command, qual): the qual is USING, or WITH CHECK for an INSERT
    ('user_groups', 'p_user_groups_owner', 'ALL', _OWNER),
    ('user_group_members', 'p_user_group_members_read', 'SELECT', _MEMBER_READ),
    ('user_group_members', 'p_user_group_members_insert', 'INSERT', _OF_GROUP_OWNER),
    ('user_group_members', 'p_user_group_members_delete', 'DELETE', _OF_GROUP_OWNER),
    ('notification_outbox', 'p_notification_outbox_read', 'SELECT', _OWN),
    ('notification_outbox', 'p_notification_outbox_update', 'UPDATE', _OWN),
    ('notification_outbox', 'p_notification_outbox_delete', 'DELETE', _OWN),
    ('notification_outbox', 'p_notification_outbox_insert', 'INSERT', AUDIT_WRITE),
    ('notification_prefs', 'p_notification_prefs_user', 'ALL', _OWN),
)


def _statement(table: str, name: str, command: str, qual: str) -> str:
    if command == 'INSERT':
        return f'CREATE POLICY {name} ON {table} FOR INSERT WITH CHECK ({qual})'
    check = f' WITH CHECK ({qual})' if command in ('ALL', 'UPDATE') else ''
    return f'CREATE POLICY {name} ON {table} FOR {command} USING ({qual}){check}'


def create_policies() -> None:
    for table in sorted({p[0] for p in POLICIES}):
        op.execute(f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY')
        op.execute(f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY')
    for policy in POLICIES:
        op.execute(_statement(*policy))
