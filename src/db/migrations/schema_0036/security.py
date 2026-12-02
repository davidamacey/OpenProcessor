"""Row security of the account tables, the owner of the definer functions, and who may execute them.

Every table is ``ENABLE`` and ``FORCE`` row level security (PostgreSQL 18, CREATE POLICY and Row Security
Policies: https://www.postgresql.org/docs/18/sql-createpolicy.html,
https://www.postgresql.org/docs/18/ddl-rowsecurity.html), written as ``schema_0010.security.create_policies``
writes the project tables: the function calls sit in ``(SELECT ...)`` so each runs once per statement.

A person's credential rows are visible to that person alone. The deployment-wide branch needs the *system*
actor as well (``op_actor_is_system()``): a person's request that opens a deployment transaction for a
project list never sees another person's sessions, passkeys or keys. The admin and credential services read
them as the system (INTERFACE section 4, review finding F2).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0036 import functions, tables


SYSTEM_IN_DEPLOYMENT = '(SELECT op_scope_is_deployment() AND op_actor_is_system())'
OWN_ROW = f'{SYSTEM_IN_DEPLOYMENT} OR user_key = (SELECT op_scope_user())'
MEMBERS = (
    '(SELECT op_scope_is_deployment()) OR user_key = (SELECT op_scope_user()) '
    'OR project_id = (SELECT op_scope_project())'
)
AUDIT_READ = f'{SYSTEM_IN_DEPLOYMENT} OR subject_user_key = (SELECT op_scope_user())'
AUDIT_WRITE = '(SELECT op_scope_is_deployment() OR op_scope_project() IS NOT NULL)'
"""Any bound scope may append: ``op_scope_project()`` raises ``scope_not_set`` when nothing is bound."""


def _enable(table: str) -> None:
    op.execute(f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY')
    op.execute(f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY')


def create_policies() -> None:
    for table in tables.USER_POLICY_TABLES:
        _enable(table)
        op.execute(
            f'CREATE POLICY p_{table}_user ON {table} FOR ALL '
            f'USING ({OWN_ROW}) WITH CHECK ({OWN_ROW})'
        )
    _enable('project_members')
    op.execute(
        'CREATE POLICY p_project_members_scope ON project_members FOR ALL '
        f'USING ({MEMBERS}) WITH CHECK ({MEMBERS})'
    )
    _enable('audit_events')
    op.execute(f'CREATE POLICY p_audit_events_read ON audit_events FOR SELECT USING ({AUDIT_READ})')
    op.execute(
        f'CREATE POLICY p_audit_events_insert ON audit_events FOR INSERT WITH CHECK ({AUDIT_WRITE})'
    )


def revoke_public_execute() -> None:
    """A new function is executable by ``PUBLIC`` unless revoked (CREATE FUNCTION, security notes)."""
    for signature in functions.DEFINER_SIGNATURES:
        op.execute(f'REVOKE EXECUTE ON FUNCTION {signature} FROM PUBLIC')
