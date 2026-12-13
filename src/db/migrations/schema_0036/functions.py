"""The functions of revision 0036: the actor readers, ``op_bind_scope`` and the audit log's guard.

Row security is keyed on four transaction-local settings. ``op.scope`` and ``op.project_id`` exist since
revision 0001; ``op.actor_kind`` and ``op.user_key`` are new. Only ``op_bind_scope`` sets them: it checks, once per
transaction, that the actor may act in the scope, so no policy of an existing table changes (a policy reads
the settings per statement; membership is read here, per transaction).

``op_bind_scope`` is ``SECURITY DEFINER`` and owned by the migration (owner) role, which has ``BYPASSRLS``, so it
reads ``users`` and ``project_members`` past their own policies. Every function pins ``search_path = public,
pg_temp`` (PostgreSQL 18, CREATE FUNCTION, "Writing SECURITY DEFINER Functions Safely":
https://www.postgresql.org/docs/18/sql-createfunction.html#SQL-CREATEFUNCTION-SECURITY), and the definer function
loses its default ``EXECUTE`` right for ``PUBLIC``: the application role gets it from ``roles.apply_grants``
(``GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public``), the vector role does not.

``set_config(..., is_local => true)`` lasts to the end of the transaction
(https://www.postgresql.org/docs/18/functions-admin.html#FUNCTIONS-ADMIN-SET).
"""

from __future__ import annotations

from src.db.migrations.schema_0036 import access


SCOPE_USER_SQL = """
CREATE FUNCTION op_scope_user() RETURNS bigint
  LANGUAGE sql STABLE SET search_path = public, pg_temp AS $$
  SELECT nullif(current_setting('op.user_key', true), '')::bigint $$
"""

ACTOR_IS_SYSTEM_SQL = """
CREATE FUNCTION op_actor_is_system() RETURNS boolean
  LANGUAGE sql STABLE SET search_path = public, pg_temp AS $$
  SELECT coalesce(current_setting('op.actor_kind', true) = 'system', false) $$
"""

# A11: the sign-in lookup by email. ``lower(email)`` is not LEAKPROOF, so under the policy of ``users`` the planner
# keeps it below the policy qual and cannot use ``uq_users_email`` (PostgreSQL 18, "Row Security Policies":
# https://www.postgresql.org/docs/18/ddl-rowsecurity.html). The definer function reads the index itself and does
# what the policy does for this read: it answers only the system actor in deployment scope (the policy's first
# branch), so no person can ask whether an email has an account. The caller joins the key (an equality of
# bigint, which is leakproof). The pattern of ``schema_0024/definer_reads.py``. PL/pgSQL, not SQL: the functions
# are made before the tables, and a SQL body is checked against the catalogue when it is created.
USER_KEY_BY_EMAIL_SQL = """
CREATE FUNCTION op_user_key_by_email(wanted text) RETURNS bigint
  LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = public, pg_temp AS $$
BEGIN
  RETURN (SELECT u.user_key FROM users u
          WHERE (SELECT op_scope_is_deployment() AND op_actor_is_system())
            AND lower(u.email) = lower(wanted));
END $$
"""

BIND_USER_BRANCH = """\
  IF actor_kind = 'user' THEN
    SELECT u.is_owner INTO person FROM users u WHERE u.user_key = actor_user AND u.state = 'active';
    IF NOT FOUND THEN
      RAISE EXCEPTION 'user_not_active' USING ERRCODE = 'insufficient_privilege';
    END IF;
    IF scope = 'project' AND NOT EXISTS (
      SELECT 1 FROM projects p
      WHERE p.id = pid
        AND CASE WHEN p.reserved THEN person.is_owner
                 ELSE EXISTS (SELECT 1 FROM project_members m
                              WHERE m.project_id = p.id AND m.user_key = actor_user) END
    ) THEN
      RAISE EXCEPTION 'not_a_member' USING ERRCODE = 'insufficient_privilege';
    END IF;
    bound_user := actor_user::text;
  END IF;
"""
"""The person branch of ``op_bind_scope``: chapter 15's revision (``schema_0038``) builds its own binding from the same text."""

# The rules of INTERFACE section 7. The built-in library (``projects.reserved``) belongs to the install owner,
# who needs no membership row for it: the row is made with the library at first start, after the first bind.
_BIND_SCOPE_TEMPLATE = """
CREATE FUNCTION op_bind_scope(scope text, pid uuid, actor_kind text, actor_user bigint)
  RETURNS void LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path = public, pg_temp AS $$
DECLARE
  bound_user text := '';
  person record;
BEGIN
  IF actor_kind IS DISTINCT FROM 'system' AND (actor_kind IS DISTINCT FROM 'user' OR actor_user IS NULL) THEN
    RAISE EXCEPTION 'actor_not_set' USING ERRCODE = 'insufficient_privilege';
  END IF;
  IF scope IS NULL OR scope NOT IN ('project', 'deployment') THEN
    RAISE EXCEPTION 'scope_not_set' USING ERRCODE = 'insufficient_privilege';
  END IF;
@USER_BRANCH@  PERFORM set_config('op.scope', scope, true),
          set_config('op.project_id', CASE WHEN scope = 'project' THEN coalesce(pid::text, '') ELSE '' END, true),
          set_config('op.actor_kind', actor_kind, true),
          set_config('op.user_key', bound_user, true);
END $$
"""
BIND_SCOPE_SQL = _BIND_SCOPE_TEMPLATE.replace('@USER_BRANCH@', BIND_USER_BRANCH)

# The audit log is append only. The one delete path is ``op_audit_prune``, which deletes the rows past the
# retention. The trigger lets a DELETE through only inside it, and "inside it" is not a setting a caller
# can forge: ``op.audit_prune`` is set by the function, but it counts only while the current user (the
# function's owner, for a ``SECURITY DEFINER`` function) differs from the session user, which no
# application connection can arrange. The application role has no policy for UPDATE or DELETE either, so
# row security refuses it before the trigger runs; the trigger is what stops the owner role.
AUDIT_PRUNE_ALLOWS_SQL = """
CREATE FUNCTION op_audit_prune_allows() RETURNS boolean
  LANGUAGE sql STABLE SET search_path = public, pg_temp AS $$
  SELECT coalesce(current_setting('op.audit_prune', true) = 'on', false)
         AND current_user <> session_user $$
"""

_AUDIT_PRUNE_SQL = """
CREATE FUNCTION op_audit_prune(before timestamptz) RETURNS bigint
  LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path = public, pg_temp AS $$
DECLARE
  removed bigint;
BEGIN
  PERFORM set_config('op.audit_prune', 'on', true);
  -- never a row younger than the retention, whatever the argument says
  DELETE FROM audit_events
  WHERE at < least(before, now() - interval '@DAYS@ days');
  GET DIAGNOSTICS removed = ROW_COUNT;
  PERFORM set_config('op.audit_prune', '', true);
  RETURN removed;
END $$
"""
AUDIT_PRUNE_SQL = _AUDIT_PRUNE_SQL.replace('@DAYS@', str(access.AUDIT_RETENTION.days))

AUDIT_APPEND_ONLY_SQL = """
CREATE FUNCTION audit_events_append_only() RETURNS trigger
  LANGUAGE plpgsql SET search_path = public, pg_temp AS $$
BEGIN
  IF TG_OP = 'DELETE' AND op_audit_prune_allows() THEN
    RETURN OLD;
  END IF;
  RAISE EXCEPTION 'audit_events_append_only: an audit event is never changed or deleted (%)', TG_OP
    USING ERRCODE = 'integrity_constraint_violation';
END $$
"""

AUDIT_TRIGGER_SQL = (
    'CREATE TRIGGER audit_events_append_only BEFORE UPDATE OR DELETE ON audit_events '
    'FOR EACH ROW EXECUTE FUNCTION audit_events_append_only()'
)

# A person is never deleted: ``state = 'deleted'`` is a tombstone (``src/services/accounts/deletion.py``), so no
# foreign key to ``users`` needs an index for a delete or a cascade (``tests/db/test_storage_schema_matches_plan.py``
# relies on this). The database enforces it, not only the code (``rules/database.md``). A ``TRUNCATE`` is not a
# row delete and does not fire this trigger; the application role has no right to it.
USERS_NEVER_DELETED_SQL = """
CREATE FUNCTION op_users_never_deleted() RETURNS trigger
  LANGUAGE plpgsql SET search_path = public, pg_temp AS $$
BEGIN
  RAISE EXCEPTION
    'op_users_never_deleted: a person is never deleted, the row becomes a tombstone (accounts/deletion.py)'
    USING ERRCODE = 'restrict_violation';
END $$
"""

USERS_TRIGGER_SQL = (
    'CREATE TRIGGER users_never_deleted BEFORE DELETE ON users '
    'FOR EACH ROW EXECUTE FUNCTION op_users_never_deleted()'
)

FUNCTIONS: tuple[str, ...] = (
    SCOPE_USER_SQL,
    ACTOR_IS_SYSTEM_SQL,
    BIND_SCOPE_SQL,
    USER_KEY_BY_EMAIL_SQL,
    AUDIT_PRUNE_ALLOWS_SQL,
    AUDIT_PRUNE_SQL,
    AUDIT_APPEND_ONLY_SQL,
    USERS_NEVER_DELETED_SQL,
)

DEFINER_SIGNATURES: tuple[str, ...] = (
    'op_bind_scope(text, uuid, text, bigint)',
    'op_user_key_by_email(text)',
    'op_audit_prune(timestamptz)',
)
"""The ``SECURITY DEFINER`` functions of this revision: each loses ``EXECUTE`` for ``PUBLIC``."""

DROP_FUNCTIONS: tuple[str, ...] = (
    'DROP FUNCTION op_users_never_deleted()',
    'DROP FUNCTION audit_events_append_only()',
    'DROP FUNCTION op_audit_prune(timestamptz)',
    'DROP FUNCTION op_audit_prune_allows()',
    'DROP FUNCTION op_user_key_by_email(text)',
    'DROP FUNCTION op_bind_scope(text, uuid, text, bigint)',
    'DROP FUNCTION op_actor_is_system()',
    'DROP FUNCTION op_scope_user()',
)
