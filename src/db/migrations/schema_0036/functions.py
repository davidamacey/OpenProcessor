"""The functions of revision 0036: the actor readers and ``op_bind_scope``.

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

# The rules of INTERFACE section 7. The built-in library (``projects.reserved``) belongs to the install owner,
# who needs no membership row for it: the row is made with the library at first start, after the first bind.
BIND_SCOPE_SQL = """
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
  PERFORM set_config('op.scope', scope, true),
          set_config('op.project_id', CASE WHEN scope = 'project' THEN coalesce(pid::text, '') ELSE '' END, true),
          set_config('op.actor_kind', actor_kind, true),
          set_config('op.user_key', bound_user, true);
END $$
"""

FUNCTIONS: tuple[str, ...] = (SCOPE_USER_SQL, ACTOR_IS_SYSTEM_SQL, BIND_SCOPE_SQL)

DEFINER_SIGNATURES: tuple[str, ...] = ('op_bind_scope(text, uuid, text, bigint)',)
"""The ``SECURITY DEFINER`` functions of this revision: each loses ``EXECUTE`` for ``PUBLIC``."""

DROP_FUNCTIONS: tuple[str, ...] = (
    'DROP FUNCTION op_bind_scope(text, uuid, text, bigint)',
    'DROP FUNCTION op_actor_is_system()',
    'DROP FUNCTION op_scope_user()',
)
