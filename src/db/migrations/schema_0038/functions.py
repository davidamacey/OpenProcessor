"""The functions of revision 0038: the share actor in ``op_bind_scope``, the one rule for roles, the limits.

``op_bind_scope`` is replaced by a five-argument form (the fourth argument's form is dropped in the same
revision; a call with four arguments still resolves, ``share_ref`` defaults to NULL). Chapter 13's rules for
the actors ``user`` and ``system`` are those of ``schema_0036/functions.py`` (the person branch is imported, one copy); the new actor
``share`` binds only a share that is live now (PostgreSQL 18, CREATE FUNCTION, "Writing SECURITY DEFINER
Functions Safely": https://www.postgresql.org/docs/18/sql-createfunction.html#SQL-CREATEFUNCTION-SECURITY;
``search_path`` pinned, ``EXECUTE`` taken from ``PUBLIC``). Anything else raises ``share_not_live``.

``op_share_role`` is the one place the rule "who may do what on an album share" is written; the album branch of
the binding and the guard's ``role_of`` both call it. It is ``STABLE`` and not ``SECURITY DEFINER``: the
binding (a definer function) runs it as the owner role, and the guard runs it as the system actor, whose
policies let it read every row it needs; a person's own transaction sees only their own rows through it.
"""

from __future__ import annotations

from src.db.migrations.schema_0036 import functions as accounts
from src.db.migrations.schema_0038.values import MAX_GROUP_MEMBERS, MAX_LINK_PHOTOS


OWNER_ACTIVE_SQL = """
CREATE FUNCTION op_library_owner_active(pid uuid) RETURNS boolean
  LANGUAGE sql STABLE SET search_path = public, pg_temp AS $$
  SELECT EXISTS (SELECT 1 FROM project_members m
                 JOIN users o ON o.user_key = m.user_key
                 WHERE m.project_id = pid AND m.role = 'owner' AND o.state = 'active') $$
"""

# The highest role of a direct grant and of the grants of the groups the person is in, an exit row taking the
# group grants away (a direct grant made after the exit stays). Null when none, the person is not active or the
# library's owner is not. A grant of another library than the share's counts for nothing.
SHARE_ROLE_SQL = """
CREATE FUNCTION op_share_role(wanted_share bigint, wanted_user bigint) RETURNS text
  LANGUAGE sql STABLE SET search_path = public, pg_temp AS $$
  SELECT (ARRAY['viewer', 'contributor', 'editor'])[max(CASE g.role
                                                          WHEN 'editor' THEN 3
                                                          WHEN 'contributor' THEN 2
                                                          ELSE 1 END)]
  FROM album_shares s
  JOIN share_grants g ON g.share_key = s.share_key AND g.project_id = s.project_id
  WHERE s.share_key = wanted_share
    AND EXISTS (SELECT 1 FROM users u WHERE u.user_key = wanted_user AND u.state = 'active')
    AND op_library_owner_active(s.project_id)
    AND (g.grantee_user_key = wanted_user
         OR (g.grantee_group_key IN (SELECT m.group_key FROM user_group_members m
                                     WHERE m.user_key = wanted_user)
             AND NOT EXISTS (SELECT 1 FROM share_grant_exits x
                             WHERE x.share_key = s.share_key AND x.user_key = wanted_user))) $$
"""

_BIND_SCOPE_TEMPLATE = """
CREATE FUNCTION op_bind_scope(scope text, pid uuid, actor_kind text, actor_user bigint,
                              share_ref text DEFAULT NULL)
  RETURNS void LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path = public, pg_temp AS $$
DECLARE
  bound_user text := '';
  bound_ref text := '';
  person record;
  ref_form text;
  ref_key bigint;
  live boolean := false;
BEGIN
  IF actor_kind IS DISTINCT FROM 'system' AND actor_kind IS DISTINCT FROM 'share'
     AND (actor_kind IS DISTINCT FROM 'user' OR actor_user IS NULL) THEN
    RAISE EXCEPTION 'actor_not_set' USING ERRCODE = 'insufficient_privilege';
  END IF;
  IF (actor_kind IS NOT DISTINCT FROM 'share') <> (share_ref IS NOT NULL) THEN
    RAISE EXCEPTION 'actor_not_set' USING ERRCODE = 'insufficient_privilege';
  END IF;
  IF scope IS NULL OR scope NOT IN ('project', 'deployment') THEN
    RAISE EXCEPTION 'scope_not_set' USING ERRCODE = 'insufficient_privilege';
  END IF;
@USER_BRANCH@  IF actor_kind = 'share' THEN
    IF scope <> 'project' OR pid IS NULL OR share_ref !~ '^(album|link|partner):[0-9]{1,18}$' THEN
      RAISE EXCEPTION 'share_not_live' USING ERRCODE = 'insufficient_privilege';
    END IF;
    ref_form := split_part(share_ref, ':', 1);
    ref_key := split_part(share_ref, ':', 2)::bigint;
    IF ref_form = 'album' THEN
      live := actor_user IS NOT NULL
        AND EXISTS (SELECT 1 FROM album_shares s WHERE s.share_key = ref_key AND s.project_id = pid)
        AND op_share_role(ref_key, actor_user) IS NOT NULL;
    ELSIF ref_form = 'link' THEN
      live := actor_user IS NULL
        AND EXISTS (SELECT 1 FROM share_link_sessions t
                    JOIN share_links l ON l.link_key = t.link_key
                    WHERE t.session_key = ref_key AND t.project_id = pid AND l.project_id = pid
                      AND t.state = 'open' AND t.expires_at > now()
                      AND l.revoked_at IS NULL AND l.expires_at > now())
        AND op_library_owner_active(pid);
    ELSE
      live := actor_user IS NOT NULL
        AND EXISTS (SELECT 1 FROM partner_shares ps
                    JOIN users u ON u.user_key = ps.partner_user_key
                    WHERE ps.partner_key = ref_key AND ps.project_id = pid
                      AND ps.partner_user_key = actor_user AND u.state = 'active')
        AND op_library_owner_active(pid);
    END IF;
    IF NOT live THEN
      RAISE EXCEPTION 'share_not_live' USING ERRCODE = 'insufficient_privilege';
    END IF;
    bound_user := coalesce(actor_user::text, '');
    bound_ref := share_ref;
  END IF;
  PERFORM set_config('op.scope', scope, true),
          set_config('op.project_id', CASE WHEN scope = 'project' THEN coalesce(pid::text, '') ELSE '' END, true),
          set_config('op.actor_kind', actor_kind, true),
          set_config('op.user_key', bound_user, true),
          set_config('op.share_ref', bound_ref, true);
END $$
"""
BIND_SCOPE_SQL = _BIND_SCOPE_TEMPLATE.replace('@USER_BRANCH@', accounts.BIND_USER_BRANCH)

# The limits a CHECK cannot count. The parent row is locked first, so two writers of one group (or link) are
# one after the other and neither passes on a stale count. A definer function: the count sees every row.
_GROUP_LIMIT_TEMPLATE = """
CREATE FUNCTION op_group_member_limit() RETURNS trigger
  LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
BEGIN
  PERFORM 1 FROM user_groups WHERE group_key = NEW.group_key FOR UPDATE;
  IF (SELECT count(*) FROM user_group_members WHERE group_key = NEW.group_key) >= @MAX@ THEN
    RAISE EXCEPTION 'group_full: a group holds at most @MAX@ people'
      USING ERRCODE = 'check_violation';
  END IF;
  RETURN NEW;
END $$
"""

_LINK_PHOTO_LIMIT_TEMPLATE = """
CREATE FUNCTION op_link_photo_limit() RETURNS trigger
  LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
BEGIN
  PERFORM 1 FROM share_links WHERE link_key = NEW.link_key FOR UPDATE;
  IF (SELECT count(*) FROM share_link_photos WHERE link_key = NEW.link_key) >= @MAX@ THEN
    RAISE EXCEPTION 'link_full: a link holds at most @MAX@ photos'
      USING ERRCODE = 'check_violation';
  END IF;
  RETURN NEW;
END $$
"""

# A person is never deleted: the account deletion makes the row a tombstone with one UPDATE of ``users.state``
# (``src/services/accounts/deletion.py``), so no foreign key action fires. This is the cleanup that hangs on it
# (chapter 15 INTERFACE section 17, RN15 decision 2): what the person held is gone in the same transaction, and
# their comments stay under no author ("a person who left"). A definer function: it deletes across libraries.
FORGET_USER_SQL = """
CREATE FUNCTION op_share_forget_user() RETURNS trigger
  LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
BEGIN
  DELETE FROM user_groups WHERE owner_user_key = NEW.user_key;
  DELETE FROM user_group_members WHERE user_key = NEW.user_key;
  DELETE FROM share_grants WHERE grantee_user_key = NEW.user_key;
  DELETE FROM share_grant_exits WHERE user_key = NEW.user_key;
  DELETE FROM partner_shares WHERE owner_user_key = NEW.user_key OR partner_user_key = NEW.user_key;
  DELETE FROM notification_outbox WHERE user_key = NEW.user_key;
  DELETE FROM notification_prefs WHERE user_key = NEW.user_key;
  UPDATE share_activity SET author_user_key = NULL WHERE author_user_key = NEW.user_key;
  RETURN NEW;
END $$
"""

GROUP_LIMIT_SQL = _GROUP_LIMIT_TEMPLATE.replace('@MAX@', str(MAX_GROUP_MEMBERS))
LINK_PHOTO_LIMIT_SQL = _LINK_PHOTO_LIMIT_TEMPLATE.replace('@MAX@', str(MAX_LINK_PHOTOS))

# S19: the people search. ``lower(display_name) LIKE 'x%'`` is not LEAKPROOF, so under the policy of ``users`` the
# planner keeps it below the policy qual and cannot use ``ix_users_active_name`` (PostgreSQL 18, "Row Security
# Policies": https://www.postgresql.org/docs/18/ddl-rowsecurity.html). The pattern of ``op_user_key_by_email``
# (``schema_0036/functions.py``): the definer function reads the index and does what the policy does for this
# read, answering only the system actor in deployment scope. The pattern is escaped with ``/`` and lower-cased
# by the caller; the caller joins the keys it returns (an equality of bigint, which is leakproof).
PEOPLE_BY_NAME_SQL = """
CREATE FUNCTION op_people_by_name(pattern text, max_rows integer) RETURNS SETOF bigint
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = public, pg_temp SET plan_cache_mode = force_custom_plan AS $$
BEGIN
  IF NOT (SELECT op_scope_is_deployment() AND op_actor_is_system()) THEN
    RETURN;
  END IF;
  RETURN QUERY SELECT u.user_key FROM users u
    WHERE u.state = 'active' AND lower(u.display_name) LIKE pattern ESCAPE '/'
    ORDER BY lower(u.display_name), u.user_key LIMIT max_rows;
END $$
"""

TRIGGER_STATEMENTS: tuple[str, ...] = (
    GROUP_LIMIT_SQL,
    (
        'CREATE TRIGGER user_group_members_limit BEFORE INSERT ON user_group_members '
        'FOR EACH ROW EXECUTE FUNCTION op_group_member_limit()'
    ),
    LINK_PHOTO_LIMIT_SQL,
    (
        'CREATE TRIGGER share_link_photos_limit BEFORE INSERT ON share_link_photos '
        'FOR EACH ROW EXECUTE FUNCTION op_link_photo_limit()'
    ),
    FORGET_USER_SQL,
    (
        'CREATE TRIGGER users_share_forget AFTER UPDATE OF state ON users '
        "FOR EACH ROW WHEN (NEW.state = 'deleted' AND OLD.state IS DISTINCT FROM 'deleted') "
        'EXECUTE FUNCTION op_share_forget_user()'
    ),
)

DROP_TRIGGER_STATEMENTS: tuple[str, ...] = (
    'DROP TRIGGER users_share_forget ON users',
    'DROP FUNCTION op_share_forget_user()',
    'DROP TRIGGER share_link_photos_limit ON share_link_photos',
    'DROP FUNCTION op_link_photo_limit()',
    'DROP TRIGGER user_group_members_limit ON user_group_members',
    'DROP FUNCTION op_group_member_limit()',
)

OLD_SIGNATURE = 'op_bind_scope(text, uuid, text, bigint)'
NEW_SIGNATURE = 'op_bind_scope(text, uuid, text, bigint, text)'
PEOPLE_SIGNATURE = 'op_people_by_name(text, integer)'
DEFINER_SIGNATURES: tuple[str, ...] = (NEW_SIGNATURE, PEOPLE_SIGNATURE)
"""The ``SECURITY DEFINER`` functions that lose ``EXECUTE`` for ``PUBLIC`` (the trigger functions cannot be called)."""

UPGRADE_STATEMENTS: tuple[str, ...] = (
    f'DROP FUNCTION {OLD_SIGNATURE}',
    OWNER_ACTIVE_SQL,
    SHARE_ROLE_SQL,
    PEOPLE_BY_NAME_SQL,
    BIND_SCOPE_SQL,
    *(f'REVOKE EXECUTE ON FUNCTION {s} FROM PUBLIC' for s in DEFINER_SIGNATURES),
)

DOWNGRADE_STATEMENTS: tuple[str, ...] = (
    f'DROP FUNCTION {NEW_SIGNATURE}',
    f'DROP FUNCTION {PEOPLE_SIGNATURE}',
    'DROP FUNCTION op_share_role(bigint, bigint)',
    'DROP FUNCTION op_library_owner_active(uuid)',
    accounts.BIND_SCOPE_SQL,
    f'REVOKE EXECUTE ON FUNCTION {OLD_SIGNATURE} FROM PUBLIC',
)
