-- alembic revision: 0097_live_keys_active_jobs
--
-- PostgreSQL database dump
--

\restrict opschemahead

-- Dumped from database version 18.7 (Debian 18.7-1.pgdg13+2)
-- Dumped by pg_dump version 18.7 (Debian 18.7-1.pgdg13+2)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET transaction_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: public; Type: SCHEMA; Schema: -; Owner: -
--

-- *not* creating schema, since initdb creates it


--
-- Name: stats; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA stats;


--
-- Name: txt; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA txt;


--
-- Name: vec; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA vec;


--
-- Name: btree_gin; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS btree_gin WITH SCHEMA public;


--
-- Name: EXTENSION btree_gin; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION btree_gin IS 'support for indexing common datatypes in GIN';


--
-- Name: fuzzystrmatch; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS fuzzystrmatch WITH SCHEMA public;


--
-- Name: EXTENSION fuzzystrmatch; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION fuzzystrmatch IS 'determine similarities and distance between strings';


--
-- Name: pg_stat_statements; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS pg_stat_statements WITH SCHEMA stats;


--
-- Name: EXTENSION pg_stat_statements; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION pg_stat_statements IS 'track planning and execution statistics of all SQL statements executed';


--
-- Name: pg_trgm; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public;


--
-- Name: EXTENSION pg_trgm; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION pg_trgm IS 'text similarity measurement and index searching based on trigrams';


--
-- Name: unaccent; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS unaccent WITH SCHEMA public;


--
-- Name: EXTENSION unaccent; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION unaccent IS 'text search dictionary that removes accents';


--
-- Name: vector; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;


--
-- Name: EXTENSION vector; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION vector IS 'vector data type and ivfflat and hnsw access methods';


--
-- Name: vchord; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS vchord WITH SCHEMA public;


--
-- Name: EXTENSION vchord; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION vchord IS 'vchord: Vector database plugin for Postgres, written in Rust, specifically designed for LLM';


--
-- Name: analysers_immutable(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.analysers_immutable() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
      BEGIN
        RAISE EXCEPTION 'analyser_immutable: a new model build or configuration is a new row (%)', TG_OP
          USING ERRCODE = 'integrity_constraint_violation';
      END $$;


--
-- Name: audit_events_append_only(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.audit_events_append_only() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path TO 'public', 'pg_temp'
    AS $$
BEGIN
  IF TG_OP = 'DELETE' AND op_audit_prune_allows() THEN
    RETURN OLD;
  END IF;
  RAISE EXCEPTION 'audit_events_append_only: an audit event is never changed or deleted (%)', TG_OP
    USING ERRCODE = 'integrity_constraint_violation';
END $$;


--
-- Name: claims_append_only(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.claims_append_only() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
      BEGIN
        -- the three cases 02a 1.2 (RN-1) and 15a section 8 allow: the project's delete job, a running
        -- erasure job of the project, and the cascade of a project row that is already gone
        IF TG_OP = 'DELETE' AND (op_project_delete_allows(OLD.project_id)
                                 OR op_erasure_allows(OLD.project_id)
                                 OR NOT EXISTS (SELECT 1 FROM projects p WHERE p.id = OLD.project_id)) THEN
          RETURN OLD;
        END IF;
        RAISE EXCEPTION 'claims_append_only: a claim is never changed or deleted (%)', TG_OP
          USING ERRCODE = 'integrity_constraint_violation';
      END $$;


--
-- Name: cluster_calibrations_immutable(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.cluster_calibrations_immutable() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
      BEGIN
        IF TG_OP = 'DELETE' AND OLD.project_id IS NOT NULL AND (
             NOT EXISTS (SELECT 1 FROM projects p WHERE p.id = OLD.project_id)
             OR op_project_delete_allows(OLD.project_id)) THEN
          RETURN OLD;
        END IF;
        RAISE EXCEPTION 'cluster_calibration_immutable: a calibration is never changed or deleted'
          USING ERRCODE = 'integrity_constraint_violation';
      END $$;


--
-- Name: cluster_children_project_from_parent(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.cluster_children_project_from_parent() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
      BEGIN
        SELECT project_id INTO NEW.project_id FROM cluster_partitions WHERE id = NEW.partition_id;
        RETURN NEW;
      END $$;


--
-- Name: cluster_children_ready_immutable(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.cluster_children_ready_immutable() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
  DECLARE
    parent_status text;
  BEGIN
    SELECT status INTO parent_status FROM cluster_partitions WHERE id = OLD.partition_id;
    IF parent_status IS NULL OR parent_status <> 'ready'
       OR (TG_OP = 'DELETE' AND (op_project_delete_allows(OLD.project_id) OR op_erasure_allows(OLD.project_id))) THEN
      RETURN CASE TG_OP WHEN 'DELETE' THEN OLD ELSE NEW END;
    END IF;
    RAISE EXCEPTION 'cluster_partition_immutable: % of a row of a ready partition', TG_OP
      USING ERRCODE = 'integrity_constraint_violation';
  END $$;


--
-- Name: cluster_partitions_ready_immutable(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.cluster_partitions_ready_immutable() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
      DECLARE
        kept text[] := ARRAY['status', 'job_id', 'parent_partition_id'];
      BEGIN
        IF OLD.status <> 'ready' THEN
          RETURN CASE TG_OP WHEN 'DELETE' THEN OLD ELSE NEW END;
        END IF;
        IF TG_OP = 'UPDATE' THEN
          IF (to_jsonb(NEW) - kept) = (to_jsonb(OLD) - kept)
             AND (NEW.job_id IS NULL OR NEW.job_id = OLD.job_id)
             AND (NEW.parent_partition_id IS NULL
                  OR NEW.parent_partition_id = OLD.parent_partition_id) THEN
            RETURN NEW;
          END IF;
          RAISE EXCEPTION 'cluster_partition_immutable: a ready partition only changes its status'
            USING ERRCODE = 'integrity_constraint_violation';
        END IF;
        IF OLD.project_id IS NOT NULL AND (
             NOT EXISTS (SELECT 1 FROM projects p WHERE p.id = OLD.project_id)
             OR op_project_delete_allows(OLD.project_id)) THEN
          RETURN OLD;
        END IF;
        RAISE EXCEPTION 'cluster_partition_immutable: a ready partition is not deleted; discard it first'
          USING ERRCODE = 'integrity_constraint_violation';
      END $$;


--
-- Name: config_revisions_immutable(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.config_revisions_immutable() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
      BEGIN
        IF TG_OP = 'DELETE' THEN
          -- a cascade from the document, or the project_delete job removing a deleting project
          IF NOT EXISTS (SELECT 1 FROM config_documents d WHERE d.id = OLD.config_id)
             OR op_project_delete_allows(
                  (SELECT d.project_id FROM config_documents d WHERE d.id = OLD.config_id)) THEN
            RETURN OLD;
          END IF;
        END IF;
        RAISE EXCEPTION 'config_revision_immutable: revisions are never changed or deleted'
          USING ERRCODE = 'integrity_constraint_violation';
      END $$;


--
-- Name: embedding_model_versions_immutable(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.embedding_model_versions_immutable() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
      DECLARE
        mutable text[] := ARRAY['status', 'engine_parity_min_cos'];
      BEGIN
        IF (to_jsonb(NEW) - mutable) IS DISTINCT FROM (to_jsonb(OLD) - mutable) THEN
          RAISE EXCEPTION 'embedding_model_version_immutable: only status and the parity change'
            USING ERRCODE = 'integrity_constraint_violation';
        END IF;
        IF OLD.engine_parity_min_cos IS NOT NULL
           AND NEW.engine_parity_min_cos IS DISTINCT FROM OLD.engine_parity_min_cos THEN
          RAISE EXCEPTION 'embedding_model_version_immutable: the parity is recorded once; a lower parity is a new version'
            USING ERRCODE = 'integrity_constraint_violation';
        END IF;
        RETURN NEW;
      END $$;


--
-- Name: jobs_status_transition_guard(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.jobs_status_transition_guard() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
      BEGIN
        IF (OLD.status, NEW.status) NOT IN (('cancelling', 'cancelled'), ('cancelling', 'interrupted'), ('interrupted', 'cancelled'), ('interrupted', 'failed'), ('interrupted', 'queued'), ('paused', 'cancelled'), ('paused', 'queued'), ('queued', 'cancelled'), ('queued', 'failed'), ('queued', 'paused'), ('queued', 'running'), ('running', 'cancelling'), ('running', 'completed'), ('running', 'completed_with_errors'), ('running', 'failed'), ('running', 'interrupted'), ('running', 'paused'), ('running', 'queued')) THEN
          RAISE EXCEPTION 'invalid_job_transition: % -> %', OLD.status, NEW.status
            USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
      END $$;


--
-- Name: near_dup_children_project_from_run(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.near_dup_children_project_from_run() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
      BEGIN
        SELECT project_id INTO NEW.project_id FROM near_dup_runs WHERE id = NEW.run_id;
        RETURN NEW;
      END $$;


--
-- Name: op_actor_is_system(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_actor_is_system() RETURNS boolean
    LANGUAGE sql STABLE
    SET search_path TO 'public', 'pg_temp'
    AS $$
  SELECT coalesce(current_setting('op.actor_kind', true) = 'system', false) $$;


--
-- Name: op_audit_prune(timestamp with time zone); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_audit_prune(before timestamp with time zone) RETURNS bigint
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
DECLARE
  removed bigint;
BEGIN
  PERFORM set_config('op.audit_prune', 'on', true);
  -- never a row younger than the retention, whatever the argument says
  DELETE FROM audit_events
  WHERE at < least(before, now() - interval '400 days');
  GET DIAGNOSTICS removed = ROW_COUNT;
  PERFORM set_config('op.audit_prune', '', true);
  RETURN removed;
END $$;


--
-- Name: op_audit_prune_allows(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_audit_prune_allows() RETURNS boolean
    LANGUAGE sql STABLE
    SET search_path TO 'public', 'pg_temp'
    AS $$
  SELECT coalesce(current_setting('op.audit_prune', true) = 'on', false)
         AND current_user <> session_user $$;


--
-- Name: op_bind_scope(text, uuid, text, bigint, text); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_bind_scope(scope text, pid uuid, actor_kind text, actor_user bigint, share_ref text DEFAULT NULL::text) RETURNS void
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $_$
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
  IF actor_kind = 'share' THEN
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
END $_$;


--
-- Name: op_bound_project_strict(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_bound_project_strict() RETURNS uuid
    LANGUAGE plpgsql STABLE
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
DECLARE v_pid text := current_setting('op.project_id', true);
BEGIN
  IF coalesce(current_setting('op.scope', true), '') <> 'project' THEN
    RAISE EXCEPTION 'project_scope_required' USING ERRCODE = 'insufficient_privilege';
  END IF;
  IF coalesce(v_pid, '') = '' THEN
    RAISE EXCEPTION 'project_not_bound' USING ERRCODE = 'insufficient_privilege';
  END IF;
  RETURN v_pid::uuid;
END $$;


--
-- Name: op_capture_photos_in_box(box); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_capture_photos_in_box(q_box box) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT c.photo_key FROM public.photo_capture AS c WHERE c.project_id = v_project AND c.lat IS NOT NULL AND point(c.lon, c.lat) <@ q_box;
END $$;


--
-- Name: op_capture_photos_in_polygon(polygon); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_capture_photos_in_polygon(q_ring polygon) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT c.photo_key FROM public.photo_capture AS c WHERE c.project_id = v_project AND c.lat IS NOT NULL AND point(c.lon, c.lat) <@ q_ring;
END $$;


--
-- Name: op_collections_matching(tsquery); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_collections_matching(q_query tsquery) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT s.entity_key FROM public.entity_state AS s
    WHERE s.project_id = v_project AND s.kind IN ('event', 'trip', 'album', 'memory') AND to_tsvector('public.op_simple', (((coalesce(s.name, '') || ' ') || coalesce(s.description, '')) || ' ') || coalesce(s.note, '')) @@ q_query;
END $$;


--
-- Name: op_erasure_allows(uuid); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_erasure_allows(pid uuid) RETURNS boolean
    LANGUAGE sql STABLE
    AS $$
      SELECT pid IS NOT NULL
        AND coalesce(current_setting('op.erasure_job', true), '') <> ''
        AND EXISTS (SELECT 1 FROM erasure_jobs e
                    WHERE e.id::text = current_setting('op.erasure_job', true)
                      AND e.project_id = pid AND e.state = 'running') $$;


--
-- Name: op_group_member_limit(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_group_member_limit() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
BEGIN
  PERFORM 1 FROM user_groups WHERE group_key = NEW.group_key FOR UPDATE;
  IF (SELECT count(*) FROM user_group_members WHERE group_key = NEW.group_key) >= 200 THEN
    RAISE EXCEPTION 'group_full: a group holds at most 200 people'
      USING ERRCODE = 'check_violation';
  END IF;
  RETURN NEW;
END $$;


--
-- Name: op_library_owner_active(uuid); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_library_owner_active(pid uuid) RETURNS boolean
    LANGUAGE sql STABLE
    SET search_path TO 'public', 'pg_temp'
    AS $$
  SELECT EXISTS (SELECT 1 FROM project_members m
                 JOIN users o ON o.user_key = m.user_key
                 WHERE m.project_id = pid AND m.role = 'owner' AND o.state = 'active') $$;


--
-- Name: op_link_photo_limit(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_link_photo_limit() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
BEGIN
  PERFORM 1 FROM share_links WHERE link_key = NEW.link_key FOR UPDATE;
  IF (SELECT count(*) FROM share_link_photos WHERE link_key = NEW.link_key) >= 2000 THEN
    RAISE EXCEPTION 'link_full: a link holds at most 2000 photos'
      USING ERRCODE = 'check_violation';
  END IF;
  RETURN NEW;
END $$;


--
-- Name: op_model_project(uuid); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_model_project(mid uuid) RETURNS uuid
    LANGUAGE sql STABLE SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
      SELECT project_id FROM models WHERE id = mid $$;


--
-- Name: op_people_by_name(text, integer); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_people_by_name(pattern text, max_rows integer) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
BEGIN
  IF NOT (SELECT op_scope_is_deployment() AND op_actor_is_system()) THEN
    RETURN;
  END IF;
  RETURN QUERY SELECT u.user_key FROM users u
    WHERE u.state = 'active' AND lower(u.display_name) LIKE pattern ESCAPE '/'
    ORDER BY lower(u.display_name), u.user_key LIMIT max_rows;
END $$;


--
-- Name: op_phone_shared_marks(bigint, xid8, bigint, bigint, xid8, integer); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_phone_shared_marks(wanted_user bigint, after_xid xid8, after_key1 bigint, after_key2 bigint, horizon xid8, page_size integer) RETURNS TABLE(project_id uuid, kind smallint, key1 bigint, key2 bigint, wire1 uuid, wire2 uuid, deleted boolean, sync_xid xid8)
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
BEGIN
  IF NOT (SELECT public.op_scope_is_deployment() AND public.op_actor_is_system()) THEN
    RAISE EXCEPTION 'actor_not_set' USING ERRCODE = 'insufficient_privilege';
  END IF;
  RETURN QUERY
  WITH candidates AS (
    SELECT g.share_key FROM public.share_grants g WHERE g.grantee_user_key = wanted_user
    UNION
    SELECT g.share_key FROM public.share_grants g
    JOIN public.user_group_members gm ON gm.group_key = g.grantee_group_key
    WHERE gm.user_key = wanted_user
  ), readable AS (
    SELECT s.project_id, s.album_entity_key FROM public.album_shares s
    JOIN candidates c ON c.share_key = s.share_key
    WHERE public.op_share_role(s.share_key, wanted_user) IS NOT NULL
  )
  SELECT m.project_id, m.kind, m.key1, m.key2, m.wire1, m.wire2, m.deleted, m.sync_xid
  FROM readable r
  JOIN public.phone_sync_marks m ON m.project_id = r.project_id
   AND m.kind IN (2, 3) AND m.key1 = r.album_entity_key
  WHERE m.sync_xid >= after_xid
    AND (m.sync_xid > after_xid OR m.key1 > after_key1 OR (m.key1 = after_key1 AND m.key2 > after_key2))
    AND m.sync_xid < horizon
  ORDER BY m.sync_xid, m.key1, m.key2
  LIMIT page_size;
END $$;


--
-- Name: op_photos_matching(tsquery); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_photos_matching(q_query tsquery) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT ps.photo_key FROM public.photo_search AS ps WHERE ps.project_id = v_project AND ps.doc @@ q_query;
END $$;


--
-- Name: op_project_delete_allows(uuid); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_project_delete_allows(pid uuid) RETURNS boolean
    LANGUAGE sql STABLE
    AS $$
      SELECT pid IS NOT NULL
        AND coalesce(current_setting('op.project_delete', true), '') = pid::text
        AND EXISTS (SELECT 1 FROM projects p WHERE p.id = pid AND p.status = 'deleting') $$;


--
-- Name: op_relations_touching(text, bigint[]); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_relations_touching(q_relation text, q_events bigint[]) RETURNS TABLE(src_key bigint, dst_key bigint)
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT r.src_key, r.dst_key FROM public.entity_relations AS r WHERE r.project_id = v_project AND r.relation = q_relation AND r.support && q_events;
END $$;


--
-- Name: op_rule_decision_claims(text); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_rule_decision_claims(q_rule_id text) RETURNS TABLE(claim_id bigint, photo_key bigint)
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT c.claim_id, c.photo_key FROM public.claims AS c WHERE c.project_id = v_project AND c.kind IN ('exclusion_forced', 'exclusion_released') AND (c.payload ->> 'rule_id') = q_rule_id AND c.photo_key IS NOT NULL;
END $$;


--
-- Name: op_scope_allows(uuid); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_scope_allows(pid uuid) RETURNS boolean
    LANGUAGE sql STABLE
    AS $$
  SELECT op_scope_is_deployment() OR pid = op_scope_project() $$;


--
-- Name: op_scope_is_deployment(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_scope_is_deployment() RETURNS boolean
    LANGUAGE sql STABLE
    AS $$
      SELECT coalesce(current_setting('op.scope', true) = 'deployment', false) $$;


--
-- Name: op_scope_project(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_scope_project() RETURNS uuid
    LANGUAGE plpgsql STABLE
    AS $$
  BEGIN
    CASE current_setting('op.scope', true)
      WHEN 'project' THEN
        IF coalesce(current_setting('op.project_id', true), '') = '' THEN
          RAISE EXCEPTION 'project_not_bound' USING ERRCODE = 'insufficient_privilege';
        END IF;
        RETURN current_setting('op.project_id', true)::uuid;
      WHEN 'deployment' THEN RETURN NULL;
      ELSE RAISE EXCEPTION 'scope_not_set' USING ERRCODE = 'insufficient_privilege';
    END CASE;
  END $$;


--
-- Name: op_scope_user(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_scope_user() RETURNS bigint
    LANGUAGE sql STABLE
    SET search_path TO 'public', 'pg_temp'
    AS $$
  SELECT nullif(current_setting('op.user_key', true), '')::bigint $$;


--
-- Name: op_share_forget_user(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_share_forget_user() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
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
END $$;


--
-- Name: op_share_role(bigint, bigint); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_share_role(wanted_share bigint, wanted_user bigint) RETURNS text
    LANGUAGE sql STABLE
    SET search_path TO 'public', 'pg_temp'
    AS $$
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
                             WHERE x.share_key = s.share_key AND x.user_key = wanted_user))) $$;


--
-- Name: op_state_photos_in_box(box); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_state_photos_in_box(q_box box) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT s.photo_key FROM public.photo_state AS s WHERE s.project_id = v_project AND s.lat IS NOT NULL AND point(s.lon, s.lat) <@ q_box;
END $$;


--
-- Name: op_tracks_in_box(box); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_tracks_in_box(q_box box) RETURNS TABLE(photo_key bigint, track_no integer)
    LANGUAGE plpgsql STABLE SECURITY DEFINER ROWS 50
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    SET gin_fuzzy_search_limit TO '0'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT t.photo_key, t.track_no FROM public.video_object_tracks AS t
                WHERE t.project_id = v_project AND t.best_lat IS NOT NULL
                  AND point(t.best_lon, t.best_lat) <@ q_box;
END $$;


--
-- Name: op_tracks_spanning(timestamp with time zone); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_tracks_spanning(q_at timestamp with time zone) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT t.track_key FROM public.media_tracks AS t WHERE t.project_id = v_project AND tstzrange(t.start_utc, t.end_utc, '[]') @> q_at;
END $$;


--
-- Name: op_updated_by(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_updated_by() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path TO 'public', 'pg_temp'
    AS $$
BEGIN
  NEW.updated_by_user_key := op_scope_user();
  RETURN NEW;
END $$;


--
-- Name: op_user_key_by_email(text); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_user_key_by_email(wanted text) RETURNS bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
BEGIN
  RETURN (SELECT u.user_key FROM users u
          WHERE (SELECT op_scope_is_deployment() AND op_actor_is_system())
            AND lower(u.email) = lower(wanted));
END $$;


--
-- Name: op_users_never_deleted(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_users_never_deleted() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path TO 'public', 'pg_temp'
    AS $$
BEGIN
  RAISE EXCEPTION
    'op_users_never_deleted: a person is never deleted, the row becomes a tombstone (accounts/deletion.py)'
    USING ERRCODE = 'restrict_violation';
END $$;


--
-- Name: op_video_cues_matching(tsquery, integer); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_video_cues_matching(q_query tsquery, q_max integer) RETURNS TABLE(caption_key bigint, seq integer)
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT c.caption_key, c.seq FROM public.video_caption_text AS c WHERE c.project_id = v_project AND c.text_fold @@ q_query LIMIT q_max;
END $$;


--
-- Name: op_video_frames_matching(tsquery, integer); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_video_frames_matching(q_query tsquery, q_max integer) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  RETURN QUERY SELECT DISTINCT l.video_frame_key FROM public.text_lines AS l WHERE l.project_id = v_project AND l.video_frame_key IS NOT NULL AND to_tsvector('public.op_simple', l.text) @@ q_query LIMIT q_max;
END $$;


--
-- Name: op_video_plate_fragment_keys(text, integer); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_video_plate_fragment_keys(q_frag text, q_max integer) RETURNS SETOF text
    LANGUAGE plpgsql STABLE SECURITY DEFINER ROWS 100
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    SET gin_fuzzy_search_limit TO '0'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  IF q_frag IS NULL OR length(q_frag) NOT BETWEEN 3 AND 64 OR q_max IS NULL OR q_max NOT BETWEEN 1 AND 10001
     OR strpos(q_frag, '%') > 0 OR strpos(q_frag, '_') > 0 OR strpos(q_frag, '\') > 0 OR strpos(q_frag, ' ') > 0 THEN
    RAISE EXCEPTION 'plate_fragment_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  RETURN QUERY SELECT DISTINCT r.text_key FROM public.video_still_boxes AS r
                WHERE r.project_id = v_project AND r.text_key IS NOT NULL AND r.text_key LIKE '%' || q_frag || '%'
                LIMIT q_max;
END $$;


--
-- Name: op_video_plate_near_keys(text, integer, integer); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_video_plate_near_keys(q_key text, q_edits integer, q_max integer) RETURNS SETOF text
    LANGUAGE plpgsql STABLE SECURITY DEFINER ROWS 100
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    SET gin_fuzzy_search_limit TO '0'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict(); v_keys text[];
BEGIN
  IF q_key IS NULL OR length(q_key) NOT BETWEEN 3 AND 12 OR strpos(q_key, ' ') > 0
     OR q_edits IS NULL OR q_edits NOT BETWEEN 1 AND 2 OR q_max IS NULL OR q_max NOT BETWEEN 1 AND 10001 THEN
    RAISE EXCEPTION 'plate_near_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  v_keys := txt.deletion_keys(q_key, q_edits);
  -- One GIN probe a deletion key (never one overlap of all of them): see txt.near_folds. OFFSET 0 keeps the probe a
  -- subquery of its own, so it is planned alone.
  RETURN QUERY SELECT d.k FROM
                 (SELECT DISTINCT m.text_key AS k FROM unnest(v_keys) AS u(del_key)
                    CROSS JOIN LATERAL (SELECT r.text_key FROM public.video_still_boxes AS r
                                         WHERE r.project_id = v_project AND r.text_key IS NOT NULL
                                           AND r.text_del_keys @> ARRAY[u.del_key] OFFSET 0) AS m
                   WHERE public.levenshtein_less_equal(m.text_key, q_key, q_edits) <= q_edits) AS d
               LIMIT q_max;
END $$;


--
-- Name: phone_marks_analysis_ledger(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_analysis_ledger() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t WHERE t.kind IN ('face_detector', 'face_grouping') AND t.state = 'done') t;
    ELSIF TG_OP = 'UPDATE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT n.* FROM new_rows n JOIN old_rows o ON n.photo_key = o.photo_key AND n.kind = o.kind WHERE ROW((n.state = 'done')) IS DISTINCT FROM ROW((o.state = 'done'))) t WHERE t.kind IN ('face_detector', 'face_grouping')) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = 3
      AND m.key2 = p.photo_key AND NOT m.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_entities(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_entities() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN

    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT t.project_id, 2, t.entity_key, 0, t.entity_id, NULL, true
    FROM old_rows t JOIN public.projects pr ON pr.id = t.project_id AND pr.kind = 'library'
    WHERE t.kind = 'album'
    ORDER BY t.project_id, t.entity_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_entity_state(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_entity_state() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN

    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT e.project_id, 2, e.entity_key, 0, e.entity_id, NULL, false
    FROM public.entities e JOIN public.projects pr ON pr.id = e.project_id AND pr.kind = 'library'
    WHERE e.kind = 'album' AND e.entity_key IN (SELECT t.entity_key FROM new_rows t WHERE t.kind = 'album')
    ORDER BY e.project_id, e.entity_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_exclusion_candidates(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_exclusion_candidates() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT t.* FROM new_rows t UNION ALL SELECT t.* FROM old_rows t) t) t;
    ELSIF TG_OP = 'DELETE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM old_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM old_rows t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = 3
      AND m.key2 = p.photo_key AND NOT m.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_face_state(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_face_state() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT f.photo_key ORDER BY f.photo_key) INTO v_keys FROM public.faces f WHERE f.face_key IN (SELECT t.face_key FROM (SELECT t.* FROM new_rows t) t);
    ELSIF TG_OP = 'UPDATE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT f.photo_key ORDER BY f.photo_key) INTO v_keys FROM public.faces f WHERE f.face_key IN (SELECT t.face_key FROM (SELECT t.* FROM (SELECT n.* FROM new_rows n JOIN old_rows o ON n.face_key = o.face_key WHERE ROW(n.person_entity_key, n.person_state) IS DISTINCT FROM ROW(o.person_entity_key, o.person_state)) t) t);
    ELSIF TG_OP = 'DELETE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM old_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT f.photo_key ORDER BY f.photo_key) INTO v_keys FROM public.faces f WHERE f.face_key IN (SELECT t.face_key FROM (SELECT t.* FROM old_rows t) t);
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = 3
      AND m.key2 = p.photo_key AND NOT m.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_faces(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_faces() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'DELETE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM old_rows t)
                       AND r.enabled AND r.subject_kind = 'person' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM old_rows t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = 3
      AND m.key2 = p.photo_key AND NOT m.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_item_state(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_item_state() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'class' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'class' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT n.* FROM new_rows n JOIN old_rows o ON n.item_key = o.item_key WHERE ROW(n.class_id) IS DISTINCT FROM ROW(o.class_id)) t) t;
    ELSIF TG_OP = 'DELETE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM old_rows t)
                       AND r.enabled AND r.subject_kind = 'class' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM old_rows t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = 3
      AND m.key2 = p.photo_key AND NOT m.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_library_videos(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_library_videos() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT n.* FROM new_rows n JOIN old_rows o ON n.photo_key = o.photo_key WHERE ROW(n.duration_s) IS DISTINCT FROM ROW(o.duration_s)) t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_membership_state(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_membership_state() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'DELETE' THEN
      UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id(), deleted = true
      FROM old_rows t
      WHERE t.subject_kind = 'photo' AND m.project_id = t.project_id AND m.kind = 3
        AND m.key1 = t.entity_key AND m.key2 = t.subject_key AND NOT m.deleted;
      IF EXISTS (SELECT 1 FROM public.exclusion_rules r
                 WHERE r.project_id IN (SELECT t.project_id FROM old_rows t)
                   AND r.enabled AND r.subject_kind = 'album' AND r.level IN ('hide')) THEN
        SELECT array_agg(DISTINCT t.subject_key ORDER BY t.subject_key) INTO v_keys FROM old_rows t
        WHERE t.subject_kind = 'photo' AND EXISTS (
          SELECT 1 FROM public.exclusion_rules r
          WHERE r.project_id = t.project_id AND r.enabled AND r.subject_kind = 'album'
            AND r.level IN ('hide') AND (r.subject ->> 'entity_key')::bigint = t.entity_key);
      END IF;
    ELSE
      INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
      SELECT t.project_id, 3, t.entity_key, t.subject_key, e.entity_id, p.image_id, false
      FROM new_rows t
      JOIN public.entities e ON e.entity_key = t.entity_key AND e.kind = 'album'
      JOIN public.photos p ON p.photo_key = t.subject_key
      JOIN public.projects pr ON pr.id = t.project_id AND pr.kind = 'library'
      WHERE t.subject_kind = 'photo'
      ORDER BY t.project_id, t.entity_key, t.subject_key
      ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
      IF EXISTS (SELECT 1 FROM public.exclusion_rules r
                 WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                   AND r.enabled AND r.subject_kind = 'album' AND r.level IN ('hide')) THEN
        SELECT array_agg(DISTINCT t.subject_key ORDER BY t.subject_key) INTO v_keys FROM new_rows t
        WHERE t.subject_kind = 'photo' AND EXISTS (
          SELECT 1 FROM public.exclusion_rules r
          WHERE r.project_id = t.project_id AND r.enabled AND r.subject_kind = 'album'
            AND r.level IN ('hide') AND (r.subject ->> 'entity_key')::bigint = t.entity_key);
      END IF;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = 3
      AND m.key2 = p.photo_key AND NOT m.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_photo_capture(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_photo_capture() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT n.* FROM new_rows n JOIN old_rows o ON n.photo_key = o.photo_key WHERE ROW(n.taken_local, n.taken_utc, n.offset_minutes, n.has_location, n.lat, n.lon, n.projection, n.hdr_kind) IS DISTINCT FROM ROW(o.taken_local, o.taken_utc, o.offset_minutes, o.has_location, o.lat, o.lon, o.projection, o.hdr_kind)) t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_photo_derivatives(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_photo_derivatives() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT n.* FROM new_rows n JOIN old_rows o ON n.photo_key = o.photo_key WHERE ROW(n.thumbhash, n.aspect) IS DISTINCT FROM ROW(o.thumbhash, o.aspect)) t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_photo_exclusions(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_photo_exclusions() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT t.* FROM new_rows t UNION ALL SELECT t.* FROM old_rows t) t) t;
    ELSIF TG_OP = 'DELETE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM old_rows t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = 3
      AND m.key2 = p.photo_key AND NOT m.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_photo_files(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_photo_files() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT t.* FROM new_rows t UNION ALL SELECT t.* FROM old_rows t) t) t;
    ELSIF TG_OP = 'DELETE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM old_rows t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_photo_places(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_photo_places() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT n.* FROM new_rows n JOIN old_rows o ON n.photo_key = o.photo_key WHERE ROW(n.geonames_id, n.country_code, n.admin1, n.admin2, n.locality, n.point_gers_id) IS DISTINCT FROM ROW(o.geonames_id, o.country_code, o.admin1, o.admin2, o.locality, o.point_gers_id)) t) t;
    ELSIF TG_OP = 'DELETE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM old_rows t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_photo_search(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_photo_search() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'text' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM new_rows t)
                       AND r.enabled AND r.subject_kind = 'text' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT n.* FROM new_rows n JOIN old_rows o ON n.photo_key = o.photo_key WHERE ROW(n.doc) IS DISTINCT FROM ROW(o.doc)) t) t;
    ELSIF TG_OP = 'DELETE' THEN
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM old_rows t)
                       AND r.enabled AND r.subject_kind = 'text' AND r.level IN ('hide')) THEN
        RETURN NULL;
      END IF;
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM old_rows t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = 3
      AND m.key2 = p.photo_key AND NOT m.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_photo_state(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_photo_state() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'INSERT' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM new_rows t) t;
    ELSIF TG_OP = 'UPDATE' THEN
      SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys FROM (SELECT t.* FROM (SELECT n.* FROM new_rows n JOIN old_rows o ON n.photo_key = o.photo_key WHERE ROW(n.taken_local, n.taken_utc, n.favourite, n.pick, n.hidden, n.archived, n.trashed_at, n.title, n.caption, n.stack_pick_group, n.lat, n.lon, n.media_kind, n.locked) IS DISTINCT FROM ROW(o.taken_local, o.taken_utc, o.favourite, o.pick, o.hidden, o.archived, o.trashed_at, o.title, o.caption, o.stack_pick_group, o.lat, o.lon, o.media_kind, o.locked)) t) t;
    END IF;
    IF v_keys IS NULL THEN
      RETURN NULL;
    END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = 3
      AND m.key2 = p.photo_key AND NOT m.deleted;
    RETURN NULL;
  END $$;


--
-- Name: phone_marks_photos(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.phone_marks_photos() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
    IF TG_OP = 'UPDATE' THEN
      SELECT array_agg(DISTINCT n.photo_key ORDER BY n.photo_key) INTO v_keys
      FROM new_rows n JOIN old_rows o ON o.photo_key = n.photo_key
      WHERE ROW(n.content_sha256, n.imohash) IS DISTINCT FROM ROW(o.content_sha256, o.imohash);
      IF v_keys IS NULL THEN
        RETURN NULL;
      END IF;
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, 1, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = 'library'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    ELSE
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT t.project_id, 1, t.photo_key, 0, t.image_id, NULL, true
    FROM old_rows t JOIN public.projects pr ON pr.id = t.project_id AND pr.kind = 'library'
    ORDER BY t.project_id, t.photo_key
    ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted;
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id(), deleted = true
    FROM old_rows t
    WHERE m.project_id = t.project_id AND m.kind = 3 AND m.key2 = t.photo_key
      AND NOT m.deleted;
    END IF;
    RETURN NULL;
  END $$;


--
-- Name: project_data_sizes_apply(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.project_data_sizes_apply() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $_$
  DECLARE
    the_slot smallint := (hashtext(TG_TABLE_NAME::text || pg_current_xact_id()::text) & 15)::smallint;
    row_size text := CASE TG_ARGV[0] WHEN 'items' THEN '8 + 16 + 8 + 16 + 4 + 4 + 4 + 8 + 4 + 2' WHEN 'text_lines' THEN '8 + 16 + 8 + 8 + 4 + 2 + octet_length(r.text) + coalesce(octet_length(r.text_raw), 0) + 4 * cardinality(r.box_norm) + 4 * coalesce(cardinality(r.polygon), 0) + 4 + 4 + 4 + coalesce(octet_length(r.language), 0) + 8' WHEN 'vector' THEN '8 + 16 + 4 + 2 * vector_dims(r.embedding)' WHEN 'uploaded_originals' THEN 'r.size_bytes' END;
    row_keep text := CASE TG_ARGV[0] WHEN 'uploaded_originals' THEN 'starts_with(r.storage_key, ''store/'')' ELSE 'true' END;
    counted text := CASE WHEN TG_ARGV[0] = 'vector' THEN TG_TABLE_NAME::text ELSE TG_ARGV[0] END;
    bytes_of text;
    rows_of text;
    delta text;
    changed record;
  BEGIN
    IF row_size IS NULL THEN
      RAISE EXCEPTION 'size counter: no row size named %', TG_ARGV[0];
    END IF;
    -- a row the kind does not count adds nothing, whichever statement moved it
    bytes_of := format('CASE WHEN %s THEN %s ELSE 0 END', row_keep, row_size);
    rows_of := format('CASE WHEN %s THEN 1 ELSE 0 END', row_keep);
    IF TG_OP = 'INSERT' THEN
      delta := format('SELECT r.project_id, sum(%1$s)::bigint AS bytes, sum(%2$s)::bigint AS rows FROM new_rows r GROUP BY r.project_id HAVING sum(%1$s) <> 0 OR sum(%2$s) <> 0', bytes_of, rows_of);
    ELSIF TG_OP = 'DELETE' THEN
      delta := format('SELECT r.project_id, -sum(%1$s)::bigint AS bytes, -sum(%2$s)::bigint AS rows FROM old_rows r GROUP BY r.project_id HAVING sum(%1$s) <> 0 OR sum(%2$s) <> 0', bytes_of, rows_of);
    ELSE
      delta := format(
        'SELECT u.project_id, sum(u.bytes)::bigint AS bytes, sum(u.rows)::bigint AS rows FROM ('
        'SELECT r.project_id, (%1$s)::bigint AS bytes, (%2$s)::bigint AS rows FROM new_rows r UNION ALL '
        'SELECT r.project_id, -(%1$s)::bigint, -(%2$s)::bigint FROM old_rows r) u GROUP BY u.project_id '
        'HAVING sum(u.bytes) <> 0 OR sum(u.rows) <> 0', bytes_of, rows_of);
    END IF;
    FOR changed IN EXECUTE format(
      'SELECT g.* FROM (%s) g WHERE EXISTS (SELECT 1 FROM projects p WHERE p.id = g.project_id) '
      'ORDER BY g.project_id', delta)
    LOOP
      -- a slot row nobody holds: a writer never waits for a lock here, so two transactions that
      -- touch two counted tables in opposite orders cannot deadlock on the counters
      UPDATE project_data_sizes d SET bytes = d.bytes + changed.bytes, rows = d.rows + changed.rows
      WHERE d.project_id = changed.project_id AND d.kind = counted AND d.slot = (
        SELECT s.slot FROM project_data_sizes s
        WHERE s.project_id = changed.project_id AND s.kind = counted
        ORDER BY s.slot FOR UPDATE SKIP LOCKED LIMIT 1);
      IF NOT FOUND THEN
        -- no slot row, or every one is held: take the slot of this transaction (waits only when that
        -- very row is held)
        INSERT INTO project_data_sizes AS d (project_id, kind, slot, bytes, rows)
        VALUES (changed.project_id, counted, the_slot, changed.bytes, changed.rows)
        ON CONFLICT (project_id, kind, slot) DO UPDATE SET bytes = d.bytes + EXCLUDED.bytes, rows = d.rows + EXCLUDED.rows;
      END IF;
    END LOOP;
    RETURN NULL;
  END $_$;


--
-- Name: project_data_sizes_truncate(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.project_data_sizes_truncate() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
  BEGIN
    -- a trigger made before the kinds had names has no argument: its kind is its table's
    DELETE FROM project_data_sizes WHERE kind = CASE
      WHEN coalesce(TG_ARGV[0], 'vector') = 'vector' THEN TG_TABLE_NAME::text ELSE TG_ARGV[0] END;
    RETURN NULL;
  END $$;


--
-- Name: box_text_count(bigint[], integer); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.box_text_count(q_item_keys bigint[], q_cap integer) RETURNS integer
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  IF q_cap IS NULL OR q_cap NOT BETWEEN 1 AND 100000
     OR (q_item_keys IS NOT NULL AND cardinality(q_item_keys) > 10000) THEN
    RAISE EXCEPTION 'text_count_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  -- The rows of the bound project's copy for the given items (every row of the project when the keys are null),
  -- at most q_cap: the purge's count of the plate text this copy holds, read only.
  RETURN (SELECT count(*)::integer FROM
            (SELECT 1 FROM txt.item_box_text AS t
              WHERE t.project_id = v_project AND (q_item_keys IS NULL OR t.item_key = ANY(q_item_keys))
              LIMIT q_cap) AS c);
END $$;


--
-- Name: box_text_has(bigint, text); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.box_text_has(q_item_key bigint, q_frag text) RETURNS boolean
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  IF q_item_key IS NULL OR q_frag IS NULL OR length(q_frag) NOT BETWEEN 3 AND 64
     OR strpos(q_frag, '%') > 0 OR strpos(q_frag, '_') > 0 OR strpos(q_frag, '\') > 0 OR strpos(q_frag, ' ') > 0 THEN
    RAISE EXCEPTION 'text_fragment_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  RETURN EXISTS (SELECT 1 FROM txt.item_box_text AS t
                 WHERE t.item_key = q_item_key AND t.project_id = v_project AND t.folds LIKE '%' || q_frag || '%');
END $$;


--
-- Name: deletion_keys(text, integer); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.deletion_keys(q_text text, q_max_edits integer) RETURNS text[]
    LANGUAGE plpgsql IMMUTABLE STRICT PARALLEL SAFE
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
#variable_conflict error
BEGIN
  IF q_max_edits NOT BETWEEN 0 AND 2 THEN
    RAISE EXCEPTION 'text_deletion_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  -- SymSpell's deletion neighbourhood: every string of one to twelve characters left when up to q_max_edits
  -- characters are removed from a space-separated token (the token itself too). Two strings within that many
  -- edits share a key, so an overlap of the arrays finds every candidate and levenshtein_less_equal rules out
  -- the rest. A longer token is not keyed, and the empty string is never a key.
  RETURN (SELECT coalesce(array_agg(DISTINCT v.k ORDER BY v.k), '{}'::text[])
            FROM unnest(string_to_array(q_text, ' ')) AS w(tok)
            CROSS JOIN LATERAL (
              SELECT w.tok AS k
              UNION ALL
              SELECT substr(w.tok, 1, g.i - 1) || substr(w.tok, g.i + 1)
                FROM generate_series(1, length(w.tok)) AS g(i) WHERE q_max_edits >= 1
              UNION ALL
              SELECT substr(w.tok, 1, g.i - 1) || substr(w.tok, g.i + 1, h.j - g.i - 1) || substr(w.tok, h.j + 1)
                FROM generate_series(1, length(w.tok)) AS g(i)
                CROSS JOIN generate_series(1, length(w.tok)) AS h(j) WHERE q_max_edits >= 2 AND h.j > g.i
            ) AS v
           WHERE length(w.tok) BETWEEN 1 AND 12 AND v.k <> '');
END $$;


--
-- Name: fragment_items(text, integer); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.fragment_items(q_frag text, q_max_items integer) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    SET gin_fuzzy_search_limit TO '0'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  IF q_frag IS NULL OR length(q_frag) NOT BETWEEN 3 AND 64
     OR q_max_items IS NULL OR q_max_items NOT BETWEEN 1 AND 10001
     OR strpos(q_frag, '%') > 0 OR strpos(q_frag, '_') > 0 OR strpos(q_frag, '\') > 0 OR strpos(q_frag, ' ') > 0 THEN
    RAISE EXCEPTION 'text_fragment_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  RETURN QUERY SELECT t.item_key FROM txt.item_box_text AS t
               WHERE t.project_id = v_project AND t.folds LIKE '%' || q_frag || '%'
               LIMIT q_max_items;
END $$;


--
-- Name: fuzzy_items(text, real, integer); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.fuzzy_items(q_key text, q_threshold real, q_max_items integer) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    SET gin_fuzzy_search_limit TO '0'
    SET "pg_trgm.word_similarity_threshold" TO '0.6'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  IF q_key IS NULL OR length(q_key) NOT BETWEEN 1 AND 64
     OR q_threshold IS NULL OR q_threshold NOT BETWEEN 0.1 AND 1
     OR q_max_items IS NULL OR q_max_items NOT BETWEEN 1 AND 10001
     OR strpos(q_key, '%') > 0 OR strpos(q_key, '_') > 0 OR strpos(q_key, '\') > 0 OR strpos(q_key, ' ') > 0 THEN
    RAISE EXCEPTION 'text_fuzzy_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  PERFORM set_config('pg_trgm.word_similarity_threshold', q_threshold::text, true);
  RETURN QUERY SELECT t.item_key FROM txt.item_box_text AS t
               WHERE t.project_id = v_project AND q_key OPERATOR(public.<%) t.folds
               LIMIT q_max_items;
END $$;


--
-- Name: line_text_has(bigint, text[]); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.line_text_has(q_item_key bigint, q_words text[]) RETURNS boolean
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  IF q_item_key IS NULL OR q_words IS NULL OR cardinality(q_words) NOT BETWEEN 1 AND 16
     OR EXISTS (SELECT 1 FROM unnest(q_words) AS u(w)
                WHERE u.w IS NULL OR length(u.w) NOT BETWEEN 1 AND 64 OR strpos(u.w, '%') > 0
                   OR strpos(u.w, '_') > 0 OR strpos(u.w, '\') > 0 OR strpos(u.w, ' ') > 0) THEN
    RAISE EXCEPTION 'text_words_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  RETURN EXISTS (SELECT 1 FROM txt.item_line_text AS t
                 WHERE t.item_key = q_item_key AND t.project_id = v_project
                   AND NOT EXISTS (SELECT 1 FROM unnest(q_words) AS u(w)
                                   WHERE strpos(' ' || t.words, ' ' || u.w) = 0));
END $$;


--
-- Name: lookalike_key(text); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.lookalike_key(q_text text) RETURNS text
    LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
    SET search_path TO 'pg_catalog', 'pg_temp'
    RETURN translate(q_text, 'OQDIZSGB'::text, '00012568'::text);


--
-- Name: near_folds(text, integer, integer); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.near_folds(q_key text, q_max_edits integer, q_max integer) RETURNS SETOF text
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    SET gin_fuzzy_search_limit TO '0'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict(); v_keys text[];
BEGIN
  IF q_key IS NULL OR length(q_key) NOT BETWEEN 3 AND 12 OR strpos(q_key, ' ') > 0
     OR q_max_edits IS NULL OR q_max_edits NOT BETWEEN 1 AND 2
     OR q_max IS NULL OR q_max NOT BETWEEN 1 AND 10001 THEN
    RAISE EXCEPTION 'text_near_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  v_keys := txt.deletion_keys(q_key, q_max_edits);
  -- One GIN probe a key (`del_keys @> ARRAY[key]`), never one overlap of all the keys at once: the planner prices an array
  -- overlap as the union of the keys' independent frequencies (array_selfuncs.c, mcelem_array_overlap_selec),
  -- which for ~70 keys that rows share is a large share of the table, and it then reads the table in order
  -- instead of the index. A probe by one key is priced by that key and always uses the index.
  -- OFFSET 0 keeps the probe a subquery of its own (the planner pulls up a subquery that has no LIMIT or OFFSET, then
  -- may join it the other way round: the table as the outer relation, a sequential scan, and the key test as a join
  -- filter of every row against every key, which costs within a few percent of the probes at random_page_cost 4 and
  -- more at higher values). Planned alone, the probe by one key is the index at any cost setting.
  RETURN QUERY SELECT d.tok FROM
                 (SELECT DISTINCT u.tok FROM unnest(v_keys) AS k(del_key)
                    CROSS JOIN LATERAL (SELECT t.folds FROM txt.item_box_text AS t
                                         WHERE t.project_id = v_project AND t.del_keys @> ARRAY[k.del_key]
                                         OFFSET 0) AS m
                    CROSS JOIN LATERAL unnest(string_to_array(m.folds, ' ')) AS u(tok)
                   WHERE length(u.tok) <= 12
                     AND public.levenshtein_less_equal(u.tok, q_key, q_max_edits) <= q_max_edits) AS d
               LIMIT q_max;
END $$;


--
-- Name: put_box_text(bigint[], text[]); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.put_box_text(q_item_keys bigint[], q_folds text[]) RETURNS integer
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict(); v_n integer;
BEGIN
  IF q_item_keys IS NULL OR q_folds IS NULL OR cardinality(q_item_keys) <> cardinality(q_folds)
     OR cardinality(q_item_keys) > 10000 THEN
    RAISE EXCEPTION 'text_put_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  DELETE FROM txt.item_box_text AS t USING
    (SELECT u.k FROM unnest(q_item_keys, q_folds) AS u(k, f)
       JOIN public.items AS i ON i.item_key = u.k AND i.project_id = v_project WHERE u.f IS NULL) AS d
  WHERE t.item_key = d.k AND t.project_id = v_project;
  INSERT INTO txt.item_box_text AS t (item_key, project_id, folds, del_keys)
    SELECT u.k, v_project, u.f, txt.deletion_keys(u.f, 2) FROM unnest(q_item_keys, q_folds) AS u(k, f)
      JOIN public.items AS i ON i.item_key = u.k AND i.project_id = v_project
     WHERE u.f IS NOT NULL ORDER BY u.k
  ON CONFLICT (item_key) DO UPDATE SET folds = EXCLUDED.folds, del_keys = EXCLUDED.del_keys
    WHERE t.project_id = v_project AND t.folds IS DISTINCT FROM EXCLUDED.folds;
  GET DIAGNOSTICS v_n = ROW_COUNT;
  RETURN v_n;
END $$;


--
-- Name: put_line_text(bigint[], text[]); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.put_line_text(q_item_keys bigint[], q_words text[]) RETURNS integer
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict(); v_n integer;
BEGIN
  IF q_item_keys IS NULL OR q_words IS NULL OR cardinality(q_item_keys) <> cardinality(q_words)
     OR cardinality(q_item_keys) > 10000 THEN
    RAISE EXCEPTION 'text_put_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  DELETE FROM txt.item_line_text AS t USING
    (SELECT u.k FROM unnest(q_item_keys, q_words) AS u(k, w)
       JOIN public.items AS i ON i.item_key = u.k AND i.project_id = v_project WHERE u.w IS NULL) AS d
  WHERE t.item_key = d.k AND t.project_id = v_project;
  INSERT INTO txt.item_line_text AS t (item_key, project_id, words)
    SELECT u.k, v_project, u.w FROM unnest(q_item_keys, q_words) AS u(k, w)
      JOIN public.items AS i ON i.item_key = u.k AND i.project_id = v_project
     WHERE u.w IS NOT NULL ORDER BY u.k
  ON CONFLICT (item_key) DO UPDATE SET words = EXCLUDED.words
    WHERE t.project_id = v_project AND t.words IS DISTINCT FROM EXCLUDED.words;
  GET DIAGNOSTICS v_n = ROW_COUNT;
  RETURN v_n;
END $$;


--
-- Name: word_items(text[], integer); Type: FUNCTION; Schema: txt; Owner: -
--

CREATE FUNCTION txt.word_items(q_words text[], q_max_items integer) RETURNS SETOF bigint
    LANGUAGE plpgsql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    SET plan_cache_mode TO 'force_custom_plan'
    SET gin_fuzzy_search_limit TO '0'
    AS $$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict(); v_longest text;
BEGIN
  IF q_words IS NULL OR cardinality(q_words) NOT BETWEEN 1 AND 16
     OR q_max_items IS NULL OR q_max_items NOT BETWEEN 1 AND 10001
     OR EXISTS (SELECT 1 FROM unnest(q_words) AS u(w)
                WHERE u.w IS NULL OR length(u.w) NOT BETWEEN 1 AND 64 OR strpos(u.w, '%') > 0
                   OR strpos(u.w, '_') > 0 OR strpos(u.w, '\') > 0 OR strpos(u.w, ' ') > 0) THEN
    RAISE EXCEPTION 'text_words_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  SELECT u.w INTO v_longest FROM unnest(q_words) AS u(w) ORDER BY length(u.w) DESC, u.w LIMIT 1;
  IF length(v_longest) < 3 THEN
    RAISE EXCEPTION 'text_words_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  RETURN QUERY SELECT t.item_key FROM txt.item_line_text AS t
               WHERE t.project_id = v_project
                 AND t.words LIKE '%' || v_longest || '%'
                 AND NOT EXISTS (SELECT 1 FROM unnest(q_words) AS u(w)
                                 WHERE strpos(' ' || t.words, ' ' || u.w) = 0)
               LIMIT q_max_items;
END $$;


--
-- Name: op_simple; Type: TEXT SEARCH CONFIGURATION; Schema: public; Owner: -
--

CREATE TEXT SEARCH CONFIGURATION public.op_simple (
    PARSER = pg_catalog."default" );

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR asciiword WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR word WITH public.unaccent, simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR numword WITH public.unaccent, simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR email WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR url WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR host WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR sfloat WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR version WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR hword_numpart WITH public.unaccent, simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR hword_part WITH public.unaccent, simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR hword_asciipart WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR numhword WITH public.unaccent, simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR asciihword WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR hword WITH public.unaccent, simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR url_path WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR file WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR "float" WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR "int" WITH simple;

ALTER TEXT SEARCH CONFIGURATION public.op_simple
    ADD MAPPING FOR uint WITH simple;


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: album_shares; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.album_shares (
    share_key bigint NOT NULL,
    project_id uuid NOT NULL,
    share_id uuid DEFAULT uuidv7() NOT NULL,
    album_entity_key bigint NOT NULL,
    details text NOT NULL,
    allow_download boolean DEFAULT true NOT NULL,
    comments_enabled boolean DEFAULT true NOT NULL,
    created_by_user_key bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    include_plate_text boolean DEFAULT false NOT NULL,
    CONSTRAINT ck_album_shares_details CHECK ((details = ANY (ARRAY['keep'::text, 'coarse'::text, 'drop'::text, 'strip'::text])))
);

ALTER TABLE ONLY public.album_shares FORCE ROW LEVEL SECURITY;


--
-- Name: album_shares_share_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.album_shares ALTER COLUMN share_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.album_shares_share_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: alembic_version; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.alembic_version (
    version_num character varying(32) NOT NULL
);


--
-- Name: analysers; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.analysers (
    analyser_id integer NOT NULL,
    kind text NOT NULL,
    name text NOT NULL,
    version text NOT NULL,
    config_sha256 text NOT NULL,
    config_ref jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_analysers_kind CHECK ((kind = ANY (ARRAY['detector'::text, 'open_vocab'::text, 'region_stage'::text, 'text_reader'::text, 'vlm'::text, 'classifier'::text, 'probe'::text, 'score'::text, 'projection'::text, 'capture_parser'::text, 'encoder'::text, 'face_detector'::text, 'assist'::text, 'raw_label_clustering'::text, 'import'::text, 'renditions'::text, 'face_grouping'::text, 'geocoder'::text, 'events'::text, 'memories'::text, 'exclusion_sweep'::text, 'text_vote'::text, 'meanings'::text, 'signals'::text, 'face_drawn'::text, 'face_region_import'::text, 'video_analysis'::text, 'video_tracks'::text, 'video_captions'::text, 'video_highlight'::text, 'video_objects'::text, 'video_transcript'::text, 'graph'::text, 'plate_boxes'::text, 'plate_read'::text, 'video_track_places'::text, 'video_object_reads'::text, 'face_expressions'::text, 'focus_grid'::text])))
);


--
-- Name: analysers_analyser_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.analysers ALTER COLUMN analyser_id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.analysers_analyser_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: analysis_ledger; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.analysis_ledger (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    kind text NOT NULL,
    analyser_id integer NOT NULL,
    state text NOT NULL,
    reason text,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_analysis_ledger_state CHECK ((state = ANY (ARRAY['pending'::text, 'done'::text, 'failed'::text, 'skipped'::text])))
)
WITH (fillfactor='90');

ALTER TABLE ONLY public.analysis_ledger FORCE ROW LEVEL SECURITY;


--
-- Name: api_keys; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.api_keys (
    key_key bigint NOT NULL,
    id uuid DEFAULT uuidv7() NOT NULL,
    kind text NOT NULL,
    user_key bigint,
    service_name text,
    job_id uuid,
    project_id uuid,
    name text NOT NULL,
    prefix text NOT NULL,
    secret_sha256 bytea NOT NULL,
    scopes text[] NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    last_used_at timestamp with time zone,
    expires_at timestamp with time zone,
    revoked_at timestamp with time zone,
    CONSTRAINT ck_api_keys_job_expires CHECK (((kind <> 'job'::text) OR (expires_at IS NOT NULL))),
    CONSTRAINT ck_api_keys_job_id CHECK (((kind = 'job'::text) = (job_id IS NOT NULL))),
    CONSTRAINT ck_api_keys_kind CHECK ((kind = ANY (ARRAY['person'::text, 'job'::text, 'service'::text]))),
    CONSTRAINT ck_api_keys_prefix_len CHECK ((length(prefix) = 8)),
    CONSTRAINT ck_api_keys_scopes CHECK (((scopes <@ ARRAY['library.read'::text, 'library.write'::text, 'upload'::text, 'curation.read'::text, 'curation.write'::text, 'inference'::text, 'admin'::text, 'events.publish'::text]) AND (cardinality(scopes) >= 1))),
    CONSTRAINT ck_api_keys_secret_len CHECK ((length(secret_sha256) = 32)),
    CONSTRAINT ck_api_keys_service_name CHECK (((kind = 'service'::text) = (service_name IS NOT NULL))),
    CONSTRAINT ck_api_keys_service_no_user CHECK (((kind = 'service'::text) = (user_key IS NULL)))
);

ALTER TABLE ONLY public.api_keys FORCE ROW LEVEL SECURITY;


--
-- Name: api_keys_key_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.api_keys ALTER COLUMN key_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.api_keys_key_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: assist_answers; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assist_answers (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    run_id uuid NOT NULL,
    run_created_at timestamp with time zone NOT NULL,
    class_name text,
    class_confidence text,
    attributes jsonb DEFAULT '[]'::jsonb NOT NULL,
    box_attributes jsonb DEFAULT '[]'::jsonb NOT NULL
)
WITH (fillfactor='90');

ALTER TABLE ONLY public.assist_answers FORCE ROW LEVEL SECURITY;


--
-- Name: assist_loop_budget_ledger; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assist_loop_budget_ledger (
    id bigint NOT NULL,
    run_id uuid NOT NULL,
    request_id uuid NOT NULL,
    pool text NOT NULL,
    unit text NOT NULL,
    entry text NOT NULL,
    amount bigint NOT NULL,
    fencing_token bigint NOT NULL,
    at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_assist_loop_budget_ledger_entry CHECK ((entry = ANY (ARRAY['reserve'::text, 'settle'::text, 'release'::text, 'forfeit'::text])))
);

ALTER TABLE ONLY public.assist_loop_budget_ledger FORCE ROW LEVEL SECURITY;


--
-- Name: assist_loop_budget_ledger_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.assist_loop_budget_ledger ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.assist_loop_budget_ledger_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: assist_loop_budgets; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assist_loop_budgets (
    run_id uuid NOT NULL,
    pool text NOT NULL,
    unit text NOT NULL,
    limit_value bigint,
    reserved bigint DEFAULT '0'::bigint NOT NULL,
    spent bigint DEFAULT '0'::bigint NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_assist_loop_budgets_limit_value CHECK (((limit_value IS NULL) OR (limit_value >= 0))),
    CONSTRAINT ck_assist_loop_budgets_no_over_reserve CHECK (((unit = 'prompt_tokens'::text) OR (limit_value IS NULL) OR ((spent + reserved) <= limit_value))),
    CONSTRAINT ck_assist_loop_budgets_pool CHECK ((pool = ANY (ARRAY['vlm'::text, 'audit'::text]))),
    CONSTRAINT ck_assist_loop_budgets_reserved CHECK ((reserved >= 0)),
    CONSTRAINT ck_assist_loop_budgets_spent CHECK ((spent >= 0)),
    CONSTRAINT ck_assist_loop_budgets_unit CHECK ((unit = ANY (ARRAY['crops'::text, 'requests'::text, 'prompt_tokens'::text, 'completion_tokens'::text, 'wall_s'::text])))
);

ALTER TABLE ONLY public.assist_loop_budgets FORCE ROW LEVEL SECURITY;


--
-- Name: assist_loop_iterations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assist_loop_iterations (
    run_id uuid NOT NULL,
    ordinal integer NOT NULL,
    status text NOT NULL,
    counts jsonb DEFAULT '{}'::jsonb NOT NULL,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    closed_at timestamp with time zone,
    CONSTRAINT ck_assist_loop_iterations_closed_iff_closed_at CHECK (((status = 'closed'::text) = (closed_at IS NOT NULL))),
    CONSTRAINT ck_assist_loop_iterations_ordinal CHECK ((ordinal >= 1)),
    CONSTRAINT ck_assist_loop_iterations_status CHECK ((status = ANY (ARRAY['open'::text, 'closed'::text])))
);

ALTER TABLE ONLY public.assist_loop_iterations FORCE ROW LEVEL SECURITY;


--
-- Name: assist_loop_nodes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assist_loop_nodes (
    run_id uuid NOT NULL,
    path text NOT NULL,
    iteration integer NOT NULL,
    parent_path text,
    level smallint NOT NULL,
    member_count integer NOT NULL,
    eligible_count integer NOT NULL,
    membership_digest text NOT NULL,
    snapshot_storage_key text NOT NULL,
    step text NOT NULL,
    decision text,
    class_name text,
    answered integer,
    agree integer,
    bound double precision,
    distribution jsonb,
    admitted_crops integer,
    admitted_requests integer,
    label_op_id uuid,
    items_propagated integer DEFAULT 0 NOT NULL,
    skipped jsonb DEFAULT '{}'::jsonb NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_assist_loop_nodes_decision CHECK ((decision = ANY (ARRAY['pass'::text, 'split'::text, 'review_leaf'::text, 'review_small'::text, 'stale'::text, 'unvisited'::text]))),
    CONSTRAINT ck_assist_loop_nodes_done_iff_decided CHECK (((step = 'done'::text) = (decision IS NOT NULL))),
    CONSTRAINT ck_assist_loop_nodes_eligible_count CHECK ((eligible_count >= 0)),
    CONSTRAINT ck_assist_loop_nodes_level CHECK ((level >= 0)),
    CONSTRAINT ck_assist_loop_nodes_member_count CHECK ((member_count >= 0)),
    CONSTRAINT ck_assist_loop_nodes_path CHECK ((path ~ '^r[0-9]+(\.[0-9]+)*$'::text)),
    CONSTRAINT ck_assist_loop_nodes_step CHECK ((step = ANY (ARRAY['open'::text, 'admitted'::text, 'asked'::text, 'gated'::text, 'propagating'::text, 'done'::text])))
);

ALTER TABLE ONLY public.assist_loop_nodes FORCE ROW LEVEL SECURITY;


--
-- Name: assist_loop_proposals; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assist_loop_proposals (
    run_id uuid NOT NULL,
    item_id text NOT NULL,
    role text NOT NULL,
    proposer_kind text NOT NULL,
    proposer_ref text NOT NULL,
    request_id uuid NOT NULL,
    outcome text NOT NULL,
    class_name text,
    new_class_name text,
    attributes jsonb,
    item_write text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_assist_loop_proposals_answered_has_class CHECK (((outcome = 'answered'::text) = ((class_name IS NOT NULL) OR (new_class_name IS NOT NULL)))),
    CONSTRAINT ck_assist_loop_proposals_item_write CHECK ((item_write = ANY (ARRAY['written'::text, 'locked'::text, 'token_changed'::text, 'not_attempted'::text]))),
    CONSTRAINT ck_assist_loop_proposals_outcome CHECK ((outcome = ANY (ARRAY['answered'::text, 'unreadable'::text, 'failed'::text]))),
    CONSTRAINT ck_assist_loop_proposals_proposer_kind CHECK ((proposer_kind = 'vlm'::text)),
    CONSTRAINT ck_assist_loop_proposals_role CHECK ((role = ANY (ARRAY['primary'::text, 'audit'::text])))
);

ALTER TABLE ONLY public.assist_loop_proposals FORCE ROW LEVEL SECURITY;


--
-- Name: assist_loop_reviews; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assist_loop_reviews (
    id uuid DEFAULT uuidv7() NOT NULL,
    run_id uuid NOT NULL,
    item_id text NOT NULL,
    queue text NOT NULL,
    machine_source text NOT NULL,
    machine_class_name text,
    shown_class_name text,
    decision text NOT NULL,
    human_class_name text,
    served_at timestamp with time zone NOT NULL,
    decided_at timestamp with time zone DEFAULT now() NOT NULL,
    active_ms integer,
    batch_size smallint DEFAULT '1'::smallint NOT NULL,
    label_op_id uuid,
    reviewer text NOT NULL,
    reviewer_user_key bigint DEFAULT public.op_scope_user(),
    CONSTRAINT ck_assist_loop_reviews_active_ms CHECK (((active_ms >= 0) AND (active_ms <= 600000))),
    CONSTRAINT ck_assist_loop_reviews_batch_size CHECK (((batch_size >= 1) AND (batch_size <= 200))),
    CONSTRAINT ck_assist_loop_reviews_blind_audit_hides_class CHECK (((queue <> 'blind_audit'::text) OR (shown_class_name IS NULL))),
    CONSTRAINT ck_assist_loop_reviews_decision CHECK ((decision = ANY (ARRAY['accept'::text, 'correct'::text, 'reject'::text, 'skip'::text]))),
    CONSTRAINT ck_assist_loop_reviews_human_class_iff_accepted CHECK (((decision = ANY (ARRAY['accept'::text, 'correct'::text])) = (human_class_name IS NOT NULL))),
    CONSTRAINT ck_assist_loop_reviews_machine_source CHECK ((machine_source = ANY (ARRAY['propagated'::text, 'direct'::text, 'proposal_only'::text]))),
    CONSTRAINT ck_assist_loop_reviews_queue CHECK ((queue = ANY (ARRAY['verify'::text, 'blind_audit'::text])))
);

ALTER TABLE ONLY public.assist_loop_reviews FORCE ROW LEVEL SECURITY;


--
-- Name: assist_loop_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assist_loop_runs (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    job_id uuid NOT NULL,
    preset_config_id uuid,
    preset_revision integer,
    request jsonb NOT NULL,
    strategy text NOT NULL,
    seed bigint NOT NULL,
    pinned jsonb NOT NULL,
    stop_reason text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL,
    created_by_user_key bigint DEFAULT public.op_scope_user(),
    CONSTRAINT ck_assist_loop_runs_preset_pair CHECK (((preset_config_id IS NULL) = (preset_revision IS NULL))),
    CONSTRAINT ck_assist_loop_runs_stop_reason CHECK ((stop_reason = ANY (ARRAY['done'::text, 'budget_crops'::text, 'budget_requests'::text, 'budget_tokens'::text, 'budget_time'::text, 'vlm_failed'::text]))),
    CONSTRAINT ck_assist_loop_runs_strategy CHECK ((strategy = 'cluster_sampled'::text))
);

ALTER TABLE ONLY public.assist_loop_runs FORCE ROW LEVEL SECURITY;


--
-- Name: assist_loop_selections; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assist_loop_selections (
    run_id uuid NOT NULL,
    item_id text NOT NULL,
    purpose text NOT NULL,
    node_path text,
    iteration integer NOT NULL,
    score double precision,
    draw_rank integer NOT NULL,
    selected_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_assist_loop_selections_purpose CHECK ((purpose = ANY (ARRAY['node_draw'::text, 'node_topup'::text, 'redraw'::text, 'audit'::text, 'blind_audit'::text])))
);

ALTER TABLE ONLY public.assist_loop_selections FORCE ROW LEVEL SECURITY;


--
-- Name: audit_events; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.audit_events (
    event_key bigint NOT NULL,
    id uuid DEFAULT uuidv7() NOT NULL,
    at timestamp with time zone DEFAULT now() NOT NULL,
    kind text NOT NULL,
    outcome text NOT NULL,
    actor_user_key bigint,
    subject_user_key bigint,
    session_id uuid,
    api_key_id uuid,
    project_id uuid,
    ip inet,
    user_agent text DEFAULT ''::text NOT NULL,
    detail jsonb DEFAULT '{}'::jsonb NOT NULL,
    CONSTRAINT ck_audit_events_detail_len CHECK ((octet_length((detail)::text) <= 2048)),
    CONSTRAINT ck_audit_events_kind CHECK ((kind = ANY (ARRAY['sign_in'::text, 'sign_in_failed'::text, 'sign_out'::text, 'session_revoked'::text, 'reauth'::text, 'setup_link_issued'::text, 'setup_completed'::text, 'password_changed'::text, 'passkey_added'::text, 'passkey_removed'::text, 'api_key_created'::text, 'api_key_revoked'::text, 'pin_set'::text, 'pin_failed'::text, 'locked_unlocked'::text, 'locked_moved_in'::text, 'locked_moved_out'::text, 'user_created'::text, 'user_changed'::text, 'user_disabled'::text, 'user_enabled'::text, 'user_delete_scheduled'::text, 'user_delete_cancelled'::text, 'user_deleted'::text, 'source_roots_changed'::text, 'oidc_claims_applied'::text, 'owner_setup'::text, 'rate_limited'::text, 'device_connected'::text, 'device_forgotten'::text, 'share_granted'::text, 'share_grant_changed'::text, 'share_revoked'::text, 'share_left'::text, 'share_link_created'::text, 'share_link_changed'::text, 'share_link_revoked'::text, 'share_link_opened'::text, 'share_link_password_failed'::text, 'partner_added'::text, 'partner_revoked'::text, 'person_link_accepted'::text, 'person_link_removed'::text, 'device_pairing_approved'::text, 'device_pairing_denied'::text]))),
    CONSTRAINT ck_audit_events_outcome CHECK ((outcome = ANY (ARRAY['ok'::text, 'refused'::text, 'failed'::text]))),
    CONSTRAINT ck_audit_events_user_agent_len CHECK ((octet_length(user_agent) <= 512))
);

ALTER TABLE ONLY public.audit_events FORCE ROW LEVEL SECURITY;


--
-- Name: audit_events_event_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.audit_events ALTER COLUMN event_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.audit_events_event_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: auth_flows; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.auth_flows (
    flow_key bigint NOT NULL,
    id uuid DEFAULT uuidv7() NOT NULL,
    kind text NOT NULL,
    token_sha256 bytea,
    user_key bigint,
    session_key bigint,
    challenge bytea,
    nonce text,
    code_verifier text,
    browser_sha256 bytea,
    return_to text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    used_at timestamp with time zone,
    CONSTRAINT ck_auth_flows_kind CHECK ((kind = ANY (ARRAY['setup'::text, 'passkey_register'::text, 'passkey_sign_in'::text, 'passkey_reauth'::text, 'oidc_sign_in'::text, 'oidc_reauth'::text]))),
    CONSTRAINT ck_auth_flows_oidc_bound CHECK (((kind !~~ 'oidc%'::text) OR ((token_sha256 IS NOT NULL) AND (browser_sha256 IS NOT NULL)))),
    CONSTRAINT ck_auth_flows_return_to CHECK (((return_to IS NULL) OR ((return_to ~ '^/[A-Za-z0-9._~!$&''()*+,;=:@%/?-]*$'::text) AND (return_to !~ '^//'::text)))),
    CONSTRAINT ck_auth_flows_setup_link CHECK (((kind <> 'setup'::text) OR ((token_sha256 IS NOT NULL) AND (user_key IS NOT NULL))))
);

ALTER TABLE ONLY public.auth_flows FORCE ROW LEVEL SECURITY;


--
-- Name: auth_flows_flow_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.auth_flows ALTER COLUMN flow_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.auth_flows_flow_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: automation_cursors; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.automation_cursors (
    rule_id uuid NOT NULL,
    project_id uuid NOT NULL,
    rule_revision integer NOT NULL,
    after_xid xid8 DEFAULT '0'::xid8 NOT NULL,
    after_key bigint DEFAULT 0 NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.automation_cursors FORCE ROW LEVEL SECURITY;


--
-- Name: automation_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.automation_runs (
    project_id uuid NOT NULL,
    rule_id uuid NOT NULL,
    action_id text NOT NULL,
    action text NOT NULL,
    photo_key bigint NOT NULL,
    op_id uuid NOT NULL,
    ran_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.automation_runs FORCE ROW LEVEL SECURITY;


--
-- Name: backup_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.backup_runs (
    run_key bigint NOT NULL,
    run_id uuid NOT NULL,
    target_key bigint NOT NULL,
    job_id uuid,
    kind text NOT NULL,
    status text NOT NULL,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    db_snapshot text,
    files_snapshots text[] DEFAULT '{}'::text[] NOT NULL,
    schema_revision text,
    manifest jsonb,
    bytes_added bigint,
    error_code text,
    verified_at timestamp with time zone,
    verify jsonb,
    forgotten_at timestamp with time zone,
    detail jsonb,
    CONSTRAINT ck_backup_runs_kind CHECK ((kind = ANY (ARRAY['backup'::text, 'verify'::text, 'prune'::text, 'restore'::text, 'restore_undo'::text, 'restore_discard'::text]))),
    CONSTRAINT ck_backup_runs_status CHECK ((status = ANY (ARRAY['running'::text, 'succeeded'::text, 'failed'::text, 'partial'::text])))
);


--
-- Name: backup_runs_run_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.backup_runs ALTER COLUMN run_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.backup_runs_run_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: backup_targets; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.backup_targets (
    target_key bigint NOT NULL,
    target_id uuid DEFAULT gen_random_uuid() NOT NULL,
    name text NOT NULL,
    kind text NOT NULL,
    repository text NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    time_zone text DEFAULT 'UTC'::text NOT NULL,
    schedule_hour smallint DEFAULT 3 NOT NULL,
    every_hours smallint DEFAULT 24 NOT NULL,
    keep_daily smallint DEFAULT 14 NOT NULL,
    keep_weekly smallint DEFAULT 8 NOT NULL,
    keep_monthly smallint DEFAULT 12 NOT NULL,
    include_originals boolean DEFAULT false NOT NULL,
    include_state_files boolean DEFAULT true NOT NULL,
    include_promoted_models boolean DEFAULT true NOT NULL,
    include_install_files boolean DEFAULT false NOT NULL,
    include_sources text[] DEFAULT '{}'::text[] NOT NULL,
    verify_every_days smallint DEFAULT 7 NOT NULL,
    check_next_group smallint DEFAULT 1 NOT NULL,
    check_groups smallint DEFAULT 28 NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_backup_targets_check_group CHECK (((check_groups >= 1) AND ((check_next_group >= 1) AND (check_next_group <= check_groups)))),
    CONSTRAINT ck_backup_targets_every_hours CHECK (((every_hours >= 1) AND (every_hours <= 168))),
    CONSTRAINT ck_backup_targets_keep_daily CHECK (((keep_daily >= 0) AND (keep_daily <= 1000))),
    CONSTRAINT ck_backup_targets_keep_monthly CHECK (((keep_monthly >= 0) AND (keep_monthly <= 1000))),
    CONSTRAINT ck_backup_targets_keep_weekly CHECK (((keep_weekly >= 0) AND (keep_weekly <= 1000))),
    CONSTRAINT ck_backup_targets_kind CHECK ((kind = ANY (ARRAY['local'::text, 's3'::text, 'rest'::text]))),
    CONSTRAINT ck_backup_targets_name_format CHECK ((name ~ '^[a-z0-9][a-z0-9_-]{0,31}$'::text)),
    CONSTRAINT ck_backup_targets_repository_no_credentials CHECK ((repository !~ '^(rest|s3):([a-z][a-z0-9+.-]*://)?[^/]*@'::text)),
    CONSTRAINT ck_backup_targets_schedule_hour CHECK (((schedule_hour >= 0) AND (schedule_hour <= 23))),
    CONSTRAINT ck_backup_targets_verify_every_days CHECK (((verify_every_days >= 1) AND (verify_every_days <= 365)))
);


--
-- Name: backup_targets_target_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.backup_targets ALTER COLUMN target_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.backup_targets_target_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: bakeoff_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.bakeoff_runs (
    job_id uuid NOT NULL,
    project_id uuid NOT NULL,
    eval_dataset_key text NOT NULL,
    models jsonb NOT NULL,
    results_storage_key text,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.bakeoff_runs FORCE ROW LEVEL SECURITY;


--
-- Name: box_state; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.box_state (
    box_row_key bigint NOT NULL,
    project_id uuid NOT NULL,
    item_key bigint NOT NULL,
    box_id text NOT NULL,
    box_key bigint,
    bbox real[] NOT NULL,
    state text NOT NULL,
    score real,
    detector text,
    detector_version text,
    source text,
    bbox_correct boolean,
    confidence text,
    rejection_reason text,
    text text,
    text_source text,
    text_choice text,
    text_disagreement boolean,
    text_fold text,
    ordinal smallint NOT NULL,
    detected_at timestamp with time zone,
    text_frame text,
    text_tier text,
    text_reader text,
    text_reader_version text,
    text_conf_char_min real,
    text_frames smallint,
    text_frames_agree smallint,
    text_vote_id uuid,
    text_key text GENERATED ALWAYS AS (txt.lookalike_key(text_fold)) STORED,
    CONSTRAINT ck_box_state_text_tier CHECK (((text_tier IS NULL) OR (text_tier = ANY (ARRAY['confident'::text, 'partial'::text, 'none'::text]))))
)
WITH (autovacuum_vacuum_scale_factor='0.01', autovacuum_vacuum_threshold='1000', autovacuum_vacuum_cost_limit='2000', fillfactor='90');

ALTER TABLE ONLY public.box_state FORCE ROW LEVEL SECURITY;


--
-- Name: box_state_box_row_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.box_state ALTER COLUMN box_row_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.box_state_box_row_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: box_texts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.box_texts (
    box_key bigint NOT NULL,
    project_id uuid NOT NULL,
    reader text NOT NULL,
    analyser_id integer NOT NULL,
    text text,
    text_raw text,
    text_frame text,
    invalid text,
    confidence real,
    conf_char_min real,
    jurisdiction text,
    jurisdiction_conf real,
    tier text,
    run_id uuid,
    vote_id uuid,
    n_frames smallint,
    n_agree smallint,
    CONSTRAINT ck_box_texts_reader CHECK ((reader = ANY (ARRAY['ocr'::text, 'vlm'::text, 'vote'::text, 'line_reader'::text]))),
    CONSTRAINT ck_box_texts_tier CHECK (((tier IS NULL) OR (tier = ANY (ARRAY['confident'::text, 'partial'::text, 'none'::text]))))
);

ALTER TABLE ONLY public.box_texts FORCE ROW LEVEL SECURITY;


--
-- Name: calendar_accounts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.calendar_accounts (
    account_key bigint NOT NULL,
    project_id uuid NOT NULL,
    account_id uuid DEFAULT uuidv7() NOT NULL,
    provider text NOT NULL,
    display_name text NOT NULL,
    provider_subject text,
    status text NOT NULL,
    secret_ciphertext bytea,
    secret_key_id text,
    scopes text[] DEFAULT '{}'::text[] NOT NULL,
    last_sync_at timestamp with time zone,
    last_error text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_calendar_accounts_provider CHECK ((provider = ANY (ARRAY['google'::text, 'ics_file'::text, 'ics_url'::text, 'caldav'::text]))),
    CONSTRAINT ck_calendar_accounts_status CHECK ((status = ANY (ARRAY['active'::text, 'needs_reauth'::text, 'disabled'::text])))
);

ALTER TABLE ONLY public.calendar_accounts FORCE ROW LEVEL SECURITY;


--
-- Name: calendar_accounts_account_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.calendar_accounts ALTER COLUMN account_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.calendar_accounts_account_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: calendar_events; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.calendar_events (
    calendar_event_key bigint NOT NULL,
    project_id uuid NOT NULL,
    calendar_event_id uuid DEFAULT uuidv7() NOT NULL,
    source_key bigint NOT NULL,
    external_id text NOT NULL,
    recurring_event_id text,
    original_start timestamp with time zone,
    recurrence text[],
    summary text NOT NULL,
    description text,
    location_text text,
    start_at timestamp with time zone,
    end_at timestamp with time zone,
    start_date date,
    end_date date,
    time_zone text NOT NULL,
    event_type text NOT NULL,
    status text NOT NULL,
    visibility text NOT NULL,
    person_entity_key bigint,
    updated_at timestamp with time zone NOT NULL
);

ALTER TABLE ONLY public.calendar_events FORCE ROW LEVEL SECURITY;


--
-- Name: calendar_events_calendar_event_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.calendar_events ALTER COLUMN calendar_event_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.calendar_events_calendar_event_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: calendar_matches; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.calendar_matches (
    match_key bigint NOT NULL,
    project_id uuid NOT NULL,
    match_id uuid DEFAULT uuidv7() NOT NULL,
    calendar_event_key bigint NOT NULL,
    event_entity_key bigint NOT NULL,
    score real NOT NULL,
    reasons jsonb NOT NULL,
    state text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_by text,
    decided_at timestamp with time zone,
    CONSTRAINT ck_calendar_matches_decided_by CHECK (((decided_by IS NULL) OR (decided_by = ANY (ARRAY['person'::text, 'auto'::text])))),
    CONSTRAINT ck_calendar_matches_state CHECK ((state = ANY (ARRAY['suggested'::text, 'accepted'::text, 'rejected'::text])))
);

ALTER TABLE ONLY public.calendar_matches FORCE ROW LEVEL SECURITY;


--
-- Name: calendar_matches_match_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.calendar_matches ALTER COLUMN match_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.calendar_matches_match_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: calendar_sources; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.calendar_sources (
    source_key bigint NOT NULL,
    project_id uuid NOT NULL,
    source_id uuid DEFAULT uuidv7() NOT NULL,
    account_key bigint NOT NULL,
    external_id text NOT NULL,
    title text NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    time_zone text NOT NULL,
    sync_token text,
    full_synced_at timestamp with time zone,
    instances_from timestamp with time zone,
    instances_to timestamp with time zone,
    auto_album_min_photos integer,
    auto_accept_min_score real,
    trust_offer_dismissed text,
    CONSTRAINT ck_calendar_sources_auto_accept_min_score CHECK (((auto_accept_min_score IS NULL) OR ((auto_accept_min_score >= (0.5)::double precision) AND (auto_accept_min_score <= (1)::double precision)))),
    CONSTRAINT ck_calendar_sources_auto_album_min_photos CHECK (((auto_album_min_photos IS NULL) OR (auto_album_min_photos >= 1))),
    CONSTRAINT ck_calendar_sources_trust_offer_dismissed CHECK (((trust_offer_dismissed IS NULL) OR (trust_offer_dismissed = ANY (ARRAY['disable'::text, 'auto_accept'::text]))))
);

ALTER TABLE ONLY public.calendar_sources FORCE ROW LEVEL SECURITY;


--
-- Name: calendar_sources_source_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.calendar_sources ALTER COLUMN source_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.calendar_sources_source_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: camera_clocks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.camera_clocks (
    camera_clock_key bigint NOT NULL,
    project_id uuid NOT NULL,
    camera_key text NOT NULL,
    raw_from timestamp without time zone,
    raw_to timestamp without time zone,
    offset_seconds integer NOT NULL,
    created_by text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_camera_clocks_offset CHECK (((offset_seconds <> 0) AND ((offset_seconds >= '-31622400'::integer) AND (offset_seconds <= 31622400)))),
    CONSTRAINT ck_camera_clocks_range CHECK (((raw_from IS NULL) OR (raw_to IS NULL) OR (raw_from < raw_to)))
);

ALTER TABLE ONLY public.camera_clocks FORCE ROW LEVEL SECURITY;


--
-- Name: camera_clocks_camera_clock_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.camera_clocks ALTER COLUMN camera_clock_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.camera_clocks_camera_clock_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: claim_kinds; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.claim_kinds (
    kind text NOT NULL,
    subject_kind text NOT NULL,
    layer text NOT NULL,
    pins_geometry boolean NOT NULL,
    asserts_object boolean NOT NULL,
    CONSTRAINT ck_claim_kinds_subject_kind CHECK ((subject_kind = ANY (ARRAY['photo'::text, 'media'::text, 'item'::text, 'box'::text, 'pair'::text, 'face'::text, 'entity'::text, 'claim'::text])))
);


--
-- Name: claims; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.claims (
    claim_id bigint NOT NULL,
    project_id uuid NOT NULL,
    at timestamp with time zone DEFAULT now() NOT NULL,
    actor_kind text NOT NULL,
    actor text NOT NULL,
    op_id uuid,
    kind text NOT NULL,
    subject_kind text NOT NULL,
    photo_key bigint,
    subject_crop_id uuid,
    subject_box_id text,
    subject_face_id uuid,
    subject_pair_id uuid,
    subject_entity_key bigint,
    subject_bbox real[],
    subject_machine_bbox real[],
    subject_frame smallint,
    subject_key_hint bigint,
    withdraws_claim_id bigint,
    payload jsonb DEFAULT '{}'::jsonb NOT NULL,
    carried_actor_kind text,
    added_xid xid8 DEFAULT pg_current_xact_id() NOT NULL,
    actor_user_key bigint DEFAULT public.op_scope_user(),
    CONSTRAINT ck_claims_actor_kind CHECK ((actor_kind = ANY (ARRAY['human'::text, 'import'::text, 'combine'::text]))),
    CONSTRAINT ck_claims_box_subject CHECK (((subject_kind <> 'box'::text) OR (subject_box_id IS NOT NULL))),
    CONSTRAINT ck_claims_carried_actor_kind CHECK (((carried_actor_kind IS NULL) OR ((actor_kind = 'combine'::text) AND (carried_actor_kind = ANY (ARRAY['human'::text, 'import'::text]))))),
    CONSTRAINT ck_claims_item_subject CHECK (((subject_kind <> ALL (ARRAY['item'::text, 'box'::text])) OR ((photo_key IS NOT NULL) AND (subject_crop_id IS NOT NULL) AND (subject_bbox IS NOT NULL) AND (subject_frame IS NOT NULL)))),
    CONSTRAINT ck_claims_media_subject CHECK (((subject_kind <> 'media'::text) OR (photo_key IS NOT NULL))),
    CONSTRAINT ck_claims_subject_bbox CHECK (((subject_bbox IS NULL) OR (cardinality(subject_bbox) = 4))),
    CONSTRAINT ck_claims_subject_machine_bbox CHECK (((subject_machine_bbox IS NULL) OR (cardinality(subject_machine_bbox) = 4))),
    CONSTRAINT ck_claims_withdraw_target CHECK (((kind = 'withdraw'::text) = (withdraws_claim_id IS NOT NULL)))
)
WITH (autovacuum_vacuum_insert_scale_factor='0.01');

ALTER TABLE ONLY public.claims FORCE ROW LEVEL SECURITY;


--
-- Name: claims_claim_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.claims ALTER COLUMN claim_id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.claims_claim_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: class_opinions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.class_opinions (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    source text NOT NULL,
    analyser_id integer NOT NULL,
    class_name text,
    class_id_hint integer,
    outcome text NOT NULL,
    confidence real,
    confidence_cat text,
    raw_label text,
    raw_label_conf real,
    raw_class text,
    proposed_class text,
    empty_reason text,
    via text,
    op_id uuid,
    import_id uuid,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_class_opinions_import_source CHECK (((source = 'import_suggestion'::text) = (import_id IS NOT NULL))),
    CONSTRAINT ck_class_opinions_operation_source CHECK (((source <> ALL (ARRAY['assist_propagated'::text, 'adopted_detector'::text])) OR (op_id IS NOT NULL))),
    CONSTRAINT ck_class_opinions_outcome CHECK ((outcome = ANY (ARRAY['matched'::text, 'unmatched'::text, 'new_class_pending'::text, 'reclassified'::text, 'empty'::text, 'low_conf'::text, 'model'::text]))),
    CONSTRAINT ck_class_opinions_source CHECK ((source = ANY (ARRAY['classifier'::text, 'vlm'::text, 'assist_propagated'::text, 'import_suggestion'::text, 'adopted_detector'::text, 'open_vocab_target'::text])))
)
WITH (fillfactor='90');

ALTER TABLE ONLY public.class_opinions FORCE ROW LEVEL SECURITY;


--
-- Name: class_registries; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.class_registries (
    project_id uuid NOT NULL,
    next_class_id integer DEFAULT 0 NOT NULL,
    revision bigint DEFAULT '0'::bigint NOT NULL,
    migrated_from text,
    migrated_at timestamp with time zone,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_class_registries_migrated_from CHECK ((migrated_from = 'class_registry_file'::text)),
    CONSTRAINT ck_class_registries_next_class_id CHECK ((next_class_id >= 0))
);

ALTER TABLE ONLY public.class_registries FORCE ROW LEVEL SECURITY;


--
-- Name: cluster_activation_events; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.cluster_activation_events (
    id bigint NOT NULL,
    project_id uuid NOT NULL,
    target text NOT NULL,
    level text NOT NULL,
    embedding_field text NOT NULL,
    from_partition_id uuid,
    to_partition_id uuid NOT NULL,
    reason text NOT NULL,
    at timestamp with time zone DEFAULT now() NOT NULL,
    by text NOT NULL,
    CONSTRAINT ck_cluster_activation_events_reason CHECK ((reason = ANY (ARRAY['auto'::text, 'human'::text, 'rollback'::text, 'edit'::text, 'upgrade'::text])))
);

ALTER TABLE ONLY public.cluster_activation_events FORCE ROW LEVEL SECURITY;


--
-- Name: cluster_activation_events_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.cluster_activation_events ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.cluster_activation_events_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: cluster_activations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.cluster_activations (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    target text NOT NULL,
    level text NOT NULL,
    embedding_field text NOT NULL,
    serving_partition_id uuid NOT NULL,
    pending_partition_id uuid,
    revision bigint DEFAULT '1'::bigint NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_by text NOT NULL,
    CONSTRAINT ck_cluster_activations_level CHECK ((level = ANY (ARRAY['class'::text, 'identity'::text, 'scene'::text]))),
    CONSTRAINT ck_cluster_activations_target CHECK ((target = ANY (ARRAY['item'::text, 'region_box'::text, 'face'::text, 'image'::text])))
);

ALTER TABLE ONLY public.cluster_activations FORCE ROW LEVEL SECURITY;


--
-- Name: cluster_backend_validations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.cluster_backend_validations (
    id uuid DEFAULT uuidv7() NOT NULL,
    method text NOT NULL,
    backend_versions jsonb NOT NULL,
    embedding_field text NOT NULL,
    dataset_pin text NOT NULL,
    ari_vs_cpu real NOT NULL,
    purity_delta real NOT NULL,
    graph_recall real,
    passed boolean NOT NULL,
    validated_at timestamp with time zone DEFAULT now() NOT NULL,
    validated_by text NOT NULL
);


--
-- Name: cluster_calibrations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.cluster_calibrations (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    target text NOT NULL,
    level text NOT NULL,
    embedding_field text NOT NULL,
    embedding_model text NOT NULL,
    preprocess_id text NOT NULL,
    kind text NOT NULL,
    fitted_on text NOT NULL,
    body jsonb NOT NULL,
    dev_metrics jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL,
    CONSTRAINT ck_cluster_calibrations_kind CHECK ((kind = 'assign_bands'::text)),
    CONSTRAINT ck_cluster_calibrations_level CHECK ((level = ANY (ARRAY['class'::text, 'identity'::text, 'scene'::text]))),
    CONSTRAINT ck_cluster_calibrations_target CHECK ((target = ANY (ARRAY['item'::text, 'region_box'::text, 'face'::text, 'image'::text])))
);

ALTER TABLE ONLY public.cluster_calibrations FORCE ROW LEVEL SECURITY;


--
-- Name: cluster_identities; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.cluster_identities (
    cluster_uid uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    target text NOT NULL,
    level text NOT NULL,
    name text,
    name_source text,
    anchored_at timestamp with time zone,
    anchored_by text,
    promoted_class_id integer,
    first_partition_id uuid,
    last_partition_id uuid,
    revision bigint DEFAULT '1'::bigint NOT NULL,
    CONSTRAINT ck_cluster_identities_anchored_pair CHECK (((anchored_at IS NULL) = (anchored_by IS NULL))),
    CONSTRAINT ck_cluster_identities_level CHECK ((level = ANY (ARRAY['class'::text, 'identity'::text]))),
    CONSTRAINT ck_cluster_identities_name_source CHECK ((name_source = ANY (ARRAY['human'::text, 'import'::text, 'vlm'::text]))),
    CONSTRAINT ck_cluster_identities_target CHECK ((target = ANY (ARRAY['item'::text, 'region_box'::text, 'face'::text, 'image'::text])))
);

ALTER TABLE ONLY public.cluster_identities FORCE ROW LEVEL SECURITY;


--
-- Name: cluster_memberships; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.cluster_memberships (
    partition_id uuid NOT NULL,
    project_id uuid NOT NULL,
    cluster_uid uuid,
    state text NOT NULL,
    score real,
    margin real,
    subject_key bigint NOT NULL,
    CONSTRAINT ck_cluster_memberships_state CHECK ((state = ANY (ARRAY['assigned'::text, 'review'::text, 'unassigned'::text]))),
    CONSTRAINT ck_cluster_memberships_unassigned_iff_no_cluster CHECK (((state = 'unassigned'::text) = (cluster_uid IS NULL)))
);

ALTER TABLE ONLY public.cluster_memberships FORCE ROW LEVEL SECURITY;


--
-- Name: cluster_partitions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.cluster_partitions (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    target text NOT NULL,
    level text NOT NULL,
    embedding_field text NOT NULL,
    embedding_model text NOT NULL,
    preprocess_id text NOT NULL,
    method text NOT NULL,
    method_version text NOT NULL,
    profile_config_id uuid,
    profile_revision integer,
    params jsonb NOT NULL,
    calibration_id uuid,
    pool_filter jsonb NOT NULL,
    input_digest text NOT NULL,
    seed bigint NOT NULL,
    backend text NOT NULL,
    backend_detail jsonb NOT NULL,
    parent_partition_id uuid,
    job_id uuid,
    status text NOT NULL,
    n_items integer,
    n_clusters integer,
    n_review integer,
    n_unassigned integer,
    metrics jsonb DEFAULT '{}'::jsonb NOT NULL,
    diff jsonb,
    stage_durations jsonb DEFAULT '{}'::jsonb NOT NULL,
    peak_rss_mb integer,
    peak_vram_mb integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    created_by text NOT NULL,
    CONSTRAINT ck_cluster_partitions_backend CHECK ((backend = ANY (ARRAY['cpu'::text, 'gpu'::text]))),
    CONSTRAINT ck_cluster_partitions_level CHECK ((level = ANY (ARRAY['class'::text, 'identity'::text, 'scene'::text]))),
    CONSTRAINT ck_cluster_partitions_method CHECK ((method = ANY (ARRAY['ivf'::text, 'minibatch_kmeans'::text, 'union_find'::text, 'detector_class'::text, 'edit'::text]))),
    CONSTRAINT ck_cluster_partitions_profile_pair CHECK (((profile_config_id IS NULL) = (profile_revision IS NULL))),
    CONSTRAINT ck_cluster_partitions_status CHECK ((status = ANY (ARRAY['building'::text, 'ready'::text, 'failed'::text, 'discarded'::text]))),
    CONSTRAINT ck_cluster_partitions_target CHECK ((target = ANY (ARRAY['item'::text, 'region_box'::text, 'face'::text, 'image'::text])))
);

ALTER TABLE ONLY public.cluster_partitions FORCE ROW LEVEL SECURITY;


--
-- Name: combine_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.combine_runs (
    job_id uuid NOT NULL,
    target_project_id uuid NOT NULL,
    holdout_mode text NOT NULL,
    class_mapping jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_combine_runs_holdout_mode CHECK ((holdout_mode = ANY (ARRAY['union'::text, 'recompute'::text, 'drop'::text])))
);

ALTER TABLE ONLY public.combine_runs FORCE ROW LEVEL SECURITY;


--
-- Name: combine_sources; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.combine_sources (
    job_id uuid NOT NULL,
    "position" smallint NOT NULL,
    source_project_id uuid,
    source_slug text NOT NULL,
    CONSTRAINT ck_combine_sources_position CHECK ((("position" >= 0) AND ("position" <= 7)))
);

ALTER TABLE ONLY public.combine_sources FORCE ROW LEVEL SECURITY;


--
-- Name: config_activation_events; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.config_activation_events (
    id bigint NOT NULL,
    project_id uuid NOT NULL,
    axis text NOT NULL,
    from_config_id uuid,
    from_revision integer,
    to_config_id uuid,
    to_revision integer,
    reason text NOT NULL,
    at timestamp with time zone DEFAULT now() NOT NULL,
    by text NOT NULL,
    by_user_key bigint DEFAULT public.op_scope_user(),
    CONSTRAINT ck_config_activation_events_reason CHECK ((reason = ANY (ARRAY['activate'::text, 'rollback'::text, 'clone'::text, 'upgrade'::text]))),
    CONSTRAINT ck_config_activation_events_to_pair CHECK (((to_config_id IS NULL) = (to_revision IS NULL)))
);

ALTER TABLE ONLY public.config_activation_events FORCE ROW LEVEL SECURITY;


--
-- Name: config_activation_events_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.config_activation_events ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.config_activation_events_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: config_activations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.config_activations (
    project_id uuid NOT NULL,
    axis text NOT NULL,
    kind text NOT NULL,
    config_id uuid NOT NULL,
    revision integer NOT NULL,
    activated_at timestamp with time zone DEFAULT now() NOT NULL,
    activated_by text NOT NULL,
    activated_by_user_key bigint DEFAULT public.op_scope_user(),
    CONSTRAINT ck_config_activations_axis CHECK ((axis = ANY (ARRAY['prompt_pack'::text, 'detection_profile'::text, 'vlm'::text, 'open_vocab'::text, 'ingest_profile'::text, 'clustering_item'::text, 'clustering_region_box'::text, 'assist_loop_preset'::text, 'near_dup'::text]))),
    CONSTRAINT ck_config_activations_axis_kind CHECK (((((((((((axis = 'prompt_pack'::text) AND (kind = 'prompt_pack'::text)) OR ((axis = 'detection_profile'::text) AND (kind = 'region_profile'::text))) OR ((axis = 'vlm'::text) AND (kind = 'vlm_endpoint'::text))) OR ((axis = 'open_vocab'::text) AND (kind = 'open_vocab_set'::text))) OR ((axis = 'ingest_profile'::text) AND (kind = 'ingest_profile'::text))) OR ((axis = 'clustering_item'::text) AND (kind = 'cluster_profile'::text))) OR ((axis = 'clustering_region_box'::text) AND (kind = 'cluster_profile'::text))) OR ((axis = 'assist_loop_preset'::text) AND (kind = 'assist_loop_preset'::text))) OR ((axis = 'near_dup'::text) AND (kind = 'near_dup_profile'::text))))
);

ALTER TABLE ONLY public.config_activations FORCE ROW LEVEL SECURITY;


--
-- Name: config_documents; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.config_documents (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid,
    kind text NOT NULL,
    name text NOT NULL,
    current_revision integer NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    cloned_from_id uuid,
    cloned_from_revision integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_by text NOT NULL,
    updated_by_user_key bigint DEFAULT public.op_scope_user(),
    CONSTRAINT ck_config_documents_current_revision CHECK ((current_revision >= 1)),
    CONSTRAINT ck_config_documents_kind CHECK ((kind = ANY (ARRAY['prompt_pack'::text, 'region_profile'::text, 'open_vocab_set'::text, 'ingest_profile'::text, 'vlm_endpoint'::text, 'serving_profile'::text, 'cluster_profile'::text, 'assist_loop_preset'::text, 'near_dup_profile'::text, 'culling_profile'::text, 'memories_profile'::text, 'meaning_set'::text, 'memories_ranking'::text, 'library_automation'::text, 'export_template'::text]))),
    CONSTRAINT ck_config_documents_name CHECK ((name ~ '^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$'::text)),
    CONSTRAINT ck_config_documents_scope CHECK (((kind = ANY (ARRAY['vlm_endpoint'::text, 'serving_profile'::text])) = (project_id IS NULL)))
);

ALTER TABLE ONLY public.config_documents FORCE ROW LEVEL SECURITY;


--
-- Name: config_revisions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.config_revisions (
    config_id uuid NOT NULL,
    revision integer NOT NULL,
    body jsonb NOT NULL,
    body_sha256 text NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL,
    created_by_user_key bigint DEFAULT public.op_scope_user(),
    CONSTRAINT ck_config_revisions_revision CHECK ((revision >= 1))
);

ALTER TABLE ONLY public.config_revisions FORCE ROW LEVEL SECURITY;


--
-- Name: config_runtime_reports; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.config_runtime_reports (
    project_id uuid NOT NULL,
    process text NOT NULL,
    host text NOT NULL,
    config_epoch bigint NOT NULL,
    applied_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.config_runtime_reports FORCE ROW LEVEL SECURITY;


--
-- Name: dataset_export_photos; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.dataset_export_photos (
    export_id uuid NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL
);

ALTER TABLE ONLY public.dataset_export_photos FORCE ROW LEVEL SECURITY;


--
-- Name: dataset_exports; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.dataset_exports (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    job_id uuid,
    kind text NOT NULL,
    class_names text[] NOT NULL,
    manifest_sha256 text NOT NULL,
    artifact_prefix text NOT NULL,
    split_seed bigint NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_dataset_exports_kind CHECK ((kind = ANY (ARRAY['yolo'::text, 'single_class'::text])))
);

ALTER TABLE ONLY public.dataset_exports FORCE ROW LEVEL SECURITY;


--
-- Name: dataset_import_images; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.dataset_import_images (
    import_id uuid NOT NULL,
    image_key text NOT NULL,
    status text NOT NULL,
    error text,
    detail jsonb DEFAULT '{}'::jsonb NOT NULL,
    photo_key bigint,
    CONSTRAINT ck_dataset_import_images_status CHECK ((status = ANY (ARRAY['pending'::text, 'written'::text, 'skipped'::text, 'failed'::text, 'undone'::text])))
);

ALTER TABLE ONLY public.dataset_import_images FORCE ROW LEVEL SECURITY;


--
-- Name: dataset_imports; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.dataset_imports (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    job_id uuid,
    undo_job_id uuid,
    upload_id uuid,
    source_key text,
    format text NOT NULL,
    mapping jsonb NOT NULL,
    options jsonb NOT NULL,
    scan jsonb,
    report jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    undone_at timestamp with time zone,
    dataset_name text,
    CONSTRAINT ck_dataset_imports_one_source CHECK (((upload_id IS NULL) <> (source_key IS NULL)))
);

ALTER TABLE ONLY public.dataset_imports FORCE ROW LEVEL SECURITY;


--
-- Name: dataset_uploads; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.dataset_uploads (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    filename text NOT NULL,
    size_bytes bigint NOT NULL,
    sha256 text,
    storage_key text NOT NULL,
    status text NOT NULL,
    extract_job_id uuid,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    CONSTRAINT ck_dataset_uploads_size_bytes CHECK ((size_bytes >= 0)),
    CONSTRAINT ck_dataset_uploads_status CHECK ((status = ANY (ARRAY['receiving'::text, 'received'::text, 'extracting'::text, 'extracted'::text, 'failed'::text, 'expired'::text])))
);

ALTER TABLE ONLY public.dataset_uploads FORCE ROW LEVEL SECURITY;


--
-- Name: deployment_counters; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.deployment_counters (
    name text NOT NULL,
    value bigint DEFAULT '0'::bigint NOT NULL
);


--
-- Name: deployment_settings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.deployment_settings (
    key text NOT NULL,
    value jsonb NOT NULL,
    revision bigint DEFAULT '1'::bigint NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_by text NOT NULL,
    CONSTRAINT ck_deployment_settings_key CHECK ((key = ANY (ARRAY['local_vlm_desired'::text, 'vlm_paused_for_training'::text, 'active_serving_profile'::text, 'upgrade_state'::text, 'triton_model_residency'::text, 'opentranscribe_link'::text])))
);


--
-- Name: detections; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.detections (
    detection_key bigint NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    item_key bigint NOT NULL,
    analyser_id integer NOT NULL,
    bbox real[] NOT NULL,
    class_name text,
    class_id integer,
    confidence real,
    proposal_name text,
    blur_lap_var real,
    blur_lap_ratio real,
    blur_full_var real,
    prompt text,
    mask_polygon real[],
    import_id uuid,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    keypoints real[],
    track_no integer,
    exposure_dark real,
    exposure_bright real,
    CONSTRAINT ck_detections_bbox CHECK ((cardinality(bbox) = 4)),
    CONSTRAINT ck_detections_keypoints CHECK (((keypoints IS NULL) OR ((cardinality(keypoints) % 3) = 0)))
);

ALTER TABLE ONLY public.detections FORCE ROW LEVEL SECURITY;


--
-- Name: detections_detection_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.detections ALTER COLUMN detection_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.detections_detection_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: embedding_evaluation_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.embedding_evaluation_runs (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    job_id uuid,
    baseline_space_id uuid NOT NULL,
    candidate_space_id uuid NOT NULL,
    protocol text NOT NULL,
    sample_spec jsonb NOT NULL,
    metrics jsonb NOT NULL,
    verdict text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL,
    CONSTRAINT ck_embedding_evaluation_runs_distinct_spaces CHECK ((baseline_space_id <> candidate_space_id)),
    CONSTRAINT ck_embedding_evaluation_runs_protocol CHECK ((protocol = ANY (ARRAY['label_consistency_v1'::text, 'query_set_v1'::text]))),
    CONSTRAINT ck_embedding_evaluation_runs_verdict CHECK ((verdict = ANY (ARRAY['better'::text, 'tie'::text, 'worse'::text, 'inconclusive'::text])))
);

ALTER TABLE ONLY public.embedding_evaluation_runs FORCE ROW LEVEL SECURITY;


--
-- Name: embedding_model_versions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.embedding_model_versions (
    id uuid DEFAULT uuidv7() NOT NULL,
    model_key text NOT NULL,
    version integer NOT NULL,
    modalities text[] NOT NULL,
    native_dim integer NOT NULL,
    matryoshka_dims integer[] DEFAULT '{}'::integer[] NOT NULL,
    distance text NOT NULL,
    input_spec jsonb NOT NULL,
    input_spec_sha256 text NOT NULL,
    weights_ref text NOT NULL,
    weights_sha256 text NOT NULL,
    "precision" text NOT NULL,
    triton_image_model text,
    triton_text_model text,
    engine_parity_min_cos real,
    licence text NOT NULL,
    status text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL,
    CONSTRAINT ck_embedding_model_versions_distance CHECK ((distance = 'cosine'::text)),
    CONSTRAINT ck_embedding_model_versions_image_model CHECK (((triton_image_model IS NOT NULL) = ('image'::text = ANY (modalities)))),
    CONSTRAINT ck_embedding_model_versions_modalities CHECK (((modalities <@ ARRAY['image'::text, 'text'::text]) AND (cardinality(modalities) >= 1))),
    CONSTRAINT ck_embedding_model_versions_model_key CHECK ((model_key ~ '^[a-z][a-z0-9_]{1,39}$'::text)),
    CONSTRAINT ck_embedding_model_versions_native_dim CHECK (((native_dim >= 8) AND (native_dim <= 4096))),
    CONSTRAINT ck_embedding_model_versions_parity CHECK (((engine_parity_min_cos >= (0)::double precision) AND (engine_parity_min_cos <= (1)::double precision))),
    CONSTRAINT ck_embedding_model_versions_precision CHECK (("precision" = ANY (ARRAY['fp32'::text, 'bf16'::text, 'fp16'::text, 'int8'::text]))),
    CONSTRAINT ck_embedding_model_versions_status CHECK ((status = ANY (ARRAY['available'::text, 'deprecated'::text, 'retired'::text]))),
    CONSTRAINT ck_embedding_model_versions_text_model CHECK (((triton_text_model IS NOT NULL) = ('text'::text = ANY (modalities)))),
    CONSTRAINT ck_embedding_model_versions_version CHECK ((version >= 1))
);


--
-- Name: embedding_reindex_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.embedding_reindex_runs (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    space_id uuid NOT NULL,
    job_id uuid NOT NULL,
    mode text NOT NULL,
    scope jsonb DEFAULT '{}'::jsonb NOT NULL,
    docs_total bigint,
    docs_done bigint DEFAULT '0'::bigint NOT NULL,
    docs_failed bigint DEFAULT '0'::bigint NOT NULL,
    docs_skipped bigint DEFAULT '0'::bigint NOT NULL,
    bytes_estimate bigint,
    started_at timestamp with time zone,
    finished_at timestamp with time zone,
    CONSTRAINT ck_embedding_reindex_runs_mode CHECK ((mode = ANY (ARRAY['build'::text, 'backfill'::text, 'clear'::text, 'relist'::text])))
);

ALTER TABLE ONLY public.embedding_reindex_runs FORCE ROW LEVEL SECURITY;


--
-- Name: embedding_spaces; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.embedding_spaces (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    space_key text NOT NULL,
    model_version_id uuid NOT NULL,
    target text NOT NULL,
    dim integer NOT NULL,
    role text NOT NULL,
    status text NOT NULL,
    vector_field text NOT NULL,
    revision bigint DEFAULT '1'::bigint NOT NULL,
    built_by_job_id uuid,
    ready_at timestamp with time zone,
    retired_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL,
    vector_table text NOT NULL,
    vector_index jsonb NOT NULL,
    CONSTRAINT ck_embedding_spaces_dim CHECK (((dim >= 8) AND (dim <= 4096))),
    CONSTRAINT ck_embedding_spaces_primary_is_ready CHECK (((role <> 'primary'::text) OR (status = 'ready'::text))),
    CONSTRAINT ck_embedding_spaces_role CHECK ((role = ANY (ARRAY['primary'::text, 'optional'::text, 'candidate'::text]))),
    CONSTRAINT ck_embedding_spaces_space_key CHECK ((space_key ~ '^[a-z][a-z0-9_]{2,47}$'::text)),
    CONSTRAINT ck_embedding_spaces_status CHECK ((status = ANY (ARRAY['pending'::text, 'building'::text, 'ready'::text, 'retiring'::text, 'retired'::text, 'failed'::text]))),
    CONSTRAINT ck_embedding_spaces_target CHECK ((target = ANY (ARRAY['item'::text, 'box'::text, 'frame'::text, 'item_text'::text, 'face'::text, 'video_frame'::text, 'video_track'::text])))
);

ALTER TABLE ONLY public.embedding_spaces FORCE ROW LEVEL SECURITY;


--
-- Name: entities; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.entities (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    entity_id uuid DEFAULT uuidv7() NOT NULL,
    kind text NOT NULL,
    analyser_id integer,
    cluster_uid uuid,
    geonames_id integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    machine_name text,
    CONSTRAINT ck_entities_kind CHECK ((kind = ANY (ARRAY['person'::text, 'place'::text, 'event'::text, 'trip'::text, 'album'::text, 'keyword'::text, 'memory'::text, 'meaning'::text, 'frequent_place'::text, 'social_group'::text, 'holiday'::text])))
);

ALTER TABLE ONLY public.entities FORCE ROW LEVEL SECURITY;


--
-- Name: entities_entity_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.entities ALTER COLUMN entity_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.entities_entity_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: entity_edges; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.entity_edges (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    subject_kind text NOT NULL,
    subject_key bigint NOT NULL,
    analyser_id integer NOT NULL,
    weight real,
    CONSTRAINT ck_entity_edges_subject_kind CHECK ((subject_kind = ANY (ARRAY['photo'::text, 'face'::text, 'item'::text])))
)
WITH (autovacuum_vacuum_scale_factor='0.05', autovacuum_analyze_scale_factor='0.02');

ALTER TABLE ONLY public.entity_edges FORCE ROW LEVEL SECURITY;


--
-- Name: entity_relations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.entity_relations (
    project_id uuid NOT NULL,
    src_key bigint NOT NULL,
    relation text NOT NULL,
    dst_key bigint NOT NULL,
    weight real NOT NULL,
    basis text,
    n_events integer DEFAULT 0 NOT NULL,
    n_days integer DEFAULT 0 NOT NULL,
    n_photos integer DEFAULT 0 NOT NULL,
    first_at timestamp without time zone,
    last_at timestamp without time zone,
    support bigint[] DEFAULT '{}'::bigint[] NOT NULL,
    analyser_id integer NOT NULL,
    built_on date NOT NULL,
    CONSTRAINT ck_entity_relations_basis CHECK (((basis IS NULL) OR (basis = ANY (ARRAY['located'::text, 'estimated'::text, 'timezone'::text, 'inferred'::text, 'setting'::text])))),
    CONSTRAINT ck_entity_relations_counts CHECK (((n_events >= 0) AND (n_days >= 0) AND (n_photos >= 0))),
    CONSTRAINT ck_entity_relations_not_self CHECK ((src_key <> dst_key)),
    CONSTRAINT ck_entity_relations_relation CHECK ((relation = ANY (ARRAY['present_at'::text, 'with'::text, 'at'::text, 'within'::text, 'member'::text, 'gathered_at'::text, 'celebrates'::text, 'birthday_of'::text, 'about'::text]))),
    CONSTRAINT ck_entity_relations_weight CHECK ((weight >= (0)::double precision))
)
WITH (autovacuum_vacuum_scale_factor='0.05', autovacuum_analyze_scale_factor='0.02');

ALTER TABLE ONLY public.entity_relations FORCE ROW LEVEL SECURITY;


--
-- Name: entity_state; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.entity_state (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    kind text NOT NULL,
    name text,
    name_key text,
    parent_key bigint,
    path text,
    description text,
    cover_photo_key bigint,
    sort text,
    hidden boolean DEFAULT false NOT NULL,
    merged_into bigint,
    state text NOT NULL,
    member_count integer DEFAULT 0 NOT NULL,
    revision bigint NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    note text,
    CONSTRAINT ck_entity_state_note CHECK (((note IS NULL) OR (char_length(note) <= 2000))),
    CONSTRAINT ck_entity_state_sort CHECK (((sort IS NULL) OR (sort = ANY (ARRAY['position'::text, 'taken_asc'::text, 'taken_desc'::text]))))
)
WITH (autovacuum_vacuum_scale_factor='0.05', autovacuum_analyze_scale_factor='0.02');

ALTER TABLE ONLY public.entity_state FORCE ROW LEVEL SECURITY;


--
-- Name: erased_originals; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.erased_originals (
    project_id uuid NOT NULL,
    content_sha256 bytea NOT NULL,
    size_bytes bigint,
    erased_at timestamp with time zone DEFAULT now() NOT NULL,
    source_key text,
    quarantine_key text,
    quarantined_at timestamp with time zone
);

ALTER TABLE ONLY public.erased_originals FORCE ROW LEVEL SECURITY;


--
-- Name: erasure_jobs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.erasure_jobs (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    subject_kind text NOT NULL,
    photo_keys bigint[],
    entity_key bigint,
    state text NOT NULL,
    counts jsonb DEFAULT '{}'::jsonb NOT NULL,
    job_id uuid,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    pending_files text[] DEFAULT '{}'::text[] NOT NULL,
    CONSTRAINT ck_erasure_jobs_state CHECK ((state = ANY (ARRAY['running'::text, 'done'::text, 'failed'::text]))),
    CONSTRAINT ck_erasure_jobs_subject_kind CHECK ((subject_kind = ANY (ARRAY['photo'::text, 'person'::text, 'project'::text, 'plate_text'::text, 'faces_all'::text, 'text_all'::text])))
);

ALTER TABLE ONLY public.erasure_jobs FORCE ROW LEVEL SECURITY;


--
-- Name: event_details; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.event_details (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    start_local timestamp without time zone NOT NULL,
    end_local timestamp without time zone NOT NULL,
    photo_count integer NOT NULL,
    centre_lat real,
    centre_lon real,
    place_label text,
    away_from_home boolean NOT NULL,
    parent_trip_key bigint,
    segmenter_version text NOT NULL,
    analyser_id integer NOT NULL,
    away_evidence text,
    CONSTRAINT ck_event_details_away_evidence CHECK (((away_evidence IS NULL) OR (away_evidence = ANY (ARRAY['located'::text, 'estimated'::text, 'timezone'::text]))))
)
WITH (autovacuum_vacuum_scale_factor='0.05', autovacuum_analyze_scale_factor='0.02');

ALTER TABLE ONLY public.event_details FORCE ROW LEVEL SECURITY;


--
-- Name: event_meanings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.event_meanings (
    entity_key bigint NOT NULL,
    meaning_entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    score real NOT NULL,
    share real,
    analyser_id integer NOT NULL
);

ALTER TABLE ONLY public.event_meanings FORCE ROW LEVEL SECURITY;


--
-- Name: events; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.events (
    id bigint NOT NULL,
    xid xid8 DEFAULT pg_current_xact_id() NOT NULL,
    project_id uuid,
    job_id uuid,
    type text NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_events_payload_size CHECK ((octet_length((payload)::text) <= 7000))
)
WITH (autovacuum_vacuum_scale_factor='0.05', autovacuum_vacuum_insert_scale_factor='0.05');

ALTER TABLE ONLY public.events FORCE ROW LEVEL SECURITY;


--
-- Name: events_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.events ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.events_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: exclusion_audit; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.exclusion_audit (
    audit_key bigint NOT NULL,
    project_id uuid NOT NULL,
    rule_key bigint NOT NULL,
    run_at timestamp with time zone DEFAULT now() NOT NULL,
    n_photos_excluded integer NOT NULL,
    n_candidates integer NOT NULL,
    n_reviewed integer NOT NULL,
    n_pending_faces integer NOT NULL,
    thresholds jsonb NOT NULL,
    face_model text,
    sweep_state text NOT NULL,
    CONSTRAINT ck_exclusion_audit_sweep_state CHECK ((sweep_state = ANY (ARRAY['done'::text, 'failed'::text])))
);

ALTER TABLE ONLY public.exclusion_audit FORCE ROW LEVEL SECURITY;


--
-- Name: exclusion_audit_audit_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.exclusion_audit ALTER COLUMN audit_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.exclusion_audit_audit_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: exclusion_candidates; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.exclusion_candidates (
    candidate_key bigint NOT NULL,
    project_id uuid NOT NULL,
    rule_key bigint NOT NULL,
    photo_key bigint NOT NULL,
    face_key bigint,
    evidence text NOT NULL,
    score real NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_exclusion_candidates_evidence CHECK ((evidence = ANY (ARRAY['face'::text, 'context'::text, 'body'::text])))
);

ALTER TABLE ONLY public.exclusion_candidates FORCE ROW LEVEL SECURITY;


--
-- Name: exclusion_candidates_candidate_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.exclusion_candidates ALTER COLUMN candidate_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.exclusion_candidates_candidate_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: exclusion_rules; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.exclusion_rules (
    rule_key bigint NOT NULL,
    project_id uuid NOT NULL,
    rule_id uuid DEFAULT uuidv7() NOT NULL,
    subject_kind text NOT NULL,
    subject jsonb NOT NULL,
    level text NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    note text,
    revision bigint NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_exclusion_rules_level CHECK ((level = ANY (ARRAY['show_less'::text, 'block'::text, 'hide'::text]))),
    CONSTRAINT ck_exclusion_rules_subject_kind CHECK ((subject_kind = ANY (ARRAY['person'::text, 'class'::text, 'text'::text, 'date_range'::text, 'annual_date'::text, 'place'::text, 'album'::text])))
);

ALTER TABLE ONLY public.exclusion_rules FORCE ROW LEVEL SECURITY;


--
-- Name: exclusion_rules_rule_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.exclusion_rules ALTER COLUMN rule_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.exclusion_rules_rule_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: face_state; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.face_state (
    face_key bigint NOT NULL,
    project_id uuid NOT NULL,
    person_entity_key bigint,
    person_state text NOT NULL,
    assign_score real,
    assign_source text,
    CONSTRAINT ck_face_state_person_state CHECK ((person_state = ANY (ARRAY['unassigned'::text, 'suggested'::text, 'assigned'::text, 'confirmed'::text])))
)
WITH (autovacuum_vacuum_scale_factor='0.02', autovacuum_analyze_scale_factor='0.01');

ALTER TABLE ONLY public.face_state FORCE ROW LEVEL SECURITY;


--
-- Name: faces; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.faces (
    face_key bigint NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    face_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    person_item_key bigint,
    bbox real[] NOT NULL,
    landmarks real[],
    det_score real,
    quality real,
    yaw_deg real,
    side_px integer,
    sharpness real,
    video_frame_key bigint,
    track_no integer,
    eyes_closed real,
    smile real,
    CONSTRAINT ck_faces_detection_pair CHECK (((landmarks IS NULL) = (det_score IS NULL))),
    CONSTRAINT ck_faces_eyes_closed CHECK (((eyes_closed IS NULL) OR ((eyes_closed >= (0)::double precision) AND (eyes_closed <= (1)::double precision)))),
    CONSTRAINT ck_faces_landmarks CHECK (((landmarks IS NULL) OR (cardinality(landmarks) = 10))),
    CONSTRAINT ck_faces_smile CHECK (((smile IS NULL) OR ((smile >= (0)::double precision) AND (smile <= (1)::double precision)))),
    CONSTRAINT ck_faces_track_needs_frame CHECK (((track_no IS NULL) OR (video_frame_key IS NOT NULL)))
)
WITH (autovacuum_vacuum_scale_factor='0.05', autovacuum_analyze_scale_factor='0.02');

ALTER TABLE ONLY public.faces FORCE ROW LEVEL SECURITY;


--
-- Name: faces_face_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.faces ALTER COLUMN face_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.faces_face_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: featured_log; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.featured_log (
    project_id uuid NOT NULL,
    featured_on date NOT NULL,
    photo_key bigint NOT NULL
);

ALTER TABLE ONLY public.featured_log FORCE ROW LEVEL SECURITY;


--
-- Name: following_alert_sightings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.following_alert_sightings (
    alert_key bigint NOT NULL,
    photo_key bigint NOT NULL,
    track_no integer NOT NULL,
    project_id uuid NOT NULL
);

ALTER TABLE ONLY public.following_alert_sightings FORCE ROW LEVEL SECURITY;


--
-- Name: following_alerts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.following_alerts (
    alert_key bigint NOT NULL,
    alert_id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    identity_kind text NOT NULL,
    cover_still_box_key bigint,
    first_utc timestamp with time zone NOT NULL,
    last_utc timestamp with time zone NOT NULL,
    span_s real NOT NULL,
    path_m real NOT NULL,
    n_sightings integer NOT NULL,
    n_episodes integer NOT NULL,
    n_places integer NOT NULL,
    n_turns integer NOT NULL,
    rule_digest text NOT NULL,
    state text DEFAULT 'open'::text NOT NULL,
    reviewed_at timestamp with time zone,
    reviewed_by_user_key bigint,
    detected_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_following_alerts_counts CHECK (((n_sightings >= 0) AND (n_episodes >= 0) AND (n_places >= 0) AND (n_turns >= 0))),
    CONSTRAINT ck_following_alerts_identity_kind CHECK ((identity_kind = ANY (ARRAY['text'::text, 'look'::text]))),
    CONSTRAINT ck_following_alerts_span CHECK (((last_utc >= first_utc) AND (span_s >= (0)::double precision) AND (path_m >= (0)::double precision))),
    CONSTRAINT ck_following_alerts_state CHECK ((state = ANY (ARRAY['open'::text, 'dismissed'::text])))
);

ALTER TABLE ONLY public.following_alerts FORCE ROW LEVEL SECURITY;


--
-- Name: following_alerts_alert_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.following_alerts ALTER COLUMN alert_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.following_alerts_alert_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: following_known; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.following_known (
    project_id uuid NOT NULL,
    text_fold text NOT NULL,
    added_at timestamp with time zone DEFAULT now() NOT NULL,
    added_by_user_key bigint DEFAULT public.op_scope_user()
);

ALTER TABLE ONLY public.following_known FORCE ROW LEVEL SECURITY;


--
-- Name: geo_country_shapes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.geo_country_shapes (
    country_geonames_id integer NOT NULL,
    country_code character(2) NOT NULL,
    part integer NOT NULL,
    ring integer NOT NULL,
    outline polygon NOT NULL,
    dataset_version text NOT NULL
);


--
-- Name: geo_place_aliases; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.geo_place_aliases (
    key_name text NOT NULL,
    country_code character(2) NOT NULL,
    admin1_code text NOT NULL,
    name text NOT NULL,
    source text NOT NULL
);


--
-- Name: geo_places; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.geo_places (
    geonames_id integer NOT NULL,
    name text NOT NULL,
    ascii_name text NOT NULL,
    country_code character(2) NOT NULL,
    admin1_code text,
    admin1_name text,
    admin2_name text,
    lat double precision NOT NULL,
    lon double precision NOT NULL,
    population integer,
    dataset_version text NOT NULL,
    parent_geonames_id integer
);


--
-- Name: geo_points; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.geo_points (
    point_id bigint NOT NULL,
    gers_id uuid NOT NULL,
    name text NOT NULL,
    kind text NOT NULL,
    lat double precision NOT NULL,
    lon double precision NOT NULL,
    dataset_version text NOT NULL
);


--
-- Name: gpu_devices; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.gpu_devices (
    gpu_uuid text NOT NULL,
    host text NOT NULL,
    nvml_index integer NOT NULL,
    cuda_index integer,
    name text NOT NULL,
    compute_capability text NOT NULL,
    memory_total_mib integer NOT NULL,
    numa_node integer,
    pcie_gen integer,
    pcie_width integer,
    hw_jpeg_decoder boolean NOT NULL,
    driver_version text NOT NULL,
    cuda_version text NOT NULL,
    seen_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: gpu_reservations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.gpu_reservations (
    gpu_uuid text NOT NULL,
    holder_job_id uuid NOT NULL,
    reserved_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.gpu_reservations FORCE ROW LEVEL SECURITY;


--
-- Name: group_details; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.group_details (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    member_count smallint NOT NULL,
    n_gatherings integer NOT NULL,
    n_days integer NOT NULL,
    first_at date,
    last_at date,
    level smallint NOT NULL
);

ALTER TABLE ONLY public.group_details FORCE ROW LEVEL SECURITY;


--
-- Name: holdout_freezes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.holdout_freezes (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    is_current boolean NOT NULL,
    source text NOT NULL,
    item_count integer NOT NULL,
    seed bigint,
    snapshot_storage_key text,
    frozen_at timestamp with time zone DEFAULT now() NOT NULL,
    frozen_by text NOT NULL,
    near_dup_image_run_id uuid,
    near_dup_item_run_id uuid,
    moved_by_near_dup integer DEFAULT 0 NOT NULL
);

ALTER TABLE ONLY public.holdout_freezes FORCE ROW LEVEL SECURITY;


--
-- Name: holdout_near_dup_moves; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.holdout_near_dup_moves (
    id bigint NOT NULL,
    item_id bigint NOT NULL,
    anchor_item_id bigint NOT NULL,
    group_id uuid,
    freeze_id uuid,
    run_id uuid,
    moved_at timestamp with time zone DEFAULT now() NOT NULL,
    project_id uuid NOT NULL
);

ALTER TABLE ONLY public.holdout_near_dup_moves FORCE ROW LEVEL SECURITY;


--
-- Name: holdout_near_dup_moves_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.holdout_near_dup_moves ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.holdout_near_dup_moves_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: holiday_details; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.holiday_details (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    holiday_key text NOT NULL,
    country_code character(2) NOT NULL,
    subdivision text
);

ALTER TABLE ONLY public.holiday_details FORCE ROW LEVEL SECURITY;


--
-- Name: ingest_source_files; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.ingest_source_files (
    source_id uuid NOT NULL,
    file_key text NOT NULL,
    status text NOT NULL,
    job_id uuid,
    attempts integer DEFAULT 0 NOT NULL,
    image_id text,
    error text,
    enqueued_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    retry_at timestamp with time zone,
    transient_attempts integer DEFAULT 0 NOT NULL,
    CONSTRAINT ck_ingest_source_files_status CHECK ((status = ANY (ARRAY['pending'::text, 'claimed'::text, 'done'::text, 'failed'::text, 'skipped'::text])))
);

ALTER TABLE ONLY public.ingest_source_files FORCE ROW LEVEL SECURITY;


--
-- Name: ingest_sources; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.ingest_sources (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    name text NOT NULL,
    kind text NOT NULL,
    config jsonb NOT NULL,
    schedule jsonb NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    revision bigint DEFAULT '1'::bigint NOT NULL,
    last_poll_at timestamp with time zone,
    scan_state jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.ingest_sources FORCE ROW LEVEL SECURITY;


--
-- Name: item_notes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.item_notes (
    note_key bigint NOT NULL,
    project_id uuid NOT NULL,
    item_key bigint NOT NULL,
    kind text NOT NULL,
    analyser_id integer NOT NULL,
    import_id uuid,
    body jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_item_notes_kind CHECK ((kind = ANY (ARRAY['proposal'::text, 'class_mismatch'::text, 'missed_label'::text, 'unmatched_detection'::text])))
);

ALTER TABLE ONLY public.item_notes FORCE ROW LEVEL SECURITY;


--
-- Name: item_notes_note_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.item_notes ALTER COLUMN note_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.item_notes_note_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: item_projections; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.item_projections (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    x real NOT NULL,
    y real NOT NULL
)
WITH (fillfactor='90');

ALTER TABLE ONLY public.item_projections FORCE ROW LEVEL SECURITY;


--
-- Name: item_region_results; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.item_region_results (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    status text NOT NULL,
    reason text,
    verified boolean,
    verified_at timestamp with time zone,
    verifier text,
    verifier_version text,
    auto_confirmed boolean,
    visible boolean,
    skip_verify boolean,
    gate_skip text,
    detector_chain text[] DEFAULT '{}'::text[] NOT NULL,
    set_complete boolean,
    detected_at timestamp with time zone DEFAULT now() NOT NULL
)
WITH (fillfactor='90');

ALTER TABLE ONLY public.item_region_results FORCE ROW LEVEL SECURITY;


--
-- Name: item_scores; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.item_scores (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    kind text NOT NULL,
    analyser_id integer NOT NULL,
    score real NOT NULL,
    scored_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_item_scores_kind CHECK ((kind = ANY (ARRAY['uniqueness'::text, 'mistakenness'::text])))
)
WITH (fillfactor='90');

ALTER TABLE ONLY public.item_scores FORCE ROW LEVEL SECURITY;


--
-- Name: item_state; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.item_state (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    crop_id uuid NOT NULL,
    bbox real[] NOT NULL,
    area real NOT NULL,
    rank smallint NOT NULL,
    geometry_source text NOT NULL,
    geometry_revision integer NOT NULL,
    class_id integer,
    class_source text,
    label_source text,
    class_validated boolean DEFAULT false NOT NULL,
    class_unresolved boolean DEFAULT false NOT NULL,
    class_labeled_at timestamp with time zone,
    class_confidence real,
    class_claim_id bigint,
    class_op_id uuid,
    class_opinion_source text,
    vlm_suggestion_dismissed boolean DEFAULT false NOT NULL,
    needs_new_class boolean DEFAULT false NOT NULL,
    probe_dismissed_class text,
    excluded boolean DEFAULT false NOT NULL,
    excluded_reason text,
    excluded_at timestamp with time zone,
    holdout boolean DEFAULT false NOT NULL,
    review_dismissed_at timestamp with time zone,
    audit_sample boolean DEFAULT false NOT NULL,
    audit_outcome text,
    combine_conflict boolean DEFAULT false NOT NULL,
    import_ids uuid[],
    region_status text,
    region_validated boolean DEFAULT false NOT NULL,
    region_verifier text,
    region_label_source text,
    region_count smallint DEFAULT 0 NOT NULL,
    region_rejected_count smallint DEFAULT 0 NOT NULL,
    region_max_score real,
    region_revision integer NOT NULL,
    region_set_complete boolean,
    region_seen_seq integer DEFAULT 0 NOT NULL,
    geometry_pinned boolean DEFAULT false NOT NULL,
    moved_partition_id uuid,
    moved_cluster_uid uuid,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    detector_class_name text,
    detector_confidence real,
    vlm_confidence text,
    vlm_class_empty boolean DEFAULT false NOT NULL,
    detector_analyser_id integer,
    CONSTRAINT ck_item_state_geometry_source CHECK ((geometry_source = ANY (ARRAY['detector'::text, 'human'::text, 'import'::text])))
)
WITH (autovacuum_vacuum_scale_factor='0.01', autovacuum_vacuum_threshold='1000', autovacuum_vacuum_cost_limit='2000', fillfactor='90');
ALTER TABLE ONLY public.item_state ALTER COLUMN class_id SET STATISTICS 1000;

ALTER TABLE ONLY public.item_state FORCE ROW LEVEL SECURITY;


--
-- Name: items; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.items (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    crop_id uuid NOT NULL,
    box_seq integer DEFAULT 0 NOT NULL,
    geometry_seq integer DEFAULT 0 NOT NULL,
    region_seq integer DEFAULT 0 NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    sort_area real DEFAULT 0 NOT NULL,
    sort_rank smallint DEFAULT 0 NOT NULL
)
WITH (fillfactor='90');

ALTER TABLE ONLY public.items FORCE ROW LEVEL SECURITY;


--
-- Name: items_item_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.items ALTER COLUMN item_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.items_item_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: job_attempts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.job_attempts (
    job_id uuid NOT NULL,
    attempt integer NOT NULL,
    fencing_token bigint NOT NULL,
    owner text NOT NULL,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    ended_at timestamp with time zone,
    outcome text,
    error_code text,
    error_message text,
    CONSTRAINT ck_job_attempts_outcome CHECK ((outcome = ANY (ARRAY['completed'::text, 'completed_with_errors'::text, 'failed'::text, 'cancelled'::text, 'paused'::text, 'interrupted'::text, 'lost'::text, 'time_limit'::text, 'yielded'::text])))
);

ALTER TABLE ONLY public.job_attempts FORCE ROW LEVEL SECURITY;


--
-- Name: job_items; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.job_items (
    job_id uuid NOT NULL,
    "position" integer NOT NULL,
    item_id text NOT NULL
);

ALTER TABLE ONLY public.job_items FORCE ROW LEVEL SECURITY;


--
-- Name: jobs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.jobs (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid,
    kind text NOT NULL,
    scope text DEFAULT ''::text NOT NULL,
    exclusive_group text,
    queue text NOT NULL,
    status text NOT NULL,
    params jsonb DEFAULT '{}'::jsonb NOT NULL,
    checkpoint jsonb,
    progress jsonb DEFAULT '{}'::jsonb NOT NULL,
    progress_updated_at timestamp with time zone,
    result jsonb,
    error_code text,
    error_message text,
    attempt integer DEFAULT 0 NOT NULL,
    retry_count integer DEFAULT 0 NOT NULL,
    max_attempts integer DEFAULT 3 NOT NULL,
    auto_resume boolean DEFAULT false NOT NULL,
    fencing_token bigint DEFAULT '0'::bigint NOT NULL,
    owner text,
    heartbeat_at timestamp with time zone,
    lease_expires_at timestamp with time zone,
    max_queue_wait interval NOT NULL,
    dispatch_count integer DEFAULT 0 NOT NULL,
    last_dispatched_at timestamp with time zone,
    cancel_requested_at timestamp with time zone,
    cancel_requested_by text,
    pause_requested_at timestamp with time zone,
    pause_reason text,
    idempotency_key text,
    parent_job_id uuid,
    requested_by text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    queued_at timestamp with time zone,
    started_at timestamp with time zone,
    finished_at timestamp with time zone,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    requested_by_user_key bigint DEFAULT public.op_scope_user(),
    CONSTRAINT ck_jobs_finished_iff_terminal CHECK (((status = ANY (ARRAY['cancelled'::text, 'completed'::text, 'completed_with_errors'::text, 'failed'::text])) = (finished_at IS NOT NULL))),
    CONSTRAINT ck_jobs_idempotency_key CHECK (((length(idempotency_key) >= 8) AND (length(idempotency_key) <= 200))),
    CONSTRAINT ck_jobs_live_has_lease CHECK (((status <> ALL (ARRAY['running'::text, 'cancelling'::text])) OR ((owner IS NOT NULL) AND (lease_expires_at IS NOT NULL)))),
    CONSTRAINT ck_jobs_max_attempts CHECK (((max_attempts >= 1) AND (max_attempts <= 10))),
    CONSTRAINT ck_jobs_pause_reason CHECK ((pause_reason = ANY (ARRAY['user'::text, 'audit'::text, 'budget'::text, 'project_paused'::text, 'vlm_unavailable'::text, 'queue_paused'::text]))),
    CONSTRAINT ck_jobs_paused_has_reason CHECK (((status <> 'paused'::text) OR (pause_reason IS NOT NULL))),
    CONSTRAINT ck_jobs_status CHECK ((status = ANY (ARRAY['queued'::text, 'running'::text, 'paused'::text, 'cancelling'::text, 'completed'::text, 'completed_with_errors'::text, 'failed'::text, 'cancelled'::text, 'interrupted'::text])))
)
WITH (fillfactor='70', autovacuum_vacuum_scale_factor='0.02', autovacuum_vacuum_threshold='50', autovacuum_vacuum_cost_delay='2');

ALTER TABLE ONLY public.jobs FORCE ROW LEVEL SECURITY;


--
-- Name: label_operations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.label_operations (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    kind text NOT NULL,
    status text NOT NULL,
    params jsonb NOT NULL,
    member_count integer DEFAULT 0 NOT NULL,
    job_id uuid,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL,
    undone_at timestamp with time zone,
    dataset_import_id uuid,
    CONSTRAINT ck_label_operations_status CHECK ((status = ANY (ARRAY['writing'::text, 'written'::text, 'undoing'::text, 'undone'::text, 'failed'::text])))
);

ALTER TABLE ONLY public.label_operations FORCE ROW LEVEL SECURITY;


--
-- Name: library_health_findings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.library_health_findings (
    finding_key bigint NOT NULL,
    project_id uuid NOT NULL,
    job_id uuid,
    kind text NOT NULL,
    photo_key bigint,
    path text,
    detail jsonb DEFAULT '{}'::jsonb NOT NULL,
    found_at timestamp with time zone DEFAULT now() NOT NULL,
    dismissed_at timestamp with time zone,
    resolved_at timestamp with time zone,
    CONSTRAINT ck_library_health_findings_kind CHECK ((kind = ANY (ARRAY['unknown_file'::text, 'missing_original'::text, 'checksum_mismatch'::text, 'orphan_derived'::text, 'root_unmounted'::text])))
);

ALTER TABLE ONLY public.library_health_findings FORCE ROW LEVEL SECURITY;


--
-- Name: library_health_findings_finding_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.library_health_findings ALTER COLUMN finding_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.library_health_findings_finding_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: library_import_items; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.library_import_items (
    project_id uuid NOT NULL,
    source_kind text NOT NULL,
    subject_kind text NOT NULL,
    source_ref text NOT NULL,
    photo_key bigint,
    entity_key bigint,
    fields jsonb NOT NULL,
    op_id uuid,
    job_id uuid,
    imported_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_library_import_items_one_subject CHECK (((photo_key IS NULL) <> (entity_key IS NULL))),
    CONSTRAINT ck_library_import_items_source_kind CHECK ((source_kind = ANY (ARRAY['takeout'::text, 'immich'::text, 'apple_photos'::text, 'phone'::text]))),
    CONSTRAINT ck_library_import_items_subject_kind CHECK ((subject_kind = ANY (ARRAY['photo'::text, 'album'::text, 'person'::text])))
);

ALTER TABLE ONLY public.library_import_items FORCE ROW LEVEL SECURITY;


--
-- Name: library_statistics; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.library_statistics (
    project_id uuid NOT NULL,
    computed_at timestamp with time zone DEFAULT now() NOT NULL,
    body jsonb NOT NULL
);

ALTER TABLE ONLY public.library_statistics FORCE ROW LEVEL SECURITY;


--
-- Name: library_videos; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.library_videos (
    video_key bigint NOT NULL,
    project_id uuid NOT NULL,
    content_key text NOT NULL,
    path text NOT NULL,
    size_bytes bigint NOT NULL,
    duration_s real,
    codec text,
    width integer,
    height integer,
    capture jsonb,
    has_track boolean DEFAULT false NOT NULL,
    source_state text DEFAULT 'present'::text NOT NULL,
    scanned_at timestamp with time zone DEFAULT now() NOT NULL,
    start_utc timestamp with time zone,
    end_utc timestamp with time zone,
    container text,
    codec_string text,
    audio_codec text,
    bit_depth smallint,
    transfer text,
    frame_rate real,
    rotation_deg smallint,
    tracks_reader text,
    photo_key bigint NOT NULL,
    analysed_at timestamp with time zone,
    analysis_version text,
    poster_t_s real,
    storyboard jsonb,
    analysed_to_s real,
    start_offset_s real,
    requested_choice jsonb,
    analysed_choice jsonb,
    analysed_stages text[],
    sample_every_s real,
    reanalyse_from_zero boolean DEFAULT false NOT NULL,
    confirmed_losses jsonb,
    refusal_basis text,
    CONSTRAINT ck_library_videos_rotation_deg CHECK (((rotation_deg IS NULL) OR (rotation_deg = ANY (ARRAY[0, 90, 180, 270])))),
    CONSTRAINT ck_library_videos_source_state CHECK ((source_state = ANY (ARRAY['present'::text, 'moved'::text, 'missing'::text]))),
    CONSTRAINT ck_library_videos_start_offset_s CHECK (((start_offset_s IS NULL) OR (start_offset_s >= (0)::double precision))),
    CONSTRAINT ck_library_videos_transfer CHECK (((transfer IS NULL) OR (transfer = ANY (ARRAY['sdr'::text, 'hlg'::text, 'pq'::text]))))
);

ALTER TABLE ONLY public.library_videos FORCE ROW LEVEL SECURITY;


--
-- Name: library_videos_video_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.library_videos ALTER COLUMN video_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.library_videos_video_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: meaning_details; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.meaning_details (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    meaning_kind text NOT NULL,
    mode text NOT NULL,
    active boolean DEFAULT true NOT NULL,
    document_revision bigint NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_meaning_details_meaning_kind CHECK ((meaning_kind = ANY (ARRAY['theme'::text, 'event_kind'::text, 'utility'::text, 'setting'::text]))),
    CONSTRAINT ck_meaning_details_mode CHECK ((mode = ANY (ARRAY['photo'::text, 'group'::text])))
);

ALTER TABLE ONLY public.meaning_details FORCE ROW LEVEL SECURITY;


--
-- Name: meaning_keep_out; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.meaning_keep_out (
    photo_key bigint NOT NULL,
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    score real NOT NULL
);

ALTER TABLE ONLY public.meaning_keep_out FORCE ROW LEVEL SECURITY;


--
-- Name: media_track_points; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.media_track_points (
    track_key bigint NOT NULL,
    project_id uuid NOT NULL,
    seq integer NOT NULL,
    t_utc timestamp with time zone NOT NULL,
    lat double precision NOT NULL,
    lon double precision NOT NULL,
    alt_m real,
    speed_mps real,
    heading_deg real,
    t_media_s real
);

ALTER TABLE ONLY public.media_track_points FORCE ROW LEVEL SECURITY;


--
-- Name: media_tracks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.media_tracks (
    track_key bigint NOT NULL,
    project_id uuid NOT NULL,
    track_id uuid DEFAULT uuidv7() NOT NULL,
    source_kind text NOT NULL,
    video_key bigint,
    file_name text NOT NULL,
    device text,
    start_utc timestamp with time zone NOT NULL,
    end_utc timestamp with time zone NOT NULL,
    n_points integer NOT NULL,
    min_lat real NOT NULL,
    min_lon real NOT NULL,
    max_lat real NOT NULL,
    max_lon real NOT NULL,
    simplified jsonb NOT NULL,
    policy_applied text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    trashed_at timestamp with time zone,
    source_sha256 bytea,
    CONSTRAINT ck_media_tracks_policy_applied CHECK ((policy_applied = ANY (ARRAY['store'::text, 'store_coarse'::text]))),
    CONSTRAINT ck_media_tracks_source_kind CHECK ((source_kind = ANY (ARRAY['video_embedded'::text, 'gpx_file'::text, 'gpx_upload'::text])))
);

ALTER TABLE ONLY public.media_tracks FORCE ROW LEVEL SECURITY;


--
-- Name: media_tracks_track_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.media_tracks ALTER COLUMN track_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.media_tracks_track_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: membership_state; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.membership_state (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    subject_kind text NOT NULL,
    subject_key bigint NOT NULL,
    source text NOT NULL,
    "position" double precision,
    weight real,
    CONSTRAINT ck_membership_state_source CHECK ((source = ANY (ARRAY['machine'::text, 'human'::text])))
)
WITH (autovacuum_vacuum_scale_factor='0.02', autovacuum_analyze_scale_factor='0.01');

ALTER TABLE ONLY public.membership_state FORCE ROW LEVEL SECURITY;


--
-- Name: memory_chapters; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.memory_chapters (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    idx smallint NOT NULL,
    title text NOT NULL,
    caption text
);

ALTER TABLE ONLY public.memory_chapters FORCE ROW LEVEL SECURITY;


--
-- Name: memory_details; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.memory_details (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    kind text NOT NULL,
    period_start date NOT NULL,
    period_end date NOT NULL,
    score real NOT NULL,
    mood text,
    title_source text NOT NULL,
    subtitle text,
    reasons jsonb NOT NULL,
    generator_version text NOT NULL,
    seen_at timestamp with time zone,
    analyser_id integer NOT NULL,
    stage text DEFAULT 'ready'::text NOT NULL,
    ready_at timestamp with time zone,
    built_at timestamp with time zone,
    n_new_photos integer DEFAULT 0 NOT NULL,
    score_terms jsonb,
    event_entity_key bigint,
    CONSTRAINT ck_memory_details_kind CHECK ((kind = ANY (ARRAY['on_this_day'::text, 'trip'::text, 'event'::text, 'person'::text, 'holiday'::text, 'birthday'::text, 'calendar'::text, 'theme'::text, 'prompt'::text, 'period'::text, 'rediscover'::text, 'tradition'::text, 'group'::text, 'last_seen'::text]))),
    CONSTRAINT ck_memory_details_mood CHECK (((mood IS NULL) OR (mood = ANY (ARRAY['calm'::text, 'warm'::text, 'upbeat'::text])))),
    CONSTRAINT ck_memory_details_stage CHECK ((stage = ANY (ARRAY['draft'::text, 'ready'::text]))),
    CONSTRAINT ck_memory_details_title_source CHECK ((title_source = ANY (ARRAY['calendar'::text, 'holiday'::text, 'birthday'::text, 'vlm'::text, 'template'::text])))
);

ALTER TABLE ONLY public.memory_details FORCE ROW LEVEL SECURITY;


--
-- Name: memory_member_details; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.memory_member_details (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    chapter_idx smallint NOT NULL,
    "position" integer NOT NULL,
    role text NOT NULL,
    caption text,
    reasons jsonb NOT NULL,
    CONSTRAINT ck_memory_member_details_role CHECK ((role = ANY (ARRAY['cover'::text, 'key'::text, 'member'::text])))
);

ALTER TABLE ONLY public.memory_member_details FORCE ROW LEVEL SECURITY;


--
-- Name: memory_surfaced; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.memory_surfaced (
    project_id uuid NOT NULL,
    surfaced_on date NOT NULL,
    entity_key bigint NOT NULL,
    slot smallint NOT NULL,
    reason text NOT NULL,
    years smallint,
    opened_at timestamp with time zone,
    CONSTRAINT ck_memory_surfaced_reason CHECK ((reason = ANY (ARRAY['new'::text, 'anniversary'::text, 'occasion'::text, 'rediscover'::text, 'tradition'::text, 'year_in_review'::text])))
);

ALTER TABLE ONLY public.memory_surfaced FORCE ROW LEVEL SECURITY;


--
-- Name: memory_timelines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.memory_timelines (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    timeline jsonb NOT NULL,
    revision bigint NOT NULL
);

ALTER TABLE ONLY public.memory_timelines FORCE ROW LEVEL SECURITY;


--
-- Name: memory_title_drafts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.memory_title_drafts (
    memory_entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    device_key bigint,
    draft text NOT NULL,
    facts_revision bigint NOT NULL,
    state text NOT NULL,
    at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_memory_title_drafts_draft CHECK (((char_length(draft) >= 1) AND (char_length(draft) <= 80))),
    CONSTRAINT ck_memory_title_drafts_state CHECK ((state = ANY (ARRAY['offered'::text, 'used'::text, 'dismissed'::text])))
);

ALTER TABLE ONLY public.memory_title_drafts FORCE ROW LEVEL SECURITY;


--
-- Name: model_engines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.model_engines (
    id uuid DEFAULT uuidv7() NOT NULL,
    model_id uuid NOT NULL,
    triton_model_name text NOT NULL,
    "precision" text NOT NULL,
    input_size integer NOT NULL,
    input_contract jsonb NOT NULL,
    output_contract jsonb NOT NULL,
    build_profile text DEFAULT 'default'::text NOT NULL,
    build_settings jsonb NOT NULL,
    build_stamp text NOT NULL,
    onnx_sha256 text,
    engine_sha256 text,
    device_mib_measured integer,
    max_batch integer NOT NULL,
    opt_batch integer,
    cuda_graphs boolean DEFAULT false NOT NULL,
    parity_ref text,
    parity_report_key text,
    trt_version text NOT NULL,
    gpu_arch text NOT NULL,
    engine_storage_key text,
    build_job_id uuid,
    status text NOT NULL,
    built_at timestamp with time zone,
    CONSTRAINT ck_model_engines_build_profile CHECK ((build_profile = ANY (ARRAY['default'::text, 'small'::text]))),
    CONSTRAINT ck_model_engines_precision CHECK (("precision" = ANY (ARRAY['fp32'::text, 'fp16'::text, 'int8'::text]))),
    CONSTRAINT ck_model_engines_status CHECK ((status = ANY (ARRAY['building'::text, 'ready'::text, 'failed'::text])))
);

ALTER TABLE ONLY public.model_engines FORCE ROW LEVEL SECURITY;


--
-- Name: model_shares; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.model_shares (
    model_id uuid NOT NULL,
    consumer_project_id uuid NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL
);

ALTER TABLE ONLY public.model_shares FORCE ROW LEVEL SECURITY;


--
-- Name: model_suppression_settings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.model_suppression_settings (
    id integer NOT NULL,
    model_name text NOT NULL,
    conf real,
    iou real,
    agnostic boolean,
    max_det integer,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_model_suppression_settings_conf CHECK (((conf IS NULL) OR ((conf >= (0)::double precision) AND (conf <= (1)::double precision)))),
    CONSTRAINT ck_model_suppression_settings_iou CHECK (((iou IS NULL) OR ((iou >= (0)::double precision) AND (iou <= (1)::double precision)))),
    CONSTRAINT ck_model_suppression_settings_max_det CHECK (((max_det IS NULL) OR ((max_det >= 1) AND (max_det <= 300))))
);


--
-- Name: model_suppression_settings_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.model_suppression_settings ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.model_suppression_settings_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: models; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.models (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid,
    name text NOT NULL,
    version integer NOT NULL,
    origin text NOT NULL,
    training_run_id uuid,
    family text NOT NULL,
    task text NOT NULL,
    labels text[] NOT NULL,
    artifact_storage_key text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL,
    sharing_revision integer DEFAULT 1 NOT NULL,
    CONSTRAINT ck_models_origin CHECK ((origin = ANY (ARRAY['trained'::text, 'uploaded'::text, 'builtin'::text]))),
    CONSTRAINT ck_models_sharing_revision CHECK ((sharing_revision >= 1)),
    CONSTRAINT ck_models_version CHECK ((version >= 1))
);

ALTER TABLE ONLY public.models FORCE ROW LEVEL SECURITY;


--
-- Name: motion_clips; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.motion_clips (
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    storage_key text NOT NULL,
    tracks_reader text NOT NULL,
    size_bytes bigint NOT NULL,
    duration_s real,
    codec text,
    width integer,
    height integer,
    container text,
    codec_string text,
    audio_codec text,
    bit_depth smallint,
    transfer text,
    frame_rate real,
    rotation_deg smallint,
    CONSTRAINT ck_motion_clips_rotation_deg CHECK (((rotation_deg IS NULL) OR (rotation_deg = ANY (ARRAY[0, 90, 180, 270])))),
    CONSTRAINT ck_motion_clips_transfer CHECK (((transfer IS NULL) OR (transfer = ANY (ARRAY['sdr'::text, 'hlg'::text, 'pq'::text]))))
);

ALTER TABLE ONLY public.motion_clips FORCE ROW LEVEL SECURITY;


--
-- Name: music_tracks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.music_tracks (
    music_track_key bigint NOT NULL,
    project_id uuid NOT NULL,
    track_id uuid DEFAULT uuidv7() NOT NULL,
    title text NOT NULL,
    artist text NOT NULL,
    mood text,
    licence text NOT NULL,
    licence_url text NOT NULL,
    attribution text,
    storage_key text NOT NULL,
    duration_s real NOT NULL,
    bpm real,
    beats_key text,
    analysed_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_music_tracks_mood CHECK (((mood IS NULL) OR (mood = ANY (ARRAY['calm'::text, 'warm'::text, 'upbeat'::text]))))
);

ALTER TABLE ONLY public.music_tracks FORCE ROW LEVEL SECURITY;


--
-- Name: music_tracks_music_track_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.music_tracks ALTER COLUMN music_track_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.music_tracks_music_track_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: near_dup_edges; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.near_dup_edges (
    id bigint NOT NULL,
    level text NOT NULL,
    space text NOT NULL,
    a_id bigint NOT NULL,
    b_id bigint NOT NULL,
    kind text NOT NULL,
    score real NOT NULL,
    computed_at timestamp with time zone DEFAULT now() NOT NULL,
    project_id uuid NOT NULL,
    CONSTRAINT ck_near_dup_edges_kind CHECK ((kind = 'embedding'::text)),
    CONSTRAINT ck_near_dup_edges_level CHECK ((level = ANY (ARRAY['image'::text, 'item'::text]))),
    CONSTRAINT ck_near_dup_edges_ordered CHECK ((a_id < b_id))
);

ALTER TABLE ONLY public.near_dup_edges FORCE ROW LEVEL SECURITY;


--
-- Name: near_dup_edges_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.near_dup_edges ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.near_dup_edges_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: near_dup_groups; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.near_dup_groups (
    id uuid DEFAULT uuidv7() NOT NULL,
    purpose text NOT NULL,
    lineage_id uuid NOT NULL,
    representative_id bigint NOT NULL,
    member_count integer NOT NULL,
    min_edge_cosine real NOT NULL,
    min_cosine_to_rep real NOT NULL,
    has_holdout boolean DEFAULT false NOT NULL,
    run_id uuid NOT NULL,
    project_id uuid NOT NULL,
    auto_top_key bigint,
    reason text DEFAULT 'near_copy'::text NOT NULL,
    CONSTRAINT ck_near_dup_groups_purpose CHECK ((purpose = ANY (ARRAY['dedup'::text, 'leak'::text]))),
    CONSTRAINT ck_near_dup_groups_reason CHECK ((reason = ANY (ARRAY['near_copy'::text, 'edited_copy'::text, 'raw_pair'::text]))),
    CONSTRAINT ck_near_dup_groups_size CHECK ((member_count >= 2))
);

ALTER TABLE ONLY public.near_dup_groups FORCE ROW LEVEL SECURITY;


--
-- Name: near_dup_members; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.near_dup_members (
    purpose text NOT NULL,
    member_id bigint NOT NULL,
    group_id uuid NOT NULL,
    is_representative boolean NOT NULL,
    cosine_to_rep real NOT NULL,
    run_id uuid NOT NULL,
    project_id uuid NOT NULL,
    CONSTRAINT ck_near_dup_members_purpose CHECK ((purpose = ANY (ARRAY['dedup'::text, 'leak'::text])))
);

ALTER TABLE ONLY public.near_dup_members FORCE ROW LEVEL SECURITY;


--
-- Name: near_dup_pending; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.near_dup_pending (
    id bigint NOT NULL,
    level text NOT NULL,
    member_id bigint NOT NULL,
    reason text NOT NULL,
    enqueued_at timestamp with time zone DEFAULT now() NOT NULL,
    claimed_by_job_id uuid,
    project_id uuid NOT NULL,
    CONSTRAINT ck_near_dup_pending_level CHECK ((level = ANY (ARRAY['image'::text, 'item'::text]))),
    CONSTRAINT ck_near_dup_pending_reason CHECK ((reason = ANY (ARRAY['added'::text, 'vector_changed'::text, 'boxes_changed'::text, 'deleted'::text, 'group_changed'::text])))
);

ALTER TABLE ONLY public.near_dup_pending FORCE ROW LEVEL SECURITY;


--
-- Name: near_dup_pending_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.near_dup_pending ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.near_dup_pending_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: near_dup_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.near_dup_runs (
    id uuid DEFAULT uuidv7() NOT NULL,
    level text NOT NULL,
    mode text NOT NULL,
    status text NOT NULL,
    job_id uuid,
    parent_run_id uuid,
    profile_config_id uuid,
    profile_revision integer,
    params jsonb NOT NULL,
    space text NOT NULL,
    algorithm_version text NOT NULL,
    members_scored integer DEFAULT 0 NOT NULL,
    dedup_groups integer DEFAULT 0 NOT NULL,
    leak_groups integer DEFAULT 0 NOT NULL,
    grouped_members integer DEFAULT 0 NOT NULL,
    largest_group integer DEFAULT 0 NOT NULL,
    oversized_split integer DEFAULT 0 NOT NULL,
    holdout_absorbed integer DEFAULT 0 NOT NULL,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    project_id uuid NOT NULL,
    summaries_named_at timestamp with time zone,
    CONSTRAINT ck_near_dup_runs_building_unfinished CHECK (((status = 'building'::text) = (finished_at IS NULL))),
    CONSTRAINT ck_near_dup_runs_has_profile CHECK ((profile_config_id IS NOT NULL)),
    CONSTRAINT ck_near_dup_runs_level CHECK ((level = ANY (ARRAY['image'::text, 'item'::text]))),
    CONSTRAINT ck_near_dup_runs_mode CHECK ((mode = ANY (ARRAY['full'::text, 'incremental'::text]))),
    CONSTRAINT ck_near_dup_runs_profile_pair CHECK (((profile_config_id IS NULL) = (profile_revision IS NULL))),
    CONSTRAINT ck_near_dup_runs_status CHECK ((status = ANY (ARRAY['building'::text, 'current'::text, 'superseded'::text, 'failed'::text])))
);

ALTER TABLE ONLY public.near_dup_runs FORCE ROW LEVEL SECURITY;


--
-- Name: notification_outbox; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.notification_outbox (
    outbox_key bigint NOT NULL,
    user_key bigint NOT NULL,
    kind text NOT NULL,
    payload jsonb DEFAULT '{}'::jsonb NOT NULL,
    dedupe_key text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    send_after timestamp with time zone DEFAULT now() NOT NULL,
    sent_at timestamp with time zone,
    attempts integer DEFAULT 0 NOT NULL,
    last_error_code text,
    CONSTRAINT ck_notification_outbox_attempts CHECK ((attempts >= 0)),
    CONSTRAINT ck_notification_outbox_kind CHECK ((kind = ANY (ARRAY['album_shared'::text, 'photos_added'::text, 'comment_added'::text, 'partner_added'::text, 'account_link'::text])))
);

ALTER TABLE ONLY public.notification_outbox FORCE ROW LEVEL SECURITY;


--
-- Name: notification_outbox_outbox_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.notification_outbox ALTER COLUMN outbox_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.notification_outbox_outbox_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: notification_prefs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.notification_prefs (
    user_key bigint NOT NULL,
    kind text NOT NULL,
    email boolean DEFAULT true NOT NULL,
    unsubscribe_hash bytea NOT NULL,
    CONSTRAINT ck_notification_prefs_kind CHECK ((kind = ANY (ARRAY['album_shared'::text, 'photos_added'::text, 'comment_added'::text, 'partner_added'::text]))),
    CONSTRAINT ck_notification_prefs_unsubscribe_hash_len CHECK ((octet_length(unsubscribe_hash) = 32))
);

ALTER TABLE ONLY public.notification_prefs FORCE ROW LEVEL SECURITY;


--
-- Name: orphan_files; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.orphan_files (
    orphan_key bigint NOT NULL,
    project_id uuid NOT NULL,
    role text NOT NULL,
    storage_key text NOT NULL,
    size_bytes bigint NOT NULL,
    source_state text DEFAULT 'present'::text NOT NULL,
    found_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_orphan_files_role CHECK ((role = ANY (ARRAY['motion'::text, 'edited'::text, 'recipe'::text, 'raw'::text, 'sidecar'::text, 'subtitle'::text]))),
    CONSTRAINT ck_orphan_files_source_state CHECK ((source_state = ANY (ARRAY['present'::text, 'moved'::text, 'missing'::text])))
);

ALTER TABLE ONLY public.orphan_files FORCE ROW LEVEL SECURITY;


--
-- Name: orphan_files_orphan_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.orphan_files ALTER COLUMN orphan_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.orphan_files_orphan_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: outbound_copies; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.outbound_copies (
    copy_key bigint NOT NULL,
    copy_id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    part text NOT NULL,
    privacy_revision bigint NOT NULL,
    styles text NOT NULL,
    box_digest text NOT NULL,
    recipe smallint NOT NULL,
    ledger_stamp text,
    state text DEFAULT 'pending'::text NOT NULL,
    reason text,
    method text,
    fallback text,
    bytes bigint,
    job_id uuid,
    made_at timestamp with time zone,
    used_at timestamp with time zone DEFAULT now() NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_outbound_copies_box_digest CHECK ((box_digest ~ '^[0-9a-f]{64}$'::text)),
    CONSTRAINT ck_outbound_copies_fallback CHECK (((fallback IS NULL) OR ((NOT (method IS DISTINCT FROM 'full'::text)) AND (fallback = ANY (ARRAY['codec_not_h264'::text, 'profile_unsupported'::text, 'interlaced'::text, 'variable_frame_rate'::text, 'rotated'::text, 'edit_list'::text, 'parameter_change'::text, 'open_gop'::text, 'dirty_majority'::text, 'join_check_failed'::text]))))),
    CONSTRAINT ck_outbound_copies_ledger_stamp CHECK (((part = 'video'::text) = (ledger_stamp IS NOT NULL))),
    CONSTRAINT ck_outbound_copies_method CHECK (((method IS NULL) OR (method = ANY (ARRAY['picture'::text, 'copy'::text, 'segments'::text, 'full'::text])))),
    CONSTRAINT ck_outbound_copies_part CHECK ((part = ANY (ARRAY['pictures'::text, 'video'::text]))),
    CONSTRAINT ck_outbound_copies_reason CHECK (((state = 'failed'::text) = (reason IS NOT NULL))),
    CONSTRAINT ck_outbound_copies_state CHECK ((state = ANY (ARRAY['pending'::text, 'ready'::text, 'failed'::text]))),
    CONSTRAINT ck_outbound_copies_styles CHECK ((styles = ANY (ARRAY['face=show;plate=show'::text, 'face=show;plate=blur'::text, 'face=show;plate=hide'::text, 'face=blur;plate=show'::text, 'face=blur;plate=blur'::text, 'face=blur;plate=hide'::text, 'face=hide;plate=show'::text, 'face=hide;plate=blur'::text, 'face=hide;plate=hide'::text])))
);

ALTER TABLE ONLY public.outbound_copies FORCE ROW LEVEL SECURITY;


--
-- Name: outbound_copies_copy_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.outbound_copies ALTER COLUMN copy_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.outbound_copies_copy_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: partition_clusters; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.partition_clusters (
    partition_id uuid NOT NULL,
    cluster_uid uuid NOT NULL,
    project_id uuid NOT NULL,
    display_no integer NOT NULL,
    parent_uid uuid,
    transition text NOT NULL,
    predecessor_uids uuid[] DEFAULT '{}'::uuid[] NOT NULL,
    size integer NOT NULL,
    dispersion real,
    prototypes jsonb DEFAULT '[]'::jsonb NOT NULL,
    CONSTRAINT ck_partition_clusters_size CHECK ((size > 0)),
    CONSTRAINT ck_partition_clusters_transition CHECK ((transition = ANY (ARRAY['new'::text, 'survived'::text, 'split'::text, 'merged'::text, 'absorbed'::text])))
);

ALTER TABLE ONLY public.partition_clusters FORCE ROW LEVEL SECURITY;


--
-- Name: partner_shares; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.partner_shares (
    partner_key bigint NOT NULL,
    project_id uuid NOT NULL,
    partner_id uuid DEFAULT uuidv7() NOT NULL,
    owner_user_key bigint NOT NULL,
    partner_user_key bigint NOT NULL,
    details text NOT NULL,
    allow_download boolean NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    include_plate_text boolean DEFAULT false NOT NULL,
    CONSTRAINT ck_partner_shares_details CHECK ((details = ANY (ARRAY['keep'::text, 'coarse'::text, 'drop'::text, 'strip'::text]))),
    CONSTRAINT ck_partner_shares_two_people CHECK ((owner_user_key <> partner_user_key))
);

ALTER TABLE ONLY public.partner_shares FORCE ROW LEVEL SECURITY;


--
-- Name: partner_shares_partner_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.partner_shares ALTER COLUMN partner_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.partner_shares_partner_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: passkeys; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.passkeys (
    passkey_key bigint NOT NULL,
    id uuid DEFAULT uuidv7() NOT NULL,
    user_key bigint NOT NULL,
    credential_id bytea NOT NULL,
    public_key bytea NOT NULL,
    sign_count bigint NOT NULL,
    transports text[] DEFAULT '{}'::text[] NOT NULL,
    aaguid uuid,
    backup_eligible boolean NOT NULL,
    backed_up boolean NOT NULL,
    name text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    last_used_at timestamp with time zone,
    CONSTRAINT ck_passkeys_name_len CHECK (((octet_length(name) >= 1) AND (octet_length(name) <= 100))),
    CONSTRAINT ck_passkeys_sign_count CHECK ((sign_count >= 0))
);

ALTER TABLE ONLY public.passkeys FORCE ROW LEVEL SECURITY;


--
-- Name: passkeys_passkey_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.passkeys ALTER COLUMN passkey_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.passkeys_passkey_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: person_details; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.person_details (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    birth_month smallint,
    birth_day smallint,
    birth_year smallint,
    pinned_at timestamp with time zone,
    CONSTRAINT ck_person_details_birth_day CHECK (((birth_day IS NULL) OR ((birth_day >= 1) AND (birth_day <= 31)))),
    CONSTRAINT ck_person_details_birth_month CHECK (((birth_month IS NULL) OR ((birth_month >= 1) AND (birth_month <= 12)))),
    CONSTRAINT ck_person_details_birth_month_day CHECK (((birth_month IS NULL) = (birth_day IS NULL))),
    CONSTRAINT ck_person_details_birth_year CHECK (((birth_year IS NULL) OR ((birth_year >= 1850) AND (birth_year <= 2200))))
);

ALTER TABLE ONLY public.person_details FORCE ROW LEVEL SECURITY;


--
-- Name: person_links; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.person_links (
    link_key bigint NOT NULL,
    link_id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    person_entity_key bigint NOT NULL,
    other_project_id uuid NOT NULL,
    other_person_entity_id uuid NOT NULL,
    state text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    decided_at timestamp with time zone,
    CONSTRAINT ck_person_links_state CHECK ((state = ANY (ARRAY['proposed'::text, 'accepted'::text, 'refused'::text])))
);

ALTER TABLE ONLY public.person_links FORCE ROW LEVEL SECURITY;


--
-- Name: person_links_link_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.person_links ALTER COLUMN link_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.person_links_link_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: person_share_optouts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.person_share_optouts (
    project_id uuid NOT NULL,
    person_entity_key bigint NOT NULL
);

ALTER TABLE ONLY public.person_share_optouts FORCE ROW LEVEL SECURITY;


--
-- Name: phone_connect_codes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.phone_connect_codes (
    code_sha256 bytea NOT NULL,
    user_key bigint NOT NULL,
    project_id uuid NOT NULL,
    device_name text,
    platform text,
    challenge text,
    state text,
    expires_at timestamp with time zone NOT NULL,
    used_at timestamp with time zone,
    pairing_id uuid,
    claimed_at timestamp with time zone,
    approved_at timestamp with time zone,
    denied_at timestamp with time zone,
    polled_at timestamp with time zone,
    CONSTRAINT ck_phone_connect_codes_challenge CHECK ((char_length(challenge) = 43)),
    CONSTRAINT ck_phone_connect_codes_code_sha256 CHECK ((octet_length(code_sha256) = 32)),
    CONSTRAINT ck_phone_connect_codes_device_name CHECK (((char_length(device_name) >= 1) AND (char_length(device_name) <= 80))),
    CONSTRAINT ck_phone_connect_codes_kind CHECK ((((pairing_id IS NULL) AND (device_name IS NOT NULL) AND (platform IS NOT NULL) AND (challenge IS NOT NULL) AND (state IS NOT NULL) AND (claimed_at IS NULL) AND (approved_at IS NULL) AND (denied_at IS NULL) AND (polled_at IS NULL)) OR ((pairing_id IS NOT NULL) AND (state IS NULL) AND ((claimed_at IS NULL) = (device_name IS NULL)) AND ((claimed_at IS NULL) = (platform IS NULL)) AND ((claimed_at IS NULL) = (challenge IS NULL))))),
    CONSTRAINT ck_phone_connect_codes_platform CHECK ((platform = ANY (ARRAY['ios'::text, 'android'::text]))),
    CONSTRAINT ck_phone_connect_codes_verdict CHECK ((((approved_at IS NULL) OR (denied_at IS NULL)) AND ((claimed_at IS NOT NULL) OR ((approved_at IS NULL) AND (denied_at IS NULL)))))
);

ALTER TABLE ONLY public.phone_connect_codes FORCE ROW LEVEL SECURITY;


--
-- Name: phone_devices; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.phone_devices (
    device_key bigint NOT NULL,
    project_id uuid NOT NULL,
    device_id uuid NOT NULL,
    credential_ref uuid NOT NULL,
    name text NOT NULL,
    platform text NOT NULL,
    os_version text NOT NULL,
    app_version text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    last_seen_at timestamp with time zone DEFAULT now() NOT NULL,
    last_backup_at timestamp with time zone,
    backed_up integer DEFAULT 0 NOT NULL,
    waiting integer DEFAULT 0 NOT NULL,
    failed integer DEFAULT 0 NOT NULL,
    last_error text,
    settings jsonb DEFAULT '{}'::jsonb NOT NULL,
    in_flight integer DEFAULT 0 NOT NULL,
    pass_total integer DEFAULT 0 NOT NULL,
    pass_state text DEFAULT 'idle'::text NOT NULL,
    pass_started_at timestamp with time zone,
    CONSTRAINT ck_phone_devices_last_error CHECK (((last_error IS NULL) OR (char_length(last_error) <= 500))),
    CONSTRAINT ck_phone_devices_pass_counts CHECK (((in_flight >= 0) AND (in_flight <= pass_total))),
    CONSTRAINT ck_phone_devices_pass_state CHECK ((pass_state = ANY (ARRAY['idle'::text, 'running'::text, 'deferred'::text]))),
    CONSTRAINT ck_phone_devices_platform CHECK ((platform = ANY (ARRAY['ios'::text, 'android'::text])))
);

ALTER TABLE ONLY public.phone_devices FORCE ROW LEVEL SECURITY;


--
-- Name: phone_devices_device_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.phone_devices ALTER COLUMN device_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.phone_devices_device_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: phone_hints; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.phone_hints (
    photo_key bigint NOT NULL,
    kind text NOT NULL,
    project_id uuid NOT NULL,
    device_key bigint,
    model text NOT NULL,
    payload jsonb NOT NULL,
    at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_phone_hints_kind CHECK ((kind = ANY (ARRAY['text'::text, 'labels'::text, 'quality'::text, 'aesthetics'::text]))),
    CONSTRAINT ck_phone_hints_payload CHECK ((jsonb_typeof(payload) = 'object'::text)),
    CONSTRAINT ck_phone_hints_payload_size CHECK ((octet_length((payload)::text) <= 65536))
);

ALTER TABLE ONLY public.phone_hints FORCE ROW LEVEL SECURITY;


--
-- Name: phone_sync_checkpoints; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.phone_sync_checkpoints (
    device_key bigint NOT NULL,
    project_id uuid NOT NULL,
    kind smallint NOT NULL,
    ack_xid xid8 NOT NULL,
    ack_key1 bigint NOT NULL,
    ack_key2 bigint NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    chain_floor xid8 DEFAULT '0'::xid8 NOT NULL,
    CONSTRAINT ck_phone_sync_checkpoints_kind CHECK ((kind = ANY (ARRAY[1, 2, 3, 4, 5])))
);

ALTER TABLE ONLY public.phone_sync_checkpoints FORCE ROW LEVEL SECURITY;


--
-- Name: phone_sync_floors; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.phone_sync_floors (
    project_id uuid NOT NULL,
    pruned_below xid8 NOT NULL
);

ALTER TABLE ONLY public.phone_sync_floors FORCE ROW LEVEL SECURITY;


--
-- Name: phone_sync_marks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.phone_sync_marks (
    project_id uuid NOT NULL,
    kind smallint NOT NULL,
    key1 bigint NOT NULL,
    key2 bigint DEFAULT 0 NOT NULL,
    wire1 uuid NOT NULL,
    wire2 uuid,
    deleted boolean NOT NULL,
    sync_xid xid8 DEFAULT pg_current_xact_id() NOT NULL,
    CONSTRAINT ck_phone_sync_marks_kind CHECK ((kind = ANY (ARRAY[1, 2, 3]))),
    CONSTRAINT ck_phone_sync_marks_member CHECK (((kind = 3) = (wire2 IS NOT NULL)))
);

ALTER TABLE ONLY public.phone_sync_marks FORCE ROW LEVEL SECURITY;


--
-- Name: phone_uploads; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.phone_uploads (
    upload_key bigint NOT NULL,
    project_id uuid NOT NULL,
    device_key bigint,
    role text NOT NULL,
    content_sha256 bytea NOT NULL,
    imohash text NOT NULL,
    size_bytes bigint NOT NULL,
    kept_key text NOT NULL,
    extension text DEFAULT ''::text NOT NULL,
    image_id uuid,
    of_image_id uuid,
    local_ref text,
    client_name text,
    state text NOT NULL,
    due_at timestamp with time zone DEFAULT now() NOT NULL,
    job_id uuid,
    crashes smallint DEFAULT 0 NOT NULL,
    last_error_code text,
    last_error_message text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_phone_uploads_client_name CHECK (((client_name IS NULL) OR (octet_length(client_name) <= 255))),
    CONSTRAINT ck_phone_uploads_content_sha256 CHECK ((octet_length(content_sha256) = 32)),
    CONSTRAINT ck_phone_uploads_crashes CHECK (((crashes >= 0) AND (crashes <= 3))),
    CONSTRAINT ck_phone_uploads_failed_code CHECK (((state <> 'failed'::text) OR (last_error_code IS NOT NULL))),
    CONSTRAINT ck_phone_uploads_imohash CHECK ((imohash ~ '^[0-9a-f]{32}$'::text)),
    CONSTRAINT ck_phone_uploads_last_error_message CHECK (((last_error_message IS NULL) OR (char_length(last_error_message) <= 500))),
    CONSTRAINT ck_phone_uploads_member_of CHECK (((role <> 'original'::text) = (of_image_id IS NOT NULL))),
    CONSTRAINT ck_phone_uploads_original_id CHECK (((role = 'original'::text) = (image_id IS NOT NULL))),
    CONSTRAINT ck_phone_uploads_role CHECK ((role = ANY (ARRAY['original'::text, 'edited'::text, 'recipe'::text, 'motion'::text]))),
    CONSTRAINT ck_phone_uploads_size_bytes CHECK ((size_bytes > 0)),
    CONSTRAINT ck_phone_uploads_state CHECK ((state = ANY (ARRAY['queued'::text, 'waiting'::text, 'processing'::text, 'failed'::text]))),
    CONSTRAINT ck_phone_uploads_waiting_member CHECK (((state <> 'waiting'::text) OR (role <> 'original'::text)))
);

ALTER TABLE ONLY public.phone_uploads FORCE ROW LEVEL SECURITY;


--
-- Name: phone_uploads_upload_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.phone_uploads ALTER COLUMN upload_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.phone_uploads_upload_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: photo_capture; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_capture (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    taken_local timestamp without time zone,
    taken_utc timestamp without time zone,
    offset_minutes smallint,
    time_source text,
    offset_source text,
    time_precision text,
    camera_make text,
    camera_model text,
    lens_model text,
    focal_length_mm real,
    focal_length_35mm real,
    orientation smallint,
    exif_status text NOT NULL,
    has_location boolean DEFAULT false NOT NULL,
    lat double precision,
    lon double precision,
    altitude_m real,
    location_accuracy_m real,
    heading_deg real,
    location_precision text,
    burst_id text,
    camera_serial text,
    software text,
    title text,
    caption text,
    keywords_read text[],
    gps_speed_mps real,
    gps_direction_ref text,
    gps_datum text,
    projection text,
    content_identifier text,
    hdr_kind text,
    camera_digest text GENERATED ALWAYS AS (md5(
CASE
    WHEN (camera_serial IS NOT NULL) THEN ('serial:'::text || camera_serial)
    WHEN (camera_model IS NOT NULL) THEN ((('model:'::text || COALESCE(camera_make, ''::text)) || '|'::text) || camera_model)
    ELSE NULL::text
END)) STORED,
    CONSTRAINT ck_photo_capture_hdr_kind CHECK (((hdr_kind IS NULL) OR (hdr_kind = ANY (ARRAY['none'::text, 'gain_map'::text, 'pq'::text, 'hlg'::text])))),
    CONSTRAINT ck_photo_capture_position_pair CHECK (((lat IS NULL) = (lon IS NULL))),
    CONSTRAINT ck_photo_capture_projection CHECK (((projection IS NULL) OR (projection = 'equirectangular'::text)))
);

ALTER TABLE ONLY public.photo_capture FORCE ROW LEVEL SECURITY;


--
-- Name: photo_colours; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_colours (
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    colour smallint NOT NULL,
    strength real NOT NULL,
    CONSTRAINT ck_photo_colours_colour CHECK (((colour >= 0) AND (colour <= 10))),
    CONSTRAINT ck_photo_colours_strength CHECK (((strength > (0)::double precision) AND (strength <= (1)::double precision)))
);

ALTER TABLE ONLY public.photo_colours FORCE ROW LEVEL SECURITY;


--
-- Name: photo_counts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_counts (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    items integer NOT NULL,
    labeled integer NOT NULL,
    validated integer NOT NULL,
    unlabeled integer NOT NULL,
    in_holdout integer NOT NULL
)
WITH (fillfactor='90');

ALTER TABLE ONLY public.photo_counts FORCE ROW LEVEL SECURITY;


--
-- Name: sum_deltas; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_deltas (
    project_id uuid NOT NULL,
    kind smallint NOT NULL,
    delta_id bigint NOT NULL,
    source text,
    class_id integer,
    class_source text,
    label_source text,
    class_validated boolean,
    excluded boolean,
    holdout boolean,
    tab text,
    region_status text,
    region_validated boolean,
    region_verifier text,
    detector text,
    state text,
    located boolean,
    photo_key bigint,
    partition_id uuid,
    run_id uuid,
    cluster_uid uuid,
    detector_class_name text,
    group_id uuid,
    n bigint NOT NULL,
    m integer[],
    conf_sum double precision,
    max_updated timestamp with time zone,
    bucket date,
    vis smallint
)
WITH (fillfactor='100', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='10000');

ALTER TABLE ONLY public.sum_deltas FORCE ROW LEVEL SECURITY;


--
-- Name: photo_counts_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.photo_counts_now WITH (security_invoker='true') AS
 SELECT photo_counts.project_id,
    photo_counts.photo_key,
    photo_counts.items AS n,
    photo_counts.labeled,
    photo_counts.validated,
    photo_counts.unlabeled,
    photo_counts.in_holdout
   FROM public.photo_counts
UNION ALL
 SELECT sum_deltas.project_id,
    sum_deltas.photo_key,
    sum_deltas.n,
    sum_deltas.m[1] AS labeled,
    sum_deltas.m[2] AS validated,
    sum_deltas.m[3] AS unlabeled,
    sum_deltas.m[4] AS in_holdout
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 6);


--
-- Name: photo_derivatives; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_derivatives (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    thumbhash bytea,
    aspect real NOT NULL,
    grid_key text,
    at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.photo_derivatives FORCE ROW LEVEL SECURITY;


--
-- Name: photo_exclusions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_exclusions (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    rule_key bigint NOT NULL,
    decision text NOT NULL,
    CONSTRAINT ck_photo_exclusions_decision CHECK ((decision = ANY (ARRAY['forced'::text, 'released'::text])))
);

ALTER TABLE ONLY public.photo_exclusions FORCE ROW LEVEL SECURITY;


--
-- Name: photo_exposure; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_exposure (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    last_shown_at timestamp with time zone,
    shown_count integer DEFAULT 0 NOT NULL,
    last_opened_at timestamp with time zone,
    opened_count integer DEFAULT 0 NOT NULL
);

ALTER TABLE ONLY public.photo_exposure FORCE ROW LEVEL SECURITY;


--
-- Name: photo_face_traits; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_face_traits (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    judged_faces smallint NOT NULL,
    closed_faces smallint NOT NULL,
    smiling_faces smallint NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_photo_face_traits_closed CHECK (((closed_faces >= 0) AND (closed_faces <= judged_faces))),
    CONSTRAINT ck_photo_face_traits_judged CHECK ((judged_faces >= 0)),
    CONSTRAINT ck_photo_face_traits_smiling CHECK (((smiling_faces >= 0) AND (smiling_faces <= judged_faces)))
);

ALTER TABLE ONLY public.photo_face_traits FORCE ROW LEVEL SECURITY;


--
-- Name: photo_files; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_files (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    role text NOT NULL,
    storage_key text NOT NULL,
    size_bytes bigint NOT NULL,
    content_sha256 bytea,
    source_state text DEFAULT 'present'::text NOT NULL,
    recipe jsonb,
    CONSTRAINT ck_photo_files_role CHECK ((role = ANY (ARRAY['motion'::text, 'edited'::text, 'recipe'::text, 'raw'::text, 'sidecar'::text, 'subtitle'::text]))),
    CONSTRAINT ck_photo_files_source_state CHECK ((source_state = ANY (ARRAY['present'::text, 'moved'::text, 'missing'::text])))
);

ALTER TABLE ONLY public.photo_files FORCE ROW LEVEL SECURITY;


--
-- Name: photo_focus_grids; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_focus_grids (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    cols smallint NOT NULL,
    rows smallint NOT NULL,
    grid bytea NOT NULL,
    CONSTRAINT ck_photo_focus_grids_grid CHECK ((octet_length(grid) = (cols * rows))),
    CONSTRAINT ck_photo_focus_grids_size CHECK ((((cols >= 1) AND (cols <= 32)) AND ((rows >= 1) AND (rows <= 32))))
);

ALTER TABLE ONLY public.photo_focus_grids FORCE ROW LEVEL SECURITY;


--
-- Name: photo_places; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_places (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    geonames_id integer,
    country_code text,
    admin1 text,
    admin2 text,
    locality text,
    point_gers_id uuid
);

ALTER TABLE ONLY public.photo_places FORCE ROW LEVEL SECURITY;


--
-- Name: photo_provenance; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_provenance (
    provenance_key bigint NOT NULL,
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    kind text NOT NULL,
    import_id uuid,
    combine_job_id uuid,
    dataset_split text,
    source_stem text,
    stratum text,
    hard_negative boolean DEFAULT false NOT NULL,
    label_state text,
    negative_for text[] DEFAULT '{}'::text[] NOT NULL,
    origin_project_slug text,
    origin_image_id uuid,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    origin_t_s real,
    CONSTRAINT ck_photo_provenance_import_kind CHECK (((kind = 'import'::text) = (import_id IS NOT NULL))),
    CONSTRAINT ck_photo_provenance_kind CHECK ((kind = ANY (ARRAY['import'::text, 'combine'::text]))),
    CONSTRAINT ck_photo_provenance_label_state CHECK (((label_state IS NULL) OR (label_state = ANY (ARRAY['labeled'::text, 'negative'::text, 'unlabeled'::text]))))
);

ALTER TABLE ONLY public.photo_provenance FORCE ROW LEVEL SECURITY;


--
-- Name: photo_provenance_provenance_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.photo_provenance ALTER COLUMN provenance_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.photo_provenance_provenance_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: photo_search; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_search (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    doc tsvector NOT NULL
);

ALTER TABLE ONLY public.photo_search FORCE ROW LEVEL SECURITY;


--
-- Name: photo_signals; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_signals (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    sharpness real,
    exposure real,
    colours_read boolean DEFAULT false NOT NULL
);

ALTER TABLE ONLY public.photo_signals FORCE ROW LEVEL SECURITY;


--
-- Name: photo_state; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photo_state (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    taken_local timestamp without time zone,
    taken_utc timestamp without time zone,
    time_source text,
    lat double precision,
    lon double precision,
    location_source text,
    favourite boolean DEFAULT false NOT NULL,
    pick text DEFAULT 'none'::text NOT NULL,
    hidden boolean DEFAULT false NOT NULL,
    archived boolean DEFAULT false NOT NULL,
    trashed_at timestamp with time zone,
    title text,
    caption text,
    stack_pick_group uuid,
    revision bigint NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    utility_by_metadata boolean DEFAULT false NOT NULL,
    locked boolean DEFAULT false NOT NULL,
    locked_at timestamp with time zone,
    media_kind text DEFAULT 'photo'::text NOT NULL,
    "trim" jsonb,
    CONSTRAINT ck_photo_state_locked_hidden CHECK (((NOT locked) OR hidden)),
    CONSTRAINT ck_photo_state_media_kind CHECK ((media_kind = ANY (ARRAY['photo'::text, 'video'::text])))
)
WITH (autovacuum_vacuum_scale_factor='0.02', autovacuum_analyze_scale_factor='0.01');

ALTER TABLE ONLY public.photo_state FORCE ROW LEVEL SECURITY;


--
-- Name: photos; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.photos (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    image_id uuid NOT NULL,
    imohash bytea NOT NULL,
    content_sha256 bytea,
    storage_key text NOT NULL,
    size_bytes bigint NOT NULL,
    width integer NOT NULL,
    height integer NOT NULL,
    frame smallint NOT NULL,
    source_state text DEFAULT 'present'::text NOT NULL,
    decode_route text NOT NULL,
    source text NOT NULL,
    source_identifier text,
    ingest_run_tag text,
    ingest_job_id uuid,
    ingest_request_id text,
    client_metadata jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    checked_at timestamp with time zone,
    added_xid xid8 DEFAULT pg_current_xact_id() NOT NULL,
    media_kind text DEFAULT 'photo'::text NOT NULL,
    source_version text,
    CONSTRAINT ck_photos_content_sha256 CHECK (((content_sha256 IS NULL) OR (length(content_sha256) = 32))),
    CONSTRAINT ck_photos_frame CHECK (((frame >= 1) AND (frame <= 8))),
    CONSTRAINT ck_photos_height CHECK ((height > 0)),
    CONSTRAINT ck_photos_imohash CHECK ((length(imohash) = 16)),
    CONSTRAINT ck_photos_media_kind CHECK ((media_kind = ANY (ARRAY['photo'::text, 'video'::text]))),
    CONSTRAINT ck_photos_size CHECK ((size_bytes >= 0)),
    CONSTRAINT ck_photos_source_state CHECK ((source_state = ANY (ARRAY['present'::text, 'moved'::text, 'missing'::text]))),
    CONSTRAINT ck_photos_width CHECK ((width > 0))
);

ALTER TABLE ONLY public.photos FORCE ROW LEVEL SECURITY;


--
-- Name: photos_photo_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.photos ALTER COLUMN photo_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.photos_photo_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: place_details; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.place_details (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    place_kind text NOT NULL,
    place_key text,
    centre_lat double precision,
    centre_lon double precision,
    radius_m real,
    first_seen date,
    last_seen date,
    visit_days integer DEFAULT 0 NOT NULL,
    active_from date,
    active_to date,
    source text NOT NULL,
    CONSTRAINT ck_place_details_place_kind CHECK ((place_kind = ANY (ARRAY['locality'::text, 'admin1'::text, 'country'::text, 'home'::text, 'work'::text, 'frequent'::text]))),
    CONSTRAINT ck_place_details_source CHECK ((source = ANY (ARRAY['gazetteer'::text, 'inferred'::text, 'setting'::text])))
);

ALTER TABLE ONLY public.place_details FORCE ROW LEVEL SECURITY;


--
-- Name: print_documents; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.print_documents (
    print_key bigint NOT NULL,
    project_id uuid NOT NULL,
    print_id uuid DEFAULT uuidv7() NOT NULL,
    kind text NOT NULL,
    title text NOT NULL,
    source_kind text NOT NULL,
    source_entity_key bigint,
    source_body jsonb NOT NULL,
    profile_id text NOT NULL,
    page_size_id text NOT NULL,
    options jsonb NOT NULL,
    layout jsonb NOT NULL,
    revision integer DEFAULT 0 NOT NULL,
    state text NOT NULL,
    job_id uuid,
    n_photos integer NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_print_documents_kind CHECK ((kind = ANY (ARRAY['book'::text, 'calendar'::text, 'prints'::text, 'collage'::text, 'contact_sheet'::text]))),
    CONSTRAINT ck_print_documents_source_kind CHECK ((source_kind = ANY (ARRAY['memory'::text, 'album'::text, 'range'::text, 'selection'::text]))),
    CONSTRAINT ck_print_documents_state CHECK ((state = ANY (ARRAY['laying_out'::text, 'draft'::text, 'failed'::text])))
);

ALTER TABLE ONLY public.print_documents FORCE ROW LEVEL SECURITY;


--
-- Name: print_documents_print_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.print_documents ALTER COLUMN print_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.print_documents_print_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: print_members; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.print_members (
    print_key bigint NOT NULL,
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL
);

ALTER TABLE ONLY public.print_members FORCE ROW LEVEL SECURITY;


--
-- Name: print_outputs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.print_outputs (
    output_key bigint NOT NULL,
    project_id uuid NOT NULL,
    output_id uuid DEFAULT uuidv7() NOT NULL,
    print_key bigint NOT NULL,
    layout_revision integer NOT NULL,
    media text NOT NULL,
    status text NOT NULL,
    job_id uuid,
    output_key_store text,
    size_bytes bigint,
    page_count integer,
    report jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    file_deleted_at timestamp with time zone,
    CONSTRAINT ck_print_outputs_media CHECK ((media = ANY (ARRAY['pdf'::text, 'zip'::text]))),
    CONSTRAINT ck_print_outputs_status CHECK ((status = ANY (ARRAY['queued'::text, 'running'::text, 'done'::text, 'failed'::text])))
);

ALTER TABLE ONLY public.print_outputs FORCE ROW LEVEL SECURITY;


--
-- Name: print_outputs_output_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.print_outputs ALTER COLUMN output_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.print_outputs_output_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: privacy_policies; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.privacy_policies (
    project_id uuid CONSTRAINT identity_text_policies_project_id_not_null NOT NULL,
    plate_mode text CONSTRAINT identity_text_policies_mode_not_null NOT NULL,
    raw_retention_days integer,
    revision bigint DEFAULT 1 CONSTRAINT identity_text_policies_revision_not_null NOT NULL,
    updated_at timestamp with time zone DEFAULT now() CONSTRAINT identity_text_policies_updated_at_not_null NOT NULL,
    updated_by text CONSTRAINT identity_text_policies_updated_by_not_null NOT NULL,
    updated_by_user_key bigint DEFAULT public.op_scope_user(),
    face_in_app text DEFAULT 'show'::text NOT NULL,
    face_shares text DEFAULT 'show'::text NOT NULL,
    face_exports text DEFAULT 'show'::text NOT NULL,
    plate_in_app text DEFAULT 'show'::text NOT NULL,
    plate_shares text DEFAULT 'show'::text NOT NULL,
    plate_exports text DEFAULT 'show'::text NOT NULL,
    CONSTRAINT ck_privacy_policies_face_exports CHECK ((face_exports = ANY (ARRAY['show'::text, 'blur'::text, 'hide'::text]))),
    CONSTRAINT ck_privacy_policies_face_in_app CHECK ((face_in_app = ANY (ARRAY['show'::text, 'blur'::text, 'hide'::text]))),
    CONSTRAINT ck_privacy_policies_face_shares CHECK ((face_shares = ANY (ARRAY['show'::text, 'blur'::text, 'hide'::text]))),
    CONSTRAINT ck_privacy_policies_plate_exports CHECK ((plate_exports = ANY (ARRAY['show'::text, 'blur'::text, 'hide'::text]))),
    CONSTRAINT ck_privacy_policies_plate_in_app CHECK ((plate_in_app = ANY (ARRAY['show'::text, 'blur'::text, 'hide'::text]))),
    CONSTRAINT ck_privacy_policies_plate_mode CHECK ((plate_mode = ANY (ARRAY['off'::text, 'raw'::text]))),
    CONSTRAINT ck_privacy_policies_plate_shares CHECK ((plate_shares = ANY (ARRAY['show'::text, 'blur'::text, 'hide'::text]))),
    CONSTRAINT ck_privacy_policies_raw_retention_days CHECK (((raw_retention_days IS NULL) OR (raw_retention_days >= 1)))
);

ALTER TABLE ONLY public.privacy_policies FORCE ROW LEVEL SECURITY;


--
-- Name: privacy_purges; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.privacy_purges (
    id uuid DEFAULT uuidv7() NOT NULL,
    kind text NOT NULL,
    at timestamp with time zone DEFAULT now() NOT NULL,
    counts jsonb NOT NULL,
    actor text NOT NULL,
    host text NOT NULL,
    CONSTRAINT ck_privacy_purges_counts_only CHECK (((jsonb_typeof(counts) = 'object'::text) AND (NOT jsonb_path_exists(counts, '$.*?(@.type() != "number" && @.type() != "boolean")'::jsonpath)))),
    CONSTRAINT ck_privacy_purges_kind CHECK ((kind = ANY (ARRAY['faces'::text, 'ocr'::text, 'photos'::text, 'person'::text, 'project'::text, 'plate_text'::text])))
);


--
-- Name: probe_predictions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.probe_predictions (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    class_name text,
    class_id_hint integer,
    entropy real,
    confidence real,
    margin real,
    scored_at timestamp with time zone DEFAULT now() NOT NULL
)
WITH (fillfactor='90');

ALTER TABLE ONLY public.probe_predictions FORCE ROW LEVEL SECURITY;


--
-- Name: project_classes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.project_classes (
    project_id uuid NOT NULL,
    class_id integer NOT NULL,
    name text NOT NULL,
    class_group text,
    deprecated boolean DEFAULT false NOT NULL,
    merged_into integer,
    hotkey_letter text,
    notes text DEFAULT ''::text NOT NULL,
    added_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    name_key text NOT NULL,
    CONSTRAINT ck_project_classes_class_id CHECK ((class_id >= 0)),
    CONSTRAINT ck_project_classes_hotkey_letter CHECK ((hotkey_letter ~ '^[a-z0-9]$'::text)),
    CONSTRAINT ck_project_classes_merged_into_deprecated CHECK (((merged_into IS NULL) OR deprecated)),
    CONSTRAINT ck_project_classes_merged_into_other CHECK (((merged_into IS NULL) OR (merged_into <> class_id))),
    CONSTRAINT ck_project_classes_name CHECK ((((length(name) >= 1) AND (length(name) <= 200)) AND (name = btrim(name)))),
    CONSTRAINT ck_project_classes_name_key CHECK ((name_key ~ '^[a-z0-9_]+$'::text))
);

ALTER TABLE ONLY public.project_classes FORCE ROW LEVEL SECURITY;


--
-- Name: project_data_sizes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.project_data_sizes (
    project_id uuid NOT NULL,
    kind text NOT NULL,
    slot smallint NOT NULL,
    bytes bigint DEFAULT 0 NOT NULL,
    rows bigint DEFAULT 0 NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.project_data_sizes FORCE ROW LEVEL SECURITY;


--
-- Name: project_keymaps; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.project_keymaps (
    project_id uuid NOT NULL,
    overrides jsonb DEFAULT '{}'::jsonb NOT NULL,
    revision bigint DEFAULT '1'::bigint NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_by text NOT NULL
);

ALTER TABLE ONLY public.project_keymaps FORCE ROW LEVEL SECURITY;


--
-- Name: project_members; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.project_members (
    project_id uuid NOT NULL,
    user_key bigint NOT NULL,
    role text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_project_members_role CHECK ((role = 'owner'::text))
);

ALTER TABLE ONLY public.project_members FORCE ROW LEVEL SECURITY;


--
-- Name: project_settings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.project_settings (
    project_id uuid NOT NULL,
    defaults jsonb DEFAULT '{}'::jsonb NOT NULL,
    ingest_policy jsonb,
    vlm_policy jsonb,
    vlm_scope_reps jsonb,
    search jsonb,
    location_policy text DEFAULT 'store'::text NOT NULL,
    revision bigint DEFAULT '1'::bigint NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_by text NOT NULL,
    training_set jsonb,
    library jsonb DEFAULT '{}'::jsonb NOT NULL,
    updated_by_user_key bigint DEFAULT public.op_scope_user(),
    processing jsonb,
    video_processing jsonb,
    CONSTRAINT ck_project_settings_location_policy CHECK ((location_policy = ANY (ARRAY['drop'::text, 'store_coarse'::text, 'store'::text])))
);

ALTER TABLE ONLY public.project_settings FORCE ROW LEVEL SECURITY;


--
-- Name: project_slugs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.project_slugs (
    slug text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    retired_at timestamp with time zone,
    CONSTRAINT ck_project_slugs_slug CHECK (((slug ~ '^[a-z][a-z0-9-]{1,31}$'::text) AND (slug !~ '--'::text) AND (slug !~ '-$'::text)))
);


--
-- Name: project_state; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.project_state (
    project_id uuid NOT NULL,
    key text NOT NULL,
    value jsonb NOT NULL,
    revision bigint DEFAULT '1'::bigint NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_project_state_key CHECK ((key = ANY (ARRAY['cluster_refresh'::text, 'region_drain'::text, 'region_dependency_health'::text, 'vlm_external_ack'::text, 'open_vocab_gate'::text, 'region_text_vote_marker'::text, 'video_reopen_cursor'::text])))
);

ALTER TABLE ONLY public.project_state FORCE ROW LEVEL SECURITY;


--
-- Name: projection_states; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.projection_states (
    project_id uuid NOT NULL,
    projection_version integer NOT NULL,
    scope text NOT NULL,
    cluster_uid uuid,
    n_points integer NOT NULL,
    n_components integer NOT NULL,
    metric text NOT NULL,
    fitted_at timestamp with time zone NOT NULL,
    reducer_storage_key text,
    job_id uuid
);

ALTER TABLE ONLY public.projection_states FORCE ROW LEVEL SECURITY;


--
-- Name: projects; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.projects (
    id uuid DEFAULT uuidv7() NOT NULL,
    lock_key integer NOT NULL,
    slug text NOT NULL,
    display_name text NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    status text NOT NULL,
    pre_delete_status text,
    revision bigint DEFAULT '1'::bigint NOT NULL,
    config_epoch bigint DEFAULT '0'::bigint NOT NULL,
    paused_at timestamp with time zone,
    paused_by text,
    origin jsonb,
    storage_prefix text NOT NULL,
    model_prefix text NOT NULL,
    mlflow_experiment text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    created_by text NOT NULL,
    kind text DEFAULT 'workspace'::text NOT NULL,
    reserved boolean DEFAULT false NOT NULL,
    created_by_user_key bigint DEFAULT public.op_scope_user(),
    CONSTRAINT ck_projects_deleting_has_prior_status CHECK (((status = 'deleting'::text) = (pre_delete_status IS NOT NULL))),
    CONSTRAINT ck_projects_kind CHECK ((kind = ANY (ARRAY['workspace'::text, 'library'::text]))),
    CONSTRAINT ck_projects_pre_delete_status CHECK ((pre_delete_status = ANY (ARRAY['active'::text, 'archived'::text, 'failed'::text]))),
    CONSTRAINT ck_projects_slug_reserved CHECK ((NOT (slug = ANY (ARRAY['combine'::text, 'new'::text, 'all'::text, 'none'::text, 'projects'::text, 'global'::text, 'settings'::text, 'vlm'::text, 'health'::text])))),
    CONSTRAINT ck_projects_status CHECK ((status = ANY (ARRAY['building'::text, 'active'::text, 'archived'::text, 'deleting'::text, 'failed'::text])))
);


--
-- Name: projects_lock_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.projects ALTER COLUMN lock_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.projects_lock_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: promotions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.promotions (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    model_id uuid NOT NULL,
    triton_model_name text NOT NULL,
    triton_version integer NOT NULL,
    class_remap jsonb,
    job_id uuid,
    promoted_at timestamp with time zone DEFAULT now() NOT NULL,
    promoted_by text NOT NULL,
    superseded_at timestamp with time zone
);

ALTER TABLE ONLY public.promotions FORCE ROW LEVEL SECURITY;


--
-- Name: queue_controls; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.queue_controls (
    queue text NOT NULL,
    paused_at timestamp with time zone,
    paused_by text,
    CONSTRAINT ck_queue_controls_queue CHECK ((queue = ANY (ARRAY['jobs'::text, 'interactive'::text, 'periodic'::text, 'arbiter'::text, 'open_vocab'::text, 'autolabel'::text, 'assist_loop'::text, 'gpu_train'::text, 'gpu_export'::text, 'gpu_eval'::text, 'cluster'::text, 'library'::text, 'media_remux'::text, 'media_transcode'::text, 'media_render'::text, 'gpu_probe'::text, 'backup'::text, 'media_analyse'::text, 'library_scan'::text, 'phone_ingest'::text])))
);


--
-- Name: raw_label_clusters; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.raw_label_clusters (
    project_id uuid NOT NULL,
    raw_label text NOT NULL,
    analyser_id integer NOT NULL,
    label_cluster_id integer NOT NULL,
    cluster_name text NOT NULL,
    distance real
);

ALTER TABLE ONLY public.raw_label_clusters FORCE ROW LEVEL SECURITY;


--
-- Name: region_boxes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.region_boxes (
    box_key bigint NOT NULL,
    project_id uuid NOT NULL,
    item_key bigint NOT NULL,
    box_id text NOT NULL,
    analyser_id integer NOT NULL,
    region_seq integer NOT NULL,
    bbox real[] NOT NULL,
    state text NOT NULL,
    score real,
    detector text,
    detector_version text,
    source text,
    confidence text,
    rejection_reason text,
    detected_at timestamp with time zone DEFAULT now() NOT NULL,
    import_id uuid,
    sharpness real,
    exposure_dark real,
    exposure_bright real,
    CONSTRAINT ck_region_boxes_bbox CHECK ((cardinality(bbox) = 4)),
    CONSTRAINT ck_region_boxes_state CHECK ((state = ANY (ARRAY['proposed'::text, 'accepted'::text, 'rejected'::text, 'false_positive'::text])))
);

ALTER TABLE ONLY public.region_boxes FORCE ROW LEVEL SECURITY;


--
-- Name: region_boxes_box_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.region_boxes ALTER COLUMN box_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.region_boxes_box_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: region_text_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.region_text_runs (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    job_id uuid,
    trigger text NOT NULL,
    reader text NOT NULL,
    reader_version text NOT NULL,
    profile_config_id uuid,
    profile_revision integer,
    params jsonb DEFAULT '{}'::jsonb NOT NULL,
    counts jsonb DEFAULT '{}'::jsonb NOT NULL,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    created_by text NOT NULL,
    CONSTRAINT ck_region_text_runs_profile_pair CHECK (((profile_config_id IS NULL) = (profile_revision IS NULL))),
    CONSTRAINT ck_region_text_runs_trigger CHECK ((trigger = ANY (ARRAY['region_pass'::text, 'reread'::text, 'vote'::text, 'library_pass'::text])))
);

ALTER TABLE ONLY public.region_text_runs FORCE ROW LEVEL SECURITY;


--
-- Name: render_members; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.render_members (
    render_key bigint NOT NULL,
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL
);

ALTER TABLE ONLY public.render_members FORCE ROW LEVEL SECURITY;


--
-- Name: renders; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.renders (
    render_key bigint NOT NULL,
    project_id uuid NOT NULL,
    render_id uuid DEFAULT uuidv7() NOT NULL,
    memory_entity_key bigint NOT NULL,
    timeline jsonb NOT NULL,
    preset text NOT NULL,
    music_track_key bigint,
    n_photos integer NOT NULL,
    status text NOT NULL,
    job_id uuid,
    output_key text,
    duration_s real,
    size_bytes bigint,
    stale_at timestamp with time zone,
    file_deleted_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_renders_preset CHECK ((preset = ANY (ARRAY['landscape_1080p'::text, 'portrait_1080p'::text, 'square_1080p'::text]))),
    CONSTRAINT ck_renders_status CHECK ((status = ANY (ARRAY['queued'::text, 'running'::text, 'done'::text, 'failed'::text, 'stale'::text])))
);

ALTER TABLE ONLY public.renders FORCE ROW LEVEL SECURITY;


--
-- Name: renders_render_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.renders ALTER COLUMN render_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.renders_render_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: serving_reports; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.serving_reports (
    server text NOT NULL,
    model text NOT NULL,
    version integer NOT NULL,
    state text NOT NULL,
    instances integer,
    device_mib integer,
    seen_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_serving_reports_state CHECK ((state = ANY (ARRAY['ready'::text, 'unavailable'::text, 'loading'::text, 'unloading'::text])))
);


--
-- Name: share_activity; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.share_activity (
    activity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    activity_id uuid DEFAULT uuidv7() NOT NULL,
    share_key bigint NOT NULL,
    photo_key bigint,
    kind text NOT NULL,
    author_user_key bigint,
    body text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_share_activity_body CHECK ((((kind = 'comment'::text) AND (body IS NOT NULL) AND ((char_length(body) >= 1) AND (char_length(body) <= 2000))) OR ((kind = 'like'::text) AND (body IS NULL)))),
    CONSTRAINT ck_share_activity_kind CHECK ((kind = ANY (ARRAY['comment'::text, 'like'::text])))
);

ALTER TABLE ONLY public.share_activity FORCE ROW LEVEL SECURITY;


--
-- Name: share_activity_activity_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.share_activity ALTER COLUMN activity_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.share_activity_activity_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: share_contributions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.share_contributions (
    share_key bigint NOT NULL,
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    contributor_user_key bigint,
    link_key bigint,
    guest_name text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_share_contributions_guest_name_len CHECK (((guest_name IS NULL) OR (char_length(guest_name) <= 40)))
);

ALTER TABLE ONLY public.share_contributions FORCE ROW LEVEL SECURITY;


--
-- Name: share_grant_exits; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.share_grant_exits (
    share_key bigint NOT NULL,
    user_key bigint NOT NULL,
    project_id uuid NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.share_grant_exits FORCE ROW LEVEL SECURITY;


--
-- Name: share_grants; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.share_grants (
    grant_key bigint NOT NULL,
    project_id uuid NOT NULL,
    grant_id uuid DEFAULT uuidv7() NOT NULL,
    share_key bigint NOT NULL,
    grantee_user_key bigint,
    grantee_group_key bigint,
    role text NOT NULL,
    created_by_user_key bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_share_grants_one_grantee CHECK (((grantee_user_key IS NULL) <> (grantee_group_key IS NULL))),
    CONSTRAINT ck_share_grants_role CHECK ((role = ANY (ARRAY['viewer'::text, 'contributor'::text, 'editor'::text])))
);

ALTER TABLE ONLY public.share_grants FORCE ROW LEVEL SECURITY;


--
-- Name: share_grants_grant_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.share_grants ALTER COLUMN grant_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.share_grants_grant_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: share_link_photos; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.share_link_photos (
    link_key bigint NOT NULL,
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    "position" integer NOT NULL,
    CONSTRAINT ck_share_link_photos_position CHECK (("position" >= 0))
);

ALTER TABLE ONLY public.share_link_photos FORCE ROW LEVEL SECURITY;


--
-- Name: share_link_sessions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.share_link_sessions (
    session_key bigint NOT NULL,
    project_id uuid NOT NULL,
    link_key bigint NOT NULL,
    token_hash bytea NOT NULL,
    state text NOT NULL,
    guest_name text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    CONSTRAINT ck_share_link_sessions_guest_name_len CHECK (((guest_name IS NULL) OR (char_length(guest_name) <= 40))),
    CONSTRAINT ck_share_link_sessions_state CHECK ((state = ANY (ARRAY['gate'::text, 'open'::text]))),
    CONSTRAINT ck_share_link_sessions_token_hash_len CHECK ((octet_length(token_hash) = 32))
);

ALTER TABLE ONLY public.share_link_sessions FORCE ROW LEVEL SECURITY;


--
-- Name: share_link_sessions_session_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.share_link_sessions ALTER COLUMN session_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.share_link_sessions_session_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: share_links; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.share_links (
    link_key bigint NOT NULL,
    project_id uuid NOT NULL,
    link_id uuid DEFAULT uuidv7() NOT NULL,
    share_key bigint,
    target text NOT NULL,
    key_hash bytea,
    slug text,
    title text,
    password_hash text,
    password_changed_at timestamp with time zone,
    expires_at timestamp with time zone NOT NULL,
    details text NOT NULL,
    allow_download boolean NOT NULL,
    allow_upload boolean DEFAULT false NOT NULL,
    upload_max_files integer DEFAULT 0 NOT NULL,
    upload_max_bytes bigint DEFAULT 0 NOT NULL,
    uploaded_files integer DEFAULT 0 NOT NULL,
    uploaded_bytes bigint DEFAULT 0 NOT NULL,
    revoked_at timestamp with time zone,
    created_by_user_key bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    last_opened_at timestamp with time zone,
    include_plate_text boolean DEFAULT false NOT NULL,
    CONSTRAINT ck_share_links_album_has_share CHECK (((target = 'album'::text) = (share_key IS NOT NULL))),
    CONSTRAINT ck_share_links_details CHECK ((details = ANY (ARRAY['keep'::text, 'coarse'::text, 'drop'::text, 'strip'::text]))),
    CONSTRAINT ck_share_links_key_hash_len CHECK (((key_hash IS NULL) OR (octet_length(key_hash) = 32))),
    CONSTRAINT ck_share_links_key_or_slug CHECK (((key_hash IS NULL) <> (slug IS NULL))),
    CONSTRAINT ck_share_links_slug_has_password CHECK (((slug IS NULL) OR (password_hash IS NOT NULL))),
    CONSTRAINT ck_share_links_slug_pattern CHECK (((slug IS NULL) OR (slug ~ '^[a-z0-9][a-z0-9-]{6,62}[a-z0-9]$'::text))),
    CONSTRAINT ck_share_links_target CHECK ((target = ANY (ARRAY['album'::text, 'photos'::text]))),
    CONSTRAINT ck_share_links_title_len CHECK (((title IS NULL) OR (char_length(title) <= 200))),
    CONSTRAINT ck_share_links_upload_album_only CHECK (((NOT allow_upload) OR (target = 'album'::text))),
    CONSTRAINT ck_share_links_upload_limits CHECK ((((upload_max_files >= 0) AND (upload_max_files <= 2000)) AND ((upload_max_bytes >= 0) AND (upload_max_bytes <= '21474836480'::bigint)) AND (uploaded_files >= 0) AND (uploaded_bytes >= 0)))
);

ALTER TABLE ONLY public.share_links FORCE ROW LEVEL SECURITY;


--
-- Name: share_links_link_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.share_links ALTER COLUMN link_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.share_links_link_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: smart_album_overrides; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.smart_album_overrides (
    smart_album_key bigint NOT NULL,
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    decision text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_smart_album_overrides_decision CHECK ((decision = ANY (ARRAY['added'::text, 'removed'::text, 'pinned'::text])))
);

ALTER TABLE ONLY public.smart_album_overrides FORCE ROW LEVEL SECURITY;


--
-- Name: smart_albums; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.smart_albums (
    smart_album_key bigint NOT NULL,
    project_id uuid NOT NULL,
    smart_album_id uuid DEFAULT uuidv7() NOT NULL,
    title text NOT NULL,
    kind text NOT NULL,
    rule jsonb NOT NULL,
    rule_version integer NOT NULL,
    pinned boolean DEFAULT false NOT NULL,
    revision bigint NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    state text DEFAULT 'saved'::text NOT NULL,
    mode text DEFAULT 'sync'::text NOT NULL,
    calendar_event_key bigint,
    CONSTRAINT ck_smart_albums_kind CHECK ((kind = ANY (ARRAY['smart_album'::text, 'saved_search'::text, 'calendar_album'::text]))),
    CONSTRAINT ck_smart_albums_mode CHECK ((mode = ANY (ARRAY['sync'::text, 'add_only'::text]))),
    CONSTRAINT ck_smart_albums_state CHECK ((state = ANY (ARRAY['suggested'::text, 'saved'::text, 'dismissed'::text])))
);

ALTER TABLE ONLY public.smart_albums FORCE ROW LEVEL SECURITY;


--
-- Name: smart_albums_smart_album_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.smart_albums ALTER COLUMN smart_album_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.smart_albums_smart_album_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: still_box_texts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.still_box_texts (
    still_box_key bigint NOT NULL,
    reader text NOT NULL,
    project_id uuid NOT NULL,
    analyser_id integer NOT NULL,
    text text,
    text_raw text,
    confidence real,
    conf_char_min real,
    tier text,
    read_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_still_box_texts_reader CHECK ((reader = ANY (ARRAY['ocr'::text, 'line_reader'::text]))),
    CONSTRAINT ck_still_box_texts_tier CHECK (((tier IS NULL) OR (tier = ANY (ARRAY['confident'::text, 'partial'::text, 'none'::text]))))
);

ALTER TABLE ONLY public.still_box_texts FORCE ROW LEVEL SECURITY;


--
-- Name: storage_tree_links; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.storage_tree_links (
    photo_key bigint NOT NULL,
    project_id uuid NOT NULL,
    link_path text NOT NULL,
    template_rev integer NOT NULL,
    written_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.storage_tree_links FORCE ROW LEVEL SECURITY;


--
-- Name: stream_worker_claims; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.stream_worker_claims (
    worker_kind text NOT NULL,
    project_id uuid NOT NULL,
    worker_id text NOT NULL,
    fencing_token bigint DEFAULT '1'::bigint NOT NULL,
    lease_expires_at timestamp with time zone NOT NULL,
    CONSTRAINT ck_stream_worker_claims_worker_kind CHECK ((worker_kind = ANY (ARRAY['detection'::text, 'vlm'::text])))
);

ALTER TABLE ONLY public.stream_worker_claims FORCE ROW LEVEL SECURITY;


--
-- Name: sum_box; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_box (
    project_id uuid NOT NULL,
    detector text NOT NULL,
    state text NOT NULL,
    n bigint NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_box FORCE ROW LEVEL SECURITY;


--
-- Name: sum_box_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_box_now WITH (security_invoker='true') AS
 SELECT sum_box.project_id,
    sum_box.detector,
    sum_box.state,
    sum_box.n
   FROM public.sum_box
UNION ALL
 SELECT sum_deltas.project_id,
    sum_deltas.detector,
    sum_deltas.state,
    sum_deltas.n
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 4);


--
-- Name: sum_cluster; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_cluster (
    partition_id uuid NOT NULL,
    project_id uuid NOT NULL,
    cluster_uid uuid NOT NULL,
    detector_class_name text NOT NULL,
    n_all integer NOT NULL,
    n_live integer NOT NULL,
    labelled_live integer NOT NULL,
    validated_live integer NOT NULL,
    max_updated_live timestamp with time zone,
    conf_sum_live double precision NOT NULL,
    conf_n_live integer NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_cluster FORCE ROW LEVEL SECURITY;


--
-- Name: sum_cluster_card; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_cluster_card (
    partition_id uuid NOT NULL,
    project_id uuid NOT NULL,
    cluster_uid uuid NOT NULL,
    n_all integer NOT NULL,
    n_live integer NOT NULL,
    labelled_live integer NOT NULL,
    validated_live integer NOT NULL,
    max_updated_live timestamp with time zone,
    conf_sum_live double precision NOT NULL,
    conf_n_live integer NOT NULL,
    needs_review integer NOT NULL,
    review_n integer[] NOT NULL,
    top_class_ids integer[] NOT NULL,
    top_class_n integer[] NOT NULL,
    top_det text NOT NULL,
    dup_groups integer NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_cluster_card FORCE ROW LEVEL SECURITY;


--
-- Name: sum_cluster_class; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_cluster_class (
    partition_id uuid NOT NULL,
    project_id uuid NOT NULL,
    cluster_uid uuid NOT NULL,
    detector_class_name text NOT NULL,
    class_id integer NOT NULL,
    n integer NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_cluster_class FORCE ROW LEVEL SECURITY;


--
-- Name: sum_cluster_class_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_cluster_class_now WITH (security_invoker='true') AS
 SELECT sum_cluster_class.partition_id,
    sum_cluster_class.project_id,
    sum_cluster_class.cluster_uid,
    sum_cluster_class.detector_class_name,
    sum_cluster_class.class_id,
    sum_cluster_class.n
   FROM public.sum_cluster_class
UNION ALL
 SELECT sum_deltas.partition_id,
    sum_deltas.project_id,
    sum_deltas.cluster_uid,
    sum_deltas.detector_class_name,
    sum_deltas.class_id,
    sum_deltas.n
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 8);


--
-- Name: sum_cluster_dup; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_cluster_dup (
    partition_id uuid NOT NULL,
    project_id uuid NOT NULL,
    cluster_uid uuid NOT NULL,
    detector_class_name text NOT NULL,
    run_id uuid NOT NULL,
    group_id uuid NOT NULL,
    n integer NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_cluster_dup FORCE ROW LEVEL SECURITY;


--
-- Name: sum_cluster_dup_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_cluster_dup_now WITH (security_invoker='true') AS
 SELECT sum_cluster_dup.partition_id,
    sum_cluster_dup.project_id,
    sum_cluster_dup.cluster_uid,
    sum_cluster_dup.detector_class_name,
    sum_cluster_dup.run_id,
    sum_cluster_dup.group_id,
    sum_cluster_dup.n
   FROM public.sum_cluster_dup
UNION ALL
 SELECT sum_deltas.partition_id,
    sum_deltas.project_id,
    sum_deltas.cluster_uid,
    sum_deltas.detector_class_name,
    sum_deltas.run_id,
    sum_deltas.group_id,
    sum_deltas.n
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 10);


--
-- Name: sum_cluster_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_cluster_now WITH (security_invoker='true') AS
 SELECT sum_cluster.partition_id,
    sum_cluster.project_id,
    sum_cluster.cluster_uid,
    sum_cluster.detector_class_name,
    sum_cluster.n_all,
    sum_cluster.n_live,
    sum_cluster.labelled_live,
    sum_cluster.validated_live,
    sum_cluster.max_updated_live,
    sum_cluster.conf_sum_live,
    sum_cluster.conf_n_live
   FROM public.sum_cluster
UNION ALL
 SELECT sum_deltas.partition_id,
    sum_deltas.project_id,
    sum_deltas.cluster_uid,
    sum_deltas.detector_class_name,
    sum_deltas.m[1] AS n_all,
    sum_deltas.n AS n_live,
    sum_deltas.m[2] AS labelled_live,
    sum_deltas.m[3] AS validated_live,
    sum_deltas.max_updated AS max_updated_live,
    sum_deltas.conf_sum AS conf_sum_live,
    sum_deltas.m[4] AS conf_n_live
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 7);


--
-- Name: sum_cluster_review; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_cluster_review (
    partition_id uuid NOT NULL,
    project_id uuid NOT NULL,
    cluster_uid uuid NOT NULL,
    detector_class_name text NOT NULL,
    tab text NOT NULL,
    n integer NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_cluster_review FORCE ROW LEVEL SECURITY;


--
-- Name: sum_cluster_review_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_cluster_review_now WITH (security_invoker='true') AS
 SELECT sum_cluster_review.partition_id,
    sum_cluster_review.project_id,
    sum_cluster_review.cluster_uid,
    sum_cluster_review.detector_class_name,
    sum_cluster_review.tab,
    sum_cluster_review.n
   FROM public.sum_cluster_review
UNION ALL
 SELECT sum_deltas.partition_id,
    sum_deltas.project_id,
    sum_deltas.cluster_uid,
    sum_deltas.detector_class_name,
    sum_deltas.tab,
    sum_deltas.n
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 9);


--
-- Name: sum_deltas_delta_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.sum_deltas ALTER COLUMN delta_id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.sum_deltas_delta_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: sum_items; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_items (
    project_id uuid NOT NULL,
    source text NOT NULL,
    class_id integer NOT NULL,
    class_source text NOT NULL,
    label_source text NOT NULL,
    class_validated boolean NOT NULL,
    excluded boolean NOT NULL,
    holdout boolean NOT NULL,
    n bigint NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_items FORCE ROW LEVEL SECURITY;


--
-- Name: sum_items_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_items_now WITH (security_invoker='true') AS
 SELECT sum_items.project_id,
    sum_items.source,
    sum_items.class_id,
    sum_items.class_source,
    sum_items.label_source,
    sum_items.class_validated,
    sum_items.excluded,
    sum_items.holdout,
    sum_items.n
   FROM public.sum_items
UNION ALL
 SELECT sum_deltas.project_id,
    sum_deltas.source,
    sum_deltas.class_id,
    sum_deltas.class_source,
    sum_deltas.label_source,
    sum_deltas.class_validated,
    sum_deltas.excluded,
    sum_deltas.holdout,
    sum_deltas.n
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 1);


--
-- Name: sum_photos; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_photos (
    project_id uuid NOT NULL,
    source text NOT NULL,
    located boolean NOT NULL,
    n bigint NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_photos FORCE ROW LEVEL SECURITY;


--
-- Name: sum_photos_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_photos_now WITH (security_invoker='true') AS
 SELECT sum_photos.project_id,
    sum_photos.source,
    sum_photos.located,
    sum_photos.n
   FROM public.sum_photos
UNION ALL
 SELECT sum_deltas.project_id,
    sum_deltas.source,
    sum_deltas.located,
    sum_deltas.n
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 5);


--
-- Name: sum_region; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_region (
    project_id uuid NOT NULL,
    class_id integer NOT NULL,
    region_status text NOT NULL,
    region_validated boolean NOT NULL,
    region_verifier text NOT NULL,
    n bigint NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_region FORCE ROW LEVEL SECURITY;


--
-- Name: sum_region_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_region_now WITH (security_invoker='true') AS
 SELECT sum_region.project_id,
    sum_region.class_id,
    sum_region.region_status,
    sum_region.region_validated,
    sum_region.region_verifier,
    sum_region.n
   FROM public.sum_region
UNION ALL
 SELECT sum_deltas.project_id,
    sum_deltas.class_id,
    sum_deltas.region_status,
    sum_deltas.region_validated,
    sum_deltas.region_verifier,
    sum_deltas.n
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 3);


--
-- Name: sum_review; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_review (
    project_id uuid NOT NULL,
    tab text NOT NULL,
    class_id integer NOT NULL,
    holdout boolean NOT NULL,
    n bigint NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_review FORCE ROW LEVEL SECURITY;


--
-- Name: sum_review_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_review_now WITH (security_invoker='true') AS
 SELECT sum_review.project_id,
    sum_review.tab,
    sum_review.class_id,
    sum_review.holdout,
    sum_review.n
   FROM public.sum_review
UNION ALL
 SELECT sum_deltas.project_id,
    sum_deltas.tab,
    sum_deltas.class_id,
    sum_deltas.holdout,
    sum_deltas.n
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 2);


--
-- Name: sum_timeline; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sum_timeline (
    project_id uuid NOT NULL,
    bucket date NOT NULL,
    vis smallint NOT NULL,
    n bigint NOT NULL
)
WITH (fillfactor='50', autovacuum_vacuum_scale_factor='0', autovacuum_vacuum_threshold='2000');

ALTER TABLE ONLY public.sum_timeline FORCE ROW LEVEL SECURITY;


--
-- Name: sum_timeline_now; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.sum_timeline_now WITH (security_invoker='true') AS
 SELECT sum_timeline.project_id,
    sum_timeline.bucket,
    sum_timeline.vis,
    sum_timeline.n
   FROM public.sum_timeline
UNION ALL
 SELECT sum_deltas.project_id,
    sum_deltas.bucket,
    sum_deltas.vis,
    sum_deltas.n
   FROM public.sum_deltas
  WHERE (sum_deltas.kind = 11);


--
-- Name: text_lines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.text_lines (
    line_key bigint NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    item_key bigint,
    analyser_id integer NOT NULL,
    seq smallint NOT NULL,
    text text NOT NULL,
    text_raw text,
    box_norm real[] NOT NULL,
    polygon real[],
    det_score real,
    rec_score real,
    rel_height real,
    language text,
    video_frame_key bigint
);

ALTER TABLE ONLY public.text_lines FORCE ROW LEVEL SECURITY;


--
-- Name: text_lines_line_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.text_lines ALTER COLUMN line_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.text_lines_line_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: training_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.training_runs (
    id uuid DEFAULT uuidv7() NOT NULL,
    project_id uuid NOT NULL,
    job_id uuid NOT NULL,
    dataset_export_id uuid,
    spec jsonb NOT NULL,
    class_names text[] NOT NULL,
    family text NOT NULL,
    base_model text NOT NULL,
    artifact_prefix text NOT NULL,
    manifest jsonb,
    mlflow_run_id text,
    gpu_uuids text[] DEFAULT '{}'::text[] NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone
);

ALTER TABLE ONLY public.training_runs FORCE ROW LEVEL SECURITY;


--
-- Name: upgrade_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.upgrade_runs (
    id uuid DEFAULT uuidv7() NOT NULL,
    from_version text NOT NULL,
    to_version text NOT NULL,
    step text NOT NULL,
    status text NOT NULL,
    source_fingerprint text NOT NULL,
    report jsonb,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    CONSTRAINT ck_upgrade_runs_status CHECK ((status = ANY (ARRAY['running'::text, 'completed'::text, 'failed'::text]))),
    CONSTRAINT ck_upgrade_runs_step CHECK ((step = ANY (ARRAY['export_bundle'::text, 'load'::text, 'verify'::text, 'delete_sources'::text])))
);


--
-- Name: user_group_members; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.user_group_members (
    group_key bigint NOT NULL,
    user_key bigint NOT NULL
);

ALTER TABLE ONLY public.user_group_members FORCE ROW LEVEL SECURITY;


--
-- Name: user_groups; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.user_groups (
    group_key bigint NOT NULL,
    group_id uuid DEFAULT uuidv7() NOT NULL,
    owner_user_key bigint NOT NULL,
    name text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_user_groups_name_len CHECK (((char_length(name) >= 1) AND (char_length(name) <= 80)))
);

ALTER TABLE ONLY public.user_groups FORCE ROW LEVEL SECURITY;


--
-- Name: user_groups_group_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.user_groups ALTER COLUMN group_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.user_groups_group_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: user_sessions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.user_sessions (
    session_key bigint NOT NULL,
    id uuid DEFAULT uuidv7() NOT NULL,
    user_key bigint NOT NULL,
    token_sha256 bytea NOT NULL,
    auth_method text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    last_seen_at timestamp with time zone DEFAULT now() NOT NULL,
    idle_expires_at timestamp with time zone NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    reauth_at timestamp with time zone,
    elevated_at timestamp with time zone,
    elevated_until timestamp with time zone,
    revoked_at timestamp with time zone,
    revoked_reason text,
    ip inet,
    user_agent text DEFAULT ''::text NOT NULL,
    oidc_issuer text,
    CONSTRAINT ck_user_sessions_auth_method CHECK ((auth_method = ANY (ARRAY['password'::text, 'passkey'::text, 'oidc'::text, 'setup'::text]))),
    CONSTRAINT ck_user_sessions_revoked_reason CHECK ((revoked_reason = ANY (ARRAY['sign_out'::text, 'revoked'::text, 'password_changed'::text, 'user_disabled'::text, 'user_deleted'::text, 'restore'::text, 'expired'::text]))),
    CONSTRAINT ck_user_sessions_token_len CHECK ((length(token_sha256) = 32)),
    CONSTRAINT ck_user_sessions_user_agent_len CHECK ((octet_length(user_agent) <= 512))
);

ALTER TABLE ONLY public.user_sessions FORCE ROW LEVEL SECURITY;


--
-- Name: user_sessions_session_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.user_sessions ALTER COLUMN session_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.user_sessions_session_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: user_source_roots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.user_source_roots (
    user_key bigint NOT NULL,
    root_name text NOT NULL,
    granted_by_user_key bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_user_source_roots_root_name CHECK ((root_name ~ '^[a-z0-9_-]{1,64}$'::text))
);

ALTER TABLE ONLY public.user_source_roots FORCE ROW LEVEL SECURITY;


--
-- Name: users; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.users (
    user_key bigint NOT NULL,
    id uuid DEFAULT uuidv7() NOT NULL,
    email text,
    display_name text DEFAULT ''::text NOT NULL,
    role text NOT NULL,
    is_owner boolean DEFAULT false NOT NULL,
    state text NOT NULL,
    password_hash text,
    password_changed_at timestamp with time zone,
    pin_hash text,
    oidc_issuer text,
    oidc_subject text,
    quota_bytes bigint,
    require_passkey boolean DEFAULT false NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    last_sign_in_at timestamp with time zone,
    disabled_at timestamp with time zone,
    delete_after timestamp with time zone,
    deleted_at timestamp with time zone,
    created_by_user_key bigint,
    ui_preferences jsonb DEFAULT '{}'::jsonb NOT NULL,
    CONSTRAINT ck_users_deleted_clean CHECK (((state <> 'deleted'::text) OR ((email IS NULL) AND (password_hash IS NULL) AND (pin_hash IS NULL) AND (oidc_subject IS NULL)))),
    CONSTRAINT ck_users_oidc_pair CHECK (((oidc_issuer IS NULL) = (oidc_subject IS NULL))),
    CONSTRAINT ck_users_owner_admin CHECK (((NOT is_owner) OR ((role = 'admin'::text) AND (state = ANY (ARRAY['pending'::text, 'active'::text]))))),
    CONSTRAINT ck_users_quota CHECK ((quota_bytes >= 0)),
    CONSTRAINT ck_users_role CHECK ((role = ANY (ARRAY['admin'::text, 'user'::text]))),
    CONSTRAINT ck_users_state CHECK ((state = ANY (ARRAY['pending'::text, 'active'::text, 'disabled'::text, 'deleting'::text, 'deleted'::text]))),
    CONSTRAINT ck_users_ui_preferences CHECK (((jsonb_typeof(ui_preferences) = 'object'::text) AND (pg_column_size(ui_preferences) <= 4096)))
);

ALTER TABLE ONLY public.users FORCE ROW LEVEL SECURITY;


--
-- Name: users_user_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.users ALTER COLUMN user_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.users_user_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: vector_gaps; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.vector_gaps (
    space_id uuid NOT NULL,
    project_id uuid NOT NULL,
    subject_key bigint NOT NULL,
    reason text NOT NULL,
    CONSTRAINT ck_vector_gaps_reason CHECK ((reason = ANY (ARRAY['not_selected'::text, 'failed'::text])))
);

ALTER TABLE ONLY public.vector_gaps FORCE ROW LEVEL SECURITY;


--
-- Name: video_caption_text; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.video_caption_text (
    caption_key bigint NOT NULL,
    project_id uuid NOT NULL,
    seq integer NOT NULL,
    start_s real NOT NULL,
    end_s real NOT NULL,
    text text NOT NULL,
    text_fold tsvector GENERATED ALWAYS AS (to_tsvector('public.op_simple'::regconfig, text)) STORED,
    speaker text
);

ALTER TABLE ONLY public.video_caption_text FORCE ROW LEVEL SECURITY;


--
-- Name: video_captions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.video_captions (
    caption_key bigint NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    source text NOT NULL,
    language text,
    label text NOT NULL,
    vtt_key text NOT NULL,
    cue_count integer NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    external_ref text,
    CONSTRAINT ck_video_captions_source CHECK ((source = ANY (ARRAY['embedded'::text, 'sidecar'::text, 'speech'::text])))
);

ALTER TABLE ONLY public.video_captions FORCE ROW LEVEL SECURITY;


--
-- Name: video_captions_caption_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.video_captions ALTER COLUMN caption_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.video_captions_caption_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: video_face_tracks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.video_face_tracks (
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    track_no integer NOT NULL,
    start_s real NOT NULL,
    end_s real NOT NULL,
    exemplar_face_key bigint NOT NULL,
    n_faces integer NOT NULL
);

ALTER TABLE ONLY public.video_face_tracks FORCE ROW LEVEL SECURITY;


--
-- Name: video_frames; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.video_frames (
    video_frame_key bigint NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    t_s real NOT NULL,
    segment_no integer NOT NULL,
    quality real,
    motion real,
    faces smallint DEFAULT 0 NOT NULL,
    has_text boolean DEFAULT false NOT NULL,
    still_key text,
    still_sha256 text
);

ALTER TABLE ONLY public.video_frames FORCE ROW LEVEL SECURITY;


--
-- Name: video_frames_video_frame_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.video_frames ALTER COLUMN video_frame_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.video_frames_video_frame_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: video_highlights; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.video_highlights (
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    start_s real NOT NULL,
    end_s real NOT NULL,
    score real NOT NULL,
    reasons text[] NOT NULL,
    method text NOT NULL,
    computed_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.video_highlights FORCE ROW LEVEL SECURITY;


--
-- Name: video_object_tracks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.video_object_tracks (
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    track_no integer NOT NULL,
    class_name text NOT NULL,
    start_s real NOT NULL,
    end_s real NOT NULL,
    best_t_s real NOT NULL,
    best_box real[] NOT NULL,
    score real NOT NULL,
    n_frames integer NOT NULL,
    track_key bigint NOT NULL,
    start_utc timestamp with time zone,
    end_utc timestamp with time zone,
    start_lat double precision,
    start_lon double precision,
    end_lat double precision,
    end_lon double precision,
    best_lat double precision,
    best_lon double precision,
    path_m real,
    sample_boxes real[],
    best_still_box_key bigint,
    CONSTRAINT ck_video_object_tracks_best_box CHECK ((cardinality(best_box) = 4)),
    CONSTRAINT ck_video_object_tracks_best_position CHECK (((best_lat IS NULL) = (best_lon IS NULL))),
    CONSTRAINT ck_video_object_tracks_end_position CHECK (((end_lat IS NULL) = (end_lon IS NULL))),
    CONSTRAINT ck_video_object_tracks_path_m CHECK (((path_m IS NULL) OR (path_m >= (0)::double precision))),
    CONSTRAINT ck_video_object_tracks_sample_boxes CHECK (((sample_boxes IS NULL) OR ((cardinality(sample_boxes) % 5) = 0))),
    CONSTRAINT ck_video_object_tracks_start_position CHECK (((start_lat IS NULL) = (start_lon IS NULL)))
);

ALTER TABLE ONLY public.video_object_tracks FORCE ROW LEVEL SECURITY;


--
-- Name: video_object_tracks_track_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.video_object_tracks ALTER COLUMN track_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.video_object_tracks_track_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: video_playables; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.video_playables (
    playable_key bigint NOT NULL,
    project_id uuid NOT NULL,
    mode text NOT NULL,
    state text NOT NULL,
    job_id uuid,
    ready_s real,
    bytes bigint DEFAULT 0 NOT NULL,
    failure text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    last_played_at timestamp with time zone DEFAULT now() NOT NULL,
    photo_key bigint NOT NULL,
    attempts smallint DEFAULT 1 NOT NULL,
    facts_digest text,
    CONSTRAINT ck_video_playables_failure CHECK (((failure IS NULL) OR (failure = ANY (ARRAY['source_unreadable'::text, 'unsupported_input'::text, 'out_of_space'::text, 'timeout'::text, 'encoder_unavailable'::text, 'cancelled'::text, 'job_lost'::text, 'store_unavailable'::text])))),
    CONSTRAINT ck_video_playables_mode CHECK ((mode = ANY (ARRAY['remux'::text, 'transcode'::text, 'preview'::text, 'clip'::text, 'analysis'::text]))),
    CONSTRAINT ck_video_playables_state CHECK ((state = ANY (ARRAY['preparing'::text, 'ready'::text, 'failed'::text])))
);

ALTER TABLE ONLY public.video_playables FORCE ROW LEVEL SECURITY;


--
-- Name: video_playables_playable_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.video_playables ALTER COLUMN playable_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.video_playables_playable_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: video_still_boxes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.video_still_boxes (
    still_box_key bigint NOT NULL,
    project_id uuid NOT NULL,
    photo_key bigint NOT NULL,
    video_frame_key bigint NOT NULL,
    source text NOT NULL,
    ordinal smallint NOT NULL,
    track_no integer,
    class_name text NOT NULL,
    analyser_id integer NOT NULL,
    box real[] NOT NULL,
    score real NOT NULL,
    keypoints real[],
    mask_polygon real[],
    parent_still_box_key bigint,
    text text,
    text_fold text,
    text_tier text,
    text_choice text,
    text_disagreement boolean,
    text_reader text,
    text_conf_char_min real,
    text_key text GENERATED ALWAYS AS (txt.lookalike_key(text_fold)) STORED,
    text_del_keys text[] GENERATED ALWAYS AS (txt.deletion_keys(txt.lookalike_key(text_fold), 2)) STORED,
    CONSTRAINT ck_video_still_boxes_box CHECK ((cardinality(box) = 4)),
    CONSTRAINT ck_video_still_boxes_keypoints CHECK (((keypoints IS NULL) OR ((cardinality(keypoints) % 3) = 0))),
    CONSTRAINT ck_video_still_boxes_mask_polygon CHECK (((mask_polygon IS NULL) OR ((cardinality(mask_polygon) % 2) = 0))),
    CONSTRAINT ck_video_still_boxes_parent CHECK (((source = 'region'::text) = (parent_still_box_key IS NOT NULL))),
    CONSTRAINT ck_video_still_boxes_source CHECK ((source = ANY (ARRAY['object'::text, 'pose'::text, 'open_vocab'::text, 'region'::text]))),
    CONSTRAINT ck_video_still_boxes_text_owner CHECK (((text IS NULL) OR (source = 'region'::text))),
    CONSTRAINT ck_video_still_boxes_text_pair CHECK (((text IS NULL) = (text_fold IS NULL))),
    CONSTRAINT ck_video_still_boxes_text_tier CHECK (((text_tier IS NULL) OR (text_tier = ANY (ARRAY['confident'::text, 'partial'::text, 'none'::text]))))
);

ALTER TABLE ONLY public.video_still_boxes FORCE ROW LEVEL SECURITY;


--
-- Name: video_still_boxes_still_box_key_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.video_still_boxes ALTER COLUMN still_box_key ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.video_still_boxes_still_box_key_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: vlm_endpoint_probes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.vlm_endpoint_probes (
    config_id uuid NOT NULL,
    revision integer NOT NULL,
    probed_at timestamp with time zone DEFAULT now() NOT NULL,
    ok boolean NOT NULL,
    result jsonb NOT NULL
);

ALTER TABLE ONLY public.vlm_endpoint_probes FORCE ROW LEVEL SECURITY;


--
-- Name: vlm_usage_hourly; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.vlm_usage_hourly (
    project_id uuid NOT NULL,
    endpoint_config_id uuid NOT NULL,
    source text NOT NULL,
    hour timestamp with time zone NOT NULL,
    requests bigint DEFAULT '0'::bigint NOT NULL,
    crops bigint DEFAULT '0'::bigint NOT NULL,
    prompt_tokens bigint DEFAULT '0'::bigint NOT NULL,
    completion_tokens bigint DEFAULT '0'::bigint NOT NULL,
    usage_missing bigint DEFAULT '0'::bigint NOT NULL,
    CONSTRAINT ck_vlm_usage_hourly_hour CHECK ((hour = date_trunc('hour'::text, hour))),
    CONSTRAINT ck_vlm_usage_hourly_source CHECK ((source = ANY (ARRAY['assist_loop'::text, 'assist_run'::text, 'autolabel'::text, 'vlm_worker'::text, 'region_verify'::text, 'label_batch'::text, 'open_vocab_gate'::text])))
);

ALTER TABLE ONLY public.vlm_usage_hourly FORCE ROW LEVEL SECURITY;


--
-- Name: worker_capabilities; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.worker_capabilities (
    worker_id text NOT NULL,
    queue text NOT NULL,
    host text NOT NULL,
    capabilities jsonb NOT NULL,
    seen_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: item_box_text; Type: TABLE; Schema: txt; Owner: -
--

CREATE TABLE txt.item_box_text (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    folds text NOT NULL,
    del_keys text[]
);


--
-- Name: item_line_text; Type: TABLE; Schema: txt; Owner: -
--

CREATE TABLE txt.item_line_text (
    item_key bigint NOT NULL,
    project_id uuid NOT NULL,
    words text NOT NULL
);


--
-- Name: alembic_version alembic_version_pkc; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.alembic_version
    ADD CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num);


--
-- Name: album_shares pk_album_shares; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.album_shares
    ADD CONSTRAINT pk_album_shares PRIMARY KEY (share_key);


--
-- Name: analysers pk_analysers; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.analysers
    ADD CONSTRAINT pk_analysers PRIMARY KEY (analyser_id);


--
-- Name: analysis_ledger pk_analysis_ledger; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.analysis_ledger
    ADD CONSTRAINT pk_analysis_ledger PRIMARY KEY (photo_key, kind);


--
-- Name: api_keys pk_api_keys; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.api_keys
    ADD CONSTRAINT pk_api_keys PRIMARY KEY (key_key);


--
-- Name: assist_answers pk_assist_answers; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_answers
    ADD CONSTRAINT pk_assist_answers PRIMARY KEY (item_key);


--
-- Name: assist_loop_budget_ledger pk_assist_loop_budget_ledger; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_budget_ledger
    ADD CONSTRAINT pk_assist_loop_budget_ledger PRIMARY KEY (id);


--
-- Name: assist_loop_budgets pk_assist_loop_budgets; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_budgets
    ADD CONSTRAINT pk_assist_loop_budgets PRIMARY KEY (run_id, pool, unit);


--
-- Name: assist_loop_iterations pk_assist_loop_iterations; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_iterations
    ADD CONSTRAINT pk_assist_loop_iterations PRIMARY KEY (run_id, ordinal);


--
-- Name: assist_loop_nodes pk_assist_loop_nodes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_nodes
    ADD CONSTRAINT pk_assist_loop_nodes PRIMARY KEY (run_id, path);


--
-- Name: assist_loop_proposals pk_assist_loop_proposals; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_proposals
    ADD CONSTRAINT pk_assist_loop_proposals PRIMARY KEY (run_id, item_id, role);


--
-- Name: assist_loop_reviews pk_assist_loop_reviews; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_reviews
    ADD CONSTRAINT pk_assist_loop_reviews PRIMARY KEY (id);


--
-- Name: assist_loop_runs pk_assist_loop_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_runs
    ADD CONSTRAINT pk_assist_loop_runs PRIMARY KEY (id);


--
-- Name: assist_loop_selections pk_assist_loop_selections; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_selections
    ADD CONSTRAINT pk_assist_loop_selections PRIMARY KEY (run_id, item_id, purpose);


--
-- Name: audit_events pk_audit_events; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.audit_events
    ADD CONSTRAINT pk_audit_events PRIMARY KEY (event_key);


--
-- Name: auth_flows pk_auth_flows; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.auth_flows
    ADD CONSTRAINT pk_auth_flows PRIMARY KEY (flow_key);


--
-- Name: automation_cursors pk_automation_cursors; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.automation_cursors
    ADD CONSTRAINT pk_automation_cursors PRIMARY KEY (rule_id);


--
-- Name: automation_runs pk_automation_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.automation_runs
    ADD CONSTRAINT pk_automation_runs PRIMARY KEY (rule_id, action_id, photo_key);


--
-- Name: backup_runs pk_backup_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.backup_runs
    ADD CONSTRAINT pk_backup_runs PRIMARY KEY (run_key);


--
-- Name: backup_targets pk_backup_targets; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.backup_targets
    ADD CONSTRAINT pk_backup_targets PRIMARY KEY (target_key);


--
-- Name: bakeoff_runs pk_bakeoff_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.bakeoff_runs
    ADD CONSTRAINT pk_bakeoff_runs PRIMARY KEY (job_id);


--
-- Name: box_state pk_box_state; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.box_state
    ADD CONSTRAINT pk_box_state PRIMARY KEY (box_row_key);


--
-- Name: box_texts pk_box_texts; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.box_texts
    ADD CONSTRAINT pk_box_texts PRIMARY KEY (box_key, reader);


--
-- Name: calendar_accounts pk_calendar_accounts; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_accounts
    ADD CONSTRAINT pk_calendar_accounts PRIMARY KEY (account_key);


--
-- Name: calendar_events pk_calendar_events; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_events
    ADD CONSTRAINT pk_calendar_events PRIMARY KEY (calendar_event_key);


--
-- Name: calendar_matches pk_calendar_matches; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_matches
    ADD CONSTRAINT pk_calendar_matches PRIMARY KEY (match_key);


--
-- Name: calendar_sources pk_calendar_sources; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_sources
    ADD CONSTRAINT pk_calendar_sources PRIMARY KEY (source_key);


--
-- Name: camera_clocks pk_camera_clocks; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.camera_clocks
    ADD CONSTRAINT pk_camera_clocks PRIMARY KEY (camera_clock_key);


--
-- Name: claim_kinds pk_claim_kinds; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.claim_kinds
    ADD CONSTRAINT pk_claim_kinds PRIMARY KEY (kind);


--
-- Name: claims pk_claims; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.claims
    ADD CONSTRAINT pk_claims PRIMARY KEY (claim_id);


--
-- Name: class_opinions pk_class_opinions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.class_opinions
    ADD CONSTRAINT pk_class_opinions PRIMARY KEY (item_key, source);


--
-- Name: class_registries pk_class_registries; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.class_registries
    ADD CONSTRAINT pk_class_registries PRIMARY KEY (project_id);


--
-- Name: cluster_activation_events pk_cluster_activation_events; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_activation_events
    ADD CONSTRAINT pk_cluster_activation_events PRIMARY KEY (id);


--
-- Name: cluster_activations pk_cluster_activations; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_activations
    ADD CONSTRAINT pk_cluster_activations PRIMARY KEY (id);


--
-- Name: cluster_backend_validations pk_cluster_backend_validations; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_backend_validations
    ADD CONSTRAINT pk_cluster_backend_validations PRIMARY KEY (id);


--
-- Name: cluster_calibrations pk_cluster_calibrations; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_calibrations
    ADD CONSTRAINT pk_cluster_calibrations PRIMARY KEY (id);


--
-- Name: cluster_identities pk_cluster_identities; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_identities
    ADD CONSTRAINT pk_cluster_identities PRIMARY KEY (cluster_uid);


--
-- Name: cluster_memberships pk_cluster_memberships; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_memberships
    ADD CONSTRAINT pk_cluster_memberships PRIMARY KEY (partition_id, subject_key);


--
-- Name: cluster_partitions pk_cluster_partitions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_partitions
    ADD CONSTRAINT pk_cluster_partitions PRIMARY KEY (id);


--
-- Name: combine_runs pk_combine_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.combine_runs
    ADD CONSTRAINT pk_combine_runs PRIMARY KEY (job_id);


--
-- Name: combine_sources pk_combine_sources; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.combine_sources
    ADD CONSTRAINT pk_combine_sources PRIMARY KEY (job_id, "position");


--
-- Name: config_activation_events pk_config_activation_events; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_activation_events
    ADD CONSTRAINT pk_config_activation_events PRIMARY KEY (id);


--
-- Name: config_activations pk_config_activations; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_activations
    ADD CONSTRAINT pk_config_activations PRIMARY KEY (project_id, axis);


--
-- Name: config_documents pk_config_documents; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_documents
    ADD CONSTRAINT pk_config_documents PRIMARY KEY (id);


--
-- Name: config_revisions pk_config_revisions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_revisions
    ADD CONSTRAINT pk_config_revisions PRIMARY KEY (config_id, revision);


--
-- Name: config_runtime_reports pk_config_runtime_reports; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_runtime_reports
    ADD CONSTRAINT pk_config_runtime_reports PRIMARY KEY (project_id, process, host);


--
-- Name: dataset_export_photos pk_dataset_export_photos; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_export_photos
    ADD CONSTRAINT pk_dataset_export_photos PRIMARY KEY (export_id, photo_key);


--
-- Name: dataset_exports pk_dataset_exports; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_exports
    ADD CONSTRAINT pk_dataset_exports PRIMARY KEY (id);


--
-- Name: dataset_import_images pk_dataset_import_images; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_import_images
    ADD CONSTRAINT pk_dataset_import_images PRIMARY KEY (import_id, image_key);


--
-- Name: dataset_imports pk_dataset_imports; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_imports
    ADD CONSTRAINT pk_dataset_imports PRIMARY KEY (id);


--
-- Name: dataset_uploads pk_dataset_uploads; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_uploads
    ADD CONSTRAINT pk_dataset_uploads PRIMARY KEY (id);


--
-- Name: deployment_counters pk_deployment_counters; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.deployment_counters
    ADD CONSTRAINT pk_deployment_counters PRIMARY KEY (name);


--
-- Name: deployment_settings pk_deployment_settings; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.deployment_settings
    ADD CONSTRAINT pk_deployment_settings PRIMARY KEY (key);


--
-- Name: detections pk_detections; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.detections
    ADD CONSTRAINT pk_detections PRIMARY KEY (detection_key);


--
-- Name: embedding_evaluation_runs pk_embedding_evaluation_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_evaluation_runs
    ADD CONSTRAINT pk_embedding_evaluation_runs PRIMARY KEY (id);


--
-- Name: embedding_model_versions pk_embedding_model_versions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_model_versions
    ADD CONSTRAINT pk_embedding_model_versions PRIMARY KEY (id);


--
-- Name: embedding_reindex_runs pk_embedding_reindex_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_reindex_runs
    ADD CONSTRAINT pk_embedding_reindex_runs PRIMARY KEY (id);


--
-- Name: embedding_spaces pk_embedding_spaces; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_spaces
    ADD CONSTRAINT pk_embedding_spaces PRIMARY KEY (id);


--
-- Name: entities pk_entities; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entities
    ADD CONSTRAINT pk_entities PRIMARY KEY (entity_key);


--
-- Name: entity_edges pk_entity_edges; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_edges
    ADD CONSTRAINT pk_entity_edges PRIMARY KEY (entity_key, subject_kind, subject_key, analyser_id);


--
-- Name: entity_relations pk_entity_relations; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_relations
    ADD CONSTRAINT pk_entity_relations PRIMARY KEY (src_key, relation, dst_key);


--
-- Name: entity_state pk_entity_state; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_state
    ADD CONSTRAINT pk_entity_state PRIMARY KEY (entity_key);


--
-- Name: erased_originals pk_erased_originals; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.erased_originals
    ADD CONSTRAINT pk_erased_originals PRIMARY KEY (project_id, content_sha256);


--
-- Name: erasure_jobs pk_erasure_jobs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.erasure_jobs
    ADD CONSTRAINT pk_erasure_jobs PRIMARY KEY (id);


--
-- Name: event_details pk_event_details; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_details
    ADD CONSTRAINT pk_event_details PRIMARY KEY (entity_key);


--
-- Name: event_meanings pk_event_meanings; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_meanings
    ADD CONSTRAINT pk_event_meanings PRIMARY KEY (entity_key, meaning_entity_key);


--
-- Name: events pk_events; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.events
    ADD CONSTRAINT pk_events PRIMARY KEY (id);


--
-- Name: exclusion_audit pk_exclusion_audit; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_audit
    ADD CONSTRAINT pk_exclusion_audit PRIMARY KEY (audit_key);


--
-- Name: exclusion_candidates pk_exclusion_candidates; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_candidates
    ADD CONSTRAINT pk_exclusion_candidates PRIMARY KEY (candidate_key);


--
-- Name: exclusion_rules pk_exclusion_rules; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_rules
    ADD CONSTRAINT pk_exclusion_rules PRIMARY KEY (rule_key);


--
-- Name: face_state pk_face_state; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.face_state
    ADD CONSTRAINT pk_face_state PRIMARY KEY (face_key);


--
-- Name: faces pk_faces; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.faces
    ADD CONSTRAINT pk_faces PRIMARY KEY (face_key);


--
-- Name: featured_log pk_featured_log; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.featured_log
    ADD CONSTRAINT pk_featured_log PRIMARY KEY (project_id, featured_on, photo_key);


--
-- Name: following_alert_sightings pk_following_alert_sightings; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alert_sightings
    ADD CONSTRAINT pk_following_alert_sightings PRIMARY KEY (alert_key, photo_key, track_no);


--
-- Name: following_alerts pk_following_alerts; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alerts
    ADD CONSTRAINT pk_following_alerts PRIMARY KEY (alert_key);


--
-- Name: following_known pk_following_known; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_known
    ADD CONSTRAINT pk_following_known PRIMARY KEY (project_id, text_fold);


--
-- Name: geo_country_shapes pk_geo_country_shapes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.geo_country_shapes
    ADD CONSTRAINT pk_geo_country_shapes PRIMARY KEY (country_geonames_id, part, ring);


--
-- Name: geo_place_aliases pk_geo_place_aliases; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.geo_place_aliases
    ADD CONSTRAINT pk_geo_place_aliases PRIMARY KEY (key_name, country_code, admin1_code);


--
-- Name: geo_places pk_geo_places; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.geo_places
    ADD CONSTRAINT pk_geo_places PRIMARY KEY (geonames_id);


--
-- Name: geo_points pk_geo_points; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.geo_points
    ADD CONSTRAINT pk_geo_points PRIMARY KEY (point_id);


--
-- Name: gpu_devices pk_gpu_devices; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.gpu_devices
    ADD CONSTRAINT pk_gpu_devices PRIMARY KEY (gpu_uuid, host);


--
-- Name: gpu_reservations pk_gpu_reservations; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.gpu_reservations
    ADD CONSTRAINT pk_gpu_reservations PRIMARY KEY (gpu_uuid);


--
-- Name: group_details pk_group_details; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.group_details
    ADD CONSTRAINT pk_group_details PRIMARY KEY (entity_key);


--
-- Name: holdout_freezes pk_holdout_freezes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holdout_freezes
    ADD CONSTRAINT pk_holdout_freezes PRIMARY KEY (id);


--
-- Name: holdout_near_dup_moves pk_holdout_near_dup_moves; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holdout_near_dup_moves
    ADD CONSTRAINT pk_holdout_near_dup_moves PRIMARY KEY (id);


--
-- Name: holiday_details pk_holiday_details; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holiday_details
    ADD CONSTRAINT pk_holiday_details PRIMARY KEY (entity_key);


--
-- Name: ingest_source_files pk_ingest_source_files; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingest_source_files
    ADD CONSTRAINT pk_ingest_source_files PRIMARY KEY (source_id, file_key);


--
-- Name: ingest_sources pk_ingest_sources; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingest_sources
    ADD CONSTRAINT pk_ingest_sources PRIMARY KEY (id);


--
-- Name: item_notes pk_item_notes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_notes
    ADD CONSTRAINT pk_item_notes PRIMARY KEY (note_key);


--
-- Name: item_projections pk_item_projections; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_projections
    ADD CONSTRAINT pk_item_projections PRIMARY KEY (item_key);


--
-- Name: item_region_results pk_item_region_results; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_region_results
    ADD CONSTRAINT pk_item_region_results PRIMARY KEY (item_key);


--
-- Name: item_scores pk_item_scores; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_scores
    ADD CONSTRAINT pk_item_scores PRIMARY KEY (item_key, kind);


--
-- Name: item_state pk_item_state; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_state
    ADD CONSTRAINT pk_item_state PRIMARY KEY (item_key);


--
-- Name: items pk_items; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.items
    ADD CONSTRAINT pk_items PRIMARY KEY (item_key);


--
-- Name: job_attempts pk_job_attempts; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.job_attempts
    ADD CONSTRAINT pk_job_attempts PRIMARY KEY (job_id, attempt);


--
-- Name: job_items pk_job_items; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.job_items
    ADD CONSTRAINT pk_job_items PRIMARY KEY (job_id, "position");


--
-- Name: jobs pk_jobs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT pk_jobs PRIMARY KEY (id);


--
-- Name: label_operations pk_label_operations; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.label_operations
    ADD CONSTRAINT pk_label_operations PRIMARY KEY (id);


--
-- Name: library_health_findings pk_library_health_findings; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_health_findings
    ADD CONSTRAINT pk_library_health_findings PRIMARY KEY (finding_key);


--
-- Name: library_import_items pk_library_import_items; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_import_items
    ADD CONSTRAINT pk_library_import_items PRIMARY KEY (project_id, source_kind, subject_kind, source_ref);


--
-- Name: library_statistics pk_library_statistics; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_statistics
    ADD CONSTRAINT pk_library_statistics PRIMARY KEY (project_id);


--
-- Name: library_videos pk_library_videos; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_videos
    ADD CONSTRAINT pk_library_videos PRIMARY KEY (video_key);


--
-- Name: meaning_details pk_meaning_details; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.meaning_details
    ADD CONSTRAINT pk_meaning_details PRIMARY KEY (entity_key);


--
-- Name: meaning_keep_out pk_meaning_keep_out; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.meaning_keep_out
    ADD CONSTRAINT pk_meaning_keep_out PRIMARY KEY (photo_key, entity_key);


--
-- Name: media_track_points pk_media_track_points; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.media_track_points
    ADD CONSTRAINT pk_media_track_points PRIMARY KEY (track_key, seq);


--
-- Name: media_tracks pk_media_tracks; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.media_tracks
    ADD CONSTRAINT pk_media_tracks PRIMARY KEY (track_key);


--
-- Name: membership_state pk_membership_state; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.membership_state
    ADD CONSTRAINT pk_membership_state PRIMARY KEY (entity_key, subject_kind, subject_key);


--
-- Name: memory_chapters pk_memory_chapters; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_chapters
    ADD CONSTRAINT pk_memory_chapters PRIMARY KEY (entity_key, idx);


--
-- Name: memory_details pk_memory_details; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_details
    ADD CONSTRAINT pk_memory_details PRIMARY KEY (entity_key);


--
-- Name: memory_member_details pk_memory_member_details; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_member_details
    ADD CONSTRAINT pk_memory_member_details PRIMARY KEY (entity_key, photo_key);


--
-- Name: memory_surfaced pk_memory_surfaced; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_surfaced
    ADD CONSTRAINT pk_memory_surfaced PRIMARY KEY (project_id, surfaced_on, entity_key);


--
-- Name: memory_timelines pk_memory_timelines; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_timelines
    ADD CONSTRAINT pk_memory_timelines PRIMARY KEY (entity_key);


--
-- Name: memory_title_drafts pk_memory_title_drafts; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_title_drafts
    ADD CONSTRAINT pk_memory_title_drafts PRIMARY KEY (memory_entity_key);


--
-- Name: model_engines pk_model_engines; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_engines
    ADD CONSTRAINT pk_model_engines PRIMARY KEY (id);


--
-- Name: model_shares pk_model_shares; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_shares
    ADD CONSTRAINT pk_model_shares PRIMARY KEY (model_id, consumer_project_id);


--
-- Name: model_suppression_settings pk_model_suppression_settings; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_suppression_settings
    ADD CONSTRAINT pk_model_suppression_settings PRIMARY KEY (id);


--
-- Name: models pk_models; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.models
    ADD CONSTRAINT pk_models PRIMARY KEY (id);


--
-- Name: motion_clips pk_motion_clips; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.motion_clips
    ADD CONSTRAINT pk_motion_clips PRIMARY KEY (photo_key);


--
-- Name: music_tracks pk_music_tracks; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.music_tracks
    ADD CONSTRAINT pk_music_tracks PRIMARY KEY (music_track_key);


--
-- Name: near_dup_edges pk_near_dup_edges; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_edges
    ADD CONSTRAINT pk_near_dup_edges PRIMARY KEY (id);


--
-- Name: near_dup_groups pk_near_dup_groups; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_groups
    ADD CONSTRAINT pk_near_dup_groups PRIMARY KEY (id);


--
-- Name: near_dup_members pk_near_dup_members; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_members
    ADD CONSTRAINT pk_near_dup_members PRIMARY KEY (run_id, purpose, member_id);


--
-- Name: near_dup_pending pk_near_dup_pending; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_pending
    ADD CONSTRAINT pk_near_dup_pending PRIMARY KEY (id);


--
-- Name: near_dup_runs pk_near_dup_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_runs
    ADD CONSTRAINT pk_near_dup_runs PRIMARY KEY (id);


--
-- Name: notification_outbox pk_notification_outbox; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.notification_outbox
    ADD CONSTRAINT pk_notification_outbox PRIMARY KEY (outbox_key);


--
-- Name: notification_prefs pk_notification_prefs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.notification_prefs
    ADD CONSTRAINT pk_notification_prefs PRIMARY KEY (user_key, kind);


--
-- Name: orphan_files pk_orphan_files; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orphan_files
    ADD CONSTRAINT pk_orphan_files PRIMARY KEY (orphan_key);


--
-- Name: outbound_copies pk_outbound_copies; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.outbound_copies
    ADD CONSTRAINT pk_outbound_copies PRIMARY KEY (copy_key);


--
-- Name: partition_clusters pk_partition_clusters; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partition_clusters
    ADD CONSTRAINT pk_partition_clusters PRIMARY KEY (partition_id, cluster_uid);


--
-- Name: partner_shares pk_partner_shares; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partner_shares
    ADD CONSTRAINT pk_partner_shares PRIMARY KEY (partner_key);


--
-- Name: passkeys pk_passkeys; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.passkeys
    ADD CONSTRAINT pk_passkeys PRIMARY KEY (passkey_key);


--
-- Name: person_details pk_person_details; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_details
    ADD CONSTRAINT pk_person_details PRIMARY KEY (entity_key);


--
-- Name: person_links pk_person_links; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_links
    ADD CONSTRAINT pk_person_links PRIMARY KEY (link_key);


--
-- Name: person_share_optouts pk_person_share_optouts; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_share_optouts
    ADD CONSTRAINT pk_person_share_optouts PRIMARY KEY (project_id, person_entity_key);


--
-- Name: phone_connect_codes pk_phone_connect_codes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_connect_codes
    ADD CONSTRAINT pk_phone_connect_codes PRIMARY KEY (code_sha256);


--
-- Name: phone_devices pk_phone_devices; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_devices
    ADD CONSTRAINT pk_phone_devices PRIMARY KEY (device_key);


--
-- Name: phone_hints pk_phone_hints; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_hints
    ADD CONSTRAINT pk_phone_hints PRIMARY KEY (photo_key, kind);


--
-- Name: phone_sync_checkpoints pk_phone_sync_checkpoints; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_sync_checkpoints
    ADD CONSTRAINT pk_phone_sync_checkpoints PRIMARY KEY (device_key, kind);


--
-- Name: phone_sync_floors pk_phone_sync_floors; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_sync_floors
    ADD CONSTRAINT pk_phone_sync_floors PRIMARY KEY (project_id);


--
-- Name: phone_sync_marks pk_phone_sync_marks; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_sync_marks
    ADD CONSTRAINT pk_phone_sync_marks PRIMARY KEY (project_id, kind, key1, key2);


--
-- Name: phone_uploads pk_phone_uploads; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_uploads
    ADD CONSTRAINT pk_phone_uploads PRIMARY KEY (upload_key);


--
-- Name: photo_capture pk_photo_capture; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_capture
    ADD CONSTRAINT pk_photo_capture PRIMARY KEY (photo_key);


--
-- Name: photo_colours pk_photo_colours; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_colours
    ADD CONSTRAINT pk_photo_colours PRIMARY KEY (photo_key, colour);


--
-- Name: photo_counts pk_photo_counts; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_counts
    ADD CONSTRAINT pk_photo_counts PRIMARY KEY (photo_key);


--
-- Name: photo_derivatives pk_photo_derivatives; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_derivatives
    ADD CONSTRAINT pk_photo_derivatives PRIMARY KEY (photo_key);


--
-- Name: photo_exclusions pk_photo_exclusions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_exclusions
    ADD CONSTRAINT pk_photo_exclusions PRIMARY KEY (photo_key, rule_key);


--
-- Name: photo_exposure pk_photo_exposure; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_exposure
    ADD CONSTRAINT pk_photo_exposure PRIMARY KEY (photo_key);


--
-- Name: photo_face_traits pk_photo_face_traits; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_face_traits
    ADD CONSTRAINT pk_photo_face_traits PRIMARY KEY (photo_key);


--
-- Name: photo_files pk_photo_files; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_files
    ADD CONSTRAINT pk_photo_files PRIMARY KEY (photo_key, role, storage_key);


--
-- Name: photo_focus_grids pk_photo_focus_grids; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_focus_grids
    ADD CONSTRAINT pk_photo_focus_grids PRIMARY KEY (photo_key);


--
-- Name: photo_places pk_photo_places; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_places
    ADD CONSTRAINT pk_photo_places PRIMARY KEY (photo_key);


--
-- Name: photo_provenance pk_photo_provenance; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_provenance
    ADD CONSTRAINT pk_photo_provenance PRIMARY KEY (provenance_key);


--
-- Name: photo_search pk_photo_search; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_search
    ADD CONSTRAINT pk_photo_search PRIMARY KEY (photo_key);


--
-- Name: photo_signals pk_photo_signals; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_signals
    ADD CONSTRAINT pk_photo_signals PRIMARY KEY (photo_key);


--
-- Name: photo_state pk_photo_state; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_state
    ADD CONSTRAINT pk_photo_state PRIMARY KEY (photo_key);


--
-- Name: photos pk_photos; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photos
    ADD CONSTRAINT pk_photos PRIMARY KEY (photo_key);


--
-- Name: place_details pk_place_details; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.place_details
    ADD CONSTRAINT pk_place_details PRIMARY KEY (entity_key);


--
-- Name: print_documents pk_print_documents; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_documents
    ADD CONSTRAINT pk_print_documents PRIMARY KEY (print_key);


--
-- Name: print_members pk_print_members; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_members
    ADD CONSTRAINT pk_print_members PRIMARY KEY (print_key, photo_key);


--
-- Name: print_outputs pk_print_outputs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_outputs
    ADD CONSTRAINT pk_print_outputs PRIMARY KEY (output_key);


--
-- Name: privacy_policies pk_privacy_policies; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.privacy_policies
    ADD CONSTRAINT pk_privacy_policies PRIMARY KEY (project_id);


--
-- Name: privacy_purges pk_privacy_purges; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.privacy_purges
    ADD CONSTRAINT pk_privacy_purges PRIMARY KEY (id);


--
-- Name: probe_predictions pk_probe_predictions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.probe_predictions
    ADD CONSTRAINT pk_probe_predictions PRIMARY KEY (item_key);


--
-- Name: project_classes pk_project_classes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_classes
    ADD CONSTRAINT pk_project_classes PRIMARY KEY (project_id, class_id);


--
-- Name: project_data_sizes pk_project_data_sizes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_data_sizes
    ADD CONSTRAINT pk_project_data_sizes PRIMARY KEY (project_id, kind, slot);


--
-- Name: project_keymaps pk_project_keymaps; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_keymaps
    ADD CONSTRAINT pk_project_keymaps PRIMARY KEY (project_id);


--
-- Name: project_members pk_project_members; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_members
    ADD CONSTRAINT pk_project_members PRIMARY KEY (project_id, user_key);


--
-- Name: project_settings pk_project_settings; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_settings
    ADD CONSTRAINT pk_project_settings PRIMARY KEY (project_id);


--
-- Name: project_slugs pk_project_slugs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_slugs
    ADD CONSTRAINT pk_project_slugs PRIMARY KEY (slug);


--
-- Name: project_state pk_project_state; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_state
    ADD CONSTRAINT pk_project_state PRIMARY KEY (project_id, key);


--
-- Name: projection_states pk_projection_states; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projection_states
    ADD CONSTRAINT pk_projection_states PRIMARY KEY (project_id);


--
-- Name: projects pk_projects; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projects
    ADD CONSTRAINT pk_projects PRIMARY KEY (id);


--
-- Name: promotions pk_promotions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.promotions
    ADD CONSTRAINT pk_promotions PRIMARY KEY (id);


--
-- Name: queue_controls pk_queue_controls; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.queue_controls
    ADD CONSTRAINT pk_queue_controls PRIMARY KEY (queue);


--
-- Name: raw_label_clusters pk_raw_label_clusters; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.raw_label_clusters
    ADD CONSTRAINT pk_raw_label_clusters PRIMARY KEY (project_id, raw_label);


--
-- Name: region_boxes pk_region_boxes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_boxes
    ADD CONSTRAINT pk_region_boxes PRIMARY KEY (box_key);


--
-- Name: region_text_runs pk_region_text_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_text_runs
    ADD CONSTRAINT pk_region_text_runs PRIMARY KEY (id);


--
-- Name: render_members pk_render_members; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.render_members
    ADD CONSTRAINT pk_render_members PRIMARY KEY (render_key, photo_key);


--
-- Name: renders pk_renders; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.renders
    ADD CONSTRAINT pk_renders PRIMARY KEY (render_key);


--
-- Name: serving_reports pk_serving_reports; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.serving_reports
    ADD CONSTRAINT pk_serving_reports PRIMARY KEY (server, model, version);


--
-- Name: share_activity pk_share_activity; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_activity
    ADD CONSTRAINT pk_share_activity PRIMARY KEY (activity_key);


--
-- Name: share_contributions pk_share_contributions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_contributions
    ADD CONSTRAINT pk_share_contributions PRIMARY KEY (share_key, photo_key);


--
-- Name: share_grant_exits pk_share_grant_exits; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grant_exits
    ADD CONSTRAINT pk_share_grant_exits PRIMARY KEY (share_key, user_key);


--
-- Name: share_grants pk_share_grants; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grants
    ADD CONSTRAINT pk_share_grants PRIMARY KEY (grant_key);


--
-- Name: share_link_photos pk_share_link_photos; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_link_photos
    ADD CONSTRAINT pk_share_link_photos PRIMARY KEY (link_key, photo_key);


--
-- Name: share_link_sessions pk_share_link_sessions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_link_sessions
    ADD CONSTRAINT pk_share_link_sessions PRIMARY KEY (session_key);


--
-- Name: share_links pk_share_links; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_links
    ADD CONSTRAINT pk_share_links PRIMARY KEY (link_key);


--
-- Name: smart_album_overrides pk_smart_album_overrides; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.smart_album_overrides
    ADD CONSTRAINT pk_smart_album_overrides PRIMARY KEY (smart_album_key, photo_key);


--
-- Name: smart_albums pk_smart_albums; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.smart_albums
    ADD CONSTRAINT pk_smart_albums PRIMARY KEY (smart_album_key);


--
-- Name: still_box_texts pk_still_box_texts; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.still_box_texts
    ADD CONSTRAINT pk_still_box_texts PRIMARY KEY (still_box_key, reader);


--
-- Name: storage_tree_links pk_storage_tree_links; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.storage_tree_links
    ADD CONSTRAINT pk_storage_tree_links PRIMARY KEY (photo_key);


--
-- Name: stream_worker_claims pk_stream_worker_claims; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.stream_worker_claims
    ADD CONSTRAINT pk_stream_worker_claims PRIMARY KEY (worker_kind, project_id);


--
-- Name: sum_box pk_sum_box; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_box
    ADD CONSTRAINT pk_sum_box PRIMARY KEY (project_id, detector, state);


--
-- Name: sum_cluster pk_sum_cluster; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster
    ADD CONSTRAINT pk_sum_cluster PRIMARY KEY (partition_id, cluster_uid, detector_class_name);


--
-- Name: sum_cluster_card pk_sum_cluster_card; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_card
    ADD CONSTRAINT pk_sum_cluster_card PRIMARY KEY (partition_id, cluster_uid);


--
-- Name: sum_cluster_class pk_sum_cluster_class; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_class
    ADD CONSTRAINT pk_sum_cluster_class PRIMARY KEY (partition_id, cluster_uid, detector_class_name, class_id);


--
-- Name: sum_cluster_dup pk_sum_cluster_dup; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_dup
    ADD CONSTRAINT pk_sum_cluster_dup PRIMARY KEY (partition_id, run_id, cluster_uid, detector_class_name, group_id);


--
-- Name: sum_cluster_review pk_sum_cluster_review; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_review
    ADD CONSTRAINT pk_sum_cluster_review PRIMARY KEY (partition_id, cluster_uid, detector_class_name, tab);


--
-- Name: sum_deltas pk_sum_deltas; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_deltas
    ADD CONSTRAINT pk_sum_deltas PRIMARY KEY (project_id, kind, delta_id);


--
-- Name: sum_items pk_sum_items; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_items
    ADD CONSTRAINT pk_sum_items PRIMARY KEY (project_id, source, class_id, class_source, label_source, class_validated, excluded, holdout);


--
-- Name: sum_photos pk_sum_photos; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_photos
    ADD CONSTRAINT pk_sum_photos PRIMARY KEY (project_id, source, located);


--
-- Name: sum_region pk_sum_region; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_region
    ADD CONSTRAINT pk_sum_region PRIMARY KEY (project_id, class_id, region_status, region_validated, region_verifier);


--
-- Name: sum_review pk_sum_review; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_review
    ADD CONSTRAINT pk_sum_review PRIMARY KEY (project_id, tab, class_id, holdout);


--
-- Name: sum_timeline pk_sum_timeline; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_timeline
    ADD CONSTRAINT pk_sum_timeline PRIMARY KEY (project_id, bucket, vis);


--
-- Name: text_lines pk_text_lines; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.text_lines
    ADD CONSTRAINT pk_text_lines PRIMARY KEY (line_key);


--
-- Name: training_runs pk_training_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.training_runs
    ADD CONSTRAINT pk_training_runs PRIMARY KEY (id);


--
-- Name: upgrade_runs pk_upgrade_runs; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.upgrade_runs
    ADD CONSTRAINT pk_upgrade_runs PRIMARY KEY (id);


--
-- Name: user_group_members pk_user_group_members; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_group_members
    ADD CONSTRAINT pk_user_group_members PRIMARY KEY (group_key, user_key);


--
-- Name: user_groups pk_user_groups; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_groups
    ADD CONSTRAINT pk_user_groups PRIMARY KEY (group_key);


--
-- Name: user_sessions pk_user_sessions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_sessions
    ADD CONSTRAINT pk_user_sessions PRIMARY KEY (session_key);


--
-- Name: user_source_roots pk_user_source_roots; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_source_roots
    ADD CONSTRAINT pk_user_source_roots PRIMARY KEY (user_key, root_name);


--
-- Name: users pk_users; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.users
    ADD CONSTRAINT pk_users PRIMARY KEY (user_key);


--
-- Name: vector_gaps pk_vector_gaps; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vector_gaps
    ADD CONSTRAINT pk_vector_gaps PRIMARY KEY (space_id, subject_key);


--
-- Name: video_caption_text pk_video_caption_text; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_caption_text
    ADD CONSTRAINT pk_video_caption_text PRIMARY KEY (caption_key, seq);


--
-- Name: video_captions pk_video_captions; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_captions
    ADD CONSTRAINT pk_video_captions PRIMARY KEY (caption_key);


--
-- Name: video_face_tracks pk_video_face_tracks; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_face_tracks
    ADD CONSTRAINT pk_video_face_tracks PRIMARY KEY (photo_key, track_no);


--
-- Name: video_frames pk_video_frames; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_frames
    ADD CONSTRAINT pk_video_frames PRIMARY KEY (video_frame_key);


--
-- Name: video_highlights pk_video_highlights; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_highlights
    ADD CONSTRAINT pk_video_highlights PRIMARY KEY (photo_key);


--
-- Name: video_object_tracks pk_video_object_tracks; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_object_tracks
    ADD CONSTRAINT pk_video_object_tracks PRIMARY KEY (photo_key, track_no);


--
-- Name: video_playables pk_video_playables; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_playables
    ADD CONSTRAINT pk_video_playables PRIMARY KEY (playable_key);


--
-- Name: video_still_boxes pk_video_still_boxes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_still_boxes
    ADD CONSTRAINT pk_video_still_boxes PRIMARY KEY (still_box_key);


--
-- Name: vlm_endpoint_probes pk_vlm_endpoint_probes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vlm_endpoint_probes
    ADD CONSTRAINT pk_vlm_endpoint_probes PRIMARY KEY (config_id, revision);


--
-- Name: vlm_usage_hourly pk_vlm_usage_hourly; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vlm_usage_hourly
    ADD CONSTRAINT pk_vlm_usage_hourly PRIMARY KEY (project_id, endpoint_config_id, source, hour);


--
-- Name: worker_capabilities pk_worker_capabilities; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.worker_capabilities
    ADD CONSTRAINT pk_worker_capabilities PRIMARY KEY (worker_id);


--
-- Name: album_shares uq_album_shares_album; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.album_shares
    ADD CONSTRAINT uq_album_shares_album UNIQUE (project_id, album_entity_key);


--
-- Name: album_shares uq_album_shares_share_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.album_shares
    ADD CONSTRAINT uq_album_shares_share_id UNIQUE (share_id);


--
-- Name: analysers uq_analysers_identity; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.analysers
    ADD CONSTRAINT uq_analysers_identity UNIQUE (kind, name, version, config_sha256);


--
-- Name: api_keys uq_api_keys_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.api_keys
    ADD CONSTRAINT uq_api_keys_id UNIQUE (id);


--
-- Name: api_keys uq_api_keys_secret_sha256; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.api_keys
    ADD CONSTRAINT uq_api_keys_secret_sha256 UNIQUE (secret_sha256);


--
-- Name: assist_loop_reviews uq_assist_loop_reviews_item_queue; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_reviews
    ADD CONSTRAINT uq_assist_loop_reviews_item_queue UNIQUE (run_id, item_id, queue);


--
-- Name: assist_loop_runs uq_assist_loop_runs_job_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_runs
    ADD CONSTRAINT uq_assist_loop_runs_job_id UNIQUE (job_id);


--
-- Name: audit_events uq_audit_events_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.audit_events
    ADD CONSTRAINT uq_audit_events_id UNIQUE (id);


--
-- Name: auth_flows uq_auth_flows_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.auth_flows
    ADD CONSTRAINT uq_auth_flows_id UNIQUE (id);


--
-- Name: auth_flows uq_auth_flows_token_sha256; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.auth_flows
    ADD CONSTRAINT uq_auth_flows_token_sha256 UNIQUE (token_sha256);


--
-- Name: backup_runs uq_backup_runs_run_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.backup_runs
    ADD CONSTRAINT uq_backup_runs_run_id UNIQUE (run_id);


--
-- Name: backup_targets uq_backup_targets_name; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.backup_targets
    ADD CONSTRAINT uq_backup_targets_name UNIQUE (name);


--
-- Name: backup_targets uq_backup_targets_target_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.backup_targets
    ADD CONSTRAINT uq_backup_targets_target_id UNIQUE (target_id);


--
-- Name: box_state uq_box_state_item_box; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.box_state
    ADD CONSTRAINT uq_box_state_item_box UNIQUE (item_key, box_id);


--
-- Name: calendar_accounts uq_calendar_accounts_account_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_accounts
    ADD CONSTRAINT uq_calendar_accounts_account_id UNIQUE (project_id, account_id);


--
-- Name: calendar_events uq_calendar_events_event_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_events
    ADD CONSTRAINT uq_calendar_events_event_id UNIQUE (project_id, calendar_event_id);


--
-- Name: calendar_events uq_calendar_events_source_external; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_events
    ADD CONSTRAINT uq_calendar_events_source_external UNIQUE (source_key, external_id);


--
-- Name: calendar_matches uq_calendar_matches_match_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_matches
    ADD CONSTRAINT uq_calendar_matches_match_id UNIQUE (project_id, match_id);


--
-- Name: calendar_matches uq_calendar_matches_pair; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_matches
    ADD CONSTRAINT uq_calendar_matches_pair UNIQUE (calendar_event_key, event_entity_key);


--
-- Name: calendar_sources uq_calendar_sources_account_external; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_sources
    ADD CONSTRAINT uq_calendar_sources_account_external UNIQUE (account_key, external_id);


--
-- Name: calendar_sources uq_calendar_sources_source_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_sources
    ADD CONSTRAINT uq_calendar_sources_source_id UNIQUE (project_id, source_id);


--
-- Name: claim_kinds uq_claim_kinds_kind_subject_kind; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.claim_kinds
    ADD CONSTRAINT uq_claim_kinds_kind_subject_kind UNIQUE (kind, subject_kind);


--
-- Name: cluster_activations uq_cluster_activations_served_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_activations
    ADD CONSTRAINT uq_cluster_activations_served_key UNIQUE NULLS NOT DISTINCT (project_id, target, level, embedding_field);


--
-- Name: cluster_partitions uq_cluster_partitions_id_project_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_partitions
    ADD CONSTRAINT uq_cluster_partitions_id_project_id UNIQUE (id, project_id);


--
-- Name: config_documents uq_config_documents_id_kind; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_documents
    ADD CONSTRAINT uq_config_documents_id_kind UNIQUE (id, kind);


--
-- Name: config_documents uq_config_documents_project_id_kind_name; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_documents
    ADD CONSTRAINT uq_config_documents_project_id_kind_name UNIQUE NULLS NOT DISTINCT (project_id, kind, name);


--
-- Name: dataset_imports uq_dataset_imports_job_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_imports
    ADD CONSTRAINT uq_dataset_imports_job_id UNIQUE (job_id);


--
-- Name: dataset_uploads uq_dataset_uploads_storage_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_uploads
    ADD CONSTRAINT uq_dataset_uploads_storage_key UNIQUE (storage_key);


--
-- Name: detections uq_detections_item_analyser; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.detections
    ADD CONSTRAINT uq_detections_item_analyser UNIQUE (item_key, analyser_id);


--
-- Name: embedding_model_versions uq_embedding_model_versions_key_version; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_model_versions
    ADD CONSTRAINT uq_embedding_model_versions_key_version UNIQUE (model_key, version);


--
-- Name: embedding_reindex_runs uq_embedding_reindex_runs_job_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_reindex_runs
    ADD CONSTRAINT uq_embedding_reindex_runs_job_id UNIQUE (job_id);


--
-- Name: embedding_spaces uq_embedding_spaces_target_space_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_spaces
    ADD CONSTRAINT uq_embedding_spaces_target_space_key UNIQUE (project_id, target, space_key);


--
-- Name: embedding_spaces uq_embedding_spaces_vector_field; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_spaces
    ADD CONSTRAINT uq_embedding_spaces_vector_field UNIQUE (project_id, vector_field);


--
-- Name: embedding_spaces uq_embedding_spaces_vector_table; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_spaces
    ADD CONSTRAINT uq_embedding_spaces_vector_table UNIQUE (vector_table);


--
-- Name: entities uq_entities_entity_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entities
    ADD CONSTRAINT uq_entities_entity_id UNIQUE (project_id, entity_id);


--
-- Name: exclusion_rules uq_exclusion_rules_rule_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_rules
    ADD CONSTRAINT uq_exclusion_rules_rule_id UNIQUE (project_id, rule_id);


--
-- Name: faces uq_faces_face_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.faces
    ADD CONSTRAINT uq_faces_face_id UNIQUE (project_id, face_id);


--
-- Name: following_alert_sightings uq_following_alert_sightings_track; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alert_sightings
    ADD CONSTRAINT uq_following_alert_sightings_track UNIQUE (project_id, photo_key, track_no);


--
-- Name: following_alerts uq_following_alerts_alert_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alerts
    ADD CONSTRAINT uq_following_alerts_alert_id UNIQUE (alert_id);


--
-- Name: geo_points uq_geo_points_gers_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.geo_points
    ADD CONSTRAINT uq_geo_points_gers_id UNIQUE (gers_id);


--
-- Name: holdout_near_dup_moves uq_holdout_near_dup_moves_item; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holdout_near_dup_moves
    ADD CONSTRAINT uq_holdout_near_dup_moves_item UNIQUE (project_id, item_id);


--
-- Name: ingest_sources uq_ingest_sources_project_id_name; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingest_sources
    ADD CONSTRAINT uq_ingest_sources_project_id_name UNIQUE (project_id, name);


--
-- Name: items uq_items_crop_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.items
    ADD CONSTRAINT uq_items_crop_id UNIQUE (project_id, crop_id);


--
-- Name: job_items uq_job_items_job_id_item_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.job_items
    ADD CONSTRAINT uq_job_items_job_id_item_id UNIQUE (job_id, item_id);


--
-- Name: library_videos uq_library_videos_content_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_videos
    ADD CONSTRAINT uq_library_videos_content_key UNIQUE (project_id, content_key);


--
-- Name: library_videos uq_library_videos_photo; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_videos
    ADD CONSTRAINT uq_library_videos_photo UNIQUE (photo_key);


--
-- Name: media_tracks uq_media_tracks_track_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.media_tracks
    ADD CONSTRAINT uq_media_tracks_track_id UNIQUE (project_id, track_id);


--
-- Name: model_engines uq_model_engines_build_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_engines
    ADD CONSTRAINT uq_model_engines_build_key UNIQUE (triton_model_name, trt_version, gpu_arch, build_profile);


--
-- Name: model_suppression_settings uq_model_suppression_settings_model_name; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_suppression_settings
    ADD CONSTRAINT uq_model_suppression_settings_model_name UNIQUE (model_name);


--
-- Name: models uq_models_project_id_name_version; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.models
    ADD CONSTRAINT uq_models_project_id_name_version UNIQUE NULLS NOT DISTINCT (project_id, name, version);


--
-- Name: music_tracks uq_music_tracks_track_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.music_tracks
    ADD CONSTRAINT uq_music_tracks_track_id UNIQUE (project_id, track_id);


--
-- Name: near_dup_edges uq_near_dup_edges_pair; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_edges
    ADD CONSTRAINT uq_near_dup_edges_pair UNIQUE NULLS NOT DISTINCT (project_id, level, space, kind, a_id, b_id);


--
-- Name: near_dup_groups uq_near_dup_groups_id_project_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_groups
    ADD CONSTRAINT uq_near_dup_groups_id_project_id UNIQUE (id, project_id);


--
-- Name: near_dup_pending uq_near_dup_pending_member; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_pending
    ADD CONSTRAINT uq_near_dup_pending_member UNIQUE NULLS NOT DISTINCT (project_id, level, member_id);


--
-- Name: near_dup_runs uq_near_dup_runs_id_project_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_runs
    ADD CONSTRAINT uq_near_dup_runs_id_project_id UNIQUE (id, project_id);


--
-- Name: notification_outbox uq_notification_outbox_dedupe; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.notification_outbox
    ADD CONSTRAINT uq_notification_outbox_dedupe UNIQUE (dedupe_key);


--
-- Name: notification_prefs uq_notification_prefs_unsubscribe; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.notification_prefs
    ADD CONSTRAINT uq_notification_prefs_unsubscribe UNIQUE (unsubscribe_hash);


--
-- Name: orphan_files uq_orphan_files_storage_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orphan_files
    ADD CONSTRAINT uq_orphan_files_storage_key UNIQUE (project_id, storage_key);


--
-- Name: outbound_copies uq_outbound_copies_copy_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.outbound_copies
    ADD CONSTRAINT uq_outbound_copies_copy_id UNIQUE (copy_id);


--
-- Name: outbound_copies uq_outbound_copies_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.outbound_copies
    ADD CONSTRAINT uq_outbound_copies_key UNIQUE (project_id, photo_key, part, privacy_revision, styles, box_digest, recipe);


--
-- Name: partition_clusters uq_partition_clusters_display_no; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partition_clusters
    ADD CONSTRAINT uq_partition_clusters_display_no UNIQUE (partition_id, display_no);


--
-- Name: partner_shares uq_partner_shares_library; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partner_shares
    ADD CONSTRAINT uq_partner_shares_library UNIQUE (project_id, partner_user_key);


--
-- Name: partner_shares uq_partner_shares_partner_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partner_shares
    ADD CONSTRAINT uq_partner_shares_partner_id UNIQUE (partner_id);


--
-- Name: passkeys uq_passkeys_credential_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.passkeys
    ADD CONSTRAINT uq_passkeys_credential_id UNIQUE (credential_id);


--
-- Name: passkeys uq_passkeys_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.passkeys
    ADD CONSTRAINT uq_passkeys_id UNIQUE (id);


--
-- Name: person_links uq_person_links_link_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_links
    ADD CONSTRAINT uq_person_links_link_id UNIQUE (link_id);


--
-- Name: phone_connect_codes uq_phone_connect_codes_pairing_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_connect_codes
    ADD CONSTRAINT uq_phone_connect_codes_pairing_id UNIQUE (pairing_id);


--
-- Name: phone_devices uq_phone_devices_device_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_devices
    ADD CONSTRAINT uq_phone_devices_device_id UNIQUE (project_id, device_id);


--
-- Name: phone_uploads uq_phone_uploads_content; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_uploads
    ADD CONSTRAINT uq_phone_uploads_content UNIQUE (project_id, content_sha256, role);


--
-- Name: photos uq_photos_image_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photos
    ADD CONSTRAINT uq_photos_image_id UNIQUE (project_id, image_id);


--
-- Name: print_documents uq_print_documents_print_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_documents
    ADD CONSTRAINT uq_print_documents_print_id UNIQUE (project_id, print_id);


--
-- Name: print_outputs uq_print_outputs_output_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_outputs
    ADD CONSTRAINT uq_print_outputs_output_id UNIQUE (project_id, output_id);


--
-- Name: projects uq_projects_lock_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projects
    ADD CONSTRAINT uq_projects_lock_key UNIQUE (lock_key);


--
-- Name: projects uq_projects_slug; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projects
    ADD CONSTRAINT uq_projects_slug UNIQUE (slug);


--
-- Name: region_boxes uq_region_boxes_item_box; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_boxes
    ADD CONSTRAINT uq_region_boxes_item_box UNIQUE (item_key, box_id);


--
-- Name: region_text_runs uq_region_text_runs_id_project_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_text_runs
    ADD CONSTRAINT uq_region_text_runs_id_project_id UNIQUE (id, project_id);


--
-- Name: renders uq_renders_render_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.renders
    ADD CONSTRAINT uq_renders_render_id UNIQUE (project_id, render_id);


--
-- Name: share_activity uq_share_activity_activity_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_activity
    ADD CONSTRAINT uq_share_activity_activity_id UNIQUE (activity_id);


--
-- Name: share_grants uq_share_grants_grant_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grants
    ADD CONSTRAINT uq_share_grants_grant_id UNIQUE (grant_id);


--
-- Name: share_grants uq_share_grants_group; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grants
    ADD CONSTRAINT uq_share_grants_group UNIQUE (share_key, grantee_group_key);


--
-- Name: share_grants uq_share_grants_user; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grants
    ADD CONSTRAINT uq_share_grants_user UNIQUE (share_key, grantee_user_key);


--
-- Name: share_link_sessions uq_share_link_sessions_token; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_link_sessions
    ADD CONSTRAINT uq_share_link_sessions_token UNIQUE (token_hash);


--
-- Name: share_links uq_share_links_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_links
    ADD CONSTRAINT uq_share_links_key UNIQUE (key_hash);


--
-- Name: share_links uq_share_links_link_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_links
    ADD CONSTRAINT uq_share_links_link_id UNIQUE (link_id);


--
-- Name: share_links uq_share_links_slug; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_links
    ADD CONSTRAINT uq_share_links_slug UNIQUE (slug);


--
-- Name: smart_albums uq_smart_albums_smart_album_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.smart_albums
    ADD CONSTRAINT uq_smart_albums_smart_album_id UNIQUE (project_id, smart_album_id);


--
-- Name: storage_tree_links uq_storage_tree_links_link_path; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.storage_tree_links
    ADD CONSTRAINT uq_storage_tree_links_link_path UNIQUE (project_id, link_path);


--
-- Name: training_runs uq_training_runs_job_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.training_runs
    ADD CONSTRAINT uq_training_runs_job_id UNIQUE (job_id);


--
-- Name: user_groups uq_user_groups_group_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_groups
    ADD CONSTRAINT uq_user_groups_group_id UNIQUE (group_id);


--
-- Name: user_sessions uq_user_sessions_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_sessions
    ADD CONSTRAINT uq_user_sessions_id UNIQUE (id);


--
-- Name: user_sessions uq_user_sessions_token_sha256; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_sessions
    ADD CONSTRAINT uq_user_sessions_token_sha256 UNIQUE (token_sha256);


--
-- Name: users uq_users_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.users
    ADD CONSTRAINT uq_users_id UNIQUE (id);


--
-- Name: video_frames uq_video_frames_time; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_frames
    ADD CONSTRAINT uq_video_frames_time UNIQUE (photo_key, t_s);


--
-- Name: video_playables uq_video_playables_photo_mode; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_playables
    ADD CONSTRAINT uq_video_playables_photo_mode UNIQUE (photo_key, mode);


--
-- Name: video_still_boxes uq_video_still_boxes_frame_source; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_still_boxes
    ADD CONSTRAINT uq_video_still_boxes_frame_source UNIQUE (video_frame_key, source, ordinal);


--
-- Name: item_box_text item_box_text_pkey; Type: CONSTRAINT; Schema: txt; Owner: -
--

ALTER TABLE ONLY txt.item_box_text
    ADD CONSTRAINT item_box_text_pkey PRIMARY KEY (item_key);


--
-- Name: item_line_text item_line_text_pkey; Type: CONSTRAINT; Schema: txt; Owner: -
--

ALTER TABLE ONLY txt.item_line_text
    ADD CONSTRAINT item_line_text_pkey PRIMARY KEY (item_key);


--
-- Name: ix_album_shares_album_entity_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_album_shares_album_entity_key ON public.album_shares USING btree (album_entity_key);


--
-- Name: ix_album_shares_created_by; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_album_shares_created_by ON public.album_shares USING btree (created_by_user_key) WHERE (created_by_user_key IS NOT NULL);


--
-- Name: ix_analysis_ledger_open; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_analysis_ledger_open ON public.analysis_ledger USING btree (project_id, kind, photo_key) WHERE (state <> 'done'::text);


--
-- Name: ix_analysis_ledger_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_analysis_ledger_project_id ON public.analysis_ledger USING btree (project_id);


--
-- Name: ix_analysis_ledger_reopen; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_analysis_ledger_reopen ON public.analysis_ledger USING btree (project_id, kind, photo_key) WHERE ((state = ANY (ARRAY['failed'::text, 'skipped'::text])) AND (reason = ANY (ARRAY['video_choice_invalid'::text, 'model_missing'::text, 'video_engine_lacks_tasks'::text, 'video_tasks_rejected'::text, 'would_drop_outputs'::text])));


--
-- Name: ix_analysis_ledger_video_done; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_analysis_ledger_video_done ON public.analysis_ledger USING btree (project_id, updated_at, photo_key) WHERE ((kind = ANY (ARRAY['video_track_places'::text, 'video_object_reads'::text])) AND (state = 'done'::text));


--
-- Name: ix_api_keys_job; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_api_keys_job ON public.api_keys USING btree (job_id) WHERE ((job_id IS NOT NULL) AND (revoked_at IS NULL));


--
-- Name: ix_api_keys_job_expiry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_api_keys_job_expiry ON public.api_keys USING btree (expires_at) WHERE (kind = 'job'::text);


--
-- Name: ix_api_keys_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_api_keys_project_id ON public.api_keys USING btree (project_id) WHERE (project_id IS NOT NULL);


--
-- Name: ix_api_keys_service_live; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_api_keys_service_live ON public.api_keys USING btree (service_name) WHERE ((kind = 'service'::text) AND (revoked_at IS NULL));


--
-- Name: ix_api_keys_user_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_api_keys_user_created ON public.api_keys USING btree (user_key, created_at DESC, key_key DESC) WHERE ((kind = 'person'::text) AND (revoked_at IS NULL));


--
-- Name: ix_api_keys_user_live; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_api_keys_user_live ON public.api_keys USING btree (user_key) WHERE (revoked_at IS NULL);


--
-- Name: ix_assist_answers_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_answers_project_id ON public.assist_answers USING btree (project_id);


--
-- Name: ix_assist_loop_ledger_request; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_ledger_request ON public.assist_loop_budget_ledger USING btree (run_id, request_id);


--
-- Name: ix_assist_loop_nodes_decision; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_nodes_decision ON public.assist_loop_nodes USING btree (run_id, decision, level);


--
-- Name: ix_assist_loop_nodes_label_op_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_nodes_label_op_id ON public.assist_loop_nodes USING btree (label_op_id) WHERE (label_op_id IS NOT NULL);


--
-- Name: ix_assist_loop_nodes_open; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_nodes_open ON public.assist_loop_nodes USING btree (run_id) WHERE (step <> 'done'::text);


--
-- Name: ix_assist_loop_proposals_request; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_proposals_request ON public.assist_loop_proposals USING btree (run_id, request_id);


--
-- Name: ix_assist_loop_reviews_label_op_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_reviews_label_op_id ON public.assist_loop_reviews USING btree (label_op_id) WHERE (label_op_id IS NOT NULL);


--
-- Name: ix_assist_loop_runs_preset_config_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_runs_preset_config_id ON public.assist_loop_runs USING btree (preset_config_id) WHERE (preset_config_id IS NOT NULL);


--
-- Name: ix_assist_loop_runs_project; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_runs_project ON public.assist_loop_runs USING btree (project_id, created_at DESC);


--
-- Name: ix_audit_events_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_audit_events_at ON public.audit_events USING btree (at DESC, event_key DESC) INCLUDE (subject_user_key);


--
-- Name: ix_audit_events_kind; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_audit_events_kind ON public.audit_events USING btree (kind, at DESC, event_key DESC);


--
-- Name: ix_audit_events_subject; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_audit_events_subject ON public.audit_events USING btree (subject_user_key, at DESC, event_key DESC);


--
-- Name: ix_auth_flows_expires; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_auth_flows_expires ON public.auth_flows USING btree (expires_at);


--
-- Name: ix_auth_flows_session_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_auth_flows_session_key ON public.auth_flows USING btree (session_key) WHERE (session_key IS NOT NULL);


--
-- Name: ix_auth_flows_setup_user; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_auth_flows_setup_user ON public.auth_flows USING btree (user_key) WHERE ((kind = 'setup'::text) AND (used_at IS NULL));


--
-- Name: ix_automation_cursors_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_automation_cursors_project_id ON public.automation_cursors USING btree (project_id);


--
-- Name: ix_automation_runs_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_automation_runs_photo ON public.automation_runs USING btree (photo_key);


--
-- Name: ix_automation_runs_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_automation_runs_project_id ON public.automation_runs USING btree (project_id);


--
-- Name: ix_backup_runs_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_backup_runs_job_id ON public.backup_runs USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_backup_runs_points; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_backup_runs_points ON public.backup_runs USING btree (target_key, run_key DESC) WHERE ((kind = 'backup'::text) AND (status = ANY (ARRAY['succeeded'::text, 'partial'::text])) AND (forgotten_at IS NULL));


--
-- Name: ix_backup_runs_target; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_backup_runs_target ON public.backup_runs USING btree (target_key, run_key DESC);


--
-- Name: ix_backup_runs_verified; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_backup_runs_verified ON public.backup_runs USING btree (target_key, verified_at DESC) WHERE (verified_at IS NOT NULL);


--
-- Name: ix_bakeoff_runs_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_bakeoff_runs_project_id ON public.bakeoff_runs USING btree (project_id);


--
-- Name: ix_box_state_box_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_state_box_key ON public.box_state USING btree (box_key) WHERE (box_key IS NOT NULL);


--
-- Name: ix_box_state_detector; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_state_detector ON public.box_state USING btree (project_id, detector, item_key DESC);


--
-- Name: ix_box_state_detector_state; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_state_detector_state ON public.box_state USING btree (project_id, state, detector, item_key DESC);


--
-- Name: ix_box_state_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_state_project_id ON public.box_state USING btree (project_id);


--
-- Name: ix_box_state_state; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_state_state ON public.box_state USING btree (project_id, state, item_key DESC);


--
-- Name: ix_box_state_text; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_state_text ON public.box_state USING btree (project_id, text_fold) WHERE (text_fold IS NOT NULL);


--
-- Name: ix_box_state_text_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_state_text_key ON public.box_state USING btree (project_id, text_key) WHERE (text_key IS NOT NULL);


--
-- Name: ix_box_texts_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_texts_project_id ON public.box_texts USING btree (project_id);


--
-- Name: ix_box_texts_readings; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_texts_readings ON public.box_texts USING btree (project_id, box_key) WHERE (reader <> 'vote'::text);


--
-- Name: ix_box_texts_vote; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_box_texts_vote ON public.box_texts USING btree (project_id, vote_id) WHERE (vote_id IS NOT NULL);


--
-- Name: ix_calendar_events_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_calendar_events_date ON public.calendar_events USING btree (project_id, start_date) WHERE (start_date IS NOT NULL);


--
-- Name: ix_calendar_events_instances; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_calendar_events_instances ON public.calendar_events USING btree (source_key, recurring_event_id) WHERE (recurring_event_id IS NOT NULL);


--
-- Name: ix_calendar_events_person_entity_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_calendar_events_person_entity_key ON public.calendar_events USING btree (person_entity_key) WHERE (person_entity_key IS NOT NULL);


--
-- Name: ix_calendar_events_recurring; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_calendar_events_recurring ON public.calendar_events USING btree (project_id, calendar_event_key) WHERE (recurrence IS NOT NULL);


--
-- Name: ix_calendar_events_start; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_calendar_events_start ON public.calendar_events USING btree (project_id, start_at);


--
-- Name: ix_calendar_matches_event_entity_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_calendar_matches_event_entity_key ON public.calendar_matches USING btree (event_entity_key);


--
-- Name: ix_claims_dup_verdict; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_claims_dup_verdict ON public.claims USING btree (project_id, claim_id DESC) WHERE (kind = 'duplicate_verdict'::text);


--
-- Name: ix_claims_entity; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_claims_entity ON public.claims USING btree (subject_entity_key, claim_id) WHERE (subject_entity_key IS NOT NULL);


--
-- Name: ix_claims_entity_fields; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_claims_entity_fields ON public.claims USING btree (subject_entity_key, claim_id) WHERE ((subject_kind = 'entity'::text) AND (kind <> ALL (ARRAY['member_added'::text, 'member_removed'::text])));


--
-- Name: ix_claims_exclusion_rule; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_claims_exclusion_rule ON public.claims USING btree (((payload ->> 'rule_id'::text))) WHERE (kind = ANY (ARRAY['exclusion_forced'::text, 'exclusion_released'::text]));


--
-- Name: ix_claims_face_confirmed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_claims_face_confirmed ON public.claims USING btree (project_id, added_xid, claim_id) WHERE (kind = 'face_confirmed'::text);


--
-- Name: ix_claims_mark_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_claims_mark_photo ON public.claims USING btree (photo_key, claim_id) WHERE (kind = ANY (ARRAY['favourite_set'::text, 'archived_set'::text]));


--
-- Name: ix_claims_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_claims_photo ON public.claims USING btree (photo_key, claim_id) WHERE (photo_key IS NOT NULL);


--
-- Name: ix_claims_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_claims_project_id ON public.claims USING btree (project_id);


--
-- Name: ix_class_opinions_import_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_class_opinions_import_id ON public.class_opinions USING btree (import_id) WHERE (import_id IS NOT NULL);


--
-- Name: ix_class_opinions_op; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_class_opinions_op ON public.class_opinions USING btree (op_id, item_key) WHERE (op_id IS NOT NULL);


--
-- Name: ix_class_opinions_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_class_opinions_project_id ON public.class_opinions USING btree (project_id);


--
-- Name: ix_class_opinions_proposed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_class_opinions_proposed ON public.class_opinions USING btree (project_id, proposed_class) WHERE (outcome = 'new_class_pending'::text);


--
-- Name: ix_class_opinions_raw_label; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_class_opinions_raw_label ON public.class_opinions USING btree (project_id, raw_label) WHERE (raw_label IS NOT NULL);


--
-- Name: ix_cluster_activation_events_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_activation_events_project_id ON public.cluster_activation_events USING btree (project_id);


--
-- Name: ix_cluster_activations_pending_partition_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_activations_pending_partition_id ON public.cluster_activations USING btree (pending_partition_id) WHERE (pending_partition_id IS NOT NULL);


--
-- Name: ix_cluster_activations_serving_partition_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_activations_serving_partition_id ON public.cluster_activations USING btree (serving_partition_id);


--
-- Name: ix_cluster_calibrations_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_calibrations_project_id ON public.cluster_calibrations USING btree (project_id);


--
-- Name: ix_cluster_identities_first_partition_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_identities_first_partition_id ON public.cluster_identities USING btree (first_partition_id) WHERE (first_partition_id IS NOT NULL);


--
-- Name: ix_cluster_identities_last_partition_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_identities_last_partition_id ON public.cluster_identities USING btree (last_partition_id) WHERE (last_partition_id IS NOT NULL);


--
-- Name: ix_cluster_identities_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_identities_project_id ON public.cluster_identities USING btree (project_id);


--
-- Name: ix_cluster_memberships_cluster; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_memberships_cluster ON public.cluster_memberships USING btree (partition_id, cluster_uid, score DESC NULLS LAST, subject_key DESC);


--
-- Name: ix_cluster_memberships_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_memberships_score ON public.cluster_memberships USING btree (partition_id, score, subject_key);


--
-- Name: ix_cluster_partitions_calibration_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_partitions_calibration_id ON public.cluster_partitions USING btree (calibration_id) WHERE (calibration_id IS NOT NULL);


--
-- Name: ix_cluster_partitions_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_partitions_job_id ON public.cluster_partitions USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_cluster_partitions_parent_partition_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_partitions_parent_partition_id ON public.cluster_partitions USING btree (parent_partition_id) WHERE (parent_partition_id IS NOT NULL);


--
-- Name: ix_cluster_partitions_profile_config_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_partitions_profile_config_id ON public.cluster_partitions USING btree (profile_config_id) WHERE (profile_config_id IS NOT NULL);


--
-- Name: ix_cluster_partitions_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_partitions_recent ON public.cluster_partitions USING btree (project_id, target, level, created_at DESC);


--
-- Name: ix_combine_runs_target_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_combine_runs_target_project_id ON public.combine_runs USING btree (target_project_id);


--
-- Name: ix_combine_sources_source_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_combine_sources_source_project_id ON public.combine_sources USING btree (source_project_id) WHERE (source_project_id IS NOT NULL);


--
-- Name: ix_config_activation_events_axis; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_config_activation_events_axis ON public.config_activation_events USING btree (project_id, axis, id DESC);


--
-- Name: ix_config_activations_config_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_config_activations_config_id ON public.config_activations USING btree (config_id);


--
-- Name: ix_config_documents_cloned_from_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_config_documents_cloned_from_id ON public.config_documents USING btree (cloned_from_id) WHERE (cloned_from_id IS NOT NULL);


--
-- Name: ix_dataset_export_photos_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_export_photos_photo_key ON public.dataset_export_photos USING btree (photo_key);


--
-- Name: ix_dataset_export_photos_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_export_photos_project_id ON public.dataset_export_photos USING btree (project_id);


--
-- Name: ix_dataset_exports_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_exports_job_id ON public.dataset_exports USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_dataset_exports_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_exports_project_id ON public.dataset_exports USING btree (project_id);


--
-- Name: ix_dataset_import_images_pending; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_import_images_pending ON public.dataset_import_images USING btree (import_id) WHERE (status = 'pending'::text);


--
-- Name: ix_dataset_import_images_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_import_images_photo_key ON public.dataset_import_images USING btree (photo_key) WHERE (photo_key IS NOT NULL);


--
-- Name: ix_dataset_imports_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_imports_project_id ON public.dataset_imports USING btree (project_id);


--
-- Name: ix_dataset_imports_undo_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_imports_undo_job_id ON public.dataset_imports USING btree (undo_job_id) WHERE (undo_job_id IS NOT NULL);


--
-- Name: ix_dataset_imports_upload_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_imports_upload_id ON public.dataset_imports USING btree (upload_id) WHERE (upload_id IS NOT NULL);


--
-- Name: ix_dataset_uploads_extract_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_uploads_extract_job_id ON public.dataset_uploads USING btree (extract_job_id) WHERE (extract_job_id IS NOT NULL);


--
-- Name: ix_dataset_uploads_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_uploads_project_id ON public.dataset_uploads USING btree (project_id);


--
-- Name: ix_detections_blur; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_detections_blur ON public.detections USING btree (project_id, analyser_id, blur_lap_ratio, item_key);


--
-- Name: ix_detections_class_name; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_detections_class_name ON public.detections USING btree (project_id, analyser_id, class_name, item_key);


--
-- Name: ix_detections_confidence; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_detections_confidence ON public.detections USING btree (project_id, analyser_id, confidence DESC NULLS LAST, item_key DESC);


--
-- Name: ix_detections_exposure; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_detections_exposure ON public.detections USING btree (project_id, analyser_id, GREATEST(exposure_dark, exposure_bright), item_key);


--
-- Name: ix_detections_import_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_detections_import_id ON public.detections USING btree (import_id) WHERE (import_id IS NOT NULL);


--
-- Name: ix_detections_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_detections_photo_key ON public.detections USING btree (photo_key);


--
-- Name: ix_detections_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_detections_project_id ON public.detections USING btree (project_id);


--
-- Name: ix_detections_sharpness; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_detections_sharpness ON public.detections USING btree (project_id, analyser_id, blur_lap_var, item_key);


--
-- Name: ix_embedding_evaluation_runs_baseline_space_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_embedding_evaluation_runs_baseline_space_id ON public.embedding_evaluation_runs USING btree (baseline_space_id);


--
-- Name: ix_embedding_evaluation_runs_candidate_space_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_embedding_evaluation_runs_candidate_space_id ON public.embedding_evaluation_runs USING btree (candidate_space_id);


--
-- Name: ix_embedding_evaluation_runs_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_embedding_evaluation_runs_job_id ON public.embedding_evaluation_runs USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_embedding_evaluation_runs_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_embedding_evaluation_runs_project_id ON public.embedding_evaluation_runs USING btree (project_id);


--
-- Name: ix_embedding_reindex_runs_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_embedding_reindex_runs_project_id ON public.embedding_reindex_runs USING btree (project_id);


--
-- Name: ix_embedding_reindex_runs_relist; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_embedding_reindex_runs_relist ON public.embedding_reindex_runs USING btree (space_id, id DESC) WHERE (mode = 'relist'::text);


--
-- Name: ix_embedding_reindex_runs_space_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_embedding_reindex_runs_space_id ON public.embedding_reindex_runs USING btree (space_id);


--
-- Name: ix_embedding_spaces_built_by_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_embedding_spaces_built_by_job_id ON public.embedding_spaces USING btree (built_by_job_id) WHERE (built_by_job_id IS NOT NULL);


--
-- Name: ix_entities_cluster_uid; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entities_cluster_uid ON public.entities USING btree (cluster_uid) WHERE (cluster_uid IS NOT NULL);


--
-- Name: ix_entity_edges_subject; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_edges_subject ON public.entity_edges USING btree (project_id, subject_kind, subject_key);


--
-- Name: ix_entity_relations_dst; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_relations_dst ON public.entity_relations USING btree (dst_key, relation, last_at DESC);


--
-- Name: ix_entity_relations_src; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_relations_src ON public.entity_relations USING btree (project_id, relation, src_key, last_at DESC);


--
-- Name: ix_entity_relations_support; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_relations_support ON public.entity_relations USING gin (project_id, relation, support);


--
-- Name: ix_entity_state_cover_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_state_cover_photo_key ON public.entity_state USING btree (cover_photo_key) WHERE (cover_photo_key IS NOT NULL);


--
-- Name: ix_entity_state_list; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_state_list ON public.entity_state USING btree (project_id, kind, member_count DESC, entity_key);


--
-- Name: ix_entity_state_parent_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_state_parent_key ON public.entity_state USING btree (parent_key) WHERE (parent_key IS NOT NULL);


--
-- Name: ix_entity_state_words; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_state_words ON public.entity_state USING gin (to_tsvector('public.op_simple'::regconfig, ((((COALESCE(name, ''::text) || ' '::text) || COALESCE(description, ''::text)) || ' '::text) || COALESCE(note, ''::text)))) WHERE (kind = ANY (ARRAY['event'::text, 'trip'::text, 'album'::text, 'memory'::text]));


--
-- Name: ix_erased_originals_quarantine; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_erased_originals_quarantine ON public.erased_originals USING btree (project_id, quarantined_at DESC) WHERE (quarantine_key IS NOT NULL);


--
-- Name: ix_erased_originals_refused; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_erased_originals_refused ON public.erased_originals USING btree (project_id, erased_at DESC) WHERE ((source_key IS NOT NULL) AND (quarantine_key IS NULL));


--
-- Name: ix_erasure_jobs_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_erasure_jobs_job_id ON public.erasure_jobs USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_erasure_jobs_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_erasure_jobs_project_id ON public.erasure_jobs USING btree (project_id);


--
-- Name: ix_event_details_parent_trip_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_event_details_parent_trip_key ON public.event_details USING btree (parent_trip_key) WHERE (parent_trip_key IS NOT NULL);


--
-- Name: ix_event_details_range; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_event_details_range ON public.event_details USING btree (project_id, start_local DESC, entity_key DESC);


--
-- Name: ix_event_meanings_meaning; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_event_meanings_meaning ON public.event_meanings USING btree (meaning_entity_key);


--
-- Name: ix_event_meanings_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_event_meanings_project_id ON public.event_meanings USING btree (project_id);


--
-- Name: ix_events_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_events_created ON public.events USING btree (created_at);


--
-- Name: ix_events_cursor; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_events_cursor ON public.events USING btree (project_id, xid, id);


--
-- Name: ix_events_cursor_global; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_events_cursor_global ON public.events USING btree (xid, id) WHERE (project_id IS NULL);


--
-- Name: ix_events_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_events_job_id ON public.events USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_exclusion_audit_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_exclusion_audit_project_id ON public.exclusion_audit USING btree (project_id);


--
-- Name: ix_exclusion_audit_rule; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_exclusion_audit_rule ON public.exclusion_audit USING btree (rule_key, run_at DESC, audit_key DESC);


--
-- Name: ix_exclusion_candidates_face_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_exclusion_candidates_face_key ON public.exclusion_candidates USING btree (face_key) WHERE (face_key IS NOT NULL);


--
-- Name: ix_exclusion_candidates_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_exclusion_candidates_photo ON public.exclusion_candidates USING btree (photo_key);


--
-- Name: ix_exclusion_candidates_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_exclusion_candidates_project_id ON public.exclusion_candidates USING btree (project_id);


--
-- Name: ix_exclusion_candidates_review; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_exclusion_candidates_review ON public.exclusion_candidates USING btree (rule_key, score DESC, candidate_key);


--
-- Name: ix_face_state_person_entity_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_face_state_person_entity_key ON public.face_state USING btree (person_entity_key) WHERE (person_entity_key IS NOT NULL);


--
-- Name: ix_face_state_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_face_state_project_id ON public.face_state USING btree (project_id);


--
-- Name: ix_face_state_review; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_face_state_review ON public.face_state USING btree (project_id, person_entity_key, face_key) WHERE (person_state = 'suggested'::text);


--
-- Name: ix_faces_person_item_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_faces_person_item_key ON public.faces USING btree (person_item_key) WHERE (person_item_key IS NOT NULL);


--
-- Name: ix_faces_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_faces_photo_key ON public.faces USING btree (photo_key);


--
-- Name: ix_faces_project_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_faces_project_key ON public.faces USING btree (project_id, face_key);


--
-- Name: ix_faces_video_frame_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_faces_video_frame_key ON public.faces USING btree (video_frame_key) WHERE (video_frame_key IS NOT NULL);


--
-- Name: ix_faces_video_track; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_faces_video_track ON public.faces USING btree (photo_key, track_no) WHERE (track_no IS NOT NULL);


--
-- Name: ix_featured_log_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_featured_log_photo ON public.featured_log USING btree (photo_key);


--
-- Name: ix_following_alert_sightings_track; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_following_alert_sightings_track ON public.following_alert_sightings USING btree (photo_key, track_no);


--
-- Name: ix_following_alerts_cover_still_box_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_following_alerts_cover_still_box_key ON public.following_alerts USING btree (cover_still_box_key) WHERE (cover_still_box_key IS NOT NULL);


--
-- Name: ix_following_alerts_open; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_following_alerts_open ON public.following_alerts USING btree (project_id, last_utc DESC, alert_key DESC) WHERE (state = 'open'::text);


--
-- Name: ix_following_alerts_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_following_alerts_recent ON public.following_alerts USING btree (project_id, last_utc DESC, alert_key DESC);


--
-- Name: ix_following_alerts_text; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_following_alerts_text ON public.following_alerts USING btree (project_id, updated_at) WHERE (identity_kind = 'text'::text);


--
-- Name: ix_geo_country_shapes_box; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_geo_country_shapes_box ON public.geo_country_shapes USING gist (box(outline));


--
-- Name: ix_geo_places_admin1; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_geo_places_admin1 ON public.geo_places USING btree (country_code, admin1_code, geonames_id);


--
-- Name: ix_geo_places_point; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_geo_places_point ON public.geo_places USING gist (point(lon, lat));


--
-- Name: ix_geo_points_point; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_geo_points_point ON public.geo_points USING gist (point(lon, lat));


--
-- Name: ix_gpu_reservations_holder_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_gpu_reservations_holder_job_id ON public.gpu_reservations USING btree (holder_job_id);


--
-- Name: ix_group_details_list; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_group_details_list ON public.group_details USING btree (project_id, n_days DESC, entity_key DESC);


--
-- Name: ix_holdout_freezes_near_dup_image_run_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_holdout_freezes_near_dup_image_run_id ON public.holdout_freezes USING btree (near_dup_image_run_id) WHERE (near_dup_image_run_id IS NOT NULL);


--
-- Name: ix_holdout_freezes_near_dup_item_run_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_holdout_freezes_near_dup_item_run_id ON public.holdout_freezes USING btree (near_dup_item_run_id) WHERE (near_dup_item_run_id IS NOT NULL);


--
-- Name: ix_holdout_freezes_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_holdout_freezes_project_id ON public.holdout_freezes USING btree (project_id);


--
-- Name: ix_holdout_near_dup_moves_freeze_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_holdout_near_dup_moves_freeze_id ON public.holdout_near_dup_moves USING btree (freeze_id) WHERE (freeze_id IS NOT NULL);


--
-- Name: ix_holdout_near_dup_moves_run_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_holdout_near_dup_moves_run_id ON public.holdout_near_dup_moves USING btree (run_id) WHERE (run_id IS NOT NULL);


--
-- Name: ix_ingest_source_files_failed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_ingest_source_files_failed ON public.ingest_source_files USING btree (source_id, updated_at DESC, file_key) WHERE (status = 'failed'::text);


--
-- Name: ix_ingest_source_files_image; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_ingest_source_files_image ON public.ingest_source_files USING btree (source_id, image_id);


--
-- Name: ix_ingest_source_files_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_ingest_source_files_job_id ON public.ingest_source_files USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_ingest_source_files_pending; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_ingest_source_files_pending ON public.ingest_source_files USING btree (source_id, enqueued_at) WHERE (status = 'pending'::text);


--
-- Name: ix_item_notes_import_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_notes_import_id ON public.item_notes USING btree (import_id) WHERE (import_id IS NOT NULL);


--
-- Name: ix_item_notes_item_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_notes_item_key ON public.item_notes USING btree (item_key);


--
-- Name: ix_item_notes_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_notes_project_id ON public.item_notes USING btree (project_id);


--
-- Name: ix_item_projections_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_projections_project_id ON public.item_projections USING btree (project_id);


--
-- Name: ix_item_region_results_gate_skip; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_region_results_gate_skip ON public.item_region_results USING btree (project_id, item_key) WHERE (gate_skip IS NOT NULL);


--
-- Name: ix_item_region_results_pending; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_region_results_pending ON public.item_region_results USING btree (project_id, item_key) WHERE (status = ANY (ARRAY['pending_detection'::text, 'pending_verification'::text]));


--
-- Name: ix_item_region_results_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_region_results_project_id ON public.item_region_results USING btree (project_id);


--
-- Name: ix_item_scores_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_scores_project_id ON public.item_scores USING btree (project_id);


--
-- Name: ix_item_scores_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_scores_score ON public.item_scores USING btree (project_id, kind, score DESC, item_key DESC);


--
-- Name: ix_item_state_adoptable; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_adoptable ON public.item_state USING btree (project_id, detector_class_name) WHERE ((detector_class_name IS NOT NULL) AND (class_id IS NULL) AND (NOT class_validated) AND (NOT excluded) AND (NOT holdout));


--
-- Name: ix_item_state_audit_report; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_audit_report ON public.item_state USING btree (project_id, item_key) WHERE (audit_sample AND class_validated AND (audit_outcome IS NOT NULL) AND (detector_class_name IS NOT NULL));


--
-- Name: ix_item_state_class_confidence; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_class_confidence ON public.item_state USING btree (project_id, class_confidence, crop_id) WHERE (class_confidence IS NOT NULL);


--
-- Name: ix_item_state_class_confidence_missing; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_class_confidence_missing ON public.item_state USING btree (project_id, crop_id) WHERE (class_confidence IS NULL);


--
-- Name: ix_item_state_class_op; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_class_op ON public.item_state USING btree (class_op_id) WHERE (class_op_id IS NOT NULL);


--
-- Name: ix_item_state_class_updated; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_class_updated ON public.item_state USING btree (project_id, class_id, class_validated, updated_at DESC, crop_id DESC);


--
-- Name: ix_item_state_detector; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_detector ON public.item_state USING btree (project_id, detector_analyser_id) WHERE (detector_analyser_id IS NOT NULL);


--
-- Name: ix_item_state_detector_class; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_detector_class ON public.item_state USING btree (project_id, detector_class_name, crop_id) WHERE (detector_class_name IS NOT NULL);


--
-- Name: ix_item_state_detector_class_missing; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_detector_class_missing ON public.item_state USING btree (project_id, crop_id) WHERE (detector_class_name IS NULL);


--
-- Name: ix_item_state_detector_confidence; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_detector_confidence ON public.item_state USING btree (project_id, detector_confidence DESC, item_key);


--
-- Name: ix_item_state_detector_confidence_missing; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_detector_confidence_missing ON public.item_state USING btree (project_id, item_key) WHERE (detector_confidence IS NULL);


--
-- Name: ix_item_state_excluded_reason; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_excluded_reason ON public.item_state USING btree (project_id, excluded_reason, updated_at DESC, crop_id DESC) WHERE excluded;


--
-- Name: ix_item_state_held_back; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_held_back ON public.item_state USING btree (project_id, class_source, class_confidence) INCLUDE (class_id, excluded, review_dismissed_at, holdout, audit_sample, class_validated) WHERE (excluded OR (review_dismissed_at IS NOT NULL) OR holdout OR audit_sample OR class_validated);


--
-- Name: ix_item_state_photo_rank; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_photo_rank ON public.item_state USING btree (photo_key, rank, crop_id);


--
-- Name: ix_item_state_project_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_project_key ON public.item_state USING btree (project_id, item_key);


--
-- Name: ix_item_state_region_rejected; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_region_rejected ON public.item_state USING btree (project_id, item_key) WHERE ((region_rejected_count >= 1) AND (NOT excluded) AND (NOT region_validated));


--
-- Name: ix_item_state_review_confidence; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_review_confidence ON public.item_state USING btree (project_id, class_confidence, crop_id) WHERE ((NOT class_validated) AND (NOT excluded) AND (review_dismissed_at IS NULL));


--
-- Name: ix_item_state_updated; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_item_state_updated ON public.item_state USING btree (project_id, updated_at DESC, crop_id DESC);


--
-- Name: ix_items_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_items_created ON public.items USING btree (project_id, created_at DESC, crop_id DESC);


--
-- Name: ix_items_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_items_photo_key ON public.items USING btree (photo_key);


--
-- Name: ix_items_sort_area; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_items_sort_area ON public.items USING btree (project_id, sort_area, crop_id);


--
-- Name: ix_items_sort_rank; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_items_sort_rank ON public.items USING btree (project_id, sort_rank, crop_id);


--
-- Name: ix_jobs_active; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_active ON public.jobs USING btree (kind) WHERE (status = ANY (ARRAY['cancelling'::text, 'paused'::text, 'queued'::text, 'running'::text]));


--
-- Name: ix_jobs_finished_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_finished_at ON public.jobs USING btree (finished_at);


--
-- Name: ix_jobs_interrupted; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_interrupted ON public.jobs USING btree (updated_at) WHERE ((status = 'interrupted'::text) AND auto_resume);


--
-- Name: ix_jobs_live; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_live ON public.jobs USING btree (status) WHERE (status = ANY (ARRAY['running'::text, 'cancelling'::text]));


--
-- Name: ix_jobs_open; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_open ON public.jobs USING btree (kind, status) INCLUDE (queued_at) WHERE (status = ANY (ARRAY['queued'::text, 'running'::text, 'paused'::text, 'interrupted'::text]));


--
-- Name: ix_jobs_parent_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_parent_job_id ON public.jobs USING btree (parent_job_id) WHERE (parent_job_id IS NOT NULL);


--
-- Name: ix_jobs_paused; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_paused ON public.jobs USING btree (updated_at) WHERE (status = 'paused'::text);


--
-- Name: ix_jobs_project_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_project_recent ON public.jobs USING btree (project_id, kind, created_at DESC);


--
-- Name: ix_jobs_queued; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_queued ON public.jobs USING btree (queued_at) WHERE (status = 'queued'::text);


--
-- Name: ix_jobs_result_age; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_result_age ON public.jobs USING btree (kind, finished_at) WHERE (result IS NOT NULL);


--
-- Name: ix_label_operations_dataset_import_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_label_operations_dataset_import_id ON public.label_operations USING btree (dataset_import_id) WHERE (dataset_import_id IS NOT NULL);


--
-- Name: ix_label_operations_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_label_operations_job_id ON public.label_operations USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_label_operations_project_kind; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_label_operations_project_kind ON public.label_operations USING btree (project_id, kind);


--
-- Name: ix_label_operations_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_label_operations_recent ON public.label_operations USING btree (project_id, created_at DESC, id DESC);


--
-- Name: ix_library_health_closed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_health_closed ON public.library_health_findings USING btree (project_id, finding_key DESC) WHERE ((dismissed_at IS NOT NULL) OR (resolved_at IS NOT NULL));


--
-- Name: ix_library_health_findings_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_health_findings_job_id ON public.library_health_findings USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_library_health_findings_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_health_findings_photo_key ON public.library_health_findings USING btree (photo_key) WHERE (photo_key IS NOT NULL);


--
-- Name: ix_library_health_open; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_health_open ON public.library_health_findings USING btree (project_id, finding_key DESC) WHERE ((dismissed_at IS NULL) AND (resolved_at IS NULL));


--
-- Name: ix_library_import_items_entity_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_import_items_entity_key ON public.library_import_items USING btree (entity_key) WHERE (entity_key IS NOT NULL);


--
-- Name: ix_library_import_items_op; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_import_items_op ON public.library_import_items USING btree (project_id, op_id) WHERE (op_id IS NOT NULL);


--
-- Name: ix_library_import_items_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_import_items_photo_key ON public.library_import_items USING btree (photo_key) WHERE (photo_key IS NOT NULL);


--
-- Name: ix_library_import_items_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_import_items_recent ON public.library_import_items USING btree (project_id, imported_at, source_kind, subject_kind, source_ref);


--
-- Name: ix_library_videos_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_videos_recent ON public.library_videos USING btree (project_id, video_key DESC);


--
-- Name: ix_library_videos_size; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_videos_size ON public.library_videos USING btree (project_id, size_bytes DESC);


--
-- Name: ix_library_videos_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_videos_time ON public.library_videos USING btree (project_id, start_utc, video_key) WHERE (start_utc IS NOT NULL);


--
-- Name: ix_meaning_details_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_meaning_details_project_id ON public.meaning_details USING btree (project_id);


--
-- Name: ix_meaning_keep_out_entity_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_meaning_keep_out_entity_key ON public.meaning_keep_out USING btree (entity_key);


--
-- Name: ix_meaning_keep_out_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_meaning_keep_out_project_id ON public.meaning_keep_out USING btree (project_id);


--
-- Name: ix_media_track_points_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_media_track_points_project_id ON public.media_track_points USING btree (project_id);


--
-- Name: ix_media_track_points_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_media_track_points_time ON public.media_track_points USING btree (track_key, t_utc);


--
-- Name: ix_media_tracks_span; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_media_tracks_span ON public.media_tracks USING gist (tstzrange(start_utc, end_utc, '[]'::text));


--
-- Name: ix_media_tracks_start; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_media_tracks_start ON public.media_tracks USING btree (project_id, start_utc DESC, track_key DESC);


--
-- Name: ix_media_tracks_trashed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_media_tracks_trashed ON public.media_tracks USING btree (project_id, trashed_at DESC, track_key DESC) WHERE (trashed_at IS NOT NULL);


--
-- Name: ix_media_tracks_video; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_media_tracks_video ON public.media_tracks USING btree (video_key);


--
-- Name: ix_membership_state_position; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_membership_state_position ON public.membership_state USING btree (entity_key, "position", subject_key) WHERE (subject_kind = 'photo'::text);


--
-- Name: ix_membership_state_subject; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_membership_state_subject ON public.membership_state USING btree (project_id, subject_kind, subject_key);


--
-- Name: ix_membership_state_weight; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_membership_state_weight ON public.membership_state USING btree (entity_key, weight DESC, subject_key) WHERE (subject_kind = 'photo'::text);


--
-- Name: ix_memory_chapters_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_memory_chapters_project_id ON public.memory_chapters USING btree (project_id);


--
-- Name: ix_memory_details_event; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_memory_details_event ON public.memory_details USING btree (event_entity_key) WHERE (event_entity_key IS NOT NULL);


--
-- Name: ix_memory_details_period; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_memory_details_period ON public.memory_details USING btree (project_id, period_start DESC, entity_key DESC);


--
-- Name: ix_memory_member_details_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_memory_member_details_photo ON public.memory_member_details USING btree (photo_key);


--
-- Name: ix_memory_member_details_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_memory_member_details_project_id ON public.memory_member_details USING btree (project_id);


--
-- Name: ix_memory_surfaced_entity; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_memory_surfaced_entity ON public.memory_surfaced USING btree (entity_key, surfaced_on DESC);


--
-- Name: ix_memory_timelines_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_memory_timelines_project_id ON public.memory_timelines USING btree (project_id);


--
-- Name: ix_memory_title_drafts_device_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_memory_title_drafts_device_key ON public.memory_title_drafts USING btree (device_key) WHERE (device_key IS NOT NULL);


--
-- Name: ix_memory_title_drafts_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_memory_title_drafts_project_id ON public.memory_title_drafts USING btree (project_id);


--
-- Name: ix_model_engines_build_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_model_engines_build_job_id ON public.model_engines USING btree (build_job_id) WHERE (build_job_id IS NOT NULL);


--
-- Name: ix_model_engines_model_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_model_engines_model_id ON public.model_engines USING btree (model_id);


--
-- Name: ix_model_shares_consumer_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_model_shares_consumer_project_id ON public.model_shares USING btree (consumer_project_id);


--
-- Name: ix_models_training_run_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_models_training_run_id ON public.models USING btree (training_run_id) WHERE (training_run_id IS NOT NULL);


--
-- Name: ix_motion_clips_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_motion_clips_project_id ON public.motion_clips USING btree (project_id);


--
-- Name: ix_near_dup_edges_b; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_edges_b ON public.near_dup_edges USING btree (project_id, level, space, b_id);


--
-- Name: ix_near_dup_groups_auto_top_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_groups_auto_top_key ON public.near_dup_groups USING btree (auto_top_key) WHERE (auto_top_key IS NOT NULL);


--
-- Name: ix_near_dup_groups_lineage; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_groups_lineage ON public.near_dup_groups USING btree (lineage_id);


--
-- Name: ix_near_dup_groups_run; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_groups_run ON public.near_dup_groups USING btree (run_id, purpose, member_count DESC, lineage_id);


--
-- Name: ix_near_dup_members_group; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_members_group ON public.near_dup_members USING btree (group_id);


--
-- Name: ix_near_dup_pending_age; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_pending_age ON public.near_dup_pending USING btree (project_id, level, enqueued_at);


--
-- Name: ix_near_dup_pending_claimed_by_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_pending_claimed_by_job_id ON public.near_dup_pending USING btree (claimed_by_job_id) WHERE (claimed_by_job_id IS NOT NULL);


--
-- Name: ix_near_dup_runs_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_runs_job_id ON public.near_dup_runs USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_near_dup_runs_parent_run_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_runs_parent_run_id ON public.near_dup_runs USING btree (parent_run_id) WHERE (parent_run_id IS NOT NULL);


--
-- Name: ix_near_dup_runs_profile_config_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_runs_profile_config_id ON public.near_dup_runs USING btree (profile_config_id) WHERE (profile_config_id IS NOT NULL);


--
-- Name: ix_near_dup_runs_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_runs_recent ON public.near_dup_runs USING btree (project_id, level, started_at DESC);


--
-- Name: ix_notification_outbox_due; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_notification_outbox_due ON public.notification_outbox USING btree (send_after) WHERE (sent_at IS NULL);


--
-- Name: ix_outbound_copies_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_outbound_copies_photo_key ON public.outbound_copies USING btree (photo_key);


--
-- Name: ix_outbound_copies_revision; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_outbound_copies_revision ON public.outbound_copies USING btree (project_id, privacy_revision, copy_key);


--
-- Name: ix_outbound_copies_used; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_outbound_copies_used ON public.outbound_copies USING btree (project_id, used_at, copy_key);


--
-- Name: ix_partition_clusters_cluster_uid; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_partition_clusters_cluster_uid ON public.partition_clusters USING btree (cluster_uid);


--
-- Name: ix_partner_shares_partner; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_partner_shares_partner ON public.partner_shares USING btree (partner_user_key);


--
-- Name: ix_passkeys_user; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_passkeys_user ON public.passkeys USING btree (user_key, created_at);


--
-- Name: ix_person_details_birthday; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_person_details_birthday ON public.person_details USING btree (project_id, birth_month, birth_day) WHERE (birth_month IS NOT NULL);


--
-- Name: ix_person_details_pinned; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_person_details_pinned ON public.person_details USING btree (project_id, pinned_at) WHERE (pinned_at IS NOT NULL);


--
-- Name: ix_person_details_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_person_details_project_id ON public.person_details USING btree (project_id);


--
-- Name: ix_person_links_other; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_person_links_other ON public.person_links USING btree (other_project_id, other_person_entity_id);


--
-- Name: ix_person_links_person; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_person_links_person ON public.person_links USING btree (project_id, person_entity_key);


--
-- Name: ix_person_links_person_entity_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_person_links_person_entity_key ON public.person_links USING btree (person_entity_key);


--
-- Name: ix_person_share_optouts_person_entity_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_person_share_optouts_person_entity_key ON public.person_share_optouts USING btree (person_entity_key);


--
-- Name: ix_phone_connect_codes_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_connect_codes_project_id ON public.phone_connect_codes USING btree (project_id);


--
-- Name: ix_phone_devices_seen; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_devices_seen ON public.phone_devices USING btree (project_id, last_seen_at DESC, device_key DESC);


--
-- Name: ix_phone_hints_device_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_hints_device_key ON public.phone_hints USING btree (device_key) WHERE (device_key IS NOT NULL);


--
-- Name: ix_phone_hints_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_hints_project_id ON public.phone_hints USING btree (project_id);


--
-- Name: ix_phone_sync_checkpoints_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_sync_checkpoints_project_id ON public.phone_sync_checkpoints USING btree (project_id);


--
-- Name: ix_phone_sync_marks_feed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_sync_marks_feed ON public.phone_sync_marks USING btree (project_id, kind, sync_xid, key1, key2);


--
-- Name: ix_phone_sync_marks_member_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_sync_marks_member_photo ON public.phone_sync_marks USING btree (project_id, key2) WHERE (kind = 3);


--
-- Name: ix_phone_sync_marks_pruned; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_sync_marks_pruned ON public.phone_sync_marks USING btree (project_id, sync_xid) WHERE deleted;


--
-- Name: ix_phone_uploads_device; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_uploads_device ON public.phone_uploads USING btree (project_id, device_key, state, updated_at DESC);


--
-- Name: ix_phone_uploads_device_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_uploads_device_key ON public.phone_uploads USING btree (device_key) WHERE (device_key IS NOT NULL);


--
-- Name: ix_phone_uploads_due; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_uploads_due ON public.phone_uploads USING btree (project_id, due_at, upload_key) WHERE (state = 'queued'::text);


--
-- Name: ix_phone_uploads_processing; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_uploads_processing ON public.phone_uploads USING btree (project_id, job_id) WHERE (state = 'processing'::text);


--
-- Name: ix_phone_uploads_waiting; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_phone_uploads_waiting ON public.phone_uploads USING btree (project_id, of_image_id) WHERE (state = 'waiting'::text);


--
-- Name: ix_photo_capture_camera; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_camera ON public.photo_capture USING btree (project_id, camera_make, camera_model) WHERE (camera_model IS NOT NULL);


--
-- Name: ix_photo_capture_camera_digest; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_camera_digest ON public.photo_capture USING btree (project_id, camera_digest, photo_key) WHERE (camera_digest IS NOT NULL);


--
-- Name: ix_photo_capture_location; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_location ON public.photo_capture USING gist (point(lon, lat)) WHERE (lat IS NOT NULL);


--
-- Name: ix_photo_capture_project_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_project_key ON public.photo_capture USING btree (project_id, photo_key);


--
-- Name: ix_photo_capture_serial; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_serial ON public.photo_capture USING btree (project_id, camera_serial) WHERE (camera_serial IS NOT NULL);


--
-- Name: ix_photo_capture_taken; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_taken ON public.photo_capture USING btree (project_id, taken_local DESC NULLS LAST, photo_key DESC);


--
-- Name: ix_photo_colours_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_colours_project_id ON public.photo_colours USING btree (project_id);


--
-- Name: ix_photo_colours_strength; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_colours_strength ON public.photo_colours USING btree (project_id, colour, strength DESC, photo_key DESC);


--
-- Name: ix_photo_counts_unlabeled; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_counts_unlabeled ON public.photo_counts USING btree (project_id, unlabeled DESC, photo_key DESC);


--
-- Name: ix_photo_derivatives_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_derivatives_project_id ON public.photo_derivatives USING btree (project_id);


--
-- Name: ix_photo_exclusions_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_exclusions_project_id ON public.photo_exclusions USING btree (project_id);


--
-- Name: ix_photo_exclusions_rule; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_exclusions_rule ON public.photo_exclusions USING btree (rule_key, decision);


--
-- Name: ix_photo_exposure_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_exposure_project_id ON public.photo_exposure USING btree (project_id);


--
-- Name: ix_photo_face_traits_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_face_traits_project_id ON public.photo_face_traits USING btree (project_id);


--
-- Name: ix_photo_face_traits_smiling; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_face_traits_smiling ON public.photo_face_traits USING btree (project_id, photo_key) WHERE (smiling_faces > 0);


--
-- Name: ix_photo_files_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_files_project_id ON public.photo_files USING btree (project_id);


--
-- Name: ix_photo_files_sha256; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_files_sha256 ON public.photo_files USING btree (project_id, content_sha256) WHERE (content_sha256 IS NOT NULL);


--
-- Name: ix_photo_focus_grids_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_focus_grids_project_id ON public.photo_focus_grids USING btree (project_id);


--
-- Name: ix_photo_places_filter; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_places_filter ON public.photo_places USING btree (project_id, country_code, admin1, geonames_id);


--
-- Name: ix_photo_places_point; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_places_point ON public.photo_places USING btree (project_id, point_gers_id) WHERE (point_gers_id IS NOT NULL);


--
-- Name: ix_photo_places_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_places_project_id ON public.photo_places USING btree (project_id);


--
-- Name: ix_photo_provenance_combine_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_provenance_combine_job_id ON public.photo_provenance USING btree (combine_job_id) WHERE (combine_job_id IS NOT NULL);


--
-- Name: ix_photo_provenance_import_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_provenance_import_id ON public.photo_provenance USING btree (import_id) WHERE (import_id IS NOT NULL);


--
-- Name: ix_photo_provenance_import_walk; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_provenance_import_walk ON public.photo_provenance USING btree (import_id, provenance_key) WHERE (import_id IS NOT NULL);


--
-- Name: ix_photo_provenance_origin; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_provenance_origin ON public.photo_provenance USING btree (origin_project_slug, origin_image_id) WHERE (origin_image_id IS NOT NULL);


--
-- Name: ix_photo_provenance_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_provenance_project_id ON public.photo_provenance USING btree (project_id);


--
-- Name: ix_photo_search_doc; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_search_doc ON public.photo_search USING gin (project_id, doc);


--
-- Name: ix_photo_search_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_search_project_id ON public.photo_search USING btree (project_id);


--
-- Name: ix_photo_signals_blur; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_signals_blur ON public.photo_signals USING btree (project_id, sharpness) WHERE (sharpness IS NOT NULL);


--
-- Name: ix_photo_signals_no_colours; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_signals_no_colours ON public.photo_signals USING btree (project_id, photo_key) WHERE (NOT colours_read);


--
-- Name: ix_photo_signals_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_signals_project_id ON public.photo_signals USING btree (project_id);


--
-- Name: ix_photo_state_added; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_added ON public.photo_state USING btree (project_id, photo_key DESC);


--
-- Name: ix_photo_state_favourite; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_favourite ON public.photo_state USING btree (project_id, taken_local DESC NULLS LAST, photo_key DESC) WHERE favourite;


--
-- Name: ix_photo_state_hidden_archived; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_hidden_archived ON public.photo_state USING btree (project_id, taken_local DESC NULLS LAST, photo_key DESC) WHERE (hidden OR archived);


--
-- Name: ix_photo_state_located_taken; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_located_taken ON public.photo_state USING btree (project_id, taken_local, photo_key) WHERE (lat IS NOT NULL);


--
-- Name: ix_photo_state_location; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_location ON public.photo_state USING gist (point(lon, lat)) WHERE (lat IS NOT NULL);


--
-- Name: ix_photo_state_locked; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_locked ON public.photo_state USING btree (project_id, taken_local DESC NULLS LAST, photo_key DESC) WHERE locked;


--
-- Name: ix_photo_state_taken; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_taken ON public.photo_state USING btree (project_id, taken_local DESC NULLS LAST, photo_key DESC);


--
-- Name: ix_photo_state_trashed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_trashed ON public.photo_state USING btree (project_id, trashed_at DESC, photo_key DESC) WHERE (trashed_at IS NOT NULL);


--
-- Name: ix_photo_state_videos; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_videos ON public.photo_state USING btree (project_id, taken_local DESC NULLS LAST, photo_key DESC) WHERE (media_kind = 'video'::text);


--
-- Name: ix_photos_added_xid; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_added_xid ON public.photos USING btree (project_id, added_xid, photo_key);


--
-- Name: ix_photos_checked; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_checked ON public.photos USING btree (project_id, checked_at NULLS FIRST, photo_key);


--
-- Name: ix_photos_created_brin; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_created_brin ON public.photos USING brin (created_at);


--
-- Name: ix_photos_ingest_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_ingest_job_id ON public.photos USING btree (ingest_job_id) WHERE (ingest_job_id IS NOT NULL);


--
-- Name: ix_photos_project_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_project_photo ON public.photos USING btree (project_id, photo_key);


--
-- Name: ix_photos_run_tag; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_run_tag ON public.photos USING btree (project_id, ingest_run_tag) WHERE (ingest_run_tag IS NOT NULL);


--
-- Name: ix_photos_source_identifier; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_source_identifier ON public.photos USING btree (project_id, source_identifier) WHERE (source_identifier IS NOT NULL);


--
-- Name: ix_photos_storage_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_storage_key ON public.photos USING btree (project_id, storage_key, photo_key);


--
-- Name: ix_photos_storage_key_c; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_storage_key_c ON public.photos USING btree (project_id, storage_key COLLATE "C", photo_key);


--
-- Name: ix_photos_uploaded; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photos_uploaded ON public.photos USING btree (project_id, photo_key) WHERE starts_with(storage_key, 'store/'::text);


--
-- Name: ix_place_details_kind; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_place_details_kind ON public.place_details USING btree (project_id, place_kind, entity_key);


--
-- Name: ix_print_documents_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_print_documents_job_id ON public.print_documents USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_print_documents_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_print_documents_recent ON public.print_documents USING btree (project_id, print_key DESC);


--
-- Name: ix_print_documents_source_entity_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_print_documents_source_entity_key ON public.print_documents USING btree (source_entity_key) WHERE (source_entity_key IS NOT NULL);


--
-- Name: ix_print_members_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_print_members_photo ON public.print_members USING btree (photo_key);


--
-- Name: ix_print_members_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_print_members_project_id ON public.print_members USING btree (project_id);


--
-- Name: ix_print_outputs_document; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_print_outputs_document ON public.print_outputs USING btree (print_key, output_key DESC);


--
-- Name: ix_print_outputs_file; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_print_outputs_file ON public.print_outputs USING btree (project_id, output_key) WHERE ((status = 'done'::text) AND (file_deleted_at IS NULL));


--
-- Name: ix_probe_predictions_entropy; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_probe_predictions_entropy ON public.probe_predictions USING btree (project_id, entropy, item_key);


--
-- Name: ix_probe_predictions_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_probe_predictions_project_id ON public.probe_predictions USING btree (project_id);


--
-- Name: ix_project_classes_name_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_project_classes_name_key ON public.project_classes USING btree (project_id, name_key);


--
-- Name: ix_project_members_user; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_project_members_user ON public.project_members USING btree (user_key, project_id);


--
-- Name: ix_projection_states_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_projection_states_job_id ON public.projection_states USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_projects_updated_at_slug; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_projects_updated_at_slug ON public.projects USING btree (updated_at DESC, slug DESC);


--
-- Name: ix_promotions_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_promotions_job_id ON public.promotions USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_promotions_model_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_promotions_model_id ON public.promotions USING btree (model_id);


--
-- Name: ix_promotions_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_promotions_project_id ON public.promotions USING btree (project_id);


--
-- Name: ix_region_boxes_import_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_region_boxes_import_id ON public.region_boxes USING btree (import_id) WHERE (import_id IS NOT NULL);


--
-- Name: ix_region_boxes_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_region_boxes_project_id ON public.region_boxes USING btree (project_id);


--
-- Name: ix_region_text_runs_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_region_text_runs_job_id ON public.region_text_runs USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_region_text_runs_profile_config_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_region_text_runs_profile_config_id ON public.region_text_runs USING btree (profile_config_id) WHERE (profile_config_id IS NOT NULL);


--
-- Name: ix_region_text_runs_project; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_region_text_runs_project ON public.region_text_runs USING btree (project_id, started_at DESC);


--
-- Name: ix_render_members_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_render_members_photo ON public.render_members USING btree (photo_key);


--
-- Name: ix_render_members_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_render_members_project_id ON public.render_members USING btree (project_id);


--
-- Name: ix_renders_file; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_renders_file ON public.renders USING btree (project_id, render_key) WHERE ((status = 'done'::text) AND (file_deleted_at IS NULL));


--
-- Name: ix_renders_job_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_renders_job_id ON public.renders USING btree (job_id) WHERE (job_id IS NOT NULL);


--
-- Name: ix_renders_memory; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_renders_memory ON public.renders USING btree (memory_entity_key, render_key DESC);


--
-- Name: ix_renders_music_track_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_renders_music_track_key ON public.renders USING btree (music_track_key) WHERE (music_track_key IS NOT NULL);


--
-- Name: ix_share_activity_author; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_activity_author ON public.share_activity USING btree (author_user_key) WHERE (author_user_key IS NOT NULL);


--
-- Name: ix_share_activity_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_activity_photo ON public.share_activity USING btree (photo_key) WHERE (photo_key IS NOT NULL);


--
-- Name: ix_share_activity_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_activity_project_id ON public.share_activity USING btree (project_id);


--
-- Name: ix_share_activity_share; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_activity_share ON public.share_activity USING btree (share_key, activity_key DESC);


--
-- Name: ix_share_contributions_contributor; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_contributions_contributor ON public.share_contributions USING btree (contributor_user_key) WHERE (contributor_user_key IS NOT NULL);


--
-- Name: ix_share_contributions_link; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_contributions_link ON public.share_contributions USING btree (link_key) WHERE (link_key IS NOT NULL);


--
-- Name: ix_share_contributions_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_contributions_photo_key ON public.share_contributions USING btree (photo_key);


--
-- Name: ix_share_contributions_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_contributions_project_id ON public.share_contributions USING btree (project_id);


--
-- Name: ix_share_grant_exits_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_grant_exits_project_id ON public.share_grant_exits USING btree (project_id);


--
-- Name: ix_share_grants_created_by; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_grants_created_by ON public.share_grants USING btree (created_by_user_key) WHERE (created_by_user_key IS NOT NULL);


--
-- Name: ix_share_grants_group; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_grants_group ON public.share_grants USING btree (grantee_group_key) WHERE (grantee_group_key IS NOT NULL);


--
-- Name: ix_share_grants_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_grants_project_id ON public.share_grants USING btree (project_id);


--
-- Name: ix_share_grants_share; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_grants_share ON public.share_grants USING btree (share_key);


--
-- Name: ix_share_grants_user; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_grants_user ON public.share_grants USING btree (grantee_user_key) WHERE (grantee_user_key IS NOT NULL);


--
-- Name: ix_share_link_photos_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_link_photos_photo_key ON public.share_link_photos USING btree (photo_key);


--
-- Name: ix_share_link_photos_position; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_link_photos_position ON public.share_link_photos USING btree (link_key, "position");


--
-- Name: ix_share_link_photos_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_link_photos_project_id ON public.share_link_photos USING btree (project_id);


--
-- Name: ix_share_link_sessions_expires; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_link_sessions_expires ON public.share_link_sessions USING btree (expires_at);


--
-- Name: ix_share_link_sessions_link_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_link_sessions_link_key ON public.share_link_sessions USING btree (link_key);


--
-- Name: ix_share_link_sessions_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_link_sessions_project_id ON public.share_link_sessions USING btree (project_id);


--
-- Name: ix_share_links_created_by; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_links_created_by ON public.share_links USING btree (created_by_user_key) WHERE (created_by_user_key IS NOT NULL);


--
-- Name: ix_share_links_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_links_recent ON public.share_links USING btree (project_id, link_key DESC);


--
-- Name: ix_share_links_share; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_share_links_share ON public.share_links USING btree (share_key) WHERE (share_key IS NOT NULL);


--
-- Name: ix_smart_album_overrides_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_smart_album_overrides_photo ON public.smart_album_overrides USING btree (photo_key);


--
-- Name: ix_smart_album_overrides_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_smart_album_overrides_project_id ON public.smart_album_overrides USING btree (project_id);


--
-- Name: ix_smart_albums_calendar_event_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_smart_albums_calendar_event_key ON public.smart_albums USING btree (calendar_event_key) WHERE (calendar_event_key IS NOT NULL);


--
-- Name: ix_smart_albums_state; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_smart_albums_state ON public.smart_albums USING btree (project_id, state, smart_album_key DESC);


--
-- Name: ix_still_box_texts_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_still_box_texts_project_id ON public.still_box_texts USING btree (project_id);


--
-- Name: ix_still_box_texts_read; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_still_box_texts_read ON public.still_box_texts USING btree (project_id, read_at);


--
-- Name: ix_stream_worker_claims_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_stream_worker_claims_project_id ON public.stream_worker_claims USING btree (project_id);


--
-- Name: ix_sum_cluster_card_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_sum_cluster_card_project_id ON public.sum_cluster_card USING btree (project_id);


--
-- Name: ix_sum_cluster_class_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_sum_cluster_class_project_id ON public.sum_cluster_class USING btree (project_id);


--
-- Name: ix_sum_cluster_det; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_sum_cluster_det ON public.sum_cluster USING btree (partition_id, detector_class_name, cluster_uid);


--
-- Name: ix_sum_cluster_dup_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_sum_cluster_dup_project_id ON public.sum_cluster_dup USING btree (project_id);


--
-- Name: ix_sum_cluster_dup_run_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_sum_cluster_dup_run_id ON public.sum_cluster_dup USING btree (run_id);


--
-- Name: ix_sum_cluster_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_sum_cluster_project_id ON public.sum_cluster USING btree (project_id);


--
-- Name: ix_sum_cluster_review_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_sum_cluster_review_project_id ON public.sum_cluster_review USING btree (project_id);


--
-- Name: ix_sum_deltas_cluster; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_sum_deltas_cluster ON public.sum_deltas USING btree (partition_id, cluster_uid, kind) WHERE (partition_id IS NOT NULL);


--
-- Name: ix_sum_deltas_run_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_sum_deltas_run_id ON public.sum_deltas USING btree (run_id) WHERE (run_id IS NOT NULL);


--
-- Name: ix_text_lines_item_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_text_lines_item_key ON public.text_lines USING btree (item_key) WHERE (item_key IS NOT NULL);


--
-- Name: ix_text_lines_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_text_lines_photo_key ON public.text_lines USING btree (photo_key);


--
-- Name: ix_text_lines_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_text_lines_project_id ON public.text_lines USING btree (project_id);


--
-- Name: ix_text_lines_video_frame_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_text_lines_video_frame_key ON public.text_lines USING btree (video_frame_key) WHERE (video_frame_key IS NOT NULL);


--
-- Name: ix_text_lines_video_words; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_text_lines_video_words ON public.text_lines USING gin (project_id, to_tsvector('public.op_simple'::regconfig, text)) WHERE (video_frame_key IS NOT NULL);


--
-- Name: ix_training_runs_dataset_export_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_training_runs_dataset_export_id ON public.training_runs USING btree (dataset_export_id) WHERE (dataset_export_id IS NOT NULL);


--
-- Name: ix_training_runs_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_training_runs_project_id ON public.training_runs USING btree (project_id);


--
-- Name: ix_user_group_members_user; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_user_group_members_user ON public.user_group_members USING btree (user_key);


--
-- Name: ix_user_groups_owner; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_user_groups_owner ON public.user_groups USING btree (owner_user_key);


--
-- Name: ix_user_sessions_expires; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_user_sessions_expires ON public.user_sessions USING btree (expires_at);


--
-- Name: ix_user_sessions_user_seen; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_user_sessions_user_seen ON public.user_sessions USING btree (user_key, last_seen_at DESC, session_key DESC) WHERE (revoked_at IS NULL);


--
-- Name: ix_users_active_name; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_users_active_name ON public.users USING btree (lower(display_name) text_pattern_ops) WHERE (state = 'active'::text);


--
-- Name: ix_users_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_users_created ON public.users USING btree (created_at DESC, user_key DESC);


--
-- Name: ix_users_delete_after; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_users_delete_after ON public.users USING btree (delete_after) WHERE (state = 'deleting'::text);


--
-- Name: ix_users_state_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_users_state_created ON public.users USING btree (state, created_at DESC, user_key DESC);


--
-- Name: ix_vector_gaps_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_vector_gaps_project_id ON public.vector_gaps USING btree (project_id);


--
-- Name: ix_video_caption_text_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_caption_text_project_id ON public.video_caption_text USING btree (project_id);


--
-- Name: ix_video_caption_text_words; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_caption_text_words ON public.video_caption_text USING gin (project_id, text_fold);


--
-- Name: ix_video_captions_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_captions_project_id ON public.video_captions USING btree (project_id);


--
-- Name: ix_video_captions_speech; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_captions_speech ON public.video_captions USING btree (project_id, caption_key) WHERE (source = 'speech'::text);


--
-- Name: ix_video_face_tracks_exemplar; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_face_tracks_exemplar ON public.video_face_tracks USING btree (exemplar_face_key);


--
-- Name: ix_video_face_tracks_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_face_tracks_project_id ON public.video_face_tracks USING btree (project_id);


--
-- Name: ix_video_frames_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_frames_project_id ON public.video_frames USING btree (project_id);


--
-- Name: ix_video_highlights_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_highlights_score ON public.video_highlights USING btree (project_id, score DESC, photo_key DESC);


--
-- Name: ix_video_object_tracks_best; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_object_tracks_best ON public.video_object_tracks USING btree (best_still_box_key) WHERE (best_still_box_key IS NOT NULL);


--
-- Name: ix_video_object_tracks_class; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_object_tracks_class ON public.video_object_tracks USING btree (project_id, class_name, photo_key DESC);


--
-- Name: ix_video_object_tracks_place; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_object_tracks_place ON public.video_object_tracks USING gist (point(best_lon, best_lat)) WHERE (best_lat IS NOT NULL);


--
-- Name: ix_video_object_tracks_seen; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_object_tracks_seen ON public.video_object_tracks USING btree (project_id, start_utc, photo_key, track_no) WHERE (start_utc IS NOT NULL);


--
-- Name: ix_video_playables_lru; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_playables_lru ON public.video_playables USING btree (last_played_at, playable_key) WHERE (state = 'ready'::text);


--
-- Name: ix_video_playables_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_playables_project_id ON public.video_playables USING btree (project_id);


--
-- Name: ix_video_still_boxes_del_keys; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_still_boxes_del_keys ON public.video_still_boxes USING gin (project_id, text_del_keys) WHERE (text_key IS NOT NULL);


--
-- Name: ix_video_still_boxes_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_still_boxes_key ON public.video_still_boxes USING btree (project_id, text_key) WHERE (text_key IS NOT NULL);


--
-- Name: ix_video_still_boxes_key_trgm; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_still_boxes_key_trgm ON public.video_still_boxes USING gin (project_id, text_key public.gin_trgm_ops) WHERE (text_key IS NOT NULL);


--
-- Name: ix_video_still_boxes_parent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_still_boxes_parent ON public.video_still_boxes USING btree (parent_still_box_key) WHERE (parent_still_box_key IS NOT NULL);


--
-- Name: ix_video_still_boxes_photo_frame; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_still_boxes_photo_frame ON public.video_still_boxes USING btree (photo_key, video_frame_key);


--
-- Name: ix_video_still_boxes_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_still_boxes_project_id ON public.video_still_boxes USING btree (project_id);


--
-- Name: ix_video_still_boxes_text; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_still_boxes_text ON public.video_still_boxes USING btree (project_id, text_fold) WHERE (text_fold IS NOT NULL);


--
-- Name: ix_vlm_usage_hourly_endpoint_config_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_vlm_usage_hourly_endpoint_config_id ON public.vlm_usage_hourly USING btree (endpoint_config_id);


--
-- Name: uq_backup_runs_snapshot; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_backup_runs_snapshot ON public.backup_runs USING btree (target_key, db_snapshot) WHERE (db_snapshot IS NOT NULL);


--
-- Name: uq_calendar_accounts_google_identity; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_calendar_accounts_google_identity ON public.calendar_accounts USING btree (provider_subject, project_id) WHERE (provider = 'google'::text);


--
-- Name: uq_camera_clocks_segment; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_camera_clocks_segment ON public.camera_clocks USING btree (project_id, camera_key, raw_from) NULLS NOT DISTINCT;


--
-- Name: uq_claims_op_subject; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_claims_op_subject ON public.claims USING btree (op_id, kind, photo_key, subject_crop_id, subject_box_id, subject_face_id, subject_pair_id, subject_entity_key) NULLS NOT DISTINCT WHERE ((op_id IS NOT NULL) AND (kind <> 'withdraw'::text));


--
-- Name: uq_claims_withdraws; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_claims_withdraws ON public.claims USING btree (withdraws_claim_id) WHERE (withdraws_claim_id IS NOT NULL);


--
-- Name: uq_embedding_spaces_one_primary; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_embedding_spaces_one_primary ON public.embedding_spaces USING btree (project_id, target) WHERE (role = 'primary'::text);


--
-- Name: uq_entity_state_keyword; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_entity_state_keyword ON public.entity_state USING btree (project_id, parent_key, name_key) NULLS NOT DISTINCT WHERE (kind = 'keyword'::text);


--
-- Name: uq_exclusion_candidates_rule_photo_evidence_face; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_exclusion_candidates_rule_photo_evidence_face ON public.exclusion_candidates USING btree (rule_key, photo_key, evidence, face_key) NULLS NOT DISTINCT;


--
-- Name: uq_holdout_current; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_holdout_current ON public.holdout_freezes USING btree (project_id) WHERE is_current;


--
-- Name: uq_holiday_details_key; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_holiday_details_key ON public.holiday_details USING btree (project_id, holiday_key);


--
-- Name: uq_jobs_idempotency; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_jobs_idempotency ON public.jobs USING btree (project_id, kind, idempotency_key) NULLS NOT DISTINCT WHERE (idempotency_key IS NOT NULL);


--
-- Name: uq_jobs_one_active; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_jobs_one_active ON public.jobs USING btree (project_id, exclusive_group, scope) NULLS NOT DISTINCT WHERE ((exclusive_group IS NOT NULL) AND (status = ANY (ARRAY['cancelling'::text, 'paused'::text, 'queued'::text, 'running'::text])));


--
-- Name: uq_library_health_findings_target; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_library_health_findings_target ON public.library_health_findings USING btree (project_id, kind, COALESCE(photo_key, (0)::bigint), COALESCE(path, ''::text));


--
-- Name: uq_near_dup_members_rep; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_near_dup_members_rep ON public.near_dup_members USING btree (group_id) WHERE is_representative;


--
-- Name: uq_near_dup_runs_building; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_near_dup_runs_building ON public.near_dup_runs USING btree (project_id, level) NULLS NOT DISTINCT WHERE (status = 'building'::text);


--
-- Name: uq_near_dup_runs_current; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_near_dup_runs_current ON public.near_dup_runs USING btree (project_id, level) NULLS NOT DISTINCT WHERE (status = 'current'::text);


--
-- Name: uq_phone_uploads_original_id; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_phone_uploads_original_id ON public.phone_uploads USING btree (project_id, image_id) WHERE (role = 'original'::text);


--
-- Name: uq_photo_provenance_source; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_photo_provenance_source ON public.photo_provenance USING btree (photo_key, kind, import_id, origin_project_slug, origin_image_id) NULLS NOT DISTINCT;


--
-- Name: uq_photos_sha256; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_photos_sha256 ON public.photos USING btree (project_id, content_sha256) WHERE (content_sha256 IS NOT NULL);


--
-- Name: uq_place_details_key; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_place_details_key ON public.place_details USING btree (project_id, place_key) WHERE (place_key IS NOT NULL);


--
-- Name: uq_privacy_purges_kind_at; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_privacy_purges_kind_at ON public.privacy_purges USING btree (kind, at);


--
-- Name: uq_project_classes_active_name; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_project_classes_active_name ON public.project_classes USING btree (project_id, name_key) WHERE (NOT deprecated);


--
-- Name: uq_project_classes_hotkey; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_project_classes_hotkey ON public.project_classes USING btree (project_id, hotkey_letter) WHERE (hotkey_letter IS NOT NULL);


--
-- Name: uq_project_members_owner; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_project_members_owner ON public.project_members USING btree (project_id) WHERE (role = 'owner'::text);


--
-- Name: uq_promotions_live; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_promotions_live ON public.promotions USING btree (triton_model_name) WHERE (superseded_at IS NULL);


--
-- Name: uq_region_text_runs_open_pass; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_region_text_runs_open_pass ON public.region_text_runs USING btree (project_id, reader, reader_version, profile_config_id, profile_revision) NULLS NOT DISTINCT WHERE ((trigger = 'region_pass'::text) AND (finished_at IS NULL));


--
-- Name: uq_share_activity_like; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_share_activity_like ON public.share_activity USING btree (share_key, COALESCE(photo_key, (0)::bigint), author_user_key) WHERE (kind = 'like'::text);


--
-- Name: uq_smart_albums_calendar_event; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_smart_albums_calendar_event ON public.smart_albums USING btree (project_id, calendar_event_key) WHERE (calendar_event_key IS NOT NULL);


--
-- Name: uq_upgrade_step_done; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_upgrade_step_done ON public.upgrade_runs USING btree (from_version, step) WHERE (status = 'completed'::text);


--
-- Name: uq_user_groups_name; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_user_groups_name ON public.user_groups USING btree (owner_user_key, lower(name));


--
-- Name: uq_users_email; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_users_email ON public.users USING btree (lower(email)) WHERE (email IS NOT NULL);


--
-- Name: uq_users_oidc; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_users_oidc ON public.users USING btree (oidc_issuer, oidc_subject) WHERE (oidc_issuer IS NOT NULL);


--
-- Name: uq_users_owner; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_users_owner ON public.users USING btree (is_owner) WHERE is_owner;


--
-- Name: uq_video_captions_track; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_video_captions_track ON public.video_captions USING btree (photo_key, source, language) NULLS NOT DISTINCT;


--
-- Name: uq_video_object_tracks_key; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_video_object_tracks_key ON public.video_object_tracks USING btree (track_key);


--
-- Name: ix_item_box_text_del_keys; Type: INDEX; Schema: txt; Owner: -
--

CREATE INDEX ix_item_box_text_del_keys ON txt.item_box_text USING gin (project_id, del_keys) WITH (fastupdate='on', gin_pending_list_limit='512');


--
-- Name: ix_item_box_text_trgm; Type: INDEX; Schema: txt; Owner: -
--

CREATE INDEX ix_item_box_text_trgm ON txt.item_box_text USING gin (project_id, folds public.gin_trgm_ops) WITH (fastupdate='on', gin_pending_list_limit='512');


--
-- Name: ix_item_line_text_trgm; Type: INDEX; Schema: txt; Owner: -
--

CREATE INDEX ix_item_line_text_trgm ON txt.item_line_text USING gin (project_id, words public.gin_trgm_ops) WITH (fastupdate='on', gin_pending_list_limit='512');


--
-- Name: st_item_state_class; Type: STATISTICS; Schema: public; Owner: -
--

CREATE STATISTICS public.st_item_state_class (dependencies, mcv) ON class_id, class_source, class_validated, excluded, holdout FROM public.item_state;


--
-- Name: analysers analysers_immutable; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER analysers_immutable BEFORE DELETE OR UPDATE ON public.analysers FOR EACH ROW EXECUTE FUNCTION public.analysers_immutable();


--
-- Name: audit_events audit_events_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER audit_events_append_only BEFORE DELETE OR UPDATE ON public.audit_events FOR EACH ROW EXECUTE FUNCTION public.audit_events_append_only();


--
-- Name: claims claims_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER claims_append_only BEFORE DELETE OR UPDATE ON public.claims FOR EACH ROW EXECUTE FUNCTION public.claims_append_only();


--
-- Name: cluster_calibrations cluster_calibrations_immutable; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER cluster_calibrations_immutable BEFORE DELETE OR UPDATE ON public.cluster_calibrations FOR EACH ROW EXECUTE FUNCTION public.cluster_calibrations_immutable();


--
-- Name: cluster_memberships cluster_children_project_from_parent; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER cluster_children_project_from_parent BEFORE INSERT ON public.cluster_memberships FOR EACH ROW EXECUTE FUNCTION public.cluster_children_project_from_parent();


--
-- Name: partition_clusters cluster_children_project_from_parent; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER cluster_children_project_from_parent BEFORE INSERT ON public.partition_clusters FOR EACH ROW EXECUTE FUNCTION public.cluster_children_project_from_parent();


--
-- Name: cluster_memberships cluster_children_ready_immutable; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER cluster_children_ready_immutable BEFORE DELETE OR UPDATE ON public.cluster_memberships FOR EACH ROW EXECUTE FUNCTION public.cluster_children_ready_immutable();


--
-- Name: partition_clusters cluster_children_ready_immutable; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER cluster_children_ready_immutable BEFORE DELETE OR UPDATE ON public.partition_clusters FOR EACH ROW EXECUTE FUNCTION public.cluster_children_ready_immutable();


--
-- Name: cluster_partitions cluster_partitions_ready_immutable; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER cluster_partitions_ready_immutable BEFORE DELETE OR UPDATE ON public.cluster_partitions FOR EACH ROW EXECUTE FUNCTION public.cluster_partitions_ready_immutable();


--
-- Name: config_documents config_documents_updated_by; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER config_documents_updated_by BEFORE UPDATE ON public.config_documents FOR EACH ROW EXECUTE FUNCTION public.op_updated_by();


--
-- Name: config_revisions config_revisions_immutable; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER config_revisions_immutable BEFORE DELETE OR UPDATE ON public.config_revisions FOR EACH ROW EXECUTE FUNCTION public.config_revisions_immutable();


--
-- Name: embedding_model_versions embedding_model_versions_immutable; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER embedding_model_versions_immutable BEFORE UPDATE ON public.embedding_model_versions FOR EACH ROW EXECUTE FUNCTION public.embedding_model_versions_immutable();


--
-- Name: jobs jobs_status_transition_guard; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER jobs_status_transition_guard BEFORE UPDATE OF status ON public.jobs FOR EACH ROW WHEN ((old.status IS DISTINCT FROM new.status)) EXECUTE FUNCTION public.jobs_status_transition_guard();


--
-- Name: near_dup_groups near_dup_children_project_from_run; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER near_dup_children_project_from_run BEFORE INSERT ON public.near_dup_groups FOR EACH ROW EXECUTE FUNCTION public.near_dup_children_project_from_run();


--
-- Name: near_dup_members near_dup_children_project_from_run; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER near_dup_children_project_from_run BEFORE INSERT ON public.near_dup_members FOR EACH ROW EXECUTE FUNCTION public.near_dup_children_project_from_run();


--
-- Name: entities phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.entities REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_entities();


--
-- Name: exclusion_candidates phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.exclusion_candidates REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_exclusion_candidates();


--
-- Name: face_state phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.face_state REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_face_state();


--
-- Name: faces phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.faces REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_faces();


--
-- Name: item_state phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.item_state REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_item_state();


--
-- Name: membership_state phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.membership_state REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_membership_state();


--
-- Name: photo_exclusions phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.photo_exclusions REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_exclusions();


--
-- Name: photo_files phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.photo_files REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_files();


--
-- Name: photo_places phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.photo_places REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_places();


--
-- Name: photo_search phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.photo_search REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_search();


--
-- Name: photos phone_marks_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_delete AFTER DELETE ON public.photos REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photos();


--
-- Name: analysis_ledger phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.analysis_ledger REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_analysis_ledger();


--
-- Name: entity_state phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.entity_state REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_entity_state();


--
-- Name: exclusion_candidates phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.exclusion_candidates REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_exclusion_candidates();


--
-- Name: face_state phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.face_state REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_face_state();


--
-- Name: faces phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.faces REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_faces();


--
-- Name: item_state phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.item_state REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_item_state();


--
-- Name: library_videos phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.library_videos REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_library_videos();


--
-- Name: membership_state phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.membership_state REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_membership_state();


--
-- Name: photo_capture phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.photo_capture REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_capture();


--
-- Name: photo_derivatives phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.photo_derivatives REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_derivatives();


--
-- Name: photo_exclusions phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.photo_exclusions REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_exclusions();


--
-- Name: photo_files phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.photo_files REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_files();


--
-- Name: photo_places phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.photo_places REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_places();


--
-- Name: photo_search phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.photo_search REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_search();


--
-- Name: photo_state phone_marks_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_insert AFTER INSERT ON public.photo_state REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_state();


--
-- Name: analysis_ledger phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.analysis_ledger REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_analysis_ledger();


--
-- Name: entity_state phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.entity_state REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_entity_state();


--
-- Name: exclusion_candidates phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.exclusion_candidates REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_exclusion_candidates();


--
-- Name: face_state phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.face_state REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_face_state();


--
-- Name: item_state phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.item_state REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_item_state();


--
-- Name: library_videos phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.library_videos REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_library_videos();


--
-- Name: membership_state phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.membership_state REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_membership_state();


--
-- Name: photo_capture phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.photo_capture REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_capture();


--
-- Name: photo_derivatives phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.photo_derivatives REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_derivatives();


--
-- Name: photo_exclusions phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.photo_exclusions REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_exclusions();


--
-- Name: photo_files phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.photo_files REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_files();


--
-- Name: photo_places phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.photo_places REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_places();


--
-- Name: photo_search phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.photo_search REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_search();


--
-- Name: photo_state phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.photo_state REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photo_state();


--
-- Name: photos phone_marks_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER phone_marks_update AFTER UPDATE ON public.photos REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.phone_marks_photos();


--
-- Name: privacy_policies privacy_policies_updated_by; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER privacy_policies_updated_by BEFORE UPDATE ON public.privacy_policies FOR EACH ROW EXECUTE FUNCTION public.op_updated_by();


--
-- Name: project_settings project_settings_updated_by; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER project_settings_updated_by BEFORE UPDATE ON public.project_settings FOR EACH ROW EXECUTE FUNCTION public.op_updated_by();


--
-- Name: share_link_photos share_link_photos_limit; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER share_link_photos_limit BEFORE INSERT ON public.share_link_photos FOR EACH ROW EXECUTE FUNCTION public.op_link_photo_limit();


--
-- Name: items size_counter_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_delete AFTER DELETE ON public.items REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('items');


--
-- Name: photos size_counter_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_delete AFTER DELETE ON public.photos REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('uploaded_originals');


--
-- Name: text_lines size_counter_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_delete AFTER DELETE ON public.text_lines REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('text_lines');


--
-- Name: items size_counter_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_insert AFTER INSERT ON public.items REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('items');


--
-- Name: photos size_counter_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_insert AFTER INSERT ON public.photos REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('uploaded_originals');


--
-- Name: text_lines size_counter_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_insert AFTER INSERT ON public.text_lines REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('text_lines');


--
-- Name: items size_counter_truncate; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_truncate AFTER TRUNCATE ON public.items FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_truncate('items');


--
-- Name: photos size_counter_truncate; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_truncate AFTER TRUNCATE ON public.photos FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_truncate('uploaded_originals');


--
-- Name: text_lines size_counter_truncate; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_truncate AFTER TRUNCATE ON public.text_lines FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_truncate('text_lines');


--
-- Name: items size_counter_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_update AFTER UPDATE ON public.items REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('items');


--
-- Name: photos size_counter_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_update AFTER UPDATE ON public.photos REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('uploaded_originals');


--
-- Name: text_lines size_counter_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_update AFTER UPDATE ON public.text_lines REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('text_lines');


--
-- Name: user_group_members user_group_members_limit; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER user_group_members_limit BEFORE INSERT ON public.user_group_members FOR EACH ROW EXECUTE FUNCTION public.op_group_member_limit();


--
-- Name: users users_never_deleted; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER users_never_deleted BEFORE DELETE ON public.users FOR EACH ROW EXECUTE FUNCTION public.op_users_never_deleted();


--
-- Name: users users_share_forget; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER users_share_forget AFTER UPDATE OF state ON public.users FOR EACH ROW WHEN (((new.state = 'deleted'::text) AND (old.state IS DISTINCT FROM 'deleted'::text))) EXECUTE FUNCTION public.op_share_forget_user();


--
-- Name: album_shares fk_album_shares_album_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.album_shares
    ADD CONSTRAINT fk_album_shares_album_entity_key_entities FOREIGN KEY (album_entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: album_shares fk_album_shares_created_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.album_shares
    ADD CONSTRAINT fk_album_shares_created_by_user_key_users FOREIGN KEY (created_by_user_key) REFERENCES public.users(user_key) ON DELETE SET NULL;


--
-- Name: album_shares fk_album_shares_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.album_shares
    ADD CONSTRAINT fk_album_shares_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: analysis_ledger fk_analysis_ledger_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.analysis_ledger
    ADD CONSTRAINT fk_analysis_ledger_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: analysis_ledger fk_analysis_ledger_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.analysis_ledger
    ADD CONSTRAINT fk_analysis_ledger_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: analysis_ledger fk_analysis_ledger_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.analysis_ledger
    ADD CONSTRAINT fk_analysis_ledger_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: api_keys fk_api_keys_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.api_keys
    ADD CONSTRAINT fk_api_keys_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: api_keys fk_api_keys_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.api_keys
    ADD CONSTRAINT fk_api_keys_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: assist_answers fk_assist_answers_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_answers
    ADD CONSTRAINT fk_assist_answers_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: assist_answers fk_assist_answers_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_answers
    ADD CONSTRAINT fk_assist_answers_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: assist_answers fk_assist_answers_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_answers
    ADD CONSTRAINT fk_assist_answers_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: assist_loop_budget_ledger fk_assist_loop_budget_ledger_run_id_assist_loop_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_budget_ledger
    ADD CONSTRAINT fk_assist_loop_budget_ledger_run_id_assist_loop_runs FOREIGN KEY (run_id) REFERENCES public.assist_loop_runs(id) ON DELETE CASCADE;


--
-- Name: assist_loop_budgets fk_assist_loop_budgets_run_id_assist_loop_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_budgets
    ADD CONSTRAINT fk_assist_loop_budgets_run_id_assist_loop_runs FOREIGN KEY (run_id) REFERENCES public.assist_loop_runs(id) ON DELETE CASCADE;


--
-- Name: assist_loop_iterations fk_assist_loop_iterations_run_id_assist_loop_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_iterations
    ADD CONSTRAINT fk_assist_loop_iterations_run_id_assist_loop_runs FOREIGN KEY (run_id) REFERENCES public.assist_loop_runs(id) ON DELETE CASCADE;


--
-- Name: assist_loop_budget_ledger fk_assist_loop_ledger_budget; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_budget_ledger
    ADD CONSTRAINT fk_assist_loop_ledger_budget FOREIGN KEY (run_id, pool, unit) REFERENCES public.assist_loop_budgets(run_id, pool, unit) ON DELETE CASCADE;


--
-- Name: assist_loop_nodes fk_assist_loop_nodes_iteration; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_nodes
    ADD CONSTRAINT fk_assist_loop_nodes_iteration FOREIGN KEY (run_id, iteration) REFERENCES public.assist_loop_iterations(run_id, ordinal) ON DELETE CASCADE;


--
-- Name: assist_loop_nodes fk_assist_loop_nodes_label_op_id_label_operations; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_nodes
    ADD CONSTRAINT fk_assist_loop_nodes_label_op_id_label_operations FOREIGN KEY (label_op_id) REFERENCES public.label_operations(id) ON DELETE SET NULL;


--
-- Name: assist_loop_nodes fk_assist_loop_nodes_run_id_assist_loop_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_nodes
    ADD CONSTRAINT fk_assist_loop_nodes_run_id_assist_loop_runs FOREIGN KEY (run_id) REFERENCES public.assist_loop_runs(id) ON DELETE CASCADE;


--
-- Name: assist_loop_proposals fk_assist_loop_proposals_run_id_assist_loop_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_proposals
    ADD CONSTRAINT fk_assist_loop_proposals_run_id_assist_loop_runs FOREIGN KEY (run_id) REFERENCES public.assist_loop_runs(id) ON DELETE CASCADE;


--
-- Name: assist_loop_reviews fk_assist_loop_reviews_label_op_id_label_operations; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_reviews
    ADD CONSTRAINT fk_assist_loop_reviews_label_op_id_label_operations FOREIGN KEY (label_op_id) REFERENCES public.label_operations(id) ON DELETE SET NULL;


--
-- Name: assist_loop_reviews fk_assist_loop_reviews_reviewer_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_reviews
    ADD CONSTRAINT fk_assist_loop_reviews_reviewer_user_key_users FOREIGN KEY (reviewer_user_key) REFERENCES public.users(user_key);


--
-- Name: assist_loop_reviews fk_assist_loop_reviews_run_id_assist_loop_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_reviews
    ADD CONSTRAINT fk_assist_loop_reviews_run_id_assist_loop_runs FOREIGN KEY (run_id) REFERENCES public.assist_loop_runs(id) ON DELETE CASCADE;


--
-- Name: assist_loop_runs fk_assist_loop_runs_created_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_runs
    ADD CONSTRAINT fk_assist_loop_runs_created_by_user_key_users FOREIGN KEY (created_by_user_key) REFERENCES public.users(user_key);


--
-- Name: assist_loop_runs fk_assist_loop_runs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_runs
    ADD CONSTRAINT fk_assist_loop_runs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id);


--
-- Name: assist_loop_runs fk_assist_loop_runs_preset; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_runs
    ADD CONSTRAINT fk_assist_loop_runs_preset FOREIGN KEY (preset_config_id, preset_revision) REFERENCES public.config_revisions(config_id, revision);


--
-- Name: assist_loop_runs fk_assist_loop_runs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_runs
    ADD CONSTRAINT fk_assist_loop_runs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: assist_loop_selections fk_assist_loop_selections_run_id_assist_loop_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_selections
    ADD CONSTRAINT fk_assist_loop_selections_run_id_assist_loop_runs FOREIGN KEY (run_id) REFERENCES public.assist_loop_runs(id) ON DELETE CASCADE;


--
-- Name: audit_events fk_audit_events_actor_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.audit_events
    ADD CONSTRAINT fk_audit_events_actor_user_key_users FOREIGN KEY (actor_user_key) REFERENCES public.users(user_key);


--
-- Name: audit_events fk_audit_events_subject_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.audit_events
    ADD CONSTRAINT fk_audit_events_subject_user_key_users FOREIGN KEY (subject_user_key) REFERENCES public.users(user_key);


--
-- Name: auth_flows fk_auth_flows_session_key_user_sessions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.auth_flows
    ADD CONSTRAINT fk_auth_flows_session_key_user_sessions FOREIGN KEY (session_key) REFERENCES public.user_sessions(session_key) ON DELETE CASCADE;


--
-- Name: auth_flows fk_auth_flows_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.auth_flows
    ADD CONSTRAINT fk_auth_flows_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: automation_cursors fk_automation_cursors_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.automation_cursors
    ADD CONSTRAINT fk_automation_cursors_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: automation_cursors fk_automation_cursors_rule_id_config_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.automation_cursors
    ADD CONSTRAINT fk_automation_cursors_rule_id_config_documents FOREIGN KEY (rule_id) REFERENCES public.config_documents(id) ON DELETE CASCADE;


--
-- Name: automation_runs fk_automation_runs_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.automation_runs
    ADD CONSTRAINT fk_automation_runs_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: automation_runs fk_automation_runs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.automation_runs
    ADD CONSTRAINT fk_automation_runs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: automation_runs fk_automation_runs_rule_id_config_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.automation_runs
    ADD CONSTRAINT fk_automation_runs_rule_id_config_documents FOREIGN KEY (rule_id) REFERENCES public.config_documents(id) ON DELETE CASCADE;


--
-- Name: backup_runs fk_backup_runs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.backup_runs
    ADD CONSTRAINT fk_backup_runs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: backup_runs fk_backup_runs_target_key_backup_targets; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.backup_runs
    ADD CONSTRAINT fk_backup_runs_target_key_backup_targets FOREIGN KEY (target_key) REFERENCES public.backup_targets(target_key) ON DELETE CASCADE;


--
-- Name: bakeoff_runs fk_bakeoff_runs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.bakeoff_runs
    ADD CONSTRAINT fk_bakeoff_runs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;


--
-- Name: bakeoff_runs fk_bakeoff_runs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.bakeoff_runs
    ADD CONSTRAINT fk_bakeoff_runs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: box_state fk_box_state_box_key_region_boxes; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.box_state
    ADD CONSTRAINT fk_box_state_box_key_region_boxes FOREIGN KEY (box_key) REFERENCES public.region_boxes(box_key) ON DELETE SET NULL;


--
-- Name: box_state fk_box_state_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.box_state
    ADD CONSTRAINT fk_box_state_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: box_state fk_box_state_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.box_state
    ADD CONSTRAINT fk_box_state_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: box_texts fk_box_texts_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.box_texts
    ADD CONSTRAINT fk_box_texts_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: box_texts fk_box_texts_box_key_region_boxes; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.box_texts
    ADD CONSTRAINT fk_box_texts_box_key_region_boxes FOREIGN KEY (box_key) REFERENCES public.region_boxes(box_key) ON DELETE CASCADE;


--
-- Name: box_texts fk_box_texts_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.box_texts
    ADD CONSTRAINT fk_box_texts_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: calendar_accounts fk_calendar_accounts_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_accounts
    ADD CONSTRAINT fk_calendar_accounts_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: calendar_events fk_calendar_events_person_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_events
    ADD CONSTRAINT fk_calendar_events_person_entity_key_entities FOREIGN KEY (person_entity_key) REFERENCES public.entities(entity_key) ON DELETE SET NULL;


--
-- Name: calendar_events fk_calendar_events_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_events
    ADD CONSTRAINT fk_calendar_events_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: calendar_events fk_calendar_events_source_key_calendar_sources; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_events
    ADD CONSTRAINT fk_calendar_events_source_key_calendar_sources FOREIGN KEY (source_key) REFERENCES public.calendar_sources(source_key) ON DELETE CASCADE;


--
-- Name: calendar_matches fk_calendar_matches_calendar_event_key_calendar_events; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_matches
    ADD CONSTRAINT fk_calendar_matches_calendar_event_key_calendar_events FOREIGN KEY (calendar_event_key) REFERENCES public.calendar_events(calendar_event_key) ON DELETE CASCADE;


--
-- Name: calendar_matches fk_calendar_matches_event_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_matches
    ADD CONSTRAINT fk_calendar_matches_event_entity_key_entities FOREIGN KEY (event_entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: calendar_matches fk_calendar_matches_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_matches
    ADD CONSTRAINT fk_calendar_matches_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: calendar_sources fk_calendar_sources_account_key_calendar_accounts; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_sources
    ADD CONSTRAINT fk_calendar_sources_account_key_calendar_accounts FOREIGN KEY (account_key) REFERENCES public.calendar_accounts(account_key) ON DELETE CASCADE;


--
-- Name: calendar_sources fk_calendar_sources_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.calendar_sources
    ADD CONSTRAINT fk_calendar_sources_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: camera_clocks fk_camera_clocks_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.camera_clocks
    ADD CONSTRAINT fk_camera_clocks_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: claims fk_claims_actor_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.claims
    ADD CONSTRAINT fk_claims_actor_user_key_users FOREIGN KEY (actor_user_key) REFERENCES public.users(user_key);


--
-- Name: claims fk_claims_kind_claim_kinds; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.claims
    ADD CONSTRAINT fk_claims_kind_claim_kinds FOREIGN KEY (kind, subject_kind) REFERENCES public.claim_kinds(kind, subject_kind);


--
-- Name: claims fk_claims_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.claims
    ADD CONSTRAINT fk_claims_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: claims fk_claims_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.claims
    ADD CONSTRAINT fk_claims_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: claims fk_claims_subject_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.claims
    ADD CONSTRAINT fk_claims_subject_entity_key_entities FOREIGN KEY (subject_entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: claims fk_claims_withdraws_claim_id_claims; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.claims
    ADD CONSTRAINT fk_claims_withdraws_claim_id_claims FOREIGN KEY (withdraws_claim_id) REFERENCES public.claims(claim_id) ON DELETE CASCADE;


--
-- Name: class_opinions fk_class_opinions_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.class_opinions
    ADD CONSTRAINT fk_class_opinions_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: class_opinions fk_class_opinions_import_id_dataset_imports; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.class_opinions
    ADD CONSTRAINT fk_class_opinions_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES public.dataset_imports(id) ON DELETE CASCADE;


--
-- Name: class_opinions fk_class_opinions_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.class_opinions
    ADD CONSTRAINT fk_class_opinions_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: class_opinions fk_class_opinions_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.class_opinions
    ADD CONSTRAINT fk_class_opinions_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: class_registries fk_class_registries_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.class_registries
    ADD CONSTRAINT fk_class_registries_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: cluster_activation_events fk_cluster_activation_events_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_activation_events
    ADD CONSTRAINT fk_cluster_activation_events_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: cluster_activations fk_cluster_activations_pending_partition; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_activations
    ADD CONSTRAINT fk_cluster_activations_pending_partition FOREIGN KEY (pending_partition_id) REFERENCES public.cluster_partitions(id);


--
-- Name: cluster_activations fk_cluster_activations_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_activations
    ADD CONSTRAINT fk_cluster_activations_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: cluster_activations fk_cluster_activations_serving_partition; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_activations
    ADD CONSTRAINT fk_cluster_activations_serving_partition FOREIGN KEY (serving_partition_id) REFERENCES public.cluster_partitions(id);


--
-- Name: cluster_calibrations fk_cluster_calibrations_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_calibrations
    ADD CONSTRAINT fk_cluster_calibrations_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: cluster_identities fk_cluster_identities_first_partition; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_identities
    ADD CONSTRAINT fk_cluster_identities_first_partition FOREIGN KEY (first_partition_id) REFERENCES public.cluster_partitions(id) ON DELETE SET NULL;


--
-- Name: cluster_identities fk_cluster_identities_last_partition; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_identities
    ADD CONSTRAINT fk_cluster_identities_last_partition FOREIGN KEY (last_partition_id) REFERENCES public.cluster_partitions(id) ON DELETE SET NULL;


--
-- Name: cluster_identities fk_cluster_identities_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_identities
    ADD CONSTRAINT fk_cluster_identities_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: cluster_identities fk_cluster_identities_promoted_class; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_identities
    ADD CONSTRAINT fk_cluster_identities_promoted_class FOREIGN KEY (project_id, promoted_class_id) REFERENCES public.project_classes(project_id, class_id);


--
-- Name: cluster_memberships fk_cluster_memberships_partition_id_cluster_partitions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_memberships
    ADD CONSTRAINT fk_cluster_memberships_partition_id_cluster_partitions FOREIGN KEY (partition_id) REFERENCES public.cluster_partitions(id) ON DELETE CASCADE;


--
-- Name: cluster_memberships fk_cluster_memberships_partition_project; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_memberships
    ADD CONSTRAINT fk_cluster_memberships_partition_project FOREIGN KEY (partition_id, project_id) REFERENCES public.cluster_partitions(id, project_id) ON DELETE CASCADE;


--
-- Name: cluster_partitions fk_cluster_partitions_calibration_id_cluster_calibrations; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_partitions
    ADD CONSTRAINT fk_cluster_partitions_calibration_id_cluster_calibrations FOREIGN KEY (calibration_id) REFERENCES public.cluster_calibrations(id);


--
-- Name: cluster_partitions fk_cluster_partitions_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_partitions
    ADD CONSTRAINT fk_cluster_partitions_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: cluster_partitions fk_cluster_partitions_parent_partition; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_partitions
    ADD CONSTRAINT fk_cluster_partitions_parent_partition FOREIGN KEY (parent_partition_id) REFERENCES public.cluster_partitions(id) ON DELETE SET NULL;


--
-- Name: cluster_partitions fk_cluster_partitions_profile; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_partitions
    ADD CONSTRAINT fk_cluster_partitions_profile FOREIGN KEY (profile_config_id, profile_revision) REFERENCES public.config_revisions(config_id, revision);


--
-- Name: cluster_partitions fk_cluster_partitions_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cluster_partitions
    ADD CONSTRAINT fk_cluster_partitions_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: combine_runs fk_combine_runs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.combine_runs
    ADD CONSTRAINT fk_combine_runs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;


--
-- Name: combine_runs fk_combine_runs_target_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.combine_runs
    ADD CONSTRAINT fk_combine_runs_target_project_id_projects FOREIGN KEY (target_project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: combine_sources fk_combine_sources_job_id_combine_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.combine_sources
    ADD CONSTRAINT fk_combine_sources_job_id_combine_runs FOREIGN KEY (job_id) REFERENCES public.combine_runs(job_id) ON DELETE CASCADE;


--
-- Name: combine_sources fk_combine_sources_source_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.combine_sources
    ADD CONSTRAINT fk_combine_sources_source_project_id_projects FOREIGN KEY (source_project_id) REFERENCES public.projects(id) ON DELETE SET NULL;


--
-- Name: config_activation_events fk_config_activation_events_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_activation_events
    ADD CONSTRAINT fk_config_activation_events_by_user_key_users FOREIGN KEY (by_user_key) REFERENCES public.users(user_key);


--
-- Name: config_activation_events fk_config_activation_events_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_activation_events
    ADD CONSTRAINT fk_config_activation_events_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: config_activations fk_config_activations_activated_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_activations
    ADD CONSTRAINT fk_config_activations_activated_by_user_key_users FOREIGN KEY (activated_by_user_key) REFERENCES public.users(user_key);


--
-- Name: config_activations fk_config_activations_config_id_kind_config_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_activations
    ADD CONSTRAINT fk_config_activations_config_id_kind_config_documents FOREIGN KEY (config_id, kind) REFERENCES public.config_documents(id, kind);


--
-- Name: config_activations fk_config_activations_config_id_revision_config_revisions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_activations
    ADD CONSTRAINT fk_config_activations_config_id_revision_config_revisions FOREIGN KEY (config_id, revision) REFERENCES public.config_revisions(config_id, revision);


--
-- Name: config_activations fk_config_activations_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_activations
    ADD CONSTRAINT fk_config_activations_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: config_documents fk_config_documents_cloned_from_id_config_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_documents
    ADD CONSTRAINT fk_config_documents_cloned_from_id_config_documents FOREIGN KEY (cloned_from_id) REFERENCES public.config_documents(id) ON DELETE SET NULL;


--
-- Name: config_documents fk_config_documents_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_documents
    ADD CONSTRAINT fk_config_documents_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: config_documents fk_config_documents_updated_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_documents
    ADD CONSTRAINT fk_config_documents_updated_by_user_key_users FOREIGN KEY (updated_by_user_key) REFERENCES public.users(user_key);


--
-- Name: config_revisions fk_config_revisions_config_id_config_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_revisions
    ADD CONSTRAINT fk_config_revisions_config_id_config_documents FOREIGN KEY (config_id) REFERENCES public.config_documents(id) ON DELETE CASCADE;


--
-- Name: config_revisions fk_config_revisions_created_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_revisions
    ADD CONSTRAINT fk_config_revisions_created_by_user_key_users FOREIGN KEY (created_by_user_key) REFERENCES public.users(user_key);


--
-- Name: config_runtime_reports fk_config_runtime_reports_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_runtime_reports
    ADD CONSTRAINT fk_config_runtime_reports_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: dataset_export_photos fk_dataset_export_photos_export_id_dataset_exports; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_export_photos
    ADD CONSTRAINT fk_dataset_export_photos_export_id_dataset_exports FOREIGN KEY (export_id) REFERENCES public.dataset_exports(id) ON DELETE CASCADE;


--
-- Name: dataset_export_photos fk_dataset_export_photos_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_export_photos
    ADD CONSTRAINT fk_dataset_export_photos_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: dataset_export_photos fk_dataset_export_photos_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_export_photos
    ADD CONSTRAINT fk_dataset_export_photos_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: dataset_exports fk_dataset_exports_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_exports
    ADD CONSTRAINT fk_dataset_exports_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: dataset_exports fk_dataset_exports_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_exports
    ADD CONSTRAINT fk_dataset_exports_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: dataset_import_images fk_dataset_import_images_import_id_dataset_imports; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_import_images
    ADD CONSTRAINT fk_dataset_import_images_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES public.dataset_imports(id) ON DELETE CASCADE;


--
-- Name: dataset_import_images fk_dataset_import_images_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_import_images
    ADD CONSTRAINT fk_dataset_import_images_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE SET NULL;


--
-- Name: dataset_imports fk_dataset_imports_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_imports
    ADD CONSTRAINT fk_dataset_imports_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: dataset_imports fk_dataset_imports_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_imports
    ADD CONSTRAINT fk_dataset_imports_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: dataset_imports fk_dataset_imports_undo_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_imports
    ADD CONSTRAINT fk_dataset_imports_undo_job_id_jobs FOREIGN KEY (undo_job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: dataset_imports fk_dataset_imports_upload_id_dataset_uploads; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_imports
    ADD CONSTRAINT fk_dataset_imports_upload_id_dataset_uploads FOREIGN KEY (upload_id) REFERENCES public.dataset_uploads(id) ON DELETE SET NULL;


--
-- Name: dataset_uploads fk_dataset_uploads_extract_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_uploads
    ADD CONSTRAINT fk_dataset_uploads_extract_job_id_jobs FOREIGN KEY (extract_job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: dataset_uploads fk_dataset_uploads_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.dataset_uploads
    ADD CONSTRAINT fk_dataset_uploads_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: detections fk_detections_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.detections
    ADD CONSTRAINT fk_detections_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: detections fk_detections_import_id_dataset_imports; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.detections
    ADD CONSTRAINT fk_detections_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES public.dataset_imports(id) ON DELETE CASCADE;


--
-- Name: detections fk_detections_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.detections
    ADD CONSTRAINT fk_detections_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: detections fk_detections_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.detections
    ADD CONSTRAINT fk_detections_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: detections fk_detections_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.detections
    ADD CONSTRAINT fk_detections_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: embedding_evaluation_runs fk_embedding_evaluation_runs_baseline_space; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_evaluation_runs
    ADD CONSTRAINT fk_embedding_evaluation_runs_baseline_space FOREIGN KEY (baseline_space_id) REFERENCES public.embedding_spaces(id) ON DELETE CASCADE;


--
-- Name: embedding_evaluation_runs fk_embedding_evaluation_runs_candidate_space; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_evaluation_runs
    ADD CONSTRAINT fk_embedding_evaluation_runs_candidate_space FOREIGN KEY (candidate_space_id) REFERENCES public.embedding_spaces(id) ON DELETE CASCADE;


--
-- Name: embedding_evaluation_runs fk_embedding_evaluation_runs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_evaluation_runs
    ADD CONSTRAINT fk_embedding_evaluation_runs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: embedding_evaluation_runs fk_embedding_evaluation_runs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_evaluation_runs
    ADD CONSTRAINT fk_embedding_evaluation_runs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: embedding_reindex_runs fk_embedding_reindex_runs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_reindex_runs
    ADD CONSTRAINT fk_embedding_reindex_runs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id);


--
-- Name: embedding_reindex_runs fk_embedding_reindex_runs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_reindex_runs
    ADD CONSTRAINT fk_embedding_reindex_runs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: embedding_reindex_runs fk_embedding_reindex_runs_space_id_embedding_spaces; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_reindex_runs
    ADD CONSTRAINT fk_embedding_reindex_runs_space_id_embedding_spaces FOREIGN KEY (space_id) REFERENCES public.embedding_spaces(id) ON DELETE CASCADE;


--
-- Name: embedding_spaces fk_embedding_spaces_built_by_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_spaces
    ADD CONSTRAINT fk_embedding_spaces_built_by_job_id_jobs FOREIGN KEY (built_by_job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: embedding_spaces fk_embedding_spaces_model_version; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_spaces
    ADD CONSTRAINT fk_embedding_spaces_model_version FOREIGN KEY (model_version_id) REFERENCES public.embedding_model_versions(id) ON DELETE RESTRICT;


--
-- Name: embedding_spaces fk_embedding_spaces_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.embedding_spaces
    ADD CONSTRAINT fk_embedding_spaces_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: entities fk_entities_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entities
    ADD CONSTRAINT fk_entities_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: entities fk_entities_cluster_uid_cluster_identities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entities
    ADD CONSTRAINT fk_entities_cluster_uid_cluster_identities FOREIGN KEY (cluster_uid) REFERENCES public.cluster_identities(cluster_uid) ON DELETE SET NULL;


--
-- Name: entities fk_entities_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entities
    ADD CONSTRAINT fk_entities_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: entity_edges fk_entity_edges_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_edges
    ADD CONSTRAINT fk_entity_edges_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: entity_edges fk_entity_edges_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_edges
    ADD CONSTRAINT fk_entity_edges_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: entity_edges fk_entity_edges_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_edges
    ADD CONSTRAINT fk_entity_edges_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: entity_relations fk_entity_relations_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_relations
    ADD CONSTRAINT fk_entity_relations_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: entity_relations fk_entity_relations_dst_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_relations
    ADD CONSTRAINT fk_entity_relations_dst_key_entities FOREIGN KEY (dst_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: entity_relations fk_entity_relations_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_relations
    ADD CONSTRAINT fk_entity_relations_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: entity_relations fk_entity_relations_src_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_relations
    ADD CONSTRAINT fk_entity_relations_src_key_entities FOREIGN KEY (src_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: entity_state fk_entity_state_cover_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_state
    ADD CONSTRAINT fk_entity_state_cover_photo_key_photos FOREIGN KEY (cover_photo_key) REFERENCES public.photos(photo_key) ON DELETE SET NULL;


--
-- Name: entity_state fk_entity_state_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_state
    ADD CONSTRAINT fk_entity_state_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: entity_state fk_entity_state_parent_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_state
    ADD CONSTRAINT fk_entity_state_parent_key_entities FOREIGN KEY (parent_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: entity_state fk_entity_state_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_state
    ADD CONSTRAINT fk_entity_state_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: erased_originals fk_erased_originals_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.erased_originals
    ADD CONSTRAINT fk_erased_originals_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: erasure_jobs fk_erasure_jobs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.erasure_jobs
    ADD CONSTRAINT fk_erasure_jobs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: erasure_jobs fk_erasure_jobs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.erasure_jobs
    ADD CONSTRAINT fk_erasure_jobs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: event_details fk_event_details_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_details
    ADD CONSTRAINT fk_event_details_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: event_details fk_event_details_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_details
    ADD CONSTRAINT fk_event_details_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: event_details fk_event_details_parent_trip_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_details
    ADD CONSTRAINT fk_event_details_parent_trip_key_entities FOREIGN KEY (parent_trip_key) REFERENCES public.entities(entity_key) ON DELETE SET NULL;


--
-- Name: event_details fk_event_details_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_details
    ADD CONSTRAINT fk_event_details_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: event_meanings fk_event_meanings_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_meanings
    ADD CONSTRAINT fk_event_meanings_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: event_meanings fk_event_meanings_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_meanings
    ADD CONSTRAINT fk_event_meanings_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: event_meanings fk_event_meanings_meaning_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_meanings
    ADD CONSTRAINT fk_event_meanings_meaning_entity_key_entities FOREIGN KEY (meaning_entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: event_meanings fk_event_meanings_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.event_meanings
    ADD CONSTRAINT fk_event_meanings_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: events fk_events_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.events
    ADD CONSTRAINT fk_events_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;


--
-- Name: events fk_events_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.events
    ADD CONSTRAINT fk_events_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: exclusion_audit fk_exclusion_audit_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_audit
    ADD CONSTRAINT fk_exclusion_audit_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: exclusion_audit fk_exclusion_audit_rule_key_exclusion_rules; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_audit
    ADD CONSTRAINT fk_exclusion_audit_rule_key_exclusion_rules FOREIGN KEY (rule_key) REFERENCES public.exclusion_rules(rule_key) ON DELETE CASCADE;


--
-- Name: exclusion_candidates fk_exclusion_candidates_face_key_faces; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_candidates
    ADD CONSTRAINT fk_exclusion_candidates_face_key_faces FOREIGN KEY (face_key) REFERENCES public.faces(face_key) ON DELETE CASCADE;


--
-- Name: exclusion_candidates fk_exclusion_candidates_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_candidates
    ADD CONSTRAINT fk_exclusion_candidates_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: exclusion_candidates fk_exclusion_candidates_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_candidates
    ADD CONSTRAINT fk_exclusion_candidates_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: exclusion_candidates fk_exclusion_candidates_rule_key_exclusion_rules; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_candidates
    ADD CONSTRAINT fk_exclusion_candidates_rule_key_exclusion_rules FOREIGN KEY (rule_key) REFERENCES public.exclusion_rules(rule_key) ON DELETE CASCADE;


--
-- Name: exclusion_rules fk_exclusion_rules_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exclusion_rules
    ADD CONSTRAINT fk_exclusion_rules_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: face_state fk_face_state_face_key_faces; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.face_state
    ADD CONSTRAINT fk_face_state_face_key_faces FOREIGN KEY (face_key) REFERENCES public.faces(face_key) ON DELETE CASCADE;


--
-- Name: face_state fk_face_state_person_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.face_state
    ADD CONSTRAINT fk_face_state_person_entity_key_entities FOREIGN KEY (person_entity_key) REFERENCES public.entities(entity_key) ON DELETE SET NULL;


--
-- Name: face_state fk_face_state_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.face_state
    ADD CONSTRAINT fk_face_state_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: faces fk_faces_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.faces
    ADD CONSTRAINT fk_faces_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: faces fk_faces_person_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.faces
    ADD CONSTRAINT fk_faces_person_item_key_items FOREIGN KEY (person_item_key) REFERENCES public.items(item_key) ON DELETE SET NULL;


--
-- Name: faces fk_faces_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.faces
    ADD CONSTRAINT fk_faces_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: faces fk_faces_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.faces
    ADD CONSTRAINT fk_faces_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: faces fk_faces_video_frame_key_video_frames; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.faces
    ADD CONSTRAINT fk_faces_video_frame_key_video_frames FOREIGN KEY (video_frame_key) REFERENCES public.video_frames(video_frame_key) ON DELETE CASCADE;


--
-- Name: featured_log fk_featured_log_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.featured_log
    ADD CONSTRAINT fk_featured_log_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: featured_log fk_featured_log_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.featured_log
    ADD CONSTRAINT fk_featured_log_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: following_alert_sightings fk_following_alert_sightings_alert_key_following_alerts; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alert_sightings
    ADD CONSTRAINT fk_following_alert_sightings_alert_key_following_alerts FOREIGN KEY (alert_key) REFERENCES public.following_alerts(alert_key) ON DELETE CASCADE;


--
-- Name: following_alert_sightings fk_following_alert_sightings_photo_key_video_object_tracks; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alert_sightings
    ADD CONSTRAINT fk_following_alert_sightings_photo_key_video_object_tracks FOREIGN KEY (photo_key, track_no) REFERENCES public.video_object_tracks(photo_key, track_no) ON DELETE CASCADE;


--
-- Name: following_alert_sightings fk_following_alert_sightings_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alert_sightings
    ADD CONSTRAINT fk_following_alert_sightings_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: following_alerts fk_following_alerts_cover_still_box_key_video_still_boxes; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alerts
    ADD CONSTRAINT fk_following_alerts_cover_still_box_key_video_still_boxes FOREIGN KEY (cover_still_box_key) REFERENCES public.video_still_boxes(still_box_key) ON DELETE SET NULL;


--
-- Name: following_alerts fk_following_alerts_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alerts
    ADD CONSTRAINT fk_following_alerts_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: following_alerts fk_following_alerts_reviewed_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_alerts
    ADD CONSTRAINT fk_following_alerts_reviewed_by_user_key_users FOREIGN KEY (reviewed_by_user_key) REFERENCES public.users(user_key);


--
-- Name: following_known fk_following_known_added_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_known
    ADD CONSTRAINT fk_following_known_added_by_user_key_users FOREIGN KEY (added_by_user_key) REFERENCES public.users(user_key);


--
-- Name: following_known fk_following_known_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.following_known
    ADD CONSTRAINT fk_following_known_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: gpu_reservations fk_gpu_reservations_holder_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.gpu_reservations
    ADD CONSTRAINT fk_gpu_reservations_holder_job_id_jobs FOREIGN KEY (holder_job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;


--
-- Name: group_details fk_group_details_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.group_details
    ADD CONSTRAINT fk_group_details_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: group_details fk_group_details_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.group_details
    ADD CONSTRAINT fk_group_details_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: group_details fk_group_details_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.group_details
    ADD CONSTRAINT fk_group_details_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: holdout_freezes fk_holdout_freezes_near_dup_image_run_id_near_dup_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holdout_freezes
    ADD CONSTRAINT fk_holdout_freezes_near_dup_image_run_id_near_dup_runs FOREIGN KEY (near_dup_image_run_id) REFERENCES public.near_dup_runs(id) ON DELETE SET NULL;


--
-- Name: holdout_freezes fk_holdout_freezes_near_dup_item_run_id_near_dup_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holdout_freezes
    ADD CONSTRAINT fk_holdout_freezes_near_dup_item_run_id_near_dup_runs FOREIGN KEY (near_dup_item_run_id) REFERENCES public.near_dup_runs(id) ON DELETE SET NULL;


--
-- Name: holdout_freezes fk_holdout_freezes_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holdout_freezes
    ADD CONSTRAINT fk_holdout_freezes_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: holdout_near_dup_moves fk_holdout_near_dup_moves_freeze_id_holdout_freezes; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holdout_near_dup_moves
    ADD CONSTRAINT fk_holdout_near_dup_moves_freeze_id_holdout_freezes FOREIGN KEY (freeze_id) REFERENCES public.holdout_freezes(id) ON DELETE CASCADE;


--
-- Name: holdout_near_dup_moves fk_holdout_near_dup_moves_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holdout_near_dup_moves
    ADD CONSTRAINT fk_holdout_near_dup_moves_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: holdout_near_dup_moves fk_holdout_near_dup_moves_run_id_near_dup_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holdout_near_dup_moves
    ADD CONSTRAINT fk_holdout_near_dup_moves_run_id_near_dup_runs FOREIGN KEY (run_id) REFERENCES public.near_dup_runs(id) ON DELETE SET NULL;


--
-- Name: holiday_details fk_holiday_details_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holiday_details
    ADD CONSTRAINT fk_holiday_details_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: holiday_details fk_holiday_details_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holiday_details
    ADD CONSTRAINT fk_holiday_details_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: holiday_details fk_holiday_details_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.holiday_details
    ADD CONSTRAINT fk_holiday_details_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: ingest_source_files fk_ingest_source_files_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingest_source_files
    ADD CONSTRAINT fk_ingest_source_files_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: ingest_source_files fk_ingest_source_files_source_id_ingest_sources; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingest_source_files
    ADD CONSTRAINT fk_ingest_source_files_source_id_ingest_sources FOREIGN KEY (source_id) REFERENCES public.ingest_sources(id) ON DELETE CASCADE;


--
-- Name: ingest_sources fk_ingest_sources_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingest_sources
    ADD CONSTRAINT fk_ingest_sources_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: item_notes fk_item_notes_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_notes
    ADD CONSTRAINT fk_item_notes_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: item_notes fk_item_notes_import_id_dataset_imports; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_notes
    ADD CONSTRAINT fk_item_notes_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES public.dataset_imports(id) ON DELETE CASCADE;


--
-- Name: item_notes fk_item_notes_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_notes
    ADD CONSTRAINT fk_item_notes_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: item_notes fk_item_notes_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_notes
    ADD CONSTRAINT fk_item_notes_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: item_projections fk_item_projections_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_projections
    ADD CONSTRAINT fk_item_projections_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: item_projections fk_item_projections_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_projections
    ADD CONSTRAINT fk_item_projections_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: item_projections fk_item_projections_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_projections
    ADD CONSTRAINT fk_item_projections_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: item_region_results fk_item_region_results_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_region_results
    ADD CONSTRAINT fk_item_region_results_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: item_region_results fk_item_region_results_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_region_results
    ADD CONSTRAINT fk_item_region_results_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: item_region_results fk_item_region_results_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_region_results
    ADD CONSTRAINT fk_item_region_results_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: item_scores fk_item_scores_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_scores
    ADD CONSTRAINT fk_item_scores_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: item_scores fk_item_scores_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_scores
    ADD CONSTRAINT fk_item_scores_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: item_scores fk_item_scores_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_scores
    ADD CONSTRAINT fk_item_scores_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: item_state fk_item_state_detector_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_state
    ADD CONSTRAINT fk_item_state_detector_analyser_id_analysers FOREIGN KEY (detector_analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: item_state fk_item_state_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_state
    ADD CONSTRAINT fk_item_state_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: item_state fk_item_state_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.item_state
    ADD CONSTRAINT fk_item_state_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: items fk_items_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.items
    ADD CONSTRAINT fk_items_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: items fk_items_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.items
    ADD CONSTRAINT fk_items_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: job_attempts fk_job_attempts_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.job_attempts
    ADD CONSTRAINT fk_job_attempts_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;


--
-- Name: job_items fk_job_items_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.job_items
    ADD CONSTRAINT fk_job_items_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;


--
-- Name: jobs fk_jobs_parent_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT fk_jobs_parent_job_id_jobs FOREIGN KEY (parent_job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: jobs fk_jobs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT fk_jobs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: jobs fk_jobs_requested_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT fk_jobs_requested_by_user_key_users FOREIGN KEY (requested_by_user_key) REFERENCES public.users(user_key);


--
-- Name: label_operations fk_label_operations_dataset_import_id_dataset_imports; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.label_operations
    ADD CONSTRAINT fk_label_operations_dataset_import_id_dataset_imports FOREIGN KEY (dataset_import_id) REFERENCES public.dataset_imports(id) ON DELETE SET NULL;


--
-- Name: label_operations fk_label_operations_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.label_operations
    ADD CONSTRAINT fk_label_operations_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: label_operations fk_label_operations_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.label_operations
    ADD CONSTRAINT fk_label_operations_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: library_health_findings fk_library_health_findings_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_health_findings
    ADD CONSTRAINT fk_library_health_findings_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: library_health_findings fk_library_health_findings_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_health_findings
    ADD CONSTRAINT fk_library_health_findings_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: library_health_findings fk_library_health_findings_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_health_findings
    ADD CONSTRAINT fk_library_health_findings_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: library_import_items fk_library_import_items_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_import_items
    ADD CONSTRAINT fk_library_import_items_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: library_import_items fk_library_import_items_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_import_items
    ADD CONSTRAINT fk_library_import_items_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: library_import_items fk_library_import_items_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_import_items
    ADD CONSTRAINT fk_library_import_items_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: library_statistics fk_library_statistics_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_statistics
    ADD CONSTRAINT fk_library_statistics_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: library_videos fk_library_videos_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_videos
    ADD CONSTRAINT fk_library_videos_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: library_videos fk_library_videos_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_videos
    ADD CONSTRAINT fk_library_videos_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: meaning_details fk_meaning_details_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.meaning_details
    ADD CONSTRAINT fk_meaning_details_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: meaning_details fk_meaning_details_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.meaning_details
    ADD CONSTRAINT fk_meaning_details_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: meaning_keep_out fk_meaning_keep_out_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.meaning_keep_out
    ADD CONSTRAINT fk_meaning_keep_out_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: meaning_keep_out fk_meaning_keep_out_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.meaning_keep_out
    ADD CONSTRAINT fk_meaning_keep_out_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: meaning_keep_out fk_meaning_keep_out_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.meaning_keep_out
    ADD CONSTRAINT fk_meaning_keep_out_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: media_track_points fk_media_track_points_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.media_track_points
    ADD CONSTRAINT fk_media_track_points_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: media_track_points fk_media_track_points_track_key_media_tracks; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.media_track_points
    ADD CONSTRAINT fk_media_track_points_track_key_media_tracks FOREIGN KEY (track_key) REFERENCES public.media_tracks(track_key) ON DELETE CASCADE;


--
-- Name: media_tracks fk_media_tracks_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.media_tracks
    ADD CONSTRAINT fk_media_tracks_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: media_tracks fk_media_tracks_video_key_library_videos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.media_tracks
    ADD CONSTRAINT fk_media_tracks_video_key_library_videos FOREIGN KEY (video_key) REFERENCES public.library_videos(video_key) ON DELETE CASCADE;


--
-- Name: membership_state fk_membership_state_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.membership_state
    ADD CONSTRAINT fk_membership_state_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: membership_state fk_membership_state_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.membership_state
    ADD CONSTRAINT fk_membership_state_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: memory_chapters fk_memory_chapters_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_chapters
    ADD CONSTRAINT fk_memory_chapters_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: memory_chapters fk_memory_chapters_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_chapters
    ADD CONSTRAINT fk_memory_chapters_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: memory_details fk_memory_details_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_details
    ADD CONSTRAINT fk_memory_details_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: memory_details fk_memory_details_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_details
    ADD CONSTRAINT fk_memory_details_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: memory_details fk_memory_details_event_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_details
    ADD CONSTRAINT fk_memory_details_event_entity_key_entities FOREIGN KEY (event_entity_key) REFERENCES public.entities(entity_key) ON DELETE SET NULL;


--
-- Name: memory_details fk_memory_details_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_details
    ADD CONSTRAINT fk_memory_details_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: memory_member_details fk_memory_member_details_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_member_details
    ADD CONSTRAINT fk_memory_member_details_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: memory_member_details fk_memory_member_details_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_member_details
    ADD CONSTRAINT fk_memory_member_details_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: memory_member_details fk_memory_member_details_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_member_details
    ADD CONSTRAINT fk_memory_member_details_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: memory_surfaced fk_memory_surfaced_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_surfaced
    ADD CONSTRAINT fk_memory_surfaced_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: memory_surfaced fk_memory_surfaced_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_surfaced
    ADD CONSTRAINT fk_memory_surfaced_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: memory_timelines fk_memory_timelines_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_timelines
    ADD CONSTRAINT fk_memory_timelines_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: memory_timelines fk_memory_timelines_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_timelines
    ADD CONSTRAINT fk_memory_timelines_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: memory_title_drafts fk_memory_title_drafts_device_key_phone_devices; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_title_drafts
    ADD CONSTRAINT fk_memory_title_drafts_device_key_phone_devices FOREIGN KEY (device_key) REFERENCES public.phone_devices(device_key) ON DELETE SET NULL;


--
-- Name: memory_title_drafts fk_memory_title_drafts_memory_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_title_drafts
    ADD CONSTRAINT fk_memory_title_drafts_memory_entity_key_entities FOREIGN KEY (memory_entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: memory_title_drafts fk_memory_title_drafts_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_title_drafts
    ADD CONSTRAINT fk_memory_title_drafts_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: model_engines fk_model_engines_build_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_engines
    ADD CONSTRAINT fk_model_engines_build_job_id_jobs FOREIGN KEY (build_job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: model_engines fk_model_engines_model_id_models; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_engines
    ADD CONSTRAINT fk_model_engines_model_id_models FOREIGN KEY (model_id) REFERENCES public.models(id) ON DELETE CASCADE;


--
-- Name: model_shares fk_model_shares_consumer_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_shares
    ADD CONSTRAINT fk_model_shares_consumer_project_id_projects FOREIGN KEY (consumer_project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: model_shares fk_model_shares_model_id_models; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model_shares
    ADD CONSTRAINT fk_model_shares_model_id_models FOREIGN KEY (model_id) REFERENCES public.models(id) ON DELETE CASCADE;


--
-- Name: models fk_models_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.models
    ADD CONSTRAINT fk_models_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: models fk_models_training_run_id_training_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.models
    ADD CONSTRAINT fk_models_training_run_id_training_runs FOREIGN KEY (training_run_id) REFERENCES public.training_runs(id) ON DELETE SET NULL;


--
-- Name: motion_clips fk_motion_clips_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.motion_clips
    ADD CONSTRAINT fk_motion_clips_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: motion_clips fk_motion_clips_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.motion_clips
    ADD CONSTRAINT fk_motion_clips_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: music_tracks fk_music_tracks_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.music_tracks
    ADD CONSTRAINT fk_music_tracks_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: near_dup_edges fk_near_dup_edges_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_edges
    ADD CONSTRAINT fk_near_dup_edges_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: near_dup_groups fk_near_dup_groups_auto_top_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_groups
    ADD CONSTRAINT fk_near_dup_groups_auto_top_key_photos FOREIGN KEY (auto_top_key) REFERENCES public.photos(photo_key) ON DELETE SET NULL;


--
-- Name: near_dup_groups fk_near_dup_groups_run_id_near_dup_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_groups
    ADD CONSTRAINT fk_near_dup_groups_run_id_near_dup_runs FOREIGN KEY (run_id) REFERENCES public.near_dup_runs(id) ON DELETE CASCADE;


--
-- Name: near_dup_groups fk_near_dup_groups_run_project; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_groups
    ADD CONSTRAINT fk_near_dup_groups_run_project FOREIGN KEY (run_id, project_id) REFERENCES public.near_dup_runs(id, project_id) ON DELETE CASCADE;


--
-- Name: near_dup_members fk_near_dup_members_group_id_near_dup_groups; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_members
    ADD CONSTRAINT fk_near_dup_members_group_id_near_dup_groups FOREIGN KEY (group_id) REFERENCES public.near_dup_groups(id) ON DELETE CASCADE;


--
-- Name: near_dup_members fk_near_dup_members_run_id_near_dup_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_members
    ADD CONSTRAINT fk_near_dup_members_run_id_near_dup_runs FOREIGN KEY (run_id) REFERENCES public.near_dup_runs(id) ON DELETE CASCADE;


--
-- Name: near_dup_members fk_near_dup_members_run_project; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_members
    ADD CONSTRAINT fk_near_dup_members_run_project FOREIGN KEY (run_id, project_id) REFERENCES public.near_dup_runs(id, project_id) ON DELETE CASCADE;


--
-- Name: near_dup_pending fk_near_dup_pending_claimed_by_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_pending
    ADD CONSTRAINT fk_near_dup_pending_claimed_by_job_id_jobs FOREIGN KEY (claimed_by_job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: near_dup_pending fk_near_dup_pending_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_pending
    ADD CONSTRAINT fk_near_dup_pending_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: near_dup_runs fk_near_dup_runs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_runs
    ADD CONSTRAINT fk_near_dup_runs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: near_dup_runs fk_near_dup_runs_parent_run; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_runs
    ADD CONSTRAINT fk_near_dup_runs_parent_run FOREIGN KEY (parent_run_id) REFERENCES public.near_dup_runs(id) ON DELETE SET NULL;


--
-- Name: near_dup_runs fk_near_dup_runs_profile; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_runs
    ADD CONSTRAINT fk_near_dup_runs_profile FOREIGN KEY (profile_config_id, profile_revision) REFERENCES public.config_revisions(config_id, revision);


--
-- Name: near_dup_runs fk_near_dup_runs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.near_dup_runs
    ADD CONSTRAINT fk_near_dup_runs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: notification_outbox fk_notification_outbox_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.notification_outbox
    ADD CONSTRAINT fk_notification_outbox_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: notification_prefs fk_notification_prefs_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.notification_prefs
    ADD CONSTRAINT fk_notification_prefs_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: orphan_files fk_orphan_files_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orphan_files
    ADD CONSTRAINT fk_orphan_files_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: outbound_copies fk_outbound_copies_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.outbound_copies
    ADD CONSTRAINT fk_outbound_copies_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: outbound_copies fk_outbound_copies_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.outbound_copies
    ADD CONSTRAINT fk_outbound_copies_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: partition_clusters fk_partition_clusters_cluster_uid_cluster_identities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partition_clusters
    ADD CONSTRAINT fk_partition_clusters_cluster_uid_cluster_identities FOREIGN KEY (cluster_uid) REFERENCES public.cluster_identities(cluster_uid) ON DELETE CASCADE;


--
-- Name: partition_clusters fk_partition_clusters_partition_id_cluster_partitions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partition_clusters
    ADD CONSTRAINT fk_partition_clusters_partition_id_cluster_partitions FOREIGN KEY (partition_id) REFERENCES public.cluster_partitions(id) ON DELETE CASCADE;


--
-- Name: partition_clusters fk_partition_clusters_partition_project; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partition_clusters
    ADD CONSTRAINT fk_partition_clusters_partition_project FOREIGN KEY (partition_id, project_id) REFERENCES public.cluster_partitions(id, project_id) ON DELETE CASCADE;


--
-- Name: partner_shares fk_partner_shares_owner_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partner_shares
    ADD CONSTRAINT fk_partner_shares_owner_user_key_users FOREIGN KEY (owner_user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: partner_shares fk_partner_shares_partner_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partner_shares
    ADD CONSTRAINT fk_partner_shares_partner_user_key_users FOREIGN KEY (partner_user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: partner_shares fk_partner_shares_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partner_shares
    ADD CONSTRAINT fk_partner_shares_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: passkeys fk_passkeys_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.passkeys
    ADD CONSTRAINT fk_passkeys_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: person_details fk_person_details_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_details
    ADD CONSTRAINT fk_person_details_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: person_details fk_person_details_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_details
    ADD CONSTRAINT fk_person_details_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: person_links fk_person_links_person_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_links
    ADD CONSTRAINT fk_person_links_person_entity_key_entities FOREIGN KEY (person_entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: person_links fk_person_links_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_links
    ADD CONSTRAINT fk_person_links_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: person_share_optouts fk_person_share_optouts_person_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_share_optouts
    ADD CONSTRAINT fk_person_share_optouts_person_entity_key_entities FOREIGN KEY (person_entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: person_share_optouts fk_person_share_optouts_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_share_optouts
    ADD CONSTRAINT fk_person_share_optouts_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: phone_connect_codes fk_phone_connect_codes_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_connect_codes
    ADD CONSTRAINT fk_phone_connect_codes_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: phone_devices fk_phone_devices_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_devices
    ADD CONSTRAINT fk_phone_devices_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: phone_hints fk_phone_hints_device_key_phone_devices; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_hints
    ADD CONSTRAINT fk_phone_hints_device_key_phone_devices FOREIGN KEY (device_key) REFERENCES public.phone_devices(device_key) ON DELETE SET NULL;


--
-- Name: phone_hints fk_phone_hints_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_hints
    ADD CONSTRAINT fk_phone_hints_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: phone_hints fk_phone_hints_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_hints
    ADD CONSTRAINT fk_phone_hints_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: phone_sync_checkpoints fk_phone_sync_checkpoints_device_key_phone_devices; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_sync_checkpoints
    ADD CONSTRAINT fk_phone_sync_checkpoints_device_key_phone_devices FOREIGN KEY (device_key) REFERENCES public.phone_devices(device_key) ON DELETE CASCADE;


--
-- Name: phone_sync_checkpoints fk_phone_sync_checkpoints_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_sync_checkpoints
    ADD CONSTRAINT fk_phone_sync_checkpoints_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: phone_sync_floors fk_phone_sync_floors_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_sync_floors
    ADD CONSTRAINT fk_phone_sync_floors_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: phone_sync_marks fk_phone_sync_marks_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_sync_marks
    ADD CONSTRAINT fk_phone_sync_marks_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: phone_uploads fk_phone_uploads_device_key_phone_devices; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_uploads
    ADD CONSTRAINT fk_phone_uploads_device_key_phone_devices FOREIGN KEY (device_key) REFERENCES public.phone_devices(device_key) ON DELETE SET NULL;


--
-- Name: phone_uploads fk_phone_uploads_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.phone_uploads
    ADD CONSTRAINT fk_phone_uploads_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_capture fk_photo_capture_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_capture
    ADD CONSTRAINT fk_photo_capture_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: photo_capture fk_photo_capture_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_capture
    ADD CONSTRAINT fk_photo_capture_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_capture fk_photo_capture_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_capture
    ADD CONSTRAINT fk_photo_capture_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_colours fk_photo_colours_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_colours
    ADD CONSTRAINT fk_photo_colours_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_colours fk_photo_colours_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_colours
    ADD CONSTRAINT fk_photo_colours_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_counts fk_photo_counts_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_counts
    ADD CONSTRAINT fk_photo_counts_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_counts fk_photo_counts_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_counts
    ADD CONSTRAINT fk_photo_counts_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_derivatives fk_photo_derivatives_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_derivatives
    ADD CONSTRAINT fk_photo_derivatives_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: photo_derivatives fk_photo_derivatives_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_derivatives
    ADD CONSTRAINT fk_photo_derivatives_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_derivatives fk_photo_derivatives_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_derivatives
    ADD CONSTRAINT fk_photo_derivatives_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_exclusions fk_photo_exclusions_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_exclusions
    ADD CONSTRAINT fk_photo_exclusions_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_exclusions fk_photo_exclusions_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_exclusions
    ADD CONSTRAINT fk_photo_exclusions_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_exclusions fk_photo_exclusions_rule_key_exclusion_rules; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_exclusions
    ADD CONSTRAINT fk_photo_exclusions_rule_key_exclusion_rules FOREIGN KEY (rule_key) REFERENCES public.exclusion_rules(rule_key) ON DELETE CASCADE;


--
-- Name: photo_exposure fk_photo_exposure_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_exposure
    ADD CONSTRAINT fk_photo_exposure_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_exposure fk_photo_exposure_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_exposure
    ADD CONSTRAINT fk_photo_exposure_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_face_traits fk_photo_face_traits_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_face_traits
    ADD CONSTRAINT fk_photo_face_traits_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: photo_face_traits fk_photo_face_traits_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_face_traits
    ADD CONSTRAINT fk_photo_face_traits_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_face_traits fk_photo_face_traits_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_face_traits
    ADD CONSTRAINT fk_photo_face_traits_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_files fk_photo_files_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_files
    ADD CONSTRAINT fk_photo_files_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_files fk_photo_files_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_files
    ADD CONSTRAINT fk_photo_files_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_focus_grids fk_photo_focus_grids_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_focus_grids
    ADD CONSTRAINT fk_photo_focus_grids_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: photo_focus_grids fk_photo_focus_grids_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_focus_grids
    ADD CONSTRAINT fk_photo_focus_grids_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_focus_grids fk_photo_focus_grids_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_focus_grids
    ADD CONSTRAINT fk_photo_focus_grids_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_places fk_photo_places_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_places
    ADD CONSTRAINT fk_photo_places_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: photo_places fk_photo_places_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_places
    ADD CONSTRAINT fk_photo_places_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_places fk_photo_places_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_places
    ADD CONSTRAINT fk_photo_places_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_provenance fk_photo_provenance_combine_job_id_combine_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_provenance
    ADD CONSTRAINT fk_photo_provenance_combine_job_id_combine_runs FOREIGN KEY (combine_job_id) REFERENCES public.combine_runs(job_id) ON DELETE SET NULL;


--
-- Name: photo_provenance fk_photo_provenance_import_id_dataset_imports; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_provenance
    ADD CONSTRAINT fk_photo_provenance_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES public.dataset_imports(id) ON DELETE CASCADE;


--
-- Name: photo_provenance fk_photo_provenance_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_provenance
    ADD CONSTRAINT fk_photo_provenance_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_provenance fk_photo_provenance_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_provenance
    ADD CONSTRAINT fk_photo_provenance_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_search fk_photo_search_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_search
    ADD CONSTRAINT fk_photo_search_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_search fk_photo_search_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_search
    ADD CONSTRAINT fk_photo_search_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_signals fk_photo_signals_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_signals
    ADD CONSTRAINT fk_photo_signals_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: photo_signals fk_photo_signals_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_signals
    ADD CONSTRAINT fk_photo_signals_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_signals fk_photo_signals_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_signals
    ADD CONSTRAINT fk_photo_signals_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photo_state fk_photo_state_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_state
    ADD CONSTRAINT fk_photo_state_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: photo_state fk_photo_state_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_state
    ADD CONSTRAINT fk_photo_state_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: photos fk_photos_ingest_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photos
    ADD CONSTRAINT fk_photos_ingest_job_id_jobs FOREIGN KEY (ingest_job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: photos fk_photos_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photos
    ADD CONSTRAINT fk_photos_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: place_details fk_place_details_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.place_details
    ADD CONSTRAINT fk_place_details_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: place_details fk_place_details_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.place_details
    ADD CONSTRAINT fk_place_details_entity_key_entities FOREIGN KEY (entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: place_details fk_place_details_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.place_details
    ADD CONSTRAINT fk_place_details_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: print_documents fk_print_documents_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_documents
    ADD CONSTRAINT fk_print_documents_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: print_documents fk_print_documents_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_documents
    ADD CONSTRAINT fk_print_documents_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: print_documents fk_print_documents_source_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_documents
    ADD CONSTRAINT fk_print_documents_source_entity_key_entities FOREIGN KEY (source_entity_key) REFERENCES public.entities(entity_key) ON DELETE SET NULL;


--
-- Name: print_members fk_print_members_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_members
    ADD CONSTRAINT fk_print_members_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: print_members fk_print_members_print_key_print_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_members
    ADD CONSTRAINT fk_print_members_print_key_print_documents FOREIGN KEY (print_key) REFERENCES public.print_documents(print_key) ON DELETE CASCADE;


--
-- Name: print_members fk_print_members_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_members
    ADD CONSTRAINT fk_print_members_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: print_outputs fk_print_outputs_print_key_print_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_outputs
    ADD CONSTRAINT fk_print_outputs_print_key_print_documents FOREIGN KEY (print_key) REFERENCES public.print_documents(print_key) ON DELETE CASCADE;


--
-- Name: print_outputs fk_print_outputs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.print_outputs
    ADD CONSTRAINT fk_print_outputs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: privacy_policies fk_privacy_policies_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.privacy_policies
    ADD CONSTRAINT fk_privacy_policies_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: privacy_policies fk_privacy_policies_updated_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.privacy_policies
    ADD CONSTRAINT fk_privacy_policies_updated_by_user_key_users FOREIGN KEY (updated_by_user_key) REFERENCES public.users(user_key);


--
-- Name: probe_predictions fk_probe_predictions_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.probe_predictions
    ADD CONSTRAINT fk_probe_predictions_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: probe_predictions fk_probe_predictions_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.probe_predictions
    ADD CONSTRAINT fk_probe_predictions_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: probe_predictions fk_probe_predictions_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.probe_predictions
    ADD CONSTRAINT fk_probe_predictions_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: project_classes fk_project_classes_project_id_class_registries; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_classes
    ADD CONSTRAINT fk_project_classes_project_id_class_registries FOREIGN KEY (project_id) REFERENCES public.class_registries(project_id) ON DELETE CASCADE;


--
-- Name: project_classes fk_project_classes_project_id_merged_into_project_classes; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_classes
    ADD CONSTRAINT fk_project_classes_project_id_merged_into_project_classes FOREIGN KEY (project_id, merged_into) REFERENCES public.project_classes(project_id, class_id);


--
-- Name: project_data_sizes fk_project_data_sizes_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_data_sizes
    ADD CONSTRAINT fk_project_data_sizes_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: project_keymaps fk_project_keymaps_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_keymaps
    ADD CONSTRAINT fk_project_keymaps_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: project_members fk_project_members_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_members
    ADD CONSTRAINT fk_project_members_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: project_members fk_project_members_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_members
    ADD CONSTRAINT fk_project_members_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key);


--
-- Name: project_settings fk_project_settings_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_settings
    ADD CONSTRAINT fk_project_settings_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: project_settings fk_project_settings_updated_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_settings
    ADD CONSTRAINT fk_project_settings_updated_by_user_key_users FOREIGN KEY (updated_by_user_key) REFERENCES public.users(user_key);


--
-- Name: project_state fk_project_state_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_state
    ADD CONSTRAINT fk_project_state_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: projection_states fk_projection_states_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projection_states
    ADD CONSTRAINT fk_projection_states_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: projection_states fk_projection_states_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projection_states
    ADD CONSTRAINT fk_projection_states_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: projects fk_projects_created_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projects
    ADD CONSTRAINT fk_projects_created_by_user_key_users FOREIGN KEY (created_by_user_key) REFERENCES public.users(user_key);


--
-- Name: projects fk_projects_slug_project_slugs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projects
    ADD CONSTRAINT fk_projects_slug_project_slugs FOREIGN KEY (slug) REFERENCES public.project_slugs(slug);


--
-- Name: promotions fk_promotions_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.promotions
    ADD CONSTRAINT fk_promotions_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: promotions fk_promotions_model_id_models; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.promotions
    ADD CONSTRAINT fk_promotions_model_id_models FOREIGN KEY (model_id) REFERENCES public.models(id);


--
-- Name: promotions fk_promotions_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.promotions
    ADD CONSTRAINT fk_promotions_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: raw_label_clusters fk_raw_label_clusters_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.raw_label_clusters
    ADD CONSTRAINT fk_raw_label_clusters_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: raw_label_clusters fk_raw_label_clusters_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.raw_label_clusters
    ADD CONSTRAINT fk_raw_label_clusters_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: region_boxes fk_region_boxes_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_boxes
    ADD CONSTRAINT fk_region_boxes_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: region_boxes fk_region_boxes_import_id_dataset_imports; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_boxes
    ADD CONSTRAINT fk_region_boxes_import_id_dataset_imports FOREIGN KEY (import_id) REFERENCES public.dataset_imports(id) ON DELETE CASCADE;


--
-- Name: region_boxes fk_region_boxes_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_boxes
    ADD CONSTRAINT fk_region_boxes_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: region_boxes fk_region_boxes_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_boxes
    ADD CONSTRAINT fk_region_boxes_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: region_text_runs fk_region_text_runs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_text_runs
    ADD CONSTRAINT fk_region_text_runs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: region_text_runs fk_region_text_runs_profile; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_text_runs
    ADD CONSTRAINT fk_region_text_runs_profile FOREIGN KEY (profile_config_id, profile_revision) REFERENCES public.config_revisions(config_id, revision);


--
-- Name: region_text_runs fk_region_text_runs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.region_text_runs
    ADD CONSTRAINT fk_region_text_runs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: render_members fk_render_members_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.render_members
    ADD CONSTRAINT fk_render_members_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: render_members fk_render_members_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.render_members
    ADD CONSTRAINT fk_render_members_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: render_members fk_render_members_render_key_renders; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.render_members
    ADD CONSTRAINT fk_render_members_render_key_renders FOREIGN KEY (render_key) REFERENCES public.renders(render_key) ON DELETE CASCADE;


--
-- Name: renders fk_renders_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.renders
    ADD CONSTRAINT fk_renders_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;


--
-- Name: renders fk_renders_memory_entity_key_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.renders
    ADD CONSTRAINT fk_renders_memory_entity_key_entities FOREIGN KEY (memory_entity_key) REFERENCES public.entities(entity_key) ON DELETE CASCADE;


--
-- Name: renders fk_renders_music_track_key_music_tracks; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.renders
    ADD CONSTRAINT fk_renders_music_track_key_music_tracks FOREIGN KEY (music_track_key) REFERENCES public.music_tracks(music_track_key) ON DELETE SET NULL;


--
-- Name: renders fk_renders_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.renders
    ADD CONSTRAINT fk_renders_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: share_activity fk_share_activity_author_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_activity
    ADD CONSTRAINT fk_share_activity_author_user_key_users FOREIGN KEY (author_user_key) REFERENCES public.users(user_key) ON DELETE SET NULL;


--
-- Name: share_activity fk_share_activity_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_activity
    ADD CONSTRAINT fk_share_activity_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: share_activity fk_share_activity_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_activity
    ADD CONSTRAINT fk_share_activity_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: share_activity fk_share_activity_share_key_album_shares; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_activity
    ADD CONSTRAINT fk_share_activity_share_key_album_shares FOREIGN KEY (share_key) REFERENCES public.album_shares(share_key) ON DELETE CASCADE;


--
-- Name: share_contributions fk_share_contributions_contributor_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_contributions
    ADD CONSTRAINT fk_share_contributions_contributor_user_key_users FOREIGN KEY (contributor_user_key) REFERENCES public.users(user_key) ON DELETE SET NULL;


--
-- Name: share_contributions fk_share_contributions_link_key_share_links; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_contributions
    ADD CONSTRAINT fk_share_contributions_link_key_share_links FOREIGN KEY (link_key) REFERENCES public.share_links(link_key) ON DELETE SET NULL;


--
-- Name: share_contributions fk_share_contributions_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_contributions
    ADD CONSTRAINT fk_share_contributions_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: share_contributions fk_share_contributions_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_contributions
    ADD CONSTRAINT fk_share_contributions_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: share_contributions fk_share_contributions_share_key_album_shares; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_contributions
    ADD CONSTRAINT fk_share_contributions_share_key_album_shares FOREIGN KEY (share_key) REFERENCES public.album_shares(share_key) ON DELETE CASCADE;


--
-- Name: share_grant_exits fk_share_grant_exits_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grant_exits
    ADD CONSTRAINT fk_share_grant_exits_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: share_grant_exits fk_share_grant_exits_share_key_album_shares; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grant_exits
    ADD CONSTRAINT fk_share_grant_exits_share_key_album_shares FOREIGN KEY (share_key) REFERENCES public.album_shares(share_key) ON DELETE CASCADE;


--
-- Name: share_grant_exits fk_share_grant_exits_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grant_exits
    ADD CONSTRAINT fk_share_grant_exits_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: share_grants fk_share_grants_created_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grants
    ADD CONSTRAINT fk_share_grants_created_by_user_key_users FOREIGN KEY (created_by_user_key) REFERENCES public.users(user_key) ON DELETE SET NULL;


--
-- Name: share_grants fk_share_grants_grantee_group_key_user_groups; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grants
    ADD CONSTRAINT fk_share_grants_grantee_group_key_user_groups FOREIGN KEY (grantee_group_key) REFERENCES public.user_groups(group_key) ON DELETE CASCADE;


--
-- Name: share_grants fk_share_grants_grantee_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grants
    ADD CONSTRAINT fk_share_grants_grantee_user_key_users FOREIGN KEY (grantee_user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: share_grants fk_share_grants_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grants
    ADD CONSTRAINT fk_share_grants_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: share_grants fk_share_grants_share_key_album_shares; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_grants
    ADD CONSTRAINT fk_share_grants_share_key_album_shares FOREIGN KEY (share_key) REFERENCES public.album_shares(share_key) ON DELETE CASCADE;


--
-- Name: share_link_photos fk_share_link_photos_link_key_share_links; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_link_photos
    ADD CONSTRAINT fk_share_link_photos_link_key_share_links FOREIGN KEY (link_key) REFERENCES public.share_links(link_key) ON DELETE CASCADE;


--
-- Name: share_link_photos fk_share_link_photos_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_link_photos
    ADD CONSTRAINT fk_share_link_photos_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: share_link_photos fk_share_link_photos_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_link_photos
    ADD CONSTRAINT fk_share_link_photos_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: share_link_sessions fk_share_link_sessions_link_key_share_links; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_link_sessions
    ADD CONSTRAINT fk_share_link_sessions_link_key_share_links FOREIGN KEY (link_key) REFERENCES public.share_links(link_key) ON DELETE CASCADE;


--
-- Name: share_link_sessions fk_share_link_sessions_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_link_sessions
    ADD CONSTRAINT fk_share_link_sessions_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: share_links fk_share_links_created_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_links
    ADD CONSTRAINT fk_share_links_created_by_user_key_users FOREIGN KEY (created_by_user_key) REFERENCES public.users(user_key) ON DELETE SET NULL;


--
-- Name: share_links fk_share_links_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_links
    ADD CONSTRAINT fk_share_links_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: share_links fk_share_links_share_key_album_shares; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.share_links
    ADD CONSTRAINT fk_share_links_share_key_album_shares FOREIGN KEY (share_key) REFERENCES public.album_shares(share_key) ON DELETE CASCADE;


--
-- Name: smart_album_overrides fk_smart_album_overrides_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.smart_album_overrides
    ADD CONSTRAINT fk_smart_album_overrides_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: smart_album_overrides fk_smart_album_overrides_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.smart_album_overrides
    ADD CONSTRAINT fk_smart_album_overrides_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: smart_album_overrides fk_smart_album_overrides_smart_album_key_smart_albums; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.smart_album_overrides
    ADD CONSTRAINT fk_smart_album_overrides_smart_album_key_smart_albums FOREIGN KEY (smart_album_key) REFERENCES public.smart_albums(smart_album_key) ON DELETE CASCADE;


--
-- Name: smart_albums fk_smart_albums_calendar_event_key_calendar_events; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.smart_albums
    ADD CONSTRAINT fk_smart_albums_calendar_event_key_calendar_events FOREIGN KEY (calendar_event_key) REFERENCES public.calendar_events(calendar_event_key) ON DELETE SET NULL;


--
-- Name: smart_albums fk_smart_albums_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.smart_albums
    ADD CONSTRAINT fk_smart_albums_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: still_box_texts fk_still_box_texts_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.still_box_texts
    ADD CONSTRAINT fk_still_box_texts_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: still_box_texts fk_still_box_texts_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.still_box_texts
    ADD CONSTRAINT fk_still_box_texts_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: still_box_texts fk_still_box_texts_still_box_key_video_still_boxes; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.still_box_texts
    ADD CONSTRAINT fk_still_box_texts_still_box_key_video_still_boxes FOREIGN KEY (still_box_key) REFERENCES public.video_still_boxes(still_box_key) ON DELETE CASCADE;


--
-- Name: storage_tree_links fk_storage_tree_links_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.storage_tree_links
    ADD CONSTRAINT fk_storage_tree_links_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: storage_tree_links fk_storage_tree_links_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.storage_tree_links
    ADD CONSTRAINT fk_storage_tree_links_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: stream_worker_claims fk_stream_worker_claims_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.stream_worker_claims
    ADD CONSTRAINT fk_stream_worker_claims_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_box fk_sum_box_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_box
    ADD CONSTRAINT fk_sum_box_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_cluster_card fk_sum_cluster_card_partition_id_cluster_partitions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_card
    ADD CONSTRAINT fk_sum_cluster_card_partition_id_cluster_partitions FOREIGN KEY (partition_id) REFERENCES public.cluster_partitions(id) ON DELETE CASCADE;


--
-- Name: sum_cluster_card fk_sum_cluster_card_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_card
    ADD CONSTRAINT fk_sum_cluster_card_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_cluster_class fk_sum_cluster_class_partition_id_cluster_partitions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_class
    ADD CONSTRAINT fk_sum_cluster_class_partition_id_cluster_partitions FOREIGN KEY (partition_id) REFERENCES public.cluster_partitions(id) ON DELETE CASCADE;


--
-- Name: sum_cluster_class fk_sum_cluster_class_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_class
    ADD CONSTRAINT fk_sum_cluster_class_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_cluster_dup fk_sum_cluster_dup_partition_id_cluster_partitions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_dup
    ADD CONSTRAINT fk_sum_cluster_dup_partition_id_cluster_partitions FOREIGN KEY (partition_id) REFERENCES public.cluster_partitions(id) ON DELETE CASCADE;


--
-- Name: sum_cluster_dup fk_sum_cluster_dup_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_dup
    ADD CONSTRAINT fk_sum_cluster_dup_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_cluster_dup fk_sum_cluster_dup_run_id_near_dup_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_dup
    ADD CONSTRAINT fk_sum_cluster_dup_run_id_near_dup_runs FOREIGN KEY (run_id) REFERENCES public.near_dup_runs(id) ON DELETE CASCADE;


--
-- Name: sum_cluster fk_sum_cluster_partition_id_cluster_partitions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster
    ADD CONSTRAINT fk_sum_cluster_partition_id_cluster_partitions FOREIGN KEY (partition_id) REFERENCES public.cluster_partitions(id) ON DELETE CASCADE;


--
-- Name: sum_cluster fk_sum_cluster_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster
    ADD CONSTRAINT fk_sum_cluster_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_cluster_review fk_sum_cluster_review_partition_id_cluster_partitions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_review
    ADD CONSTRAINT fk_sum_cluster_review_partition_id_cluster_partitions FOREIGN KEY (partition_id) REFERENCES public.cluster_partitions(id) ON DELETE CASCADE;


--
-- Name: sum_cluster_review fk_sum_cluster_review_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_cluster_review
    ADD CONSTRAINT fk_sum_cluster_review_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_deltas fk_sum_deltas_partition_id_cluster_partitions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_deltas
    ADD CONSTRAINT fk_sum_deltas_partition_id_cluster_partitions FOREIGN KEY (partition_id) REFERENCES public.cluster_partitions(id) ON DELETE CASCADE;


--
-- Name: sum_deltas fk_sum_deltas_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_deltas
    ADD CONSTRAINT fk_sum_deltas_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_deltas fk_sum_deltas_run_id_near_dup_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_deltas
    ADD CONSTRAINT fk_sum_deltas_run_id_near_dup_runs FOREIGN KEY (run_id) REFERENCES public.near_dup_runs(id) ON DELETE CASCADE;


--
-- Name: sum_items fk_sum_items_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_items
    ADD CONSTRAINT fk_sum_items_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_photos fk_sum_photos_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_photos
    ADD CONSTRAINT fk_sum_photos_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_region fk_sum_region_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_region
    ADD CONSTRAINT fk_sum_region_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_review fk_sum_review_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_review
    ADD CONSTRAINT fk_sum_review_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: sum_timeline fk_sum_timeline_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sum_timeline
    ADD CONSTRAINT fk_sum_timeline_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: text_lines fk_text_lines_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.text_lines
    ADD CONSTRAINT fk_text_lines_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: text_lines fk_text_lines_item_key_items; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.text_lines
    ADD CONSTRAINT fk_text_lines_item_key_items FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: text_lines fk_text_lines_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.text_lines
    ADD CONSTRAINT fk_text_lines_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: text_lines fk_text_lines_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.text_lines
    ADD CONSTRAINT fk_text_lines_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: text_lines fk_text_lines_video_frame_key_video_frames; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.text_lines
    ADD CONSTRAINT fk_text_lines_video_frame_key_video_frames FOREIGN KEY (video_frame_key) REFERENCES public.video_frames(video_frame_key) ON DELETE CASCADE;


--
-- Name: training_runs fk_training_runs_dataset_export_id_dataset_exports; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.training_runs
    ADD CONSTRAINT fk_training_runs_dataset_export_id_dataset_exports FOREIGN KEY (dataset_export_id) REFERENCES public.dataset_exports(id) ON DELETE SET NULL;


--
-- Name: training_runs fk_training_runs_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.training_runs
    ADD CONSTRAINT fk_training_runs_job_id_jobs FOREIGN KEY (job_id) REFERENCES public.jobs(id);


--
-- Name: training_runs fk_training_runs_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.training_runs
    ADD CONSTRAINT fk_training_runs_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: user_group_members fk_user_group_members_group_key_user_groups; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_group_members
    ADD CONSTRAINT fk_user_group_members_group_key_user_groups FOREIGN KEY (group_key) REFERENCES public.user_groups(group_key) ON DELETE CASCADE;


--
-- Name: user_group_members fk_user_group_members_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_group_members
    ADD CONSTRAINT fk_user_group_members_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: user_groups fk_user_groups_owner_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_groups
    ADD CONSTRAINT fk_user_groups_owner_user_key_users FOREIGN KEY (owner_user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: user_sessions fk_user_sessions_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_sessions
    ADD CONSTRAINT fk_user_sessions_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: user_source_roots fk_user_source_roots_granted_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_source_roots
    ADD CONSTRAINT fk_user_source_roots_granted_by_user_key_users FOREIGN KEY (granted_by_user_key) REFERENCES public.users(user_key);


--
-- Name: user_source_roots fk_user_source_roots_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_source_roots
    ADD CONSTRAINT fk_user_source_roots_user_key_users FOREIGN KEY (user_key) REFERENCES public.users(user_key) ON DELETE CASCADE;


--
-- Name: users fk_users_created_by_user_key_users; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.users
    ADD CONSTRAINT fk_users_created_by_user_key_users FOREIGN KEY (created_by_user_key) REFERENCES public.users(user_key);


--
-- Name: vector_gaps fk_vector_gaps_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vector_gaps
    ADD CONSTRAINT fk_vector_gaps_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: vector_gaps fk_vector_gaps_space_id_embedding_spaces; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vector_gaps
    ADD CONSTRAINT fk_vector_gaps_space_id_embedding_spaces FOREIGN KEY (space_id) REFERENCES public.embedding_spaces(id) ON DELETE CASCADE;


--
-- Name: video_caption_text fk_video_caption_text_caption_key_video_captions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_caption_text
    ADD CONSTRAINT fk_video_caption_text_caption_key_video_captions FOREIGN KEY (caption_key) REFERENCES public.video_captions(caption_key) ON DELETE CASCADE;


--
-- Name: video_caption_text fk_video_caption_text_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_caption_text
    ADD CONSTRAINT fk_video_caption_text_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: video_captions fk_video_captions_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_captions
    ADD CONSTRAINT fk_video_captions_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: video_captions fk_video_captions_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_captions
    ADD CONSTRAINT fk_video_captions_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: video_face_tracks fk_video_face_tracks_exemplar_face_key_faces; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_face_tracks
    ADD CONSTRAINT fk_video_face_tracks_exemplar_face_key_faces FOREIGN KEY (exemplar_face_key) REFERENCES public.faces(face_key) ON DELETE CASCADE;


--
-- Name: video_face_tracks fk_video_face_tracks_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_face_tracks
    ADD CONSTRAINT fk_video_face_tracks_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: video_face_tracks fk_video_face_tracks_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_face_tracks
    ADD CONSTRAINT fk_video_face_tracks_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: video_frames fk_video_frames_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_frames
    ADD CONSTRAINT fk_video_frames_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: video_frames fk_video_frames_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_frames
    ADD CONSTRAINT fk_video_frames_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: video_highlights fk_video_highlights_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_highlights
    ADD CONSTRAINT fk_video_highlights_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: video_highlights fk_video_highlights_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_highlights
    ADD CONSTRAINT fk_video_highlights_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: video_object_tracks fk_video_object_tracks_best_still_box_key_video_still_boxes; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_object_tracks
    ADD CONSTRAINT fk_video_object_tracks_best_still_box_key_video_still_boxes FOREIGN KEY (best_still_box_key) REFERENCES public.video_still_boxes(still_box_key) ON DELETE SET NULL;


--
-- Name: video_object_tracks fk_video_object_tracks_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_object_tracks
    ADD CONSTRAINT fk_video_object_tracks_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: video_object_tracks fk_video_object_tracks_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_object_tracks
    ADD CONSTRAINT fk_video_object_tracks_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: video_playables fk_video_playables_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_playables
    ADD CONSTRAINT fk_video_playables_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: video_playables fk_video_playables_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_playables
    ADD CONSTRAINT fk_video_playables_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: video_still_boxes fk_video_still_boxes_analyser_id_analysers; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_still_boxes
    ADD CONSTRAINT fk_video_still_boxes_analyser_id_analysers FOREIGN KEY (analyser_id) REFERENCES public.analysers(analyser_id);


--
-- Name: video_still_boxes fk_video_still_boxes_parent_still_box_key_video_still_boxes; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_still_boxes
    ADD CONSTRAINT fk_video_still_boxes_parent_still_box_key_video_still_boxes FOREIGN KEY (parent_still_box_key) REFERENCES public.video_still_boxes(still_box_key) ON DELETE CASCADE;


--
-- Name: video_still_boxes fk_video_still_boxes_photo_key_photos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_still_boxes
    ADD CONSTRAINT fk_video_still_boxes_photo_key_photos FOREIGN KEY (photo_key) REFERENCES public.photos(photo_key) ON DELETE CASCADE;


--
-- Name: video_still_boxes fk_video_still_boxes_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_still_boxes
    ADD CONSTRAINT fk_video_still_boxes_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: video_still_boxes fk_video_still_boxes_video_frame_key_video_frames; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_still_boxes
    ADD CONSTRAINT fk_video_still_boxes_video_frame_key_video_frames FOREIGN KEY (video_frame_key) REFERENCES public.video_frames(video_frame_key) ON DELETE CASCADE;


--
-- Name: vlm_endpoint_probes fk_vlm_endpoint_probes_config_id_config_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vlm_endpoint_probes
    ADD CONSTRAINT fk_vlm_endpoint_probes_config_id_config_documents FOREIGN KEY (config_id) REFERENCES public.config_documents(id) ON DELETE CASCADE;


--
-- Name: vlm_endpoint_probes fk_vlm_endpoint_probes_config_id_revision_config_revisions; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vlm_endpoint_probes
    ADD CONSTRAINT fk_vlm_endpoint_probes_config_id_revision_config_revisions FOREIGN KEY (config_id, revision) REFERENCES public.config_revisions(config_id, revision) ON DELETE CASCADE;


--
-- Name: vlm_usage_hourly fk_vlm_usage_hourly_endpoint_config_id_config_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vlm_usage_hourly
    ADD CONSTRAINT fk_vlm_usage_hourly_endpoint_config_id_config_documents FOREIGN KEY (endpoint_config_id) REFERENCES public.config_documents(id) ON DELETE CASCADE;


--
-- Name: vlm_usage_hourly fk_vlm_usage_hourly_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vlm_usage_hourly
    ADD CONSTRAINT fk_vlm_usage_hourly_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: item_box_text item_box_text_item_key_fkey; Type: FK CONSTRAINT; Schema: txt; Owner: -
--

ALTER TABLE ONLY txt.item_box_text
    ADD CONSTRAINT item_box_text_item_key_fkey FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: item_box_text item_box_text_project_id_fkey; Type: FK CONSTRAINT; Schema: txt; Owner: -
--

ALTER TABLE ONLY txt.item_box_text
    ADD CONSTRAINT item_box_text_project_id_fkey FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: item_line_text item_line_text_item_key_fkey; Type: FK CONSTRAINT; Schema: txt; Owner: -
--

ALTER TABLE ONLY txt.item_line_text
    ADD CONSTRAINT item_line_text_item_key_fkey FOREIGN KEY (item_key) REFERENCES public.items(item_key) ON DELETE CASCADE;


--
-- Name: item_line_text item_line_text_project_id_fkey; Type: FK CONSTRAINT; Schema: txt; Owner: -
--

ALTER TABLE ONLY txt.item_line_text
    ADD CONSTRAINT item_line_text_project_id_fkey FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: album_shares; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.album_shares ENABLE ROW LEVEL SECURITY;

--
-- Name: analysis_ledger; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.analysis_ledger ENABLE ROW LEVEL SECURITY;

--
-- Name: api_keys; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.api_keys ENABLE ROW LEVEL SECURITY;

--
-- Name: assist_answers; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assist_answers ENABLE ROW LEVEL SECURITY;

--
-- Name: assist_loop_budget_ledger; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assist_loop_budget_ledger ENABLE ROW LEVEL SECURITY;

--
-- Name: assist_loop_budgets; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assist_loop_budgets ENABLE ROW LEVEL SECURITY;

--
-- Name: assist_loop_iterations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assist_loop_iterations ENABLE ROW LEVEL SECURITY;

--
-- Name: assist_loop_nodes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assist_loop_nodes ENABLE ROW LEVEL SECURITY;

--
-- Name: assist_loop_proposals; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assist_loop_proposals ENABLE ROW LEVEL SECURITY;

--
-- Name: assist_loop_reviews; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assist_loop_reviews ENABLE ROW LEVEL SECURITY;

--
-- Name: assist_loop_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assist_loop_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: assist_loop_selections; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assist_loop_selections ENABLE ROW LEVEL SECURITY;

--
-- Name: audit_events; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.audit_events ENABLE ROW LEVEL SECURITY;

--
-- Name: auth_flows; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.auth_flows ENABLE ROW LEVEL SECURITY;

--
-- Name: automation_cursors; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.automation_cursors ENABLE ROW LEVEL SECURITY;

--
-- Name: automation_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.automation_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: bakeoff_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.bakeoff_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: box_state; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.box_state ENABLE ROW LEVEL SECURITY;

--
-- Name: box_texts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.box_texts ENABLE ROW LEVEL SECURITY;

--
-- Name: calendar_accounts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.calendar_accounts ENABLE ROW LEVEL SECURITY;

--
-- Name: calendar_events; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.calendar_events ENABLE ROW LEVEL SECURITY;

--
-- Name: calendar_matches; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.calendar_matches ENABLE ROW LEVEL SECURITY;

--
-- Name: calendar_sources; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.calendar_sources ENABLE ROW LEVEL SECURITY;

--
-- Name: camera_clocks; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.camera_clocks ENABLE ROW LEVEL SECURITY;

--
-- Name: claims; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.claims ENABLE ROW LEVEL SECURITY;

--
-- Name: class_opinions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.class_opinions ENABLE ROW LEVEL SECURITY;

--
-- Name: class_registries; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.class_registries ENABLE ROW LEVEL SECURITY;

--
-- Name: cluster_activation_events; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.cluster_activation_events ENABLE ROW LEVEL SECURITY;

--
-- Name: cluster_activations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.cluster_activations ENABLE ROW LEVEL SECURITY;

--
-- Name: cluster_calibrations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.cluster_calibrations ENABLE ROW LEVEL SECURITY;

--
-- Name: cluster_identities; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.cluster_identities ENABLE ROW LEVEL SECURITY;

--
-- Name: cluster_memberships; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.cluster_memberships ENABLE ROW LEVEL SECURITY;

--
-- Name: cluster_partitions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.cluster_partitions ENABLE ROW LEVEL SECURITY;

--
-- Name: combine_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.combine_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: combine_sources; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.combine_sources ENABLE ROW LEVEL SECURITY;

--
-- Name: config_activation_events; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.config_activation_events ENABLE ROW LEVEL SECURITY;

--
-- Name: config_activations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.config_activations ENABLE ROW LEVEL SECURITY;

--
-- Name: config_documents; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.config_documents ENABLE ROW LEVEL SECURITY;

--
-- Name: config_revisions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.config_revisions ENABLE ROW LEVEL SECURITY;

--
-- Name: config_runtime_reports; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.config_runtime_reports ENABLE ROW LEVEL SECURITY;

--
-- Name: dataset_export_photos; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.dataset_export_photos ENABLE ROW LEVEL SECURITY;

--
-- Name: dataset_exports; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.dataset_exports ENABLE ROW LEVEL SECURITY;

--
-- Name: dataset_import_images; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.dataset_import_images ENABLE ROW LEVEL SECURITY;

--
-- Name: dataset_imports; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.dataset_imports ENABLE ROW LEVEL SECURITY;

--
-- Name: dataset_uploads; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.dataset_uploads ENABLE ROW LEVEL SECURITY;

--
-- Name: detections; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.detections ENABLE ROW LEVEL SECURITY;

--
-- Name: embedding_evaluation_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.embedding_evaluation_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: embedding_reindex_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.embedding_reindex_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: embedding_spaces; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.embedding_spaces ENABLE ROW LEVEL SECURITY;

--
-- Name: entities; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.entities ENABLE ROW LEVEL SECURITY;

--
-- Name: entity_edges; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.entity_edges ENABLE ROW LEVEL SECURITY;

--
-- Name: entity_relations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.entity_relations ENABLE ROW LEVEL SECURITY;

--
-- Name: entity_state; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.entity_state ENABLE ROW LEVEL SECURITY;

--
-- Name: erased_originals; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.erased_originals ENABLE ROW LEVEL SECURITY;

--
-- Name: erasure_jobs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.erasure_jobs ENABLE ROW LEVEL SECURITY;

--
-- Name: event_details; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.event_details ENABLE ROW LEVEL SECURITY;

--
-- Name: event_meanings; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.event_meanings ENABLE ROW LEVEL SECURITY;

--
-- Name: events; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.events ENABLE ROW LEVEL SECURITY;

--
-- Name: exclusion_audit; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.exclusion_audit ENABLE ROW LEVEL SECURITY;

--
-- Name: exclusion_candidates; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.exclusion_candidates ENABLE ROW LEVEL SECURITY;

--
-- Name: exclusion_rules; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.exclusion_rules ENABLE ROW LEVEL SECURITY;

--
-- Name: face_state; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.face_state ENABLE ROW LEVEL SECURITY;

--
-- Name: faces; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.faces ENABLE ROW LEVEL SECURITY;

--
-- Name: featured_log; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.featured_log ENABLE ROW LEVEL SECURITY;

--
-- Name: following_alert_sightings; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.following_alert_sightings ENABLE ROW LEVEL SECURITY;

--
-- Name: following_alerts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.following_alerts ENABLE ROW LEVEL SECURITY;

--
-- Name: following_known; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.following_known ENABLE ROW LEVEL SECURITY;

--
-- Name: gpu_reservations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.gpu_reservations ENABLE ROW LEVEL SECURITY;

--
-- Name: group_details; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.group_details ENABLE ROW LEVEL SECURITY;

--
-- Name: holdout_freezes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.holdout_freezes ENABLE ROW LEVEL SECURITY;

--
-- Name: holdout_near_dup_moves; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.holdout_near_dup_moves ENABLE ROW LEVEL SECURITY;

--
-- Name: holiday_details; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.holiday_details ENABLE ROW LEVEL SECURITY;

--
-- Name: ingest_source_files; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.ingest_source_files ENABLE ROW LEVEL SECURITY;

--
-- Name: ingest_sources; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.ingest_sources ENABLE ROW LEVEL SECURITY;

--
-- Name: item_notes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.item_notes ENABLE ROW LEVEL SECURITY;

--
-- Name: item_projections; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.item_projections ENABLE ROW LEVEL SECURITY;

--
-- Name: item_region_results; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.item_region_results ENABLE ROW LEVEL SECURITY;

--
-- Name: item_scores; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.item_scores ENABLE ROW LEVEL SECURITY;

--
-- Name: item_state; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.item_state ENABLE ROW LEVEL SECURITY;

--
-- Name: items; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.items ENABLE ROW LEVEL SECURITY;

--
-- Name: job_attempts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.job_attempts ENABLE ROW LEVEL SECURITY;

--
-- Name: job_items; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.job_items ENABLE ROW LEVEL SECURITY;

--
-- Name: jobs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.jobs ENABLE ROW LEVEL SECURITY;

--
-- Name: label_operations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.label_operations ENABLE ROW LEVEL SECURITY;

--
-- Name: library_health_findings; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.library_health_findings ENABLE ROW LEVEL SECURITY;

--
-- Name: library_import_items; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.library_import_items ENABLE ROW LEVEL SECURITY;

--
-- Name: library_statistics; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.library_statistics ENABLE ROW LEVEL SECURITY;

--
-- Name: library_videos; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.library_videos ENABLE ROW LEVEL SECURITY;

--
-- Name: meaning_details; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.meaning_details ENABLE ROW LEVEL SECURITY;

--
-- Name: meaning_keep_out; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.meaning_keep_out ENABLE ROW LEVEL SECURITY;

--
-- Name: media_track_points; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.media_track_points ENABLE ROW LEVEL SECURITY;

--
-- Name: media_tracks; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.media_tracks ENABLE ROW LEVEL SECURITY;

--
-- Name: membership_state; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.membership_state ENABLE ROW LEVEL SECURITY;

--
-- Name: memory_chapters; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.memory_chapters ENABLE ROW LEVEL SECURITY;

--
-- Name: memory_details; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.memory_details ENABLE ROW LEVEL SECURITY;

--
-- Name: memory_member_details; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.memory_member_details ENABLE ROW LEVEL SECURITY;

--
-- Name: memory_surfaced; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.memory_surfaced ENABLE ROW LEVEL SECURITY;

--
-- Name: memory_timelines; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.memory_timelines ENABLE ROW LEVEL SECURITY;

--
-- Name: memory_title_drafts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.memory_title_drafts ENABLE ROW LEVEL SECURITY;

--
-- Name: model_engines; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.model_engines ENABLE ROW LEVEL SECURITY;

--
-- Name: model_shares; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.model_shares ENABLE ROW LEVEL SECURITY;

--
-- Name: models; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.models ENABLE ROW LEVEL SECURITY;

--
-- Name: motion_clips; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.motion_clips ENABLE ROW LEVEL SECURITY;

--
-- Name: music_tracks; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.music_tracks ENABLE ROW LEVEL SECURITY;

--
-- Name: near_dup_edges; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.near_dup_edges ENABLE ROW LEVEL SECURITY;

--
-- Name: near_dup_groups; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.near_dup_groups ENABLE ROW LEVEL SECURITY;

--
-- Name: near_dup_members; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.near_dup_members ENABLE ROW LEVEL SECURITY;

--
-- Name: near_dup_pending; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.near_dup_pending ENABLE ROW LEVEL SECURITY;

--
-- Name: near_dup_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.near_dup_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: notification_outbox; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.notification_outbox ENABLE ROW LEVEL SECURITY;

--
-- Name: notification_prefs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.notification_prefs ENABLE ROW LEVEL SECURITY;

--
-- Name: orphan_files; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.orphan_files ENABLE ROW LEVEL SECURITY;

--
-- Name: outbound_copies; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.outbound_copies ENABLE ROW LEVEL SECURITY;

--
-- Name: album_shares p_album_shares_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_album_shares_project ON public.album_shares USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: analysis_ledger p_analysis_ledger_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_analysis_ledger_project ON public.analysis_ledger USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: api_keys p_api_keys_user; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_api_keys_user ON public.api_keys USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)))) WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: assist_answers p_assist_answers_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_assist_answers_project ON public.assist_answers USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: assist_loop_budget_ledger p_assist_loop_budget_ledger_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_assist_loop_budget_ledger_project ON public.assist_loop_budget_ledger USING ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_budget_ledger.run_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_budget_ledger.run_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: assist_loop_budgets p_assist_loop_budgets_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_assist_loop_budgets_project ON public.assist_loop_budgets USING ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_budgets.run_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_budgets.run_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: assist_loop_iterations p_assist_loop_iterations_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_assist_loop_iterations_project ON public.assist_loop_iterations USING ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_iterations.run_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_iterations.run_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: assist_loop_nodes p_assist_loop_nodes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_assist_loop_nodes_project ON public.assist_loop_nodes USING ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_nodes.run_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_nodes.run_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: assist_loop_proposals p_assist_loop_proposals_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_assist_loop_proposals_project ON public.assist_loop_proposals USING ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_proposals.run_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_proposals.run_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: assist_loop_reviews p_assist_loop_reviews_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_assist_loop_reviews_project ON public.assist_loop_reviews USING ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_reviews.run_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_reviews.run_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: assist_loop_runs p_assist_loop_runs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_assist_loop_runs_project ON public.assist_loop_runs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: assist_loop_selections p_assist_loop_selections_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_assist_loop_selections_project ON public.assist_loop_selections USING ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_selections.run_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.assist_loop_runs x
  WHERE ((x.id = assist_loop_selections.run_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: audit_events p_audit_events_insert; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_audit_events_insert ON public.audit_events FOR INSERT WITH CHECK (( SELECT (public.op_scope_is_deployment() OR (public.op_scope_project() IS NOT NULL))));


--
-- Name: audit_events p_audit_events_read; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_audit_events_read ON public.audit_events FOR SELECT USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (subject_user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: auth_flows p_auth_flows_user; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_auth_flows_user ON public.auth_flows USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)))) WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: automation_cursors p_automation_cursors_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_automation_cursors_project ON public.automation_cursors USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: automation_runs p_automation_runs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_automation_runs_project ON public.automation_runs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: bakeoff_runs p_bakeoff_runs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_bakeoff_runs_project ON public.bakeoff_runs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: box_state p_box_state_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_box_state_project ON public.box_state USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: box_texts p_box_texts_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_box_texts_project ON public.box_texts USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: calendar_accounts p_calendar_accounts_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_calendar_accounts_project ON public.calendar_accounts USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: calendar_events p_calendar_events_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_calendar_events_project ON public.calendar_events USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: calendar_matches p_calendar_matches_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_calendar_matches_project ON public.calendar_matches USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: calendar_sources p_calendar_sources_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_calendar_sources_project ON public.calendar_sources USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: camera_clocks p_camera_clocks_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_camera_clocks_project ON public.camera_clocks USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: claims p_claims_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_claims_project ON public.claims USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: class_opinions p_class_opinions_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_class_opinions_project ON public.class_opinions USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: class_registries p_class_registries_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_class_registries_project ON public.class_registries USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: cluster_activation_events p_cluster_activation_events_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_cluster_activation_events_project ON public.cluster_activation_events USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: cluster_activations p_cluster_activations_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_cluster_activations_project ON public.cluster_activations USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: cluster_calibrations p_cluster_calibrations_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_cluster_calibrations_project ON public.cluster_calibrations USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: cluster_identities p_cluster_identities_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_cluster_identities_project ON public.cluster_identities USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: cluster_memberships p_cluster_memberships_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_cluster_memberships_project ON public.cluster_memberships USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: cluster_partitions p_cluster_partitions_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_cluster_partitions_project ON public.cluster_partitions USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: combine_runs p_combine_runs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_combine_runs_project ON public.combine_runs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (target_project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (target_project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: combine_sources p_combine_sources_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_combine_sources_project ON public.combine_sources USING ((EXISTS ( SELECT 1
   FROM public.combine_runs x
  WHERE ((x.job_id = combine_sources.job_id) AND public.op_scope_allows(x.target_project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.combine_runs x
  WHERE ((x.job_id = combine_sources.job_id) AND public.op_scope_allows(x.target_project_id)))));


--
-- Name: config_activation_events p_config_activation_events_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_config_activation_events_project ON public.config_activation_events USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: config_activations p_config_activations_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_config_activations_project ON public.config_activations USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: config_documents p_config_documents_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_config_documents_project ON public.config_documents USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: config_revisions p_config_revisions_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_config_revisions_project ON public.config_revisions USING ((EXISTS ( SELECT 1
   FROM public.config_documents x
  WHERE ((x.id = config_revisions.config_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.config_documents x
  WHERE ((x.id = config_revisions.config_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: config_runtime_reports p_config_runtime_reports_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_config_runtime_reports_project ON public.config_runtime_reports USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: dataset_export_photos p_dataset_export_photos_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_dataset_export_photos_project ON public.dataset_export_photos USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: dataset_exports p_dataset_exports_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_dataset_exports_project ON public.dataset_exports USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: dataset_import_images p_dataset_import_images_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_dataset_import_images_project ON public.dataset_import_images USING ((EXISTS ( SELECT 1
   FROM public.dataset_imports x
  WHERE ((x.id = dataset_import_images.import_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.dataset_imports x
  WHERE ((x.id = dataset_import_images.import_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: dataset_imports p_dataset_imports_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_dataset_imports_project ON public.dataset_imports USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: dataset_uploads p_dataset_uploads_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_dataset_uploads_project ON public.dataset_uploads USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: detections p_detections_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_detections_project ON public.detections USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: embedding_evaluation_runs p_embedding_evaluation_runs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_embedding_evaluation_runs_project ON public.embedding_evaluation_runs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: embedding_reindex_runs p_embedding_reindex_runs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_embedding_reindex_runs_project ON public.embedding_reindex_runs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: embedding_spaces p_embedding_spaces_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_embedding_spaces_project ON public.embedding_spaces USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: entities p_entities_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_entities_project ON public.entities USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: entity_edges p_entity_edges_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_entity_edges_project ON public.entity_edges USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: entity_relations p_entity_relations_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_entity_relations_project ON public.entity_relations USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: entity_state p_entity_state_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_entity_state_project ON public.entity_state USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: erased_originals p_erased_originals_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_erased_originals_project ON public.erased_originals USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: erasure_jobs p_erasure_jobs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_erasure_jobs_project ON public.erasure_jobs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: event_details p_event_details_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_event_details_project ON public.event_details USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: event_meanings p_event_meanings_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_event_meanings_project ON public.event_meanings USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: events p_events_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_events_project ON public.events USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: exclusion_audit p_exclusion_audit_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_exclusion_audit_project ON public.exclusion_audit USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: exclusion_candidates p_exclusion_candidates_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_exclusion_candidates_project ON public.exclusion_candidates USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: exclusion_rules p_exclusion_rules_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_exclusion_rules_project ON public.exclusion_rules USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: face_state p_face_state_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_face_state_project ON public.face_state USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: faces p_faces_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_faces_project ON public.faces USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: featured_log p_featured_log_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_featured_log_project ON public.featured_log USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: following_alert_sightings p_following_alert_sightings_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_following_alert_sightings_project ON public.following_alert_sightings USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: following_alerts p_following_alerts_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_following_alerts_project ON public.following_alerts USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: following_known p_following_known_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_following_known_project ON public.following_known USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: gpu_reservations p_gpu_reservations_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_gpu_reservations_project ON public.gpu_reservations USING ((EXISTS ( SELECT 1
   FROM public.jobs x
  WHERE ((x.id = gpu_reservations.holder_job_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.jobs x
  WHERE ((x.id = gpu_reservations.holder_job_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: group_details p_group_details_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_group_details_project ON public.group_details USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: holdout_freezes p_holdout_freezes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_holdout_freezes_project ON public.holdout_freezes USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: holdout_near_dup_moves p_holdout_near_dup_moves_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_holdout_near_dup_moves_project ON public.holdout_near_dup_moves USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: holiday_details p_holiday_details_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_holiday_details_project ON public.holiday_details USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: ingest_source_files p_ingest_source_files_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_ingest_source_files_project ON public.ingest_source_files USING ((EXISTS ( SELECT 1
   FROM public.ingest_sources x
  WHERE ((x.id = ingest_source_files.source_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.ingest_sources x
  WHERE ((x.id = ingest_source_files.source_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: ingest_sources p_ingest_sources_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_ingest_sources_project ON public.ingest_sources USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: item_notes p_item_notes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_item_notes_project ON public.item_notes USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: item_projections p_item_projections_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_item_projections_project ON public.item_projections USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: item_region_results p_item_region_results_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_item_region_results_project ON public.item_region_results USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: item_scores p_item_scores_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_item_scores_project ON public.item_scores USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: item_state p_item_state_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_item_state_project ON public.item_state USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: items p_items_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_items_project ON public.items USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: job_attempts p_job_attempts_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_job_attempts_project ON public.job_attempts USING ((EXISTS ( SELECT 1
   FROM public.jobs x
  WHERE ((x.id = job_attempts.job_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.jobs x
  WHERE ((x.id = job_attempts.job_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: job_items p_job_items_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_job_items_project ON public.job_items USING ((EXISTS ( SELECT 1
   FROM public.jobs x
  WHERE ((x.id = job_items.job_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.jobs x
  WHERE ((x.id = job_items.job_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: jobs p_jobs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_jobs_project ON public.jobs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: label_operations p_label_operations_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_label_operations_project ON public.label_operations USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: library_health_findings p_library_health_findings_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_library_health_findings_project ON public.library_health_findings USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: library_import_items p_library_import_items_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_library_import_items_project ON public.library_import_items USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: library_statistics p_library_statistics_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_library_statistics_project ON public.library_statistics USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: library_videos p_library_videos_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_library_videos_project ON public.library_videos USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: meaning_details p_meaning_details_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_meaning_details_project ON public.meaning_details USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: meaning_keep_out p_meaning_keep_out_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_meaning_keep_out_project ON public.meaning_keep_out USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: media_track_points p_media_track_points_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_media_track_points_project ON public.media_track_points USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: media_tracks p_media_tracks_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_media_tracks_project ON public.media_tracks USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: membership_state p_membership_state_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_membership_state_project ON public.membership_state USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: memory_chapters p_memory_chapters_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_memory_chapters_project ON public.memory_chapters USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: memory_details p_memory_details_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_memory_details_project ON public.memory_details USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: memory_member_details p_memory_member_details_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_memory_member_details_project ON public.memory_member_details USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: memory_surfaced p_memory_surfaced_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_memory_surfaced_project ON public.memory_surfaced USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: memory_timelines p_memory_timelines_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_memory_timelines_project ON public.memory_timelines USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: memory_title_drafts p_memory_title_drafts_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_memory_title_drafts_project ON public.memory_title_drafts USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: model_engines p_model_engines_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_model_engines_project ON public.model_engines USING (public.op_scope_allows(public.op_model_project(model_id))) WITH CHECK (public.op_scope_allows(public.op_model_project(model_id)));


--
-- Name: model_engines p_model_engines_shared; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_model_engines_shared ON public.model_engines FOR SELECT USING ((EXISTS ( SELECT 1
   FROM public.models m
  WHERE (m.id = model_engines.model_id))));


--
-- Name: model_shares p_model_shares_consumer; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_model_shares_consumer ON public.model_shares FOR SELECT USING (public.op_scope_allows(consumer_project_id));


--
-- Name: model_shares p_model_shares_owner; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_model_shares_owner ON public.model_shares USING (public.op_scope_allows(public.op_model_project(model_id))) WITH CHECK (public.op_scope_allows(public.op_model_project(model_id)));


--
-- Name: models p_models_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_models_project ON public.models USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: models p_models_shared; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_models_shared ON public.models FOR SELECT USING ((EXISTS ( SELECT 1
   FROM public.model_shares s
  WHERE ((s.model_id = models.id) AND public.op_scope_allows(s.consumer_project_id)))));


--
-- Name: motion_clips p_motion_clips_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_motion_clips_project ON public.motion_clips USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: music_tracks p_music_tracks_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_music_tracks_project ON public.music_tracks USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: near_dup_edges p_near_dup_edges_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_near_dup_edges_project ON public.near_dup_edges USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: near_dup_groups p_near_dup_groups_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_near_dup_groups_project ON public.near_dup_groups USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: near_dup_members p_near_dup_members_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_near_dup_members_project ON public.near_dup_members USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: near_dup_pending p_near_dup_pending_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_near_dup_pending_project ON public.near_dup_pending USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: near_dup_runs p_near_dup_runs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_near_dup_runs_project ON public.near_dup_runs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: notification_outbox p_notification_outbox_delete; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_notification_outbox_delete ON public.notification_outbox FOR DELETE USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: notification_outbox p_notification_outbox_insert; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_notification_outbox_insert ON public.notification_outbox FOR INSERT WITH CHECK (( SELECT (public.op_scope_is_deployment() OR (public.op_scope_project() IS NOT NULL))));


--
-- Name: notification_outbox p_notification_outbox_read; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_notification_outbox_read ON public.notification_outbox FOR SELECT USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: notification_outbox p_notification_outbox_update; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_notification_outbox_update ON public.notification_outbox FOR UPDATE USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)))) WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: notification_prefs p_notification_prefs_user; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_notification_prefs_user ON public.notification_prefs USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)))) WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: orphan_files p_orphan_files_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_orphan_files_project ON public.orphan_files USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: outbound_copies p_outbound_copies_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_outbound_copies_project ON public.outbound_copies USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: partition_clusters p_partition_clusters_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_partition_clusters_project ON public.partition_clusters USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: partner_shares p_partner_shares_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_partner_shares_project ON public.partner_shares USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: passkeys p_passkeys_user; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_passkeys_user ON public.passkeys USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)))) WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: person_details p_person_details_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_person_details_project ON public.person_details USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: person_links p_person_links_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_person_links_project ON public.person_links USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: person_share_optouts p_person_share_optouts_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_person_share_optouts_project ON public.person_share_optouts USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: phone_connect_codes p_phone_connect_codes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_phone_connect_codes_project ON public.phone_connect_codes USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: phone_devices p_phone_devices_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_phone_devices_project ON public.phone_devices USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: phone_hints p_phone_hints_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_phone_hints_project ON public.phone_hints USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: phone_sync_checkpoints p_phone_sync_checkpoints_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_phone_sync_checkpoints_project ON public.phone_sync_checkpoints USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: phone_sync_floors p_phone_sync_floors_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_phone_sync_floors_project ON public.phone_sync_floors USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: phone_sync_marks p_phone_sync_marks_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_phone_sync_marks_project ON public.phone_sync_marks USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: phone_uploads p_phone_uploads_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_phone_uploads_project ON public.phone_uploads USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_capture p_photo_capture_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_capture_project ON public.photo_capture USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_colours p_photo_colours_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_colours_project ON public.photo_colours USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_counts p_photo_counts_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_counts_project ON public.photo_counts USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_derivatives p_photo_derivatives_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_derivatives_project ON public.photo_derivatives USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_exclusions p_photo_exclusions_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_exclusions_project ON public.photo_exclusions USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_exposure p_photo_exposure_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_exposure_project ON public.photo_exposure USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_face_traits p_photo_face_traits_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_face_traits_project ON public.photo_face_traits USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_files p_photo_files_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_files_project ON public.photo_files USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_focus_grids p_photo_focus_grids_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_focus_grids_project ON public.photo_focus_grids USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_places p_photo_places_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_places_project ON public.photo_places USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_provenance p_photo_provenance_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_provenance_project ON public.photo_provenance USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_search p_photo_search_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_search_project ON public.photo_search USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_signals p_photo_signals_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_signals_project ON public.photo_signals USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_state p_photo_state_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_state_project ON public.photo_state USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photos p_photos_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photos_project ON public.photos USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: place_details p_place_details_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_place_details_project ON public.place_details USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: print_documents p_print_documents_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_print_documents_project ON public.print_documents USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: print_members p_print_members_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_print_members_project ON public.print_members USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: print_outputs p_print_outputs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_print_outputs_project ON public.print_outputs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: privacy_policies p_privacy_policies_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_privacy_policies_project ON public.privacy_policies USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: probe_predictions p_probe_predictions_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_probe_predictions_project ON public.probe_predictions USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: project_classes p_project_classes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_project_classes_project ON public.project_classes USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: project_data_sizes p_project_data_sizes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_project_data_sizes_project ON public.project_data_sizes USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: project_keymaps p_project_keymaps_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_project_keymaps_project ON public.project_keymaps USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: project_members p_project_members_scope; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_project_members_scope ON public.project_members USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: project_settings p_project_settings_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_project_settings_project ON public.project_settings USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: project_state p_project_state_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_project_state_project ON public.project_state USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: projection_states p_projection_states_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_projection_states_project ON public.projection_states USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: promotions p_promotions_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_promotions_project ON public.promotions USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: raw_label_clusters p_raw_label_clusters_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_raw_label_clusters_project ON public.raw_label_clusters USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: region_boxes p_region_boxes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_region_boxes_project ON public.region_boxes USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: region_text_runs p_region_text_runs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_region_text_runs_project ON public.region_text_runs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: render_members p_render_members_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_render_members_project ON public.render_members USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: renders p_renders_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_renders_project ON public.renders USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: share_activity p_share_activity_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_share_activity_project ON public.share_activity USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: share_contributions p_share_contributions_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_share_contributions_project ON public.share_contributions USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: share_grant_exits p_share_grant_exits_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_share_grant_exits_project ON public.share_grant_exits USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: share_grants p_share_grants_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_share_grants_project ON public.share_grants USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: share_link_photos p_share_link_photos_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_share_link_photos_project ON public.share_link_photos USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: share_link_sessions p_share_link_sessions_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_share_link_sessions_project ON public.share_link_sessions USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: share_links p_share_links_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_share_links_project ON public.share_links USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: smart_album_overrides p_smart_album_overrides_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_smart_album_overrides_project ON public.smart_album_overrides USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: smart_albums p_smart_albums_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_smart_albums_project ON public.smart_albums USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: still_box_texts p_still_box_texts_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_still_box_texts_project ON public.still_box_texts USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: storage_tree_links p_storage_tree_links_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_storage_tree_links_project ON public.storage_tree_links USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: stream_worker_claims p_stream_worker_claims_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_stream_worker_claims_project ON public.stream_worker_claims USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_box p_sum_box_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_box_project ON public.sum_box USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_cluster_card p_sum_cluster_card_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_cluster_card_project ON public.sum_cluster_card USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_cluster_class p_sum_cluster_class_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_cluster_class_project ON public.sum_cluster_class USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_cluster_dup p_sum_cluster_dup_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_cluster_dup_project ON public.sum_cluster_dup USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_cluster p_sum_cluster_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_cluster_project ON public.sum_cluster USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_cluster_review p_sum_cluster_review_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_cluster_review_project ON public.sum_cluster_review USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_deltas p_sum_deltas_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_deltas_project ON public.sum_deltas USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_items p_sum_items_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_items_project ON public.sum_items USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_photos p_sum_photos_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_photos_project ON public.sum_photos USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_region p_sum_region_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_region_project ON public.sum_region USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_review p_sum_review_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_review_project ON public.sum_review USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: sum_timeline p_sum_timeline_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_sum_timeline_project ON public.sum_timeline USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: text_lines p_text_lines_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_text_lines_project ON public.text_lines USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: training_runs p_training_runs_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_training_runs_project ON public.training_runs USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: user_group_members p_user_group_members_delete; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_user_group_members_delete ON public.user_group_members FOR DELETE USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (EXISTS ( SELECT 1
   FROM public.user_groups g
  WHERE ((g.group_key = user_group_members.group_key) AND (g.owner_user_key = ( SELECT public.op_scope_user() AS op_scope_user)))))));


--
-- Name: user_group_members p_user_group_members_insert; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_user_group_members_insert ON public.user_group_members FOR INSERT WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (EXISTS ( SELECT 1
   FROM public.user_groups g
  WHERE ((g.group_key = user_group_members.group_key) AND (g.owner_user_key = ( SELECT public.op_scope_user() AS op_scope_user)))))));


--
-- Name: user_group_members p_user_group_members_read; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_user_group_members_read ON public.user_group_members FOR SELECT USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (EXISTS ( SELECT 1
   FROM public.user_groups g
  WHERE ((g.group_key = user_group_members.group_key) AND (g.owner_user_key = ( SELECT public.op_scope_user() AS op_scope_user))))) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: user_groups p_user_groups_owner; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_user_groups_owner ON public.user_groups USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (owner_user_key = ( SELECT public.op_scope_user() AS op_scope_user)))) WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (owner_user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: user_sessions p_user_sessions_user; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_user_sessions_user ON public.user_sessions USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)))) WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: user_source_roots p_user_source_roots_user; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_user_source_roots_user ON public.user_source_roots USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)))) WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: users p_users_user; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_users_user ON public.users USING ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user)))) WITH CHECK ((( SELECT (public.op_scope_is_deployment() AND public.op_actor_is_system())) OR (user_key = ( SELECT public.op_scope_user() AS op_scope_user))));


--
-- Name: vector_gaps p_vector_gaps_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_vector_gaps_project ON public.vector_gaps USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: video_caption_text p_video_caption_text_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_video_caption_text_project ON public.video_caption_text USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: video_captions p_video_captions_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_video_captions_project ON public.video_captions USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: video_face_tracks p_video_face_tracks_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_video_face_tracks_project ON public.video_face_tracks USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: video_frames p_video_frames_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_video_frames_project ON public.video_frames USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: video_highlights p_video_highlights_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_video_highlights_project ON public.video_highlights USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: video_object_tracks p_video_object_tracks_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_video_object_tracks_project ON public.video_object_tracks USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: video_playables p_video_playables_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_video_playables_project ON public.video_playables USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: video_still_boxes p_video_still_boxes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_video_still_boxes_project ON public.video_still_boxes USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: vlm_endpoint_probes p_vlm_endpoint_probes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_vlm_endpoint_probes_project ON public.vlm_endpoint_probes USING ((EXISTS ( SELECT 1
   FROM public.config_documents x
  WHERE ((x.id = vlm_endpoint_probes.config_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.config_documents x
  WHERE ((x.id = vlm_endpoint_probes.config_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: vlm_usage_hourly p_vlm_usage_hourly_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_vlm_usage_hourly_project ON public.vlm_usage_hourly USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: partition_clusters; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.partition_clusters ENABLE ROW LEVEL SECURITY;

--
-- Name: partner_shares; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.partner_shares ENABLE ROW LEVEL SECURITY;

--
-- Name: passkeys; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.passkeys ENABLE ROW LEVEL SECURITY;

--
-- Name: person_details; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.person_details ENABLE ROW LEVEL SECURITY;

--
-- Name: person_links; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.person_links ENABLE ROW LEVEL SECURITY;

--
-- Name: person_share_optouts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.person_share_optouts ENABLE ROW LEVEL SECURITY;

--
-- Name: phone_connect_codes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.phone_connect_codes ENABLE ROW LEVEL SECURITY;

--
-- Name: phone_devices; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.phone_devices ENABLE ROW LEVEL SECURITY;

--
-- Name: phone_hints; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.phone_hints ENABLE ROW LEVEL SECURITY;

--
-- Name: phone_sync_checkpoints; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.phone_sync_checkpoints ENABLE ROW LEVEL SECURITY;

--
-- Name: phone_sync_floors; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.phone_sync_floors ENABLE ROW LEVEL SECURITY;

--
-- Name: phone_sync_marks; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.phone_sync_marks ENABLE ROW LEVEL SECURITY;

--
-- Name: phone_uploads; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.phone_uploads ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_capture; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_capture ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_colours; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_colours ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_counts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_counts ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_derivatives; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_derivatives ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_exclusions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_exclusions ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_exposure; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_exposure ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_face_traits; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_face_traits ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_files; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_files ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_focus_grids; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_focus_grids ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_places; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_places ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_provenance; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_provenance ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_search; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_search ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_signals; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_signals ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_state; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_state ENABLE ROW LEVEL SECURITY;

--
-- Name: photos; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photos ENABLE ROW LEVEL SECURITY;

--
-- Name: place_details; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.place_details ENABLE ROW LEVEL SECURITY;

--
-- Name: print_documents; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.print_documents ENABLE ROW LEVEL SECURITY;

--
-- Name: print_members; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.print_members ENABLE ROW LEVEL SECURITY;

--
-- Name: print_outputs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.print_outputs ENABLE ROW LEVEL SECURITY;

--
-- Name: privacy_policies; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.privacy_policies ENABLE ROW LEVEL SECURITY;

--
-- Name: probe_predictions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.probe_predictions ENABLE ROW LEVEL SECURITY;

--
-- Name: project_classes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.project_classes ENABLE ROW LEVEL SECURITY;

--
-- Name: project_data_sizes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.project_data_sizes ENABLE ROW LEVEL SECURITY;

--
-- Name: project_keymaps; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.project_keymaps ENABLE ROW LEVEL SECURITY;

--
-- Name: project_members; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.project_members ENABLE ROW LEVEL SECURITY;

--
-- Name: project_settings; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.project_settings ENABLE ROW LEVEL SECURITY;

--
-- Name: project_state; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.project_state ENABLE ROW LEVEL SECURITY;

--
-- Name: projection_states; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.projection_states ENABLE ROW LEVEL SECURITY;

--
-- Name: promotions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.promotions ENABLE ROW LEVEL SECURITY;

--
-- Name: raw_label_clusters; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.raw_label_clusters ENABLE ROW LEVEL SECURITY;

--
-- Name: region_boxes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.region_boxes ENABLE ROW LEVEL SECURITY;

--
-- Name: region_text_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.region_text_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: render_members; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.render_members ENABLE ROW LEVEL SECURITY;

--
-- Name: renders; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.renders ENABLE ROW LEVEL SECURITY;

--
-- Name: share_activity; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.share_activity ENABLE ROW LEVEL SECURITY;

--
-- Name: share_contributions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.share_contributions ENABLE ROW LEVEL SECURITY;

--
-- Name: share_grant_exits; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.share_grant_exits ENABLE ROW LEVEL SECURITY;

--
-- Name: share_grants; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.share_grants ENABLE ROW LEVEL SECURITY;

--
-- Name: share_link_photos; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.share_link_photos ENABLE ROW LEVEL SECURITY;

--
-- Name: share_link_sessions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.share_link_sessions ENABLE ROW LEVEL SECURITY;

--
-- Name: share_links; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.share_links ENABLE ROW LEVEL SECURITY;

--
-- Name: smart_album_overrides; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.smart_album_overrides ENABLE ROW LEVEL SECURITY;

--
-- Name: smart_albums; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.smart_albums ENABLE ROW LEVEL SECURITY;

--
-- Name: still_box_texts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.still_box_texts ENABLE ROW LEVEL SECURITY;

--
-- Name: storage_tree_links; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.storage_tree_links ENABLE ROW LEVEL SECURITY;

--
-- Name: stream_worker_claims; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.stream_worker_claims ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_box; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_box ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_cluster; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_cluster ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_cluster_card; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_cluster_card ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_cluster_class; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_cluster_class ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_cluster_dup; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_cluster_dup ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_cluster_review; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_cluster_review ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_deltas; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_deltas ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_items; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_items ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_photos; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_photos ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_region; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_region ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_review; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_review ENABLE ROW LEVEL SECURITY;

--
-- Name: sum_timeline; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sum_timeline ENABLE ROW LEVEL SECURITY;

--
-- Name: text_lines; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.text_lines ENABLE ROW LEVEL SECURITY;

--
-- Name: training_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.training_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: user_group_members; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.user_group_members ENABLE ROW LEVEL SECURITY;

--
-- Name: user_groups; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.user_groups ENABLE ROW LEVEL SECURITY;

--
-- Name: user_sessions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.user_sessions ENABLE ROW LEVEL SECURITY;

--
-- Name: user_source_roots; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.user_source_roots ENABLE ROW LEVEL SECURITY;

--
-- Name: users; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.users ENABLE ROW LEVEL SECURITY;

--
-- Name: vector_gaps; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.vector_gaps ENABLE ROW LEVEL SECURITY;

--
-- Name: video_caption_text; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.video_caption_text ENABLE ROW LEVEL SECURITY;

--
-- Name: video_captions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.video_captions ENABLE ROW LEVEL SECURITY;

--
-- Name: video_face_tracks; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.video_face_tracks ENABLE ROW LEVEL SECURITY;

--
-- Name: video_frames; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.video_frames ENABLE ROW LEVEL SECURITY;

--
-- Name: video_highlights; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.video_highlights ENABLE ROW LEVEL SECURITY;

--
-- Name: video_object_tracks; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.video_object_tracks ENABLE ROW LEVEL SECURITY;

--
-- Name: video_playables; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.video_playables ENABLE ROW LEVEL SECURITY;

--
-- Name: video_still_boxes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.video_still_boxes ENABLE ROW LEVEL SECURITY;

--
-- Name: vlm_endpoint_probes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.vlm_endpoint_probes ENABLE ROW LEVEL SECURITY;

--
-- Name: vlm_usage_hourly; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.vlm_usage_hourly ENABLE ROW LEVEL SECURITY;

--
-- Name: item_box_text; Type: ROW SECURITY; Schema: txt; Owner: -
--

ALTER TABLE txt.item_box_text ENABLE ROW LEVEL SECURITY;

--
-- Name: item_line_text; Type: ROW SECURITY; Schema: txt; Owner: -
--

ALTER TABLE txt.item_line_text ENABLE ROW LEVEL SECURITY;

--
-- Name: item_box_text p_item_box_text_project; Type: POLICY; Schema: txt; Owner: -
--

CREATE POLICY p_item_box_text_project ON txt.item_box_text USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: item_line_text p_item_line_text_project; Type: POLICY; Schema: txt; Owner: -
--

CREATE POLICY p_item_line_text_project ON txt.item_line_text USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- PostgreSQL database dump complete
--

\unrestrict opschemahead
