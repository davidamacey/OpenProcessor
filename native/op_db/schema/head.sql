-- alembic revision: 0030_collection_words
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
-- Name: op_model_project(uuid); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.op_model_project(mid uuid) RETURNS uuid
    LANGUAGE sql STABLE SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $$
      SELECT project_id FROM models WHERE id = mid $$;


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
-- Name: project_data_sizes_apply(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.project_data_sizes_apply() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'public', 'pg_temp'
    AS $_$
  DECLARE
    the_slot smallint := (hashtext(TG_TABLE_NAME::text || pg_current_xact_id()::text) & 15)::smallint;
    row_size text := CASE TG_ARGV[0] WHEN 'items' THEN '8 + 16 + 8 + 16 + 4 + 4 + 4 + 8 + 4 + 2' WHEN 'text_lines' THEN '8 + 16 + 8 + 8 + 4 + 2 + octet_length(r.text) + coalesce(octet_length(r.text_raw), 0) + 4 * cardinality(r.box_norm) + 4 * coalesce(cardinality(r.polygon), 0) + 4 + 4 + 4 + coalesce(octet_length(r.language), 0)' WHEN 'vector' THEN '8 + 16 + 4 + 2 * vector_dims(r.embedding)' END;
    delta text;
    changed record;
  BEGIN
    IF row_size IS NULL THEN
      RAISE EXCEPTION 'size counter: no row size named %', TG_ARGV[0];
    END IF;
    IF TG_OP = 'INSERT' THEN
      delta := format('SELECT r.project_id, sum(%s)::bigint AS bytes, count(*) AS rows FROM new_rows r GROUP BY r.project_id', row_size);
    ELSIF TG_OP = 'DELETE' THEN
      delta := format('SELECT r.project_id, -sum(%s)::bigint AS bytes, -count(*) AS rows FROM old_rows r GROUP BY r.project_id', row_size);
    ELSE
      delta := format(
        'SELECT u.project_id, sum(u.bytes)::bigint AS bytes, sum(u.rows)::bigint AS rows FROM ('
        'SELECT r.project_id, (%1$s)::bigint AS bytes, 1 AS rows FROM new_rows r UNION ALL '
        'SELECT r.project_id, -(%1$s)::bigint, -1 FROM old_rows r) u GROUP BY u.project_id '
        'HAVING sum(u.bytes) <> 0 OR sum(u.rows) <> 0', row_size);
    END IF;
    FOR changed IN EXECUTE format(
      'SELECT g.* FROM (%s) g WHERE EXISTS (SELECT 1 FROM projects p WHERE p.id = g.project_id) '
      'ORDER BY g.project_id', delta)
    LOOP
      -- a slot row nobody holds: a writer never waits for a lock here, so two transactions that
      -- touch two counted tables in opposite orders cannot deadlock on the counters
      UPDATE project_data_sizes d SET bytes = d.bytes + changed.bytes, rows = d.rows + changed.rows
      WHERE d.project_id = changed.project_id AND d.kind = TG_TABLE_NAME::text AND d.slot = (
        SELECT s.slot FROM project_data_sizes s
        WHERE s.project_id = changed.project_id AND s.kind = TG_TABLE_NAME::text
        ORDER BY s.slot FOR UPDATE SKIP LOCKED LIMIT 1);
      IF NOT FOUND THEN
        -- no slot row, or every one is held: take the slot of this transaction (waits only when that
        -- very row is held)
        INSERT INTO project_data_sizes AS d (project_id, kind, slot, bytes, rows)
        VALUES (changed.project_id, TG_TABLE_NAME::text, the_slot, changed.bytes, changed.rows)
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
    DELETE FROM project_data_sizes WHERE kind = TG_TABLE_NAME::text;
    RETURN NULL;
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
  INSERT INTO txt.item_box_text AS t (item_key, project_id, folds)
    SELECT u.k, v_project, u.f FROM unnest(q_item_keys, q_folds) AS u(k, f)
      JOIN public.items AS i ON i.item_key = u.k AND i.project_id = v_project
     WHERE u.f IS NOT NULL ORDER BY u.k
  ON CONFLICT (item_key) DO UPDATE SET folds = EXCLUDED.folds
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
    CONSTRAINT ck_analysers_kind CHECK ((kind = ANY (ARRAY['detector'::text, 'open_vocab'::text, 'region_stage'::text, 'text_reader'::text, 'vlm'::text, 'classifier'::text, 'probe'::text, 'score'::text, 'projection'::text, 'capture_parser'::text, 'encoder'::text, 'face_detector'::text, 'assist'::text, 'raw_label_clustering'::text, 'import'::text, 'renditions'::text, 'face_grouping'::text, 'geocoder'::text, 'events'::text, 'memories'::text, 'exclusion_sweep'::text, 'text_vote'::text, 'meanings'::text, 'signals'::text])))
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
    reviewer_user_id uuid,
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
    created_by_user_id uuid,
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
    CONSTRAINT ck_box_texts_reader CHECK ((reader = ANY (ARRAY['ocr'::text, 'vlm'::text, 'vote'::text]))),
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
    actor_user_id uuid,
    op_id uuid,
    kind text NOT NULL,
    subject_kind text NOT NULL,
    photo_key bigint,
    subject_crop_id uuid,
    subject_box_id text,
    subject_face_id uuid,
    subject_pair_id uuid,
    subject_video_key bigint,
    subject_entity_key bigint,
    subject_bbox real[],
    subject_machine_bbox real[],
    subject_frame smallint,
    subject_key_hint bigint,
    withdraws_claim_id bigint,
    payload jsonb DEFAULT '{}'::jsonb NOT NULL,
    carried_actor_kind text,
    CONSTRAINT ck_claims_actor_kind CHECK ((actor_kind = ANY (ARRAY['human'::text, 'import'::text, 'combine'::text]))),
    CONSTRAINT ck_claims_box_subject CHECK (((subject_kind <> 'box'::text) OR (subject_box_id IS NOT NULL))),
    CONSTRAINT ck_claims_carried_actor_kind CHECK (((carried_actor_kind IS NULL) OR ((actor_kind = 'combine'::text) AND (carried_actor_kind = ANY (ARRAY['human'::text, 'import'::text]))))),
    CONSTRAINT ck_claims_item_subject CHECK (((subject_kind <> ALL (ARRAY['item'::text, 'box'::text])) OR ((photo_key IS NOT NULL) AND (subject_crop_id IS NOT NULL) AND (subject_bbox IS NOT NULL) AND (subject_frame IS NOT NULL)))),
    CONSTRAINT ck_claims_media_subject CHECK (((subject_kind <> 'media'::text) OR ((photo_key IS NULL) <> (subject_video_key IS NULL)))),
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
    updated_by_user_id uuid,
    CONSTRAINT ck_config_documents_current_revision CHECK ((current_revision >= 1)),
    CONSTRAINT ck_config_documents_kind CHECK ((kind = ANY (ARRAY['prompt_pack'::text, 'region_profile'::text, 'open_vocab_set'::text, 'ingest_profile'::text, 'vlm_endpoint'::text, 'serving_profile'::text, 'cluster_profile'::text, 'assist_loop_preset'::text, 'near_dup_profile'::text, 'culling_profile'::text, 'memories_profile'::text, 'meaning_set'::text, 'memories_ranking'::text]))),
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
    CONSTRAINT ck_deployment_settings_key CHECK ((key = ANY (ARRAY['local_vlm_desired'::text, 'vlm_paused_for_training'::text, 'active_serving_profile'::text, 'upgrade_state'::text])))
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
    CONSTRAINT ck_detections_bbox CHECK ((cardinality(bbox) = 4))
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
    CONSTRAINT ck_embedding_reindex_runs_mode CHECK ((mode = ANY (ARRAY['build'::text, 'backfill'::text, 'clear'::text])))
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
    CONSTRAINT ck_embedding_spaces_target CHECK ((target = ANY (ARRAY['item'::text, 'box'::text, 'frame'::text, 'item_text'::text, 'face'::text])))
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
    CONSTRAINT ck_entities_kind CHECK ((kind = ANY (ARRAY['person'::text, 'place'::text, 'event'::text, 'trip'::text, 'album'::text, 'keyword'::text, 'memory'::text, 'meaning'::text])))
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
);

ALTER TABLE ONLY public.entity_edges FORCE ROW LEVEL SECURITY;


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
);

ALTER TABLE ONLY public.entity_state FORCE ROW LEVEL SECURITY;


--
-- Name: erased_originals; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.erased_originals (
    project_id uuid NOT NULL,
    content_sha256 bytea NOT NULL,
    size_bytes bigint,
    erased_at timestamp with time zone DEFAULT now() NOT NULL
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
    CONSTRAINT ck_erasure_jobs_subject_kind CHECK ((subject_kind = ANY (ARRAY['photo'::text, 'person'::text, 'project'::text, 'identity_text'::text, 'faces_all'::text, 'text_all'::text])))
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
    analyser_id integer NOT NULL
);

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
);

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
    landmarks real[] NOT NULL,
    det_score real NOT NULL,
    quality real,
    yaw_deg real,
    eyes_open boolean,
    side_px integer,
    sharpness real,
    CONSTRAINT ck_faces_landmarks CHECK ((cardinality(landmarks) = 10))
);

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
-- Name: identity_text_policies; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.identity_text_policies (
    project_id uuid NOT NULL,
    mode text NOT NULL,
    raw_retention_days integer,
    revision bigint DEFAULT 1 NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_by text NOT NULL,
    updated_by_user_id uuid,
    CONSTRAINT ck_identity_text_policies_mode CHECK ((mode = ANY (ARRAY['off'::text, 'raw'::text]))),
    CONSTRAINT ck_identity_text_policies_raw_retention_days CHECK (((raw_retention_days IS NULL) OR (raw_retention_days >= 1)))
);

ALTER TABLE ONLY public.identity_text_policies FORCE ROW LEVEL SECURITY;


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
    requested_by_user_id uuid,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    queued_at timestamp with time zone,
    started_at timestamp with time zone,
    finished_at timestamp with time zone,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_jobs_finished_iff_terminal CHECK (((status = ANY (ARRAY['cancelled'::text, 'completed'::text, 'completed_with_errors'::text, 'failed'::text])) = (finished_at IS NOT NULL))),
    CONSTRAINT ck_jobs_idempotency_key CHECK (((length(idempotency_key) >= 8) AND (length(idempotency_key) <= 200))),
    CONSTRAINT ck_jobs_live_has_lease CHECK (((status <> ALL (ARRAY['running'::text, 'cancelling'::text])) OR ((owner IS NOT NULL) AND (lease_expires_at IS NOT NULL)))),
    CONSTRAINT ck_jobs_max_attempts CHECK (((max_attempts >= 1) AND (max_attempts <= 10))),
    CONSTRAINT ck_jobs_pause_reason CHECK ((pause_reason = ANY (ARRAY['user'::text, 'audit'::text, 'budget'::text, 'project_paused'::text, 'vlm_unavailable'::text]))),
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
-- Name: library_videos; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.library_videos (
    video_key bigint NOT NULL,
    project_id uuid NOT NULL,
    video_id uuid DEFAULT uuidv7() NOT NULL,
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
    trashed_at timestamp with time zone,
    tracks_reader text,
    CONSTRAINT ck_library_videos_rotation_deg CHECK (((rotation_deg IS NULL) OR (rotation_deg = ANY (ARRAY[0, 90, 180, 270])))),
    CONSTRAINT ck_library_videos_source_state CHECK ((source_state = ANY (ARRAY['present'::text, 'moved'::text, 'missing'::text]))),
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
    "position" numeric,
    weight real,
    CONSTRAINT ck_membership_state_source CHECK ((source = ANY (ARRAY['machine'::text, 'human'::text])))
);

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
    CONSTRAINT ck_memory_details_kind CHECK ((kind = ANY (ARRAY['on_this_day'::text, 'trip'::text, 'event'::text, 'person'::text, 'holiday'::text, 'birthday'::text, 'calendar'::text, 'theme'::text, 'prompt'::text, 'period'::text, 'rediscover'::text, 'tradition'::text]))),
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
    CONSTRAINT ck_near_dup_groups_purpose CHECK ((purpose = ANY (ARRAY['dedup'::text, 'leak'::text]))),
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
    CONSTRAINT ck_orphan_files_role CHECK ((role = ANY (ARRAY['motion'::text, 'edited'::text, 'recipe'::text, 'raw'::text, 'sidecar'::text]))),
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
-- Name: person_details; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.person_details (
    entity_key bigint NOT NULL,
    project_id uuid NOT NULL,
    birth_month smallint,
    birth_day smallint,
    birth_year smallint,
    CONSTRAINT ck_person_details_birth_day CHECK (((birth_day IS NULL) OR ((birth_day >= 1) AND (birth_day <= 31)))),
    CONSTRAINT ck_person_details_birth_month CHECK (((birth_month IS NULL) OR ((birth_month >= 1) AND (birth_month <= 12)))),
    CONSTRAINT ck_person_details_birth_month_day CHECK (((birth_month IS NULL) = (birth_day IS NULL))),
    CONSTRAINT ck_person_details_birth_year CHECK (((birth_year IS NULL) OR ((birth_year >= 1850) AND (birth_year <= 2200))))
);

ALTER TABLE ONLY public.person_details FORCE ROW LEVEL SECURITY;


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
    CONSTRAINT ck_photo_capture_position_pair CHECK (((lat IS NULL) = (lon IS NULL)))
);

ALTER TABLE ONLY public.photo_capture FORCE ROW LEVEL SECURITY;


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
    CONSTRAINT ck_photo_files_role CHECK ((role = ANY (ARRAY['motion'::text, 'edited'::text, 'recipe'::text, 'raw'::text, 'sidecar'::text]))),
    CONSTRAINT ck_photo_files_source_state CHECK ((source_state = ANY (ARRAY['present'::text, 'moved'::text, 'missing'::text])))
);

ALTER TABLE ONLY public.photo_files FORCE ROW LEVEL SECURITY;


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
    locality text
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
    exposure real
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
    utility_by_metadata boolean DEFAULT false NOT NULL
);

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
    CONSTRAINT ck_photos_content_sha256 CHECK (((content_sha256 IS NULL) OR (length(content_sha256) = 32))),
    CONSTRAINT ck_photos_frame CHECK (((frame >= 1) AND (frame <= 8))),
    CONSTRAINT ck_photos_height CHECK ((height > 0)),
    CONSTRAINT ck_photos_imohash CHECK ((length(imohash) = 16)),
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
    CONSTRAINT ck_privacy_purges_kind CHECK ((kind = ANY (ARRAY['faces'::text, 'ocr'::text, 'photos'::text, 'person'::text, 'project'::text, 'identity_text'::text])))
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
    CONSTRAINT ck_project_state_key CHECK ((key = ANY (ARRAY['cluster_refresh'::text, 'region_drain'::text, 'region_dependency_health'::text, 'vlm_external_ack'::text, 'open_vocab_gate'::text, 'region_text_vote_marker'::text])))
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
    created_by_user_id uuid,
    kind text DEFAULT 'workspace'::text NOT NULL,
    reserved boolean DEFAULT false NOT NULL,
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
    CONSTRAINT ck_region_text_runs_trigger CHECK ((trigger = ANY (ARRAY['region_pass'::text, 'reread'::text, 'vote'::text])))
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
    language text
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
-- Name: video_playables; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.video_playables (
    playable_key bigint NOT NULL,
    project_id uuid NOT NULL,
    video_key bigint NOT NULL,
    mode text NOT NULL,
    state text NOT NULL,
    job_id uuid,
    ready_s real,
    bytes bigint DEFAULT 0 NOT NULL,
    failure text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    last_played_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_video_playables_failure CHECK (((failure IS NULL) OR (failure = ANY (ARRAY['source_unreadable'::text, 'unsupported_input'::text, 'out_of_space'::text, 'timeout'::text, 'encoder_unavailable'::text, 'cancelled'::text, 'job_lost'::text, 'store_unavailable'::text])))),
    CONSTRAINT ck_video_playables_mode CHECK ((mode = ANY (ARRAY['remux'::text, 'transcode'::text]))),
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
    folds text NOT NULL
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
-- Name: geo_country_shapes pk_geo_country_shapes; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.geo_country_shapes
    ADD CONSTRAINT pk_geo_country_shapes PRIMARY KEY (country_geonames_id, part, ring);


--
-- Name: geo_places pk_geo_places; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.geo_places
    ADD CONSTRAINT pk_geo_places PRIMARY KEY (geonames_id);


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
-- Name: identity_text_policies pk_identity_text_policies; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.identity_text_policies
    ADD CONSTRAINT pk_identity_text_policies PRIMARY KEY (project_id);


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
-- Name: models pk_models; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.models
    ADD CONSTRAINT pk_models PRIMARY KEY (id);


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
-- Name: orphan_files pk_orphan_files; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orphan_files
    ADD CONSTRAINT pk_orphan_files PRIMARY KEY (orphan_key);


--
-- Name: partition_clusters pk_partition_clusters; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partition_clusters
    ADD CONSTRAINT pk_partition_clusters PRIMARY KEY (partition_id, cluster_uid);


--
-- Name: person_details pk_person_details; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_details
    ADD CONSTRAINT pk_person_details PRIMARY KEY (entity_key);


--
-- Name: photo_capture pk_photo_capture; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_capture
    ADD CONSTRAINT pk_photo_capture PRIMARY KEY (photo_key);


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
-- Name: photo_files pk_photo_files; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photo_files
    ADD CONSTRAINT pk_photo_files PRIMARY KEY (photo_key, role, storage_key);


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
-- Name: vector_gaps pk_vector_gaps; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vector_gaps
    ADD CONSTRAINT pk_vector_gaps PRIMARY KEY (space_id, subject_key);


--
-- Name: video_playables pk_video_playables; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_playables
    ADD CONSTRAINT pk_video_playables PRIMARY KEY (playable_key);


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
-- Name: analysers uq_analysers_identity; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.analysers
    ADD CONSTRAINT uq_analysers_identity UNIQUE (kind, name, version, config_sha256);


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
-- Name: library_videos uq_library_videos_video_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.library_videos
    ADD CONSTRAINT uq_library_videos_video_id UNIQUE (project_id, video_id);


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
-- Name: orphan_files uq_orphan_files_storage_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orphan_files
    ADD CONSTRAINT uq_orphan_files_storage_key UNIQUE (project_id, storage_key);


--
-- Name: partition_clusters uq_partition_clusters_display_no; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.partition_clusters
    ADD CONSTRAINT uq_partition_clusters_display_no UNIQUE (partition_id, display_no);


--
-- Name: photos uq_photos_image_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.photos
    ADD CONSTRAINT uq_photos_image_id UNIQUE (project_id, image_id);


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
-- Name: smart_albums uq_smart_albums_smart_album_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.smart_albums
    ADD CONSTRAINT uq_smart_albums_smart_album_id UNIQUE (project_id, smart_album_id);


--
-- Name: training_runs uq_training_runs_job_id; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.training_runs
    ADD CONSTRAINT uq_training_runs_job_id UNIQUE (job_id);


--
-- Name: video_playables uq_video_playables_video_mode; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_playables
    ADD CONSTRAINT uq_video_playables_video_mode UNIQUE (project_id, video_key, mode);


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
-- Name: ix_analysis_ledger_open; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_analysis_ledger_open ON public.analysis_ledger USING btree (project_id, kind, photo_key) WHERE (state <> 'done'::text);


--
-- Name: ix_analysis_ledger_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_analysis_ledger_project_id ON public.analysis_ledger USING btree (project_id);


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
-- Name: ix_assist_loop_nodes_open; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_nodes_open ON public.assist_loop_nodes USING btree (run_id) WHERE (step <> 'done'::text);


--
-- Name: ix_assist_loop_proposals_request; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_proposals_request ON public.assist_loop_proposals USING btree (run_id, request_id);


--
-- Name: ix_assist_loop_runs_project; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_assist_loop_runs_project ON public.assist_loop_runs USING btree (project_id, created_at DESC);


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
-- Name: ix_cluster_memberships_cluster; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_memberships_cluster ON public.cluster_memberships USING btree (partition_id, cluster_uid, score DESC NULLS LAST, subject_key DESC);


--
-- Name: ix_cluster_memberships_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_memberships_score ON public.cluster_memberships USING btree (partition_id, score, subject_key);


--
-- Name: ix_cluster_partitions_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_cluster_partitions_recent ON public.cluster_partitions USING btree (project_id, target, level, created_at DESC);


--
-- Name: ix_config_activation_events_axis; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_config_activation_events_axis ON public.config_activation_events USING btree (project_id, axis, id DESC);


--
-- Name: ix_dataset_export_photos_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_export_photos_photo_key ON public.dataset_export_photos USING btree (photo_key);


--
-- Name: ix_dataset_export_photos_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_export_photos_project_id ON public.dataset_export_photos USING btree (project_id);


--
-- Name: ix_dataset_import_images_pending; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_import_images_pending ON public.dataset_import_images USING btree (import_id) WHERE (status = 'pending'::text);


--
-- Name: ix_dataset_import_images_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_dataset_import_images_photo_key ON public.dataset_import_images USING btree (photo_key) WHERE (photo_key IS NOT NULL);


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
-- Name: ix_entities_cluster_uid; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entities_cluster_uid ON public.entities USING btree (cluster_uid) WHERE (cluster_uid IS NOT NULL);


--
-- Name: ix_entity_edges_subject; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_edges_subject ON public.entity_edges USING btree (project_id, subject_kind, subject_key);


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
-- Name: ix_faces_person_item_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_faces_person_item_key ON public.faces USING btree (person_item_key) WHERE (person_item_key IS NOT NULL);


--
-- Name: ix_faces_photo_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_faces_photo_key ON public.faces USING btree (photo_key);


--
-- Name: ix_featured_log_photo; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_featured_log_photo ON public.featured_log USING btree (photo_key);


--
-- Name: ix_geo_country_shapes_box; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_geo_country_shapes_box ON public.geo_country_shapes USING gist (box(outline));


--
-- Name: ix_geo_places_point; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_geo_places_point ON public.geo_places USING gist (point(lon, lat));


--
-- Name: ix_ingest_source_files_image; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_ingest_source_files_image ON public.ingest_source_files USING btree (source_id, image_id);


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
-- Name: ix_jobs_interrupted; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_interrupted ON public.jobs USING btree (updated_at) WHERE ((status = 'interrupted'::text) AND auto_resume);


--
-- Name: ix_jobs_live; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_live ON public.jobs USING btree (status) WHERE (status = ANY (ARRAY['running'::text, 'cancelling'::text]));


--
-- Name: ix_jobs_project_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_project_recent ON public.jobs USING btree (project_id, kind, created_at DESC);


--
-- Name: ix_jobs_queued; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_jobs_queued ON public.jobs USING btree (queued_at) WHERE (status = 'queued'::text);


--
-- Name: ix_label_operations_dataset_import_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_label_operations_dataset_import_id ON public.label_operations USING btree (dataset_import_id) WHERE (dataset_import_id IS NOT NULL);


--
-- Name: ix_label_operations_project_kind; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_label_operations_project_kind ON public.label_operations USING btree (project_id, kind);


--
-- Name: ix_label_operations_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_label_operations_recent ON public.label_operations USING btree (project_id, created_at DESC, id DESC);


--
-- Name: ix_library_videos_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_videos_recent ON public.library_videos USING btree (project_id, video_key DESC);


--
-- Name: ix_library_videos_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_videos_time ON public.library_videos USING btree (project_id, start_utc, video_key) WHERE (start_utc IS NOT NULL);


--
-- Name: ix_library_videos_trashed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_library_videos_trashed ON public.library_videos USING btree (project_id, trashed_at DESC, video_key DESC) WHERE (trashed_at IS NOT NULL);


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
-- Name: ix_models_training_run_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_models_training_run_id ON public.models USING btree (training_run_id) WHERE (training_run_id IS NOT NULL);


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
-- Name: ix_near_dup_runs_recent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_near_dup_runs_recent ON public.near_dup_runs USING btree (project_id, level, started_at DESC);


--
-- Name: ix_person_details_birthday; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_person_details_birthday ON public.person_details USING btree (project_id, birth_month, birth_day) WHERE (birth_month IS NOT NULL);


--
-- Name: ix_person_details_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_person_details_project_id ON public.person_details USING btree (project_id);


--
-- Name: ix_photo_capture_location; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_location ON public.photo_capture USING gist (point(lon, lat)) WHERE (lat IS NOT NULL);


--
-- Name: ix_photo_capture_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_project_id ON public.photo_capture USING btree (project_id);


--
-- Name: ix_photo_capture_serial; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_serial ON public.photo_capture USING btree (project_id, camera_serial) WHERE (camera_serial IS NOT NULL);


--
-- Name: ix_photo_capture_taken; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_capture_taken ON public.photo_capture USING btree (project_id, taken_local DESC NULLS LAST, photo_key DESC);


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
-- Name: ix_photo_files_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_files_project_id ON public.photo_files USING btree (project_id);


--
-- Name: ix_photo_files_sha256; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_files_sha256 ON public.photo_files USING btree (project_id, content_sha256) WHERE (content_sha256 IS NOT NULL);


--
-- Name: ix_photo_places_filter; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_places_filter ON public.photo_places USING btree (project_id, country_code, admin1, geonames_id);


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
-- Name: ix_photo_state_location; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_location ON public.photo_state USING gist (point(lon, lat)) WHERE (lat IS NOT NULL);


--
-- Name: ix_photo_state_taken; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_taken ON public.photo_state USING btree (project_id, taken_local DESC NULLS LAST, photo_key DESC);


--
-- Name: ix_photo_state_trashed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_photo_state_trashed ON public.photo_state USING btree (project_id, trashed_at DESC, photo_key DESC) WHERE (trashed_at IS NOT NULL);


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
-- Name: ix_projects_updated_at_slug; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_projects_updated_at_slug ON public.projects USING btree (updated_at DESC, slug DESC);


--
-- Name: ix_region_boxes_import_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_region_boxes_import_id ON public.region_boxes USING btree (import_id) WHERE (import_id IS NOT NULL);


--
-- Name: ix_region_boxes_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_region_boxes_project_id ON public.region_boxes USING btree (project_id);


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
-- Name: ix_training_runs_dataset_export_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_training_runs_dataset_export_id ON public.training_runs USING btree (dataset_export_id) WHERE (dataset_export_id IS NOT NULL);


--
-- Name: ix_vector_gaps_project_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_vector_gaps_project_id ON public.vector_gaps USING btree (project_id);


--
-- Name: ix_video_playables_lru; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_playables_lru ON public.video_playables USING btree (last_played_at, playable_key) WHERE (state = 'ready'::text);


--
-- Name: ix_video_playables_video_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_video_playables_video_key ON public.video_playables USING btree (video_key);


--
-- Name: uq_calendar_accounts_google_identity; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_calendar_accounts_google_identity ON public.calendar_accounts USING btree (provider_subject, project_id) WHERE (provider = 'google'::text);


--
-- Name: uq_claims_op_subject; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_claims_op_subject ON public.claims USING btree (op_id, kind, photo_key, subject_crop_id, subject_box_id, subject_face_id, subject_pair_id, subject_video_key, subject_entity_key) NULLS NOT DISTINCT WHERE ((op_id IS NOT NULL) AND (kind <> 'withdraw'::text));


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
-- Name: uq_jobs_idempotency; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_jobs_idempotency ON public.jobs USING btree (project_id, kind, idempotency_key) NULLS NOT DISTINCT WHERE (idempotency_key IS NOT NULL);


--
-- Name: uq_jobs_one_active; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_jobs_one_active ON public.jobs USING btree (project_id, exclusive_group, scope) NULLS NOT DISTINCT WHERE ((exclusive_group IS NOT NULL) AND (status = ANY (ARRAY['cancelling'::text, 'paused'::text, 'queued'::text, 'running'::text])));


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
-- Name: uq_photo_provenance_source; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_photo_provenance_source ON public.photo_provenance USING btree (photo_key, kind, import_id, origin_project_slug, origin_image_id) NULLS NOT DISTINCT;


--
-- Name: uq_photos_sha256; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_photos_sha256 ON public.photos USING btree (project_id, content_sha256) WHERE (content_sha256 IS NOT NULL);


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
-- Name: uq_promotions_live; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_promotions_live ON public.promotions USING btree (triton_model_name) WHERE (superseded_at IS NULL);


--
-- Name: uq_region_text_runs_open_pass; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_region_text_runs_open_pass ON public.region_text_runs USING btree (project_id, reader, reader_version, profile_config_id, profile_revision) NULLS NOT DISTINCT WHERE ((trigger = 'region_pass'::text) AND (finished_at IS NULL));


--
-- Name: uq_smart_albums_calendar_event; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_smart_albums_calendar_event ON public.smart_albums USING btree (project_id, calendar_event_key) WHERE (calendar_event_key IS NOT NULL);


--
-- Name: uq_upgrade_step_done; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_upgrade_step_done ON public.upgrade_runs USING btree (from_version, step) WHERE (status = 'completed'::text);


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
-- Name: items size_counter_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_delete AFTER DELETE ON public.items REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('items');


--
-- Name: text_lines size_counter_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_delete AFTER DELETE ON public.text_lines REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('text_lines');


--
-- Name: items size_counter_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_insert AFTER INSERT ON public.items REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('items');


--
-- Name: text_lines size_counter_insert; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_insert AFTER INSERT ON public.text_lines REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('text_lines');


--
-- Name: items size_counter_truncate; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_truncate AFTER TRUNCATE ON public.items FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_truncate();


--
-- Name: text_lines size_counter_truncate; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_truncate AFTER TRUNCATE ON public.text_lines FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_truncate();


--
-- Name: items size_counter_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_update AFTER UPDATE ON public.items REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('items');


--
-- Name: text_lines size_counter_update; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER size_counter_update AFTER UPDATE ON public.text_lines REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION public.project_data_sizes_apply('text_lines');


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
-- Name: assist_loop_reviews fk_assist_loop_reviews_run_id_assist_loop_runs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assist_loop_reviews
    ADD CONSTRAINT fk_assist_loop_reviews_run_id_assist_loop_runs FOREIGN KEY (run_id) REFERENCES public.assist_loop_runs(id) ON DELETE CASCADE;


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
-- Name: config_activation_events fk_config_activation_events_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_activation_events
    ADD CONSTRAINT fk_config_activation_events_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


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
-- Name: config_revisions fk_config_revisions_config_id_config_documents; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.config_revisions
    ADD CONSTRAINT fk_config_revisions_config_id_config_documents FOREIGN KEY (config_id) REFERENCES public.config_documents(id) ON DELETE CASCADE;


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
-- Name: gpu_reservations fk_gpu_reservations_holder_job_id_jobs; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.gpu_reservations
    ADD CONSTRAINT fk_gpu_reservations_holder_job_id_jobs FOREIGN KEY (holder_job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;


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
-- Name: identity_text_policies fk_identity_text_policies_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.identity_text_policies
    ADD CONSTRAINT fk_identity_text_policies_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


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
-- Name: orphan_files fk_orphan_files_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orphan_files
    ADD CONSTRAINT fk_orphan_files_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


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
-- Name: project_settings fk_project_settings_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.project_settings
    ADD CONSTRAINT fk_project_settings_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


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
-- Name: video_playables fk_video_playables_project_id_projects; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_playables
    ADD CONSTRAINT fk_video_playables_project_id_projects FOREIGN KEY (project_id) REFERENCES public.projects(id) ON DELETE CASCADE;


--
-- Name: video_playables fk_video_playables_video_key_library_videos; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.video_playables
    ADD CONSTRAINT fk_video_playables_video_key_library_videos FOREIGN KEY (video_key) REFERENCES public.library_videos(video_key) ON DELETE CASCADE;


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
-- Name: analysis_ledger; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.analysis_ledger ENABLE ROW LEVEL SECURITY;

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
-- Name: gpu_reservations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.gpu_reservations ENABLE ROW LEVEL SECURITY;

--
-- Name: holdout_freezes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.holdout_freezes ENABLE ROW LEVEL SECURITY;

--
-- Name: holdout_near_dup_moves; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.holdout_near_dup_moves ENABLE ROW LEVEL SECURITY;

--
-- Name: identity_text_policies; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.identity_text_policies ENABLE ROW LEVEL SECURITY;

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
-- Name: orphan_files; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.orphan_files ENABLE ROW LEVEL SECURITY;

--
-- Name: analysis_ledger p_analysis_ledger_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_analysis_ledger_project ON public.analysis_ledger USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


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
-- Name: gpu_reservations p_gpu_reservations_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_gpu_reservations_project ON public.gpu_reservations USING ((EXISTS ( SELECT 1
   FROM public.jobs x
  WHERE ((x.id = gpu_reservations.holder_job_id) AND public.op_scope_allows(x.project_id))))) WITH CHECK ((EXISTS ( SELECT 1
   FROM public.jobs x
  WHERE ((x.id = gpu_reservations.holder_job_id) AND public.op_scope_allows(x.project_id)))));


--
-- Name: holdout_freezes p_holdout_freezes_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_holdout_freezes_project ON public.holdout_freezes USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: holdout_near_dup_moves p_holdout_near_dup_moves_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_holdout_near_dup_moves_project ON public.holdout_near_dup_moves USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: identity_text_policies p_identity_text_policies_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_identity_text_policies_project ON public.identity_text_policies USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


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
-- Name: orphan_files p_orphan_files_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_orphan_files_project ON public.orphan_files USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: partition_clusters p_partition_clusters_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_partition_clusters_project ON public.partition_clusters USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: person_details p_person_details_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_person_details_project ON public.person_details USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: photo_capture p_photo_capture_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_capture_project ON public.photo_capture USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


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
-- Name: photo_files p_photo_files_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_photo_files_project ON public.photo_files USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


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
-- Name: smart_album_overrides p_smart_album_overrides_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_smart_album_overrides_project ON public.smart_album_overrides USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: smart_albums p_smart_albums_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_smart_albums_project ON public.smart_albums USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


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
-- Name: vector_gaps p_vector_gaps_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_vector_gaps_project ON public.vector_gaps USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


--
-- Name: video_playables p_video_playables_project; Type: POLICY; Schema: public; Owner: -
--

CREATE POLICY p_video_playables_project ON public.video_playables USING ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project)))) WITH CHECK ((( SELECT public.op_scope_is_deployment() AS op_scope_is_deployment) OR (project_id = ( SELECT public.op_scope_project() AS op_scope_project))));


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
-- Name: person_details; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.person_details ENABLE ROW LEVEL SECURITY;

--
-- Name: photo_capture; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_capture ENABLE ROW LEVEL SECURITY;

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
-- Name: photo_files; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.photo_files ENABLE ROW LEVEL SECURITY;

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
-- Name: smart_album_overrides; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.smart_album_overrides ENABLE ROW LEVEL SECURITY;

--
-- Name: smart_albums; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.smart_albums ENABLE ROW LEVEL SECURITY;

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
-- Name: vector_gaps; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.vector_gaps ENABLE ROW LEVEL SECURITY;

--
-- Name: video_playables; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.video_playables ENABLE ROW LEVEL SECURITY;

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
