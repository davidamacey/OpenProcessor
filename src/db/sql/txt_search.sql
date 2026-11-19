-- The text-search copies of schema txt and their seven definer functions (15a section 2.6, 15b section 8,
-- revision 3.1). The one code copy of this SQL: migration 0011 runs the three parts below in order, and the
-- restore of 02c section 6 runs `tables`, then `functions`, then the refill, then `indexes`. A changed
-- function is an edit of this file plus a migration that runs the file again; no migration holds function
-- text of its own. Every statement is idempotent and needs only objects 0011 has made.
--
-- Format: a line `-- part: <name>` starts a part; a line `-- next statement` separates the statements of a
-- part (a function body holds semicolons, so the loader cannot split on them). Each part begins with
-- SET ROLE op_text_owner and ends with RESET ROLE, so everything it creates is owned by that role. The role,
-- the schema txt and the extensions pg_trgm and btree_gin come from the bootstrap (src/db/roles.py); the
-- grants to the application role are roles.apply_grants's, because its name is configurable.
--
-- Bodies follow "Writing SECURITY DEFINER Functions Safely" (PostgreSQL 18, CREATE FUNCTION): search_path
-- is pg_catalog then pg_temp, every other name is schema qualified, EXECUTE is revoked from PUBLIC. The
-- parameters carry the prefix q_, the locals v_, and #variable_conflict error makes an ambiguous name raise.

-- part: tables
SET ROLE op_text_owner;
-- next statement
CREATE TABLE IF NOT EXISTS txt.item_box_text (
  item_key bigint PRIMARY KEY REFERENCES public.items(item_key) ON DELETE CASCADE,
  project_id uuid NOT NULL REFERENCES public.projects(id) ON DELETE CASCADE,
  folds text NOT NULL
);
-- next statement
CREATE TABLE IF NOT EXISTS txt.item_line_text (
  item_key bigint PRIMARY KEY REFERENCES public.items(item_key) ON DELETE CASCADE,
  project_id uuid NOT NULL REFERENCES public.projects(id) ON DELETE CASCADE,
  words text NOT NULL
);
-- next statement
ALTER TABLE txt.item_box_text ENABLE ROW LEVEL SECURITY;
-- next statement
ALTER TABLE txt.item_line_text ENABLE ROW LEVEL SECURITY;
-- next statement
DROP POLICY IF EXISTS p_item_box_text_project ON txt.item_box_text;
-- next statement
CREATE POLICY p_item_box_text_project ON txt.item_box_text FOR ALL
  USING ((SELECT public.op_scope_is_deployment()) OR project_id = (SELECT public.op_scope_project()))
  WITH CHECK ((SELECT public.op_scope_is_deployment()) OR project_id = (SELECT public.op_scope_project()));
-- next statement
DROP POLICY IF EXISTS p_item_line_text_project ON txt.item_line_text;
-- next statement
CREATE POLICY p_item_line_text_project ON txt.item_line_text FOR ALL
  USING ((SELECT public.op_scope_is_deployment()) OR project_id = (SELECT public.op_scope_project()))
  WITH CHECK ((SELECT public.op_scope_is_deployment()) OR project_id = (SELECT public.op_scope_project()));
-- next statement
REVOKE ALL ON txt.item_box_text, txt.item_line_text FROM PUBLIC;
-- next statement
RESET ROLE;

-- part: indexes
SET ROLE op_text_owner;
-- next statement
CREATE INDEX IF NOT EXISTS ix_item_box_text_trgm ON txt.item_box_text
  USING gin (project_id, folds public.gin_trgm_ops) WITH (fastupdate = on, gin_pending_list_limit = 512);
-- next statement
CREATE INDEX IF NOT EXISTS ix_item_line_text_trgm ON txt.item_line_text
  USING gin (project_id, words public.gin_trgm_ops) WITH (fastupdate = on, gin_pending_list_limit = 512);
-- next statement
RESET ROLE;

-- part: functions
SET ROLE op_text_owner;
-- next statement
ALTER DEFAULT PRIVILEGES REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
-- next statement
CREATE OR REPLACE FUNCTION txt.fragment_items(q_frag text, q_max_items integer) RETURNS SETOF bigint
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = pg_catalog, pg_temp SET plan_cache_mode = force_custom_plan
  SET gin_fuzzy_search_limit = 0 AS $f$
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
END $f$;
-- next statement
CREATE OR REPLACE FUNCTION txt.word_items(q_words text[], q_max_items integer) RETURNS SETOF bigint
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = pg_catalog, pg_temp SET plan_cache_mode = force_custom_plan
  SET gin_fuzzy_search_limit = 0 AS $f$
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
END $f$;
-- next statement
CREATE OR REPLACE FUNCTION txt.fuzzy_items(q_key text, q_threshold real, q_max_items integer) RETURNS SETOF bigint
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = pg_catalog, pg_temp SET plan_cache_mode = force_custom_plan
  SET gin_fuzzy_search_limit = 0 SET pg_trgm.word_similarity_threshold = 0.6 AS $f$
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
END $f$;
-- next statement
CREATE OR REPLACE FUNCTION txt.box_text_has(q_item_key bigint, q_frag text) RETURNS boolean
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE SET search_path = pg_catalog, pg_temp AS $f$
#variable_conflict error
DECLARE v_project uuid := public.op_bound_project_strict();
BEGIN
  IF q_item_key IS NULL OR q_frag IS NULL OR length(q_frag) NOT BETWEEN 3 AND 64
     OR strpos(q_frag, '%') > 0 OR strpos(q_frag, '_') > 0 OR strpos(q_frag, '\') > 0 OR strpos(q_frag, ' ') > 0 THEN
    RAISE EXCEPTION 'text_fragment_invalid' USING ERRCODE = 'invalid_parameter_value';
  END IF;
  RETURN EXISTS (SELECT 1 FROM txt.item_box_text AS t
                 WHERE t.item_key = q_item_key AND t.project_id = v_project AND t.folds LIKE '%' || q_frag || '%');
END $f$;
-- next statement
CREATE OR REPLACE FUNCTION txt.line_text_has(q_item_key bigint, q_words text[]) RETURNS boolean
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE SET search_path = pg_catalog, pg_temp AS $f$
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
END $f$;
-- next statement
CREATE OR REPLACE FUNCTION txt.put_box_text(q_item_keys bigint[], q_folds text[]) RETURNS integer
  LANGUAGE plpgsql VOLATILE SECURITY DEFINER PARALLEL UNSAFE SET search_path = pg_catalog, pg_temp AS $f$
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
END $f$;
-- next statement
CREATE OR REPLACE FUNCTION txt.put_line_text(q_item_keys bigint[], q_words text[]) RETURNS integer
  LANGUAGE plpgsql VOLATILE SECURITY DEFINER PARALLEL UNSAFE SET search_path = pg_catalog, pg_temp AS $f$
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
END $f$;
-- next statement
REVOKE ALL ON FUNCTION txt.fragment_items(text, integer), txt.word_items(text[], integer),
  txt.fuzzy_items(text, real, integer), txt.box_text_has(bigint, text), txt.line_text_has(bigint, text[]),
  txt.put_box_text(bigint[], text[]), txt.put_line_text(bigint[], text[]) FROM PUBLIC;
-- next statement
RESET ROLE;
