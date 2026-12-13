-- The text-search copies of schema txt and their definer functions (15a section 2.6, 15b section 8,
-- revision 3.1, and the two-edit search of the plate reading plan, section 2.6). The one code copy of this SQL:
-- migration 0011 runs the three parts below in order, and the restore of 02c section 6 runs `tables`, then
-- `functions`, then the refill, then `indexes`. A changed function is an edit of this file plus a migration
-- that runs the file again (0058 did, for put_box_text and the two deletion-key functions; 0059 added
-- box_text_count); a migration holds function text of its own only to put an older body back on a downgrade. Every statement is idempotent and
-- needs only objects 0011 has made.
--
-- Format: a line `-- part: <name>` starts a part; a line `-- next statement` separates the statements of a
-- part (a function body holds semicolons, so the loader cannot split on them). Each part begins with
-- SET ROLE op_text_owner and ends with RESET ROLE, so everything it creates is owned by that role. The role,
-- the schema txt and the extensions pg_trgm, btree_gin and fuzzystrmatch come from the bootstrap (src/db/roles.py); the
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
  folds text NOT NULL,
  del_keys text[]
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
CREATE INDEX IF NOT EXISTS ix_item_box_text_del_keys ON txt.item_box_text
  USING gin (project_id, del_keys) WITH (fastupdate = on, gin_pending_list_limit = 512);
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
CREATE OR REPLACE FUNCTION txt.deletion_keys(q_text text, q_max_edits integer) RETURNS text[]
  LANGUAGE plpgsql IMMUTABLE STRICT PARALLEL SAFE SET search_path = pg_catalog, pg_temp AS $f$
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
END $f$;
-- next statement
CREATE OR REPLACE FUNCTION txt.near_folds(q_key text, q_max_edits integer, q_max integer) RETURNS SETOF text
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = pg_catalog, pg_temp SET plan_cache_mode = force_custom_plan
  SET gin_fuzzy_search_limit = 0 AS $f$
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
  INSERT INTO txt.item_box_text AS t (item_key, project_id, folds, del_keys)
    SELECT u.k, v_project, u.f, txt.deletion_keys(u.f, 2) FROM unnest(q_item_keys, q_folds) AS u(k, f)
      JOIN public.items AS i ON i.item_key = u.k AND i.project_id = v_project
     WHERE u.f IS NOT NULL ORDER BY u.k
  ON CONFLICT (item_key) DO UPDATE SET folds = EXCLUDED.folds, del_keys = EXCLUDED.del_keys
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
CREATE OR REPLACE FUNCTION txt.box_text_count(q_item_keys bigint[], q_cap integer) RETURNS integer
  LANGUAGE plpgsql STABLE SECURITY DEFINER PARALLEL UNSAFE
  SET search_path = pg_catalog, pg_temp SET plan_cache_mode = force_custom_plan AS $f$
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
END $f$;
-- next statement
CREATE OR REPLACE FUNCTION txt.lookalike_key(q_text text) RETURNS text
  -- The look-alike search key of a folded plate (plan 15 section 4.6): the eight letters that read like a digit become
  -- that digit. The twin of src/domain/region_text.lookalike_key; both act on a string the fold already produced.
  -- Not LEAKPROOF (only a superuser may set it), so row security keeps a qual on it from serving as an index condition.
  LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE SET search_path = pg_catalog, pg_temp
  RETURN pg_catalog.translate(q_text, 'OQDIZSGB', '00012568');
-- next statement
REVOKE ALL ON FUNCTION txt.fragment_items(text, integer) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.word_items(text[], integer) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.fuzzy_items(text, real, integer) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.box_text_has(bigint, text) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.line_text_has(bigint, text[]) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.put_box_text(bigint[], text[]) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.put_line_text(bigint[], text[]) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.deletion_keys(text, integer) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.near_folds(text, integer, integer) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.box_text_count(bigint[], integer) FROM PUBLIC;
-- next statement
REVOKE ALL ON FUNCTION txt.lookalike_key(text) FROM PUBLIC;
-- next statement
RESET ROLE;
