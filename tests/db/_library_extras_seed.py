"""The tables the library of ``_library9_frame.seed_library`` leaves empty, for the plan tests of the repository
functions that read them (``test_<module>_plans.py`` of ``plan_coverage.txt``).

One ``INSERT ... SELECT`` over ``generate_series`` per table, for the project under test and for a neighbour
that holds as many rows, so a project's index is the right plan; then ``VACUUM ANALYZE``. Nothing sets a planner
option. The rows hang on the photos the library already holds.
"""

from __future__ import annotations

import uuid
from typing import Any

from _app_plan import APP_ROLE
from _research_seed import make_model_version, make_profile, make_space

from src.db.vector_ddl import create_statements, qualified


JOBS = 20_000
FILES = 150_000
EVENTS = 100_000
CANDIDATES = 60_000
GROUPS = 20_000
RELATIONS = 100_000
IMPORT_ITEMS = 50_000
TOMBSTONES = 50_000
VECTORS = 20_000
FACES = 30_000
EVENT_COUNT = 2_000
PHOTOS_PER_EVENT = 20
CLAIMS = 40_000
RULE_IDS = 200
TABLES = (
    'jobs', 'job_items', 'ingest_sources', 'ingest_source_files', 'calendar_accounts',
    'calendar_sources', 'calendar_events', 'exclusion_rules', 'exclusion_candidates',
    'near_dup_groups', 'near_dup_members', 'entity_relations', 'library_import_items',
    'erased_originals', 'faces', 'event_details', 'membership_state', 'claims', 'entities',
    'near_dup_runs',
)  # fmt: skip


def _jobs(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, finished_at, '
        "queued_at, updated_at) SELECT %(p)s, (ARRAY['a', 'b', 'c'])[1 + g %% 3], 'jobs', "
        "CASE WHEN g %% 50 = 0 THEN 'queued' ELSE 'completed' END, interval '1 day', 'test', "
        "CASE WHEN g %% 50 = 0 THEN NULL ELSE now() - g * interval '1 minute' END, "
        "now() - g * interval '1 minute', now() - g * interval '1 minute' FROM generate_series(1, %(n)s) g",
        {'p': project, 'n': JOBS},
    )
    conn.execute(
        "INSERT INTO job_items (job_id, position, item_id) SELECT j.id, g, 'i' || g "
        'FROM (SELECT id FROM jobs WHERE project_id = %(p)s ORDER BY id LIMIT 3) j, '
        'generate_series(0, %(n)s) g',
        {'p': project, 'n': 20_000},
    )


def _sources(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO ingest_sources (project_id, name, kind, config, schedule) '
        "SELECT %(p)s, 'source-' || g, 'folder', '{\"path\": \"/x\"}', '{}' FROM generate_series(1, 3) g",
        {'p': project},
    )
    conn.execute(
        'INSERT INTO ingest_source_files (source_id, file_key, status, attempts, image_id, error, enqueued_at, '
        "updated_at) SELECT s.id, 'dir' || (g %% 50) || '/f' || g, "
        "CASE WHEN g %% 20 = 0 THEN 'failed' WHEN g %% 10 = 1 THEN 'pending' ELSE 'done' END, "
        'CASE WHEN g %% 20 = 0 THEN 5 ELSE 0 END, CASE WHEN g %% 10 > 1 THEN gen_random_uuid()::text END, '
        "CASE WHEN g %% 20 = 0 THEN 'engine_unavailable: x' END, now(), now() "
        'FROM (SELECT id FROM ingest_sources WHERE project_id = %(p)s ORDER BY id LIMIT 1) s, '
        'generate_series(1, %(n)s) g',
        {'p': project, 'n': FILES},
    )


def _calendar(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status, provider_subject) '
        "SELECT %(p)s, 'google', 'account', 'active', 'sub-' || g FROM generate_series(1, 2) g",
        {'p': project},
    )
    conn.execute(
        'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone) '
        "SELECT %(p)s, a.account_key, 'cal-' || g, 'Calendar', 'UTC' "
        'FROM calendar_accounts a, generate_series(1, 2) g WHERE a.project_id = %(p)s',
        {'p': project},
    )
    conn.execute(
        'INSERT INTO calendar_events (project_id, source_key, external_id, summary, time_zone, event_type, '
        'status, visibility, updated_at, start_at, end_at, start_date, recurrence, description) '
        "SELECT %(p)s, s.source_key, 'e' || g, 'entry ' || g, 'UTC', "
        "CASE WHEN g %% 100 = 0 THEN 'birthday' ELSE 'default' END, 'confirmed', 'default', now(), "
        "now() - g * interval '1 hour', now() - g * interval '1 hour' + interval '30 minutes', "
        "(now() - g * interval '1 hour')::date, CASE WHEN g %% 500 = 0 THEN ARRAY['RRULE:FREQ=DAILY'] END, CASE WHEN g %% 50 = 0 THEN 'described' END "
        'FROM (SELECT source_key FROM calendar_sources WHERE project_id = %(p)s ORDER BY 1 LIMIT 1) s, '
        'generate_series(1, %(n)s) g',
        {'p': project, 'n': EVENTS},
    )


def _review(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
        "SELECT %(p)s, 'person', jsonb_build_object('n', g), 'hide', 1 FROM generate_series(1, 2) g",
        {'p': project},
    )
    conn.execute(
        'INSERT INTO exclusion_candidates (project_id, rule_key, photo_key, evidence, score) '
        "SELECT %(p)s, r.rule_key, p.photo_key, 'face', (p.photo_key %% 100) / 100.0 "
        'FROM (SELECT rule_key FROM exclusion_rules WHERE project_id = %(p)s ORDER BY 1 LIMIT 1) r, '
        '(SELECT photo_key FROM photos WHERE project_id = %(p)s ORDER BY photo_key LIMIT %(n)s) p',
        {'p': project, 'n': CANDIDATES},
    )


def _groups(conn: Any, project: uuid.UUID) -> None:
    profile = make_profile(conn, project, 'near_dup_profile')
    run = conn.execute(
        'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, algorithm_version, '
        "profile_config_id, profile_revision, finished_at) VALUES (%s, 'image', 'full', 'current', '{}'::jsonb, "
        "'frame', 'v1', %s, %s, now()) RETURNING id",
        (project, *profile),
    ).fetchone()
    assert run is not None
    conn.execute(
        'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, member_count, '
        "min_edge_cosine, min_cosine_to_rep, reason) SELECT %(run)s, 'dedup', gen_random_uuid(), "
        "p.photo_key, 2, 0.9, 0.9, 'near_copy' FROM (SELECT photo_key FROM photos WHERE project_id = %(p)s "
        'ORDER BY photo_key LIMIT %(n)s) p',
        {'p': project, 'run': run[0], 'n': GROUPS},
    )
    conn.execute(
        'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
        "cosine_to_rep) SELECT g.run_id, 'dedup', g.representative_id, g.id, true, 1 "
        'FROM near_dup_groups g WHERE g.run_id = %(run)s',
        {'run': run[0]},
    )


def _rest(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, analyser_id, built_on) '
        "SELECT %(p)s, e.entity_key, 'about', e2.entity_key, 1, (SELECT min(analyser_id) FROM analysers), "
        'current_date FROM (SELECT entity_key FROM entities WHERE project_id = %(p)s ORDER BY 1 LIMIT 300) e, '
        '(SELECT entity_key FROM entities WHERE project_id = %(p)s ORDER BY 1 DESC LIMIT 300) e2 '
        'WHERE e.entity_key <> e2.entity_key',
        {'p': project},
    )
    conn.execute(
        'INSERT INTO library_import_items (project_id, source_kind, subject_kind, source_ref, photo_key, fields) '
        "SELECT %(p)s, 'immich', 'photo', 'ref-' || p.photo_key, p.photo_key, '{}' "
        'FROM (SELECT photo_key FROM photos WHERE project_id = %(p)s ORDER BY photo_key LIMIT %(n)s) p',
        {'p': project, 'n': IMPORT_ITEMS},
    )
    conn.execute(
        'INSERT INTO erased_originals (project_id, content_sha256, size_bytes) '
        'SELECT %(p)s, sha256(g::text::bytea), g FROM generate_series(1, %(n)s) g',
        {'p': project, 'n': TOMBSTONES},
    )


def _faces(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox) '
        'SELECT %(p)s, p.photo_key, gen_random_uuid(), (SELECT min(analyser_id) FROM analysers), '
        'ARRAY[0.1, 0.1, 0.4, 0.4]::real[] FROM (SELECT photo_key FROM photos WHERE project_id = %(p)s '
        'ORDER BY photo_key LIMIT %(n)s) p',
        {'p': project, 'n': FACES},
    )


def _events(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        "INSERT INTO entities (project_id, kind) SELECT %(p)s, 'event' FROM generate_series(1, %(n)s)",
        {'p': project, 'n': EVENT_COUNT},
    )
    conn.execute(
        'INSERT INTO event_details (entity_key, project_id, start_local, end_local, photo_count, '
        'away_from_home, segmenter_version, analyser_id) SELECT e.entity_key, e.project_id, '
        "now() - e.entity_key * interval '1 hour', now() - e.entity_key * interval '1 hour' + interval '1 hour', "
        "%(each)s, false, 'v1', (SELECT min(analyser_id) FROM analysers) FROM entities e "
        "WHERE e.project_id = %(p)s AND e.kind = 'event'",
        {'p': project, 'each': PHOTOS_PER_EVENT},
    )
    # Each event holds the next run of photos. The event's key is read by its number, not joined on a range of
    # photo numbers: a range join can only be a nested loop (every event against every photo), which took
    # minutes of the seed's build.
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "SELECT (k.keys)[(1 + (p.r - 1) / %(each)s)::int], %(p)s, 'photo', p.photo_key, 'machine' "
        'FROM (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS r FROM photos '
        'WHERE project_id = %(p)s) p '
        'CROSS JOIN (SELECT array_agg(entity_key ORDER BY entity_key) AS keys FROM entities '
        "WHERE project_id = %(p)s AND kind = 'event') k "
        'WHERE p.r <= cardinality(k.keys) * %(each)s ORDER BY p.photo_key',
        {'p': project, 'each': PHOTOS_PER_EVENT},
    )


def _claims(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, payload) '
        "SELECT %(p)s, 'human', 'plan', CASE WHEN g %% 2 = 0 THEN 'exclusion_forced' ELSE 'exclusion_released' END, "
        "'photo', p.photo_key, jsonb_build_object('rule_id', 'rule-' || (g %% %(rules)s)) "
        'FROM (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS g FROM photos '
        'WHERE project_id = %(p)s ORDER BY photo_key LIMIT %(n)s) p',
        {'p': project, 'n': CLAIMS, 'rules': RULE_IDS},
    )


def _vectors(conn: Any, project: uuid.UUID) -> None:
    """The vector table of the space (the product creates it with the space's build job) and the vectors of
    :data:`VECTORS` items."""
    lock_key = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()[0]
    for statement in create_statements(lock_key, 'item', 'plan_space', 1024, app_role=APP_ROLE):
        conn.execute(statement)
    table = qualified(lock_key, 'item', 'plan_space')
    conn.execute(
        f'INSERT INTO {table} (subject_key, project_id, embedding) '  # nosec B608  a name the product builds
        'SELECT item_key, project_id, array_fill(0.1::real, ARRAY[1024])::halfvec FROM items '
        'WHERE project_id = %(p)s ORDER BY item_key LIMIT %(n)s',
        {'p': project, 'n': VECTORS},
    )


def seed_extras(conn: Any, project: uuid.UUID, neighbour: uuid.UUID) -> None:
    """The tables of :data:`TABLES` for ``project`` and for ``neighbour``, analysed: every table a filler
    writes. One left to autovacuum is planned on the statistics of the library before the filler for as
    long as the autovacuum worker has not reached it, which on a loaded host is past the test."""
    version = make_model_version(conn, 'plan_model', 1)
    make_space(conn, project, version, 'plan_space', status='ready')
    _vectors(conn, project)
    for each in (project, neighbour):
        for fill in (_jobs, _sources, _calendar, _review, _groups, _rest, _faces, _events, _claims):
            fill(conn, each)
    for table in TABLES:
        conn.execute(f'VACUUM ANALYZE {table}')  # nosec B608  names of this module
