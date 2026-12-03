"""Plans of the clean-up page's statements, lane L-CU (pending the wave run: needs PostgreSQL 18 and the
seeded library of ``_library_query_seed``, whose current image run holds 10,000 pairs of reason
``near_copy``, beside a folder source of 20,000 files of which every tenth repeats a stored photo).

Every statement is captured from the code that runs it and explained as the application role under
row-level security (``_app_plan``): the plan must name its index (``a|b``: either), have no JIT section
and hold no sequential scan of a large table. Covered: CU1 near copies, CU2 utility, CU4 blurry (the one
builder's conjuncts), CU3 large videos (``ix_library_videos_size``), the duplicate files page and its
count (``ix_ingest_source_files_image`` and ``uq_photos_image_id``).
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from _plan_seed import analyse
from _research_seed import make_profile
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.db.session import async_session_factory
from src.services.library import cleanup


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {
    'photos',
    'photo_state',
    'photo_signals',
    'near_dup_members',
    'near_dup_groups',
    'ingest_source_files',
    'library_videos',
    'membership_state',
}
PAIRS, FILES = 10_000, 20_000


def _seed_run(conn: Any, project: Any) -> None:
    profile = make_profile(conn, project, 'near_dup_profile')
    row = conn.execute(
        'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
        'algorithm_version, profile_config_id, profile_revision, finished_at) VALUES (%s, '
        "'image', 'full', 'current', '{}'::jsonb, 'frame', 'v1', %s, %s, now()) RETURNING id",
        (project, *profile),
    ).fetchone()
    assert row is not None
    conn.execute(
        'WITH ks AS (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS r FROM photos '
        'WHERE project_id = %(project)s ORDER BY photo_key LIMIT %(n)s), '
        'g AS (INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
        'member_count, min_edge_cosine, min_cosine_to_rep, auto_top_key) '
        "SELECT %(run)s, 'dedup', gen_random_uuid(), a.photo_key, 2, 0.99, 0.99, a.photo_key + 1 "
        'FROM ks a WHERE a.r %% 2 = 1 RETURNING id, representative_id) '
        'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
        "cosine_to_rep) SELECT %(run)s, 'dedup', g.representative_id, g.id, true, 1.0 FROM g "
        "UNION ALL SELECT %(run)s, 'dedup', b.photo_key, g.id, false, 0.99 FROM g "
        'JOIN ks a ON a.photo_key = g.representative_id JOIN ks b ON b.r = a.r + 1',
        {'project': project, 'n': 2 * PAIRS, 'run': row[0]},
    )


def _seed_files(conn: Any, project: Any) -> None:
    root = cleanup._roots()['source_root'].rstrip('/')
    row = conn.execute(
        "INSERT INTO ingest_sources (project_id, name, kind, config, schedule) VALUES (%s, 'NAS', "
        "'folder', %s::jsonb, '{}'::jsonb) RETURNING id",
        (project, json.dumps({'path': root})),
    ).fetchone()
    assert row is not None
    conn.execute(
        'INSERT INTO ingest_source_files (source_id, file_key, status, image_id) '
        "SELECT %(source)s, %(root)s || '/f/' || photo_key || CASE WHEN photo_key %% 10 = 0 "
        "THEN ' copy' ELSE '' END || E'.jpg\\x1fv1', 'done', encode(uuid_send(image_id), 'hex') "
        'FROM photos WHERE project_id = %(project)s ORDER BY photo_key LIMIT %(n)s',
        {'source': row[0], 'root': root, 'project': project, 'n': FILES},
    )
    # videos are photos: keys made up past the largest of the project, their state untrashed, the facts by
    # photo_key; the rows are loaded unchecked (the foreign keys to ``photos`` are off), as the other plan
    # seeds of this suite do
    ((base,),) = conn.execute('SELECT COALESCE(max(photo_key), 0) + 1 FROM photo_state').fetchall()
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at, media_kind) '
        "SELECT %s + g, %s, 1, now(), 'video' FROM generate_series(1, 20000) g",
        (base, project),
    )
    conn.execute(
        'INSERT INTO library_videos (project_id, photo_key, content_key, path, size_bytes) '
        "SELECT %s, %s + g, 'v' || g, 'v' || g || '.mp4', g * 100000 FROM generate_series(1, 20000) g",
        (project, base),
    )
    conn.execute('RESET session_replication_role')


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        _seed_run(conn, project)
        _seed_files(conn, project)
        analyse(
            conn,
            'near_dup_runs',
            'near_dup_groups',
            'near_dup_members',
            'ingest_sources',
            'ingest_source_files',
            'library_videos',
        )
        yield conn, project


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _check(
    conn: Any, project: Any, name: str, index: str, statement: str, params: Any
) -> list[str]:
    plan = app_explain(
        conn, 'EXPLAIN (FORMAT JSON) ' + statement, params, project=project
    ).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    used = {n.get('Index Name') for n in nodes}
    problems = []
    if not used & set(index.split('|')):
        problems.append(f'{name}: the plan does not use {index} (it used {sorted(map(str, used))})')
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


STATEMENTS = (
    ('duplicate files count', 'ix_ingest_source_files_image', 'ingest_source_files'),
    (
        'CU1 near copies',
        'ix_near_dup_groups_run|pk_near_dup_members|pk_near_dup_groups',
        'near_dup_members',
    ),
    ('CU2 utility', 'ix_membership_state_subject', 'membership_state'),
    ('CU4 blurry', 'ix_photo_signals_blur|pk_photo_signals', 'photo_signals'),
    ('CU3 large videos', 'ix_library_videos_size', 'library_videos'),
)
"""The page's reads in the order ``get_cleanup`` runs them, each told apart by the table it reads."""


async def test_every_cleanup_read_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project = library
    captured: list[tuple[str, Any]] = []

    def capture(_c: Any, _cur: Any, statement: str, parameters: Any, _ctx: Any, _m: Any) -> None:
        if statement.lstrip().upper().startswith(('SELECT', 'WITH')) and not binds_settings(
            statement
        ):
            captured.append((statement, parameters))

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session:
            page = await cleanup.get_cleanup(session, project)
            dup = await cleanup.duplicate_files(session, project, cursor=None, limit=100)
            pages = [captured[:]]
            await cleanup.duplicate_files(session, project, cursor=dup.next_cursor, limit=100)
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)
    assert not any(c.count_unknown for c in page.categories), 'a category ran over its budget'
    assert dup.total > 0
    assert dup.next_cursor is not None
    problems: list[str] = []
    for name, index, table in STATEMENTS:
        found = [(s, p) for s, p in pages[0] if f' {table} ' in s or f'FROM {table}' in s]
        assert found, f'{name}: no statement read {table}'
        statement, params = found[0]
        problems += _check(conn, project, name, index, statement, params)
    for name, (statement, params) in (
        ('duplicate files page', captured[-2]),
        ('duplicate files page after a cursor', captured[-1]),
    ):
        problems += _check(conn, project, name, 'ix_ingest_source_files_image', statement, params)
        problems += _check(conn, project, name, 'uq_photos_image_id', statement, params)
    assert not problems, '\n'.join(problems)


async def test_every_merge_read_names_its_index(library) -> None:
    from src.db.repos import library_cleanup as repo
    from src.db.session import project_tx
    from src.services.library import cleanup_merge

    conn, project = library
    captured: list[tuple[str, Any]] = []

    def capture(_c: Any, _cur: Any, statement: str, parameters: Any, _ctx: Any, _m: Any) -> None:
        if statement.lstrip().upper().startswith('SELECT') and not binds_settings(statement):
            captured.append((statement, parameters))

    async with async_session_factory()() as session, project_tx(session, project):
        lists = await cleanup_merge._lists(session, project)
        assert lists.run is not None
        event.listen(Engine, 'before_cursor_execute', capture)
        try:
            rows = await repo.near_copy_groups(
                session, project, lists.run, lists.spares.where, lists.spares.params, None, 200
            )
            groups = await repo.groups_of_lineages(
                session, project, lists.run, [r[1] for r in rows]
            )
            keys = sorted({k for g in groups for k in g.members})
            await repo.keys_kept(session, project, keys, lists.spares.where, lists.spares.params)
            await repo.member_marks(session, project, keys)
            await repo.member_collections(session, project, keys)
            await repo.lock_group(session, project, groups[0].group_id)
            await repo.changed_after(session, project, uuid.uuid4(), 6)
        finally:
            event.remove(Engine, 'before_cursor_execute', capture)
    expected = (
        ('near-copy groups', 'ix_near_dup_groups_run'),
        ('groups of lineages', 'ix_near_dup_groups_lineage'),
        ('spares among keys', 'pk_photo_state|ix_photo_state_added'),
        ('marks of members', 'pk_photo_state|ix_photo_state_added'),
        ('albums and keywords of members', 'ix_membership_state_subject'),
        ('lock of a group', 'pk_near_dup_groups'),
        ('stacks changed after the merge', 'uq_claims_op_subject|ix_claims_photo'),
    )
    assert len(captured) == len(expected)
    problems: list[str] = []
    for (name, index), (statement, params) in zip(expected, captured, strict=True):
        problems += _check(conn, project, name, index, statement, params)
    assert not problems, '\n'.join(problems)
