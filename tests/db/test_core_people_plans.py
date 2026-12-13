"""Plans of the stored core routes' reads (pending the wave run: PostgreSQL 18, the 100,000-face
library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case explains the statement the repository module sends (read from the module, so a changed
query is the one planned), names the index it must use and requires that no large table is scanned in
full. The planner keeps its defaults. The cluster reads of ``/clusters`` are planned at the end of this
file on a served run of 60,000 members in 300 clusters beside neighbour runs (the world of
``_cluster_world``, scaled). The duplicate groups of ``/query/duplicates`` are planned where the
reads are kept: the group page, its deep page and the members of a group in ``test_near_dup_keys``, the
photos of a page in ``test_core_library_plans``.
"""

from __future__ import annotations

import re
import secrets
import uuid
from typing import Any

import _cluster_world as cw
import _library_people_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, as_app
from _research_seed import make_project, primary_field
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import (
    core_cluster_reads as cluster_reads,
    core_people_reads as reads,
    core_reads,
    gallery_state as gs,
)
from src.db.repos.person_faces import OWNING
from src.domain.library_visibility import ActiveRule
from src.services.library.exclusion_filters import view_filter_of


pytestmark = pytest.mark.db


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


# (case, index alternatives, large tables never scanned in full, statement)
CASES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        'faces of the persons of a page',
        'ix_face_state_person_entity_key',
        ('face_state',),
        _psycopg(reads._FACE_COUNTS),
    ),
    (
        'the faces of one person',
        'ix_face_state_person_entity_key',
        ('face_state', 'faces', 'photos'),
        _psycopg(reads._PERSON_FACES),
    ),
    (
        'persons with a photo',
        'ix_entity_state_list',
        ('entity_state',),
        _psycopg(reads._PERSONS_WITH_PHOTOS),
    ),
    (
        'faces of the hits of a face search',
        'pk_faces|faces_pkey',
        ('faces', 'face_state', 'entity_state'),
        _psycopg(core_reads.FACES_SQL),
    ),
    (
        'last grouping job',
        'ix_jobs_project_recent',
        ('jobs',),
        _psycopg(reads._LAST_GROUPING),
    ),
)  # fmt: skip


APP_ROLE = 'op_app'
"""The application role the vector tables are granted to (``DatabaseSettings.app_user``'s default): a recipe
holds a connection only, so the name is a constant and the ``planner`` fixture checks it against the
server's settings."""


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    people = seed.seed_people(conn, app_role=APP_ROLE)
    conn.execute(_psycopg(gs._RECOUNT_ALL), {'p': people.project, 'states': list(OWNING)})
    conn.execute('ANALYZE entity_state')
    conn.execute('VACUUM (ANALYZE) faces')
    return {
        'project': str(people.project),
        'person_keys': people.person_keys[:100],
        'face_keys': people.face_keys[:100],
    }


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    assert pg.settings.user('app') == APP_ROLE
    handle = seed_handle(pg, PG_SEED)
    project = uuid.UUID(handle['project'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield (
            conn,
            {
                'p': project,
                'k': handle['person_keys'][0],
                'ks': handle['person_keys'],
                'states': list(OWNING),
                'limit': 1000,
                'hidden': handle['person_keys'][:5],
                'project': project,
                'keys': handle['face_keys'],
                'group_kind': 'library_people_group',
                'assign_kind': 'library_people_assign',
            },
        )


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + statement, params).fetchall())


@pytest.mark.parametrize(('case', 'index', 'tables', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_core_people_statement_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, tables: tuple[str, ...], statement: str
) -> None:
    conn, params = planner
    plan = explain(conn, statement, params)
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'


MEMBERS = 60_000
CLUSTERS = 300
NEIGHBOUR_RUNS = 100
NEIGHBOUR_ACTIVATIONS = 20_000
CLUSTER_PAGE = 50


@pytest.fixture(scope='module')
def cluster_planner(pg):
    """A project whose served run holds ``MEMBERS`` items in ``CLUSTERS`` clusters, beside neighbour
    runs, memberships and activations of other projects; ``(connection, parameters)``."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'plan-{uuid.uuid4().hex[:8]}')
        world = cw.seed_cluster_world(conn, project)
        field = primary_field(conn, project)
        big = _scaled_run(conn, project, world)
        conn.execute('ANALYZE')
        row = conn.execute(
            'SELECT cluster_uid FROM partition_clusters WHERE partition_id = %s AND display_no = 7',
            (big,),
        ).fetchone()
        assert row is not None
        uid = row[0]
        yield (
            conn,
            {
                'p': project,
                'field': field,
                'part': big,
                'ids': [1],
                'cap': 100_000,
                'no': 7,
                'uid': uid,
                'limit': CLUSTER_PAGE,
                'after_score': 0.5,
                'after_key': 0,
            },
        )


def _scaled_run(conn: Any, project: uuid.UUID, world: cw.ClusterWorld) -> uuid.UUID:
    """A ready run of ``MEMBERS`` items in ``CLUSTERS`` clusters served in place of the world's, and
    the neighbours' rows. Foreign keys are off for this seeding connection only."""
    from _research_seed import make_partition

    first = secrets.randbelow(10**6) * MEMBERS + 20_000_000
    big = make_partition(conn, project)
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, region_revision, created_at, updated_at, class_id, '
        'class_validated, excluded, holdout) '
        "SELECT %s + g, %s, %s + g, gen_random_uuid(), '{0,0,1,1}', 1, 1, 'detector', 1, 1, now(), "
        'now(), 1, false, false, false FROM generate_series(1, %s) g',
        (first, project, first, MEMBERS),
    )
    # one photo a minute from 2020-01-01, so a rule on that day hides 1,439 of them
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        "SELECT %s + g, %s, timestamp '2020-01-01' + g * interval '1 minute', 1, now() "
        'FROM generate_series(1, %s) g',
        (first, project, MEMBERS),
    )
    conn.execute(
        'INSERT INTO partition_clusters (partition_id, cluster_uid, project_id, display_no, '
        "transition, size) SELECT %s, md5(g::text)::uuid, %s, g, 'new', %s FROM generate_series(1, %s) g",
        (big, project, MEMBERS // CLUSTERS, CLUSTERS),
    )
    conn.execute(
        'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, state, '
        'score) SELECT %s, %s, %s + g, md5((1 + g %% %s)::text)::uuid, %s, '
        'CASE WHEN g %% 10 = 0 THEN NULL ELSE (g %% 1000) / 1000.0 END '
        'FROM generate_series(1, %s) g',
        (big, project, first, CLUSTERS, 'assigned', MEMBERS),
    )
    # neighbours: other projects' runs, memberships of other partitions and served activations
    conn.execute(
        'INSERT INTO partition_clusters (partition_id, cluster_uid, project_id, display_no, '
        "transition, size) SELECT p, gen_random_uuid(), pr, c, 'new', 3 "
        'FROM (SELECT gen_random_uuid() AS p, gen_random_uuid() AS pr FROM generate_series(1, %s)) r '
        'CROSS JOIN generate_series(1, %s) c',
        (NEIGHBOUR_RUNS, CLUSTERS),
    )
    conn.execute(
        'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, state, '
        "score) SELECT p, pr, g, gen_random_uuid(), 'assigned', random() "
        'FROM (SELECT gen_random_uuid() AS p, gen_random_uuid() AS pr FROM generate_series(1, 2)) r '
        'CROSS JOIN generate_series(1, %s) g',
        (MEMBERS,),
    )
    conn.execute(
        'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
        "serving_partition_id, updated_by) SELECT gen_random_uuid(), 'item', 'class', 'f', %s, 'test' "
        'FROM generate_series(1, %s)',
        (big, NEIGHBOUR_ACTIVATIONS),
    )
    _seed_summaries(conn, project, big)
    conn.execute('SET session_replication_role = DEFAULT')
    conn.execute(
        "UPDATE cluster_partitions SET status = 'ready', finished_at = now(), n_items = %s, "
        'n_clusters = %s WHERE id = %s',
        (MEMBERS, CLUSTERS, big),
    )
    conn.execute(
        'UPDATE cluster_activations SET serving_partition_id = %s WHERE project_id = %s',
        (big, project),
    )
    return big


def _seed_summaries(conn: Any, project: uuid.UUID, big: uuid.UUID) -> None:
    """What the run's fill keeps (``sum_cluster_class``: one row per cluster and class), the project's
    item totals, and the neighbours' summaries and pending deltas the reads must not walk."""
    conn.execute(
        'INSERT INTO sum_cluster_class (partition_id, project_id, cluster_uid, detector_class_name, '
        "class_id, n) SELECT %s, %s, md5(g::text)::uuid, 'car', 1, %s FROM generate_series(1, %s) g",
        (big, project, MEMBERS // CLUSTERS, CLUSTERS),
    )
    conn.execute(
        'INSERT INTO sum_cluster_class (partition_id, project_id, cluster_uid, detector_class_name, '
        "class_id, n) SELECT p, pr, gen_random_uuid(), 'car', 1, 3 "
        'FROM (SELECT gen_random_uuid() AS p, gen_random_uuid() AS pr '
        'FROM generate_series(1, %s)) r CROSS JOIN generate_series(1, %s) c',
        (NEIGHBOUR_RUNS, CLUSTERS),
    )
    conn.execute(
        'INSERT INTO sum_deltas (project_id, kind, source, partition_id, cluster_uid, '
        "detector_class_name, class_id, n) SELECT gen_random_uuid(), 8, 'x', p, gen_random_uuid(), "
        "'car', 1, 1 FROM (SELECT gen_random_uuid() AS p FROM generate_series(1, 200)) r "
        'CROSS JOIN generate_series(1, 1000) c'
    )
    conn.execute(
        'INSERT INTO sum_items (project_id, source, class_id, class_source, label_source, '
        "class_validated, excluded, holdout, n) SELECT %s, 'upload', 1, 'detector', '', false, "
        'e, h, 100 FROM (VALUES (false), (true)) a(e) CROSS JOIN (VALUES (false), (true)) b(h)',
        (project,),
    )
    conn.execute(
        'INSERT INTO sum_items (project_id, source, class_id, class_source, label_source, '
        "class_validated, excluded, holdout, n) SELECT gen_random_uuid(), 'upload', c, 'detector', "
        "'', false, false, false, 5 FROM generate_series(1, 20000) g CROSS JOIN generate_series(1, 3) c"
    )


# (case, index alternatives, tables never scanned in full, statement)
CLUSTER_CASES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        'the serving run of a space',
        'uq_cluster_activations_served_key',
        ('cluster_activations',),
        _psycopg(cluster_reads._SERVING),
    ),
    (
        'clusters of a category by size',
        'pk_sum_cluster_class|sum_cluster_class_pkey',
        # the sizes are the kept summary of the run (one row per cluster and class) plus the deltas
        # not yet compacted, read by their partition key; no member of the run is read
        ('sum_cluster_class', 'sum_deltas', 'cluster_memberships', 'item_state'),
        _psycopg(cluster_reads._COUNTS),
    ),
    (
        'the live items of a category',
        'pk_sum_items|sum_items_pkey',
        ('sum_items', 'sum_deltas', 'item_state'),
        _psycopg(cluster_reads._CATEGORY_ITEMS),
    ),
    (
        'the cluster of a display number',
        'uq_partition_clusters_display_no',
        ('partition_clusters',),
        _psycopg(cluster_reads._CLUSTER),
    ),
    (
        'first page of a clusters members',
        'ix_cluster_memberships_cluster',
        ('cluster_memberships', 'item_state'),
        _psycopg(cluster_reads._MEMBERS_FIRST),
    ),
    (
        'a deeper page of a clusters members',
        'ix_cluster_memberships_cluster',
        ('cluster_memberships', 'item_state'),
        _psycopg(cluster_reads._MEMBERS_AFTER_SCORED),
    ),
    (
        'the unscored members of a cluster',
        'ix_cluster_memberships_cluster',
        ('cluster_memberships', 'item_state'),
        _psycopg(cluster_reads._MEMBERS_UNSCORED),
    ),
    (
        'the unscored tail of a clusters members',
        'ix_cluster_memberships_cluster',
        ('cluster_memberships', 'item_state'),
        _psycopg(cluster_reads._MEMBERS_AFTER_UNSCORED),
    ),
)  # fmt: skip


@pytest.mark.parametrize(
    ('case', 'index', 'tables', 'statement'), CLUSTER_CASES, ids=[c[0] for c in CLUSTER_CASES]
)
def test_each_cluster_read_uses_its_index_and_never_scans_its_table(
    cluster_planner, case: str, index: str, tables: tuple[str, ...], statement: str
) -> None:
    conn, params = cluster_planner
    plan = explain(conn, statement, params)
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'
    if 'members' in case:
        assert 'Sort' not in plan, f'{case} sorts instead of walking the index:\n{plan}'


def test_the_cluster_sizes_in_view_cost_what_the_rule_hides(cluster_planner) -> None:
    """Under a rule hiding one day (1,439 of the run's 60,000 photos) the sizes of the clusters and
    the live items of a category read the photos the rule hides through its own index
    (``ix_photo_state_taken``) and never scan the run's memberships, ``item_state``, ``photo_state``
    or the kept summary."""
    conn, params = cluster_planner
    rule = ActiveRule(None, 'date_range', 'hide', {'from': '2020-01-01', 'to': '2020-01-01'})
    view = view_filter_of(
        LibraryScope(project_id=params['p'], location_policy='store', exclusion_rules=(rule,))
    )
    cases = (
        ('clusters of a category by size in view', cluster_reads._hidden_counts(view.left_out)),
        ('the live items of a category in view', cluster_reads._hidden_items(view.left_out)),
    )  # fmt: skip
    for case, statement in cases:
        plan = explain(conn, _psycopg(statement), {**params, **view.params})
        assert 'ix_photo_state_taken' in plan, f'{case}:\n{plan}'
        for table in ('cluster_memberships', 'item_state', 'photo_state', 'sum_cluster_class'):
            assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'


def test_a_face_of_a_merged_person_names_the_person_it_was_merged_into(planner) -> None:
    """``FACES_SQL`` follows a merge one step, read as the application; the merge is rolled back."""
    conn, params = planner
    faces = conn.execute(
        'SELECT DISTINCT ON (fs.person_entity_key) fs.face_key, fs.person_entity_key '
        'FROM face_state fs WHERE fs.project_id = %(p)s AND fs.person_entity_key IS NOT NULL '
        'ORDER BY fs.person_entity_key, fs.face_key LIMIT 2',
        params,
    ).fetchall()
    (merged_face, merged), (kept_face, kept) = faces
    want = conn.execute(
        'SELECT e.entity_id, s.name FROM entities e JOIN entity_state s USING (entity_key) '
        'WHERE e.entity_key = %(k)s',
        {'k': kept},
    ).fetchone()
    with conn.transaction(force_rollback=True):
        conn.execute(
            'UPDATE entity_state SET merged_into = %(into)s WHERE entity_key = %(k)s',
            {'into': kept, 'k': merged},
        )
        with as_app(conn, params['p']) as app:
            rows = app.execute(
                _psycopg(core_reads.FACES_SQL),
                {'project': params['p'], 'keys': [merged_face, kept_face]},
            ).fetchall()
    named = {r[0]: (r[5], r[6]) for r in rows}
    assert named[merged_face] == named[kept_face] == tuple(want)
