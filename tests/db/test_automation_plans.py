"""Plans of the statements of rules with actions (lane L-RU; pending the wave run: needs PostgreSQL 18).

The ``planner`` frame of ``test_library9_plans.py``, for this lane's statements only: a project beside a neighbour
that holds as many rows, each table loaded by a ``@seeded`` function (one ``generate_series`` statement per table,
with the foreign-key triggers off), every table analysed, the planner on its defaults. Every plan runs as the
application role (``_app_plan.app_explain``: under row-level security, as the product runs a statement).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from _library_seed import vacuum
from _research_seed import make_project
from _site_plan import explain
from fixtures.seed_cache import Seed, seed_handle


pytestmark = pytest.mark.db

SEEDED: list[tuple[str, Callable[[Any, uuid.UUID, int], None]]] = []
"""``(table, loader)``: ``loader(conn, project, base)`` writes the project's rows, keys above ``base``."""


def seeded(table: str) -> Callable[[Callable[[Any, uuid.UUID, int], None]], Callable[..., None]]:
    def register(loader: Callable[[Any, uuid.UUID, int], None]) -> Callable[..., None]:
        SEEDED.append((table, loader))
        return loader

    return register


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'ru-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'ru-{uuid.uuid4().hex[:8]}')
    conn.execute('SET session_replication_role = replica')
    for _table, loader in SEEDED:
        loader(conn, project, 0)
        loader(conn, other, 1_000_000)
    conn.execute('RESET session_replication_role')
    # VACUUM ANALYZE: the index-only plans need the visibility map autovacuum would set
    vacuum(conn, *sorted({table for table, _ in SEEDED}))
    return {'project': str(project)}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project beside a neighbour that holds as many rows."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, {'p': uuid.UUID(handle['project'])}


PHOTOS = 100_000


@seeded('photo_state')
def _photo_state(conn: Any, project: uuid.UUID, base: int) -> None:
    """100,000 photos in the default list (the shape of the library frame's photo state)."""
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, time_source, favourite, hidden, archived, '
        "revision, updated_at) SELECT %(base)s + g, %(p)s, TIMESTAMP '2019-01-01' + g * interval '3 minutes', "
        "'exif', false, false, false, 1, now() FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PHOTOS},
    )


@seeded('photos')
def _photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """The catalogue rows of the same photos, stored by ingest groups of 100 (one transaction id each, as
    ``added_xid``), so the rules' walk has the shape of a real library."""
    conn.execute(
        'INSERT INTO photos (photo_key, project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source, added_xid) OVERRIDING SYSTEM VALUE SELECT %(base)s + g, %(p)s, '
        "gen_random_uuid(), decode(repeat('00', 16), 'hex'), 'p/' || g, 10, 640, 480, 1, 'gpu', 'test', "
        '(10000 + %(base)s + g / 100)::text::xid8 FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': PHOTOS},
    )


# --- lane L-RU: rules with actions (statements A1, A2, A3 and the runs list) --------------------

AUTOMATION_RULE = uuid.UUID('3d5f7a91-4b6c-4e80-9a2e-6c8d0f1b3a45')
AUTOMATION_ROWS = 100_000
OTHER_RULES = 20_000
"""The rules of a deployment besides the one the statements name: each has its cursor."""
RULES_PER_PHOTO = (
    AUTOMATION_RULE,
    uuid.UUID('7b2e9c14-0d3a-4f6b-8a51-2c9e4d7f1a03'),
    uuid.UUID('c41a8e75-6b0f-4d29-9e3c-5a7d2f1b8e60'),
    uuid.UUID('e90d3b62-1f4c-4a87-b5d9-8c2a6e0f3b17'),
)
"""A library with automation has several rules acting on the same photo: a photo is read by its key and then
by the rule and action, so the primary key (rule, action, photo) is the narrower probe."""


@seeded('automation_runs')
def _automation_runs(conn: Any, project: uuid.UUID, base: int) -> None:
    """Half the photos acted on by one action of each of four rules (the "acted once" rows of busy rules)."""
    conn.execute(
        'INSERT INTO automation_runs (project_id, rule_id, action_id, action, photo_key, op_id) '
        "SELECT %(p)s, r.rule_id, 'act-1', 'set_favourite', %(base)s + g, gen_random_uuid() "
        'FROM generate_series(2, %(n)s, 2) g CROSS JOIN unnest(%(rules)s::uuid[]) AS r(rule_id)',
        {
            'p': project,
            'rules': [str(r) for r in RULES_PER_PHOTO],
            'base': base,
            'n': AUTOMATION_ROWS,
        },
    )


@seeded('automation_cursors')
def _automation_cursors(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO automation_cursors (rule_id, project_id, rule_revision, after_xid, after_key) '
        'VALUES (%(rule)s, %(p)s, 1, (10500 + %(after)s)::text::xid8, %(after)s)',
        {'rule': uuid.uuid4() if base else AUTOMATION_RULE, 'p': project, 'after': base + 50_000},
    )
    conn.execute(
        'INSERT INTO automation_cursors (rule_id, project_id, rule_revision, after_xid, after_key) '
        "SELECT gen_random_uuid(), %(p)s, 1, '10500'::xid8, 0 FROM generate_series(1, %(n)s)",
        {'p': project, 'n': OTHER_RULES},
    )


@seeded('analysis_ledger')
def _text_ledger(conn: Any, project: uuid.UUID, base: int) -> None:
    """The text reader has settled every photo but one in ten."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT %(base)s + g, %(p)s, 'text_reader', 1, CASE WHEN g %% 10 = 0 THEN 'pending' ELSE 'done' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('claims')
def _confirmed_faces(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        "subject_face_id, subject_entity_key, added_xid) SELECT %(p)s, 'human', 'human', 'face_confirmed', "
        "'face', %(base)s + g, gen_random_uuid(), %(base)s + 1, (20000 + %(base)s + g / 1000)::text::xid8 "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('claims')
def _marks(conn: Any, project: uuid.UUID, base: int) -> None:
    """A library that has marked its photos: one photo in twenty favourited and one in forty archived by a
    person (a mark claim each), a tenth of them withdrawn again (the lock reads the live ones)."""
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, payload, added_xid) '
        "SELECT %(p)s, 'human', 'human', CASE WHEN g %% 40 = 0 THEN 'archived_set' ELSE 'favourite_set' END, "
        "'photo', %(base)s + g, '{\"value\": true}'::jsonb, (20000 + %(base)s + g / 1000)::text::xid8 "
        'FROM generate_series(20, %(n)s, 20) g',
        {'p': project, 'base': base, 'n': AUTOMATION_ROWS},
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, withdraws_claim_id, added_xid) '
        "SELECT project_id, actor_kind, actor, 'withdraw', 'claim', claim_id, added_xid FROM claims "
        "WHERE project_id = %(p)s AND kind IN ('favourite_set', 'archived_set') AND claim_id %% 10 = 0",
        {'p': project},
    )


@seeded('label_operations')
def _automation_operations(conn: Any, project: uuid.UUID, base: int) -> None:
    """The library keeps at most 6,000 operations; a rule's runs are a few of them."""
    conn.execute(
        'INSERT INTO label_operations (project_id, kind, status, params, created_by, created_at) '
        "SELECT %(p)s, CASE WHEN g %% 6 = 0 THEN 'automation_run' ELSE 'annotate' END, 'written', "
        "jsonb_build_object('rule_id', %(rule)s::text, 'action', 'archive'), 'human:library', "
        "now() - g * interval '1 minute' FROM generate_series(1, 6000) g",
        {'p': project, 'rule': str(AUTOMATION_RULE)},
    )


ALBUM = 7
"""The entity key (above the project's base) of the album the album and keyword actions write to."""
HOLDOUT_EVERY = 50


@seeded('membership_state')
def _album_members(conn: Any, project: uuid.UUID, base: int) -> None:
    """One photo in four is in the album already (a person's earlier decision the lock reads)."""
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "SELECT %(album)s, %(p)s, 'photo', %(base)s + g, 'human' FROM generate_series(4, %(n)s, 4) g",
        {'p': project, 'base': base, 'n': PHOTOS, 'album': base + ALBUM},
    )


@seeded('item_state')
def _items(conn: Any, project: uuid.UUID, base: int) -> None:
    """One item on each photo; the items of one photo in 50 are in the frozen test holdout."""
    conn.execute(
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, geometry_source, '
        'geometry_revision, region_revision, holdout, created_at, updated_at) '
        "SELECT %(base)s + g, %(p)s, %(base)s + g, gen_random_uuid(), '{0,0,1,1}', 1, 1, 'detector', 0, 0, "
        'g %% %(every)s = 0, now(), now() FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': PHOTOS, 'every': HOLDOUT_EVERY},
    )


OTHER_DOCUMENTS = 5_000
REVISIONS = 12


@seeded('config_documents')
def _rule_documents(conn: Any, project: uuid.UUID, base: int) -> None:
    """200 rules (one in ten enabled in its current revision) among 5,000 other documents of the project (prompt
    packs), twelve revisions each: a deployment's configuration table holds many documents of many kinds, and
    the rules are a small part of it, so a plan that reads the table whole would show."""
    conn.execute(
        'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
        "SELECT %(p)s, k, k || '-' || g, %(revisions)s, 'test' FROM unnest(ARRAY['library_automation', "
        "'prompt_pack'], ARRAY[200, %(others)s]) AS t(k, n), generate_series(1, t.n) g",
        {'p': project, 'others': OTHER_DOCUMENTS, 'revisions': REVISIONS},
    )
    conn.execute(
        'INSERT INTO config_revisions (config_id, revision, body, body_sha256, created_by) '
        "SELECT d.id, r, jsonb_build_object('enabled', r = d.current_revision AND d.name LIKE '%%0'), 'x', 'test' "
        'FROM config_documents d, generate_series(1, d.current_revision) r WHERE d.project_id = %(p)s',
        {'p': project},
    )


@seeded('config_revisions')
def _revisions(_conn: Any, _project: uuid.UUID, _base: int) -> None:
    """Written with their documents; registered so the table is analysed."""


def _automation_params(conn: Any, project: uuid.UUID, keys: list[int]) -> dict[str, Any]:
    return {
        'project': project,
        'keys': keys,
        'lim': 1000,
        'rule': str(AUTOMATION_RULE),
        'action_id': 'act-1',
        'after_xid': '10500',
        'after_key': 50_000,
        'kind': 'text_reader',
        'n': 10_000,
    }


def _automation_binds(planner: Any, keys: list[int] | None = None) -> dict[str, Any]:
    conn, params = planner
    return _automation_params(conn, params['p'], keys or list(range(50_001, 51_001)))


def _no_scan(plan: str, *tables: str) -> None:
    for table in tables:
        assert f'Seq Scan on {table} ' not in plan, plan


RULE_FILTER = {'match': 'all', 'rules': [{'field': 'archived', 'op': 'is', 'value': False}]}


def _eligibility(project: uuid.UUID) -> Any:
    """The rule's eligibility as the run builds it, in a library whose exclusion rules keep a person out of
    anything it makes (a person rule: its predicate and the unprocessed-faces test) and hide a month (a view and
    a created rule)."""
    from src.db.queries.library_filter import LibraryScope
    from src.domain.library_visibility import ActiveRule
    from src.services.library import automation_run

    rules = (
        ActiveRule(1, 'person', 'block', {'entity_key': 9}, person_key=9),
        ActiveRule(2, 'date_range', 'hide', {'from': '2019-06-01', 'to': '2019-06-30'}),
    )
    scope = LibraryScope(project_id=project, location_policy='store', exclusion_rules=rules)
    return automation_run.eligibility_in(scope, RULE_FILTER)


def test_a1_the_candidates_probe_the_acted_rows_by_the_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    sql = repo.candidate_statement(
        ('s.project_id = :project',), trigger='text_read', action='set_favourite', entity_param=None
    )
    plan = explain(
        planner[0],
        _psycopg(sql),
        _automation_binds(planner),
        project=planner[1]['p'],
    )
    assert 'pk_automation_runs' in plan, plan
    for table in ('automation_runs', 'photo_state', 'analysis_ledger'):
        assert f'Seq Scan on {table}' not in plan, plan


def test_a2_the_cursor_is_read_by_its_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = explain(
        planner[0],
        _psycopg(repo.READ_CURSOR_SQL.text),
        _automation_binds(planner),
        project=planner[1]['p'],
    )
    assert 'pk_automation_cursors' in plan, plan


def test_a3_the_window_walks_the_photos_by_transaction_and_key_and_stops_at_its_limit(
    planner,
) -> None:
    """Audit B2: the window reads ``photos`` after the ``(added_xid, photo_key)`` cursor on
    ``ix_photos_added_xid`` in index order (no sort), below the snapshot horizon."""
    from src.db.repos import automation_runs as repo

    plan = explain(
        planner[0],
        _psycopg(repo.KEYS_AFTER_SQL.text),
        _automation_binds(planner),
        project=planner[1]['p'],
    )
    assert 'ix_photos_added_xid' in plan, plan
    assert 'Limit' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Sort' not in plan, plan


def test_a3_the_window_reads_each_photos_ledger_row_by_its_primary_key(planner) -> None:
    """Audits B1 and B2: the pipeline triggers' window joins each photo's ledger row of the trigger's kind
    (missing or ``pending`` holds the cursor) by ``pk_analysis_ledger (photo_key, kind)``, never a scan of the
    ledger, while it walks ``ix_photos_added_xid``."""
    from src.db.repos import automation_runs as repo

    plan = explain(
        planner[0],
        _psycopg(repo.LEDGER_AFTER_SQL.text),
        _automation_binds(planner),
        project=planner[1]['p'],
    )
    assert 'pk_analysis_ledger' in plan, plan
    assert 'ix_photos_added_xid' in plan, plan
    assert 'Limit' in plan, plan
    for table in ('analysis_ledger', 'photos'):
        assert f'Seq Scan on {table}' not in plan, plan


def test_a3_the_confirmed_faces_walk_their_partial_index_in_order(planner) -> None:
    """Audit B2: the ``face_confirmed`` claims after the ``(added_xid, claim_id)`` cursor, on the partial
    index in its order."""
    from src.db.repos import automation_runs as repo

    plan = explain(
        planner[0],
        _psycopg(repo.CONFIRMED_AFTER_SQL.text),
        _automation_binds(planner),
        project=planner[1]['p'],
    )
    assert 'ix_claims_face_confirmed' in plan, plan
    assert 'Limit' in plan, plan
    assert 'Seq Scan on claims' not in plan, plan
    assert 'Sort' not in plan, plan


def test_ru_the_runs_of_a_rule_walk_the_recent_operations_index(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = explain(
        planner[0],
        _psycopg(repo.RUNS_SQL.text),
        _automation_binds(planner),
        project=planner[1]['p'],
    )
    assert 'ix_label_operations_recent' in plan or 'ix_label_operations_project_kind' in plan, plan
    assert 'Seq Scan on label_operations' not in plan, plan


# --- audit F6: the statements as the run and the routes build them ------------------------------------


@pytest.mark.parametrize(
    ('trigger', 'action', 'entity'),
    [
        ('text_read', 'add_to_album', ALBUM),
        ('ingested', 'add_keyword', ALBUM),
        ('ingested', 'add_keyword', None),
        ('person_confirmed', 'set_favourite', None),
        ('meanings_done', 'archive', None),
    ],
)
def test_a1_the_candidates_of_each_lock_with_the_exclusion_rules_probe_by_index(
    planner, trigger: str, action: str, entity: int | None
) -> None:
    """Audit F6: the candidates of a chunk as ``_act_on_slice`` builds them (the eligibility with exclusion rules,
    the trigger's state, the lock of the action, the holdout probe, "not acted on yet"): every table is probed
    per key of the chunk by an index, none is scanned."""
    from src.db.repos import automation_runs as repo
    from src.services.library import automation_run

    project = planner[1]['p']
    elig = _eligibility(project)
    sql = repo.candidate_statement(
        elig.where,
        trigger=trigger,
        action=action,
        entity_param=automation_run.ENTITY_PARAM if entity else None,
    )
    extra = {**elig.params, automation_run.ENTITY_PARAM: entity}
    plan = explain(
        planner[0],
        _psycopg(sql),
        {**_automation_binds(planner), **(extra or {})},
        project=planner[1]['p'],
    )
    assert 'pk_automation_runs' in plan, plan
    assert 'ix_item_state_photo_rank' in plan, plan  # the holdout probe
    if entity is not None:
        assert re.search(r'pk_membership_state|ix_membership_state_subject', plan), plan
    if trigger == 'person_confirmed':
        assert 'ix_claims_photo' in plan, plan
    if action in ('set_favourite', 'archive'):
        assert 'ix_claims_mark_photo' in plan, plan  # the partial index of the mark claims
    if trigger in ('text_read', 'meanings_done'):
        assert 'pk_analysis_ledger' in plan, plan
    _no_scan(
        plan, 'photo_state', 'automation_runs', 'analysis_ledger', 'item_state', 'membership_state',
        'claims', 'photos',
    )  # fmt: skip


def test_ru_the_preview_counts_to_its_cap_with_an_index_probe_per_action(planner) -> None:
    """Audit F6: the preview of a rule with an album action it already holds and a new favourite action, as
    ``automations.preview`` builds it; the count stops at the cap."""
    from src.db.repos import automation_runs as repo
    from src.domain.automations import Action
    from src.services.library import automations

    project = planner[1]['p']
    elig = _eligibility(project)
    acting = [
        (Action('act-1', 'add_to_album', uuid.uuid4().hex, None), ALBUM),
        (Action('new:1', 'set_favourite', None, None), None),
    ]
    branches, bound = automations.preview_branches(acting)
    sql = repo.preview_statement(elig.where, trigger='text_read', branches=branches)
    plan = explain(
        planner[0],
        _psycopg(sql),
        {**_automation_binds(planner), **elig.params, **bound, 'cap': 10_001},
        project=planner[1]['p'],
    )
    assert 'Limit' in plan, plan
    assert 'pk_automation_runs' in plan, plan
    assert 'ix_item_state_photo_rank' in plan, plan
    _no_scan(plan, 'automation_runs', 'analysis_ledger', 'item_state', 'membership_state', 'claims')


def test_ru_the_tick_finds_an_enabled_rule_by_the_kind_index_and_the_revision_key(planner) -> None:
    """Audit F6: ``ANY_ENABLED_SQL`` runs for every library every five minutes."""
    from src.db.repos import automation_runs as repo

    plan = explain(
        planner[0],
        _psycopg(repo.ANY_ENABLED_SQL.text),
        _automation_binds(planner),
        project=planner[1]['p'],
    )
    assert 'uq_config_documents_project_id_kind_name' in plan, plan
    assert 'pk_config_revisions' in plan, plan
    _no_scan(plan, 'config_documents', 'config_revisions')


def test_ru_the_next_page_and_the_count_of_a_rules_runs_use_the_operations_index(planner) -> None:
    from src.db.repos import automation_runs as repo

    extra = {'at': '2026-11-29T00:00:00+00:00', 'op': str(uuid.UUID(int=0)), 'n': 50}
    for statement in (repo.RUNS_AFTER_SQL, repo.RUNS_COUNT_SQL):
        plan = explain(
            planner[0],
            _psycopg(statement.text),
            {**_automation_binds(planner), **(extra or {})},
            project=planner[1]['p'],
        )
        assert re.search(r'ix_label_operations_(recent|project_kind)', plan), plan
        _no_scan(plan, 'label_operations')


def test_a2_the_cursor_is_written_by_its_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    extra = {'revision': 1}
    plan = explain(
        planner[0],
        _psycopg(repo.WRITE_CURSOR_SQL.text),
        {**_automation_binds(planner), **(extra or {})},
        project=planner[1]['p'],
    )
    assert 'Conflict Arbiter Indexes: pk_automation_cursors' in plan, plan


def test_a1_the_acted_rows_are_inserted_against_the_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    extra = {'action': 'set_favourite', 'op': str(uuid.UUID(int=1))}
    plan = explain(
        planner[0],
        _psycopg(repo.RECORD_SQL.text),
        {**_automation_binds(planner), **(extra or {})},
        project=planner[1]['p'],
    )
    assert 'Conflict Arbiter Indexes: pk_automation_runs' in plan, plan


def test_a1_each_clause_of_a_candidate_probes_its_own_table_by_index(planner) -> None:
    """The clauses ``candidate_statement`` is made of, each over the chunk of photos by key: the trigger's ledger
    row, the lock of each action, the holdout and "not acted on yet" (the primary key of ``automation_runs``)."""
    from src.db.repos import automation_runs as repo

    clauses = {
        'trigger': (repo.trigger_clause('text_read'), 'pk_analysis_ledger'),
        'confirmed': (repo.trigger_clause('person_confirmed'), 'ix_claims_photo'),
        'album lock': (repo.lock_clause('add_to_album', entity_param='entity'), 'ix_membership_state'),
        'favourite lock': (repo.lock_clause('set_favourite', entity_param=None), 'ix_claims_mark_photo'),
        'holdout': (repo.NOT_HELD_OUT, 'ix_item_state_photo_rank'),
        'acted': (repo.not_acted_clause('rule', 'action_id'), 'pk_automation_runs'),
    }  # fmt: skip
    for name, (clause, index) in clauses.items():
        sql = (
            'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project '
            f'AND s.photo_key = ANY(CAST(:keys AS bigint[])) AND {clause} ORDER BY s.photo_key LIMIT :lim'
        )
        plan = explain(
            planner[0],
            _psycopg(sql),
            {**_automation_binds(planner), 'entity': ALBUM},
            project=planner[1]['p'],
        )
        assert re.search(rf'{index}|pk_membership_state', plan), f'{name}:\n{plan}'
        _no_scan(plan, 'photo_state', 'automation_runs', 'analysis_ledger', 'item_state', 'claims')


def test_a1_the_candidates_function_sends_the_statement_it_is_given(planner) -> None:
    from _site_plan import assert_plan, plan_of_call

    from src.db.repos import automation_runs as repo

    conn, params = planner
    project = params['p']
    sql = repo.candidate_statement(
        ('s.project_id = :project',), trigger='ingested', action='archive', entity_param=None
    )
    bound = _automation_params(conn, project, list(range(50_001, 51_001)))
    plan = plan_of_call(
        conn, lambda s: repo.candidates(s, sql, bound), project=project, tolerate=True
    )
    assert_plan(plan, ('pk_automation_runs',), never_scanned=('automation_runs', 'photo_state'))
