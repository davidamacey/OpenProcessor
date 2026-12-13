"""The static statement inventory: kinds, flags (each with a positive and a negative fixture), exclusions, Rust."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import pytest

from scripts.bench.sqlaudit import inventory_static as inv


REPO = Path(__file__).resolve().parents[2]


def scan_source(tmp_path: Path, source: str, rel: str = 'src/services/thing.py') -> list[inv.Site]:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding='utf-8')
    return inv.scan_python(path, tmp_path)


def flags_of(tmp_path: Path, source: str, rel: str = 'src/services/thing.py') -> set[str]:
    return {f for site in scan_source(tmp_path, source, rel) for f in site.flags}


# --- kinds and names ----------------------------------------------------------------------------


def test_a_text_statement_in_a_function_is_named_module_function(tmp_path: Path) -> None:
    (site,) = scan_source(
        tmp_path,
        """
        from sqlalchemy import text

        async def load(session):
            return await session.execute(text('SELECT a FROM t WHERE id = :id'))
        """,
    )
    assert (site.site, site.kind, site.file_line) == (
        'src.services.thing:load',
        'text',
        'src/services/thing.py:5',
    )


def test_a_module_constant_is_named_module_constant_and_a_docstring_is_not_sql(
    tmp_path: Path,
) -> None:
    sites = scan_source(
        tmp_path,
        '''
        """SELECT a FROM docstring_is_not_sql"""
        _Q = 'SELECT a FROM t'
        def f():
            """UPDATE x SET y = 1 in prose"""
        ''',
    )
    assert [(s.site, s.kind) for s in sites] == [('src.services.thing:_Q', 'text')]


def test_prose_that_starts_with_a_sql_word_is_not_a_statement(tmp_path: Path) -> None:
    assert (
        scan_source(tmp_path, "MSG = 'Select a photo first'\nOTHER = 'select the best of them'\n")
        == []
    )


def test_an_fstring_is_a_template_with_a_pattern(tmp_path: Path) -> None:
    (site,) = scan_source(
        tmp_path,
        """
        def q(where):
            return f'SELECT a FROM t WHERE {where} ORDER BY a'
        """,
    )
    assert site.template
    document = inv.to_json([site])
    assert document['sites'][0]['pattern'] is not None


def test_a_driver_string_and_a_core_builder_and_a_connection(tmp_path: Path) -> None:
    sites = scan_source(
        tmp_path,
        """
        import psycopg
        from sqlalchemy import create_engine, select

        def a(conn):
            conn.execute('SELECT 1 FROM t')

        def b(session):
            return select(1).where(2).subquery(select(3))

        def c(dsn):
            psycopg.connect(dsn)
            return create_engine(dsn)
        """,
    )
    assert sorted((s.site.split(':')[1], s.kind) for s in sites) == [
        ('a', 'driver'),
        ('b', 'core'),
        ('c', 'connection'),
        ('c', 'connection'),
    ]


def test_a_dict_connect_is_not_a_connection(tmp_path: Path) -> None:
    assert scan_source(tmp_path, 'def f(sock):\n    sock.connect(1)\n') == []


# --- flags: one positive and one negative each ---------------------------------------------------


def test_offset_flag(tmp_path: Path) -> None:
    assert 'offset' in flags_of(tmp_path, "Q = 'SELECT a FROM t ORDER BY a OFFSET :off LIMIT 5'")
    assert 'offset' not in flags_of(tmp_path, "Q = 'SELECT a FROM t ORDER BY a OFFSET 0 LIMIT 5'")
    core = 'from sqlalchemy import select\ndef f(n):\n    return select(1).offset(n)\n'
    assert 'offset' in flags_of(tmp_path, core)


def test_select_star_flag(tmp_path: Path) -> None:
    assert 'select_star' in flags_of(tmp_path, "Q = 'SELECT * FROM t'")
    assert 'select_star' in flags_of(tmp_path, "Q = 'SELECT p.* FROM t p'")
    assert 'select_star' not in flags_of(tmp_path, "Q = 'SELECT count(*) FROM t'")


def test_public_id_join_flag(tmp_path: Path) -> None:
    assert 'public_id_join' in flags_of(
        tmp_path, "Q = 'SELECT a FROM t JOIN u ON u.public_id = t.public_id'"
    )
    assert 'public_id_join' not in flags_of(
        tmp_path, "Q = 'SELECT a FROM t JOIN u ON u.id = t.u_id'"
    )


def test_hand_keyset_flag(tmp_path: Path) -> None:
    assert 'hand_keyset' in flags_of(
        tmp_path, "Q = 'SELECT a FROM t WHERE (a, b) > (:a, :b) LIMIT 5'"
    )
    assert 'hand_keyset' not in flags_of(tmp_path, "Q = 'SELECT a FROM t WHERE a > :a LIMIT 5'")


def test_hand_upsert_flag_outside_upserts_only(tmp_path: Path) -> None:
    source = "Q = 'INSERT INTO t (a) VALUES (1) ON CONFLICT (a) DO UPDATE SET a = 2'"
    assert 'hand_upsert' in flags_of(tmp_path, source)
    assert 'hand_upsert' not in flags_of(tmp_path, source, 'src/db/repos/upserts.py')


def test_count_uncapped_flag(tmp_path: Path) -> None:
    assert 'count_uncapped' in flags_of(tmp_path, "Q = 'SELECT count(*) FROM t WHERE a = 1'")
    capped = "Q = 'SELECT count(*) FROM (SELECT 1 FROM t WHERE a = 1 LIMIT 1000) c'"
    assert 'count_uncapped' not in flags_of(tmp_path, capped)


def test_outside_repo_flag(tmp_path: Path) -> None:
    source = "Q = 'SELECT a FROM t'"
    assert 'outside_repo' in flags_of(tmp_path, source, 'src/services/x.py')
    assert 'outside_repo' in flags_of(tmp_path, source, 'scripts/curation/x.py')
    assert 'outside_repo' not in flags_of(tmp_path, source, 'src/db/repos/x.py')


def test_loop_site_flag(tmp_path: Path) -> None:
    looped = """
    from sqlalchemy import text
    async def f(session, rows):
        for r in rows:
            await session.execute(text('UPDATE t SET a = 1 WHERE id = :i'), {'i': r})
    """
    assert 'loop_site' in flags_of(tmp_path, looped)
    chunked = """
    from sqlalchemy import text
    async def f(session, rows):
        for i in range(0, len(rows), 500):
            await session.execute(text('UPDATE t SET a = 1 WHERE id = ANY(:i)'), {'i': rows[i:i + 500]})
    """
    assert 'loop_site' not in flags_of(tmp_path, chunked)


def test_loop_site_flag_reaches_a_module_constant_and_a_statementless_function(
    tmp_path: Path,
) -> None:
    sites = scan_source(
        tmp_path,
        """
        _Q = 'SELECT a FROM t WHERE id = :i'
        async def ends(session, keys):
            for _ in range(5):
                await session.execute(_Q, {'i': keys})

        async def per_row(session, rows):
            for r in rows:
                await read_one(session, r)
        """,
    )
    by_site = {s.site: s for s in sites}
    assert 'loop_site' in by_site['src.services.thing:_Q'].flags
    assert by_site['src.services.thing:per_row'].kind == 'call_loop'


def test_unbounded_list_flag(tmp_path: Path) -> None:
    unbounded = """
    from sqlalchemy import select
    async def f(session):
        return (await session.execute(select(T.a))).all()
    """
    assert 'unbounded_list' in flags_of(tmp_path, unbounded)
    assert 'unbounded_list' not in flags_of(
        tmp_path, unbounded.replace('select(T.a)', 'select(T.a).limit(5)')
    )


def test_orm_entity_list_flag(tmp_path: Path) -> None:
    source = """
    from sqlalchemy import select
    async def f(session):
        return (await session.scalars(select(Photo).limit(5))).all()
    """
    assert 'orm_entity_list' in flags_of(tmp_path, source)
    assert 'orm_entity_list' not in flags_of(
        tmp_path, source.replace('select(Photo)', 'select(Photo.key)')
    )


def test_param_chunk_flag(tmp_path: Path) -> None:
    source = """
    from sqlalchemy import text
    CHUNK = 30000  # stays under the 65535 bind-parameter limit
    async def f(session, rows):
        step = CHUNK
        await session.execute(text('SELECT a FROM t WHERE id = ANY(:i)'), rows[:step])
    """
    assert 'param_chunk' in flags_of(tmp_path, source)
    assert 'param_chunk' not in flags_of(tmp_path, source.replace('CHUNK', 'LIMIT_X'))
    assert 'param_chunk' not in flags_of(
        tmp_path, source.replace('  # stays under the 65535 bind-parameter limit', '')
    )


# --- scope ---------------------------------------------------------------------------------------


def test_exclusions(tmp_path: Path) -> None:
    for rel in (
        'src/db/migrations/versions/0001.py',
        'src/static/x.py',
        'src/ok.py',
        'scripts/curation/ok.py',
        'scripts/bench/tool.py',
        'scripts/other.py',
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('X = 1\n')
    listed = {p.relative_to(tmp_path).as_posix() for p in inv.python_files(tmp_path)}
    assert listed == {'src/ok.py', 'scripts/curation/ok.py'}


def test_definer_bodies_of_migrations_are_sql_file_sites(tmp_path: Path) -> None:
    path = tmp_path / 'src/db/migrations/schema_0024/definer_reads.py'
    path.parent.mkdir(parents=True)
    path.write_text(
        "FUNCTION_HEAD = 'CREATE FUNCTION ... SECURITY DEFINER'\n_FUNCTIONS = (\n    ('op_a', 'x', 'y', 'z'),\n    ('op_b', 'x', 'y', 'z'),\n)\n"
    )
    sql = tmp_path / 'src/db/sql/txt_search.sql'
    sql.parent.mkdir(parents=True)
    sql.write_text('CREATE OR REPLACE FUNCTION txt.word_items(a int)\nRETURNS int AS $$ $$;\n')
    names = sorted(s.site for s in inv.scan_sql_files(tmp_path))
    assert names == [
        'src.db.migrations.schema_0024.definer_reads:op_a',
        'src.db.migrations.schema_0024.definer_reads:op_b',
        'src/db/sql/txt_search.sql:txt.word_items',
    ]


# --- rust ----------------------------------------------------------------------------------------

METADATA: dict[str, Any] = {
    'packages': [
        {'name': 'op_server', 'dependencies': [{'name': 'op_api'}, {'name': 'serde'}]},
        {'name': 'op_api', 'dependencies': [{'name': 'op_storage'}]},
        {'name': 'op_storage', 'dependencies': []},
        {'name': 'op_db', 'dependencies': []},
        {'name': 'op_jobs', 'dependencies': [{'name': 'op_db'}]},
        {'name': 'frame_engine', 'dependencies': []},
    ]
}


def test_shipped_links_follow_workspace_dependencies() -> None:
    links = inv.shipped_links(METADATA)
    assert links['op_storage'] == ['op_server']
    assert 'op_jobs' not in links
    assert 'op_db' not in links


def test_rust_statements_are_sites_with_their_linkage(tmp_path: Path) -> None:
    src = tmp_path / 'engine/crates/op_jobs/src/claim.rs'
    src.parent.mkdir(parents=True)
    src.write_text(
        'pub(crate) const CLAIM: Statement = Statement::new(\n    "jobs.claim",\n    "SELECT 1",\n);\n'
        'pub const fn new(name: &str) -> Self {}\n'
        'fn explain() {\n    let s = Statement::new("test.x", sql);\n}\n'
    )
    sites = inv.scan_rust(tmp_path, METADATA)
    assert [(s.site, s.extra['shipped_binaries']) for s in sites] == [
        ('op_jobs::CLAIM', []),
        ('op_jobs::explain', []),
    ]
    assert all(s.kind == 'rust' for s in sites)


# --- the sites of plan 18 section 11, on the real tree --------------------------------------------


def _real(rel: str) -> list[inv.Site]:
    return inv.scan_python(REPO / rel, REPO)


def test_section_11_offset_site_is_found(tmp_path: Path) -> None:
    src = tmp_path / 'src/db/repos/paged.py'
    src.parent.mkdir(parents=True)
    src.write_text(
        'from sqlalchemy import select\n\n'
        'def page(session, limit, offset):\n'
        '    return session.execute(select(Row).order_by(Row.id).limit(limit).offset(offset))\n'
    )
    [site] = inv.scan_python(src, tmp_path)
    assert 'offset' in site.flags
    assert not any('offset' in s.flags for s in _real('src/db/repos/cluster_card_reads.py'))
    for rel in (
        'src/db/repos/ingest_sources.py',
        'src/db/repos/training_runs.py',
        'src/db/repos/near_dup.py',
        'src/db/repos/records.py',
        'src/services/curation/dataset_import/rows.py',
    ):
        assert not any('offset' in s.flags for s in _real(rel)), rel


def test_section_11_connection_sites_are_found() -> None:
    """After SQC1 the allow-listed bootstrap site is the only connection site the scan lists; four moved behind engine.py."""
    kept = 'src/db/schema_upgrade.py'
    moved = (
        'src/services/backup/dump_restore.py',
        'src/services/backup/verify.py',
        'src/services/backup/swap.py',
        'src/tasks/beat_lock.py',
        'src/db/migrations/vector_owner.py',
    )
    assert {s.file_line.split(':')[0] for s in _real(kept) if s.kind == 'connection'} == {kept}
    # vector_owner.py stays as it is (the helper of released revisions 0054 and 0057, which never change);
    # it is under the excluded migrations tree, so the scan never lists it
    assert not any(p.relative_to(REPO).as_posix() == moved[-1] for p in inv.python_files(REPO))
    for rel in moved[:-1]:
        assert not [s for s in _real(rel) if s.kind == 'connection'], rel


def test_section_11_per_row_sites_are_found() -> None:
    sites = _real('src/db/repos/classes.py')
    looped = {s.site.split(':')[1] for s in sites if 'loop_site' in s.flags}
    assert {'set_hotkeys', '_insert_many'} <= looped
    assert any('loop_site' in s.flags for s in _real('src/services/embedding_spaces/views.py'))
    assert any('loop_site' in s.flags for s in _real('src/services/curation/review_listing.py'))
    assert any(
        s.site.endswith(':_MERGED_INTO') and 'loop_site' in s.flags
        for s in _real('src/db/repos/gallery_state.py')
    )


def test_the_tool_runs_offline_and_writes_the_document(tmp_path: Path) -> None:
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src/a.py').write_text("Q = 'SELECT a FROM t OFFSET :o'\n")
    (tmp_path / 'scripts/curation').mkdir(parents=True)
    (tmp_path / 'src/db/sql').mkdir(parents=True)
    (tmp_path / 'engine/crates').mkdir(parents=True)
    meta = tmp_path / 'meta.json'
    meta.write_text(json.dumps(METADATA))
    out = tmp_path / 'x.json'
    assert (
        inv.main(['--out', str(out), '--repo', str(tmp_path), '--cargo-metadata', str(meta)]) == 0
    )
    document = json.loads(out.read_text())
    assert document['schema'] == 1
    assert document['counts'] == {'text': 1}
    assert document['sites'][0]['flags'] == ['offset', 'outside_repo']


def test_a_flag_outside_the_registered_rules_is_refused() -> None:
    with pytest.raises(ValueError, match='registered rules'):
        inv.to_json([inv.Site('m:f', 'f.py:1', 'text', 'SELECT 1', flags=['made_up'])])
