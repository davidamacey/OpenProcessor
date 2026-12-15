"""The report: the schema of inventory.json (plan 18, 4.5) on recorded inputs, the join, the budgets, the resolve helpers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import psycopg

from scripts.bench.live_checks import rows_db
from scripts.bench.sqlaudit import budgets as bud, normalise as nm, report as rep, resolve as res
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


PAGE = 'SELECT a FROM photo WHERE project_id = :p ORDER BY a OFFSET :off LIMIT :lim'
TEMPLATE = f'SELECT b FROM photo WHERE {nm.HOLE} ORDER BY b'
ROW_KEYS = {
    'key', 'site', 'file_line', 'kind', 'flags', 'other_sites', 'entries', 'class', 'plan_tests',
    'generic_plan_at_scale', 'pgss', 'unresolved',
}  # fmt: skip


def static_doc() -> dict[str, Any]:
    return {
        'schema': 1,
        'sites': [
            {'site': 'src.db.repos.x:page', 'file_line': 'src/db/repos/x.py:10', 'kind': 'text', 'text': PAGE,
             'template': False, 'flags': ['offset'], 'key': nm.key(PAGE), 'pattern': None},
            {'site': 'src.db.repos.x:dyn', 'file_line': 'src/db/repos/x.py:30', 'kind': 'text', 'text': TEMPLATE,
             'template': True, 'flags': [], 'key': nm.key(TEMPLATE), 'pattern': nm.template_pattern(TEMPLATE).pattern},
            {'site': 'src.db.repos.x:never', 'file_line': 'src/db/repos/x.py:50', 'kind': 'text',
             'text': 'SELECT z FROM never_run', 'template': False, 'flags': [], 'key': nm.key('SELECT z FROM never_run'),
             'pattern': None},
            {'site': 'src.db.repos.x:core_one', 'file_line': 'src/db/repos/x.py:70', 'kind': 'core', 'text': None,
             'template': False, 'flags': [], 'key': None, 'pattern': None},
        ],
    }  # fmt: skip


def capture_doc() -> dict[str, Any]:
    def row(
        text: str, entry: str, calls: int, per_request: float | None, requests: int
    ) -> dict[str, Any]:
        return {'key': nm.key(text), 'text': nm.normalise(text), 'entry': entry, 'calls': calls,
                'cursor_executions': calls, 'calls_per_request': per_request, 'requests': requests, 'tests': []}  # fmt: skip

    return {
        'schema': 1,
        'statements': [
            row(PAGE, 'GET /clusters', 4, 2.0, 2),
            row(PAGE, 'task:src.tasks.x', 1, None, 0),
            row(
                'SELECT b FROM photo WHERE x = :x AND y = :y ORDER BY b', 'GET /albums', 3, 20.0, 3
            ),
            row('SELECT q FROM seen_only_under_load', 'GET /albums', 1, 1.0, 1),
        ],
    }


def resolved_doc() -> dict[str, Any]:
    page_key = nm.key(PAGE)
    return {
        'explain': {
            page_key: {'generic_plan_at_scale': {'seq_scan_rows': 50_000, 'index': 'ix', 'path': f'explain/{page_key}.json'},
                       'unresolved': None},
        },
        'pgss': {
            page_key: {'text': nm.normalise(PAGE), 'calls': 9, 'mean_ms': 40.0, 'p95_ms': None, 'temp_blks_written': 7, 'rows': 90},
            'ffffffffffffffff': {'text': 'SELECT unknown FROM x', 'calls': 1, 'mean_ms': 1.0, 'p95_ms': None,
                                 'temp_blks_written': 0, 'rows': 1},
        },
    }  # fmt: skip


def inventory(**kw: Any) -> dict[str, Any]:
    return rep.assemble(
        'unit', static_doc(), [capture_doc()], resolved_doc(),
        kw.get('coverage', [{'text': PAGE, 'node': 'tests/db/test_x.py::test_page'}]),
        kw.get('classes', {'GET /clusters': 'B', 'GET /albums': 'A'}),
        kw.get('entries', ['GET /clusters', 'GET /albums', 'GET /never']),
    )  # fmt: skip


def test_the_document_has_the_schema_of_section_4_5() -> None:
    inv = inventory()
    assert {
        'schema',
        'run',
        'statements',
        'entries_unexercised',
        'sites_never_run',
        'unmapped_pgss',
    } <= set(inv)
    assert inv['schema'] == 1
    assert next(iter(inv)) == 'schema'
    assert all(set(row) == ROW_KEYS for row in inv['statements'])
    json.dumps(inv)  # serialisable


def test_a_captured_text_joins_its_static_site_and_gets_plan_tests_and_a_plan() -> None:
    inv = inventory()
    row = next(r for r in inv['statements'] if r['key'] == nm.key(PAGE))
    assert (row['site'], row['kind'], row['flags']) == ('src.db.repos.x:page', 'text', ['offset'])
    assert row['plan_tests'] == ['tests/db/test_x.py::test_page']
    assert row['generic_plan_at_scale']['seq_scan_rows'] == 50_000
    assert {e['entry'] for e in row['entries']} == {'GET /clusters', 'task:src.tasks.x'}
    assert row['class'] == 'B'
    assert row['pgss']['calls'] == 9


def test_a_template_site_matches_by_its_pattern_and_the_gap_lists_are_filled() -> None:
    inv = inventory()
    dyn = next(r for r in inv['statements'] if r['site'] == 'src.db.repos.x:dyn')
    assert dyn['entries'][0]['calls_per_request'] == 20.0
    assert dyn['class'] == 'A'
    assert any(
        r['site'] is None and r['entries'] for r in inv['statements']
    )  # seen under load, no static site
    assert inv['entries_unexercised'] == ['GET /never']
    assert 'src/db/repos/x.py:50' in inv['sites_never_run']
    assert 'src/db/repos/x.py:30' not in inv['sites_never_run']
    assert inv['unmapped_pgss'] == ['ffffffffffffffff']


def test_a_text_with_no_executable_form_is_unresolved_never_dropped() -> None:
    inv = inventory()
    seen = next(r for r in inv['statements'] if r['site'] is None and r['entries'])
    assert seen['unresolved']


def test_registered_budgets_flag_breaches() -> None:
    inv = inventory()
    why = ' '.join(w for b in inv['breaches'] for w in b['why'])
    assert 'temp blocks' in why  # class B, temp_blks_written 7
    assert 'calls per request' in why  # 20 on a class A route, ceiling 6
    assert (
        inv['verdict']['verdict'] == 'fail'
    )  # the 50000-row seq scan is above the live checks' bar


def test_the_markdown_has_every_gap_section() -> None:
    text = rep.markdown(inventory(), [{'queryid': '1', 'calls': 2, 'mean_ms': 3.0}])
    for title in (
        'Budget breaches',
        'no plan test',
        'Routes and tasks never exercised',
        'Sites never run',
        'Heaviest',
    ):
        assert title in text


def test_without_coverage_every_statement_is_listed_as_lacking_a_plan_test() -> None:
    inv = rep.assemble('unit', static_doc(), [capture_doc()], None, None, None, None)
    assert not inv['coverage_supplied']
    assert 'coverage not supplied' in rep.markdown(inv)


def test_the_cli_writes_json_and_markdown(tmp_path: Path) -> None:
    paths = {}
    for name, doc in (
        ('static', static_doc()),
        ('capture', capture_doc()),
        ('resolved', resolved_doc()),
    ):
        paths[name] = tmp_path / f'{name}.json'
        paths[name].write_text(json.dumps(doc))
    code = rep.main(
        [
            '--run',
            'unit',
            '--static',
            str(paths['static']),
            '--capture',
            str(paths['capture']),
            '--resolved',
            str(paths['resolved']),
            '--out-dir',
            str(tmp_path / 'out'),
        ]
    )
    assert code == 0
    assert json.loads((tmp_path / 'out/inventory.json').read_text())['run'] == 'unit'
    assert (tmp_path / 'out/inventory.md').read_text().startswith('# SQL inventory unit')


# --- budgets -------------------------------------------------------------------------------------


def test_budgets_register_section_9_1() -> None:
    assert set(bud.BUDGETS) == set('ABCDEFGHIJ')
    assert (bud.BUDGETS['A'].p95_ms, bud.BUDGETS['A'].statement_p95_ms) == (80, 5)
    assert bud.strictest(['C', 'A', 'B']) == 'A'
    assert bud.strictest(['?']) is None
    assert bud.exceeds('A', statement_p95_ms=6) == ['statement p95 6 ms > 5 ms']
    assert bud.exceeds('A', statement_p95_ms=5) == []


# --- resolve helpers -----------------------------------------------------------------------------


def test_placeholders_are_numbered_once_per_name() -> None:
    assert (
        res.numbered('SELECT 1 WHERE a = :a AND b = %(b)s AND c = :a::int')
        == 'SELECT 1 WHERE a = $1 AND b = $2 AND c = $1::int'
    )


def test_plan_summary_reads_the_largest_sequential_scan_and_the_first_index() -> None:
    plan = {
        'Node Type': 'Nested Loop',
        'Plans': [
            {'Node Type': 'Seq Scan', 'Relation Name': 'big'},
            {'Node Type': 'Index Scan', 'Index Name': 'ix_small', 'Plans': [{'Node Type': 'Seq Scan', 'Relation Name': 'small'}]},
        ],
    }  # fmt: skip
    out = res.plan_summary(plan, {'big': 900_000, 'small': 10})
    assert out == {'seq_scan_rows': 900_000, 'index': 'ix_small', 'indexes': ['ix_small']}


class FakeConn:
    def execute(self, sql: str, *args: Any) -> list[tuple[Any, ...]]:
        if 'pg_class' in sql:
            return [('photo', 1_000_000)]
        return [
            ('SELECT a FROM photo WHERE id = $1', 3, 6.0, 9, 2),
            ('SELECT a FROM photo WHERE id = $1', 1, 2.0, 1, 0),
        ]


def test_explain_all_imports_the_live_checks_explain_and_keeps_unresolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_explain(
        _conn: Any, statement: dict[str, Any], params: Any, project: Any
    ) -> dict[str, Any] | None:
        if 'ANY' in statement['query']:
            statement['explain_error'] = 'could not determine data type of parameter $1'
            return None
        return {'Node Type': 'Seq Scan', 'Relation Name': 'photo'}

    monkeypatch.setattr(rows_db, 'explain_statement', fake_explain)
    conn: Any = FakeConn()
    out = res.explain_all(
        conn,
        {'k1': 'SELECT 1 FROM photo WHERE a = :a', 'k2': 'SELECT 1 WHERE a = ANY(:a)'},
        None,
        tmp_path,
    )
    assert out['k1']['generic_plan_at_scale']['seq_scan_rows'] == 1_000_000
    assert (tmp_path / 'explain/k1.json').exists()
    assert out['k2'] == {
        'generic_plan_at_scale': None,
        'unresolved': 'could not determine data type of parameter $1',
    }


def test_pgss_rows_of_one_text_merge_whatever_their_query_identifiers() -> None:
    merged = res.pgss_by_key(fake_as(psycopg.Connection, FakeConn()))
    (slot,) = merged.values()
    assert (slot['calls'], slot['rows'], slot['mean_ms']) == (4, 10, 2.0)
    assert slot['p95_ms'] is None


def test_statements_to_plan_prefers_static_text_and_adds_pgss_only_keys() -> None:
    texts = res.statements_to_plan(static_doc(), resolved_doc()['pgss'])
    assert texts[nm.key(PAGE)] == PAGE
    assert texts['ffffffffffffffff'] == 'SELECT unknown FROM x'
    assert nm.key(TEMPLATE) not in texts
