"""Plan of the entries page of a dataset import (pending the wave run: needs PostgreSQL 18).

``GET /datasets/imports/{import_id}/entries`` reads the ledger rows of one import by image key, from just
after the last key served (``entry_rows``: keyset on ``image_key``, never OFFSET; the total is counted by
``entry_total`` on the first page only). Run as the application role under row-level security (``_app_plan``),
against an import of 20,000 ledger rows among nine others of 20,000 (a library holds many imports): the plan must read the import
by the primary key ``(import_id, image_key)``, hold no sequential scan of ``dataset_import_images``, no
OFFSET and no JIT section, and read no more rows than the page.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.services.curation.dataset_import.rows import EntryFilter, entry_rows, entry_total


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


pytestmark = pytest.mark.db

ROWS = 20_000
IMPORTS = 10
LIMIT = 51


class _Recorder:
    """Stands in for the session: keeps the statement the function sends."""

    def __init__(self) -> None:
        self.statements: list[Any] = []

    async def execute(self, statement: Any) -> Any:
        self.statements.append(statement)

        class _Result:
            def mappings(self) -> list[Any]:
                return []

        return _Result()


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'entries-{uuid.uuid4().hex[:8]}')
        ids = []
        for name in ('main', *(f'other-{n}' for n in range(IMPORTS - 1))):
            row = conn.execute(
                'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
                "VALUES (%s, %s, 'coco', '{}', '{}') RETURNING id",
                (project, name),
            ).fetchone()
            assert row is not None
            ids.append(row[0])
            conn.execute(
                'INSERT INTO dataset_import_images (import_id, image_key, status, detail) '
                "SELECT %(i)s, 'img/' || lpad(g::text, 6, '0') || '.jpg', 'written', "
                "jsonb_build_object('ord', g, 'split', CASE WHEN g %% 5 = 0 THEN 'test' ELSE 'train' END, "
                "'label_state', 'labeled') FROM generate_series(1, %(n)s) g",
                {'i': row[0], 'n': ROWS},
            )
        conn.execute('ANALYZE dataset_import_images')
        yield conn, project, ids[0]


def _plan(conn: Any, project: Any, statement: Any) -> list[dict[str, Any]]:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    raw = app_explain(
        conn, 'EXPLAIN (FORMAT JSON) ' + str(compiled), compiled.params, project=project
    ).fetchone()[0]
    return raw if isinstance(raw, list) else json.loads(raw)


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


@pytest.mark.parametrize('after', [None, ['img/010000.jpg']])
@pytest.mark.parametrize('split', [None, 'test'])
def test_a_page_of_entries_reads_the_import_by_its_primary_key_without_offset(
    seeded, after, split
) -> None:
    conn, project, import_id = seeded
    recorder = _Recorder()
    asyncio.run(
        entry_rows(
            cast('AsyncSession', recorder),
            import_id,
            EntryFilter(split=split),
            after=after,
            limit=LIMIT,
        )
    )
    [statement] = recorder.statements
    plan = _plan(conn, project, statement)
    nodes = list(_nodes(plan[0]['Plan']))
    scans = [n for n in nodes if n.get('Relation Name') == 'dataset_import_images']
    assert scans, plan
    for node in scans:
        assert node['Node Type'] != 'Seq Scan', plan
        assert node.get('Index Name') == 'dataset_import_images_pkey', plan
    assert not any(n['Node Type'] == 'Sort' for n in nodes), plan
    assert 'JIT' not in plan[0], plan
    assert 'OFFSET' not in json.dumps(plan).upper(), plan
    assert not any(n['Node Type'] == 'Limit' and n.get('Plan Rows', 0) > LIMIT for n in nodes), plan


def test_the_first_page_counts_the_import_by_its_primary_key(seeded) -> None:
    conn, project, import_id = seeded

    class _Count(_Recorder):
        async def execute(self, statement: Any) -> Any:
            self.statements.append(statement)

            class _Result:
                def scalar_one(self) -> int:
                    return 0

            return _Result()

    counter = _Count()
    asyncio.run(entry_total(cast('AsyncSession', counter), import_id, EntryFilter()))
    [statement] = counter.statements
    plan = _plan(conn, project, statement)
    scans = [
        n for n in _nodes(plan[0]['Plan']) if n.get('Relation Name') == 'dataset_import_images'
    ]
    assert scans, plan
    assert all(n['Node Type'] != 'Seq Scan' for n in scans), plan
    assert 'JIT' not in plan[0], plan
