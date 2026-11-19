"""An exact total equals a ``GROUP BY`` count of the same rows; a capped one is ``min(count, cap)``
(15b section 5, rule 9). Random filters over a small project; the summary tables are rebuilt from
the rows first, as the compactor leaves them."""

from __future__ import annotations

import asyncio
import random

import psycopg
import pytest
from _item_read_support import new_project, seed_items
from sqlalchemy import func, select, text

from src.db.queries.item_filter import FilterScope, item_filter_sql, visibility_clauses
from src.db.queries.totals import count_items, exact_total
from src.db.repos.item_reads import resolve_scope
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import TOTAL_CAP


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

DRAWS = 40


def _draw(rng: random.Random) -> ItemFilter:
    fields: dict[str, object] = {}
    if rng.random() < 0.5:
        fields['class_source'] = rng.choice(['detector', 'human'])
    if rng.random() < 0.5:
        fields['label_validated'] = rng.random() < 0.5
    if rng.random() < 0.3:
        fields['conf_min'] = round(rng.random(), 2)
    if rng.random() < 0.3:
        fields['review_status'] = [rng.choice(['validated', 'pending', 'excluded'])]
    return ItemFilter(**fields)


def test_exact_totals_equal_a_group_by_and_capped_ones_are_min_of_count_and_cap(pg_env) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project)
        conn.execute(
            'INSERT INTO sum_items (project_id, source, class_id, class_source, label_source, '
            'class_validated, excluded, holdout, n) SELECT project_id, %s, coalesce(class_id, -1), '
            "coalesce(class_source, ''), coalesce(label_source, ''), class_validated, excluded, "
            'holdout, count(*) FROM item_state WHERE project_id = %s GROUP BY 1, 2, 3, 4, 5, 6, 7, 8',
            ('camera', project),
        )
    rng = random.Random(7)

    async def check() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            for _ in range(DRAWS):
                f = _draw(rng)
                scope: FilterScope = await resolve_scope(session, project, f)
                where = item_filter_sql(
                    f, scope, extra=visibility_clauses(include_test=False, include_excluded=False)
                )
                conditions = ['s.project_id = :p', *([where.where] if where.where else [])]
                counted_rows = (
                    select(func.count())
                    .select_from(text('item_state s'))
                    .where(text(' AND '.join(conditions)))
                )
                truth = int(
                    (
                        await session.execute(counted_rows, {**where.params, 'p': project})
                    ).scalar_one()
                )
                exact = await exact_total(
                    session, f, scope, project_id=project, holdout=False, excluded=False
                )
                if exact is not None and 'excluded' not in f.review_status:
                    assert exact.n == truth, f
                counted = await count_items(session, project, where, cap=TOTAL_CAP)
                assert counted.n == min(truth, TOTAL_CAP), f
                assert counted.capped == (truth > TOTAL_CAP)

    asyncio.run(check())
