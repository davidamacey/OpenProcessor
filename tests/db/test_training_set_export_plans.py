"""Plans of the training-set export reads (pending the wave run: needs PostgreSQL 18).

The export's cohort count and the per-class and unlabeled counts keep their indexes with a
non-empty ``:excluded_detectors`` (the ``<> ALL`` is a filter on the rows an index finds); the
``detectors`` form reads ``ix_item_state_detector``; the ``excluded_reason`` list and its capped
count read ``ix_item_state_excluded_reason``; the ``in_training_set = false`` page is bounded by
its page ``LIMIT``; the analyser lookup reads ``uq_analysers_identity``. The planner keeps its
defaults. When ``OP_CH2_SEED_PROJECT`` names a project its tables are read as they are; otherwise
the test builds the world of ``test_training_set_plans.py``: two versions of one detector split the
objects of a project of ``PLAN_ROWS`` beside another's, a third boxes one in a hundred, and one in
a hundred is left out by a person.
"""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _item_read_support import PLAN_WORLD_SEED, fill_item_summary
from _site_plan import Recorder, explain, plan_of
from _typed_fakes import as_async_session
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.queries.item_filter.training_set import detector_in_clause, exportable_clause
from src.db.repos import export_counts as counts
from src.db.repos.analysers import _DETECTOR_IDS
from src.db.repos.export_reads import export_cohort
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import TOTAL_CAP


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
PAGE = 51


class Planned:
    """The connection, the project, the analyser ids of the two big detectors and the rare one."""

    def __init__(self, conn: Any, project: Any, ids: list[int], rare: int) -> None:
        self.conn, self.project, self.ids, self.rare = conn, project, ids, rare


def _extras(conn: psycopg.Connection, handle: dict[str, str]) -> dict[str, str]:
    project = uuid.UUID(handle['project'])
    one, two, rare = (
        seed.analyser(conn, name='primary', version='1'),
        seed.analyser(conn, name='primary', version='2'),
        seed.analyser(conn, name='secondary', version='1'),
    )
    conn.execute(
        'UPDATE item_state SET detector_analyser_id = CASE WHEN item_key %% 100 = 1 THEN %s '
        'WHEN item_key %% 2 = 0 THEN %s ELSE %s END WHERE project_id = %s',
        (rare, one, two, project),
    )
    conn.execute(
        "UPDATE item_state SET excluded = true, excluded_reason = 'left_out_of_training', "
        'class_validated = false WHERE project_id = %s AND item_key %% 100 = 0',
        (project,),
    )
    # a frozen test set of one item in a hundred (a project that exports holds one): without it the
    # planner reads the held-out side as one row and its choice of lookup turns on page costs
    conn.execute(
        'UPDATE item_state SET holdout = true WHERE project_id = %s AND item_key %% 100 = 50',
        (project,),
    )
    # enough analysers that the identity index is the right read of the lookup
    conn.execute(
        "INSERT INTO analysers (kind, name, version, config_sha256) SELECT 'detector', "
        "'bulk-' || g, '1', repeat('e', 64) FROM generate_series(1, 5000) g"
    )
    fill_item_summary(conn, project)
    conn.execute('VACUUM ANALYZE item_state')
    conn.execute('ANALYZE analysers')
    return {'project': str(project)}


PG_SEED = Seed(_extras, on=PLAN_WORLD_SEED, defer_foreign_keys=('sum_items',))


@pytest.fixture(scope='module')
def planned(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            project = row[0]
        else:
            project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
        by_size = conn.execute(
            'SELECT detector_analyser_id FROM item_state WHERE project_id = %s '
            'AND detector_analyser_id IS NOT NULL GROUP BY 1 ORDER BY count(*) DESC, 1',
            (project,),
        ).fetchall()
        ids = [r[0] for r in by_size]
        yield Planned(conn, project, ids[:2], ids[-1])


def rows_read(plan: str) -> int:
    return max(int(n) for n in re.findall(r'actual time=\S+ rows=(\d+)', plan))


def test_the_cohort_count_with_a_choice_is_a_limited_read_with_the_condition_as_a_filter(
    planned: Planned,
) -> None:
    cohort = asyncio.run(
        export_cohort(
            as_async_session(Recorder()),
            planned.project,
            None,
            excluded_detector_ids=planned.ids[:1],
        )
    )
    plan = plan_of(planned.conn, cohort.limit(TOTAL_CAP + 1), analyze=True)
    assert plan.startswith('Limit'), plan
    assert '<> ALL' in plan, plan
    assert rows_read(plan) <= 3 * TOTAL_CAP, plan


def test_the_per_class_count_with_a_choice_keeps_the_class_index(planned: Planned) -> None:
    plan = explain(
        planned.conn,
        counts.per_class_sql()
        .replace(':project', '%(project)s')
        .replace(':limit', '%(limit)s')
        .replace(':class_ids', '%(class_ids)s')
        .replace(':excluded_detectors', '%(off)s'),
        {
            'project': planned.project,
            'limit': TOTAL_CAP + 1,
            'class_ids': [0, 1, 2, 3, 4],
            'off': planned.ids[:1],
        },
        analyze=True,
    )
    assert 'ix_item_state_class_updated' in plan, plan
    assert '<> ALL' in plan, plan
    assert rows_read(plan) <= 3 * TOTAL_CAP, plan


def test_the_photos_per_class_count_keeps_the_class_index_and_the_photo_lookup(
    planned: Planned,
) -> None:
    plan = explain(
        planned.conn,
        counts.photos_per_class_sql()
        .replace(':project', '%(project)s')
        .replace(':limit', '%(limit)s')
        .replace(':class_ids', '%(class_ids)s')
        .replace(':excluded_detectors', '%(off)s'),
        {
            'project': planned.project,
            'limit': TOTAL_CAP + 1,
            'class_ids': [0, 1, 2, 3, 4],
            # the rare detector's items are not validated: the validated rows the class index finds stay,
            # and each one's held-out lookup runs (the biggest detector holds all of them)
            'off': [planned.rare],
        },
        analyze=True,
    )
    assert 'ix_item_state_class_updated' in plan, plan
    assert 'ix_item_state_photo_rank' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan
    assert rows_read(plan) <= 3 * TOTAL_CAP, plan


def test_the_unlabeled_count_with_a_choice_keeps_the_photo_index(planned: Planned) -> None:
    """The walk starts at the labelled side (``_UNLABELED_ON_EXPORTABLE``): it reads at most the
    exportable items of the choice and stops sooner when the count reaches the cap. When no photo of
    the labelled side holds an unclassed item of the choice (the scale seed: every unclassed sibling
    is the switched-off detector's), the count is 0 and the whole labelled side is read, by design."""
    sql = (
        counts.unlabeled_on_exportable_sql()
        .replace(':project', '%(project)s')
        .replace(':limit', '%(limit)s')
        .replace(':excluded_detectors', '%(off)s')
    )
    params = {'project': planned.project, 'limit': TOTAL_CAP + 1, 'off': planned.ids[:1]}
    plan = explain(planned.conn, sql, params, analyze=True)
    labelled = planned.conn.execute(
        f'SELECT count(*) FROM item_state v WHERE v.project_id = %(project)s AND '
        f'{exportable_clause("v")} AND '
        f'{detector_in_clause("v", "CAST(%(off)s AS integer[])")}',
        params,
    ).fetchone()[0]
    counted = planned.conn.execute(sql, params).fetchone()[0]
    assert 'ix_item_state_photo_rank' in plan, plan
    assert 'Hash' not in plan, plan
    # the count's own row is read even when the labelled side is empty
    assert rows_read(plan) <= max(labelled, 1), (labelled, plan)
    if counted > TOTAL_CAP:
        assert rows_read(plan) <= 10 * TOTAL_CAP, plan


@pytest.mark.not_at_scale
def test_the_analyser_lookup_reads_the_identity_index(planned: Planned) -> None:
    plan = explain(
        planned.conn,
        str(_DETECTOR_IDS).replace(':names', '%(names)s').replace(':versions', '%(versions)s'),
        {'names': ['primary', 'secondary'], 'versions': ['1', '2']},
    )
    assert 'uq_analysers_identity' in plan, plan


def _page(planned: Planned, f: ItemFilter, scope: FilterScope, *, order: bool = True) -> Any:
    from sqlalchemy import text

    where = item_filter_sql(f, scope)
    tail = ' ORDER BY s.updated_at DESC, s.crop_id DESC' if order else ''
    return text(
        'SELECT s.item_key, s.crop_id FROM item_state s WHERE s.project_id = :project_id '
        f'AND {where.where}{tail} LIMIT :page'
    ).bindparams(project_id=planned.project, page=PAGE, **where.params)


def test_the_detectors_form_reads_the_detector_index(planned: Planned) -> None:
    scope = FilterScope(detector_family=(planned.rare,), project_id=planned.project)
    plan = plan_of(
        planned.conn,
        _page(planned, ItemFilter(detectors=['x@1']), scope, order=False),
        analyze=True,
    )
    assert 'ix_item_state_detector' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan


def test_the_left_out_list_and_its_capped_count_read_the_left_out_index(planned: Planned) -> None:
    f = ItemFilter(excluded_reason=['left_out_of_training'])
    scope = FilterScope(project_id=planned.project)
    listing = plan_of(planned.conn, _page(planned, f, scope), analyze=True)
    assert 'ix_item_state_excluded_reason' in listing, listing
    assert 'Seq Scan on item_state' not in listing, listing
    where = item_filter_sql(f, scope)
    from sqlalchemy import text

    count = text(
        'SELECT count(*) FROM (SELECT 1 FROM item_state s WHERE s.project_id = :project_id '
        f'AND {where.where} LIMIT :cap) t'
    ).bindparams(project_id=planned.project, cap=TOTAL_CAP + 1, **where.params)
    plan = plan_of(planned.conn, count, analyze=True)
    assert 'ix_item_state_excluded_reason' in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan


def test_the_out_of_the_training_set_page_is_bounded_by_its_page_limit(planned: Planned) -> None:
    scope = FilterScope(excluded_detector_ids=tuple(planned.ids[:1]), project_id=planned.project)
    plan = plan_of(
        planned.conn, _page(planned, ItemFilter(in_training_set=False), scope), analyze=True
    )
    assert 'Seq Scan on item_state' not in plan, plan
    assert rows_read(plan) <= 20 * PAGE, plan  # a walk that stops at the page, not a count of all
