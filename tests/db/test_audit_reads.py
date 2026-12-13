"""The accuracy audit over a real record (lane S2b): the draw's candidate scan, the pending count
and the report read the ``audit_sampled`` claims and the folded state, not a search index.

The items are those of ``test_label_writes``: four photos with one detected ``car`` item each, folded.
The plan tests read the two statements of ``src/db/repos/audit_reads.py``. Run by the wave."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import seed_plan_world
from _storage_seed import analyser
from fixtures.seed_cache import Seed, seed_handle
from test_label_writes import CARS, TRUCKS, Seeded, _label

from src.db.repos import audit_reads
from src.db.session import async_session_factory, project_tx
from src.services.curation import audit


pytest_plugins = ['_records_world', 'test_label_writes']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _start(**kw: Any) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        async with async_session_factory()() as session:
            return await audit.start_audit(session, **kw)

    return asyncio.run(run())


def _report(**kw: Any) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        async with async_session_factory()() as session:
            return await audit.load_report(session, **kw)

    return asyncio.run(run())


def _machine_label(seeded: Seeded, names: dict[int, str]) -> None:
    """Give the items a machine class the fold reads: a matched VLM opinion, then the item folded."""
    from src.services.record.apply import apply
    from src.services.record.context import fold_context

    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        vlm = analyser(conn, kind='vlm', name='vlm')
        for n, name in names.items():
            conn.execute(
                'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
                "class_name, confidence) VALUES (%s, %s, 'vlm', %s, 'matched', %s, 0.9)",
                (seeded.items[n], seeded.project, vlm, name),
            )

    async def fold() -> None:
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            await apply(
                session,
                seeded.project,
                item_keys=[seeded.items[n] for n in names],
                context=await fold_context(session, seeded.project),
            )

    asyncio.run(fold())


def test_the_draw_marks_eligible_crops_and_the_report_counts_the_verdicts(seeded: Seeded) -> None:
    _machine_label(seeded, {0: 'car', 1: 'truck', 2: 'car', 3: 'car'})
    drawn = _start(min_per_class=1, sample_size=10)
    assert drawn['sampled'] == 4
    assert _report()['pending'] == 4

    _label(CARS, seeded.crops[:1])  # detector right, label (car) right: agree
    _label(CARS, seeded.crops[1:2])  # detector right, machine label (truck) wrong
    _label(TRUCKS, seeded.crops[2:3])  # detector wrong, machine label (car) wrong

    report = _report(min_per_class=1)
    assert report['audited'] == 3
    assert report['pending'] == 1
    assert report['outcomes'] == {'agree': 1, 'detector_wrong': 0, 'vlm_wrong': 1, 'both_wrong': 1}
    assert report['confusion'] == {'car': {'car': 2, 'truck': 1}}

    assert _start(min_per_class=1, sample_size=10)['sampled'] == 0, 'a drawn crop is not redrawn'


def test_a_crop_a_person_decided_or_the_holdout_froze_is_not_a_candidate(seeded: Seeded) -> None:
    _machine_label(seeded, {0: 'car', 1: 'car', 2: 'car', 3: 'car'})
    _label(CARS, seeded.crops[:1])
    seeded.set_holdout(1)
    assert _start(min_per_class=1, sample_size=10)['sampled'] == 2


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    """100,000 objects beside another project's, nearly all human labelled, a fiftieth drawn for the
    audit and judged (a claim each)."""
    project = seed_plan_world(conn)
    conn.execute(
        'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 5)', (project,)
    )
    conn.execute(
        'INSERT INTO project_classes (project_id, class_id, name, name_key) '
        "SELECT %s, g, 'c' || g, 'c' || g FROM generate_series(0, 4) g",
        (project,),
    )
    # an audited corpus: a person decided almost every object (the audit draws from the ones
    # only a machine labelled, a two-hundredth of them), and a fiftieth was drawn and judged
    # (the other project is an audited corpus too: the planner reads one table's statistics)
    conn.execute('UPDATE item_state SET class_validated = item_key % 200 <> 1')
    conn.execute(
        "UPDATE item_state SET detector_class_name = 'car', "
        'audit_sample = item_key %% 50 = 0, '
        "audit_outcome = CASE WHEN item_key %% 50 = 0 THEN 'agree' END WHERE project_id = %s",
        (project,),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        "subject_crop_id, subject_bbox, subject_frame, payload) SELECT project_id, 'human', "
        "'test', 'audit_sampled', 'item', photo_key, crop_id, '{0,0,1,1}', 1, "
        "jsonb_build_object('label_name', 'car', 'label_source', 'vlm') "
        'FROM item_state WHERE project_id = %s AND audit_sample',
        (project,),
    )
    conn.execute('VACUUM ANALYZE item_state')
    conn.execute('ANALYZE claims')
    return {'project': str(project)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state', 'sum_items', 'claims'))


@pytest.fixture(scope='module')
def audit_world(pg: Any) -> Any:
    """``(connection, project)`` of the seeded world."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project'])


def test_the_two_reads_are_one_statement_each_and_use_the_project_scoped_indexes(
    audit_world: Any,
) -> None:
    conn, project = audit_world
    plans = {}
    for name, statement in (
        ('candidates', audit_reads.CANDIDATES_SQL),
        ('verdicts', audit_reads.VERDICTS_SQL),
    ):
        sql = str(statement).replace(':project', f"'{project}'")
        sql = sql.replace(':import_source', "'external_label'").replace(':limit', '500')
        plans[name] = '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql))
        assert 'Seq Scan on item_state' not in plans[name], plans[name]
        assert 'Seq Scan on claims' not in plans[name], plans[name]
    # the candidates are the project's undecided machine-labelled rows: the review partial index or
    # the class index (its class_id and class_validated prefix) reads them, whichever costs less
    assert any(
        index in plans['candidates']
        for index in ('ix_item_state_review_confidence', 'ix_item_state_class_updated')
    ), plans['candidates']
    assert 'ix_item_state_audit_report' in plans['verdicts'], plans['verdicts']
