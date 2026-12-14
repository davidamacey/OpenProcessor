"""Plan of the training runs list (pending the wave run: needs PostgreSQL 18).

``GET /train/runs`` reads a project's runs newest first from just after the last run served
(``list_page_statement``: keyset on the job's ``(created_at, id)``, never OFFSET). Run as the application role
under row-level security (``_app_plan``), against a project of 500 runs (a project keeps tens to hundreds) and 40,000 other jobs of its own
and a neighbour's: the plan must reach ``jobs`` by its primary key (a run's job is one row), hold no sequential
scan of ``jobs``, no OFFSET and no JIT section, and read no more rows than the page.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos.training_runs import list_page_statement


pytestmark = pytest.mark.db

RUNS = 500
OTHER_JOBS = 40_000
LIMIT = 51


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'runs-{uuid.uuid4().hex[:8]}')
        neighbour = make_project(conn, f'runs-nb-{uuid.uuid4().hex[:8]}')
        conn.execute(
            'WITH j AS (INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, '
            "created_at, finished_at) SELECT %(p)s, 'train', 'jobs', 'completed', interval '1 hour', 'test', "
            "now() - g * interval '1 minute', now() FROM generate_series(1, %(n)s) g RETURNING id) "
            'INSERT INTO training_runs (project_id, job_id, spec, class_names, family, base_model, '
            "artifact_prefix) SELECT %(p)s, id, '{}', '{car}', 'yolo26', 'yolo26n', 'runs/' || id FROM j",
            {'p': project, 'n': RUNS},
        )
        for owner in (project, neighbour):
            conn.execute(
                'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, created_at, '
                "finished_at) SELECT %(p)s, 'library_places', 'jobs', 'completed', interval '1 hour', 'test', "
                "now() - g * interval '1 second', now() FROM generate_series(1, %(n)s) g",
                {'p': owner, 'n': OTHER_JOBS // 2},
            )
        conn.execute('ANALYZE jobs')
        conn.execute('ANALYZE training_runs')
        yield conn, project


def _plan(conn: Any, project: Any, after: Any) -> list[dict[str, Any]]:
    compiled = list_page_statement(after, LIMIT).compile(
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


@pytest.mark.parametrize('after', [None, 'cursor'])
def test_a_page_of_runs_reaches_the_jobs_by_key_without_offset(seeded, after) -> None:
    import datetime as dt

    conn, project = seeded
    keyset = [dt.datetime.now(dt.UTC) - dt.timedelta(minutes=250), uuid.UUID(int=1)]
    plan = _plan(conn, project, keyset if after else None)
    nodes = list(_nodes(plan[0]['Plan']))
    jobs = [n for n in nodes if n.get('Relation Name') == 'jobs']
    assert jobs, plan
    assert all(n['Node Type'] != 'Seq Scan' for n in jobs), plan
    assert 'JIT' not in plan[0], plan
    assert 'OFFSET' not in json.dumps(plan).upper(), plan
    assert not any(n['Node Type'] == 'Limit' and n.get('Plan Rows', 0) > LIMIT for n in nodes), plan


# --- the worker-side reads and writes of a run (``training_runs`` functions, a sync session) ----------------

_ENGINE = pytest.mark.usefixtures('bound_async_engine')


def _job_of_a_run(conn: Any, project: Any) -> uuid.UUID:
    return conn.execute(
        'SELECT job_id FROM training_runs WHERE project_id = %s LIMIT 1', (project,)
    ).fetchone()[0]


@_ENGINE
def test_the_runs_of_the_project_reach_their_jobs_by_key(seeded) -> None:
    from _site_plan import no_seq_scan, run_real_sync

    from src.db.repos import training_runs

    conn, project = seeded
    found, plans = run_real_sync(conn, project, training_runs.refs)
    assert len(found) == RUNS
    no_seq_scan(plans[0], 'jobs')
    total, plans = run_real_sync(conn, project, training_runs.count)
    assert total == RUNS
    assert 'training_runs' in plans[0], plans[0]
    dirs, plans = run_real_sync(conn, project, training_runs.export_dirs)
    assert dirs == set()
    trained, plans = run_real_sync(conn, project, training_runs.job_ids_with_trained_models)
    assert trained == set()
    assert 'ix_models_training_run_id' in plans[0] or 'models' in plans[0], plans[0]
    no_seq_scan(plans[0], 'jobs')


@_ENGINE
def test_a_run_is_written_and_stamped_by_its_job_key(seeded) -> None:
    from _site_plan import no_seq_scan, reads_by_index, run_real_sync

    from src.db.repos import training_runs

    conn, project = seeded
    job = _job_of_a_run(conn, project)
    _, plans = run_real_sync(
        conn, project, lambda s: training_runs.set_manifest(s, job, {'k': 1}, 'mlflow-1')
    )
    reads_by_index(plans[0], 'training_runs')
    _, plans = run_real_sync(
        conn, project, lambda s: training_runs.set_gpu_uuids(s, job, ['GPU-1'])
    )
    reads_by_index(plans[0], 'training_runs')
    stamped, plans = run_real_sync(
        conn, project, lambda s: training_runs.stamp_promotion(s, job, {'model': 'm'})
    )
    assert stamped is True
    reads_by_index(plans[0], 'training_runs')
    no_seq_scan(plans[0], 'jobs')


@_ENGINE
def test_a_campaign_skip_reads_the_runs_of_the_project_and_cancels_by_key(seeded) -> None:
    from _site_plan import no_seq_scan, run_real_sync

    from src.db.repos import training_runs

    conn, project = seeded
    job = _job_of_a_run(conn, project)
    skipped, plans = run_real_sync(
        conn, project, lambda s: training_runs.skip_queued(s, 'no-such-campaign', job, 'x', 'y')
    )
    assert skipped == 0
    no_seq_scan(plans[0], 'jobs')


@_ENGINE
def test_a_model_is_linked_to_its_run_by_the_job_key(seeded) -> None:
    from _site_plan import run_real_sync

    from src.db.repos import training_runs

    conn, project = seeded
    job = _job_of_a_run(conn, project)
    linked, plans = run_real_sync(
        conn, project, lambda s: training_runs.link_model(s, uuid.uuid4(), job)
    )
    assert linked is False
    assert 'training_runs' in plans[0], plans[0]


@_ENGINE
def test_deleting_runs_deletes_by_their_job_keys(seeded) -> None:
    from _site_plan import no_seq_scan, run_real_sync

    from src.db.repos import training_runs

    conn, project = seeded
    jobs = [
        r[0]
        for r in conn.execute(
            'SELECT job_id FROM training_runs WHERE project_id = %s ORDER BY job_id LIMIT 3',
            (project,),
        )
    ]
    removed, plans = run_real_sync(conn, project, lambda s: training_runs.delete_runs(s, jobs))
    assert removed == 3
    assert len(plans) == 2
    for plan in plans:
        no_seq_scan(plan, 'jobs', 'training_runs')
