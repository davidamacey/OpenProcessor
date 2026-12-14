"""Plans of the statements of the assist loop's record (pending the wave run: needs PostgreSQL 18).

``src/db/repos/assist_loop_record.py`` keeps one run's nodes, selections, proposals and budget ledger. Every
case runs one of its functions against a recording blocking session (the fence check and the scope are statements
of their own, so a case names the table of the statement it plans), then explains it as the application role. The
world is 3,000 runs of a project and of a neighbour, each with 50 nodes, 100 selections, 100 proposals and 20 ledger
rows (150,000 nodes, 300,000 selections and proposals, 60,000 ledger rows), analysed, the planner on its defaults:
a run's rows are read through the key that leads with the run.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse
from _research_seed import make_project
from _site_plan import assert_plan, plan_of_call
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import assist_loop_record as repo


pytestmark = pytest.mark.db

RUNS = 3_000
RUN = uuid.UUID(int=77)
JOB = uuid.UUID(int=78)
TABLES = (
    'assist_loop_runs', 'assist_loop_iterations', 'assist_loop_nodes', 'assist_loop_selections',
    'assist_loop_proposals', 'assist_loop_budgets', 'assist_loop_budget_ledger', 'job_attempts',
)  # fmt: skip
PROJECT = uuid.UUID(int=79)


def _world(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO assist_loop_runs (id, project_id, job_id, request, strategy, seed, pinned, created_by) '
        "SELECT gen_random_uuid(), %s, gen_random_uuid(), '{}', 'cluster_sampled', g, '{}', 'test' "
        'FROM generate_series(1, %s) g',
        (project, RUNS),
    )
    conn.execute(
        "INSERT INTO assist_loop_iterations (run_id, ordinal, status) SELECT id, o, 'open' "
        'FROM assist_loop_runs r CROSS JOIN generate_series(1, 3) o WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO assist_loop_nodes (run_id, path, iteration, parent_path, level, member_count, '
        "eligible_count, membership_digest, snapshot_storage_key, step, label_op_id) SELECT r.id, 'r' || n, 1, "
        "NULL, 0, 1, 1, 'd', 'k', 'open', CASE WHEN n %% 5 = 0 THEN gen_random_uuid() END "
        'FROM assist_loop_runs r CROSS JOIN generate_series(1, 50) n WHERE r.project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO assist_loop_selections (run_id, item_id, purpose, node_path, iteration, draw_rank) '
        "SELECT r.id, 'i' || n, 'node_draw', 'r1', 1, n FROM assist_loop_runs r "
        'CROSS JOIN generate_series(1, 100) n WHERE r.project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO assist_loop_proposals (run_id, item_id, role, proposer_kind, proposer_ref, request_id, '
        "outcome) SELECT r.id, 'i' || n, 'primary', 'vlm', 'x', gen_random_uuid(), 'unreadable' "
        'FROM assist_loop_runs r CROSS JOIN generate_series(1, 100) n WHERE r.project_id = %s',
        (project,),
    )
    conn.execute(
        "INSERT INTO job_attempts (job_id, attempt, fencing_token, owner) SELECT job_id, a, a, 'w' "
        'FROM assist_loop_runs r CROSS JOIN generate_series(1, 3) a WHERE r.project_id = %s',
        (project,),
    )
    conn.execute(
        "INSERT INTO assist_loop_budgets (run_id, pool, unit, limit_value) SELECT id, 'vlm', 'crops', 100 "
        'FROM assist_loop_runs WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO assist_loop_budget_ledger (run_id, request_id, pool, unit, entry, amount, fencing_token) '
        "SELECT r.id, gen_random_uuid(), 'vlm', 'crops', 'settle', 1, 1 FROM assist_loop_runs r "
        'CROSS JOIN generate_series(1, 20) n WHERE r.project_id = %s',
        (project,),
    )


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = make_project(conn, f'al-{uuid.uuid4().hex[:6]}')
    other = make_project(conn, f'alo-{uuid.uuid4().hex[:6]}')
    conn.execute('SET session_replication_role = replica')
    for owner in (project, other):
        _world(conn, owner)
    conn.execute('RESET session_replication_role')
    analyse(conn, *TABLES)
    ((run, job),) = conn.execute(
        'SELECT id, job_id FROM assist_loop_runs WHERE project_id = %s ORDER BY id LIMIT 1',
        (project,),
    ).fetchall()
    return {'project': str(project), 'run': str(run), 'job': str(job)}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), uuid.UUID(handle['run']), uuid.UUID(handle['job'])


def _node(path: str) -> repo.NewNode:
    return repo.NewNode(path, None, 0, 1, 1, 'd', 'k')


def _selection() -> repo.SelectionRow:
    return repo.SelectionRow('i1', 'node_draw', 'r1', 1, 1)


def _proposal() -> repo.ProposalRow:
    return repo.ProposalRow('i1', 'primary', uuid.uuid4(), 'unreadable', None, None)


# (case, call(session, run, job), the table of the statement planned, indexes (a|b: either) it reads)
CASES = (
    ('create run', lambda s, r, j: repo.create_run(s, project_id=PROJECT, job_id=j, request={}, pinned={}, seed=1, created_by='t', limits={('vlm', 'crops'): 5}), 'INSERT INTO assist_loop_runs', ()),
    ('run by id', lambda s, r, j: repo.run_by_id(s, r), 'assist_loop_runs', ('pk_assist_loop_runs|assist_loop_runs_pkey',)),
    ('run by job', lambda s, r, j: repo.run_by_job(s, j), 'assist_loop_runs', ('assist_loop_runs_job_id_key|uq_assist_loop_runs_job_id',)),
    ('runs of a project', lambda s, r, j: repo.list_runs(s, uuid.uuid4(), limit=20), 'assist_loop_runs', ('ix_assist_loop_runs_project',)),
    ('pin', lambda s, r, j: repo.set_pinned(s, r, job_id=j, token=1, pinned={}), 'UPDATE assist_loop_runs', ('pk_assist_loop_runs|assist_loop_runs_pkey',)),
    ('stop reason', lambda s, r, j: repo.set_stop_reason(s, r, job_id=j, token=1, reason='done'), 'UPDATE assist_loop_runs', ('pk_assist_loop_runs|assist_loop_runs_pkey',)),
    ('iteration counts', lambda s, r, j: repo.iteration_counts(s, r), 'assist_loop_iterations', ('pk_assist_loop_iterations|assist_loop_iterations_pkey',)),
    ('set iteration counts', lambda s, r, j: repo.set_iteration_counts(s, r, job_id=j, token=1, counts={}), 'UPDATE assist_loop_iterations', ('pk_assist_loop_iterations|assist_loop_iterations_pkey',)),
    ('insert nodes', lambda s, r, j: repo.insert_nodes(s, r, job_id=j, token=1, iteration=1, nodes=[_node('r99')]), 'INSERT INTO assist_loop_nodes', ()),
    ('update node', lambda s, r, j: repo.update_node(s, r, 'r1', job_id=j, token=1, step='asked'), 'UPDATE assist_loop_nodes', ('pk_assist_loop_nodes|assist_loop_nodes_pkey',)),
    ('nodes', lambda s, r, j: repo.nodes(s, r), 'FROM assist_loop_nodes', ('pk_assist_loop_nodes|assist_loop_nodes_pkey|ix_assist_loop_nodes_decision',)),
    ('insert selections', lambda s, r, j: repo.insert_selections(s, r, job_id=j, token=1, rows=[_selection()]), 'INSERT INTO assist_loop_selections', ()),
    ('selections', lambda s, r, j: repo.selections(s, r), 'FROM assist_loop_selections', ('pk_assist_loop_selections|assist_loop_selections_pkey',)),
    ('insert proposals', lambda s, r, j: repo.insert_proposals(s, r, job_id=j, token=1, rows=[_proposal()]), 'INSERT INTO assist_loop_proposals', ()),
    ('delete failed proposals', lambda s, r, j: repo.delete_failed_proposals(s, r, job_id=j, token=1, ids=['i1']), 'DELETE FROM assist_loop_proposals', ('pk_assist_loop_proposals|assist_loop_proposals_pkey',)),
    ('proposals', lambda s, r, j: repo.proposals(s, r, role='primary'), 'FROM assist_loop_proposals', ('pk_assist_loop_proposals|assist_loop_proposals_pkey|ix_assist_loop_proposals_request',)),
    ('prompt history', lambda s, r, j: repo.prompt_history(s, r, calls=5), 'assist_loop_budget_ledger', ('ix_assist_loop_ledger_request',)),
    ('node operations', lambda s, r, j: repo.node_ops(s, r), 'FROM assist_loop_nodes', ('pk_assist_loop_nodes|assist_loop_nodes_pkey|ix_assist_loop_nodes_decision',)),
    ('slices of a job', lambda s, r, j: repo.slices(s, j), 'job_attempts', ('pk_job_attempts|job_attempts_pkey',)),
)  # fmt: skip


@pytest.mark.parametrize(
    ('call', 'find', 'uses'), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_a_loop_record_statement_reads_the_rows_of_its_run_by_key(
    planner, call, find, uses
) -> None:
    conn, project, run, job = planner
    plan = plan_of_call(
        conn,
        lambda s: call(s, run, job),
        project=project,
        sync=True,
        row=(1,),
        find=find,
        tolerate=True,
    )
    table = find.rsplit(' ', 1)[-1]
    assert_plan(plan, uses, never_scanned=(table,))
