"""The assist loop's record: runs, iterations, nodes, selections and proposals.

Every write is fenced by the job that owns the run (:func:`~src.db.repos.assist_loop.assert_fenced`);
a read needs no fence. A node's ``step`` only moves forward (open, admitted, gated, propagating,
done) and its decision is written together with ``done``. Functions take the caller's sync
session inside its project transaction and never commit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY, UUID as PG_UUID

from src.db.repos.assist_loop import assert_fenced, seed_budgets
from src.db.repos.selection_reads import CLASS_LOCKED
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.orm import Session


NODE_COLUMNS = frozenset(
    {
        'step',
        'decision',
        'class_name',
        'answered',
        'agree',
        'bound',
        'distribution',
        'admitted_crops',
        'admitted_requests',
        'label_op_id',
        'items_propagated',
        'skipped',
    }
)
_JSON_COLUMNS = frozenset({'distribution', 'skipped'})


@dataclass(frozen=True)
class RunRow:
    id: uuid.UUID
    project_id: uuid.UUID
    job_id: uuid.UUID
    request: dict[str, Any]
    strategy: str
    seed: int
    pinned: dict[str, Any]
    stop_reason: str | None
    created_at: dt.datetime
    created_by: str


@dataclass(frozen=True)
class NodeRow:
    path: str
    iteration: int
    parent_path: str | None
    level: int
    member_count: int
    eligible_count: int
    membership_digest: str
    snapshot_storage_key: str
    step: str
    decision: str | None
    class_name: str | None
    answered: int | None
    agree: int | None
    bound: float | None
    distribution: dict[str, Any] | None
    admitted_crops: int | None
    admitted_requests: int | None
    label_op_id: uuid.UUID | None
    items_propagated: int
    skipped: dict[str, Any]


@dataclass(frozen=True)
class NewNode:
    path: str
    parent_path: str | None
    level: int
    member_count: int
    eligible_count: int
    membership_digest: str
    snapshot_storage_key: str


@dataclass(frozen=True)
class SelectionRow:
    item_id: str
    purpose: str
    node_path: str | None
    iteration: int
    draw_rank: int


@dataclass(frozen=True)
class MachineLabel:
    """One label the loop wrote or proposed, as the review queues read it."""

    item_id: str
    machine_class: str
    source: str
    """``propagated`` (a node's class written onto the item) or ``direct`` (the VLM's own answer
    about a sampled item)."""
    node_size: int
    agreement: float
    class_size: int = 0
    """The largest propagated node of the label's class (classes are served biggest first)."""
    sort_key: str = ''
    """The seeded hash that orders the random share (verify) or the sample (blind audit)."""


@dataclass(frozen=True)
class PriorityAfter:
    """The key of the last priority row served: the keyset the next page resumes after."""

    class_size_neg: int
    machine_class: str
    node_size_neg: int
    agreement: float
    item_id: str


@dataclass(frozen=True)
class RandomAfter:
    sort_key: str
    item_id: str


@dataclass(frozen=True)
class ProposalRow:
    item_id: str
    role: str
    request_id: uuid.UUID
    outcome: str
    class_name: str | None
    new_class_name: str | None
    proposer_ref: str = ''
    item_write: str | None = None


_RUN_BY_ID = text(
    'SELECT id, project_id, job_id, request, strategy, seed, pinned, stop_reason, created_at, created_by FROM assist_loop_runs WHERE id = :id'
)
_RUN_BY_JOB = text(
    'SELECT id, project_id, job_id, request, strategy, seed, pinned, stop_reason, created_at, created_by FROM assist_loop_runs WHERE job_id = :id'
)
_RUN_LIST = text(
    'SELECT id, project_id, job_id, request, strategy, seed, pinned, stop_reason, created_at, created_by FROM assist_loop_runs WHERE project_id = :project '
    'ORDER BY created_at DESC, id DESC LIMIT :limit'
)
_NODE_SELECT = (
    'SELECT path, iteration, parent_path, level, member_count, eligible_count, '
    'membership_digest, snapshot_storage_key, step, decision, class_name, answered, agree, '
    'bound, distribution, admitted_crops, admitted_requests, label_op_id, items_propagated, '
    'skipped FROM assist_loop_nodes WHERE run_id = :run ORDER BY level, path'
)


def create_run(
    session: Session,
    *,
    project_id: uuid.UUID,
    job_id: uuid.UUID,
    request: Mapping[str, Any],
    pinned: Mapping[str, Any],
    seed: int,
    created_by: str,
    limits: Mapping[tuple[str, str], int | None],
) -> uuid.UUID:
    """The run of a freshly queued job: its budgets and its first iteration, in the caller's
    transaction (``start_job``'s ``with_rows``)."""
    run_id: uuid.UUID = session.execute(
        text(
            'INSERT INTO assist_loop_runs (project_id, job_id, request, strategy, seed, pinned, '
            'created_by) VALUES (:project, :job, CAST(:request AS jsonb), :strategy, :seed, '
            'CAST(:pinned AS jsonb), :by) RETURNING id'
        ),
        {
            'project': project_id,
            'job': job_id,
            'request': json.dumps(request),
            'strategy': 'cluster_sampled',
            'seed': seed,
            'pinned': json.dumps(pinned),
            'by': created_by,
        },
    ).scalar_one()
    seed_budgets(session, run_id, limits)
    session.execute(
        text(
            "INSERT INTO assist_loop_iterations (run_id, ordinal, status) VALUES (:run, 1, 'open')"
        ),
        {'run': run_id},
    )
    return run_id


def _run(row: Any) -> RunRow:
    return RunRow(*row)


def run_by_id(session: Session, run_id: uuid.UUID) -> RunRow | None:
    row = session.execute(_RUN_BY_ID, {'id': run_id}).first()
    return None if row is None else _run(row)


def run_by_job(session: Session, job_id: uuid.UUID) -> RunRow | None:
    row = session.execute(_RUN_BY_JOB, {'id': job_id}).first()
    return None if row is None else _run(row)


def list_runs(session: Session, project_id: uuid.UUID, *, limit: int) -> list[RunRow]:
    rows = session.execute(
        _RUN_LIST,
        {'project': project_id, 'limit': limit},
    ).all()
    return [_run(row) for row in rows]


def set_pinned(
    session: Session, run_id: uuid.UUID, *, job_id: uuid.UUID, token: int, pinned: Mapping[str, Any]
) -> None:
    assert_fenced(session, job_id, token)
    session.execute(
        text('UPDATE assist_loop_runs SET pinned = CAST(:pinned AS jsonb) WHERE id = :run'),
        {'run': run_id, 'pinned': json.dumps(pinned)},
    )


def set_stop_reason(
    session: Session, run_id: uuid.UUID, *, job_id: uuid.UUID, token: int, reason: str
) -> None:
    assert_fenced(session, job_id, token)
    session.execute(
        text('UPDATE assist_loop_runs SET stop_reason = :reason WHERE id = :run'),
        {'run': run_id, 'reason': reason},
    )


def iteration_counts(session: Session, run_id: uuid.UUID) -> dict[str, Any]:
    row = session.execute(
        text(
            'SELECT counts FROM assist_loop_iterations WHERE run_id = :run '
            'ORDER BY ordinal DESC LIMIT 1'
        ),
        {'run': run_id},
    ).scalar_one_or_none()
    return dict(row or {})


def set_iteration_counts(
    session: Session,
    run_id: uuid.UUID,
    *,
    job_id: uuid.UUID,
    token: int,
    counts: Mapping[str, Any],
    close: bool = False,
) -> None:
    assert_fenced(session, job_id, token)
    session.execute(
        text(
            'UPDATE assist_loop_iterations SET counts = CAST(:counts AS jsonb), '
            "status = CASE WHEN :close THEN 'closed' ELSE status END, "
            'closed_at = CASE WHEN :close THEN now() ELSE closed_at END '
            'WHERE run_id = :run AND ordinal = (SELECT max(ordinal) FROM assist_loop_iterations '
            'WHERE run_id = :run)'
        ),
        {'run': run_id, 'counts': json.dumps(counts), 'close': close},
    )


def insert_nodes(
    session: Session,
    run_id: uuid.UUID,
    *,
    job_id: uuid.UUID,
    token: int,
    iteration: int,
    nodes: Sequence[NewNode],
) -> None:
    """New nodes at step ``open``; an existing path is left alone (a replayed insert)."""
    assert_fenced(session, job_id, token)
    for node in nodes:
        session.execute(
            text(
                'INSERT INTO assist_loop_nodes (run_id, path, iteration, parent_path, level, '
                'member_count, eligible_count, membership_digest, snapshot_storage_key, step) '
                'VALUES (:run, :path, :iteration, :parent, :level, :members, :eligible, :digest, '
                ":key, 'open') ON CONFLICT DO NOTHING"
            ),
            {
                'run': run_id,
                'path': node.path,
                'iteration': iteration,
                'parent': node.parent_path,
                'level': node.level,
                'members': node.member_count,
                'eligible': node.eligible_count,
                'digest': node.membership_digest,
                'key': node.snapshot_storage_key,
            },
        )


def update_node(
    session: Session,
    run_id: uuid.UUID,
    path: str,
    *,
    job_id: uuid.UUID,
    token: int,
    **columns: Any,
) -> None:
    """Set columns of one node (only :data:`NODE_COLUMNS`)."""
    unknown = set(columns) - NODE_COLUMNS
    if unknown:
        raise ValueError(f'not node columns: {sorted(unknown)}')
    assert_fenced(session, job_id, token)
    sets = ', '.join(
        f'{col} = CAST(:{col} AS jsonb)' if col in _JSON_COLUMNS else f'{col} = :{col}'
        for col in columns
    )
    values = {
        col: json.dumps(val) if col in _JSON_COLUMNS and val is not None else val
        for col, val in columns.items()
    }
    session.execute(
        text(
            f'UPDATE assist_loop_nodes SET {sets}, updated_at = now() '  # nosec B608 - columns are the NODE_COLUMNS whitelist
            'WHERE run_id = :run AND path = :path'
        ),
        {'run': run_id, 'path': path, **values},
    )


def split_node(
    session: Session,
    run_id: uuid.UUID,
    path: str,
    *,
    job_id: uuid.UUID,
    token: int,
    iteration: int,
    decision_columns: Mapping[str, Any],
    children: Sequence[NewNode],
) -> None:
    """The children and the parent's ``split`` decision in one savepoint: a crash leaves the
    node undecided or fully split, never half."""
    with session.begin_nested():
        insert_nodes(
            session, run_id, job_id=job_id, token=token, iteration=iteration, nodes=children
        )
        update_node(
            session,
            run_id,
            path,
            job_id=job_id,
            token=token,
            step='done',
            decision='split',
            **decision_columns,
        )


def nodes(session: Session, run_id: uuid.UUID) -> list[NodeRow]:
    return [NodeRow(*row) for row in session.execute(text(_NODE_SELECT), {'run': run_id}).all()]


def insert_selections(
    session: Session,
    run_id: uuid.UUID,
    *,
    job_id: uuid.UUID,
    token: int,
    rows: Sequence[SelectionRow],
) -> None:
    """What the loop is about to ask; written before the request is sent, so a crash leaves the
    ids on record and a resume asks only what has no answer."""
    assert_fenced(session, job_id, token)
    for row in rows:
        session.execute(
            text(
                'INSERT INTO assist_loop_selections (run_id, item_id, purpose, node_path, '
                'iteration, draw_rank) VALUES (:run, :item, :purpose, :node, :iteration, :rank) '
                'ON CONFLICT DO NOTHING'
            ),
            {
                'run': run_id,
                'item': row.item_id,
                'purpose': row.purpose,
                'node': row.node_path,
                'iteration': row.iteration,
                'rank': row.draw_rank,
            },
        )


def selections(session: Session, run_id: uuid.UUID) -> list[SelectionRow]:
    rows = session.execute(
        text(
            'SELECT item_id, purpose, node_path, iteration, draw_rank '
            'FROM assist_loop_selections WHERE run_id = :run ORDER BY node_path, draw_rank'
        ),
        {'run': run_id},
    ).all()
    return [SelectionRow(*row) for row in rows]


def insert_proposals(
    session: Session,
    run_id: uuid.UUID,
    *,
    job_id: uuid.UUID,
    token: int,
    rows: Sequence[ProposalRow],
) -> None:
    """The labeler's answers; an item already answered by this role keeps its first answer."""
    assert_fenced(session, job_id, token)
    for row in rows:
        session.execute(
            text(
                'INSERT INTO assist_loop_proposals (run_id, item_id, role, proposer_kind, '
                'proposer_ref, request_id, outcome, class_name, new_class_name, item_write) '
                "VALUES (:run, :item, :role, 'vlm', :ref, :request, :outcome, :class_name, "
                ':new_class, :write) ON CONFLICT DO NOTHING'
            ),
            {
                'run': run_id,
                'item': row.item_id,
                'role': row.role,
                'ref': row.proposer_ref,
                'request': row.request_id,
                'outcome': row.outcome,
                'class_name': row.class_name,
                'new_class': row.new_class_name,
                'write': row.item_write,
            },
        )


def delete_failed_proposals(
    session: Session, run_id: uuid.UUID, *, job_id: uuid.UUID, token: int, ids: Sequence[str]
) -> None:
    """Forget ``failed`` answers so the items can be asked again (a VLM outage, not a verdict)."""
    assert_fenced(session, job_id, token)
    session.execute(
        text(
            "DELETE FROM assist_loop_proposals WHERE run_id = :run AND outcome = 'failed' "
            "AND role = 'primary' AND item_id = ANY(:ids)"
        ),
        {'run': run_id, 'ids': list(ids)},
    )


def proposals(session: Session, run_id: uuid.UUID, *, role: str | None = None) -> list[ProposalRow]:
    rows = session.execute(
        text(
            'SELECT item_id, role, request_id, outcome, class_name, new_class_name, proposer_ref, '
            'item_write FROM assist_loop_proposals WHERE run_id = :run '
            'AND (CAST(:role AS text) IS NULL OR role = :role) ORDER BY item_id'
        ),
        {'run': run_id, 'role': role},
    ).all()
    return [ProposalRow(*row) for row in rows]


# ---------------------------------------------------------------- machine labels for review
#
# The labels a run wrote or proposed: the items carrying an ``assist_propagated`` opinion of one of
# its nodes' operations (read through ``ix_class_opinions_op``), and the sampled items the VLM
# answered with a class. The two sets are disjoint (a propagation skips every item the node has an
# answer for). Item ids are the wire form (32 hex digits) so they compare with the review rows.

_MACHINE = (
    'machine AS ('
    "SELECT replace(i.crop_id::text, '-', '') AS item_id, i.item_key, n.class_name AS machine_class, "
    "'propagated' AS source, n.items_propagated AS node_size, "
    'CASE WHEN n.answered > 0 THEN n.agree::float8 / n.answered ELSE 1.0::float8 END AS agreement '
    'FROM assist_loop_nodes n '
    "JOIN class_opinions o ON o.op_id = n.label_op_id AND o.source = 'assist_propagated' "
    'JOIN items i ON i.item_key = o.item_key '
    'WHERE n.run_id = :run AND n.label_op_id IS NOT NULL AND n.class_name IS NOT NULL{ids} '
    'UNION ALL '
    "SELECT p.item_id, i.item_key, p.class_name, 'direct', 0, 1.0::float8 "
    'FROM assist_loop_proposals p '
    'JOIN items i ON i.project_id = :project AND i.crop_id = CAST(p.item_id AS uuid) '
    "WHERE p.run_id = :run AND p.role = 'primary' AND p.outcome = 'answered' "
    'AND p.class_name IS NOT NULL{ids})'
)
_NOT_REVIEWED = (
    'NOT EXISTS (SELECT 1 FROM assist_loop_reviews r WHERE r.run_id = :run AND r.queue = :{queue} '
    'AND r.item_id = m.item_id)'
)
# Verify queue: the labels no person has decided there and that are still the machine's (not a
# person's, a validated import's or the holdout's class, not excluded). ``bucket`` is the item's
# seeded 16-bit hash: under the cut it is in the random share. ``class_size`` ranks the classes by
# their largest propagated node, so groups of one class are served biggest first.
_VERIFY_PENDING = (
    'sized AS (SELECT machine_class, max(node_size) AS class_size FROM machine GROUP BY machine_class), '  # nosec B608 - fixed fragments
    'pending AS ('
    'SELECT m.item_id, m.machine_class, m.source, m.node_size, m.agreement, z.class_size, '
    'get_byte(h.d, 0) * 256 + get_byte(h.d, 1) AS bucket '
    'FROM machine m '
    'JOIN sized z ON z.machine_class = m.machine_class '
    'JOIN item_state s ON s.item_key = m.item_key AND s.project_id = :project '
    "CROSS JOIN LATERAL (SELECT decode(substr(md5(:flag_salt || m.item_id), 1, 4), 'hex') AS d) h "
    f'WHERE NOT s.excluded AND NOT {CLASS_LOCKED} AND '
    + _NOT_REVIEWED.format(queue='verify_queue')
    + ' AND NOT (m.item_id IN (SELECT item_id FROM blind_sample) AND '
    + _NOT_REVIEWED.format(queue='blind_queue')
    + '))'
)
# Blind audit: the first ``:sample`` labels by the seeded hash, whatever their state now (so the
# sample does not move when a label is decided or locked), less the decided and the no-longer-machine.
# A label already decided in the verify queue is out of the sample, and an undecided sample label is
# out of the verify queue (``blind_sample`` is the one CTE both read), so the audit stays unseen.
_BLIND_SAMPLE = (
    'blind_sample AS (SELECT item_id, item_key, md5(:blind_salt || item_id) AS hk FROM machine '  # nosec B608 - fixed fragments
    'ORDER BY hk, item_id LIMIT :sample)'
)
_BLIND_PENDING = (
    'blind_pending AS ('  # nosec B608 - fixed fragments
    'SELECT m.item_id, m.hk FROM blind_sample m '
    'JOIN item_state s ON s.item_key = m.item_key AND s.project_id = :project '
    f'WHERE NOT s.excluded AND NOT {CLASS_LOCKED} AND '
    + _NOT_REVIEWED.format(queue='blind_queue')
    + ' AND '
    + _NOT_REVIEWED.format(queue='verify_queue')
    + ')'
)


def _machine(*, only_ids: bool = False) -> str:
    return _MACHINE.format(ids=' AND i.crop_id = ANY(:ids)' if only_ids else '')


def _common(run_id: uuid.UUID, project_id: uuid.UUID) -> dict[str, Any]:
    return {
        'run': run_id,
        'project': project_id,
        'sel_import': LABEL_IMPORT_CLASS_SOURCE,
        'verify_queue': 'verify',
        'blind_queue': 'blind_audit',
    }


def machine_count(session: Session, run_id: uuid.UUID, project_id: uuid.UUID) -> int:
    """Labels the run wrote or proposed (what the blind-audit sample is one percent of)."""
    sql = f'WITH {_machine()} SELECT count(*) FROM machine'  # nosec B608 - fixed fragments
    return int(session.execute(text(sql), {'run': run_id, 'project': project_id}).scalar_one())


def machine_facts(
    session: Session, run_id: uuid.UUID, project_id: uuid.UUID, crop_ids: Sequence[uuid.UUID]
) -> dict[str, tuple[str, str]]:
    """``{item id: (source, machine class)}`` of the ids that are labels of this run."""
    sql = f'WITH {_machine(only_ids=True)} SELECT item_id, source, machine_class FROM machine'  # nosec B608
    stmt = text(sql).bindparams(bindparam('ids', type_=ARRAY(PG_UUID(as_uuid=True))))
    rows = session.execute(
        stmt, {'run': run_id, 'project': project_id, 'ids': list(crop_ids)}
    ).all()
    return {r.item_id: (r.source, r.machine_class) for r in rows}


def _after(columns: tuple[str, ...], bounds: tuple[str, ...]) -> str:
    """The keyset condition "the row sorts after ``bounds``" over ascending ``columns``, written as nested
    comparisons (``a > :a OR (a = :a AND b > :b)``) because a row comparison keeps the planner from an index
    under row-level security (docs/performance/rls_and_query_plans.md)."""
    column, bound = columns[0], bounds[0]
    if len(columns) == 1:
        return f'{column} > {bound}'
    return f'({column} > {bound} OR ({column} = {bound} AND {_after(columns[1:], bounds[1:])}))'


_VERIFY_PAGE = (
    f'WITH {{machine}}, {_BLIND_SAMPLE}, {_VERIFY_PENDING} '  # nosec B608 - fixed fragments
    "(SELECT 'priority' AS stream, item_id, machine_class, source, node_size, agreement, "
    "class_size, '' AS hk FROM pending WHERE bucket >= :cut AND (NOT CAST(:p_on AS boolean) OR "
    + _after(
        ('-class_size', 'machine_class', '-node_size', 'agreement', 'item_id'),
        (
            'CAST(:p_class_size AS integer)',
            'CAST(:p_class AS text)',
            'CAST(:p_size AS integer)',
            'CAST(:p_agree AS float8)',
            'CAST(:p_item AS text)',
        ),
    )
    + ') '
    'ORDER BY -class_size, machine_class, -node_size, agreement, item_id LIMIT :n) '
    'UNION ALL '
    "(SELECT 'random', item_id, machine_class, source, node_size, agreement, class_size, "
    'md5(:order_salt || item_id) AS hk FROM pending WHERE bucket < :cut AND '
    '(NOT CAST(:r_on AS boolean) OR '
    + _after(
        ('md5(:order_salt || item_id)', 'item_id'),
        ('CAST(:r_hash AS text)', 'CAST(:r_item AS text)'),
    )
    + ') ORDER BY hk, item_id LIMIT :n_random)'
)


def verify_rows(
    session: Session,
    run_id: uuid.UUID,
    project_id: uuid.UUID,
    *,
    flag_salt: str,
    order_salt: str,
    blind_salt: str,
    sample: int,
    cut: int,
    limit: int,
    random_limit: int,
    after_priority: PriorityAfter | None,
    after_random: RandomAfter | None,
) -> tuple[list[MachineLabel], list[MachineLabel]]:
    """One page of the verify queue in one statement: up to ``limit`` priority rows (class groups,
    largest node first, least agreeing first) and ``random_limit`` rows of the seeded random share,
    each after its own keyset. Only labels still the machine's and undecided in this queue."""
    stmt = text(_VERIFY_PAGE.format(machine=_machine()))
    p, r = after_priority, after_random
    rows = session.execute(
        stmt,
        {
            **_common(run_id, project_id),
            'flag_salt': flag_salt,
            'order_salt': order_salt,
            'blind_salt': blind_salt,
            'sample': sample,
            'cut': cut,
            'n': limit,
            'n_random': random_limit,
            'p_on': p is not None,
            'p_class_size': p.class_size_neg if p else 0,
            'p_class': p.machine_class if p else '',
            'p_size': p.node_size_neg if p else 0,
            'p_agree': p.agreement if p else 0.0,
            'p_item': p.item_id if p else '',
            'r_on': r is not None,
            'r_hash': r.sort_key if r else '',
            'r_item': r.item_id if r else '',
        },
    ).all()
    out: dict[str, list[MachineLabel]] = {'priority': [], 'random': []}
    for row in rows:
        out[row.stream].append(
            MachineLabel(
                row.item_id,
                row.machine_class,
                row.source,
                row.node_size,
                row.agreement,
                row.class_size,
                row.hk,
            )
        )
    return out['priority'], out['random']


_BLIND_PAGE = (
    f'WITH {{machine}}, {_BLIND_SAMPLE}, {_BLIND_PENDING} '  # nosec B608 - fixed fragments
    'SELECT item_id, hk FROM blind_pending WHERE NOT CAST(:on AS boolean) OR '
    + _after(('hk', 'item_id'), ('CAST(:after_hash AS text)', 'CAST(:after_item AS text)'))
    + ' ORDER BY hk, item_id LIMIT :n'
)


def blind_rows(
    session: Session,
    run_id: uuid.UUID,
    project_id: uuid.UUID,
    *,
    salt: str,
    sample: int,
    limit: int,
    after: RandomAfter | None,
) -> list[RandomAfter]:
    """One page of the blind-audit sample: the undecided ids of the first ``sample`` labels by the
    seeded hash, in hash order. No class is read: the queue never shows one."""
    rows = session.execute(
        text(_BLIND_PAGE.format(machine=_machine())),
        {
            **_common(run_id, project_id),
            'blind_salt': salt,
            'sample': sample,
            'n': limit,
            'on': after is not None,
            'after_hash': after.sort_key if after else '',
            'after_item': after.item_id if after else '',
        },
    ).all()
    return [RandomAfter(r.hk, r.item_id) for r in rows]


_SIZES = (
    f'WITH {{machine}}, {_BLIND_SAMPLE}, {_VERIFY_PENDING}, {_BLIND_PENDING} '  # nosec B608 - fixed fragments
    'SELECT (SELECT count(*) FROM pending) AS verify, '
    '(SELECT count(*) FROM blind_pending) AS blind_audit'
)


def pending_sizes(
    session: Session,
    run_id: uuid.UUID,
    project_id: uuid.UUID,
    *,
    flag_salt: str,
    blind_salt: str,
    sample: int,
) -> tuple[int, int]:
    """``(verify, blind audit)`` labels still waiting for a decision."""
    row = session.execute(
        text(_SIZES.format(machine=_machine())),
        {
            **_common(run_id, project_id),
            'flag_salt': flag_salt,
            'blind_salt': blind_salt,
            'sample': sample,
        },
    ).one()
    return int(row.verify), int(row.blind_audit)


def prompt_history(session: Session, run_id: uuid.UUID, *, calls: int) -> list[float]:
    """Prompt tokens per image of the last ``calls`` settled calls, oldest first, read from the
    ledger: a settled call has a ``settle`` row for crops and one for prompt tokens."""
    rows = session.execute(
        text(
            'SELECT p.amount::float8 / NULLIF(c.amount, 0) FROM assist_loop_budget_ledger p '
            'JOIN assist_loop_budget_ledger c ON c.run_id = p.run_id AND c.request_id = p.request_id '
            "AND c.pool = p.pool AND c.unit = 'crops' AND c.entry = 'settle' "
            "WHERE p.run_id = :run AND p.unit = 'prompt_tokens' AND p.entry = 'settle' "
            'AND c.amount > 0 ORDER BY p.id DESC LIMIT :calls'
        ),
        {'run': run_id, 'calls': calls},
    ).all()
    return [float(r[0]) for r in reversed(rows) if r[0] is not None]


def node_ops(session: Session, run_id: uuid.UUID) -> dict[str, str]:
    """``{node path: label operation id}`` of the nodes whose propagation was recorded."""
    found = session.execute(
        text(
            'SELECT path, label_op_id FROM assist_loop_nodes '
            'WHERE run_id = :run AND label_op_id IS NOT NULL'
        ),
        {'run': run_id},
    ).all()
    return {path: str(op) for path, op in found}


def slices(session: Session, job_id: uuid.UUID) -> int:
    """Deliveries of the loop's job so far (attempts, yields included)."""
    return int(
        session.execute(
            text('SELECT count(*) FROM job_attempts WHERE job_id = :job'), {'job': job_id}
        ).scalar_one()
    )
