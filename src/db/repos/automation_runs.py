"""The statements of rules with actions: where a rule's next run starts, which photos it has acted on, the
photos still to act on, and the runs of a rule.

Every statement runs inside ``project_tx`` (row security) and names the project besides.

* A1, "acted once": the primary key ``(rule_id, action_id, photo_key)`` of ``automation_runs`` is both the insert's
  conflict target and the anti-join of the candidates.
* A2, the cursor: ``automation_cursors`` read and written by its primary key ``rule_id``. It is a pair
  ``(after_xid, after_key)``: the transaction that wrote the last row walked and that row's key.
* A3, the window: the rows after the cursor in ``(xid, key)`` order, only below the horizon
  ``pg_snapshot_xmin(pg_current_snapshot())``, the oldest transaction still running. Photo keys and claim ids
  are taken before their transaction commits and ingest groups run in parallel, so a lower key can commit after
  a higher one: a walk by key would pass it for ever. Every transaction below the horizon has ended, so no row
  can appear behind the cursor (PostgreSQL 18, 9.27.5 "Transaction ID and Snapshot Information Functions",
  https://www.postgresql.org/docs/18/functions-info.html#FUNCTIONS-PG-SNAPSHOT; the pattern of
  :mod:`src.db.repos.events`). The xid is ``added_xid``, set by its default ``pg_current_xact_id()`` (the
  top-level transaction's id, the same for every row it writes). The pipeline triggers read ``photos`` by
  ``ix_photos_added_xid`` with each photo's ledger row of the trigger's kind (its primary key), and the service
  cuts before the first photo whose row is missing or ``pending``; the ``person_confirmed`` trigger reads
  ``face_confirmed`` claims by ``ix_claims_face_confirmed``.
* The candidates of one action of one rule among a window's keys (:func:`candidate_statement`): the filter, the
  rules that keep a photo out of anything the library makes, the trigger's state, the lock of the action (a
  person's earlier decision on the same thing), the frozen holdout and "not acted on yet".
* The runs of a rule, newest first, from the operations the runs wrote (``ix_label_operations_recent``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.queries.totals import scalar_in_budget
from src.domain.automations import LEDGER_KIND_OF_TRIGGER


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

OPERATION_KIND: Final = 'automation_run'

_LIVE = (
    '(SELECT 1 FROM claims {a} WHERE {a}.photo_key = s.photo_key AND {a}.kind = {kind} '
    'AND NOT EXISTS (SELECT 1 FROM claims {w} WHERE {w}.withdraws_claim_id = {a}.claim_id))'
)
"""A live (not withdrawn) claim of a kind on the photo: ``ix_claims_photo`` then ``uq_claims_withdraws``."""


def _live_claim(kind: str, alias: str) -> str:
    return 'EXISTS ' + _LIVE.format(a=alias, w=alias + 'w', kind=f"'{kind}'")  # nosec B608  constant kinds


def trigger_clause(trigger: str) -> str:
    """The test that the photo has reached the trigger's state (over ``photo_state s``)."""
    if trigger == 'ingested':
        return 'TRUE'
    if trigger == 'person_confirmed':
        return _live_claim('face_confirmed', 'tc')
    ledger = LEDGER_KIND_OF_TRIGGER[trigger]
    return (
        'EXISTS (SELECT 1 FROM analysis_ledger tl WHERE tl.photo_key = s.photo_key '
        f"AND tl.kind = '{ledger}' AND tl.state = 'done')"  # nosec B608  constant kinds
    )


def lock_clause(action: str, *, entity_param: str | None) -> str:
    """The test that nothing of a person's already decides what the action would set (over ``photo_state s``): an
    album or keyword the photo is in or was taken out of, a favourite or archive mark that a claim has set."""
    if action in ('add_to_album', 'add_keyword'):
        if entity_param is None:
            return 'TRUE'  # a keyword that does not exist yet has no member and no removal
        return (
            'NOT EXISTS (SELECT 1 FROM membership_state am WHERE '  # nosec B608  bind names and constant fragments
            f"am.entity_key = :{entity_param} AND am.subject_kind = 'photo' AND am.subject_key = s.photo_key) "
            'AND NOT EXISTS (SELECT 1 FROM claims ar WHERE ar.photo_key = s.photo_key '
            f"AND ar.kind = 'member_removed' AND ar.subject_entity_key = :{entity_param} "
            'AND NOT EXISTS (SELECT 1 FROM claims aw WHERE aw.withdraws_claim_id = ar.claim_id))'
        )
    if action == 'set_favourite':
        return f'NOT s.favourite AND NOT {_live_claim("favourite_set", "lf")}'
    if action == 'archive':
        return f'NOT s.archived AND NOT {_live_claim("archived_set", "la")}'
    msg = f'{action!r} is not an action of the closed list'
    raise ValueError(msg)


NOT_HELD_OUT = (
    'NOT EXISTS (SELECT 1 FROM item_state hi WHERE hi.photo_key = s.photo_key AND hi.holdout)'
)
"""A photo with an item in the frozen test holdout is never acted on."""
NOT_TRASHED = 's.trashed_at IS NULL'


def not_acted_clause(rule_param: str, action_param: str) -> str:
    """ "Not acted on yet": the anti-join on the primary key of ``automation_runs`` (A1)."""
    return (
        'NOT EXISTS (SELECT 1 FROM automation_runs ar0 '  # nosec B608  bind names and constant fragments
        f'WHERE ar0.rule_id = CAST(:{rule_param} AS uuid) AND ar0.action_id = :{action_param} '
        'AND ar0.photo_key = s.photo_key)'
    )


def candidate_statement(
    where: Sequence[str], *, trigger: str, action: str, entity_param: str | None
) -> str:
    """The photos among ``:keys`` (ascending, at most ``:lim``) the action would act on: ``where`` (the
    filter, the visibility and the rules that keep a photo out of a created output, built by the one list builder),
    the trigger's state, the lock of the action, the holdout and not acted on yet. Binds ``:keys``, ``:lim``,
    ``:rule`` and ``:action_id`` (and ``entity_param``)."""
    tests = [
        's.photo_key = ANY(CAST(:keys AS bigint[]))',
        *where,
        NOT_TRASHED,
        trigger_clause(trigger),
        lock_clause(action, entity_param=entity_param),
        NOT_HELD_OUT,
        not_acted_clause('rule', 'action_id'),
    ]
    return (  # nosec B608  constant fragments; values are bound
        f'SELECT s.photo_key FROM photo_state s WHERE {" AND ".join(tests)} '  # nosec B608  constant fragments; values are bound
        'ORDER BY s.photo_key LIMIT :lim'
    )


def preview_statement(where: Sequence[str], *, trigger: str, branches: Sequence[str]) -> str:
    """How many photos any of the actions (``branches``: each its lock and its not-acted-on test, ANDed) would
    act on, stopping at ``:cap`` rows. Needs the filter ``where`` to carry the project."""
    tests = [*where, NOT_TRASHED, trigger_clause(trigger), NOT_HELD_OUT]
    tests.append('(' + ' OR '.join(f'({b})' for b in branches) + ')')
    inner = f'SELECT 1 FROM photo_state s WHERE {" AND ".join(tests)} LIMIT :cap'  # nosec B608  constant fragments
    return f'SELECT count(*) FROM ({inner}) t'  # nosec B608  constant fragments


def _statement(sql: str) -> Any:
    return text(sql)


async def preview_count(
    session: AsyncSession, statement: str, params: dict[str, Any], budget_ms: int
) -> Any | None:
    """The count of :func:`preview_statement` read inside ``budget_ms``, or ``None`` when it ran over."""
    return await scalar_in_budget(session, _statement(statement), params, budget_ms)


async def candidates(session: AsyncSession, statement: str, params: dict[str, Any]) -> list[int]:
    found = await session.execute(text(statement), params)
    return [int(k) for k in found.scalars()]


ANY_ENABLED_SQL = text(
    'SELECT 1 FROM config_documents d JOIN config_revisions r '
    'ON r.config_id = d.id AND r.revision = d.current_revision '
    "WHERE d.project_id = :project AND d.kind = 'library_automation' "
    "AND r.body ->> 'enabled' = 'true' LIMIT 1"
)


async def any_enabled(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the library holds an enabled rule (the tick starts the run only then)."""
    return (await session.execute(ANY_ENABLED_SQL, {'project': project})).first() is not None


# --- A3: the window -----------------------------------------------------------------------------

Cursor = tuple[int, int]
"""``(xid, key)``: the transaction that wrote the last row a window walked, and that row's photo key or claim id."""
START: Final[Cursor] = (0, 0)

_HORIZON = 'pg_snapshot_xmin(pg_current_snapshot())'
# ``added_xid::text AS xid`` reads the xid8 as text (no driver type); ORDER BY names the qualified xid8 column.
# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
KEYS_AFTER_SQL = text(
    'SELECT p.added_xid::text AS xid, p.photo_key FROM photos p WHERE p.project_id = :project '  # nosec B608
    'AND (p.added_xid, p.photo_key) > (CAST(:after_xid AS xid8), :after_key) '
    f'AND p.added_xid < {_HORIZON} ORDER BY p.added_xid, p.photo_key LIMIT :n'
)
# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
LEDGER_AFTER_SQL = text(
    'SELECT p.added_xid::text AS xid, p.photo_key, l.state FROM photos p '  # nosec B608
    'LEFT JOIN analysis_ledger l ON l.photo_key = p.photo_key AND l.kind = :kind '
    'WHERE p.project_id = :project AND (p.added_xid, p.photo_key) > (CAST(:after_xid AS xid8), :after_key) '
    f'AND p.added_xid < {_HORIZON} ORDER BY p.added_xid, p.photo_key LIMIT :n'
)
"""The photos after the cursor with the state of their ledger row of one kind (``NULL``: no row yet), by
``ix_photos_added_xid`` and the ledger's primary key ``(photo_key, kind)``."""
# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
CONFIRMED_AFTER_SQL = text(
    'SELECT c.added_xid::text AS xid, c.claim_id, c.photo_key FROM claims c '  # nosec B608
    "WHERE c.project_id = :project AND c.kind = 'face_confirmed' "
    'AND (c.added_xid, c.claim_id) > (CAST(:after_xid AS xid8), :after_key) '
    f'AND c.added_xid < {_HORIZON} AND c.photo_key IS NOT NULL '
    'ORDER BY c.added_xid, c.claim_id LIMIT :n'
)


def _after(project: uuid.UUID, after: Cursor, n: int) -> dict[str, Any]:
    return {'project': project, 'after_xid': str(after[0]), 'after_key': after[1], 'n': n}


async def keys_after(
    session: AsyncSession, project: uuid.UUID, after: Cursor, n: int
) -> list[tuple[int, int]]:
    """Up to ``n`` ``(xid, photo key)`` after ``after`` in that order, below the horizon."""
    found = await session.execute(KEYS_AFTER_SQL, _after(project, after, n))
    return [(int(x), int(k)) for x, k in found.all()]


async def ledger_after(
    session: AsyncSession, project: uuid.UUID, ledger_kind: str, after: Cursor, n: int
) -> list[tuple[int, int, str | None]]:
    """Up to ``n`` ``(xid, photo key, ledger state)`` after ``after`` in that order, below the horizon; the state
    of the photo's ``ledger_kind`` row, ``None`` when it has none."""
    found = await session.execute(
        LEDGER_AFTER_SQL, {**_after(project, after, n), 'kind': ledger_kind}
    )
    return [(int(x), int(k), state) for x, k, state in found.all()]


async def confirmed_after(
    session: AsyncSession, project: uuid.UUID, after: Cursor, n: int
) -> list[tuple[int, int, int]]:
    """Up to ``n`` ``(xid, claim id, photo key)`` of ``face_confirmed`` claims after ``after``, below the
    horizon."""
    found = await session.execute(CONFIRMED_AFTER_SQL, _after(project, after, n))
    return [(int(x), int(c), int(p)) for x, c, p in found.all()]


# --- A1: acted once -----------------------------------------------------------------------------

RECORD_SQL = text(
    'INSERT INTO automation_runs (project_id, rule_id, action_id, action, photo_key, op_id) '
    'SELECT :project, CAST(:rule AS uuid), :action_id, :action, k, CAST(:op AS uuid) '
    'FROM unnest(CAST(:keys AS bigint[])) AS k '
    'ON CONFLICT (rule_id, action_id, photo_key) DO NOTHING RETURNING photo_key'
)


async def record_runs(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    rule: uuid.UUID,
    action_id: str,
    action: str,
    op: uuid.UUID,
    keys: Sequence[int],
) -> list[int]:
    """Record that the action acted on ``keys``; the keys this call recorded (one already recorded is left out)."""
    found = await session.execute(
        RECORD_SQL,
        {
            'project': project,
            'rule': str(rule),
            'action_id': action_id,
            'action': action,
            'op': str(op),
            'keys': sorted(set(keys)),
        },
    )
    return sorted(int(k) for k in found.scalars())


# --- A2: the cursor -----------------------------------------------------------------------------

READ_CURSOR_SQL = text(
    'SELECT rule_revision, after_xid::text AS after_xid, after_key, '
    'after_xid >= pg_snapshot_xmax(pg_current_snapshot()) AS ahead FROM automation_cursors '
    'WHERE rule_id = CAST(:rule AS uuid)'
)
"""``ahead``: the cursor names a transaction this cluster has not assigned yet. xid8 values are data, so a logical
restore (pg_dump and pg_restore into a new cluster) keeps them while the new counter starts lower; pg_upgrade keeps
the counter. ``pg_snapshot_xmax`` is the first id not yet assigned (PostgreSQL 18, 9.27.5), so no cursor this
cluster wrote can reach it; reading it assigns no id, unlike ``pg_current_xact_id()``."""
# upsert kept as written: updated_at moves on every write, which the unchanged-row guard would skip
WRITE_CURSOR_SQL = text(
    'INSERT INTO automation_cursors (rule_id, project_id, rule_revision, after_xid, after_key) '
    'VALUES (CAST(:rule AS uuid), :project, :revision, CAST(:after_xid AS xid8), :after_key) '
    'ON CONFLICT (rule_id) DO UPDATE SET rule_revision = EXCLUDED.rule_revision, '
    'after_xid = EXCLUDED.after_xid, after_key = EXCLUDED.after_key, updated_at = now()'
)


async def read_cursor(session: AsyncSession, rule: uuid.UUID, revision: int) -> Cursor:
    """Where the rule's next run starts: its cursor, or :data:`START` when it has none, was saved again since, or
    is ahead of this cluster's transactions (a restore into a new cluster, where every new photo would sort below
    it). Reading from the start is safe: "not acted on yet" keeps it from acting twice."""
    found = (await session.execute(READ_CURSOR_SQL, {'rule': str(rule)})).one_or_none()
    if found is None or found.rule_revision != revision or found.ahead:
        return START
    return int(found.after_xid), int(found.after_key)


async def write_cursor(
    session: AsyncSession, project: uuid.UUID, rule: uuid.UUID, revision: int, after: Cursor
) -> None:
    await session.execute(
        WRITE_CURSOR_SQL,
        {
            'rule': str(rule),
            'project': project,
            'revision': revision,
            'after_xid': str(after[0]),
            'after_key': after[1],
        },
    )


# --- the runs of a rule --------------------------------------------------------------------------


@dataclass(frozen=True)
class RunRow:
    op_id: uuid.UUID
    params: Any
    created_at: dt.datetime
    undone_at: dt.datetime | None


_RUNS_WHERE = "project_id = :project AND kind = 'automation_run' AND params ->> 'rule_id' = :rule"  # nosec B608
RUNS_SQL = text(
    'SELECT id, params, created_at, undone_at FROM label_operations '  # nosec B608  constant fragments
    f'WHERE {_RUNS_WHERE} ORDER BY created_at DESC, id DESC LIMIT :n'
)
# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
RUNS_AFTER_SQL = text(
    'SELECT id, params, created_at, undone_at FROM label_operations '  # nosec B608  constant fragments
    f'WHERE {_RUNS_WHERE} AND (created_at, id) < (CAST(:at AS timestamptz), CAST(:op AS uuid)) '
    'ORDER BY created_at DESC, id DESC LIMIT :n'
)
RUNS_COUNT_SQL = text(
    f'SELECT count(*) FROM label_operations WHERE {_RUNS_WHERE}'  # nosec B608  constant fragments
)


async def list_runs(
    session: AsyncSession,
    project: uuid.UUID,
    rule: uuid.UUID,
    *,
    after: tuple[dt.datetime, uuid.UUID] | None,
    limit: int,
) -> list[RunRow]:
    """Up to ``limit`` runs of ``rule``, newest first, after the run ``after`` (keyset, no ``OFFSET``)."""
    base = {'project': project, 'rule': str(rule), 'n': limit}
    if after is None:
        found = await session.execute(RUNS_SQL, base)
    else:
        found = await session.execute(RUNS_AFTER_SQL, {**base, 'at': after[0], 'op': str(after[1])})
    return [RunRow(*r) for r in found.all()]


async def count_runs(session: AsyncSession, project: uuid.UUID, rule: uuid.UUID) -> int:
    """The runs of ``rule`` still kept (the library's operation caps bound it)."""
    found = await session.execute(RUNS_COUNT_SQL, {'project': project, 'rule': str(rule)})
    return int(found.scalar_one())
