"""Rows ``crash`` and ``xid``: the swap killed at each journal step, and a rule that meets the restored photos (lane EK11)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_api import refuse
from scripts.bench._eval_run_ch9 import score
from scripts.bench.backup_eval_rows import context as cx, crash_coverage, wire
from scripts.bench.backup_eval_rows.bars import SWAP_STEP_COUNT, bars_for
from scripts.bench.backup_eval_rows.rows_restore import KEPT_PREFIX, maintenance_level
from scripts.bench.backup_eval_rows.stack import StackError, poll


if TYPE_CHECKING:
    from collections.abc import Sequence

    from scripts.bench.backup_eval_rows.context import Ctx

WATCH_SECONDS = 0.05
RESTORE_PREFIX = f'{wire.DB_NAME}_restore_'
RULE_POLL_SECONDS = 15.0
XID_KEYWORD = 'ek11-restored'
RULE_FILTER = {
    'match': 'all',
    'rules': [{'field': 'taken_at', 'op': 'between', 'value': ['1900-01-01', '2100-01-01']}],
}


def journal_step(state_file: dict[str, Any] | None) -> int | None:
    """The journal's step in a maintenance file, or ``None`` when there is no file or no journal."""
    journal = (state_file or {}).get(wire.JOURNAL)
    return None if not journal else int(journal[wire.JOURNAL_STEP])


def judge_databases(names: Sequence[str], steps: Sequence[int | None]) -> str | None:
    """What is wrong with the databases named ``openprocessor*``, or ``None``.

    Two databases of the live name never; none only between the two renames. That window is inside the journal
    reads on either side of the query when one read is at or before step 4 and the other at or after it: the kept
    and the restore database both exist and the live name does not. A poll slower than a step can see step 3, then
    step 5, with the whole pair between its reads, so the window is a range of steps, not one step.
    """
    live = sum(n == wire.DB_NAME for n in names)
    if live > 1:
        return f'{live} databases are named {wire.DB_NAME}'
    if live == 1:
        return None
    known = [s for s in steps if s is not None]
    between = bool(known) and min(known) <= wire.RENAME_DONE_STEP <= max(known)
    both = any(n.startswith(KEPT_PREFIX) for n in names) and any(
        n.startswith(RESTORE_PREFIX) for n in names
    )
    return (
        None if between and both else f'no database is named {wire.DB_NAME} outside the two renames'
    )


DATABASES_SQL = "SELECT datname FROM pg_database WHERE datname LIKE 'openprocessor%'"


def databases(ctx: Ctx) -> list[str]:
    return [r[0] for r in ctx.stack.psql(DATABASES_SQL, database='postgres')]


def drop_kept(ctx: Ctx) -> None:
    if cx.overview(ctx).get(wire.KEPT_DATABASE):
        status = cx.finish_job(
            ctx, ctx.api.post(wire.RESTORE_DISCARD, {}), ctx.options.restore_seconds
        )
        if status != cx.DONE:
            raise StackError(f'the discard before a crash step ended {status}')


def observed_names(ctx: Ctx) -> list[str]:
    try:
        return databases(ctx)
    except StackError:
        return []  # the server is busy renaming: no observation this time


@dataclass
class StepDetail:
    """What one step's watch saw, for the report: where the kill landed and what the databases were called."""

    step: int
    killed_at: int | None = None
    """The journal step of the poll that triggered the kill; ``None`` when the restore ended first."""
    kill_seconds: float | None = None
    finished: bool = False
    names_seen: set[str] = field(default_factory=set)

    @property
    def resumed(self) -> bool:
        """The worker was killed and the restore still ran to the end of its journal."""
        return self.killed_at is not None and self.finished

    def as_dict(self) -> dict[str, Any]:
        return {
            'step': self.step,
            'killed_at': self.killed_at,
            'kill_seconds': self.kill_seconds,
            'resumed': self.resumed,
            'finished': self.finished,
            'names_seen': sorted(self.names_seen),
        }

    def not_exact(self) -> str | None:
        """Why this step was not killed at its own step, or ``None`` when it was."""
        if self.killed_at is None:
            return f'{self.step} (not killed: the restore ended first)'
        return (
            None
            if self.killed_at == self.step
            else f'{self.step} (killed at step {self.killed_at})'
        )


@dataclass
class StepResult:
    detail: StepDetail
    polls: int = 0
    violations: int = 0
    off_open: int = 0
    finished: int = 0


def observe_names(
    result: StepResult,
    names: list[str],
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> None:
    """Judge one read of the database names against the journal reads on either side of it."""
    result.polls += 1
    result.detail.names_seen.update(names)
    steps = [journal_step(before), journal_step(after)]
    result.violations += judge_databases(names, steps) is not None


def crash_once(ctx: Ctx, step: int, tid: str, point: dict[str, Any]) -> StepResult:
    """Start a restore, kill the worker when the journal reaches ``step``, start it again, watch until it closes.

    One journal read per poll, taken first so the kill follows it at once; the names are read after it and judged
    against that read and the next poll's, so no read is made for the judgement alone.
    """
    ctx.api.post(
        wire.RESTORE,
        {'target_id': tid, 'run_id': point[wire.RUN_ID], 'confirm': point[wire.CONFIRM_PHRASE]},
    )
    result = StepResult(StepDetail(step))
    killed = False
    seen = False  # the restore has written its maintenance file: only then is its absence the end
    pending: tuple[list[str], dict[str, Any] | None] | None = None
    clock = ctx.stack.clock
    started = clock.monotonic()
    deadline = started + ctx.options.restore_seconds
    while clock.monotonic() < deadline:
        current = ctx.stack.read_maintenance_file()
        if pending:
            observe_names(result, *pending, current)
        reached = journal_step(current)
        if reached is not None:
            state = (current or {}).get(wire.MAINTENANCE_STATE) or {}
            result.off_open += state.get(wire.LEVEL) == wire.LEVEL_OFF
        if current is None:
            if seen:
                result.finished = int(killed)  # a restore that ended before the step cannot test it
                result.detail.finished = killed
                break
            # no file yet: the job has not started, and a restore started now would be refused (409)
        else:
            seen = True
            if not killed and reached is not None and reached >= step:
                ctx.stack.kill_worker()
                killed = True
                result.detail.killed_at = reached
                result.detail.kill_seconds = round(clock.monotonic() - started, 2)
        names = observed_names(ctx)
        pending = (names, current) if names else None
        clock.sleep(WATCH_SECONDS)
    return result


def row_crash(ctx: Ctx) -> list[dict[str, Any]]:
    """The worker killed (``docker kill`` by container id) once at each of the eleven journal steps.

    Polls are coarse, so a kill aimed at a step may land at a later one. The two step bars are judged on the distinct
    journal steps some kill landed at, whichever attempt landed there: a landed step is finished only when every kill
    that landed there finished. The steps no kill landed at are named in ``not_reached`` with the product test that covers
    them (``crash_coverage``), and fewer than ``MIN_STEPS_REACHED`` landed is "too few". ``listed`` keeps the aimed-versus-
    landed notes.
    """
    if not ctx.selected:
        refuse('the crash row needs --target')
    bars = bars_for('crash')
    tid = cx.target_id(ctx, ctx.selected[0])
    point = cx.newest_point(ctx, tid)
    results: list[StepResult] = []
    violations_after = 0
    with ctx.stack.pinned(wire.WORKER_SERVICE, wire.DB_SERVICE):
        for step in wire.SWAP_STEPS:
            drop_kept(ctx)
            results.append(crash_once(ctx, step, tid, point))
            violations_after += not databases_ok_after(ctx)
            settle_quietly(ctx)
    n = SWAP_STEP_COUNT
    polls = sum(r.polls for r in results)
    late = [reason for r in results if (reason := r.detail.not_exact())]
    landed: dict[int, list[int]] = {}
    for r in results:
        if r.detail.killed_at is not None:
            landed.setdefault(r.detail.killed_at, []).append(r.finished)
    missed = crash_coverage.not_reached([s for s in wire.SWAP_STEPS if s not in landed])
    return [
        score(bars, 'crash_database_state_violations', sum(r.violations for r in results) + violations_after, max(polls, n)),
        score(bars, 'crash_steps_killed_at_their_step', len(landed), len(landed), listed=late, not_reached=missed, steps=[r.detail.as_dict() for r in results]),
        score(bars, 'crash_steps_finished', sum(all(f) for f in landed.values()), len(landed), not_reached=missed),
        score(bars, 'crash_maintenance_off_with_open_journal', sum(r.off_open for r in results), n),
    ]  # fmt: skip


def databases_ok_after(ctx: Ctx) -> bool:
    """After the journal closed: exactly one database of the live name."""
    return databases(ctx).count(wire.DB_NAME) == 1


def settle_quietly(ctx: Ctx) -> None:
    """Wait for maintenance off after a step's restore (a rolled-back restore leaves no kept database)."""
    poll(
        ctx.stack.clock,
        lambda: True if maintenance_level(ctx) == wire.LEVEL_OFF else None,
        ctx.options.restore_seconds,
        'maintenance to end after a crash step',
        2.0,
    )


def row_xid(ctx: Ctx) -> list[dict[str, Any]]:
    """A rule triggered by ``ingested`` acts on the restored photos within one tick of the rules' beat."""
    bars = bars_for('xid')
    rule_id = str(uuid.uuid4())
    keyword = f'{XID_KEYWORD}-{ctx.run_stamp}'  # a library that an earlier run tagged previews 0 photos for a repeat
    body = {
        'title': 'ek11 restored photos',
        'enabled': True,
        'trigger': {'kind': 'ingested'},
        'filter': RULE_FILTER,
        'actions': [{'kind': 'add_keyword', 'keyword': keyword}],
    }
    preview = ctx.papi.post(cx.path(wire.AUTOMATION_PREVIEW, rule_id=rule_id), body)
    if not preview['n_photos']:
        refuse(
            f'the xid row needs photos the rule filter matches and that do not carry keyword {keyword!r}: '
            'the preview is 0 photos'
        )
    ctx.papi.put(cx.path(wire.AUTOMATION, rule_id=rule_id), body)
    try:

        def acted() -> bool | None:
            runs = ctx.papi.get(cx.path(wire.AUTOMATION_RUNS, rule_id=rule_id))['runs']
            return True if any(r['n_photos'] > 0 for r in runs) else None

        try:
            poll(
                ctx.stack.clock,
                acted,
                ctx.options.xid_tick_seconds,
                'the rule to act',
                RULE_POLL_SECONDS,
            )
            hit = 1
        except StackError:
            hit = 0
    finally:
        ctx.papi.put(cx.path(wire.AUTOMATION, rule_id=rule_id), {**body, 'enabled': False})
    return [score(bars, 'xid_rule_acted_within_tick', hit, 1, keyword=keyword)]
