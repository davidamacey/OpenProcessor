"""Rows ``crash`` and ``xid``: the swap killed at each journal step, and a rule that meets the restored photos (lane EK11)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_api import refuse
from scripts.bench._eval_run_ch9 import score
from scripts.bench.backup_eval_rows import context as cx, wire
from scripts.bench.backup_eval_rows.bars import SWAP_STEP_COUNT, bars_for
from scripts.bench.backup_eval_rows.rows_restore import KEPT_PREFIX, maintenance_level
from scripts.bench.backup_eval_rows.stack import StackError, poll


if TYPE_CHECKING:
    from collections.abc import Sequence

    from scripts.bench.backup_eval_rows.context import Ctx

WATCH_SECONDS = 0.2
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

    Two databases of the live name never; none only between the two renames, which is when a journal read on either
    side of the query says step 4 is done and both the kept and the restore database exist.
    """
    live = sum(n == wire.DB_NAME for n in names)
    if live > 1:
        return f'{live} databases are named {wire.DB_NAME}'
    if live == 1:
        return None
    between = wire.RENAME_DONE_STEP in steps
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


def observe(
    out: dict[str, int],
    names: list[str],
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> None:
    """Count one poll: the database names against the journal, and maintenance off while a journal is open."""
    if names:
        out['polls'] += 1
        steps = [journal_step(before), journal_step(after)]
        out['violations'] += judge_databases(names, steps) is not None
    if journal_step(after) is not None:
        state = (after or {}).get(wire.MAINTENANCE_STATE) or {}
        out['off_open'] += state.get(wire.LEVEL) == wire.LEVEL_OFF


def crash_once(ctx: Ctx, step: int, tid: str, point: dict[str, Any]) -> dict[str, int]:
    """Start a restore, kill the worker when the journal reaches ``step``, start it again, watch until it closes."""
    ctx.api.post(
        wire.RESTORE,
        {'target_id': tid, 'run_id': point[wire.RUN_ID], 'confirm': point[wire.CONFIRM_PHRASE]},
    )
    out = {'polls': 0, 'violations': 0, 'off_open': 0, 'killed_at_step': 0, 'finished': 0}
    killed = False
    seen = False  # the restore has written its maintenance file: only then is its absence the end
    clock = ctx.stack.clock
    deadline = clock.monotonic() + ctx.options.restore_seconds
    while clock.monotonic() < deadline:
        before = ctx.stack.read_maintenance_file()
        names = observed_names(ctx)
        after = ctx.stack.read_maintenance_file()
        observe(out, names, before, after)
        reached = journal_step(after)
        if after is None:
            if seen:
                out['finished'] = int(killed)  # a restore that ended before the step cannot test it
                break
            # no file yet: the job has not started, and a restore started now would be refused (409)
        else:
            seen = True
            if not killed and reached is not None and reached >= step:
                ctx.stack.kill_worker()
                killed = True
                out['killed_at_step'] = int(reached == step)
        clock.sleep(WATCH_SECONDS)
    return out


def row_crash(ctx: Ctx) -> list[dict[str, Any]]:
    """The worker killed (``docker kill`` by container id) once at each of the eleven journal steps."""
    if not ctx.selected:
        refuse('the crash row needs --target')
    bars = bars_for('crash')
    tid = cx.target_id(ctx, ctx.selected[0])
    point = cx.newest_point(ctx, tid)
    totals = dict.fromkeys(('polls', 'violations', 'off_open', 'killed_at_step', 'finished'), 0)
    for step in wire.SWAP_STEPS:
        drop_kept(ctx)
        for key, value in crash_once(ctx, step, tid, point).items():
            totals[key] += value
        if not databases_ok_after(ctx):
            totals['violations'] += 1
        settle_quietly(ctx)
    n = SWAP_STEP_COUNT
    return [
        score(bars, 'crash_database_state_violations', totals['violations'], max(totals['polls'], n)),
        score(bars, 'crash_steps_killed_at_their_step', totals['killed_at_step'], n),
        score(bars, 'crash_steps_finished', totals['finished'], n),
        score(bars, 'crash_maintenance_off_with_open_journal', totals['off_open'], n),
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
