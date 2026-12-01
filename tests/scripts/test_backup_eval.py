"""Chapter 11 evaluation kit (lane EK11): the bars, the project guard, the report and the rows against fakes.

Every expected value is written out by hand here, never taken from the code under test. Nothing here needs docker,
a database, a GPU or a network: the stack is a scripted command runner and the API a recorded-route stand-in.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import _eval_wire_ch9 as wire_ch9, backup_eval as kit
from scripts.bench._eval_api import EXIT_PRECONDITION, exit_code
from scripts.bench._eval_run_ch9 import UnregisteredBarError, score
from scripts.bench.backup_eval_rows import (
    bars,
    context as cx,
    probe,
    rows_crash,
    rows_repo,
    rows_restore,
    snapshot,
    stack as stk,
    wire,
)
from tests.scripts._completeness_fakes import FakeApi


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path


class FakeClock:
    """Time that only moves when something sleeps, so a bounded wait ends at once."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class FakeRunner:
    """A command runner: ``answer(argv)`` returns a ``Result`` (or ``None`` for an empty success); every call is kept."""

    def __init__(self, answer: Callable[[Sequence[str]], stk.Result | None] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.answer = answer or (lambda argv: None)

    def __call__(self, argv: Sequence[str], timeout: float) -> stk.Result:
        self.calls.append(list(argv))
        assert timeout > 0
        return self.answer(argv) or stk.Result(0)


def make_stack(
    tmp_path: Path, runner: FakeRunner | None = None, project: str = 'op-test'
) -> stk.Stack:
    return stk.Stack(project, tmp_path, tmp_path, runner or FakeRunner(), FakeClock())


def make_ctx(
    stack: stk.Stack, tmp_path: Path, api: Any = None, papi: Any = None, **options: Any
) -> cx.Ctx:
    return cx.Ctx(
        stack=stack, api=api or FakeApi(), papi=papi or FakeApi(), base_url='http://front', op_project='gate',
        work=tmp_path, targets={'local': stk.TargetSpec('/backup/local/repository', '/run/pw')}, bad_targets={},
        selected=['local'], options=cx.Options(**options),
    )  # fmt: skip


# --- the frame: bars, guard, bounded waits, the report -------------------------------------------------------------


def test_every_row_has_bars_and_a_ran_bar() -> None:
    assert set(bars.ROW_BARS) == set(bars.ROWS) == {
        'roundtrip', 'rollback', 'undo', 'crash', 'xid', 'corruption', 'targets', 'bracket', 'bucket', 'apple',
    }  # fmt: skip
    for row, registered in bars.ROW_BARS.items():
        names = [b.name for b in registered]
        assert len(names) == len(set(names))
        assert f'{row}_ran' in names


def test_the_numbers_of_the_chapter_file_section_5() -> None:
    wanted = {
        'roundtrip_table_count_differences': (0.0, 'upper', 10),
        'roundtrip_original_hash_differences': (0.0, 'upper', 1),
        'rollback_read_only_writes_accepted': (0.0, 'upper', 10),
        'rollback_photos_still_trashed': (0.0, 'upper', 20),
        'crash_steps_killed_at_their_step': (1.0, 'lower', 11),
        'crash_steps_finished': (1.0, 'lower', 11),
        'apple_capture_times_match': (0.99, 'lower', 300),
        'apple_second_run_writes': (0.0, 'upper', 300),
    }
    registered = {b.name: b for row in bars.ROW_BARS.values() for b in row}
    for name, (point, side, minimum) in wanted.items():
        bar = registered[name]
        assert (bar.point, bar.side, bar.min_photos) == (point, side, minimum), name


def test_an_unregistered_bar_or_row_is_refused() -> None:
    with pytest.raises(UnregisteredBarError):
        bars.bars_for('nothing')
    with pytest.raises(UnregisteredBarError):
        score(bars.bars_for('roundtrip'), 'no_such_bar', 0, 1)


def test_a_planted_difference_fails_and_equal_inputs_pass() -> None:
    row = bars.bars_for('roundtrip')
    name = 'roundtrip_table_count_differences'
    assert score(row, name, 0, 60)['verdict'] == 'pass'
    assert score(row, name, 1, 60)['verdict'] == 'fail'
    assert (
        score(row, name, 0, 3)['verdict'] == 'too_few'
    )  # a run that looked at 3 tables proves nothing


def test_the_apple_bar_is_a_rate_of_at_least_0_99() -> None:
    row = bars.bars_for('apple')
    assert score(row, 'apple_albums_match', 299, 300)['verdict'] == 'pass'
    assert score(row, 'apple_albums_match', 290, 300)['verdict'] == 'fail'
    assert score(row, 'apple_second_run_writes', 1, 300)['verdict'] == 'fail'


@pytest.mark.parametrize('name', ['openprocessor', 'OpenProcessor', 'Bad Name', 'x'])
def test_the_live_project_name_and_odd_names_are_refused(name: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        make_stack(tmp_path, project=name)
    assert exc.value.code == EXIT_PRECONDITION


def test_a_running_project_the_kit_did_not_start_is_refused_unless_claimed(tmp_path: Path) -> None:
    running = FakeRunner(
        lambda argv: stk.Result(0, 'abc123\n') if argv[:2] == ['docker', 'ps'] else None
    )
    with pytest.raises(SystemExit) as exc:
        make_stack(tmp_path, running).ensure_owned(claim=False)
    assert exc.value.code == EXIT_PRECONDITION
    claimed = make_stack(tmp_path, running)
    claimed.ensure_owned(claim=True)
    claimed.ensure_owned(claim=False)  # the marker the claim wrote now says the kit owns it
    assert (tmp_path / stk.MARKER_NAME).read_text() == 'op-test'


def test_a_marker_naming_another_project_does_not_own_this_one(tmp_path: Path) -> None:
    (tmp_path / stk.MARKER_NAME).write_text('op-other')
    running = FakeRunner(
        lambda argv: stk.Result(0, 'abc123\n') if argv[:2] == ['docker', 'ps'] else None
    )
    with pytest.raises(SystemExit):
        make_stack(tmp_path, running).ensure_owned(claim=False)


def test_a_project_with_no_containers_needs_no_claim(tmp_path: Path) -> None:
    make_stack(tmp_path, FakeRunner()).ensure_owned(claim=False)


def test_compose_is_always_named_by_project_with_no_shell(tmp_path: Path) -> None:
    runner = FakeRunner()
    make_stack(tmp_path, runner).compose('ps', '-q')
    assert runner.calls == [['docker', 'compose', '-p', 'op-test', 'ps', '-q']]


def test_a_failed_command_names_itself(tmp_path: Path) -> None:
    runner = FakeRunner(lambda argv: stk.Result(2, '', 'no such service'))
    with pytest.raises(stk.StackError, match='exited 2: no such service'):
        make_stack(tmp_path, runner).compose('ps')


def test_a_poll_ends_at_its_deadline() -> None:
    clock = FakeClock()
    with pytest.raises(stk.StackError, match='did not happen within 10 s'):
        stk.poll(clock, lambda: None, 10, 'the thing', interval=2)
    assert clock.now == 10  # five sleeps of two seconds, then it stopped


def test_a_poll_returns_the_first_answer() -> None:
    answers = iter([None, None, 'ready'])
    assert stk.poll(FakeClock(), lambda: next(answers), 60, 'ready') == 'ready'


def test_the_targets_file_is_read_and_checked(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        stk.read_targets(tmp_path / 'targets.json')
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps({'targets': {'local': {'repository': '/r'}}}))
    with pytest.raises(SystemExit):
        stk.read_targets(bad)
    good = tmp_path / 'good.json'
    good.write_text(
        json.dumps(
            {'targets': {'local': {'repository': '/r', 'password_file': '/p'}}, 'full_mount': '/m'}
        )
    )
    specs, rest = stk.read_targets(good)
    assert specs['local'] == stk.TargetSpec('/r', '/p', {})
    assert rest == {'full_mount': '/m'}


def test_restic_runs_inside_the_worker_with_the_targets_variables(tmp_path: Path) -> None:
    runner = FakeRunner()
    spec = stk.TargetSpec('s3:http://s3/bucket', '/run/pw', {'AWS_ACCESS_KEY_ID': 'k'})
    make_stack(tmp_path, runner).restic(spec, 'check', '--read-data')
    assert runner.calls == [[
        'docker', 'compose', '-p', 'op-test', 'exec', '-T', '-e', 'RESTIC_REPOSITORY=s3:http://s3/bucket',
        '-e', 'RESTIC_PASSWORD_FILE=/run/pw', '-e', 'AWS_ACCESS_KEY_ID=k', 'backup-worker', 'restic', 'check',
        '--read-data',
    ]]  # fmt: skip


def row_verdicts(*pairs: tuple[str, int, int]) -> list[dict[str, Any]]:
    registered = bars.bars_for('roundtrip')
    return [score(registered, name, k, n) for name, k, n in pairs]


def test_a_row_that_raises_is_one_missed_ran_bar(tmp_path: Path) -> None:
    def boom(ctx: cx.Ctx) -> list[dict[str, Any]]:
        raise stk.StackError('compose exec ran past 300 s')

    got = kit.run_rows(make_ctx(make_stack(tmp_path), tmp_path), ['xid'], {'xid': boom})
    assert [(v['bar'], v['verdict'], v['row']) for v in got] == [('xid_ran', 'fail', 'xid')]
    assert 'ran past 300 s' in got[0]['reason']
    assert exit_code(got) == 1


def test_a_row_that_finishes_adds_its_passing_ran_bar(tmp_path: Path) -> None:
    def fine(ctx: cx.Ctx) -> list[dict[str, Any]]:
        return [score(bars.bars_for('xid'), 'xid_rule_acted_within_tick', 1, 1)]

    got = kit.run_rows(make_ctx(make_stack(tmp_path), tmp_path), ['xid'], {'xid': fine})
    assert [(v['bar'], v['verdict']) for v in got] == [
        ('xid_rule_acted_within_tick', 'pass'),
        ('xid_ran', 'pass'),
    ]
    assert exit_code(got) == 0


def test_the_report_holds_every_verdict_in_two_files(tmp_path: Path) -> None:
    verdicts = [{**v, 'row': 'roundtrip'} for v in row_verdicts(('roundtrip_walk_failures', 1, 1))]
    kit.write_report(tmp_path / 'out', verdicts)
    lines = (tmp_path / 'out' / 'rows.jsonl').read_text().splitlines()
    assert [json.loads(x)['bar'] for x in lines] == ['roundtrip_walk_failures']
    table = (tmp_path / 'out' / 'table.txt').read_text()
    assert 'roundtrip_walk_failures: fail (k 1, n 1, rate 1.0000)' in table


def test_rows_run_in_the_canonical_order_and_undo_needs_rollback() -> None:
    parser = kit.build_parser()
    args = parser.parse_args(['--row', 'bucket', '--row', 'roundtrip'])
    assert kit.chosen_rows(args, parser) == ['roundtrip', 'bucket']
    with pytest.raises(SystemExit) as exc:
        kit.chosen_rows(parser.parse_args(['--row', 'undo']), parser)
    assert exc.value.code == 2
    assert kit.chosen_rows(parser.parse_args(['--row', 'all']), parser) == list(bars.ROWS)


def test_help_lists_every_row_with_its_bars() -> None:
    text = kit.build_parser().format_help()
    for row, registered in bars.ROW_BARS.items():
        assert f'row {row}:' in text
        for b in registered:
            assert b.name in text


def test_bars_stops_before_any_stack_is_touched(capsys: pytest.CaptureFixture[str]) -> None:
    assert kit.main(['--bars']) == 0
    assert 'crash_steps_finished: at least 1 (judged on at least 11)' in capsys.readouterr().out


# --- a scripted library and stack ----------------------------------------------------------------------------------

JOB = '/jobs/{job_id}'
TABLES = (
    'photos', 'claims', 'entities', 'exclusion_rules', 'config_documents', 'training_runs', 'events', 'jobs',
    'backup_runs', 'faces',
)  # fmt: skip
GROUPS = ('claims', 'albums', 'people', 'exclusions', 'config_documents', 'training_runs')
ORIGINAL_NAMES = ('aa11', 'bb22', 'cc33')


def library() -> dict[str, Any]:
    return {
        'counts': {t: i + 3 for i, t in enumerate(TABLES)},
        'hashes': {g: f'hash-{g}' for g in GROUPS},
        'originals': {n: n * 16 for n in ORIGINAL_NAMES},
    }


class World:
    """A stack that holds one library; ``docker compose`` verbs and ``psql`` answer from it.

    A backup saves the library and its manifest; ``down -v`` empties it; the offline restore command brings the saved
    one back through ``tamper`` (a planted difference), so a row's verdicts can be read against known differences.
    """

    def __init__(self) -> None:
        self.live = library()
        self.saved: dict[str, Any] = {}
        self.manifest: dict[str, Any] | None = None
        self.running = True
        self.walk_rc = 0
        self.tamper: Callable[[dict[str, Any]], None] = lambda lib: None
        self.tree_extra: list[str] = []
        self.calls: list[list[str]] = []
        self.on_run: Callable[[str], None] | None = None

    def backup(self) -> None:
        self.saved = json.loads(json.dumps(self.live))
        self.manifest = {wire.MANIFEST_ROW_COUNTS: dict(self.live['counts'])}

    def restore(self) -> None:
        self.live = json.loads(json.dumps(self.saved))
        self.tamper(self.live)

    def sql(self, sql: str) -> str:
        lib = self.live
        if sql == snapshot.TABLES_SQL:
            return '\n'.join(TABLES)
        if sql.startswith("SELECT 'photos'"):
            return '\n'.join(f'{t}\t{lib["counts"][t]}' for t in re.findall(r"SELECT '(\w+)'", sql))
        if 'FROM information_schema.columns' in sql:
            return 'created_at'
        if sql.startswith('SELECT coalesce(md5'):
            table = re.search(r'FROM "(\w+)" t', sql).group(1)  # type: ignore[union-attr]
            kind = re.search(r"kind = '(\w+)'", sql)
            names = {'album': 'albums', 'person': 'people'}
            group = (
                names[kind.group(1)]
                if kind
                else {'exclusion_rules': 'exclusions'}.get(table, table)
            )
            return lib['hashes'][group]
        if 'FROM backup_runs' in sql:
            return json.dumps(self.manifest) if self.manifest else ''
        raise AssertionError(f'unscripted sql: {sql}')

    def __call__(self, argv: Sequence[str], timeout: float) -> stk.Result:
        a = list(argv)
        self.calls.append(a)
        if a[:2] == ['docker', 'ps']:
            return stk.Result(0, 'c1\n' if self.running else '')
        if a[0] == 'env' and a[2].endswith('openprocessor') and a[3:5] == ['backup', 'restore']:
            self.restore()
            return stk.Result(0)
        if a[0] == 'walk.sh':
            return stk.Result(self.walk_rc)
        if a[:3] != ['docker', 'compose', '-p']:
            return stk.Result(0)
        verb, rest = a[4], a[5:]
        if verb == 'down':
            self.live = {'counts': {}, 'hashes': {}, 'originals': {}}
        if verb == 'exec':
            return self.exec(rest)
        return stk.Result(0, 'c1\n' if verb == 'ps' else '')

    def exec(self, rest: list[str]) -> stk.Result:
        service = next(x for x in rest[1:] if not x.startswith('-') and '=' not in x)
        command = rest[rest.index(service) + 1 :]
        if service == 'postgres':
            return stk.Result(0, self.sql(command[command.index('-c') + 1]))
        if service == 'api':
            return stk.Result(
                0,
                ''.join(
                    f'{v}  /s/projects/p/originals/ab/{k}\n'
                    for k, v in self.live['originals'].items()
                ),
            )
        if command[:1] == ['find']:
            hashes = [*self.live['originals'].values(), *self.tree_extra]
            return stk.Result(
                0, ''.join(f'{h}  /scratch/x/{i}.jpg\n' for i, h in enumerate(hashes))
            )
        return stk.Result(0)

    def api(self) -> FakeApi:
        api = FakeApi()
        api.on('GET', wire.BACKUP, lambda _p: self.overview())
        api.on('GET', wire.MAINTENANCE, lambda _p: {'level': 'off'})
        api.on('GET', JOB, lambda _p, job_id: {'status': self.job_status(job_id)})
        api.on('GET', wire.TARGET_RUNS, lambda _p, target_id: {'runs': [self.run_row(target_id)]})
        api.on('POST', wire.TARGET_RUN, self.run_target)
        return api

    def overview(self) -> dict[str, Any]:
        return {'targets': [{'id': 't-local', 'name': 'local', 'state': 'ok'}]}

    def job_status(self, job_id: str) -> str:
        return 'completed'

    def run_row(self, target_id: str) -> dict[str, Any]:
        return {'run_id': 'r1'}

    def run_target(self, _body: Any, target_id: str) -> dict[str, Any]:
        if self.on_run:
            self.on_run(target_id)
        else:
            self.backup()
        return {wire.JOB_ID: 'job1'}

    def ctx(self, tmp_path: Path, **options: Any) -> cx.Ctx:
        runner = self
        stack = stk.Stack('op-test', tmp_path, tmp_path, runner, FakeClock())
        return make_ctx(stack, tmp_path, api=self.api(), **options)


# --- the record of a library, and the roundtrip row ----------------------------------------------------------------


def test_count_sql_names_every_table_once() -> None:
    assert (
        snapshot.count_sql(['a', 'b'])
        == 'SELECT \'a\', count(*) FROM "a" UNION ALL SELECT \'b\', count(*) FROM "b"'
    )


def test_the_hash_ignores_row_order_and_the_volatile_columns() -> None:
    sql = snapshot.hash_sql('entities', "kind = 'album'", ['created_at', 'entity_key'])
    assert "to_jsonb(t) - ARRAY['created_at', 'entity_key']::text[]" in sql
    assert "string_agg(h, '' ORDER BY h)" in sql
    assert 'FROM "entities" t WHERE kind = \'album\'' in sql
    assert 'WHERE' not in snapshot.hash_sql('claims', '', [])
    assert snapshot.quote_ident('we"ird') == '"we""ird"'


def test_sha256sum_lines_are_parsed_and_others_refused() -> None:
    line = 'a' * 64 + '  /var/lib/store/projects/p/originals/aa/' + 'a' * 64
    assert snapshot.parse_sha256sum(line + '\n') == {'a' * 64: 'a' * 64}
    with pytest.raises(stk.StackError, match='not a sha256sum line'):
        snapshot.parse_sha256sum('sha256sum: no such file')


def test_differences_count_a_key_only_one_side_holds_and_skip_the_ignored() -> None:
    assert snapshot.differences({'a': 1, 'b': 2}, {'a': 1, 'b': 2}) == []
    assert snapshot.differences({'a': 1, 'b': 2}, {'a': 1, 'b': 3, 'c': 1}) == ['b', 'c']
    assert snapshot.differences({'a': 1, 'events': 9}, {'a': 1, 'events': 0}, ['events']) == []


def test_take_reads_counts_person_hashes_and_originals(tmp_path: Path) -> None:
    world = World()
    record = snapshot.take(world.ctx(tmp_path).stack)
    assert record.counts == world.live['counts']
    assert record.person_hashes == world.live['hashes']
    assert record.originals == world.live['originals']
    assert set(record.person_hashes) == set(snapshot.PERSON_GROUPS) == set(GROUPS)


def test_the_manifest_counts_come_from_the_newest_succeeded_run(tmp_path: Path) -> None:
    world = World()
    stack = world.ctx(tmp_path).stack
    with pytest.raises(stk.StackError, match='no succeeded backup run'):
        snapshot.manifest_counts(stack)
    world.manifest = {'other': 1}
    with pytest.raises(stk.StackError, match=r'no .row_counts. table counts'):
        snapshot.manifest_counts(stack)
    world.backup()
    assert snapshot.manifest_counts(stack) == world.live['counts']


def test_roundtrip_backs_up_then_destroys_then_restores_then_compares(tmp_path: Path) -> None:
    world = World()
    got = rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
    assert [(v['bar'], v['verdict']) for v in got] == [
        ('roundtrip_table_count_differences', 'pass'),
        ('roundtrip_person_table_hash_differences', 'pass'),
        ('roundtrip_original_hash_differences', 'pass'),
        ('roundtrip_walk_failures', 'pass'),
        ('roundtrip_readable_tree_differences', 'pass'),
    ]
    verbs = [c[4] for c in world.calls if c[:3] == ['docker', 'compose', '-p']]
    assert verbs.index('down') < verbs.index('up')
    assert world.calls.index(['walk.sh', '--go']) > verbs.index('up')
    cli = next(c for c in world.calls if c[0] == 'env')
    assert cli == [
        'env', 'COMPOSE_PROJECT_NAME=op-test', str(tmp_path / 'openprocessor'), 'backup', 'restore', 'latest',
        '--offline', '--fresh', '--target', 'local', '--yes',
    ]  # fmt: skip


def planted(
    change: Callable[[dict[str, Any]], None], bar: str
) -> Callable[[Path], list[dict[str, Any]]]:
    def run(tmp_path: Path) -> list[dict[str, Any]]:
        world = World()
        world.tamper = change
        verdicts = rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
        return [v for v in verdicts if v['verdict'] != 'pass' or v['bar'] == bar]

    return run


@pytest.mark.parametrize(
    ('bar', 'change'),
    [
        ('roundtrip_table_count_differences', lambda lib: lib['counts'].update(claims=99)),
        (
            'roundtrip_person_table_hash_differences',
            lambda lib: lib['hashes'].update(albums='other'),
        ),
        ('roundtrip_original_hash_differences', lambda lib: lib['originals'].update(aa11='f' * 64)),
    ],
)
def test_a_planted_difference_fails_exactly_its_own_bar(
    bar: str, change: Callable[[dict[str, Any]], None], tmp_path: Path
) -> None:
    assert [v['bar'] for v in planted(change, bar)(tmp_path) if v['verdict'] == 'fail'] == [bar]


def test_what_the_restore_itself_writes_is_not_a_difference(tmp_path: Path) -> None:
    def restore_writes(lib: dict[str, Any]) -> None:
        lib['counts'].update(backup_runs=50, events=0, jobs=70)

    assert not [v for v in planted(restore_writes, 'x')(tmp_path) if v['verdict'] == 'fail']


def test_a_red_walk_and_an_unequal_readable_tree_fail_their_bars(tmp_path: Path) -> None:
    world = World()
    world.walk_rc = 1
    world.tree_extra = ['e' * 64]
    got = {
        v['bar']: v['verdict']
        for v in rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
    }
    assert got['roundtrip_walk_failures'] == 'fail'
    assert got['roundtrip_readable_tree_differences'] == 'fail'


def test_roundtrip_refuses_without_the_walk_command_or_a_target(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        rows_restore.row_roundtrip(World().ctx(tmp_path))
    assert exc.value.code == EXIT_PRECONDITION
    ctx = World().ctx(tmp_path, walk_cmd='walk.sh')
    ctx.selected = []
    with pytest.raises(SystemExit):
        rows_restore.row_roundtrip(ctx)


# --- the maintenance probe, the rollback row and the undo row -------------------------------------------------------


def tick(
    before: str, write: int, error: str | None, read: int, after: str | None = None
) -> probe.Tick:
    return probe.Tick(before, write, error, read, after or before)


MAINT = 'maintenance'


def good_ticks() -> list[probe.Tick]:
    return [
        *[tick('read_only', 503, MAINT, 200) for _ in range(12)],
        *[tick('offline', 503, MAINT, 503) for _ in range(3)],
        tick('off', 200, None, 200),  # before the restore began: not judged
    ]


def test_the_probe_counts_a_write_let_through_inside_a_maintenance() -> None:
    ticks = [*good_ticks(), tick('read_only', 200, None, 200)]
    got = probe.judge(ticks)
    assert (got['checked_write'], got['writes_accepted']) == (16, 1)
    assert got['levels_seen'] == 2


def test_the_probe_does_not_judge_the_instant_a_level_changes() -> None:
    got = probe.judge(
        [tick('off', 200, None, 200, 'read_only'), tick('read_only', 200, None, 200, 'off')]
    )
    assert (got['checked_write'], got['writes_accepted']) == (0, 0)


def test_a_503_that_is_not_the_maintenance_one_is_a_write_let_through() -> None:
    assert (
        probe.judge([tick('read_only', 503, None, 200)])['writes_accepted'] == 1
    )  # some other 503
    assert probe.judge([tick('read_only', 503, 'busy', 200)])['writes_accepted'] == 1


def test_a_request_that_got_no_answer_is_not_counted_either_way() -> None:
    got = probe.judge([tick('offline', 0, None, 0)])
    assert (got['checked_write'], got['checked_offline'], got['served']) == (0, 0, 0)


def test_offline_serves_nothing_but_the_allowed_routes() -> None:
    got = probe.judge([tick('offline', 503, MAINT, 503), tick('offline', 503, MAINT, 200)])
    assert (got['checked_offline'], got['served']) == (2, 1)
    assert (
        probe.judge([tick('read_only', 503, MAINT, 200)])['served'] == 0
    )  # a read is allowed at read_only


def test_the_probe_thread_asks_the_level_a_write_and_a_read_every_tick() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == '/curation/maintenance':
            return httpx.Response(200, json={'level': 'read_only'})
        if request.method == 'POST':
            assert (
                json.loads(request.content)['dry_run'] is True
            )  # a write that is harmless if let through
            return httpx.Response(503, json={'error': 'maintenance'})
        return httpx.Response(503, json={'error': 'maintenance'})

    thread = probe.Probe('http://front', 'gate', 'img-1', httpx.MockTransport(handler))
    thread.start()
    for _ in range(100):  # bounded: two seconds at most
        if len(thread.ticks) >= 3:
            break
        time.sleep(0.02)
    thread.stop()
    assert len(thread.ticks) >= 3
    assert thread.ticks[0] == probe.Tick('read_only', 503, 'maintenance', 503, 'read_only')


class StubProbe:
    """The probe thread replaced by recorded ticks (its own tests are above)."""

    ticks: list[probe.Tick] = []

    def __init__(self, base_url: str, project: str, image_id: str) -> None:
        self.ticks = list(StubProbe.ticks)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class Rollback(World):
    """The world of the rollback row: a library with 25 photos, a restore that swaps in the saved one."""

    def __init__(self) -> None:
        super().__init__()
        self.kept = False
        self.before: dict[str, Any] = {}
        self.trash_after: list[str] = []
        self.albums_after: list[str] = []
        self.train_status = 'interrupted'
        self.kept_dbs: list[str] = []
        self.restores = 0
        self.restore_points = 1
        self.photo_count = 25

    def api(self) -> FakeApi:
        api = super().api()
        api.on('GET', wire.TARGET_POINTS, lambda _p, target_id: {'restore_points': self.points()})
        api.on('POST', wire.RESTORE, self.swap_in)
        api.on('POST', wire.RESTORE_UNDO, self.undo)
        api.on('POST', wire.RESTORE_DISCARD, self.discard)
        return api

    def overview(self) -> dict[str, Any]:
        return {**super().overview(), 'kept_database': {'name': 'x'} if self.kept else None}

    def job_status(self, job_id: str) -> str:
        return self.train_status if job_id == 'train1' else 'completed'

    def points(self) -> list[dict[str, Any]]:
        first = {'run_id': 'r1', 'confirm_phrase': 'RESTORE 2026-11-30'}
        return [first, *({'run_id': f'x{i}'} for i in range(1, self.restore_points))]

    def swap_in(self, body: dict[str, Any]) -> dict[str, Any]:
        assert body == {'target_id': 't-local', 'run_id': 'r1', 'confirm': 'RESTORE 2026-11-30'}
        self.restores += 1
        self.before = json.loads(json.dumps(self.live))
        self.restore()
        self.kept = True
        return {wire.JOB_ID: 'job1'}

    def undo(self, _body: Any) -> dict[str, Any]:
        self.live, self.kept = self.before, False
        self.tamper_undo(self.live)
        return {wire.JOB_ID: 'job1'}

    def tamper_undo(self, lib: dict[str, Any]) -> None:
        pass

    def discard(self, _body: Any) -> dict[str, Any]:
        self.kept = False
        return {wire.JOB_ID: 'job1'}

    def papi(self) -> FakeApi:
        api = FakeApi()
        api.on(
            'GET',
            wire_ch9.BUCKETS,
            lambda _p: {'buckets': [{'key': '2020-01'}], 'undated_count': 0},
        )
        api.on(
            'GET',
            wire_ch9.TIMELINE_PHOTOS,
            lambda _p: {
                'photos': [{'image_id': f'img-{i:02d}'} for i in range(self.photo_count)],
                'next_cursor': None,
            },
        )
        api.on('POST', wire.TRASH, lambda _b: {})
        api.on('POST', wire.ALBUMS, lambda _b: {})
        api.on('POST', wire.TRAIN_START, lambda _b: {'job_id': 'train1'})
        api.on(
            'GET',
            wire.TRASH_LIST,
            lambda _p: {'photos': [{'image_id': i} for i in self.trash_after], 'next_cursor': None},
        )
        api.on(
            'GET',
            wire.ALBUMS,
            lambda _p: {'albums': [{'title': t} for t in self.albums_after], 'next_cursor': None},
        )
        return api

    def sql(self, sql: str) -> str:
        if 'FROM pg_database' in sql:
            return '\n'.join(self.kept_dbs)
        return super().sql(sql)

    def ctx(self, tmp_path: Path, **options: Any) -> cx.Ctx:
        ctx = super().ctx(tmp_path, **options)
        ctx.papi = self.papi()
        return ctx


@pytest.fixture
def stub_probe(monkeypatch: pytest.MonkeyPatch) -> type[StubProbe]:
    monkeypatch.setattr(rows_restore.probing, 'Probe', StubProbe)
    StubProbe.ticks = good_ticks()
    return StubProbe


def rollback_verdicts(world: Rollback, tmp_path: Path) -> dict[str, str]:
    return {
        v['bar']: v['verdict']
        for v in rows_restore.row_rollback(world.ctx(tmp_path, train_gpu='1'))
    }


def test_a_clean_rollback_passes_every_bar(stub_probe: type[StubProbe], tmp_path: Path) -> None:
    world = Rollback()
    world.live['counts']['photos'] += (
        7  # what the person did after the backup: the restore takes it away
    )
    got = rollback_verdicts(world, tmp_path)
    assert set(got.values()) == {'pass'}
    assert len(got) == 7
    assert world.restores == 1


def test_the_rollback_row_writes_what_the_chapter_file_says(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    ctx = world.ctx(tmp_path, train_gpu='1')
    rows_restore.row_rollback(ctx)
    posts = [(p, b) for m, p, b in ctx.papi.calls if m == 'POST']
    trash = next(b for p, b in posts if p == wire.TRASH)
    assert trash['selection']['image_ids'] == [
        f'img-{i:02d}' for i in range(20)
    ]  # twenty photos, no dry run
    assert next(b for p, b in posts if p == wire.ALBUMS) == {'title': rows_restore.ALBUM_TITLE}
    train = next(b for p, b in posts if p == wire.TRAIN_START)
    assert train['cuda_visible_devices'] == '1'


@pytest.mark.parametrize(
    ('bar', 'plant'),
    [
        (
            'rollback_read_only_writes_accepted',
            lambda w: StubProbe.ticks.extend(tick('read_only', 200, None, 200) for _ in range(6)),
        ),
        (
            'rollback_offline_requests_served',
            lambda w: StubProbe.ticks.extend(tick('offline', 503, MAINT, 200) for _ in range(2)),
        ),
        (
            'rollback_levels_seen',
            lambda w: StubProbe.ticks.__setitem__(
                slice(12, 15), [tick('read_only', 503, MAINT, 200)] * 3
            ),
        ),
        (
            'rollback_count_differences',
            lambda w: setattr(w, 'tamper', lambda lib: lib['counts'].update(claims=99)),
        ),
        (
            'rollback_photos_still_trashed',
            lambda w: setattr(w, 'trash_after', ['img-03', 'img-04']),
        ),
        (
            'rollback_album_still_present',
            lambda w: setattr(w, 'albums_after', [rows_restore.ALBUM_TITLE]),
        ),
        ('rollback_training_runs_not_interrupted', lambda w: setattr(w, 'train_status', 'running')),
    ],
)
def test_each_planted_fault_fails_only_its_own_rollback_bar(
    bar: str, plant: Callable[[Rollback], Any], stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    plant(world)
    got = rollback_verdicts(world, tmp_path)
    assert [b for b, v in got.items() if v == 'fail'] == [bar]


def test_a_library_too_small_to_trash_twenty_is_a_precondition(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    world.photo_count = 1
    with pytest.raises(SystemExit) as exc:
        rows_restore.row_rollback(world.ctx(tmp_path))
    assert exc.value.code == EXIT_PRECONDITION


def test_undo_returns_to_the_counts_before_the_restore_and_discard_leaves_nothing(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    ctx = world.ctx(tmp_path)
    rows_restore.row_rollback(ctx)
    got = rows_restore.row_undo(ctx)
    assert [(v['bar'], v['verdict']) for v in got] == [
        ('undo_count_differences', 'pass'),
        ('undo_kept_databases_left_after_discard', 'pass'),
    ]
    assert world.restores == 2


def test_a_wrong_count_after_undo_and_a_kept_database_after_discard_fail(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    world.tamper_undo = lambda lib: lib['counts'].update(photos=1)  # type: ignore[method-assign]
    world.kept_dbs = ['openprocessor_before_20261130']
    ctx = world.ctx(tmp_path)
    rows_restore.row_rollback(ctx)
    assert {v['bar']: v['verdict'] for v in rows_restore.row_undo(ctx)} == {
        'undo_count_differences': 'fail',
        'undo_kept_databases_left_after_discard': 'fail',
    }


def test_undo_without_a_rollback_in_the_same_run_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        rows_restore.row_undo(Rollback().ctx(tmp_path))
    assert exc.value.code == EXIT_PRECONDITION


# --- the crash row and the xid row ---------------------------------------------------------------------------------


def state(step: int | None, level: str = 'offline') -> dict[str, Any]:
    return {'state': {'level': level}, 'journal': None if step is None else {'step': step}}


@pytest.mark.parametrize(
    ('names', 'steps', 'wrong'),
    [
        (['openprocessor'], [3, 3], False),
        (
            ['openprocessor', 'openprocessor_before_x', 'openprocessor_restore_x'],
            [None, None],
            False,
        ),
        (['openprocessor', 'openprocessor'], [3, 3], True),  # two of the live name
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [4, 4],
            False,
        ),  # between the two renames
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [3, 4],
            False,
        ),  # a journal read on either side
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [3, 3],
            True,
        ),  # none before step 4 is done
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [None, None],
            True,
        ),  # none after it closed
        (['openprocessor_restore_x'], [4, 4], True),  # none and the kept one is missing too
        ([], [4], True),
    ],
)
def test_the_database_names_are_judged_by_the_journal(
    names: list[str], steps: list[int | None], wrong: bool
) -> None:
    assert (rows_crash.judge_databases(names, steps) is not None) is wrong


def test_the_journal_step_is_read_from_the_maintenance_file() -> None:
    assert rows_crash.journal_step(None) is None
    assert rows_crash.journal_step(state(None)) is None
    assert rows_crash.journal_step(state(7)) == 7


class CrashWatch:
    """A scripted watch: the maintenance file and the database names answer in turn; the kill is recorded."""

    def __init__(self, files: list[dict[str, Any] | None], names: list[list[str]]) -> None:
        self.files, self.names, self.kills = iter(files), iter(names), 0

    def read(self) -> dict[str, Any] | None:
        return next(self.files, None)

    def databases(self, ctx: cx.Ctx) -> list[str]:
        return next(self.names, ['openprocessor'])

    def kill(self) -> None:
        self.kills += 1


def watch_ctx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watch: CrashWatch, seconds: float = 120
) -> cx.Ctx:
    ctx = make_ctx(make_stack(tmp_path), tmp_path, restore_seconds=seconds)
    ctx.api.on('POST', wire.RESTORE, lambda _body: {wire.JOB_ID: 'job1'})
    monkeypatch.setattr(ctx.stack, 'read_maintenance_file', watch.read)
    monkeypatch.setattr(ctx.stack, 'kill_worker', watch.kill)
    monkeypatch.setattr(rows_crash, 'databases', watch.databases)
    return ctx


POINT = {wire.RUN_ID: 'r1', wire.CONFIRM_PHRASE: 'RESTORE X'}
LIVE = ['openprocessor']


def test_the_worker_is_killed_once_at_the_step_and_the_watch_runs_until_the_journal_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [state(0), state(1), state(1), state(2), state(2), state(3), None, None]
    watch = CrashWatch(files, [LIVE, LIVE, LIVE, LIVE])
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert watch.kills == 1
    assert got == {'polls': 4, 'violations': 0, 'off_open': 0, 'killed_at_step': 1, 'finished': 1}


def test_a_kill_after_the_step_was_passed_is_not_a_kill_at_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch([state(1), state(1), state(3), state(3), None, None], [LIVE, LIVE, LIVE])
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert (got['killed_at_step'], got['finished']) == (0, 1)


def test_two_names_or_none_outside_the_renames_count_as_violations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch(
        [state(2), state(2), state(2), state(2), None, None], [['openprocessor_x'], LIVE]
    )
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert got['violations'] == 1


def test_maintenance_off_while_the_journal_is_open_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch(
        [state(1, 'off'), state(1, 'off'), state(2), state(2), None, None], [LIVE, LIVE]
    )
    assert (
        rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 9, 't1', POINT)['off_open']
        >= 1
    )


def test_a_journal_that_never_closes_ends_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch([state(2)] * 400, [LIVE] * 200)
    ctx = watch_ctx(tmp_path, monkeypatch, watch, seconds=3)
    got = rows_crash.crash_once(ctx, 2, 't1', POINT)
    assert got['finished'] == 0
    assert isinstance(ctx.stack.clock, FakeClock)
    assert ctx.stack.clock.now <= 3.5


def crash_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, per_step: Callable[[int], dict[str, int]]
) -> cx.Ctx:
    ctx = Rollback().ctx(tmp_path)
    monkeypatch.setattr(rows_crash, 'crash_once', lambda c, step, tid, point: per_step(step))
    monkeypatch.setattr(rows_crash, 'databases', lambda c: ['openprocessor'])
    monkeypatch.setattr(rows_crash, 'settle_quietly', lambda c: None)
    return ctx


def clean_step(step: int) -> dict[str, int]:
    return {'polls': 5, 'violations': 0, 'off_open': 0, 'killed_at_step': 1, 'finished': 1}


def test_all_eleven_steps_killed_and_finished_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = rows_crash.row_crash(crash_world(tmp_path, monkeypatch, clean_step))
    assert {v['bar']: v['verdict'] for v in got} == {
        'crash_database_state_violations': 'pass',
        'crash_steps_killed_at_their_step': 'pass',
        'crash_steps_finished': 'pass',
        'crash_maintenance_off_with_open_journal': 'pass',
    }


@pytest.mark.parametrize(
    ('bar', 'fault'),
    [
        ('crash_database_state_violations', {'violations': 1}),
        ('crash_steps_killed_at_their_step', {'killed_at_step': 0}),
        ('crash_steps_finished', {'finished': 0}),
        ('crash_maintenance_off_with_open_journal', {'off_open': 1}),
    ],
)
def test_one_bad_step_fails_its_bar(
    bar: str, fault: dict[str, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def per_step(step: int) -> dict[str, int]:
        return {**clean_step(step), **(fault if step == 7 else {})}

    got = rows_crash.row_crash(crash_world(tmp_path, monkeypatch, per_step))
    assert [v['bar'] for v in got if v['verdict'] == 'fail'] == [bar]


def test_two_live_names_after_the_journal_closed_is_a_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = crash_world(tmp_path, monkeypatch, clean_step)
    monkeypatch.setattr(
        rows_crash, 'databases', lambda c: []
    )  # no database of the live name at the end
    got = {v['bar']: v['verdict'] for v in rows_crash.row_crash(ctx)}
    assert got['crash_database_state_violations'] == 'fail'


def xid_papi(preview: int, runs: list[list[int]]) -> FakeApi:
    api = FakeApi()
    api.on('POST', wire.AUTOMATION_PREVIEW, lambda _b, rule_id: {'n_photos': preview})
    api.on('PUT', wire.AUTOMATION, lambda _b, rule_id: {})
    answers = iter(runs)
    api.on(
        'GET',
        wire.AUTOMATION_RUNS,
        lambda _p, rule_id: {'runs': [{'n_photos': n} for n in next(answers, [0])]},
    )
    return api


def test_a_rule_that_acts_on_the_restored_photos_passes_and_is_switched_off_after(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(
        make_stack(tmp_path), tmp_path, papi=xid_papi(40, [[], [], [12]]), xid_tick_seconds=600
    )
    got = rows_crash.row_xid(ctx)
    assert [(v['bar'], v['verdict']) for v in got] == [('xid_rule_acted_within_tick', 'pass')]
    puts = [b for m, p, b in ctx.papi.calls if m == 'PUT']
    assert puts[0]['trigger'] == {'kind': 'ingested'}
    assert puts[0]['enabled'] is True
    assert puts[-1]['enabled'] is False


def test_a_rule_that_never_acts_within_the_tick_fails(tmp_path: Path) -> None:
    ctx = make_ctx(make_stack(tmp_path), tmp_path, papi=xid_papi(40, []), xid_tick_seconds=60)
    assert rows_crash.row_xid(ctx)[0]['verdict'] == 'fail'
    assert [b['enabled'] for m, p, b in ctx.papi.calls if m == 'PUT'][-1] is False


def test_a_filter_that_matches_nothing_is_a_precondition(tmp_path: Path) -> None:
    ctx = make_ctx(make_stack(tmp_path), tmp_path, papi=xid_papi(0, []))
    with pytest.raises(SystemExit) as exc:
        rows_crash.row_xid(ctx)
    assert exc.value.code == EXIT_PRECONDITION


def test_a_worker_is_killed_by_container_id_never_by_name(tmp_path: Path) -> None:
    def answer(argv: Sequence[str]) -> stk.Result | None:
        return stk.Result(0, 'c0ffee\n') if 'ps' in argv else None

    runner = FakeRunner(answer)
    make_stack(tmp_path, runner).kill_worker()
    assert ['docker', 'kill', 'c0ffee'] in runner.calls
    assert runner.calls[-1] == ['docker', 'compose', '-p', 'op-test', 'start', 'backup-worker']


def test_a_restore_that_ends_before_the_step_was_not_crash_tested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch([state(0), state(1), None, None], [LIVE, LIVE])
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 9, 't1', POINT)
    assert (watch.kills, got['killed_at_step'], got['finished']) == (0, 0, 0)


# --- corruption, targets, bracket, bucket --------------------------------------------------------------------------


def test_the_flip_script_flips_one_byte_and_flipping_again_repairs_it(tmp_path: Path) -> None:
    pack = tmp_path / 'data' / '00' / 'pack1'
    pack.parent.mkdir(parents=True)
    original = bytes(range(256)) * 2
    pack.write_bytes(original)
    run = [sys.executable, '-c', rows_repo.FLIP_SCRIPT, str(tmp_path), str(rows_repo.FLIP_OFFSET)]
    first = subprocess.run(run, capture_output=True, text=True, timeout=30, check=True)
    damaged = pack.read_bytes()
    assert first.stdout.strip() == str(pack)
    assert [i for i, (a, b) in enumerate(zip(original, damaged, strict=True)) if a != b] == [
        rows_repo.FLIP_OFFSET
    ]
    subprocess.run(run, capture_output=True, text=True, timeout=30, check=True)
    assert pack.read_bytes() == original


def test_only_a_local_repository_can_be_corrupted(tmp_path: Path) -> None:
    ctx = make_ctx(make_stack(tmp_path), tmp_path)
    ctx.targets['s3'] = stk.TargetSpec('s3:http://s3/bucket', '/pw')
    with pytest.raises(SystemExit):
        rows_repo.flip_pack_byte(ctx, ctx.targets['s3'])


class Repo(Rollback):
    """The repository side: restic's check answers by whether a byte is flipped, runs carry a verified time."""

    def __init__(self) -> None:
        super().__init__()
        self.flipped = False
        self.check_when_flipped = 1
        self.verified_after_flip: str | None = None
        self.run_error: dict[str, str] = {}
        self.state: dict[str, str] = {}
        self.config_exists = False
        self.dump_text = ''
        self.listing = ''
        self.run_extra: dict[str, Any] = {}
        self.running_polls = 0

    def exec(self, rest: list[str]) -> stk.Result:
        if 'python' in rest:
            self.flipped = not self.flipped
            return stk.Result(0, '/repo/data/00/pack1\n')
        if 'check' in rest:
            return stk.Result(self.check_when_flipped if self.flipped else 0)
        if rest[-3:-1] == ['test', '-d'] or 'test' in rest:
            return stk.Result(0 if '-d' in rest or ('-e' in rest and self.config_exists) else 1)
        if 'sh' in rest and 'pg_restore' in ' '.join(rest):
            return stk.Result(0, self.dump_text)
        if 'ls' in rest and 'restic' in rest:
            return stk.Result(0, self.listing)
        return super().exec(rest)

    def api(self) -> FakeApi:
        api = super().api()
        api.on('POST', wire.TARGET_VERIFY, lambda _b, target_id: {wire.JOB_ID: 'job1'})
        return api

    def overview(self) -> dict[str, Any]:
        return {
            'targets': [
                {
                    'id': 't-local',
                    'name': 'local',
                    'state': self.state.get('local', 'ok'),
                    'bucket_versioning': 'Enabled',
                },
                {'id': 't-bad', 'name': 'bad', 'state': self.state.get('bad', 'ok')},
            ],
            'kept_database': None,
        }

    def papi(self) -> FakeApi:
        api = super().papi()
        api.on('POST', wire.TRASH_EMPTY, lambda _b: {})
        return api

    def job_status(self, job_id: str) -> str:
        if job_id == 'job1' and self.running_polls:
            self.running_polls -= 1
            return 'running'
        return super().job_status(job_id)

    def run_row(self, target_id: str) -> dict[str, Any]:
        return {
            'run_id': 'r1', 'verified_at': self.verified_after_flip, 'error_code': self.run_error.get(target_id),
            **self.run_extra,
        }  # fmt: skip


def repo_ctx(world: Repo, tmp_path: Path, **options: Any) -> cx.Ctx:
    ctx = world.ctx(tmp_path, **options)
    ctx.stack.clock = FakeClock()
    return ctx


def test_a_flipped_byte_fails_the_read_and_leaves_the_run_unverified_and_is_repaired(
    tmp_path: Path,
) -> None:
    world = Repo()
    got = rows_repo.row_corruption(repo_ctx(world, tmp_path))
    assert {v['bar']: v['verdict'] for v in got} == {
        'corruption_check_read_data_failed': 'pass',
        'corruption_run_verified_after_flip': 'pass',
        'corruption_check_failed_after_repair': 'pass',
    }
    assert world.flipped is False  # the repository was left as it was found


def test_corruption_bars_fail_when_the_read_misses_it_or_the_run_is_verified(
    tmp_path: Path,
) -> None:
    blind = Repo()
    blind.check_when_flipped = 0
    assert {
        v['bar']
        for v in rows_repo.row_corruption(repo_ctx(blind, tmp_path))
        if v['verdict'] == 'fail'
    } == {'corruption_check_read_data_failed'}
    verified = Repo()
    verified.verified_after_flip = '2026-11-30T03:00:00Z'
    assert {
        v['bar']
        for v in rows_repo.row_corruption(repo_ctx(verified, tmp_path))
        if v['verdict'] == 'fail'
    } == {'corruption_run_verified_after_flip'}


def targets_ctx(world: Repo, tmp_path: Path) -> cx.Ctx:
    ctx = repo_ctx(world, tmp_path, extra={'full_mount': '/backup/full'})
    ctx.bad_targets = {'wrong_password': 'bad', 'target_missing': 'bad', 'target_full': 'bad'}
    ctx.targets['bad'] = stk.TargetSpec('/backup/missing/repository', '/pw')
    world.run_error = {'t-bad': 'x'}
    return ctx


def test_the_three_prepared_bad_targets_refuse_with_their_codes(tmp_path: Path) -> None:
    world = Repo()
    ctx = targets_ctx(world, tmp_path)
    codes = iter(['wrong_password', 'target_missing', 'target_full'])

    def answer(target_id: str) -> None:
        code = next(codes)
        world.run_error = {'t-bad': code}
        world.state = {'bad': code}

    world.on_run = answer
    got = {v['bar']: v['verdict'] for v in rows_repo.row_targets(ctx)}
    assert set(got.values()) == {'pass'}
    assert len(got) == 5


def test_a_repository_made_on_the_missing_target_and_a_point_on_the_full_one_fail(
    tmp_path: Path,
) -> None:
    world = Repo()
    world.config_exists = True
    ctx = targets_ctx(world, tmp_path)
    codes = iter(['wrong_password', 'target_missing', 'target_full'])

    def answer(target_id: str) -> None:
        code = next(codes)
        world.run_error, world.state = {'t-bad': code}, {'bad': code}
        if code == 'target_full':
            world.restore_points += 1

    world.on_run = answer
    failed = {v['bar'] for v in rows_repo.row_targets(ctx) if v['verdict'] == 'fail'}
    assert failed == {
        'targets_repository_created_on_missing',
        'targets_restore_points_added_on_full',
    }


def test_the_targets_row_refuses_without_its_prepared_targets_and_the_full_mount(
    tmp_path: Path,
) -> None:
    ctx = repo_ctx(Repo(), tmp_path)
    with pytest.raises(SystemExit):
        rows_repo.row_targets(ctx)
    ctx = targets_ctx(Repo(), tmp_path)  # the full mount: `test -d` fails
    ctx.options.extra['full_mount'] = None
    with pytest.raises(SystemExit):
        rows_repo.row_targets(ctx)


PHOTOS_COPY = (
    'SET x = 1;\nCOPY public.photos (photo_key, content_sha256, storage_key) FROM stdin;\n'
    '1\taaa\tk1\n2\tbbb\tk2\n\\.\nCOPY public.claims (a) FROM stdin;\n9\n\\.\n'
)


def test_the_sha_column_is_read_from_the_copy_block_of_the_table() -> None:
    assert rows_repo.parse_copy_column(PHOTOS_COPY, 'photos', 'content_sha256') == {'aaa', 'bbb'}
    assert rows_repo.parse_copy_column('nothing here', 'photos', 'content_sha256') == set()


def test_only_files_under_originals_count_in_a_restic_listing() -> None:
    listing = '\n'.join(
        json.dumps(e)
        for e in [
            {'path': '/data/store/projects/p/originals/aa/aaa', 'type': 'file'},
            {'path': '/data/store/projects/p/originals/aa', 'type': 'dir'},
            {'path': '/data/store/projects/p/derived/ab/thumb', 'type': 'file'},
            {'message_type': 'snapshot'},
        ]
    )
    assert rows_repo.originals_in_listing(listing + '\n') == {'aaa'}


def test_each_generated_photo_is_distinct_and_its_hash_is_its_bytes(tmp_path: Path) -> None:
    hashes = {rows_repo.tiny_jpeg(tmp_path / f'{i}.jpg', i) for i in range(1, 30)}
    assert len(hashes) == 29
    assert hashlib.sha256((tmp_path / '3.jpg').read_bytes()).hexdigest() in hashes


def bracket_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Repo, cx.Ctx]:
    world = Repo()
    world.running_polls = 24
    ctx = repo_ctx(world, tmp_path, job_seconds=500)
    seen: list[str] = []

    def upload(
        api: Any, files: list[tuple[str, Path]], source: str
    ) -> dict[str, tuple[str | None, str | None]]:
        seen.append(files[0][0])
        return {files[0][0]: (f'img-{len(seen)}', None)}

    monkeypatch.setattr(rows_repo, 'ingest_files', upload)
    world.run_extra = {'db_snapshot': 'dbsnap', 'files_snapshots': ['f1', 'f2'], 'note': 'x'}
    return world, ctx


def expected_shas(tmp_path: Path, count: int) -> list[str]:
    folder = tmp_path / 'bracket'
    folder.mkdir(parents=True, exist_ok=True)
    return [rows_repo.tiny_jpeg(folder / f'b{i:05d}.jpg', i) for i in range(1, count + 1)]


def run_bracket(
    world: Repo, ctx: cx.Ctx, tmp_path: Path, *, drop: set[str], unreported: bool
) -> dict[str, str]:
    shas = expected_shas(tmp_path, 24)
    erased = {shas[i - 1] for i in range(1, 25) if i % rows_repo.ERASE_EVERY == 0}
    world.dump_text = (
        'COPY public.photos (photo_key, content_sha256, storage_key) FROM stdin;\n'
        + ''.join(f'{i}\t{s}\tk{i}\n' for i, s in enumerate(shas))
        + '\\.\n'
    )
    present = set(shas) - drop
    world.listing = '\n'.join(
        json.dumps({'path': f'/data/store/projects/p/originals/aa/{s}', 'type': 'file'})
        for s in present
    )
    if not unreported:
        world.run_extra['note'] = ' '.join(sorted(erased & drop))
    return {v['bar']: v['verdict'] for v in rows_repo.row_bracket(ctx)}


def test_every_uploaded_key_in_the_dump_is_in_a_file_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, ctx = bracket_world(tmp_path, monkeypatch)
    assert set(run_bracket(world, ctx, tmp_path, drop=set(), unreported=False).values()) == {'pass'}


def test_a_key_missing_from_both_passes_fails_unless_it_was_erased_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, ctx = bracket_world(tmp_path, monkeypatch)
    shas = expected_shas(tmp_path, 24)
    got = run_bracket(
        world, ctx, tmp_path, drop={shas[0]}, unreported=False
    )  # an ordinary key lost
    assert got['bracket_dump_keys_missing_from_files'] == 'fail'


def test_an_erased_key_missing_from_the_files_must_be_named_by_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, ctx = bracket_world(tmp_path, monkeypatch)
    erased = expected_shas(tmp_path, 24)[rows_repo.ERASE_EVERY - 1]
    named = run_bracket(world, ctx, tmp_path, drop={erased}, unreported=False)
    assert (
        named['bracket_dump_keys_missing_from_files'],
        named['bracket_erased_keys_not_named'],
    ) == ('pass', 'pass')
    world2, ctx2 = bracket_world(tmp_path, monkeypatch)
    silent = run_bracket(world2, ctx2, tmp_path, drop={erased}, unreported=True)
    assert silent['bracket_erased_keys_not_named'] == 'fail'


def bucket_ctx(
    world: Repo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, named: bool
) -> cx.Ctx:
    ctx = repo_ctx(world, tmp_path, bucket_rm_cmd='rm-object {key}')
    world.verified_after_flip = '2026-11-30T03:00:00Z'
    deleted: list[str] = []
    original_run = ctx.stack.run

    def run(argv: Sequence[str], timeout: float) -> stk.Result:
        if argv[0] == 'rm-object':
            deleted.append(argv[1])
            world.run_extra['note'] = argv[1] if named else ''
            return stk.Result(0)
        return original_run(argv, timeout)

    ctx.stack.run = run
    return ctx


def test_the_bucket_row_passes_when_verify_passes_and_names_the_deleted_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = Repo()
    original_sql = world.sql
    world.sql = lambda sql: 'store/k1' if 'storage_key' in sql else original_sql(sql)  # type: ignore[method-assign]
    ctx = bucket_ctx(world, tmp_path, monkeypatch, named=True)
    got = {v['bar']: v['verdict'] for v in rows_repo.row_bucket(ctx)}
    assert set(got.values()) == {'pass'}


def test_the_bucket_row_fails_when_the_deleted_key_is_not_named_or_verify_was_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = Repo()
    original_sql = world.sql
    world.sql = lambda sql: 'store/k1' if 'storage_key' in sql else original_sql(sql)  # type: ignore[method-assign]
    ctx = bucket_ctx(world, tmp_path, monkeypatch, named=False)
    assert rows_repo_failed(rows_repo.row_bucket(ctx)) == {'bucket_deleted_key_not_named'}
    world.verified_after_flip = None
    ctx = bucket_ctx(world, tmp_path, monkeypatch, named=True)
    world.verified_after_flip = None
    assert 'bucket_manifest_keys_missing' in rows_repo_failed(rows_repo.row_bucket(ctx))


def rows_repo_failed(rows: list[dict[str, Any]]) -> set[str]:
    return {v['bar'] for v in rows if v['verdict'] == 'fail'}


def test_the_bucket_row_needs_its_delete_command(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        rows_repo.row_bucket(repo_ctx(Repo(), tmp_path))
