"""Chapter 11 evaluation kit (lane EK11): the bars, the project guard, the report and every row against fakes.

Every expected value is written out by hand here, never taken from the code under test. Nothing needs docker, a
database, a GPU or a network: the stack is a scripted command runner and the API a recorded-route stand-in
(``tests/scripts/_backup_eval_fakes.py``).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import backup_eval as kit
from scripts.bench._eval_api import EXIT_PRECONDITION, exit_code
from scripts.bench._eval_run_ch9 import UnregisteredBarError, score
from scripts.bench._eval_sets_ch9 import WorkTree
from scripts.bench.backup_eval_rows import (
    apple_sample,
    bars,
    context as cx,
    probe,
    rows_apple,
    rows_crash,
    rows_repo,
    rows_restore,
    snapshot,
    stack as stk,
    wire,
)
from tests.scripts._backup_eval_fakes import (
    BRACKET_TOTAL,
    CREATED_ALBUM,
    GROUPS,
    LIVE,
    MAINT,
    ORIGINAL_NAMES,
    PHOTOS_COPY,
    POINT,
    TRUTH,
    AppleWorld,
    CrashWatch,
    FakeClock,
    FakeRunner,
    Repo,
    Rollback,
    StubProbe,
    World,
    apple_ctx,
    bracket_world,
    bucket_ctx,
    clean_step,
    crash_world,
    expected_shas,
    good_ticks,
    make_ctx,
    make_stack,
    planted,
    repo_ctx,
    rollback_verdicts,
    row_verdicts,
    rows_repo_failed,
    run_bracket,
    state,
    targets_ctx,
    tick,
    watch_ctx,
    xid_papi,
)
from tests.scripts._completeness_fakes import FakeApi


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path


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
        'roundtrip_folded_summary_differences': (0.0, 'upper', 11),
        'rollback_folded_summary_differences': (0.0, 'upper', 11),
        'undo_folded_summary_differences': (0.0, 'upper', 11),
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


def test_count_sql_names_every_table_once() -> None:
    assert (
        snapshot.count_sql([('public', 'a'), ('public', 'b')])
        == 'SELECT \'a\', count(*) FROM "public"."a" UNION ALL '
        'SELECT \'b\', count(*) FROM "public"."b"'
    )


def test_the_count_covers_every_schema_the_app_owns_and_keys_as_the_manifest_does() -> None:
    from src.db import roles, vector_ddl

    assert set(snapshot.APP_SCHEMAS) == {'public', vector_ddl.SCHEMA, roles.TEXT_SCHEMA}
    for schema in snapshot.APP_SCHEMAS:
        assert f"'{schema}'" in snapshot.TABLES_SQL
    sql = snapshot.count_sql([('public', 'a'), ('vec', 'b'), ('txt', 'c')])
    assert 'SELECT \'a\', count(*) FROM "public"."a"' in sql
    assert 'SELECT \'vec.b\', count(*) FROM "vec"."b"' in sql
    assert 'SELECT \'txt.c\', count(*) FROM "txt"."c"' in sql


def test_the_restore_writes_job_attempts_and_worker_capabilities_too() -> None:
    assert {'job_attempts', 'worker_capabilities'} <= set(snapshot.RESTORE_WRITES)


def test_a_gpu_lease_is_runtime_state_the_restore_ends_not_the_persons_data() -> None:
    assert 'gpu_reservations' in snapshot.RESTORE_WRITES


def test_the_compacted_tables_are_the_deltas_and_every_base_table_of_the_compactor() -> None:
    from src.db.repos.sum_cluster_sql import CARD_TABLE, CLUSTER_SUMMARIES
    from src.db.repos.sum_compact import SPECS

    assert set(snapshot.COMPACTED) == (
        {'sum_deltas', CARD_TABLE} | {s.table for s in SPECS} | {c.table for c in CLUSTER_SUMMARIES}
    )
    assert set(snapshot.COUNT_IGNORE) == set(snapshot.RESTORE_WRITES) | set(snapshot.COMPACTED)


def test_a_moved_count_of_a_compacted_table_is_no_count_difference() -> None:
    want = {'claims': 4, 'sum_deltas': 9, 'sum_timeline': 3, 'gpu_reservations': 1}
    got = {'claims': 4, 'sum_deltas': 0, 'sum_timeline': 5, 'gpu_reservations': 0}
    assert snapshot.differences(want, got, snapshot.COUNT_IGNORE) == []
    assert snapshot.differences(want, {**got, 'claims': 5}, snapshot.COUNT_IGNORE) == ['claims']


def test_a_library_without_a_projects_folder_has_no_originals_not_an_error() -> None:
    cmd = snapshot.ORIGINALS_FIND.format(root='/nonexistent-root')
    done = subprocess.run(['sh', '-c', cmd], capture_output=True, text=True, check=False)
    assert (done.returncode, done.stdout) == (0, '')


def test_the_hash_ignores_row_order_and_the_volatile_columns() -> None:
    sql = snapshot.hash_sql('entities', "kind = 'album'", ['created_at', 'entity_key'])
    assert "to_jsonb(t) - ARRAY['created_at', 'entity_key']::text[]" in sql
    assert "string_agg(h, '' ORDER BY h)" in sql
    assert 'FROM "entities" t WHERE kind = \'album\'' in sql
    assert 'WHERE' not in snapshot.hash_sql('claims', '', [])
    assert snapshot.quote_ident('we"ird') == '"we""ird"'


def folded_view(view: str) -> snapshot.FoldedView:
    return next(v for v in snapshot.FOLDED_VIEWS if v.view == view)


def test_the_folded_hash_sums_the_pending_deltas_into_their_keys_and_is_order_free() -> None:
    sql = snapshot.folded_sql(folded_view('photo_counts_now'))
    assert 'FROM "photo_counts_now" GROUP BY "project_id", "photo_key" HAVING ' in sql
    for measure in ('n', 'labeled', 'validated', 'unlabeled', 'in_holdout'):
        assert f'sum("{measure}")::bigint AS "{measure}"' in sql
        assert f'sum("{measure}") <> 0' in sql
    assert "string_agg(h, '' ORDER BY h)" in sql
    assert 'md5(to_jsonb(f)::text) AS h' in sql
    assert '"class_validated", "excluded", "holdout"' in snapshot.folded_sql(
        folded_view('sum_items_now')
    )


def test_the_cluster_views_fold_by_partition_cluster_and_detector_and_leave_out_a_max_and_a_float() -> (
    None
):
    sql = snapshot.folded_sql(folded_view('sum_cluster_now'))
    assert (
        'GROUP BY "partition_id", "project_id", "cluster_uid", "detector_class_name" HAVING ' in sql
    )
    assert 'sum("conf_n_live")::bigint AS "conf_n_live"' in sql
    assert 'max_updated_live' not in sql  # a time column: left out like the kit's volatile columns
    assert (
        'conf_sum_live' not in sql
    )  # a float sum differs in the last bit between folded and raw rows
    assert '"run_id", "group_id"' in snapshot.folded_sql(folded_view('sum_cluster_dup_now'))


def test_the_folded_totals_are_read_one_hash_per_summary_view(tmp_path: Path) -> None:
    from src.db.repos.sum_cluster_sql import CLUSTER_SUMMARIES
    from src.db.repos.sum_compact import SPECS

    world = World()
    got = snapshot.take_folded(world.ctx(tmp_path).stack)
    assert got == world.live['folded']
    assert set(got) == {s.view for s in SPECS} | {c.view for c in CLUSTER_SUMMARIES}
    assert len(got) == bars.MIN_SUMMARIES == 11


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
    assert record.folded == world.live['folded']
    assert record.originals == world.live['originals']
    assert set(record.person_hashes) == set(snapshot.PERSON_GROUPS) == set(GROUPS)


def test_a_runs_snapshots_are_read_from_the_table_not_the_wire(tmp_path: Path) -> None:
    world = Repo()
    stack = world.ctx(tmp_path).stack
    run_id = str(world.run_row('t-local')['run_id'])
    assert cx.run_snapshots(stack, run_id) == ('dbsnap', ['f1', 'f2'])
    world.files_snapshots = []
    assert cx.run_snapshots(stack, run_id) == ('dbsnap', [])
    assert 'db_snapshot' not in world.run_row('t-local')
    with pytest.raises(ValueError, match='badly formed'):
        cx.run_snapshots(stack, "x'; DROP TABLE backup_runs; --")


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
        ('roundtrip_folded_summary_differences', 'pass'),
        ('roundtrip_person_table_hash_differences', 'pass'),
        ('roundtrip_original_hash_differences', 'pass'),
        ('roundtrip_walk_failures', 'pass'),
        ('roundtrip_readable_tree_differences', 'pass'),
    ]
    verbs = [c[4] for c in world.calls if c[:3] == ['docker', 'compose', '-p']]
    assert verbs.index('down') < verbs.index('up')
    assert world.calls.index(['walk.sh', '--go']) > verbs.index('up')
    cli = next(c for c in world.calls if c[0] == 'env' and c[3:5] == ['backup', 'restore'])
    assert cli == [
        'env', 'COMPOSE_PROJECT_NAME=op-test', str(tmp_path / 'openprocessor'), 'backup', 'restore', 'latest',
        '--offline', '--fresh', '--target', 'local', '--yes',
    ]  # fmt: skip


@pytest.mark.parametrize(
    ('bar', 'change'),
    [
        ('roundtrip_table_count_differences', lambda lib: lib['counts'].update(claims=99)),
        (
            'roundtrip_folded_summary_differences',
            lambda lib: lib['folded'].update(sum_timeline_now='other'),
        ),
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


def test_orphan_files_no_row_names_are_information_not_original_differences(
    tmp_path: Path,
) -> None:
    world = World()
    world.live['originals']['orphan1'] = (
        'e' * 64
    )  # on disk, named by no row (a rolled-back run's leftover)
    world.live['named'] = list(ORIGINAL_NAMES)
    world.tamper = lambda lib: lib['originals'].pop(
        'orphan1'
    )  # the restore brings back only what a row names
    got = {
        v['bar']: v
        for v in rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
    }
    row = got['roundtrip_original_hash_differences']
    assert (row['verdict'], row['k'], row['n']) == ('pass', 0, 3)
    assert (row['orphans_before'], row['orphans_after']) == (1, 0)


def test_a_named_original_missing_after_the_restore_is_a_difference(tmp_path: Path) -> None:
    got = planted(lambda lib: lib['originals'].pop('bb22'), 'roundtrip_original_hash_differences')(
        tmp_path
    )
    assert [(v['bar'], v['k']) for v in got if v['verdict'] == 'fail'] == [
        ('roundtrip_original_hash_differences', 1)
    ]


def test_what_the_restore_itself_writes_is_not_a_difference(tmp_path: Path) -> None:
    def restore_writes(lib: dict[str, Any]) -> None:
        lib['counts'].update(
            backup_runs=50, events=0, jobs=70, gpu_reservations=0, sum_deltas=0, sum_timeline=99
        )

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


@pytest.fixture
def stub_probe(monkeypatch: pytest.MonkeyPatch) -> type[StubProbe]:
    monkeypatch.setattr(rows_restore.probing, 'Probe', StubProbe)
    StubProbe.ticks = good_ticks()
    return StubProbe


def test_a_clean_rollback_passes_every_bar(stub_probe: type[StubProbe], tmp_path: Path) -> None:
    world = Rollback()
    world.live['counts']['photos'] += (
        7  # what the person did after the backup: the restore takes it away
    )
    got = rollback_verdicts(world, tmp_path)
    assert set(got.values()) == {'pass'}
    assert len(got) == 8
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
            'rollback_folded_summary_differences',
            lambda w: setattr(w, 'tamper', lambda lib: lib['folded'].update(sum_items_now='x')),
        ),
        (
            'rollback_photos_still_trashed',
            lambda w: setattr(w, 'trash_after', ['img-03', 'img-04']),
        ),
        (
            'rollback_album_still_present',
            lambda w: setattr(w, 'albums_after', [CREATED_ALBUM]),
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


def test_the_training_run_is_running_when_the_restore_point_is_taken(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    # a run started after the point has no row in the restored database: only one running at the point is
    # `interrupted` by the restore (src/services/backup/post_restore.py)
    world = Rollback()
    rows_restore.row_rollback(world.ctx(tmp_path))
    assert world.events.index('train_start') < world.events.index('train_running')
    assert world.events.index('train_running') < world.events.index('backup')


def test_a_training_run_that_ended_before_the_point_was_taken_is_not_a_measure(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    world.train_ends_at_backup = True
    with pytest.raises(stk.StackError, match='ended before the backup point'):
        rows_restore.row_rollback(world.ctx(tmp_path))


def test_a_training_run_that_never_starts_ends_at_the_bound(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    world.train_phase = 'queued'
    with pytest.raises(stk.StackError, match='training run to start'):
        rows_restore.row_rollback(world.ctx(tmp_path, job_seconds=30))
    assert 'backup' not in world.events


def test_a_training_run_that_failed_to_start_is_not_a_measure(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    world.train_phase = 'failed'
    with pytest.raises(stk.StackError, match='ended failed'):
        rows_restore.row_rollback(world.ctx(tmp_path))


def export_posts(ctx: Any) -> list[Any]:
    return [b for m, p, b in ctx.papi.calls if m == 'POST' and p == wire.EXPORT_YOLO]


def test_rollback_makes_the_workspace_export_when_the_install_has_none(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    world.exports = []  # `down -v` wiped the derived exports
    ctx = world.ctx(tmp_path)
    rows_restore.row_rollback(ctx)
    assert export_posts(ctx) == [{}]
    paths = [p for m, p, _ in ctx.papi.calls if m == 'POST']
    assert paths.index(wire.EXPORT_YOLO) < paths.index(wire.TRAIN_START)


def test_rollback_keeps_an_export_that_exists(stub_probe: type[StubProbe], tmp_path: Path) -> None:
    ctx = Rollback().ctx(tmp_path)
    rows_restore.row_rollback(ctx)
    assert export_posts(ctx) == []


def test_an_export_the_workspace_cannot_make_is_a_precondition_naming_it(
    stub_probe: type[StubProbe], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    world = Rollback()
    world.exports, world.export_refused = [], True
    with pytest.raises(SystemExit) as exc:
        rows_restore.row_rollback(world.ctx(tmp_path))
    assert exc.value.code == EXIT_PRECONDITION
    assert 'export' in capsys.readouterr().err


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
        ('undo_folded_summary_differences', 'pass'),
        ('undo_kept_databases_left_after_discard', 'pass'),
    ]
    assert world.restores == 2


def test_rollback_compares_summaries_with_the_point_and_undo_with_the_state_before_the_restore(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    world.trash_moves_summaries = True  # the person's changes after the point move the summaries
    ctx = world.ctx(tmp_path, train_gpu='1')
    got = {v['bar']: v for v in rows_restore.row_rollback(ctx)}
    assert got['rollback_folded_summary_differences']['verdict'] == 'pass'
    undone = {v['bar']: v for v in rows_restore.row_undo(ctx)}
    assert undone['undo_folded_summary_differences']['verdict'] == 'pass'


def test_an_album_an_earlier_run_left_under_the_same_title_is_not_this_runs_album(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()
    world.albums_after = ['album-of-an-earlier-run']
    verdicts = rollback_verdicts(world, tmp_path)
    assert verdicts['rollback_album_still_present'] == 'pass'


def test_a_wrong_count_after_undo_and_a_kept_database_after_discard_fail(
    stub_probe: type[StubProbe], tmp_path: Path
) -> None:
    world = Rollback()

    def wrong_after_undo(lib: dict[str, Any]) -> None:
        lib['counts'].update(photos=1)
        lib['folded'].update(sum_box_now='other')

    world.tamper_undo = wrong_after_undo  # type: ignore[method-assign]
    world.kept_dbs = ['openprocessor_before_20261130']
    ctx = world.ctx(tmp_path)
    rows_restore.row_rollback(ctx)
    assert {v['bar']: v['verdict'] for v in rows_restore.row_undo(ctx)} == {
        'undo_count_differences': 'fail',
        'undo_folded_summary_differences': 'fail',
        'undo_kept_databases_left_after_discard': 'fail',
    }


def maintenance_answer(status: int, error: str) -> httpx.HTTPStatusError:
    request = httpx.Request('GET', 'http://front/curation/backup')
    return httpx.HTTPStatusError(
        'answer',
        request=request,
        response=httpx.Response(status, json={'error': error}, request=request),
    )


def settle_api(world: Rollback, failures: list[httpx.HTTPStatusError]) -> Any:
    """An api whose overview fails with ``failures`` in turn, then serves the kept database."""
    api = FakeApi()
    pending = list(failures)

    def overview(_params: Any) -> dict[str, Any]:
        if pending:
            raise pending.pop(0)
        return world.overview()

    api.on('GET', wire.BACKUP, overview)
    api.on('GET', wire.MAINTENANCE, lambda _p: {'level': 'off'})
    return api


def test_settle_waits_through_the_maintenance_503_of_the_overview(tmp_path: Path) -> None:
    world = Rollback()
    world.kept = True
    ctx = world.ctx(tmp_path)
    ctx.api = settle_api(world, [maintenance_answer(503, wire.MAINTENANCE_ERROR)] * 3)
    rows_restore.settle(ctx)
    assert len(ctx.api.paths('GET')) >= 4  # three refused overviews, then the served one


@pytest.mark.parametrize(('status', 'error'), [(503, 'busy'), (500, wire.MAINTENANCE_ERROR)])
def test_settle_still_raises_on_any_other_failure_of_the_overview(
    status: int, error: str, tmp_path: Path
) -> None:
    world = Rollback()
    world.kept = True
    ctx = world.ctx(tmp_path)
    ctx.api = settle_api(world, [maintenance_answer(status, error)])
    with pytest.raises(httpx.HTTPStatusError):
        rows_restore.settle(ctx)


def test_settle_through_maintenance_ends_at_its_bound(tmp_path: Path) -> None:
    world = Rollback()
    ctx = world.ctx(tmp_path, restore_seconds=10)
    ctx.api = settle_api(world, [maintenance_answer(503, wire.MAINTENANCE_ERROR)] * 100)
    with pytest.raises(stk.StackError, match='the swap to settle'):
        rows_restore.settle(ctx)


def test_undo_without_a_rollback_in_the_same_run_is_refused(tmp_path: Path) -> None:
    # a refusal that is a missed bar of the row (a run error), not an exit before the report
    with pytest.raises(stk.StackError, match='rollback row'):
        rows_restore.row_undo(Rollback().ctx(tmp_path))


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


def test_the_worker_is_killed_once_at_the_step_and_the_watch_runs_until_the_journal_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [state(0), state(1), state(1), state(2), state(2), state(3), None, None]
    watch = CrashWatch(files, [LIVE, LIVE, LIVE, LIVE])
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert watch.kills == 1
    assert got == {'polls': 4, 'violations': 0, 'off_open': 0, 'killed_at_step': 1, 'finished': 1}


def test_no_maintenance_file_yet_is_not_the_end_of_the_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [None, None, None, None, state(0), state(1), state(2), state(2), state(3), None, None]
    watch = CrashWatch(files, [LIVE] * 8)
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert watch.kills == 1
    assert (got['killed_at_step'], got['finished']) == (1, 1)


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


def test_a_second_run_on_the_same_library_adds_a_keyword_no_photo_carries_yet(
    tmp_path: Path,
) -> None:
    taken: set[str] = set()
    keywords = []
    for stamp in (1_000_000, 1_000_001):
        ctx = make_ctx(
            make_stack(tmp_path),
            tmp_path,
            papi=xid_papi(40, [[12]], taken),
            xid_tick_seconds=600,
        )
        ctx.run_stamp = stamp
        got = rows_crash.row_xid(ctx)
        assert [v['verdict'] for v in got] == ['pass']
        keywords.append(got[0]['keyword'])
    assert len(set(keywords)) == 2
    assert all(k.startswith('ek11-restored-') for k in keywords)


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


def test_the_sha_column_is_read_from_the_copy_block_of_the_table() -> None:
    assert rows_repo.parse_copy_column(PHOTOS_COPY, 'photos', 'content_sha256') == {'aaa', 'bbb'}
    assert rows_repo.parse_copy_column('nothing here', 'photos', 'content_sha256') == set()


def test_a_bytea_column_is_read_as_the_plain_hex_the_uploads_are_keyed_by() -> None:
    sha = 'ab' * 32
    # pg_restore prints bytea in hex format (`\\x<hex>`, PostgreSQL docs "Binary Data Types") and the COPY text
    # format doubles the backslash, so the line holds two backslashes
    dump = (
        'COPY public.photos (photo_key, content_sha256, storage_key) FROM stdin;\n'
        f'1\t\\\\x{sha.upper()}\tk1\n2\t\\x{"cd" * 32}\tk2\n3\tplain\tk3\n\\.\n'
    )
    assert rows_repo.parse_copy_column(dump, 'photos', 'content_sha256') == {
        sha,
        'cd' * 32,
        'plain',
    }
    assert '\\\\x' in dump.splitlines()[1]


def test_a_run_uploads_pixels_no_earlier_run_uploaded(tmp_path: Path) -> None:
    first = Rollback().ctx(tmp_path)
    second = Rollback().ctx(tmp_path)
    second.run_stamp = first.run_stamp + 1
    seeds = {rows_repo.upload_seed(c, n) for c in (first, second) for n in range(1, 1500)}
    assert len(seeds) == 2 * 1499  # a run's uploads never reach the next run's
    hashes = {rows_repo.tiny_jpeg(tmp_path / f'{seed}.jpg', seed) for seed in sorted(seeds)[::5]}
    assert len(hashes) == len(sorted(seeds)[::5])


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


def test_every_uploaded_key_in_the_dump_is_in_a_file_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, ctx = bracket_world(tmp_path, monkeypatch)
    assert set(run_bracket(world, ctx, tmp_path, drop=set(), unreported=False).values()) == {'pass'}
    # every erase confirmed the count the dry run gave (photos + videos + tracks), never an empty body
    assert world.confirmed
    assert set(world.confirmed) == {3}


def test_writes_begin_before_the_backup_is_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, ctx = bracket_world(tmp_path, monkeypatch)
    run_bracket(world, ctx, tmp_path, drop=set(), unreported=False)
    assert world.events[: rows_repo.BRACKET_LEAD] == ['upload'] * rows_repo.BRACKET_LEAD
    assert world.events[rows_repo.BRACKET_LEAD] == 'backup'


def test_a_backup_that_ends_at_once_is_still_judged_on_the_writes_made_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, ctx = bracket_world(tmp_path, monkeypatch)
    world.running_polls = 0  # the job is done at its first look: nothing is uploaded while it runs
    got = run_bracket(
        world, ctx, tmp_path, drop=set(), unreported=False, total=rows_repo.BRACKET_LEAD
    )
    assert got['bracket_dump_keys_missing_from_files'] == 'pass'  # judged, not "too few"


def test_the_writes_go_on_until_the_job_says_the_dump_is_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, ctx = bracket_world(tmp_path, monkeypatch)
    world.running_polls = 10  # the job still reads `running` at the tenth look ...
    world.finishing_after = 10  # ... where its progress already says the dump is done
    run_bracket(
        world, ctx, tmp_path, drop=set(), unreported=False, total=rows_repo.BRACKET_LEAD + 9
    )
    assert world.events.count('upload') == rows_repo.BRACKET_LEAD + 9


def test_a_key_missing_from_both_passes_fails_unless_it_was_erased_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, ctx = bracket_world(tmp_path, monkeypatch)
    shas = expected_shas(tmp_path, BRACKET_TOTAL)
    got = run_bracket(
        world, ctx, tmp_path, drop={shas[0]}, unreported=False
    )  # an ordinary key lost
    assert got['bracket_dump_keys_missing_from_files'] == 'fail'


def test_an_erased_key_missing_from_the_files_must_be_named_by_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, ctx = bracket_world(tmp_path, monkeypatch)
    erased = expected_shas(tmp_path, BRACKET_TOTAL)[
        rows_repo.BRACKET_LEAD + rows_repo.ERASE_EVERY - 1
    ]
    named = run_bracket(world, ctx, tmp_path, drop={erased}, unreported=False)
    assert (
        named['bracket_dump_keys_missing_from_files'],
        named['bracket_erased_keys_not_named'],
    ) == ('pass', 'pass')
    world2, ctx2 = bracket_world(tmp_path, monkeypatch)
    silent = run_bracket(world2, ctx2, tmp_path, drop={erased}, unreported=True)
    assert silent['bracket_erased_keys_not_named'] == 'fail'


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


def test_the_bucket_row_needs_its_delete_command(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        rows_repo.row_bucket(repo_ctx(Repo(), tmp_path))


def test_the_details_file_has_the_columns_and_the_time_as_the_export_writes_it() -> None:
    rows = list(
        csv.DictReader(io.StringIO(apple_sample.details_csv(TRUTH, {'a.jpg': 'c1', 'b.jpg': 'c2'})))
    )
    assert list(rows[0]) == list(apple_sample.DETAIL_COLUMNS)
    assert (rows[0]['imgName'], rows[0]['favorite'], rows[1]['favorite']) == ('a.jpg', 'yes', 'no')
    assert rows[0]['originalCreationDate'] == 'Monday January 01,2018 08:00 AM GMT'
    assert rows[1]['originalCreationDate'] == 'Thursday July 04,2019 03:30 PM GMT'


def test_an_album_file_lists_its_photos_by_name() -> None:
    assert apple_sample.album_csv(['a.jpg', 'c.jpg']) == 'imgName\na.jpg\nc.jpg\n'


def test_the_sample_is_written_where_the_data_copy_keeps_each_thing(tmp_path: Path) -> None:
    photos = []
    for name in [f'p{i:02d}.jpg' for i in range(12)]:
        (tmp_path / 'src').mkdir(exist_ok=True)
        (tmp_path / 'src' / name).write_bytes(name.encode() * 10)
        photos.append(tmp_path / 'src' / name)
    truth = apple_sample.make_apple_sample(WorkTree(tmp_path / 'work'), photos, seed=1)
    part = tmp_path / 'work' / 'apple' / apple_sample.PART_FOLDER
    assert sorted(p.name for p in (part / apple_sample.PHOTOS_FOLDER).glob('*.jpg')) == [
        f'p{i:02d}.jpg' for i in range(12)
    ]
    details = list(
        csv.DictReader((part / apple_sample.PHOTOS_FOLDER / apple_sample.DETAILS_FILE).open())
    )
    assert [r['imgName'] for r in details] == [f'p{i:02d}.jpg' for i in range(12)]
    for album in {a for t in truth.values() for a in t['albums']}:
        listed = (part / apple_sample.ALBUMS_FOLDER / f'{album}.csv').read_text().split()[1:]
        assert listed == [n for n, t in truth.items() if album in t['albums']]
    assert {bool(t['description']) for t in truth.values()} == {
        True,
        False,
    }  # both kinds are in the sample
    for name, t in truth.items():
        mac = tmp_path / 'work' / apple_sample.MAC_FOLDER
        found = list(mac.glob(f'*/{name}.xmp'))
        assert bool(found) == bool(t['description'])
        assert {f.parent.name for f in found} == (
            set(t['albums'] or [apple_sample.UNFILED_FOLDER]) if t['description'] else set()
        )
        assert not (part / apple_sample.PHOTOS_FOLDER / f'{name}.xmp').exists()


def test_the_apple_row_needs_three_hundred_public_photos(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        rows_apple.public_photos(None)
    (tmp_path / 'few.jpg').write_bytes(b'x')
    with pytest.raises(SystemExit):
        rows_apple.public_photos(tmp_path)


def test_the_apple_row_passes_when_the_script_imports_the_truth_and_a_second_run_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = AppleWorld(tmp_path)
    got = rows_apple.row_apple(apple_ctx(world, tmp_path, monkeypatch))
    assert {v['bar']: v['verdict'] for v in got} == {
        'apple_capture_times_match': 'pass',
        'apple_albums_match': 'pass',
        'apple_favourites_match': 'pass',
        'apple_descriptions_match': 'pass',
        'apple_second_run_writes': 'pass',
    }
    assert world.runs == 2


def test_a_wrong_field_and_a_second_run_that_writes_fail_their_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = AppleWorld(tmp_path)

    def spoil(details: dict[str, dict[str, Any]]) -> None:
        for key in sorted(details)[:30]:  # a tenth of the photos lose their time
            details[key]['capture']['taken_local'] = '1999-01-01T00:00:00'

    world.after_first = spoil
    got = {
        v['bar']: v['verdict']
        for v in rows_apple.row_apple(apple_ctx(world, tmp_path, monkeypatch))
    }
    assert got['apple_capture_times_match'] == 'fail'
    assert got['apple_albums_match'] == 'pass'
    world2 = AppleWorld(tmp_path / 'again')
    world2.after_second = lambda details: details['id-p001'].update(
        caption='written by the second run'
    )
    got2 = {
        v['bar']: v['verdict']
        for v in rows_apple.row_apple(apple_ctx(world2, tmp_path / 'again', monkeypatch))
    }
    assert got2['apple_second_run_writes'] == 'fail'


def test_the_store_root_the_kit_reads_is_where_the_compose_file_mounts_the_store() -> None:
    import pathlib

    import yaml

    compose = yaml.safe_load(
        (pathlib.Path(__file__).resolve().parents[2] / 'docker-compose.yml').read_text()
    )['services']
    for service in (wire.API_SERVICE, wire.WORKER_SERVICE):
        mounted = {
            v.split(':')[1]
            for v in compose[service]['volumes']
            if isinstance(v, str) and v.startswith('openprocessor-store:')
        }
        assert wire.STORE_ROOT_IN_STACK in mounted, service


def test_roundtrip_stops_the_api_before_the_offline_restore_the_cli_refuses_while_it_answers(
    tmp_path: Path,
) -> None:
    world = World()
    rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))

    def at(match: Callable[[list[str]], bool]) -> int:
        return next(i for i, c in enumerate(world.calls) if match(c))

    def compose_verb(call: list[str], *verb: str) -> bool:
        return call[:3] == ['docker', 'compose', '-p'] and call[4 : 4 + len(verb)] == list(verb)

    up = at(lambda c: compose_verb(c, 'up'))
    stop = at(lambda c: compose_verb(c, 'stop', wire.API_SERVICE))
    restore = at(lambda c: c[0] == 'env' and 'restore' in c)
    assert up < stop < restore


def test_a_rollback_that_raised_does_not_stop_the_run_before_the_report(tmp_path: Path) -> None:
    def rollback_fails(_ctx: Any) -> list[dict[str, Any]]:
        raise stk.StackError('the backup of target local ended failed')

    ctx = make_ctx(make_stack(tmp_path), tmp_path)
    funcs = {'rollback': rollback_fails, 'undo': rows_restore.row_undo}
    verdicts = kit.run_rows(ctx, ['rollback', 'undo'], funcs)
    assert {(v['row'], v['bar'], v['verdict']) for v in verdicts} == {
        ('rollback', 'rollback_ran', 'fail'),
        ('undo', 'undo_ran', 'fail'),
    }
    kit.write_report(tmp_path / 'report', verdicts)
    assert (tmp_path / 'report' / 'rows.jsonl').is_file()
