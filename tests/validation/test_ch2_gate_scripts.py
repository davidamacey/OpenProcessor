"""Offline tests of the pure parts of the chapter 2 gate scripts (scripts/validation/ch2_*)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'scripts' / 'validation'


def _load(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f'{name}.py')
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


seed = _load('ch2_seed_rows')
fold = _load('ch2_fold_ranges')
rebuild = _load('ch2_derived_rebuild')
load = _load('ch2_two_process_load')


def test_two_result_sets_that_differ_in_one_row_are_reported() -> None:
    diff = rebuild.classify([('2', 'b', 'x')])
    assert diff.changed == ['2']
    assert not diff.ok
    assert '2' in diff.render('item_state')
    assert rebuild.classify([]).ok


def test_rows_on_one_side_only_are_missing_or_extra() -> None:
    diff = rebuild.classify([('2', 'b', None), ('3', None, 'c')])
    assert (diff.missing, diff.extra, diff.changed) == (['2'], ['3'], [])


def test_lost_and_duplicated_claims_are_found() -> None:
    lost, duplicated = load.acked_missing(['a', 'b', 'c'], ['a', 'a', 'c'])
    assert (lost, duplicated) == (['b'], ['a'])


def test_every_process_draws_the_same_objects() -> None:
    orders = load.split_work(list(range(10)), 3, 1)
    assert all(sorted(o) == list(range(10)) for o in orders)
    assert orders[0] != orders[1]


def test_the_plan_marks_half_the_detectors_and_one_percent_excluded() -> None:
    plans = [seed.plan_item(i) for i in range(10_000)]
    assert sum(p.detector for p in plans) == 5_000
    assert sum(p.excluded for p in plans) == 100
    assert seed.read_plan_tests  # the list parser is the same module


def test_one_item_in_a_hundred_is_a_drawn_box_without_a_detection() -> None:
    """The object list's walk has a segment of the items without a detector confidence or class name
    (``test_item_reads.py`` reads it on its partial index); a seed where every item has a detection
    leaves that segment empty at gate size."""
    plans = [seed.plan_item(i) for i in range(10_000)]
    assert sum(p.drawn for p in plans) == 100
    assert all(p.human_class for p in plans if p.drawn)

    class _Conn:
        pass

    ctx = seed.SeedContext(_Conn(), uuid.uuid4(), 'gate-t', 200, 8, [])
    det, _opn, clm = seed.item_rows(ctx, 0, list(range(200)), list(range(1000, 1200)), (1, 2))
    assert sorted({d[2] for d in det} ^ set(range(1000, 1200))) == [1000, 1100]
    drawn = [c for c in clm if c[4] == 'item_drawn']
    assert len(drawn) == 2
    labelled = {c[3] for c in clm if c[4] == 'class_set'}
    assert all(c[3] in labelled for c in drawn)  # the drawing and its label are one operation


def test_photos_are_stored_in_time_order_and_the_last_one_is_newest() -> None:
    from datetime import UTC, datetime, timedelta

    newest = datetime(2026, 11, 22, tzinfo=UTC)
    stamps = [seed.photo_created_at(newest, 1_000, i) for i in range(1_000)]
    assert stamps == sorted(stamps)
    assert stamps[-1] == newest
    assert (newest - stamps[0]) == 999 * seed.PHOTO_SPACING
    assert (
        timedelta(days=14) / seed.PHOTO_SPACING < 0.01 * 1_000_000
    )  # the last 14 days: under 1 % of 1M


def test_one_item_in_ten_shares_the_photo_of_the_item_before_it() -> None:
    photos = list(range(100, 120))
    shared = seed.item_photos(0, photos)
    assert [i for i, (a, b) in enumerate(zip(photos, shared, strict=True)) if a != b] == [1, 11]
    assert shared[1] == photos[0]
    assert shared[11] == photos[10]
    assert (
        seed.item_photos(20, photos)[1] == photos[0]
    )  # a batch starts at a multiple of the period


CH4_PLAN_TESTS = SCRIPTS / 'ch4_plan_tests.txt'
CH5_PLAN_TESTS = SCRIPTS / 'ch5_plan_tests.txt'
CH8_PLAN_TESTS = SCRIPTS / 'ch8_plan_tests.txt'
CH9_PLAN_TESTS = SCRIPTS / 'ch9_plan_tests.txt'
CH10_PLAN_TESTS = SCRIPTS / 'ch10_plan_tests.txt'
CH11_PLAN_TESTS = SCRIPTS / 'ch11_plan_tests.txt'
CH12_PLAN_TESTS = SCRIPTS / 'ch12_plan_tests.txt'
CH13_PLAN_TESTS = SCRIPTS / 'ch13_plan_tests.txt'
CH14_PLAN_TESTS = SCRIPTS / 'ch14_plan_tests.txt'
CH15_PLAN_TESTS = SCRIPTS / 'ch15_plan_tests.txt'
CH16_PLAN_TESTS = SCRIPTS / 'ch16_plan_tests.txt'
CH18_PLAN_TESTS = SCRIPTS / 'ch18_plan_tests.txt'
# Plan tests of the repository query sites (plan 20 row G-R1) that build their own data, so they have no
# seeded mode and are not on ch2_plan_tests.txt. A lane that adds tests/db/test_<area>_site_plans.py lists it in
# site_plan_tests.txt, sorted: the assertion below fails while a module is on no list. A module that reads the
# seeded project (SEED_MARKERS) goes on ch2_plan_tests.txt instead.
SITE_PLAN_TESTS = SCRIPTS / 'site_plan_tests.txt'


def test_the_shipped_plan_list_is_valid() -> None:
    names = seed.read_plan_tests()
    assert 'tests/db/test_state_plans.py' in names
    # chapter 4's plan tests are on their own list (the gate of that chapter runs it), read the same way
    ch4 = seed.read_plan_tests(CH4_PLAN_TESTS)
    assert 'tests/db/test_library_index_plans.py' in ch4
    ch5 = seed.read_plan_tests(CH5_PLAN_TESTS)
    assert 'tests/db/test_library_advanced_plans.py' in ch5
    ch8 = seed.read_plan_tests(CH8_PLAN_TESTS)
    assert 'tests/db/test_memories8_plans.py' in ch8
    ch9 = seed.read_plan_tests(CH9_PLAN_TESTS)
    assert 'tests/db/test_folder_plans.py' in ch9
    ch10 = seed.read_plan_tests(CH10_PLAN_TESTS)
    assert 'tests/db/test_understand_plans.py' in ch10
    ch11 = seed.read_plan_tests(CH11_PLAN_TESTS)
    assert 'tests/db/test_backup_plans.py' in ch11
    ch12 = seed.read_plan_tests(CH12_PLAN_TESTS)
    assert 'tests/db/test_prints_plans.py' in ch12
    ch13 = seed.read_plan_tests(CH13_PLAN_TESTS)
    assert 'tests/db/test_accounts_plans.py' in ch13
    ch14 = seed.read_plan_tests(CH14_PLAN_TESTS)
    assert 'tests/db/test_video_plans.py' in ch14
    ch15 = seed.read_plan_tests(CH15_PLAN_TESTS)
    assert 'tests/db/test_sharing_plans.py' in ch15
    ch16 = seed.read_plan_tests(CH16_PLAN_TESTS)
    assert 'tests/db/test_phone_plans.py' in ch16
    # the knowledge graph's plan tests (places, holidays, groups, trips) are on their own list
    ch18 = seed.read_plan_tests(CH18_PLAN_TESTS)
    assert 'tests/db/test_graph_plans.py' in ch18
    site = seed.read_plan_tests(SITE_PLAN_TESTS)
    assert site == sorted(
        f'tests/db/{f.name}' for f in (ROOT / 'tests/db').glob('test_*_site_plans.py')
    )
    lists = [
        set(names),
        set(ch4),
        set(ch5),
        set(ch8),
        set(ch9),
        set(ch10),
        set(ch11),
        set(ch12),
        set(ch13),
        set(ch14),
        set(ch15),
        set(ch16),
        set(ch18),
        set(site),
    ]
    assert all(not a & b for i, a in enumerate(lists) for b in lists[i + 1 :])
    # every plan-test module is on a list a gate runs at size (a count would break each time a lane adds one)
    plan_modules = {f'tests/db/{f.name}' for f in (ROOT / 'tests/db').glob('test_*_plans.py')}
    listed = set().union(*lists)
    assert plan_modules <= listed, sorted(plan_modules - listed)
    assert not [n for n in listed if not (ROOT / n).is_file()]


NOT_AT_SCALE_TESTS = {
    'tests/db/test_state_plans.py': 'test_a_backlog_that_is_most_of_the_delta_log_is_still_read_by_the_primary_key',
    'tests/db/test_training_set_export_plans.py': 'test_the_analyser_lookup_reads_the_identity_index',
    'tests/db/test_field_presence_plans.py': (
        'test_a_project_without_the_fields_answers_false_from_the_same_probes'
    ),
    'tests/db/test_refresh_reads_plans.py': 'test_only_the_projects_own_recent_photos_count',
}


def _marks(path: str, name: str) -> list[str]:
    import ast

    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    (node,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    return [ast.unparse(d) for d in node.decorator_list]


@pytest.mark.parametrize(('path', 'name'), sorted(NOT_AT_SCALE_TESTS.items()))
def test_a_plan_test_that_builds_its_own_data_is_marked_not_at_scale_and_never_skipped(
    path: str, name: str
) -> None:
    """The gate seed is the data these tests would build, or a database they must not write to; a ``skipif``
    on the seed project reports them skipped, the marker lets the gate leave them out and every other
    ``-m db`` run keep them."""
    marks = _marks(path, name)
    assert 'pytest.mark.not_at_scale' in marks, marks
    assert not [m for m in marks if 'skip' in m], marks


def test_the_plans_part_selects_every_db_test_but_the_ones_marked_not_at_scale() -> None:
    gate = (SCRIPTS / 'ch2_gate.sh').read_text(encoding='utf-8')
    assert "-m 'db and not not_at_scale'" in gate


@pytest.mark.parametrize(
    'content',
    [
        'tests/db/a.py\n\ntests/db/b.py\n',
        'tests/db/a.py\ntests/db/a.py\n',
        'tests/x/a.py\n',
        'tests/db/../x.py\n',
    ],
)
def test_a_blank_duplicate_or_outside_line_is_refused(tmp_path: Path, content: str) -> None:
    path = tmp_path / 'list.txt'
    path.write_text(content)
    with pytest.raises(seed.GateScriptError):
        seed.read_plan_tests(path)


def test_a_missing_project_name_is_refused() -> None:
    for value in (None, '', '  '):
        with pytest.raises(seed.GateScriptError):
            seed.require_project(value)


@pytest.mark.parametrize(
    'script', ['ch2_seed_rows.py', 'ch2_derived_rebuild.py', 'ch2_two_process_load.py']
)
def test_every_script_prints_usage_and_refuses_a_missing_project(script: str) -> None:
    path = str(SCRIPTS / script)
    ok = subprocess.run(
        [sys.executable, path, '--help'], capture_output=True, text=True, timeout=60, check=False
    )
    assert ok.returncode == 0
    assert 'usage' in ok.stdout.lower()
    bad = subprocess.run(
        [sys.executable, path], capture_output=True, text=True, timeout=60, check=False
    )
    assert bad.returncode == 2


def _gate(
    *args: str, drop_env: tuple[str, ...] = (), **env_add: str
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in drop_env} | env_add
    return subprocess.run(
        ['bash', str(SCRIPTS / 'ch2_gate.sh'), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )


def test_the_gate_script_needs_a_project_and_knows_its_parts() -> None:
    assert _gate().returncode == 2
    bad = _gate('--project', 'p', '--only', 'nothing')
    assert bad.returncode == 2
    assert 'one of seed rebuild load plans' in bad.stderr
    assert _gate('--project', 'p', '--only', 'seed').returncode == 2  # no --rows
    assert _gate('--help').returncode == 0


def test_the_plans_part_needs_the_seeded_server() -> None:
    result = _gate('--project', 'p', '--only', 'plans', drop_env=('OP_TEST_DATABASE_URL',))
    assert result.returncode == 2
    assert 'OP_TEST_DATABASE_URL' in result.stderr


class _FakeConn:
    """Answers the digest's queries from canned rows and records the statements."""

    def __init__(self, tables: list[str]) -> None:
        self.tables = tables
        self.statements: list[str] = []
        self._rows: list = []

    def execute(self, statement: str, _params: object = None) -> _FakeConn:
        self.statements.append(statement)
        if 'embedding_spaces' in statement:
            self._rows = [(name,) for name in self.tables]
        else:
            self._rows = [(3, 7)]
        return self

    def fetchall(self) -> list:
        return self._rows

    def fetchone(self) -> tuple:
        return self._rows[0]


def test_the_vector_digest_reads_the_table_name_the_catalog_stores() -> None:
    import uuid

    conn = _FakeConn(['vec.v1_i_pe_core_v1'])
    digest = rebuild._vector_digest(conn, uuid.uuid4())
    assert digest == {'vec.v1_i_pe_core_v1': (3, 7)}
    names_query = conn.statements[0]
    assert 's.vector_table' in names_query
    assert "'vec.v'" not in names_query
    assert 'FROM vec.v1_i_pe_core_v1 t' in conn.statements[1]


def test_the_seed_adds_region_boxes_in_every_state_and_a_second_box_on_one_item_in_four() -> None:
    boxes = [seed.plan_boxes(n) for n in range(400)]
    assert all(b[0][0] == 'b0' for b in boxes)
    assert sum(len(b) == 2 for b in boxes) == 100
    states = {state for item in boxes for _id, state, _det in item}
    assert states == {'proposed', 'accepted', 'rejected', 'false_positive'}
    assert {det for item in boxes for _id, _state, det in item} == set(seed.BOX_DETECTORS)
    assert seed.seed_region_boxes in seed.SEED_FUNCTIONS


def test_the_seed_reads_one_box_in_five_and_one_line_in_three() -> None:
    assert sum(seed.plan_box_text(n) is not None for n in range(300)) == 60
    assert sum(seed.plan_line_text(n) is not None for n in range(300)) == 100
    assert seed.plan_line_text(3) == seed.plan_line_text(3).upper()  # a search token is upper case
    assert ' ' not in seed.plan_line_text(3)


def test_the_gate_runs_only_the_listed_files_that_read_the_seeded_project(tmp_path: Path) -> None:
    (tmp_path / 'reads.py').write_text("SEED = os.environ.get('OP_CH2_SEED_PROJECT')\n")
    (tmp_path / 'via_support.py').write_text('project = seeded_project(conn)\n')
    (tmp_path / 'own_data.py').write_text('project = new_project(conn)\n')
    files = ['reads.py', 'via_support.py', 'own_data.py']
    assert seed.seed_readers(files, tmp_path) == ['reads.py', 'via_support.py']


def test_the_two_files_that_read_the_seed_are_listed_and_picked_up() -> None:
    listed = seed.read_plan_tests()
    readers = seed.seed_readers(listed)
    for name in ('tests/db/test_item_text_words.py', 'tests/db/test_region_row_pages.py'):
        assert name in listed
        assert name in readers
    assert 'tests/db/test_review_queue.py' not in readers  # builds its own data


def test_a_part_that_exceeds_its_bound_stops_the_run_and_names_the_variable(tmp_path: Path) -> None:
    slow = tmp_path / 'slow'
    slow.write_text('#!/bin/bash\nsleep 30\n')
    slow.chmod(0o755)
    result = _gate('--project', 'p', '--only', 'rebuild', PYTHON=str(slow), CH2_TIMEOUT_REBUILD='1')
    assert result.returncode == 1
    assert "part 'rebuild' exceeded its bound of 1 s (CH2_TIMEOUT_REBUILD)" in result.stderr
    assert 'ch2 gate: green' not in result.stdout


def test_a_part_that_fails_keeps_its_exit_code_and_a_bad_bound_is_a_usage_error(
    tmp_path: Path,
) -> None:
    failing = tmp_path / 'failing'
    failing.write_text('#!/bin/bash\nexit 3\n')
    failing.chmod(0o755)
    assert _gate('--project', 'p', '--only', 'load', PYTHON=str(failing)).returncode == 3
    bad = _gate('--project', 'p', '--only', 'load', PYTHON=str(failing), CH2_TIMEOUT_LOAD='soon')
    assert bad.returncode == 2
    assert 'CH2_TIMEOUT_LOAD' in bad.stderr


class _KilledRunConn:
    """Records statements; the schema ``ch2_gate`` exists or not."""

    def __init__(self, schema_exists: bool) -> None:
        self.schema_exists = schema_exists
        self.statements: list[str] = []

    def execute(self, statement: str, _params: object = None) -> _KilledRunConn:
        self.statements.append(statement)
        return self

    def fetchone(self) -> tuple[int] | None:
        return (1,) if self.schema_exists else None

    def rollback(self) -> None:
        self.statements.append('ROLLBACK')

    def commit(self) -> None:
        self.statements.append('COMMIT')


def test_a_killed_run_is_cleaned_before_anything_is_snapshotted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uuid

    rebuilt: list[uuid.UUID] = []
    monkeypatch.setattr(rebuild, '_run_rebuild', lambda project: rebuilt.append(project))
    monkeypatch.setattr(rebuild, '_drop_derived', lambda conn, _project: conn.execute('EMPTY'))
    project = uuid.uuid4()

    clean = _KilledRunConn(schema_exists=False)
    assert rebuild.recover_killed_run(clean, project) is False
    assert rebuilt == []
    assert not any('DROP' in s or s == 'EMPTY' for s in clean.statements)

    killed = _KilledRunConn(schema_exists=True)
    assert rebuild.recover_killed_run(killed, project) is True
    assert rebuilt == [project]
    drops = [i for i, s in enumerate(killed.statements) if s.startswith('DROP SCHEMA ch2_gate')]
    empties = [i for i, s in enumerate(killed.statements) if s == 'EMPTY']
    assert drops
    assert empties
    assert drops[0] < empties[0]  # the schema goes first, then the half-built derived rows


def test_the_rebuild_reports_progress_every_n_chunks() -> None:
    import asyncio
    from datetime import UTC, datetime
    from types import SimpleNamespace

    lines: list[str] = []

    def clock() -> datetime:
        return datetime(2026, 11, 21, 12, 0, 0, tzinfo=UTC)

    progress = fold.Progress(2500, every=2, write=lines.append, clock=clock)

    async def run() -> None:
        for chunk in range(1, 4):
            done = chunk == 3
            outcome = SimpleNamespace(
                items_seen=chunk * 1000 if not done else 2500, rows_written=chunk, finished=done
            )
            await progress(outcome)

    asyncio.run(run())
    assert lines == ['rebuild_states 2000/2500 items, 2 state rows written (12:00:00)\n']


class _CatalogConn:
    """Answers the identity-column query; records the other statements."""

    def __init__(self, identity: list[str]) -> None:
        self.identity = identity
        self.statements: list[tuple[str, Any]] = []

    def execute(self, statement: str, params: Any = None) -> _CatalogConn:
        self.statements.append((statement, params))
        return self

    def fetchall(self) -> list[tuple[str]]:
        return [(c,) for c in self.identity]

    def fetchone(self) -> tuple[int]:
        return (0,)


def test_the_row_hash_leaves_out_timestamps_and_identity_columns() -> None:
    conn = _CatalogConn(['box_row_key'])
    assert rebuild._hash_exclusions(conn, 'box_state') == [
        'created_at',
        'updated_at',
        'box_row_key',
    ]
    assert 'is_identity' in conn.statements[0][0]
    assert conn.statements[0][1] == ('public', 'box_state')


def test_the_drop_empties_every_summary_and_the_whole_delta_log() -> None:
    import uuid

    from src.db.repos.sum_compact import SPECS

    conn = _CatalogConn([])
    rebuild._drop_derived(conn, uuid.uuid4())
    deleted = [s for s, _ in conn.statements]
    for spec in SPECS:  # the photo summary too: rebuild_tallies is the path that must restore it
        assert f'DELETE FROM {spec.table} WHERE project_id = %s' in deleted
    assert 'DELETE FROM sum_deltas WHERE project_id = %s' in deleted
    assert 'DELETE FROM item_state WHERE project_id = %s' in deleted


def test_every_summary_view_is_copied_without_its_zero_rows_and_compared_both_ways() -> None:
    import uuid

    from src.db.repos.sum_compact import SPECS

    conn = _CatalogConn([])
    rebuild._summary_snapshot(conn, uuid.uuid4(), 'before')
    assert len(conn.statements) == len(SPECS)
    for (statement, _), spec in zip(conn.statements, SPECS, strict=True):
        assert f'FROM {spec.view}' in statement
        assert 'GROUP BY' in statement
        assert 'HAVING sum(n) <> 0' in statement  # a key whose counts cancel is not a row
        assert 'sum(n) AS n' in statement
    conn.statements.clear()
    assert rebuild._compare_summaries(conn) == {spec.table: 0 for spec in SPECS}
    assert 'EXCEPT' in conn.statements[0][0]


def test_the_number_of_processes_comes_from_the_variable_or_the_cpu_count_capped() -> None:
    assert fold.rebuild_procs({'CH2_REBUILD_PROCS': '4'}, cpus=64) == 4
    assert fold.rebuild_procs({}, cpus=64) == fold.PROCS_CAP
    assert fold.rebuild_procs({}, cpus=3) == 3
    assert fold.rebuild_procs({'CH2_REBUILD_PROCS': ' '}, cpus=2) == 2
    for bad in ('0', '-1', 'many', '2.5'):
        with pytest.raises(seed.GateScriptError, match='CH2_REBUILD_PROCS'):
            fold.rebuild_procs({'CH2_REBUILD_PROCS': bad}, cpus=8)


def test_a_small_project_gets_fewer_processes_than_wanted() -> None:
    assert fold.processes_for(10_000_000, 8) == 8
    assert fold.processes_for(2_500, 8) == 3  # three chunks
    assert fold.processes_for(10, 8) == 1
    assert fold.processes_for(0, 8) == 1


def test_the_key_ranges_are_disjoint_and_cover_every_key() -> None:
    assert fold.split_ranges([10, 20, 30]) == [(0, 10), (10, 20), (20, None)]
    assert fold.split_ranges([7]) == [(0, None)]
    ranges = fold.split_ranges([100, 250, 400, 900])
    for key in (1, 100, 101, 250, 251, 900, 5000):
        owners = [r for r in ranges if key > r[0] and (r[1] is None or key <= r[1])]
        assert len(owners) == 1, key


def test_the_outcomes_of_the_ranges_add_up() -> None:
    parts = [
        {'rows_written': 5, 'items_seen': 1000, 'last_key': 10, 'finished': True},
        {'rows_written': 7, 'items_seen': 900, 'last_key': 25, 'finished': True},
    ]
    assert fold.combine(parts) == {
        'rows_written': 12,
        'items_seen': 1900,
        'last_key': 25,
        'finished': True,
    }
    parts[1]['finished'] = False
    assert fold.combine(parts)['finished'] is False


def test_a_range_label_prefixes_its_progress_line() -> None:
    from datetime import UTC, datetime

    line = fold.progress_line(5, 10, 3, datetime(2026, 11, 21, 1, 2, 3, tzinfo=UTC), '[2/4]')
    assert line == 'rebuild_states[2/4] 5/10 items, 3 state rows written (01:02:03)\n'
