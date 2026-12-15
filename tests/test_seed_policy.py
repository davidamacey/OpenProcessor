"""The rules of the seed cache that need no database (plan 5.3), each as a pure function."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg.errors
import pytest
from fixtures import seed_policy as policy
from fixtures.seed_policy import EntryRow, RunRow


NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
HOUR = timedelta(hours=1)


# --- the catalog fingerprint -------------------------------------------------------------------------


def test_the_row_hash_leaves_out_uuid_and_time_columns() -> None:
    statement = policy.row_hash_sql(
        'items',
        [
            ('item_key', 'int8'),
            ('crop_id', 'uuid'),
            ('created_at', 'timestamptz'),
            ('seen_at', 'timestamp'),
            ('crop_ids', '_uuid'),
            ('name', 'text'),
        ],
    )
    assert '"item_key"' in statement
    assert '"name"' in statement
    for left_out in ('crop_id', 'created_at', 'seen_at', 'crop_ids'):
        assert left_out not in statement


def test_a_table_with_only_volatile_columns_is_counted() -> None:
    statement = policy.row_hash_sql('stamps', [('id', 'uuid'), ('at', 'timestamptz')])
    assert statement == 'SELECT count(*)::text FROM stamps'


def test_the_row_hash_orders_the_rows_as_text_so_insertion_order_does_not_matter() -> None:
    statement = policy.row_hash_sql('t', [('a', 'int4')])
    assert 'ORDER BY r' in statement
    assert 'ROW("a")::text' in statement


def test_the_structure_queries_cover_what_a_base_is_made_of() -> None:
    sql_text = ' '.join(query for _name, query in policy.STRUCTURE_QUERIES)
    for needle in (
        'pg_get_functiondef',
        'pg_get_indexdef',
        'pg_get_constraintdef',
        'pg_get_triggerdef',
        'pg_get_viewdef',
        'pg_policies',
        'pg_extension',
        'format_type',
        'relacl',
    ):
        assert needle in sql_text
    names = [name for name, _query in policy.STRUCTURE_QUERIES]
    assert len(names) == len(set(names))


def test_the_fingerprint_follows_every_part_and_names_the_parts_that_differ() -> None:
    left = {'functions': 'a', 'rows:t': 'b'}
    assert policy.combine_parts(left) == policy.combine_parts(dict(reversed(left.items())))
    right = {'functions': 'a', 'rows:t': 'CHANGED'}
    assert policy.combine_parts(left) != policy.combine_parts(right)
    assert policy.differing_parts(left, right) == ['rows:t']
    assert policy.differing_parts(left, {'functions': 'a'}) == ['rows:t']


# --- the base key ------------------------------------------------------------------------------------


def _key(**changes: object) -> str:
    arguments: dict[str, object] = {
        'fingerprint': 'f',
        'server_command': ['postgres', '-c', 'fsync=off'],
        'version': 'PostgreSQL 18.1',
        'image_id': 'sha256:one',
    }
    arguments.update(changes)
    return policy.base_key(**arguments)


def test_the_base_key_changes_with_each_part_it_is_made_of() -> None:
    assert _key() == _key()
    assert _key() != _key(server_command=['postgres', '-c', 'fsync=on'])
    assert _key() != _key(image_id='sha256:two')
    assert _key() != _key(fingerprint='g')
    assert _key() != _key(version='PostgreSQL 18.2')


def test_the_seed_names_follow_the_recipe_the_base_and_the_files() -> None:
    names = {
        policy.seed_name('m:r', 'k', 'f1'),
        policy.seed_name('m:r', 'k', 'f2'),
        policy.seed_name('m:r', 'k2', 'f1'),
        policy.seed_name('m:r2', 'k', 'f1'),
    }
    assert len(names) == 4
    assert policy.seed_name('m:r', 'k', 'f1').startswith('op_seed_')
    assert policy.base_name('a' * 64) == 'op_seed_base_' + 'a' * 16


def test_a_layered_seed_is_named_by_its_parent_too_and_a_plain_one_keeps_its_name() -> None:
    plain = policy.seed_name('m:r', 'k', 'f1')
    assert policy.seed_name('m:r', 'k', 'f1', parent='') == plain
    on_a = policy.seed_name('m:r', 'k', 'f1', parent='op_seed_' + 'a' * 20)
    on_b = policy.seed_name('m:r', 'k', 'f1', parent='op_seed_' + 'b' * 20)
    assert len({plain, on_a, on_b}) == 3
    assert on_a.startswith('op_seed_')


# --- the handle --------------------------------------------------------------------------------------


def test_a_handle_is_what_json_gives_back() -> None:
    assert policy.normalise_handle({'project': 'x', 'n': [1, 2], 'nested': {'a': None}}) == {
        'project': 'x',
        'n': [1, 2],
        'nested': {'a': None},
    }
    assert policy.normalise_handle({'t': (1, 2)}) == {'t': [1, 2]}  # a tuple comes back as a list


@pytest.mark.parametrize(
    'handle',
    [
        {'project': object()},
        {'when': datetime(2026, 1, 1, tzinfo=UTC)},
        {'x': float('nan')},
        {},
        'x',
        None,
    ],
    ids=['object', 'datetime', 'nan', 'empty', 'string', 'none'],
)
def test_a_handle_that_is_not_json_or_is_empty_is_refused(handle: object) -> None:
    with pytest.raises(policy.SeedHandleError):
        policy.normalise_handle(handle)


# --- eviction ----------------------------------------------------------------------------------------


def _entry(name: str, *, age: timedelta, used: timedelta, size: int = 10) -> EntryRow:
    return EntryRow(name, 'm:r', 'k', NOW - age, NOW - used, size)


def test_entries_over_the_age_limit_go_first_then_the_least_recently_used_until_under_the_cap() -> (
    None
):
    rows = [
        _entry('old', age=7 * HOUR, used=timedelta(0)),
        _entry('fresh_used_long_ago', age=2 * HOUR, used=2 * HOUR),
        _entry('fresh_used_lately', age=1 * HOUR, used=timedelta(minutes=1)),
        _entry('fresh_used_middle', age=3 * HOUR, used=HOUR),
    ]
    over_age_only = policy.select_evictions(
        rows, now=NOW, max_age=policy.SEED_MAX_AGE, cap_bytes=1000
    )
    assert over_age_only == ['old']
    capped = policy.select_evictions(rows, now=NOW, max_age=policy.SEED_MAX_AGE, cap_bytes=15)
    assert capped == ['old', 'fresh_used_long_ago', 'fresh_used_middle']


def test_nothing_is_evicted_while_the_working_set_fits() -> None:
    rows = [_entry(f'e{i}', age=HOUR, used=HOUR, size=100) for i in range(5)]
    assert policy.select_evictions(rows, now=NOW, max_age=policy.SEED_MAX_AGE, cap_bytes=500) == []


def _row(
    name: str, parent: str = '', *, base: str = 'k', age: timedelta = HOUR, **kw: object
) -> EntryRow:
    used = kw.get('used', HOUR)
    assert isinstance(used, timedelta)
    return EntryRow(name, 'm:r', base, NOW - age, NOW - used, 10, parent_db=parent)


def test_a_layered_entry_goes_with_its_parent_and_when_its_parent_is_gone() -> None:
    rows = [
        _row('parent', age=7 * HOUR),
        _row('child', 'parent'),
        _row('grandchild', 'child'),
        _row('lonely_child', 'a_parent_that_is_not_in_the_registry'),
        _row('plain'),
    ]
    dropped = policy.select_evictions(rows, now=NOW, max_age=policy.SEED_MAX_AGE, cap_bytes=1000)
    assert dropped == ['parent', 'child', 'grandchild', 'lonely_child']


def test_the_cap_eviction_takes_the_dependents_of_the_entry_it_drops() -> None:
    rows = [
        _row('parent', used=3 * HOUR),
        _row('child', 'parent', used=timedelta(minutes=1)),
        _row('other', used=2 * HOUR),
    ]
    dropped = policy.select_evictions(rows, now=NOW, max_age=policy.SEED_MAX_AGE, cap_bytes=15)
    assert dropped == ['parent', 'child']


def test_a_prune_keeps_every_entry_inside_the_age_and_cap_and_drops_what_is_past_the_age() -> None:
    rows = [_row('old', age=7 * HOUR), _row('a'), _row('b', base='other_base')]
    assert policy.select_prune(rows, now=NOW, max_age=policy.SEED_MAX_AGE, cap_bytes=1000) == [
        'old'
    ]


def test_a_prune_over_the_cap_drops_the_older_bases_before_the_least_recently_used() -> None:
    rows = [
        _row('on_old_base', base='old_base', used=3 * HOUR),
        _row('on_old_base_too', base='old_base', used=2 * HOUR),
        _row('new_a', base='new_base', used=timedelta(minutes=2)),
        _row('new_b', base='new_base', used=timedelta(minutes=1)),
    ]
    dropped = policy.select_prune(rows, now=NOW, max_age=policy.SEED_MAX_AGE, cap_bytes=25)
    assert dropped == ['on_old_base', 'on_old_base_too']
    tighter = policy.select_prune(rows, now=NOW, max_age=policy.SEED_MAX_AGE, cap_bytes=15)
    assert tighter == ['on_old_base', 'on_old_base_too', 'new_a']


def test_a_prune_that_drops_a_parent_drops_its_children() -> None:
    rows = [_row('parent', age=7 * HOUR), _row('child', 'parent')]
    assert policy.select_prune(rows, now=NOW, max_age=policy.SEED_MAX_AGE, cap_bytes=1000) == [
        'parent',
        'child',
    ]


# --- the orphan sweep --------------------------------------------------------------------------------

LIVE = RunRow('aaaaaaaa', 'host-1', 100, NOW - timedelta(minutes=5))
DEAD_PID = RunRow('bbbbbbbb', 'host-1', 200, NOW - timedelta(minutes=5))
STALE_REMOTE = RunRow('cccccccc', 'host-2', 300, NOW - 3 * HOUR)
FRESH_REMOTE = RunRow('dddddddd', 'host-2', 400, NOW - timedelta(minutes=30))
RUNS = {r.run_id: r for r in (LIVE, DEAD_PID, STALE_REMOTE, FRESH_REMOTE)}
SEED_ONE = 'op_seed_' + '1' * 20
SEED_TWO = 'op_seed_' + '2' * 20


def _plan(databases: list[str], entries: list[str] | None = None, bases: list[str] | None = None):
    return policy.select_orphans(
        databases=databases,
        entries=entries or [],
        base_keys=bases or [],
        runs=RUNS,
        now=NOW,
        host='host-1',
        pid_alive=lambda pid: pid == 100,
    )


def test_copies_of_dead_stale_or_unknown_runs_are_orphans_and_live_ones_are_not() -> None:
    plan = _plan(
        [
            'op_seed_copy_aaaaaaaa_gw0_1',  # a live process of this host
            'op_seed_copy_bbbbbbbb_gw0_1',  # its process is gone
            'op_seed_copy_cccccccc_gw1_2',  # another host, heartbeat three hours old
            'op_seed_copy_dddddddd_gw1_3',  # another host, heartbeat recent
            'op_seed_copy_eeeeeeee_main_1',  # no such run
        ]
    )
    assert plan.copies == (
        'op_seed_copy_bbbbbbbb_gw0_1',
        'op_seed_copy_cccccccc_gw1_2',
        'op_seed_copy_eeeeeeee_main_1',
    )
    assert plan.dead_runs == ('bbbbbbbb', 'cccccccc')


def test_builds_older_than_half_an_hour_are_orphans() -> None:
    old = f'{SEED_ONE}_build_{int(NOW.timestamp()) - 31 * 60}'
    recent = f'{SEED_TWO}_build_{int(NOW.timestamp()) - 5 * 60}'
    assert _plan([old, recent]).builds == (old,)


def test_a_seed_database_without_a_row_and_a_row_without_a_database_are_orphans() -> None:
    plan = _plan([SEED_ONE, SEED_TWO], entries=[SEED_TWO, 'op_seed_' + '3' * 20])
    assert plan.seeds == (SEED_ONE,)
    assert plan.rows_without_database == ('op_seed_' + '3' * 20,)


def test_a_base_is_kept_while_an_entry_stands_on_it() -> None:
    kept, unused = 'a' * 16, 'b' * 16
    plan = _plan(
        [f'op_seed_base_{kept}', f'op_seed_base_{unused}', policy.REGISTRY_DB, 'op_template_x'],
        bases=[kept + 'f' * 48],
    )
    assert plan.bases == (f'op_seed_base_{unused}',)


def test_the_registry_and_other_databases_are_never_swept() -> None:
    plan = _plan(
        [policy.REGISTRY_DB, 'postgres', 'op_template_12345678_gw0', 'op_t_12345678_gw0_1']
    )
    assert plan == policy.OrphanPlan(dead_runs=plan.dead_runs)


# --- crash detection ---------------------------------------------------------------------------------


def test_a_reset_of_the_statistics_at_the_start_beside_entries_is_a_crash_recovery() -> None:
    start = NOW
    assert policy.crash_recovered(postmaster_start=start, stats_reset=NOW, has_entries=True)
    assert policy.crash_recovered(
        postmaster_start=start, stats_reset=NOW + timedelta(seconds=2), has_entries=True
    )
    assert not policy.crash_recovered(
        postmaster_start=start, stats_reset=NOW - 5 * HOUR, has_entries=True
    )
    assert not policy.crash_recovered(postmaster_start=start, stats_reset=NOW, has_entries=False)
    assert policy.crash_recovered(postmaster_start=start, stats_reset=None, has_entries=True)


# --- retries and locks -------------------------------------------------------------------------------


def test_a_database_in_use_is_retried_and_stops_after_ten_tries() -> None:
    calls: list[int] = []
    pauses: list[float] = []

    def always_busy() -> None:
        calls.append(1)
        raise psycopg.errors.ObjectInUse('source database is being accessed by other users')

    with pytest.raises(psycopg.errors.ObjectInUse):
        policy.retry_in_use(always_busy, sleep=pauses.append)
    assert len(calls) == 10
    assert pauses == [0.5] * 9


def test_a_retry_that_succeeds_returns_and_other_errors_are_not_retried() -> None:
    attempts = iter(
        [psycopg.errors.ObjectInUse('busy'), psycopg.errors.ObjectInUse('busy'), 'done']
    )

    def action() -> str:
        item = next(attempts)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, str)
        return item

    assert policy.retry_in_use(action, sleep=lambda _s: None) == 'done'

    calls: list[int] = []

    def other() -> None:
        calls.append(1)
        raise psycopg.errors.UndefinedTable('no table')

    with pytest.raises(psycopg.errors.UndefinedTable):
        policy.retry_in_use(other, sleep=lambda _s: None)
    assert calls == [1]


def test_a_lock_wait_ends_at_the_deadline() -> None:
    now = [0.0]
    tries: list[float] = []

    def never() -> bool:
        tries.append(now[0])
        return False

    def sleep(seconds: float) -> None:
        now[0] += seconds

    assert not policy.acquire(never, deadline_s=1.0, poll_s=0.25, clock=lambda: now[0], sleep=sleep)
    assert tries == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert policy.acquire(lambda: True, deadline_s=0.0)


def test_an_advisory_key_is_a_signed_64_bit_number_that_pg_locks_shows_in_two_halves() -> None:
    keys = {policy.advisory_key(name) for name in ('a', 'b', 'seed:x:y')}
    assert len(keys) == 3
    for key in keys:
        assert -(2**63) <= key < 2**63
        classid, objid = policy.lock_parts(key)
        assert 0 <= classid < 2**32
        assert 0 <= objid < 2**32
        assert (classid << 32 | objid) & (2**64 - 1) == key & (2**64 - 1)


def test_the_cap_is_off_at_a_server_start_only_while_a_run_is_live() -> None:
    def cap(runs: list[RunRow], *, on_start: bool) -> float:
        return policy.prune_cap_bytes(
            100.0, runs, on_start=on_start, now=NOW, host='host-1', pid_alive=lambda pid: pid == 100
        )

    live = RunRow('a', 'host-1', 100, NOW)
    dead = RunRow('b', 'host-1', 101, NOW)
    other = RunRow('c', 'host-2', 5, NOW - 3 * HOUR)
    assert cap([live], on_start=True) == float('inf')
    assert cap([dead, other], on_start=True) == 100.0
    assert cap([], on_start=True) == 100.0
    assert cap([live], on_start=False) == 100.0
