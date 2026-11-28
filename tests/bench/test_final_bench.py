"""Unit tests of the final benchmark scripts (``scripts/bench/final``): fake holds, fake archives,
fake APIs and fake stores. No stack, no GPU, no network."""

from __future__ import annotations

import json
import threading
import types
import zipfile
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.bench.final import (
    distinct_sets,
    ingest_holds as holds,
    reads,
    report,
    stitch,
    vectors_10m as vec,
)
from scripts.bench.library_bench_budgets import BUDGETS
from src.domain.embedding_spaces import VectorIndexSpec


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench.vectordb.vdb_lib import FilterSpec


def _hold(index: int, rate: float, seconds: float, **extra: object) -> dict[str, object]:
    return {
        'index': index,
        'photos': round(rate * seconds),
        'seconds': seconds,
        'failed': 0,
        **extra,
    }


def test_stitched_rate_is_total_photos_over_total_seconds() -> None:
    holds = [_hold(1, 40, 540), _hold(2, 42, 540), _hold(3, 38, 300)]
    out = stitch.stitch(holds)
    assert out.photos == 21600 + 22680 + 11400
    assert out.seconds == 1380
    assert out.rate == pytest.approx(55680 / 1380)
    assert out.hold_rates == pytest.approx((40.0, 42.0, 38.0))
    assert (out.rate_min, out.rate_max, out.rate_median) == pytest.approx((38.0, 42.0, 40.0))
    assert out.spread_pct == pytest.approx(10.0)
    assert out.sentence == 'stitched from 3 holds'


def test_a_discarded_hold_is_left_out_and_named() -> None:
    holds = [
        _hold(1, 40, 540),
        _hold(2, 5, 540, discarded=True, discard_reason='another process on card 0'),
        _hold(3, 44, 540),
    ]
    out = stitch.stitch(holds)
    assert out.photos == 21600 + 23760
    assert out.seconds == 1080
    assert out.holds_used == 2
    assert [h.index for h in out.holds_discarded] == [2]
    assert out.sentence == 'stitched from 2 holds (1 discarded and run again)'


def test_gpu_hours_per_million_on_a_worked_number() -> None:
    # 1,380 card-seconds for 55,680 photos: 1380 / 55680 * 1e6 / 3600 = 6.8846 hours per million
    out = stitch.stitch([_hold(1, 40, 540), _hold(2, 42, 540), _hold(3, 38, 300)])
    assert out.gpu_hours_per_million == pytest.approx(6.8846, abs=1e-4)
    assert stitch.gpu_hours_per_million(1000, 3600.0) == pytest.approx(1000.0)


def test_two_cards_double_the_card_seconds_and_halve_the_rate_per_card() -> None:
    out = stitch.stitch([_hold(1, 40, 540, cards=2), _hold(2, 40, 540, cards=2)])
    assert out.card_seconds == 2160
    assert out.per_card == pytest.approx(20.0)


def test_a_hold_without_a_failed_count_is_refused() -> None:
    record = {'index': 4, 'photos': 100, 'seconds': 10.0}
    with pytest.raises(stitch.StitchError, match="hold 4 has no 'failed'"):
        stitch.stitch([record])


def test_no_kept_hold_and_over_long_holds_are_refused() -> None:
    with pytest.raises(stitch.StitchError, match='no kept hold'):
        stitch.stitch([_hold(1, 40, 540, discarded=True)])
    with pytest.raises(stitch.StitchError, match='over the 540 s limit'):
        stitch.stitch([_hold(1, 40, 900)])


def test_cores_are_read_from_docker_percentages() -> None:
    samples = [
        {'containers': {'op-api-1': {'cpu': '350.00%'}, 'op-cropwright-1': {'cpu': '50.00%'}}},
        {'containers': {'op-api-1': {'cpu': '250.00%'}, 'op-postgres-1': {'cpu': '900.00%'}}},
    ]
    assert stitch.mean_cores(samples, ['api', 'cropwright']) == pytest.approx(3.25)
    assert stitch.mean_cores([], ['api']) is None
    assert stitch.parse_percent('--') == 0.0


def test_per_core_rate_weights_each_hold_by_its_seconds() -> None:
    out = stitch.stitch([_hold(1, 40, 540, cpu_cores=4.0), _hold(2, 40, 540, cpu_cores=6.0)])
    assert out.cpu_cores == pytest.approx(5.0)
    assert out.per_core == pytest.approx(8.0)
    assert stitch.stitch([_hold(1, 40, 540)]).per_core is None


def _write_holds(folder: Path, records: list[dict[str, object]]) -> None:
    folder.mkdir(parents=True)
    for number, record in enumerate(records, start=1):
        (folder / f'hold_{number:02d}.json').write_text(json.dumps({'index': number, **record}))


def _hold_record(photos: int, seconds: float, **extra: object) -> dict[str, object]:
    return {
        'photos': photos,
        'seconds': seconds,
        'failed': 0,
        'finished': False,
        'skipped': 0,
        **extra,
    }


def test_report_writes_the_stitched_row_with_its_gpu_hours(tmp_path: Path) -> None:
    _write_holds(
        tmp_path / 'coco100k',
        [
            _hold_record(21600, 540),
            _hold_record(22680, 540),
            _hold_record(11400, 300, finished=True),
        ],
    )
    text = report.render(tmp_path)
    assert 'stitched from 3 holds' in text
    assert '100,000 distinct public photos' in text
    assert '55,680' in text
    assert '6.88' in text


def test_report_refuses_a_hold_without_a_failed_count(tmp_path: Path) -> None:
    folder = tmp_path / 'coco2k'
    folder.mkdir()
    (folder / 'hold_01.json').write_text(json.dumps({'index': 1, 'photos': 5, 'seconds': 10.0}))
    with pytest.raises(stitch.StitchError, match="no 'failed'"):
        report.render(tmp_path)
    assert report.main(['--dir', str(tmp_path)]) == 2


def test_report_names_the_cause_of_a_failed_row(tmp_path: Path) -> None:
    _write_holds(
        tmp_path / 'coco2k',
        [_hold_record(1990, 60, failed=10, finished=True, duplicates=3)],
    )
    text = report.render(tmp_path)
    assert 'failed, cause: 10 photos failed' in text
    assert '3 byte copies' in text
    _write_holds(tmp_path / 'setp2k', [_hold_record(500, 540)])
    assert 'failed, cause: the ingest did not run to its end' in report.render(tmp_path)


def test_a_probe_hold_joins_the_memory_peak_but_not_the_rate(tmp_path: Path) -> None:
    _write_holds(
        tmp_path / 'libonly_minimal',
        [
            _hold_record(2000, 50, finished=True, gpu_peak_mib_by_service={'op-api-1': 4000}),
            _hold_record(
                0, 4, finished=True, skipped=2000, gpu_peak_mib_by_service={'op-api-1': 5200}
            ),
        ],
    )
    text = report.render(tmp_path)
    assert '| library only, profile minimal (12 GB card) | op-api-1 | 5,200 |' in text
    assert '| 2,000 |' in text
    assert 'stitched from 1 hold' in text
    assert 'stitched from 2 holds' not in text


def test_report_renders_reads_and_vectors_from_their_files(tmp_path: Path) -> None:
    folder = tmp_path / 'replica1m'
    folder.mkdir()
    rep = {'p50_ms': 5.0, 'p95_ms': 20.0, 'p99_ms': 30.0, 'calls': 30, 'errors': 0}
    (folder / 'reads_routes.json').write_text(
        json.dumps(
            {
                'column': '5m',
                'library_rows': 1_000_000,
                'runs': 30,
                'rows': [
                    {
                        'row': 'timeline_buckets',
                        'bar_ms': 400,
                        'repetitions': [rep],
                        'worst_p95_ms': 20.0,
                        'verdict': 'pass',
                        'load_avg': 1.5,
                    }
                ],
            }
        )
    )
    text = report.render(tmp_path)
    assert '1,000,000 rows' in text
    assert '| timeline_buckets | 400 | 20.0 |' in text


def _fake_archive(path: Path, names: list[str]) -> None:
    with zipfile.ZipFile(path, 'w') as archive:
        for name in names:
            archive.writestr(name, f'photo {name}'.encode())


def test_distinct_sets_takes_the_first_sorted_jpg_names_once(tmp_path: Path) -> None:
    names = [f'train2017/{n:012d}.jpg' for n in (9, 3, 7, 1, 5)]
    names += ['train2017/', 'train2017/notes.txt', 'other/000000000003.jpg']
    zip_path = tmp_path / 'train.zip'
    _fake_archive(zip_path, names)
    out = tmp_path / 'picked'
    summary = distinct_sets.make(zip_path, out, 3)
    assert sorted(p.name for p in out.glob('*.jpg')) == [
        '000000000001.jpg',
        '000000000003.jpg',
        '000000000005.jpg',
    ]
    assert summary['files'] == 3
    assert summary['distinct_names'] == 3
    assert summary['distinct_content'] == 3
    assert len((out / 'SHA256SUMS').read_text().splitlines()) == 3


def test_distinct_sets_refuses_a_short_archive_and_a_used_folder(tmp_path: Path) -> None:
    zip_path = tmp_path / 'train.zip'
    _fake_archive(zip_path, ['a/1.jpg', 'a/2.jpg'])
    with pytest.raises(distinct_sets.SetError, match='only 2 distinct'):
        distinct_sets.make(zip_path, tmp_path / 'new', 3)
    used = tmp_path / 'used'
    used.mkdir()
    (used / 'x').write_text('x')
    with pytest.raises(distinct_sets.SetError, match='not an empty folder'):
        distinct_sets.make(zip_path, used, 1)


def test_distinct_sets_never_writes_outside_the_folder_and_reports_byte_twins(
    tmp_path: Path,
) -> None:
    zip_path = tmp_path / 'train.zip'
    with zipfile.ZipFile(zip_path, 'w') as archive:
        archive.writestr('../../evil.jpg', b'same')
        archive.writestr('a/2.jpg', b'same')
        archive.writestr('a/3.jpg', b'other')
    out = tmp_path / 'picked'
    summary = distinct_sets.make(zip_path, out, 3)
    assert not (tmp_path.parent / 'evil.jpg').exists()
    assert sorted(p.name for p in out.glob('*.jpg')) == ['2.jpg', '3.jpg', 'evil.jpg']
    assert summary['byte_identical_groups'] == [['2.jpg', 'evil.jpg']]


def test_distinct_sets_stops_when_the_disk_cannot_hold_the_photos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zip_path = tmp_path / 'train.zip'
    _fake_archive(zip_path, ['a/1.jpg'])
    monkeypatch.setattr(
        distinct_sets.shutil, 'disk_usage', lambda _p: types.SimpleNamespace(free=1)
    )
    with pytest.raises(distinct_sets.SetError, match='needed'):
        distinct_sets.make(zip_path, tmp_path / 'new', 1)


def test_distinct_sets_sorts_by_file_name_not_by_archive_folder(tmp_path: Path) -> None:
    zip_path = tmp_path / 'train.zip'
    _fake_archive(zip_path, ['b/2.jpg', 'a/3.jpg', 'c/1.jpg'])
    summary = distinct_sets.make(zip_path, tmp_path / 'picked', 2)
    assert summary['files'] == 2
    assert sorted(p.name for p in (tmp_path / 'picked').glob('*.jpg')) == ['1.jpg', '2.jpg']


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeApi:
    """A bulk ingest of ``total`` photos at ``rate`` per second that a cancel stops after 3 s."""

    def __init__(self, clock: Clock, total: int, rate: float, stuck: bool = False) -> None:
        self.clock, self.total, self.rate, self.stuck = clock, total, rate, stuck
        self.begun = 0.0
        self.cancelled_at: float | None = None
        self.calls: list[str] = []

    def post(self, path: str, body: Any = None) -> dict[str, Any]:
        self.calls.append(path)
        if path.endswith('/cancel'):
            self.cancelled_at = self.clock.now
        else:
            self.begun = self.clock.now
        return {'run_id': 'r1'}

    def get(self, path: str) -> dict[str, Any]:
        elapsed = self.clock.now - self.begun
        done = min(self.total, int(self.rate * elapsed))
        status = 'running'
        if (
            self.cancelled_at is not None
            and self.clock.now - self.cancelled_at >= 3
            and not self.stuck
        ):
            status = 'cancelled'
        if done >= self.total:
            status = 'completed'
        progress = {'ingested': done, 'failed': 0, 'duplicates': 0, 'skipped': 7, 'discovered': 99}
        return {'run_id': 'r1', 'status': status, 'progress': progress}

    def wait_event(self, path: str, wait_s: float) -> bool:
        self.clock.now += wait_s
        return True


def test_a_hold_cancels_at_its_limit_and_waits_for_the_stop() -> None:
    clock = Clock()
    api = FakeApi(clock, total=100_000, rate=40.0)
    driven = holds.drive_hold(api, '/p', 'src', 540, clock)
    assert driven['cancelled'] is True
    assert driven['run']['status'] == 'cancelled'
    assert 540 <= driven['seconds'] <= 560
    assert api.calls == ['/p/ingest/sources/src/run', '/p/ingest/bulk/r1/cancel']
    assert driven['lead_in_s'] is not None
    assert driven['lead_in_s'] < 15


def test_a_hold_that_ends_on_its_own_is_finished_and_not_cancelled() -> None:
    clock = Clock()
    api = FakeApi(clock, total=2000, rate=40.0)
    driven = holds.drive_hold(api, '/p', 'src', 540, clock)
    assert driven['cancelled'] is False
    assert driven['run']['status'] == 'completed'
    assert 50 <= driven['seconds'] < 70
    assert '/p/ingest/bulk/r1/cancel' not in api.calls


def test_a_hold_that_will_not_stop_is_an_error_and_a_long_hold_is_refused() -> None:
    clock = Clock()
    with pytest.raises(holds.HoldError, match='did not stop'):
        holds.drive_hold(FakeApi(clock, 100_000, 40.0, stuck=True), '/p', 's', 30, clock, 20)
    with pytest.raises(holds.HoldError, match=r'within 0\.\.540'):
        holds.drive_hold(FakeApi(clock, 10, 1.0), '/p', 's', 541, clock)


def test_compute_apps_are_read_and_split_into_stack_and_foreign() -> None:
    apps = holds.parse_compute_apps('101, 3000, GPU-a\n202, 800, GPU-a\n303, 500, GPU-b\nbad\n')
    index = holds.parse_gpu_index('0, GPU-a\n1, GPU-b\n')
    assert index == {'GPU-a': 0, 'GPU-b': 1}
    by_service, foreign = holds.classify_apps(
        apps, index, {'op-api-1': {101}, 'op-triton-1': {999}}, [0]
    )
    assert by_service == {'op-api-1': 3000}
    assert foreign == [{'pid': 202, 'gpu': 0, 'mem_mib': 800}]  # card 1 is not watched


def _sample(foreign: bool, mib: int) -> dict[str, Any]:
    return {
        'containers': {'op-api-1': {'cpu': '400.00%'}},
        'gpu_mem_by_service_mib': {'op-api-1': mib},
        'foreign': [{'pid': 5, 'gpu': 0, 'mem_mib': 10}] if foreign else [],
    }


def _record(
    samples: list[dict[str, Any]], before: int | None = 100, after: int | None = 140
) -> dict[str, Any]:
    driven = {
        'run': {
            'run_id': 'r1',
            'status': 'cancelled',
            'progress': {
                'ingested': 40,
                'failed': 1,
                'duplicates': 2,
                'skipped': 5,
                'discovered': 50,
            },
        },
        'seconds': 545.0,
        'lead_in_s': 3.0,
    }
    return holds.build_record(
        index=2,
        label='row',
        driven=driven,
        samples=samples,
        cpu_services=['api'],
        cards=1,
        gpus_checked=True,
        count_before=before,
        count_after=after,
        load_start=1.0,
        load_end=2.0,
        started_at='2026-11-26T10:00:00+00:00',
    )


def test_the_record_holds_what_stitch_reads_and_marks_a_shared_card() -> None:
    clean = _record([_sample(False, 3000), _sample(False, 4200)])
    assert (clean['photos'], clean['failed'], clean['duplicates']) == (40, 1, 2)
    assert clean['finished'] is False
    assert clean['discarded'] is False
    assert clean['gpu_peak_mib_by_service'] == {'op-api-1': 4200}
    assert clean['cpu_cores'] == pytest.approx(4.0)
    assert clean['library_count_matches'] is True
    shared = _record([_sample(False, 3000), _sample(True, 3000)], after=139)
    assert shared['discarded'] is True
    assert shared['foreign_gpu_users'][0]['pid'] == 5
    assert shared['library_count_matches'] is False
    assert _record([], before=None)['library_count_matches'] is None


def test_hold_numbers_continue_and_jobs_get_their_seconds(tmp_path: Path) -> None:
    assert holds.next_index(tmp_path) == 1
    (tmp_path / 'hold_01.json').write_text('{}')
    (tmp_path / 'hold_02.json').write_text('{}')
    assert holds.next_index(tmp_path) == 3
    rows = holds.job_rows(
        [
            {
                'id': 'a',
                'kind': 'vector_index_build',
                'status': 'completed',
                'started_at': '2026-11-26T10:00:00+00:00',
                'finished_at': '2026-11-26T10:03:30+00:00',
            },
            {'id': 'b', 'kind': 'x', 'status': 'running', 'started_at': None, 'finished_at': None},
        ]
    )
    assert rows[0]['seconds'] == 210.0
    assert rows[1]['seconds'] is None
    assert holds.bytes_per_photo(2_000_000, 1000) == 2000.0
    assert holds.bytes_per_photo(None, 1000) is None


def test_the_command_line_defaults_and_refusals() -> None:
    args = holds.parse_args(
        [
            'hold',
            '--project',
            'p',
            '--folder',
            '/d',
            '--label',
            'l',
            '--out-dir',
            'o',
            '--stack-prefix',
            'op',
            '--gpus',
            '0,2',
        ]
    )
    assert args.hold_seconds == 540
    assert args.gpus == [0, 2]
    assert args.cpu_services == ['api', 'cropwright']
    with pytest.raises(SystemExit):
        holds.parse_args(
            ['hold', '--project', 'p', '--label', 'l', '--out-dir', 'o', '--stack-prefix', 'x']
        )
    # the product ingests a folder source only (POST .../ingest/sources needs a folder): no list option
    with pytest.raises(SystemExit):
        holds.parse_args(
            [
                'hold',
                '--project',
                'p',
                '--manifest',
                '/l.txt',
                '--label',
                'l',
                '--out-dir',
                'o',
                '--stack-prefix',
                'x',
            ]
        )


def test_time_route_counts_errors_and_times_the_rest() -> None:
    now = [0.0]

    def clock() -> float:
        now[0] += 0.010
        return now[0]

    outcomes = iter([None, reads.ApiError(500, 'GET', '/x', 'boom'), None])

    def fetch() -> None:
        nxt = next(outcomes)
        if nxt is not None:
            raise nxt

    millis, errors = reads.time_route(fetch, 3, clock)
    assert errors == 1
    assert len(millis) == 2
    assert millis == pytest.approx([10.0, 10.0])


def test_row_verdicts_pass_over_failed_and_no_bar() -> None:
    fast = ([10.0] * 30, 0)
    slow = ([10.0] * 28 + [500.0, 500.0], 0)
    assert reads.row_result('r', '/r', 150, [fast, fast, fast], 1.0)['verdict'] == 'pass'
    over = reads.row_result('r', '/r', 150, [fast, slow, fast], 1.0)
    assert over['verdict'] == 'over budget'
    assert over['worst_p95_ms'] > 150
    failed = reads.row_result('r', '/r', 150, [([10.0] * 29, 1)], 1.0)
    assert failed['verdict'].startswith('failed, cause: 1 calls')
    assert reads.row_result('events', '/e', None, [fast], 1.0)['verdict'] == 'no bar'


def test_the_bars_are_chapter_fours_budgets_and_events_has_none() -> None:
    by_name = {b.name: b for b in BUDGETS}
    assert reads.bar_for('timeline_buckets', '500k') == by_name['timeline_buckets'].ms_500k == 150
    assert reads.bar_for('map_cells', '5m') == by_name['map_cells'].ms_5m == 700
    assert reads.bar_for('events', '5m') is None
    assert set(reads.BAR_NAMES) == {
        'timeline_buckets',
        'timeline_photos',
        'search',
        'map_cells',
        'people',
        'events',
    }


class LibraryApi:
    def get(self, path: str) -> dict[str, Any]:
        assert path.endswith('granularity=month')
        # ``total`` is the sum of the bucket counts, the undated list's included (timeline.py)
        return {
            'total': 1000,
            'undated_count': 100,
            'buckets': [
                {
                    'key': '2019-06',
                    'count': 300,
                    'first_taken_local': '2019-06-01T00:00:00',
                    'last_taken_local': '2019-06-30T00:00:00',
                },
                {
                    'key': '2020-01',
                    'count': 600,
                    'first_taken_local': '2020-01-02T00:00:00',
                    'last_taken_local': '2020-01-31T00:00:00',
                },
                {'key': '2021-01', 'count': 0, 'first_taken_local': None, 'last_taken_local': None},
                {
                    'key': 'undated',
                    'count': 100,
                    'first_taken_local': None,
                    'last_taken_local': None,
                },
            ],
        }


def test_the_rows_are_asked_with_the_busiest_month_and_three_search_filters() -> None:
    ctx = reads.discover(LibraryApi(), '/p')
    assert ctx['rows'] == 1000, 'the undated photos are in the total once, not added again'
    assert ctx['month'] == '2020-01'
    assert ctx['month_count'] == 600
    assert (ctx['taken_from'], ctx['taken_to']) == ('2019-06-01T00:00:00', '2020-01-31T00:00:00')
    paths = reads.row_paths(ctx, 'a person', 8)
    assert paths['timeline_photos'] == '/library/timeline/photos?bucket=2020-01&limit=200'
    assert 'limit=100' in paths['search']
    assert 'has_location=true' in paths['search']
    assert paths['search'].count('taken_') == 2
    assert paths['map_cells'] == '/library/map/cells?zoom=8&has_location=true'
    reads.check_rows(1000, 1005)
    with pytest.raises(reads.ReadsError, match='1,000 rows, 2,000 expected'):
        reads.check_rows(1000, 2000)


def test_first_seen_reads_each_route_when_it_first_answers() -> None:
    now = [0.0]
    asked = {'t': 0, 's': 0}

    def probe(key: str, ready_at: float) -> Any:
        def inner() -> bool:
            asked[key] += 1
            return now[0] >= ready_at

        return inner

    def pause(wake: float) -> bool:
        now[0] += wake
        return True

    seen = reads.first_seen(
        {'timeline_s': probe('t', 1.0), 'search_s': probe('s', 2.0)}, pause, lambda: now[0], 0.0, 30
    )
    assert seen == {'timeline_s': 1.0, 'search_s': 2.0}
    assert asked['t'] == 3  # a route already seen is not asked again
    timed_out = reads.first_seen({'x': lambda: False}, pause, lambda: now[0], now[0], 3.0)
    assert timed_out == {'x': None}


class UploadApi:
    """The photo shows in locate after 1 s and is accepted as a search example after 2.5 s."""

    def __init__(self, clock: list[float]) -> None:
        self.clock = clock

    def post(self, path: str, body: Any) -> dict[str, Any]:
        self.sent = self.clock[0]
        return {'status': 'success', 'image_id': 'abc'}

    def get(self, path: str) -> dict[str, Any]:
        since = self.clock[0] - self.sent
        if 'locate' in path and since < 1.0:
            raise reads.ApiError(404, 'GET', path, 'not in this list')
        if 'search' in path and since < 2.5:
            raise reads.ApiError(409, 'GET', path, 'crop_not_embedded')
        return {}


def test_a_probe_photo_is_timed_from_the_end_of_its_send() -> None:
    clock = [100.0]

    def pause(wake: float) -> bool:
        clock[0] += wake
        return True

    out = reads.probe_one(UploadApi(clock), '/p', '/data/x.jpg', pause, lambda: clock[0], 60)
    assert out['status'] == 'success'
    assert out['timeline_s'] == pytest.approx(1.0)
    assert out['search_s'] == pytest.approx(2.5)
    summary = reads.summarize_findable('row', [out, {**out, 'timeline_s': 3.0}], 2.0)
    assert summary['timeline']['p50_s'] == pytest.approx(2.0)
    assert summary['verdict'] == 'ok'
    missing = reads.summarize_findable('row', [{**out, 'search_s': None}], 2.0)
    assert missing['verdict'].startswith('failed, cause: 1 photos')


def test_a_server_error_while_asking_is_not_taken_for_not_yet() -> None:
    class Broken:
        def get(self, path: str) -> None:
            raise reads.ApiError(500, 'GET', path, 'boom')

    with pytest.raises(reads.ApiError):
        reads._answers_ok(Broken(), '/x')


def test_the_header_of_an_npz_gives_its_shape_without_loading_it(tmp_path: Path) -> None:
    path = tmp_path / 'v.npz'
    np.savez(path, vectors=np.zeros((7, 5), dtype=np.float32), class_name=np.array(['c1'] * 7))
    assert vec.npz_shape(path) == (7, 5)


def test_preflight_states_the_sizes_and_refuses_short_disk_or_memory() -> None:
    need = vec.estimate_disk_bytes(10_000_000, 1024)
    assert 50e9 < need < 90e9  # chapter 2: 5.65 KB per vector, about 57 GB plus the margin
    sizes = vec.preflight(10_000_000, 1024, need + 1, 10**12)
    assert sizes['need_ram_bytes'] == int(10_000_000 * 1024 * 4 * 1.15)
    with pytest.raises(vec.PreflightError, match='of disk needed'):
        vec.preflight(10_000_000, 1024, need - 1, 10**12)
    with pytest.raises(vec.PreflightError, match='of memory needed'):
        vec.preflight(10_000_000, 1024, need + 1, 10**9)


class FakeStore:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.searched: list[tuple[str, int]] = []

    def create(self, dim: int) -> None:
        self.calls.append(f'create {dim}')

    def load(self, vectors: np.ndarray, meta: Any) -> None:
        self.calls.append(f'load {len(vectors)} {sorted(meta)}')

    def build_hnsw(self, spec: VectorIndexSpec) -> None:
        self.calls.append(f'hnsw m={spec.m} efc={spec.ef_construction}')

    def build_filters(self) -> None:
        self.calls.append('filters')

    def search(self, vector: np.ndarray, flt: FilterSpec, ef: int) -> int:
        self.searched.append((flt.name, ef))
        return 3 if flt.name == 'sel01' else 10  # a very selective filter can come back short

    def size_bytes(self) -> int:
        return 4_000_000

    def settings(self) -> dict[str, str]:
        return {'server_version': '17'}


def test_the_row_builds_in_order_and_times_each_filter_at_each_ef() -> None:
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((2000, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    names = np.array([f'c{i % 5}' for i in range(2000)])
    ticks = iter(range(10_000))
    store = FakeStore()
    plan = vec.Plan(ef_values=(40, 160), queries=20, repetitions=3, warm_up=2)
    row = vec.run_row(
        store,
        vectors,
        names,
        VectorIndexSpec(),
        plan,
        lambda: {'current': 5, 'anon': 3},
        clock=lambda: float(next(ticks)),
        load_avg=lambda: 1.25,
        memory_every=0.01,
    )
    assert store.calls[0] == 'create 8'
    assert store.calls[1].startswith('load 2000 [')
    assert store.calls[2:] == ['hnsw m=16 efc=128', 'filters']
    cells = {(c['filter'], c['ef_search']): c for c in row['latency']}
    assert {f for f, _ in cells} == set(vec.FILTER_NAMES)
    assert len(cells) == len(vec.FILTER_NAMES) * 2
    cell = cells[('sel01', 40)]
    assert len(cell['repetitions']) == 3
    assert cell['repetitions'][0]['load_avg'] == 1.25
    assert cell['repetitions'][0]['short_results'] == 20
    assert cells[('none', 40)]['repetitions'][0]['short_results'] == 0
    assert row['hnsw_build_s'] > 0
    assert row['load_s'] > 0
    assert row['size_bytes_per_vector'] == 2000
    assert row['peak_memory_bytes']['current'] == 5
    assert 'recall' in row
    assert 'not measured' in row['recall']
    assert not any(k.startswith('recall@') for c in row['latency'] for k in c)


def test_filter_columns_cover_what_the_adapter_writes() -> None:
    meta = vec.make_meta(1000, np.array(['c1'] * 1000))
    assert set(meta) == set(vec.FILTER_COLUMNS)
    assert [f.name for f in vec.pick_filters(meta)] == [
        'none',
        'project',
        'project_class',
        'review_default',
        'sel01',
    ]


def test_peak_memory_keeps_the_highest_value_of_each_field() -> None:
    readings = iter(
        [{'current': 5, 'anon': 1}, {'current': 9, 'anon': 0}, {'current': 2, 'anon': 4}]
    )
    done = threading.Event()

    def read() -> dict[str, int]:
        found = next(readings, None)
        if found is None:
            done.set()
            return {'current': 0, 'anon': 0}
        return found

    sampler = vec.PeakMemory(read, every=0.001)
    sampler.start()
    assert done.wait(10)
    assert sampler.stop() == {'current': 9, 'anon': 4}


def test_the_data_size_leaves_out_the_private_database_folder(tmp_path: Path) -> None:
    # PostgreSQL keeps its data folder readable by its own user only; the database is measured
    # inside its container (database_bytes), so the folder size leaves that folder out.
    (tmp_path / 'store').mkdir()
    (tmp_path / 'store' / 'a.bin').write_bytes(b'x' * 5000)
    private = tmp_path / 'postgres' / '18' / 'docker'
    private.mkdir(parents=True)
    (private / 'pg.bin').write_bytes(b'y' * 9000)
    private.chmod(0o000)
    try:
        size = holds.data_dir_bytes(tmp_path)
    finally:
        private.chmod(0o700)
    assert 5000 <= size < 9000


class UndatedLibraryApi:
    def get(self, path: str) -> dict[str, Any]:
        return {
            'total': 2000,
            'undated_count': 2000,
            'buckets': [
                {
                    'key': 'undated',
                    'label': 'No date',
                    'count': 2000,
                    'first_taken_local': None,
                    'last_taken_local': None,
                }
            ],
        }


def test_an_undated_library_times_its_undated_list_and_a_search_with_no_date_range() -> None:
    # a COCO group has no capture dates: the "No date" bucket is the list a person scrolls, and a date
    # filter would be asked with the text None (the API answers 400)
    ctx = reads.discover(UndatedLibraryApi(), '/p')
    assert ctx['rows'] == 2000
    assert ctx['month'] == 'undated'
    paths = reads.row_paths(ctx, 'a person', 8)
    assert 'None' not in paths['search']
    assert 'taken_' not in paths['search']
    assert paths['timeline_photos'] == '/library/timeline/photos?bucket=undated&limit=200'


class MostlyUndatedLibraryApi:
    """A library like the minimal install's: a few dated months and a large undated list."""

    def get(self, path: str) -> dict[str, Any]:
        return {
            'total': 2386,
            'undated_count': 2067,
            'buckets': [
                {
                    'key': '2007-08',
                    'count': 63,
                    'first_taken_local': '2007-08-01T00:00:00',
                    'last_taken_local': '2007-08-30T00:00:00',
                },
                {
                    'key': '2007-07',
                    'count': 256,
                    'first_taken_local': '2007-07-01T00:00:00',
                    'last_taken_local': '2007-07-30T00:00:00',
                },
                {
                    'key': 'undated',
                    'count': 2067,
                    'first_taken_local': None,
                    'last_taken_local': None,
                },
            ],
        }


def test_every_install_times_its_largest_bucket_whether_dated_or_not() -> None:
    # one rule on every install, so two installs time the same kind of list: an undated library and a
    # mostly undated one both time their undated list, not one the "No date" list and the other a month
    # of 63 photos; the search keeps the dated range
    ctx = reads.discover(MostlyUndatedLibraryApi(), '/p')
    assert ctx['rows'] == 2386
    assert (ctx['month'], ctx['month_count']) == ('undated', 2067)
    assert (ctx['taken_from'], ctx['taken_to']) == ('2007-07-01T00:00:00', '2007-08-30T00:00:00')


def test_the_database_size_reads_the_role_and_database_from_the_container(monkeypatch) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **_kw: Any) -> Any:
        calls.append(argv)
        out = {'POSTGRES_USER': 'op_super\n', 'POSTGRES_DB': 'openprocessor\n'}.get(
            argv[-1], '1234\n'
        )
        return type('R', (), {'stdout': out})()

    monkeypatch.setattr(holds.subprocess, 'run', run)
    assert holds.database_bytes('pg', None, None) == 1234
    psql = calls[-1]
    assert psql[psql.index('-U') + 1] == 'op_super'
    assert psql[psql.index('-d') + 1] == 'openprocessor'
