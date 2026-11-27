"""The chapter 8 memories evaluation kit (lane EK8): registered bars, the plan, the rows."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from icalendar import Calendar

from scripts.bench import (
    _eval_life_data as data,
    library_eval_memories as mem,
    library_eval_memories_life as life,
)


def test_every_row_has_its_bars_registered_and_printed(capsys: pytest.CaptureFixture[str]) -> None:
    assert set(life.ROW_BARS) == set(life.ROWS)
    assert all(bars for bars in life.ROW_BARS.values())
    assert life.main(['--bars']) == 0
    printed = json.loads(capsys.readouterr().out)
    assert set(printed['bars']) == set(life.ROWS)
    assert printed['traditions_expected'] == 4


def test_help_lists_every_row(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        life.main(['--help'])
    out = capsys.readouterr().out
    assert all(row in out for row in life.ROWS)


# ------------------------------------------------------------------ the plan

SERIES = 91  # 45 event series of 45 photos and 46 small ones of 8, as chapter 5's kit makes them
SEED = 3


def _manifest() -> list[dict[str, Any]]:
    photos: list[dict[str, Any]] = []
    for k in range(SERIES):
        big = k % 2 == 0
        for i in range(45 if big else 8):
            face = i < (25 if big else 8)
            kind = 'face' if face else ('utility' if big and i < 28 else 'fill')
            identity = f'id{(k * 7 + i) % 60}' if face else None
            photos.append(
                {
                    'file': f'{len(photos):06d}.jpg',
                    'series': k,
                    'kind': kind,
                    'identity': identity,
                    'excluded': identity is not None and int(identity[2:]) % 2 == 0,
                    'main_box': None,
                }
            )
    return photos


def _plan(seed: int = SEED, spare: int = 400) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    photos = _manifest()
    ics = mem.calendar_ics(SERIES)
    plan = data.plan_life(
        photos, data.windows_of(ics), [f'{i:012d}.jpg' for i in range(spare)], seed
    )
    return photos, plan, ics


def test_the_plan_is_the_same_for_the_same_seed_and_differs_for_another() -> None:
    assert _plan()[1] == _plan()[1]
    assert _plan(seed=SEED + 1)[1] != _plan()[1]


def test_roles_have_the_counts_of_the_card_and_never_collide() -> None:
    _photos, plan, _ = _plan()
    assert len(plan['all_late']) == data.ALL_LATE_SERIES
    assert len(plan['named_in']) == data.NAMED_IN
    assert len(plan['named_out']) == data.NAMED_OUT
    assert len(plan['private']) == data.PRIVATE
    assert len(set(plan['private']) & set(plan['named_in'])) == data.PRIVATE_NAMED
    assert len(plan['edge']) == data.EDGE_SERIES
    assert not set(plan['all_late']) & (set(plan['named_in']) | set(plan['named_out']))
    assert not set(plan['private']) & set(plan['all_late'])


def test_a_named_title_names_an_identity_in_the_series_or_one_that_is_not() -> None:
    photos, plan, _ = _plan()
    in_series = {k: {p['identity'] for p in photos if p['series'] == k} for k in range(SERIES)}
    excluded = {p['identity'] for p in photos if p['excluded']}
    for k in plan['named_in']:
        assert plan['named'][str(k)] in in_series[k] - excluded
    for k in plan['named_out']:
        who = plan['named'][str(k)]
        assert who not in in_series[k]
        assert who not in excluded
    assert set(plan['labels']) == set(plan['named'].values())
    assert len(set(plan['labels'].values())) == len(plan['labels'])


def test_every_series_holds_back_a_tenth_with_an_eligible_photo_and_three_hold_back_all() -> None:
    photos, plan, _ = _plan()
    late = set(plan['late'])
    by_file = {p['file']: p for p in photos}
    for k in range(SERIES):
        rows = [p for p in photos if p['series'] == k]
        held = [p for p in rows if p['file'] in late]
        if k in plan['all_late']:
            assert len(held) >= len(rows) - len(plan['by_hand'])
        else:
            assert len(held) == max(1, len(rows) // data.HOLD_BACK_EVERY)
            assert any(data.eligible(p) for p in held)
    assert not late & set(plan['by_hand'])
    assert all(by_file[f]['kind'] == 'utility' for f in plan['by_hand'])
    assert len(plan['by_hand']) == data.BY_HAND


def test_the_held_back_set_is_what_the_first_ingest_leaves_out() -> None:
    photos, plan, _ = _plan()
    first = [p for p in photos if p['file'] not in set(plan['late'])]
    assert set(plan['late']).isdisjoint(p['file'] for p in first)
    assert len(first) + len(plan['late']) == len(photos)


def test_the_rewritten_calendar_keeps_one_entry_per_series_and_adds_five_repeating() -> None:
    _, plan, ics = _plan()
    out = Calendar.from_ical(data.rewrite_ics(ics, plan))
    entries = list(out.walk('VEVENT'))
    uids = Counter(str(e['UID']) for e in entries)
    assert max(uids.values()) == 1
    series = [e for e in entries if str(e['UID']).startswith('series-')]
    assert len(series) == SERIES
    assert sum(str(e.get('CLASS', '')) == 'PRIVATE' for e in series) == data.PRIVATE
    assert (
        sum(str(e['SUMMARY']).startswith('Visit ') for e in series)
        == data.NAMED_IN + data.NAMED_OUT
    )
    repeating = [e for e in entries if e.get('RRULE') is not None]
    assert len(repeating) == len(data.TRADITIONS) == 5
    assert all(list(e.get('RRULE', {}).get('FREQ', [])) == ['YEARLY'] for e in repeating)
    kinds = Counter(
        'timed'
        if isinstance(e.decoded('DTSTART'), datetime)
        else (e.decoded('DTEND') - e.decoded('DTSTART')).days
        for e in repeating
    )
    assert kinds == {'timed': 2, 3: 2, 1: 1}


def test_every_repeating_series_has_photos_in_at_least_three_years() -> None:
    _, plan, _ = _plan()
    for t in plan['traditions']:
        assert len({p['year'] for p in t['photos']}) >= 3
        assert len(t['photos']) == len(data.TRADITION_YEARS) * data.TRADITION_PHOTOS
    fills = [p['fill'] for t in plan['traditions'] for p in t['photos']]
    fills += [p['fill'] for p in plan['edge_photos']]
    assert len(set(fills)) == len(fills)


def test_a_fill_set_without_room_for_the_extra_photos_refuses() -> None:
    with pytest.raises(mem.SampleTooSmallError, match='needs more'):
        _plan(spare=10)


def test_times_and_series_index_follow_chapter_5s_layout() -> None:
    photos = _manifest()
    times = data.times_of(photos)
    assert times[photos[0]['file']] == mem.taken(0, 0)
    assert times[photos[1]['file']] == mem.taken(0, 1)
    start = mem.FIRST_SERIES + timedelta(days=5 * mem.SERIES_SPACING_DAYS)
    assert data.series_index(start.date()) == 5
    assert data.series_index((start + timedelta(days=1)).date()) is None


def test_prepare_moves_the_held_back_files_and_copies_the_extra_photos(tmp_path: Path) -> None:
    work, fill = tmp_path / 'work', tmp_path / 'fill'
    work.mkdir()
    fill.mkdir()
    photos = _manifest()
    for p in photos:
        (work / p['file']).write_bytes(b'x')
    (work / 'manifest.json').write_text(json.dumps({'photos': photos}))
    (work / 'calendar.ics').write_text(mem.calendar_ics(SERIES))
    names = [f'{i:012d}.jpg' for i in range(1200)]
    for n in names:
        (fill / n).write_bytes(b'f')
    written: dict[str, str] = {}
    spare_from = sum(p['kind'] == 'fill' for p in photos)
    summary = life.prepare_life(
        work, fill, names, SEED, lambda path, taken: written.update({path.name: taken})
    )
    plan = json.loads((work / 'life_manifest.json').read_text())['plan']
    late = set(plan['late'])
    assert summary['held_back'] == len(late)
    assert sorted(p.name for p in (work / 'late').iterdir()) == sorted(late)
    assert not any((work / f).exists() for f in late)
    kept = json.loads((work / 'manifest.json').read_text())['photos']
    assert not late & {p['file'] for p in kept}
    full = json.loads((work / 'life_manifest.json').read_text())['photos']
    assert Counter(p['group'] for p in full)['late'] == len(late)
    extra = [p for p in full if p['group'] in ('edge', 'tradition')]
    assert len(extra) == summary['extra_photos'] == len(written)
    assert all(
        (work / p['file']).is_file() and written[Path(p['file']).name] == p['taken'] for p in extra
    )
    assert {p['fill'] for p in extra}.isdisjoint(names[:spare_from])
    assert 'Visit ' in (work / 'calendar.ics').read_text()


# ------------------------------------------------------------------ the rows, against a fake stack


class Stack:
    """A fake API over a prepared library: ingest gives ids, the albums hold what the product would."""

    def __init__(self, work: Path) -> None:
        life_manifest = json.loads((work / 'life_manifest.json').read_text())
        self.photos: list[dict[str, Any]] = life_manifest['photos']
        self.plan = life_manifest['plan']
        self.windows = data.windows_of((work / 'calendar.ics').read_text())
        self.albums: dict[str, int] = {}
        self.extra: dict[int, set[str]] = {}
        self.drop: set[str] = set()
        self.entries = {k: f'entry{k}' for k in range(SERIES)}
        self.missing_route = False
        self.root = str(work)

    def _id(self, file: str) -> str:
        return f'id-{file}'

    def _album(self, k: int) -> set[str]:
        held = {
            self._id(p['file'])
            for p in self.photos
            if p['series'] == k and p['group'] in ('base', 'edge') and data.eligible(p)
        }
        return (held | self.extra.get(k, set())) - self.drop

    def get(self, path: str, **params: Any) -> Any:
        if path.startswith('/jobs/'):
            return {'status': 'completed'}
        if path == '/library/meanings/status':
            return {'state': 'on'}
        if path == '/library/calendar/accounts':
            return {'accounts': []}
        if path.endswith('/sources'):
            return {'sources': [{'source_id': 's', 'enabled': True}]}
        if path == '/library/calendar/events':
            lo, hi = params['from'], params['to']
            rows = [
                {
                    'calendar_event_id': self.entries[k],
                    'start': self.windows[k][0].isoformat(),
                    'event_type': 'default',
                }
                for k in sorted(self.entries)
                if lo <= self.windows[k][0].date().isoformat() <= hi
            ]
            return {'events': rows, 'next_cursor': None}
        if path == '/library/timeline/buckets':
            return {'buckets': [{'key': '2019-02'}], 'undated_count': 0}
        if path.endswith('/photos'):
            k = self.albums[path.split('/')[-2]]
            return {'photos': [{'image_id': i} for i in self._album(k)], 'next_cursor': None}
        raise AssertionError(path)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/ingest/image':
            file = body['path'].removeprefix(self.root + '/')
            return {'status': 'success', 'image_id': self._id(file)}
        if path == '/library/calendar/albums':
            if self.missing_route:
                request = httpx.Request('POST', 'http://stack' + path)
                response = httpx.Response(404, json={'detail': 'Not Found'}, request=request)
                raise httpx.HTTPStatusError('x', request=request, response=response)
            k = next(k for k, e in self.entries.items() if e == body['calendar_event_id'])
            self.albums[f'album{k}'] = k
            return {'smart_album_id': f'album{k}', 'state': 'saved'}
        return {'id': 'job', 'sweep_job_id': None}

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        return {}

    def post_file(self, path: str, name: str, content: bytes) -> Any:
        return {'account_id': 'acc'}


@pytest.fixture
def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Stack, Path]:
    work, fill = tmp_path / 'work', tmp_path / 'fill'
    work.mkdir()
    fill.mkdir()
    photos = _manifest()
    for p in photos:
        (work / p['file']).write_bytes(b'x')
    (work / 'manifest.json').write_text(json.dumps({'photos': photos}))
    (work / 'calendar.ics').write_text(mem.calendar_ics(SERIES))
    names = [f'{i:012d}.jpg' for i in range(1200)]
    for n in names:
        (fill / n).write_bytes(b'f')
    life.prepare_life(work, fill, names, SEED, lambda path, taken: None)
    monkeypatch.setattr(mem, 'exclude', lambda *a, **k: (set(), {}, set()))
    monkeypatch.setattr(mem, 'set_memories_profile', lambda *a, **k: None)
    return Stack(work), work


def _albums(stack: Stack, work: Path, plain: bool = False) -> list[dict[str, Any]]:
    run = life.prepare_run(stack, work, str(work), plain)
    return life.row_albums(run)


def _by_bar(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r['bar']: r for r in rows}


def test_albums_of_a_clean_library_pass_and_a_utility_photo_inside_a_window_is_not_foreign(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    rows = _by_bar(_albums(fake, work))
    assert {r['verdict'] for r in rows.values()} == {'pass'}, rows
    assert rows[life.ALBUM_FOREIGN.name]['k'] == 0
    assert rows[life.ALBUM_RECALL.name]['rate'] == 1.0
    assert rows[life.ALBUM_UTILITY.name]['n'] > 0
    assert life.exit_code(list(rows.values())) == 0


def test_a_utility_photo_in_an_album_fails_the_utility_row_only(stack: tuple[Stack, Path]) -> None:
    fake, work = stack
    utility = next(
        p
        for p in fake.photos
        if p['kind'] == 'utility' and p['series'] == 0 and p['group'] == 'base'
    )
    fake.extra[0] = {fake._id(utility['file'])}
    rows = _by_bar(_albums(fake, work))
    assert rows[life.ALBUM_UTILITY.name]['verdict'] == 'fail'
    assert rows[life.ALBUM_FOREIGN.name]['verdict'] == 'pass'


def test_an_excluded_identity_photo_in_an_album_fails_the_excluded_row(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    hidden = next(
        p for p in fake.photos if p['excluded'] and p['series'] == 0 and p['group'] == 'base'
    )
    fake.extra[0] = {fake._id(hidden['file'])}
    rows = _by_bar(_albums(fake, work))
    assert rows[life.ALBUM_EXCLUDED.name]['verdict'] == 'fail'


def test_missing_and_foreign_photos_miss_recall_and_the_foreign_bar(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    base = [p for p in fake.photos if p['group'] == 'base' and data.eligible(p)]
    fake.drop = {fake._id(p['file']) for p in base[::5]}
    other = [p for p in base if p['series'] == 1]
    fake.extra[0] = {fake._id(p['file']) for p in other}
    rows = _by_bar(_albums(fake, work))
    assert rows[life.ALBUM_RECALL.name]['verdict'] == 'fail'
    assert rows[life.ALBUM_FOREIGN.name]['k'] >= len(other) - len(fake.drop)


def test_the_plain_window_counts_the_edge_photos_the_albums_lead_and_tail_pull_in(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    default = _by_bar(_albums(fake, work))
    plain = _by_bar(_albums(fake, work, plain=True))
    assert default[life.ALBUM_FOREIGN.name]['k'] == 0
    assert plain[life.ALBUM_FOREIGN.name]['k'] == 2 * data.EDGE_SERIES
    assert plain[life.ALBUM_FOREIGN.name]['window'] == 'plain'


def test_a_route_the_build_does_not_serve_is_exit_8_and_names_it(
    stack: tuple[Stack, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake, work = stack
    fake.missing_route = True
    with pytest.raises(SystemExit) as exit_info:
        _albums(fake, work)
    assert exit_info.value.code == 8
    assert 'POST calendar/albums' in capsys.readouterr().err


def test_a_sample_under_its_minimum_exits_3(stack: tuple[Stack, Path]) -> None:
    fake, work = stack
    fake.entries = {k: f'entry{k}' for k in range(5)}
    rows = _albums(fake, work)
    assert {r['verdict'] for r in rows} == {'too_few'}
    assert life.exit_code(rows) == 3
