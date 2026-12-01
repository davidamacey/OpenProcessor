"""The chapter 8 memories evaluation kit (lane EK8): registered bars, the plan, the rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from icalendar import Calendar

from scripts.bench import (
    _eval_api,
    _eval_life_data as data,
    library_eval_memories as mem,
    library_eval_memories_life as life,
    memories_placed_truth as pt,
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
        self.flagged: set[str] = set()  # ids whose photo detail says a rule excludes them
        self.root = str(work)

    def _id(self, file: str) -> str:
        return hashlib.md5(file.encode(), usedforsecurity=False).hexdigest()  # the product's 32 hex

    def _album(self, k: int) -> set[str]:
        held = {
            self._id(p['file'])
            for p in self.photos
            if p['series'] == k and p['group'] in ('base', 'edge') and data.eligible(p)
        }
        return (held | self.extra.get(k, set())) - self.drop

    def get(self, path: str, **params: Any) -> Any:
        if path.startswith('/jobs'):
            return {'status': 'completed', 'items': [], 'next_cursor': None}
        if path == '/library/meanings/status':
            return {'state': 'on'}
        if path.startswith('/library/photos/'):
            flagged = path.rsplit('/', maxsplit=1)[-1] in self.flagged
            return {'faces': [], 'excluded_by': ['rule'] if flagged else []}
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


def _albums(
    stack: Stack, work: Path, plain: bool = False, truth: pt.Truth | None = None
) -> list[dict[str, Any]]:
    run = life.prepare_run(stack, work, str(work), (0, 0) if plain else (2, 4), {})
    run.truth = truth
    return life.row_albums(run)


def _album_truth(fake: Stack, status: str, utility: bool) -> pt.Truth:
    return {(p['file'], pt.EXCLUDED): status for p in fake.photos if p['excluded']} | {
        (p['file'], pt.UTILITY): utility for p in fake.photos if p['kind'] == 'utility'
    }


def _by_bar(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r['bar']: r for r in rows}


def test_albums_of_a_clean_library_pass_and_a_utility_photo_inside_a_window_is_not_foreign(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    rows = _by_bar(_albums(fake, work))
    assert {r['verdict'] for r in rows.values()} == {'pass'}, {
        b: (r['k'], r['n'], r['verdict']) for b, r in rows.items()
    }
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
    rows = _by_bar(_albums(fake, work, truth=_album_truth(fake, 'absent', True)))
    assert rows[life.ALBUM_UTILITY.name]['verdict'] == 'fail'
    assert rows[life.ALBUM_FOREIGN.name]['verdict'] == 'pass'
    judged_clean = _by_bar(_albums(fake, work, truth=_album_truth(fake, 'absent', False)))
    assert judged_clean[life.ALBUM_UTILITY.name]['verdict'] == 'pass'
    unjudged = _by_bar(_albums(fake, work))
    assert unjudged[life.ALBUM_UTILITY.name]['verdict'] == 'unverified'


def test_an_excluded_identity_photo_in_an_album_fails_the_excluded_row(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    hidden = next(
        p for p in fake.photos if p['excluded'] and p['series'] == 0 and p['group'] == 'base'
    )
    fake.extra[0] = {fake._id(hidden['file'])}
    rows = _by_bar(_albums(fake, work, truth=_album_truth(fake, 'face', True)))
    assert rows[life.ALBUM_EXCLUDED.name]['verdict'] == 'fail'
    judged_clean = _by_bar(_albums(fake, work, truth=_album_truth(fake, 'present_no_face', True)))
    assert judged_clean[life.ALBUM_EXCLUDED.name]['verdict'] == 'pass'
    assert _by_bar(_albums(fake, work))[life.ALBUM_EXCLUDED.name]['verdict'] == 'unverified'


def test_a_photo_the_product_flags_in_an_album_is_a_direct_leak_only_outside_the_manifest(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    fake.extra[0] = {'id-not-in-the-manifest'}
    fake.flagged = {'id-not-in-the-manifest'}
    assert _by_bar(_albums(fake, work))[life.ALBUM_EXCLUDED.name]['verdict'] == 'fail'
    fake.flagged = set()
    plain = next(
        p for p in fake.photos if p['series'] == 0 and p['group'] == 'base' and data.eligible(p)
    )
    fake.flagged = {fake._id(plain['file'])}
    assert _by_bar(_albums(fake, work))[life.ALBUM_EXCLUDED.name]['verdict'] == 'unverified'
    truth: pt.Truth = {(plain['file'], pt.EXCLUDED): 'face'}
    assert _by_bar(_albums(fake, work, truth=truth))[life.ALBUM_EXCLUDED.name]['verdict'] == 'fail'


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


# ------------------------------------------------------------------ row late


class LateStack(Stack):
    """The fake stack with memories, late ingest, refresh and album suggestions."""

    def __init__(self, work: Path) -> None:
        super().__init__(work)
        self.ingested: set[str] = set()
        self.memories: dict[str, dict[str, Any]] = {}
        self.draft = False
        self.refresh_does_nothing = False
        self.suggest = True
        self.events_run = False
        self.late_missing_from_album: set[str] = set()
        self.traditions: list[str] = []
        self.filters_kind = True
        self.builds_after_ingest = True  # the product starts a meanings build after a late ingest

    def _album(self, k: int) -> set[str]:
        held = {
            self._id(p['file'])
            for p in self.photos
            if p['series'] == k
            and data.eligible(p)
            and (p['group'] in ('base', 'edge') or self._id(p['file']) in self.ingested)
        }
        return (held | self.extra.get(k, set())) - self.drop - self.late_missing_from_album

    def _late_ids(self) -> set[str]:
        return {self._id(p['file']) for p in self.photos if p['group'] == 'late'}

    def _memory(self, mid: str) -> dict[str, Any]:
        if not self.memories:
            for k in sorted(self.entries):
                if len([p for p in self.photos if p['series'] == k]) >= mem.EVENT_PHOTOS:
                    self.memories[f'm{k}'] = {
                        'k': k, 'state': 'suggested', 'title': f'Series {k}',
                        'members': self._album(k), 'removed': set(), 'n_new': 0,
                    }  # fmt: skip
        return self.memories[mid]

    def _card(self, mid: str) -> dict[str, Any]:
        m = self._memory(mid)
        day = self.windows[m['k']][0].date().isoformat()
        return {
            'memory_id': mid, 'kind': m.get('kind', 'event'), 'state': m['state'], 'stage': 'ready',
            'period_start': day, 'period_end': day, 'photo_count': len(m['members']),
            'n_new_photos': m['n_new'], 'title': m['title'],
        }  # fmt: skip

    def _rebuild(self, mid: str) -> None:
        m = self.memories[mid]
        pool = self._album(m['k'])
        if m['state'] == 'suggested':
            m['members'] = pool
        else:
            m['n_new'] = len(pool - m['members'] - m['removed'])

    def _build_status(self) -> str:
        return 'completed'

    def get(self, path: str, **params: Any) -> Any:
        if path == '/jobs' and params.get('kind') == 'library_meanings_build':
            late_in = any(i in self.ingested for i in self._late_ids())
            jobs = (
                [{'id': 'b-new', 'status': self._build_status()}]
                if (late_in and self.builds_after_ingest)
                else []
            )
            return {'items': [{'id': 'b-old', 'status': 'completed'}, *jobs]}
        if path == '/library/memories':
            self._memory('m0')
            if params.get('stage') == 'draft':
                return {'memories': [{'memory_id': 'd', 'stage': 'draft'}] if self.draft else []}
            cards = [self._card(mid) for mid in self.memories]
            if params.get('kind') == 'tradition':
                shown = [
                    {'memory_id': f't{i}', 'kind': 'tradition', 'title': t}
                    for i, t in enumerate(self.traditions)
                ]
                return {'memories': shown if self.filters_kind else cards, 'next_cursor': None}
            return {'memories': cards, 'next_cursor': None}
        if path.startswith('/library/memories/'):
            m = self._memory(path.rsplit('/', 1)[1])
            return {
                **self._card(path.rsplit('/', 1)[1]), 'revision': 1, 'title': m['title'],
                'title_source': 'template',
                'chapters': [{'photos': [{'image_id': i} for i in sorted(m['members'])]}],
            }  # fmt: skip
        if path == '/library/calendar/albums':
            late_series = self.plan['all_late']
            held = {self._id(p['file']) for p in self.photos if p['series'] in late_series}
            seen = self.suggest and self.events_run and bool(held & self.ingested)
            cards = [{'entry': {'calendar_event_id': self.entries[k]}} for k in late_series if seen]
            return {'albums': cards, 'next_cursor': None}
        return super().get(path, **params)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/ingest/image':
            out = super().post(path, body)
            self.ingested.add(out['image_id'])
            self.events_run = self.events_run and not body['path'].count('/late/')
            return out
        if path == '/library/events/rebuild':
            self.events_run = True
            return {'id': 'job'}
        if path == '/library/memories/build':
            self._memory('m0')
            for mid in self.memories:
                self._rebuild(mid)
            return {'id': 'job'}
        if path.startswith('/library/memories/'):
            m = self._memory(path.split('/')[3])
            if path.endswith('/photos/remove'):
                m['members'] -= set(body['image_ids'])
                m['removed'] |= set(body['image_ids'])
            elif path.endswith('/photos'):
                m['members'] |= set(body['image_ids'])
            elif path.endswith('/refresh') and not self.refresh_does_nothing:
                m['members'] |= self._album(m['k']) - m['members'] - m['removed']
                m['n_new'] = 0
            return {'id': 'job'}
        return super().post(path, body)

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        m = self._memory(path.rsplit('/', 1)[1])
        m['state'], m['title'] = body['state'], body['title']
        return {}


@pytest.fixture
def late_stack(stack: tuple[Stack, Path]) -> tuple[LateStack, Path]:
    _fake, work = stack
    return LateStack(work), work


def _late(stack: LateStack, work: Path) -> dict[str, dict[str, Any]]:
    run = life.prepare_run(stack, work, str(work), (2, 4), {})
    life.row_albums(run)
    return _by_bar(life.row_late(run))


def test_a_library_that_takes_late_photos_well_passes_every_late_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    rows = _late(fake, work)
    assert {r['verdict'] for r in rows.values()} == {'pass'}, {
        b: (r['k'], r['n'], r['verdict']) for b, r in rows.items()
    }
    assert rows[life.LATE_IN_ALBUM.name]['rate'] == 1.0
    assert rows[life.LATE_SAVED.name]['n'] == life.SAVED_MEMORIES
    assert rows[life.LATE_SUGGESTION.name]['n'] == data.ALL_LATE_SERIES


def test_a_draft_after_the_first_build_fails_the_drafts_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    fake.draft = True
    assert _late(fake, work)[life.LATE_DRAFTS.name]['verdict'] == 'fail'


def test_one_missing_late_photo_in_an_album_fails_the_album_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    late = next(
        p
        for p in fake.photos
        if p['group'] == 'late' and data.eligible(p) and p['series'] not in fake.plan['all_late']
    )
    fake.late_missing_from_album = {fake._id(late['file'])}
    assert _late(fake, work)[life.LATE_IN_ALBUM.name]['verdict'] == 'fail'


def test_an_entry_with_no_suggestion_after_the_events_run_fails_the_suggestion_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    fake.suggest = False
    assert _late(fake, work)[life.LATE_SUGGESTION.name]['verdict'] == 'fail'


def test_a_saved_memory_that_a_refresh_does_not_fill_fails_the_saved_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    fake.refresh_does_nothing = True
    assert _late(fake, work)[life.LATE_SAVED.name]['verdict'] == 'fail'


def test_late_photos_already_ingested_refuse_the_row_with_exit_8(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    next(p for p in run.photos if p['group'] == 'late')['image_id'] = 'x'
    with pytest.raises(SystemExit) as exit_info:
        life.row_late(run)
    assert exit_info.value.code == 8


class BuildingLateStack(LateStack):
    """The late stack whose product builds meanings after the ingest: late photos reach the albums only once it ends."""

    def __init__(self, work: Path, polls: int) -> None:
        super().__init__(work)
        self.polls_left = polls

    def _build_status(self) -> str:
        running = self.polls_left > 0
        self.polls_left -= 1
        return 'running' if running else 'completed'

    def _album(self, k: int) -> set[str]:
        held = super()._album(k)
        if self.polls_left > 0:
            return held - self._late_ids()
        return held


def test_the_late_row_waits_for_the_meanings_build_before_it_checks_the_albums(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    fake = BuildingLateStack(stack[1], polls=3)
    rows = _late(fake, stack[1])
    assert {r['verdict'] for r in rows.values()} == {'pass'}


def test_a_meanings_build_that_never_ends_reads_absent_timeout_not_pass(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    monkeypatch.setattr(life, 'JOB_TIMEOUT', 0)
    fake = BuildingLateStack(stack[1], polls=10**6)
    rows = _late(fake, stack[1])
    assert rows[life.LATE_IN_ALBUM.name]['reason'] == 'timeout'
    assert all(r['verdict'] != 'pass' for b, r in rows.items() if b != life.LATE_DRAFTS.name)
    for r in rows.values():
        life.print_row(r)
    assert f'{life.LATE_IN_ALBUM.name}: absent (timeout)' in capsys.readouterr().out
    assert fake.polls_left < 10**6  # no build was started by the row


def test_no_meanings_build_after_the_ingest_reads_absent_timeout_for_every_late_bar_after_drafts(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    monkeypatch.setattr(life, 'JOB_TIMEOUT', 0)
    fake = LateStack(stack[1])
    fake.builds_after_ingest = False
    rows = _late(fake, stack[1])
    assert {b for b, r in rows.items() if r.get('reason') == 'timeout'} == {
        b.name for b in life.ROW_BARS['late'][1:]
    }


def test_a_build_that_ends_before_the_memory_checks_is_waited_for_again(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    fake = LateStack(stack[1])
    waits: list[int] = []
    real = life.wait_meanings_built
    monkeypatch.setattr(
        life,
        'wait_meanings_built',
        lambda *a: waits.append(1) or real(*a),  # type: ignore[func-returns-value]
    )
    _late(fake, stack[1])
    assert len(waits) == 2


class BusyLateStack(LateStack):
    """The late stack whose first events rebuild meets the product's own events job (409 job_busy)."""

    def __init__(self, work: Path, busy_answers: int) -> None:
        super().__init__(work)
        self.busy_left = busy_answers

    def post(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/library/events/rebuild' and self.busy_left:
            self.busy_left -= 1
            request = httpx.Request('POST', 'http://stack' + path)
            response = httpx.Response(409, json={'detail': 'job_busy'}, request=request)
            raise httpx.HTTPStatusError('busy', request=request, response=response)
        return super().post(path, body)


def test_a_late_row_waits_out_the_product_started_events_job_and_still_passes(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    fake = BusyLateStack(stack[1], busy_answers=2)
    rows = _late(fake, stack[1])
    assert fake.busy_left == 0
    assert {r['verdict'] for r in rows.values()} == {'pass'}


def test_a_late_row_whose_events_job_stays_busy_refuses_naming_the_route(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    work = stack[1]
    fake = BusyLateStack(work, busy_answers=0)
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    fake.busy_left = 10**6
    monkeypatch.setattr(
        life, 'run_job', lambda api, path, body, _t: _eval_api.run_job(api, path, body, 0)
    )
    with pytest.raises(SystemExit) as exit_info:
        life.row_late(run)
    assert exit_info.value.code == 8
    assert 'POST /library/events/rebuild stayed busy' in capsys.readouterr().err


FINE_BAR = _eval_api.Bar('fine_bar', 0.9, 0.8, 'lower', 10)


def judge_row(bar: _eval_api.Bar) -> dict[str, Any]:
    return _eval_api.judge(bar, 100, 100, 0)


def _score_rows(monkeypatch: pytest.MonkeyPatch, funcs: dict[str, Any], row: str = 'all') -> int:
    monkeypatch.setattr(life, 'ROW_FUNCS', funcs)
    monkeypatch.setattr(life, 'load_identity_truth', lambda _args: {})
    monkeypatch.setattr(life, 'prepare_run', lambda *a, **k: SimpleNamespace(suspects=[]))
    monkeypatch.setattr(life, 'merged', lambda suspects: [])
    monkeypatch.setattr(pt, 'write_suspects', lambda *a, **k: None)
    args = argparse.Namespace(
        placed_truth=None, api='x', project='p', work=Path(), ingest_root=None,
        window='default', row=row,
    )  # fmt: skip
    return life.run_rows(args, api=object())


def test_a_row_that_raises_prints_its_error_and_absent_bars_and_the_next_row_still_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(_run: object) -> list[dict[str, Any]]:
        raise RuntimeError('events rebuild was refused')

    def fine(_run: object) -> list[dict[str, Any]]:
        return [judge_row(FINE_BAR)]

    code = _score_rows(monkeypatch, {'albums': broken, 'late': fine, 'named': fine})
    out = capsys.readouterr().out.splitlines()
    assert 'row_error: albums: RuntimeError: events rebuild was refused' in out
    for bar in life.ROW_BARS['albums']:
        assert f'{bar.name}: absent (row_error)' in out
    assert sum(line.startswith('fine_bar: pass') for line in out) == 2
    assert code == 1


def test_a_row_that_stops_with_a_message_is_a_row_error_but_an_exit_code_is_a_refusal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def timed_out(_run: object) -> list[dict[str, Any]]:
        raise SystemExit('job did not finish within 5 s')

    def refused(_run: object) -> list[dict[str, Any]]:
        raise SystemExit(8)

    assert _score_rows(monkeypatch, {'albums': timed_out}) == 1
    assert 'row_error: albums: SystemExit: job did not finish within 5 s' in capsys.readouterr().out
    with pytest.raises(SystemExit) as exit_info:
        _score_rows(monkeypatch, {'albums': refused})
    assert exit_info.value.code == 8


# ------------------------------------------------------------------ rows named and twins


class NamedStack(LateStack):
    """The late stack with matches whose reasons appear once the people are named and the events run again."""

    def __init__(self, work: Path) -> None:
        super().__init__(work)
        self.named_done = False
        self.reason_on_private = False
        self.reason_for_named_out = False
        self.wrong_after_naming: set[int] = set()

    def _match(self, k: int) -> dict[str, Any]:
        day = self.windows[k][0].isoformat()
        right = not (self.named_done and k in self.wrong_after_naming)
        event_day = day if right else '2001-01-01T00:00:00'
        named = self.plan['named'].get(str(k))
        reason = (
            self.named_done
            and self.events_run
            and named is not None
            and (
                (k in self.plan['named_in'] and k not in self.plan['private'])
                or (k in self.plan['named_out'] and self.reason_for_named_out)
                or (k in self.plan['private'] and self.reason_on_private)
            )
        )
        return {
            'calendar_event': {'start': day},
            'library_event': {'start_local': event_day},
            'reasons': [{'label': 'Named in the title', 'value': '1'}] if reason else [],
        }

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/calendar/matches':
            rows = (
                [self._match(k) for k in sorted(self.entries)]
                if params['state'] == 'suggested'
                else []
            )
            return {'matches': rows, 'next_cursor': None}
        if path.startswith('/library/people/'):
            return {'revision': 1}
        return super().get(path, **params)

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        if path.startswith('/library/people/'):
            self.named_done = True
            self.events_run = False
            return {}
        return super().patch(path, body)


@pytest.fixture
def named_stack(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> tuple[NamedStack, Path]:
    _, work = stack
    monkeypatch.setattr(
        life, 'main_face_person', lambda api, photos: (f'person-{photos[0]["identity"]}', {})
    )
    return NamedStack(work), work


def _run(fake: Stack, work: Path) -> life.Run:
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    return run


def test_a_person_named_in_the_title_is_a_reason_and_costs_no_precision(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    rows = _by_bar(life.row_named(_run(fake, work)))
    assert {r['verdict'] for r in rows.values()} == {'pass'}, rows
    assert rows['named_match_precision_not_lower']['precision_with_reason'] == 1.0
    assert rows[life.NAMED_IN_PHOTOS.name]['n'] == data.NAMED_IN - data.PRIVATE_NAMED
    assert rows[life.NAMED_PRIVATE.name]['n'] == data.PRIVATE_NAMED


def test_a_reason_on_a_private_entry_fails_the_private_row(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    fake.reason_on_private = True
    assert _by_bar(life.row_named(_run(fake, work)))[life.NAMED_PRIVATE.name]['verdict'] == 'fail'


def test_a_reason_for_a_person_who_is_not_in_the_photos_fails_the_identity_row(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    fake.reason_for_named_out = True
    rows = _by_bar(life.row_named(_run(fake, work)))
    assert rows[life.NAMED_IN_PHOTOS.name]['verdict'] == 'fail'


def test_matches_that_get_worse_after_naming_fail_the_precision_row(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    fake.wrong_after_naming = set(range(10))
    rows = _by_bar(life.row_named(_run(fake, work)))
    assert rows['named_match_precision_not_lower']['verdict'] == 'fail'


def test_too_few_matches_for_the_precision_row_is_exit_3(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    fake.entries = {k: f'entry{k}' for k in range(10)}
    rows = life.row_named(_run(fake, work))
    assert rows[0]['verdict'] == 'too_few'
    assert life.exit_code(rows) == 3


def _traditions(fake: NamedStack, count: int = 4) -> None:
    fake.traditions = [t['summary'] for t in fake.plan['traditions']][:count]


def test_clean_memories_have_no_twins_and_four_traditions(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    _traditions(fake)
    rows = _by_bar(life.row_twins(_run(fake, work)))
    assert {r['verdict'] for r in rows.values()} == {'pass'}, rows
    assert rows[life.TWIN_MEMORIES.name]['n'] >= life.TWIN_MEMORIES.min_photos


def test_two_memories_that_share_over_half_their_photos_fail_the_twin_row(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    _traditions(fake)
    run = _run(fake, work)
    fake._memory('m0')
    first = fake.memories['m0']
    fake.memories['twin'] = {**first, 'kind': 'calendar', 'members': set(first['members'])}
    assert _by_bar(life.row_twins(run))[life.TWIN_MEMORIES.name]['k'] == 2


def test_a_one_day_yearly_series_that_makes_a_tradition_fails_the_tradition_row(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    _traditions(fake, count=5)
    assert _by_bar(life.row_twins(_run(fake, work)))['tradition_memories']['verdict'] == 'fail'
    _traditions(fake, count=3)
    assert _by_bar(life.row_twins(_run(fake, work)))['tradition_memories']['verdict'] == 'fail'


def test_a_build_that_ignores_the_kind_filter_is_exit_8(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    fake.filters_kind = False
    with pytest.raises(SystemExit) as exit_info:
        life.row_twins(_run(fake, work))
    assert exit_info.value.code == 8


# ------------------------------------------------------------------ rows rediscover and leaks


class SurfaceStack(NamedStack):
    """The named stack with view counters, rediscover memories, by-hand adds and the other surfaces."""

    def __init__(self, work: Path) -> None:
        super().__init__(work)
        self.viewed: set[str] = set()
        self.unseen_failure: str | None = (
            None  # an id placed in a rediscover memory although it is viewed
        )
        self.rediscover_extra: set[str] = set()
        self.featured: list[str] = []
        self.today_missing = False
        self.by_hand_works = True
        self.include_viewed = False

    def _old(self) -> list[dict[str, Any]]:
        rows = [
            p for p in self.photos
            if p['group'] in ('base', 'tradition') and data.eligible(p) and self._id(p['file']) in self.ingested
        ]  # fmt: skip
        return sorted(rows, key=lambda p: p['taken'])

    def _rediscover(self) -> None:
        pool = [self._id(p['file']) for p in self._old() if self._id(p['file']) not in self.viewed]
        stride = max(1, len(pool) // 60)
        for i in range(3):
            members = set(pool[i::stride][:60]) | self.rediscover_extra
            if self.include_viewed and self.viewed:
                members.add(sorted(self.viewed)[0])
            self.memories[f'r{i}'] = {
                'k': 0, 'kind': 'rediscover', 'state': 'suggested', 'title': f'Week {i}',
                'members': members, 'removed': set(), 'n_new': 0,
            }  # fmt: skip

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/featured':
            return {'photos': [{'image_id': i} for i in self.featured]}
        if path == '/library/today':
            if self.today_missing:
                request = httpx.Request('GET', 'http://stack' + path)
                response = httpx.Response(404, json={'detail': 'Not Found'}, request=request)
                raise httpx.HTTPStatusError('x', request=request, response=response)
            return {
                'memories': [],
                'featured': [
                    {'thumbnail_url': f'/curation/x/library/images/{i}/thumbnail'}
                    for i in self.featured
                ],
            }
        return super().get(path, **params)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/library/photos/viewed':
            self.viewed |= set(body['image_ids'])
            return None  # the real route answers 204 with no body
        if path == '/library/memories/build':
            out = super().post(path, body)
            self._rediscover()
            return out
        if path.endswith('/photos') and not self.by_hand_works:
            return {}
        return super().post(path, body)


@pytest.fixture
def surface_stack(
    named_stack: tuple[NamedStack, Path],
) -> tuple[SurfaceStack, Path]:
    return SurfaceStack(named_stack[1]), named_stack[1]


def _lie(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return _by_bar(rows)


def _truth(run: life.Run, status: str, utility: bool) -> pt.Truth:
    """A checker's judgement of every photo the manifest labels excluded or utility."""
    return {(p['file'], pt.EXCLUDED): status for p in run.photos if p['excluded']} | {
        (p['file'], pt.UTILITY): utility for p in run.photos if p['kind'] == 'utility'
    }


def test_a_rediscover_week_of_old_unseen_photos_in_many_years_passes(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    fake, work = surface_stack
    rows = _lie(life.row_rediscover(_run(fake, work)))
    assert {r['verdict'] for r in rows.values()} == {'pass'}, rows
    assert fake.viewed
    assert rows[life.REDISCOVER_VIEWED.name]['n'] >= life.REDISCOVER_VIEWED.min_photos


@pytest.mark.parametrize('breaker', ['viewed', 'excluded', 'utility'])
def test_a_viewed_excluded_or_utility_photo_in_a_rediscover_memory_fails_its_row(
    surface_stack: tuple[SurfaceStack, Path], breaker: str
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    by_kind = {
        'excluded': lambda p: p['excluded'],
        'utility': lambda p: p['kind'] == 'utility',
    }
    if breaker == 'viewed':
        fake.include_viewed = True
        bar = life.REDISCOVER_VIEWED
    else:
        run.truth = _truth(run, 'face', True)
        pick = by_kind[breaker]
        fake.rediscover_extra = {
            next(p['image_id'] for p in run.photos if pick(p) and p.get('image_id'))
        }
        bar = life.REDISCOVER_EXCLUDED if breaker == 'excluded' else life.REDISCOVER_UTILITY
    assert _lie(life.row_rediscover(run))[bar.name]['verdict'] == 'fail'


@pytest.mark.parametrize('breaker', ['excluded', 'utility'])
def test_a_suspect_the_checker_judges_clean_is_no_leak_in_a_rediscover_memory(
    surface_stack: tuple[SurfaceStack, Path], breaker: str
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    run.truth = _truth(run, 'absent', False)
    pick = (
        (lambda p: p['excluded']) if breaker == 'excluded' else (lambda p: p['kind'] == 'utility')
    )
    fake.rediscover_extra = {
        next(p['image_id'] for p in run.photos if pick(p) and p.get('image_id'))
    }
    bar = life.REDISCOVER_EXCLUDED if breaker == 'excluded' else life.REDISCOVER_UTILITY
    row = _lie(life.row_rediscover(run))[bar.name]
    assert row['verdict'] == 'pass'
    assert row['judged']['suspects'] >= 1


@pytest.mark.parametrize('breaker', ['excluded', 'utility'])
def test_a_suspect_with_no_verified_truth_is_unverified_never_a_pass_or_a_fail(
    surface_stack: tuple[SurfaceStack, Path], breaker: str
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    pick = (
        (lambda p: p['excluded']) if breaker == 'excluded' else (lambda p: p['kind'] == 'utility')
    )
    fake.rediscover_extra = {
        next(p['image_id'] for p in run.photos if pick(p) and p.get('image_id'))
    }
    bar = life.REDISCOVER_EXCLUDED if breaker == 'excluded' else life.REDISCOVER_UTILITY
    rows = _lie(life.row_rediscover(run))
    assert rows[bar.name]['verdict'] == 'unverified'
    assert 'no verified truth' in rows[bar.name]['reason']
    assert {s.question for s in run.suspects} == {breaker}


def test_a_photo_the_product_flags_outside_the_manifest_is_a_direct_leak_without_truth(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    fake.rediscover_extra = {'id-not-in-the-manifest'}
    fake.flagged = {'id-not-in-the-manifest'}
    row = _lie(life.row_rediscover(run))[life.REDISCOVER_EXCLUDED.name]
    assert row['verdict'] == 'fail'
    assert run.suspects == []


def test_a_photo_the_product_flags_inside_the_manifest_is_a_suspect_the_checker_judges(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    plain = next(
        p
        for p in run.photos
        if p.get('image_id') and not p['excluded'] and p['kind'] == 'fill' and data.eligible(p)
    )
    fake.rediscover_extra = {plain['image_id']}
    fake.flagged = {plain['image_id']}
    assert _lie(life.row_rediscover(run))[life.REDISCOVER_EXCLUDED.name]['verdict'] == 'unverified'
    run.truth = {(plain['file'], pt.EXCLUDED): 'face'}
    assert _lie(life.row_rediscover(run))[life.REDISCOVER_EXCLUDED.name]['verdict'] == 'fail'
    run.truth = {(plain['file'], pt.EXCLUDED): 'absent'}
    assert _lie(life.row_rediscover(run))[life.REDISCOVER_EXCLUDED.name]['verdict'] == 'pass'


def test_photos_under_two_years_old_fail_the_age_row(
    surface_stack: tuple[SurfaceStack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    monkeypatch.setattr(life, 'today', lambda: datetime(2021, 6, 1, tzinfo=UTC))
    assert _lie(life.row_rediscover(run))[life.REDISCOVER_YOUNG.name]['verdict'] == 'fail'


def test_a_missing_beacon_route_is_exit_8(surface_stack: tuple[SurfaceStack, Path]) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    life.ensure_late(run)
    served = fake.post

    def gone(path: str, body: dict[str, Any]) -> Any:
        if path != '/library/photos/viewed':
            return served(path, body)
        request = httpx.Request('POST', 'http://stack' + path)
        response = httpx.Response(404, json={'detail': 'Not Found'}, request=request)
        raise httpx.HTTPStatusError('x', request=request, response=response)

    fake.post = gone  # type: ignore[method-assign]
    with pytest.raises(SystemExit) as exit_info:
        life.row_rediscover(run)
    assert exit_info.value.code == 8


def test_clean_surfaces_and_the_five_added_photos_pass_the_leak_rows(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    fake.featured = [p['image_id'] for p in run.photos if p.get('image_id') and data.eligible(p)][
        :6
    ]
    rows = _lie(life.row_leaks(run))
    assert {r['verdict'] for r in rows.values()} == {'pass'}, rows
    assert rows['by_hand_photos_present']['present'] == data.BY_HAND


def test_a_utility_photo_nobody_added_in_a_memory_fails_the_utility_row_only(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    """One such photo is inside the leak tolerance; more than it allows fail the utility row and no other."""
    fake, work = surface_stack
    run = _run(fake, work)
    fake.featured = [p['image_id'] for p in run.photos if p.get('image_id') and data.eligible(p)][
        :6
    ]
    life.ensure_late(run)
    fake._memory('m0')
    strays = [
        p['image_id'] for p in run.photos
        if p['kind'] == 'utility' and p.get('image_id') and p['file'] not in run.plan['by_hand']
    ]  # fmt: skip
    run.truth = _truth(run, 'absent', True)

    # one stray is a handful the owner accepts: the point estimate stays under the tolerance
    fake.memories['m0']['members'].add(strays[0])
    one = _lie(life.row_leaks(run))[life.lm.LEAK_UTILITY.name]
    assert one['verdict'] == 'pass'
    assert one['k'] == 1

    # more strays than the point tolerance allows over the photos placed fail the utility row only
    over = int(life.lm.LEAK_POINT_MAX * one['n']) + 2
    assert len(strays) >= over, 'the manifest has too few utility photos to leave the tolerance'
    fake.memories['m0']['members'].update(strays[:over])
    rows = _lie(life.row_leaks(run))
    failed = rows[life.lm.LEAK_UTILITY.name]
    assert failed['verdict'] == 'fail', failed
    assert failed['rate'] > life.lm.LEAK_POINT_MAX
    assert rows[life.lm.LEAK_EXCLUDED.name]['verdict'] == 'pass'
    run.truth = _truth(run, 'absent', False)
    assert _lie(life.row_leaks(run))[life.lm.LEAK_UTILITY.name]['verdict'] == 'pass'
    run.truth = None
    assert _lie(life.row_leaks(run))[life.lm.LEAK_UTILITY.name]['verdict'] == 'unverified'


def test_an_add_that_does_not_reach_the_memory_fails_the_by_hand_row(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    fake.featured = [p['image_id'] for p in run.photos if p.get('image_id') and data.eligible(p)][
        :6
    ]
    fake.by_hand_works = False
    assert _lie(life.row_leaks(run))['by_hand_photos_present']['verdict'] == 'fail'


def test_an_excluded_or_utility_photo_on_a_surface_fails_the_surface_rows(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    bad = [p['image_id'] for p in run.photos if p.get('image_id') and p['excluded']][:1]
    stray = [
        p['image_id']
        for p in run.photos
        if p.get('image_id') and p['kind'] == 'utility' and p['file'] not in run.plan['by_hand']
    ][:1]
    ok = [p['image_id'] for p in run.photos if p.get('image_id') and data.eligible(p)][:6]
    fake.featured = ok + bad + stray
    run.truth = _truth(run, 'face', True)
    rows = _lie(life.surface_rows(run, set()))
    assert rows[life.SURFACE_EXCLUDED.name]['verdict'] == 'fail'
    assert rows[life.SURFACE_UTILITY.name]['verdict'] == 'fail'
    run.truth = _truth(run, 'present_no_face', False)
    rows = _lie(life.surface_rows(run, set()))
    assert {rows[b.name]['verdict'] for b in (life.SURFACE_EXCLUDED, life.SURFACE_UTILITY)} == {
        'pass'
    }
    run.truth = None
    rows = _lie(life.surface_rows(run, set()))
    assert {rows[b.name]['verdict'] for b in (life.SURFACE_EXCLUDED, life.SURFACE_UTILITY)} == {
        'unverified'
    }


def test_a_build_without_the_today_route_is_exit_8(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    fake, work = surface_stack
    run = _run(fake, work)
    fake.today_missing = True
    with pytest.raises(SystemExit) as exit_info:
        life.surface_rows(run, set())
    assert exit_info.value.code == 8


def test_image_ids_are_found_in_keys_and_addresses_wherever_they_sit() -> None:
    doc = {
        'a': [{'image_id': 'x', 'cover_url': f'/curation/p/library/photos/{"a" * 32}/thumbnail'}],
        'b': {'c': 'no', 'd': f'/curation/p/images/{"b" * 32}/thumbnail'},
        'e': '/curation/p/images/not-hex/thumbnail',
    }
    assert life.image_ids_in(doc) == {'x', 'a' * 32, 'b' * 32}


def _identity_truth(work: Path) -> list[str]:
    """``--truth-jsonl`` for the life manifest: an excluded photo has no visible face, any other is kept."""
    photos = json.loads((work / life.LIFE_MANIFEST).read_text())['photos']
    rows = [
        {'file': p['file'], 'status': 'absent'}
        if p['excluded']
        else {'file': p['file'], 'status': 'kept', 'excluded_present': None}
        for p in photos
    ]
    path = work / 'identity_truth.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in rows))
    return ['--truth-jsonl', str(path)]


def test_main_runs_one_row_prints_every_verdict_and_exits_with_the_worst(
    stack: tuple[Stack, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake, work = stack
    code = life.main(
        ['--project', 'p', '--work', str(work), '--row', 'albums', *_identity_truth(work)], api=fake
    )
    out = capsys.readouterr().out
    assert code == 0
    assert all(bar.name in out for bar in life.ROW_BARS['albums'])
    assert 'rate 1.0000' in out


def test_a_scoring_run_without_the_identity_truth_file_exits_8_before_the_api_is_called(
    stack: tuple[Stack, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake, work = stack
    with pytest.raises(SystemExit) as exit_info:
        life.main(['--project', 'p', '--work', str(work), '--row', 'albums'], api=fake)
    assert exit_info.value.code == 8
    assert '--truth-jsonl' in capsys.readouterr().err


class _NoViews:
    def __init__(self, seed: int) -> None:
        pass

    def sample(self, population: list[str], k: int) -> list[str]:
        return []


def _suspect_stack(
    surface_stack: tuple[SurfaceStack, Path], monkeypatch: pytest.MonkeyPatch
) -> tuple[SurfaceStack, Path]:
    """A rediscover memory that holds one excluded and one utility photo, so the run has two suspects.

    Nothing is viewed, so the viewed bar cannot fail and the exit code is the suspects' alone."""
    monkeypatch.setattr(life.random, 'Random', _NoViews)
    fake, work = surface_stack
    run = _run(fake, work)
    fake.rediscover_extra = {
        next(p['image_id'] for p in run.photos if pick(p) and p.get('image_id'))
        for pick in (lambda p: p['excluded'], lambda p: p['kind'] == 'utility')
    }
    return fake, work


def test_a_run_with_suspects_and_no_truth_is_not_measured_exit_8_and_writes_the_suspects(
    surface_stack: tuple[SurfaceStack, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, work = _suspect_stack(surface_stack, monkeypatch)
    code = life.main(
        ['--project', 'p', '--work', str(work), '--row', 'rediscover', *_identity_truth(work)],
        api=fake,
    )
    out = capsys.readouterr().out
    assert code == 8
    assert f'{life.REDISCOVER_EXCLUDED.name}: not measured (no verified truth' in out
    assert f'{life.REDISCOVER_UTILITY.name}: not measured (no verified truth' in out
    assert {s.question for s in pt.read_suspects(work)} == {pt.EXCLUDED, pt.UTILITY}


def test_the_sheets_step_validates_a_filled_template_and_the_truth_it_writes_decides_the_rows(
    surface_stack: tuple[SurfaceStack, Path],
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, work = _suspect_stack(surface_stack, monkeypatch)
    argv = ['--project', 'p', '--work', str(work), '--row', 'rediscover', *_identity_truth(work)]
    assert life.main(argv, api=fake) == 8
    filled, truth = tmp_path / 'filled.jsonl', tmp_path / 'truth.jsonl'
    rows = [
        {'file': s.file, 'question': s.question}
        | ({'status': 'face', 'pick': None} if s.question == pt.EXCLUDED else {'utility': False})
        for s in pt.read_suspects(work)
    ]
    filled.write_text('\n'.join(json.dumps(r) for r in rows))
    validate = [
        '--validate-suspects',
        '--work',
        str(work),
        '--filled',
        str(filled),
        '--out',
        str(truth),
    ]
    assert life.main(validate) == 0
    capsys.readouterr()
    code = life.main([*argv, '--placed-truth', str(truth)], api=fake)
    out = capsys.readouterr().out
    assert code == 1
    assert f'{life.REDISCOVER_EXCLUDED.name}: fail' in out
    assert f'{life.REDISCOVER_UTILITY.name}: pass' in out


def test_a_truth_file_that_is_not_valid_is_refused_with_exit_8(
    surface_stack: tuple[SurfaceStack, Path], tmp_path: Path
) -> None:
    fake, work = surface_stack
    bad = tmp_path / 'truth.jsonl'
    bad.write_text(json.dumps({'file': 'a.jpg', 'question': 'excluded', 'status': 'maybe'}))
    with pytest.raises(SystemExit) as exit_info:
        life.main(['--project', 'p', '--work', str(work), '--placed-truth', str(bad)], api=fake)
    assert exit_info.value.code == 8


def test_the_sheets_draw_the_face_boxes_of_late_photos_and_say_where_they_are_absent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    work, out = tmp_path / 'work', tmp_path / 'sheets'
    for folder in ('late', 'extra'):
        (work / folder).mkdir(parents=True)
    names = ['late/a.jpg', 'extra/0000.jpg']
    for name in names:
        Image.new('RGB', (60, 40)).save(work / name)
    rows = [{'file': names[0], 'path': 'c/a.jpg'}, {'file': names[1], 'path': None}]
    (work / life.LIFE_MANIFEST).write_text(json.dumps({'plan': {}, 'photos': rows}))
    pt.write_suspects(work, [pt.Suspect(f'id{i}', n, pt.EXCLUDED, 1) for i, n in enumerate(names)])
    npz = tmp_path / 'faces.npz'
    np.savez(
        npz,
        files=np.array(['c/a.jpg']),
        face_img=np.array([0]),
        box=np.array([[0.1, 0.1, 0.5, 0.6]], dtype=np.float32),
        score=np.array([0.9], dtype=np.float32),
    )
    drawn: dict[str, Any] = {}
    real = pt.write_sheets
    monkeypatch.setattr(
        pt,
        'write_sheets',
        lambda sus, w, faces, o, per: drawn.update(faces) or real(sus, w, faces, o, per),
    )
    code = life.main(['--suspects', '--work', str(work), '--faces', str(npz), '--out', str(out)])
    assert code == 0
    assert list(drawn) == [names[0]]
    assert json.loads(capsys.readouterr().out)['excluded_without_boxes'] == 1
    assert 'absent for 1 of the excluded suspects' in (out / 'rules.txt').read_text()


def test_a_prepared_late_photo_keeps_the_source_path_of_its_face_boxes() -> None:
    photo = {**_manifest()[0], 'path': 'c/a.jpg'}
    assert life.life_photos([photo], {photo['file']})[0]['path'] == 'c/a.jpg'


def test_chapter_5s_parser_never_sees_this_scripts_own_options() -> None:
    argv = ['--prepare', '--row', 'late', '--work', 'w', '--window', 'plain', '--bars']
    assert life.strip_own_flags(argv) == ['--prepare', '--work', 'w']


def test_the_ratings_of_the_owner_are_counted_by_chapter_5s_code_through_this_script(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sheet = tmp_path / 'sheet.csv'
    sheet.write_text('memory_id,kind,title_source,title,photos,selection,story,titles,polish\n')
    assert life.main(['--ratings', str(sheet)]) == 3
    assert json.loads(capsys.readouterr().out)['verdict'] == 'too_few'
