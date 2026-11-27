"""The chapter 8 memories evaluation kit (lane EK8): registered bars, the plan, the rows."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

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
            kind = 'face' if face else ('utility' if big and i < 27 else 'fill')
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
