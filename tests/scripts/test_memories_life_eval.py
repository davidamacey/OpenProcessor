"""The chapter 8 memories evaluation kit (lane EK8): registered bars, the plan, the rows."""

from __future__ import annotations

import argparse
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
    _eval_life_run as life_run,
    library_eval_memories as mem,
    library_eval_memories_life as life,
    memories_placed_truth as pt,
)
from tests.scripts.life_eval_fakes import SEED, SERIES, LateStack, Stack, by_bar, manifest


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


def _plan(seed: int = SEED, spare: int = 400) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    photos = manifest()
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
    photos = manifest()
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
    photos = manifest()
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


def test_albums_of_a_clean_library_pass_and_a_utility_photo_inside_a_window_is_not_foreign(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    rows = by_bar(_albums(fake, work))
    assert {r['verdict'] for r in rows.values()} == {'pass'}, {
        b: (r['k'], r['n'], r['verdict']) for b, r in rows.items()
    }
    assert rows[life.ALBUM_FOREIGN.name]['k'] == 0
    assert rows[life.ALBUM_RECALL.name]['rate'] == 1.0
    assert rows[life.ALBUM_UTILITY.name]['n'] > 0
    assert life.exit_code(list(rows.values())) == 0


def _placed_in_albums(fake: Stack, work: Path) -> int:
    """Photos a clean run places in the saved albums: the denominator of the two album leak bars."""
    return int(by_bar(_albums(fake, work))[life.ALBUM_FOREIGN.name]['n'])


def _put_in_albums(fake: Stack, photos: list[dict[str, Any]]) -> None:
    """Place the photos in series 0's album (the fake adds them to what the album holds)."""
    fake.extra[0] = {fake._id(p['file']) for p in photos}


def _base(fake: Stack, kind: str) -> list[dict[str, Any]]:
    key = 'excluded' if kind == pt.EXCLUDED else 'kind'
    return [
        p
        for p in fake.photos
        if p['group'] == 'base' and (p['excluded'] if key == 'excluded' else p['kind'] == 'utility')
    ]


def test_a_handful_of_utility_photos_in_albums_passes_and_a_larger_share_fails(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    placed = _placed_in_albums(fake, work)
    over = int(life.lm.LEAK_POINT_MAX * placed) + 2
    utility = _base(fake, pt.UTILITY)
    _put_in_albums(fake, utility[:1])
    one = by_bar(_albums(fake, work, truth=_album_truth(fake, 'absent', True)))
    assert one[life.ALBUM_UTILITY.name]['verdict'] == 'pass'
    assert one[life.ALBUM_UTILITY.name]['n'] == placed + 1  # the denominator is the placed photos
    _put_in_albums(fake, utility[:over])
    rows = by_bar(_albums(fake, work, truth=_album_truth(fake, 'absent', True)))
    assert rows[life.ALBUM_UTILITY.name]['verdict'] == 'fail'
    assert rows[life.ALBUM_FOREIGN.name]['verdict'] == 'pass'
    judged_clean = by_bar(_albums(fake, work, truth=_album_truth(fake, 'absent', False)))
    assert judged_clean[life.ALBUM_UTILITY.name]['verdict'] == 'pass'
    unjudged = by_bar(_albums(fake, work))
    assert unjudged[life.ALBUM_UTILITY.name]['verdict'] == 'unverified'


def test_a_handful_of_excluded_photos_in_albums_passes_and_a_larger_share_fails(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    placed = _placed_in_albums(fake, work)
    over = int(life.lm.LEAK_POINT_MAX * placed) + 2
    hidden = _base(fake, pt.EXCLUDED)
    _put_in_albums(fake, hidden[:1])
    one = by_bar(_albums(fake, work, truth=_album_truth(fake, 'face', True)))
    assert one[life.ALBUM_EXCLUDED.name]['verdict'] == 'pass'
    assert one[life.ALBUM_EXCLUDED.name]['n'] == placed + 1
    _put_in_albums(fake, hidden[:over])
    rows = by_bar(_albums(fake, work, truth=_album_truth(fake, 'face', True)))
    assert rows[life.ALBUM_EXCLUDED.name]['verdict'] == 'fail'
    judged_clean = by_bar(_albums(fake, work, truth=_album_truth(fake, 'present_no_face', True)))
    assert judged_clean[life.ALBUM_EXCLUDED.name]['verdict'] == 'pass'
    assert by_bar(_albums(fake, work))[life.ALBUM_EXCLUDED.name]['verdict'] == 'unverified'


def test_the_album_leak_bars_are_the_memory_leak_bars_of_the_owner_ruling() -> None:
    for bar in (life.ALBUM_EXCLUDED, life.ALBUM_UTILITY):
        assert (bar.point, bar.bound, bar.side) == (
            life.lm.LEAK_POINT_MAX,
            life.lm.LEAK_BOUND_MAX,
            'upper',
        )
        assert bar.min_photos == life.lm.MIN_MEMORY_PHOTOS


def test_a_direct_leak_in_an_album_counts_against_the_placed_photos(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    placed = _placed_in_albums(fake, work)
    over = int(life.lm.LEAK_POINT_MAX * placed) + 2
    ids = {f'outside-{i}' for i in range(over)}
    fake.extra[0], fake.flagged = ids, ids
    assert by_bar(_albums(fake, work))[life.ALBUM_EXCLUDED.name]['verdict'] == 'fail'
    fake.extra[0], fake.flagged = {'outside-0'}, {'outside-0'}
    assert by_bar(_albums(fake, work))[life.ALBUM_EXCLUDED.name]['verdict'] == 'pass'


def test_a_photo_the_product_flags_inside_the_manifest_is_a_suspect_the_checker_judges_in_albums(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    plain = next(
        p for p in fake.photos if p['series'] == 0 and p['group'] == 'base' and data.eligible(p)
    )
    fake.flagged = {fake._id(plain['file'])}
    assert by_bar(_albums(fake, work))[life.ALBUM_EXCLUDED.name]['verdict'] == 'unverified'
    truth: pt.Truth = {(plain['file'], pt.EXCLUDED): 'face'}
    row = by_bar(_albums(fake, work, truth=truth))[life.ALBUM_EXCLUDED.name]
    assert (row['verdict'], row['k']) == (
        'pass',
        1,
    )  # one judged leak is a handful of the placed photos


def test_missing_and_foreign_photos_miss_recall_and_the_foreign_bar(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    base = [p for p in fake.photos if p['group'] == 'base' and data.eligible(p)]
    fake.drop = {fake._id(p['file']) for p in base[::5]}
    other = [p for p in base if p['series'] == 1]
    fake.extra[0] = {fake._id(p['file']) for p in other}
    rows = by_bar(_albums(fake, work))
    assert rows[life.ALBUM_RECALL.name]['verdict'] == 'fail'
    assert rows[life.ALBUM_FOREIGN.name]['k'] >= len(other) - len(fake.drop)


def test_the_plain_window_counts_the_edge_photos_the_albums_lead_and_tail_pull_in(
    stack: tuple[Stack, Path],
) -> None:
    fake, work = stack
    default = by_bar(_albums(fake, work))
    plain = by_bar(_albums(fake, work, plain=True))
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
        window='default', row=row, faces=None,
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
    rows = by_bar(life.row_named(_run(fake, work)))
    assert {r['verdict'] for r in rows.values()} == {'pass'}, rows
    assert rows['named_match_precision_not_lower']['precision_with_reason'] == 1.0
    assert rows[life.NAMED_IN_PHOTOS.name]['n'] == data.NAMED_IN - data.PRIVATE_NAMED
    assert rows[life.NAMED_PRIVATE.name]['n'] == data.PRIVATE_NAMED


def test_a_reason_on_a_private_entry_fails_the_private_row(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    fake.reason_on_private = True
    assert by_bar(life.row_named(_run(fake, work)))[life.NAMED_PRIVATE.name]['verdict'] == 'fail'


def test_a_reason_for_a_person_who_is_not_in_the_photos_fails_the_identity_row(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    fake.reason_for_named_out = True
    rows = by_bar(life.row_named(_run(fake, work)))
    assert rows[life.NAMED_IN_PHOTOS.name]['verdict'] == 'fail'


def test_matches_that_get_worse_after_naming_fail_the_precision_row(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    fake.wrong_after_naming = set(range(10))
    rows = by_bar(life.row_named(_run(fake, work)))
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
    rows = by_bar(life.row_twins(_run(fake, work)))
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
    assert by_bar(life.row_twins(run))[life.TWIN_MEMORIES.name]['k'] == 2


def test_a_one_day_yearly_series_that_makes_a_tradition_fails_the_tradition_row(
    named_stack: tuple[NamedStack, Path],
) -> None:
    fake, work = named_stack
    _traditions(fake, count=5)
    assert by_bar(life.row_twins(_run(fake, work)))['tradition_memories']['verdict'] == 'fail'
    _traditions(fake, count=3)
    assert by_bar(life.row_twins(_run(fake, work)))['tradition_memories']['verdict'] == 'fail'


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
        self.rediscover_memories = 3
        self.rediscover_photos = 60

    def _old(self) -> list[dict[str, Any]]:
        rows = [
            p for p in self.photos
            if p['group'] in ('base', 'tradition') and data.eligible(p) and self._id(p['file']) in self.ingested
        ]  # fmt: skip
        return sorted(rows, key=lambda p: p['taken'])

    def _rediscover(self) -> None:
        pool = [self._id(p['file']) for p in self._old() if self._id(p['file']) not in self.viewed]
        stride = max(1, len(pool) // self.rediscover_photos)
        for i in range(self.rediscover_memories):
            members = set(pool[i::stride][: self.rediscover_photos]) | self.rediscover_extra
            if self.include_viewed and self.viewed:
                members.add(sorted(self.viewed)[0])
            if f'r{i}' in self.memories:  # the product keeps a week's stored members (pool_keys_of)
                members |= self.memories[f'r{i}']['members'] & {
                    self._id(p['file']) for p in self._old() if p['group'] != 'late'
                }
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
            self.calls.append('viewed')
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
    return by_bar(rows)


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


def test_memories_are_off_until_every_view_is_in_and_on_before_the_first_build(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    """A week's rediscover memory keeps its members once built, so a view that comes after the build is lost."""
    fake, work = surface_stack
    _run(fake, work)
    calls = fake.calls
    assert calls[0] == 'off'
    last_view = len(calls) - 1 - calls[::-1].index('viewed')
    assert calls.index('on') > last_view
    assert calls.index('build') > calls.index('on')
    assert fake.memories_enabled


def test_one_rediscover_memory_of_24_photos_is_enough_to_score_the_rediscover_bars(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    fake, work = surface_stack
    fake.rediscover_memories, fake.rediscover_photos = 1, 24
    rows = _lie(life.row_rediscover(_run(fake, work)))
    assert {r['verdict'] for r in rows.values()} == {'pass'}, rows
    assert rows[life.REDISCOVER_VIEWED.name]['n'] == 24
    assert rows[life.REDISCOVER_VIEWED.name]['identities'] == 1


def test_a_rediscover_memory_with_fewer_than_24_photos_is_too_few(
    surface_stack: tuple[SurfaceStack, Path],
) -> None:
    fake, work = surface_stack
    fake.rediscover_memories, fake.rediscover_photos = 1, 23
    rows = _lie(life.row_rediscover(_run(fake, work)))
    assert rows[life.REDISCOVER_VIEWED.name]['verdict'] == 'too_few'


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
    served = fake.post

    def gone(path: str, body: dict[str, Any]) -> Any:
        if path != '/library/photos/viewed':
            return served(path, body)
        request = httpx.Request('POST', 'http://stack' + path)
        response = httpx.Response(404, json={'detail': 'Not Found'}, request=request)
        raise httpx.HTTPStatusError('x', request=request, response=response)

    fake.post = gone  # type: ignore[method-assign]
    with pytest.raises(SystemExit) as exit_info:
        _run(fake, work)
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
    monkeypatch.setattr(life_run.random, 'Random', _NoViews)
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


def _capture_exclusion(monkeypatch: pytest.MonkeyPatch) -> list[list[dict[str, Any]]]:
    seen: list[list[dict[str, Any]]] = []

    def exclude(api: Any, photos: list[dict[str, Any]], *a: Any, **k: Any) -> Any:
        seen.append(photos)
        return set(), {}, set()

    monkeypatch.setattr(mem, 'exclude', exclude)
    monkeypatch.setattr(life, 'load_identity_truth', lambda _args: {})
    return seen


def test_the_reference_boxes_replace_the_centre_boxes_the_identities_are_mapped_by(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, work = stack
    seen = _capture_exclusion(monkeypatch)
    face = next(p for p in fake.photos if p['identity'] and p['group'] == 'base')
    other = next(p for p in fake.photos if p['identity'] and p['file'] != face['file'])
    boxes: dict[str, list[float] | None] = {face['file']: [0.1, 0.2, 0.3, 0.4], other['file']: None}
    life.prepare_run(fake, work, str(work), (2, 4), {}, boxes)
    by_file = {p['file']: p for p in seen[0]}
    assert by_file[face['file']]['main_box'] == [0.1, 0.2, 0.3, 0.4]
    untouched = next(p for p in seen[0] if p['file'] not in boxes)
    assert (
        untouched['main_box'] is None
    )  # the manifest's own box is kept where no reference box is given


def test_scoring_with_the_extraction_maps_identities_by_reference_faces_and_says_so(
    stack: tuple[Stack, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    fake, work = stack
    seen = _capture_exclusion(monkeypatch)
    extraction = tmp_path / 'faces.npz'
    extraction.write_bytes(b'x')
    given: list[tuple[Path, list[dict[str, Any]]]] = []

    def reference_boxes(path: Path, photos: list[dict[str, Any]]) -> dict[str, list[float] | None]:
        given.append((path, photos))
        return {p['file']: [0.5, 0.5, 0.6, 0.6] for p in photos if p['identity']}

    monkeypatch.setattr(pt, 'identity_main_boxes', reference_boxes)
    life.main(
        ['--project', 'p', '--work', str(work), '--row', 'albums', '--faces', str(extraction)],
        api=fake,
    )
    assert given[0][0] == extraction
    assert {p['main_box'] == [0.5, 0.5, 0.6, 0.6] for p in seen[0] if p['identity']} == {True}
    assert '"identity_to_person": "reference_faces"' in capsys.readouterr().out
    life.main(['--project', 'p', '--work', str(work), '--row', 'albums'], api=fake)
    assert '"identity_to_person": "centre_face"' in capsys.readouterr().out


def test_an_extraction_that_is_not_there_is_refused_with_exit_8(
    stack: tuple[Stack, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, work = stack
    monkeypatch.setattr(life, 'load_identity_truth', lambda _args: {})
    with pytest.raises(SystemExit) as exit_info:
        life.main(
            ['--project', 'p', '--work', str(work), '--faces', str(tmp_path / 'gone.npz')], api=fake
        )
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
    photo = {**manifest()[0], 'path': 'c/a.jpg'}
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
