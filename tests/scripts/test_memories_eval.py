"""The create-area evaluation kit: paging, the memories evaluation (lane L-C5)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.bench import (
    _eval_api as ea,
    library_bench_render as rb,
    library_eval_memories as mem,
    memories_placed_truth as pt,
)
from scripts.bench._eval_stats import wilson
from src.domain.memory_scoring import Offer, pick_offers
from src.schemas.curation.memories_profile import CandidateMinimums
from tests.scripts.identity_reference_fakes import stamped


class Pages:
    """A reader that serves ``items`` in pages of the asked ``limit`` with a cursor."""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items
        self.calls: list[dict[str, Any]] = []

    def get(self, path: str, **params: Any) -> Any:
        self.calls.append(params)
        start = int(params.get('cursor', 0))
        end = start + params['limit']
        return {
            'rows': self.items[start:end],
            'next_cursor': str(end) if end < len(self.items) else None,
        }


def test_paged_follows_the_cursor_and_sends_none_before_the_first_page() -> None:
    api = Pages([{'i': i} for i in range(7)])
    assert [r['i'] for r in ea.paged(api, '/x', 'rows', limit=3)] == list(range(7))
    assert 'cursor' not in api.calls[0]
    assert [c['cursor'] for c in api.calls[1:]] == ['3', '6']


def test_paged_stops_a_list_that_never_ends() -> None:
    class Endless:
        def get(self, path: str, **params: Any) -> Any:
            return {'rows': [{}], 'next_cursor': 'again'}

    with pytest.raises(SystemExit, match='more than 5 pages'):
        list(ea.paged(Endless(), '/x', 'rows', limit=1, max_pages=5))


# ------------------------------------------------------------------ the memories evaluation


MAIN_BOX = [0.3, 0.3, 0.6, 0.6]
FILL = 3000  # face-free fill photos: the default library needs about 2,500
TODAY = date(2026, 11, 27)


def _commons(root: Path, authors: int, per_author: int) -> None:
    rows = []
    (root / 'images').mkdir(parents=True)
    for a in range(authors):
        for i in range(per_author):
            rel = f'images/a{a}_{i}.jpg'
            (root / rel).write_bytes(b'x')
            rows.append({'author': f'author {a}', 'identity': f'id{a}_{i % 2}', 'path': rel})
    rows.append({'author': '', 'identity': 'nobody', 'path': 'images/a0_0.jpg'})
    (root / 'labels.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))


def _commons_shaped_like_the_public_set(root: Path) -> None:
    """Author sizes as in the public Commons face set: a few with 30 photos or more, many with 8 to 12.

    Identities are shared across authors, so half of them can be held out.
    """
    sizes = [34] * 40 + [20] * 20 + [12] * 40 + [8] * 50
    rows = []
    (root / 'images').mkdir(parents=True)
    for a, size in enumerate(sizes):
        for i in range(size):
            rel = f'images/a{a}_{i}.jpg'
            (root / rel).write_bytes(b'x')
            rows.append({'author': f'author {a}', 'identity': f'id{(a + i) % 60}', 'path': rel})
    (root / 'labels.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))


def _fill(root: Path, n: int, with_person: int = 0) -> Path:
    """A COCO-shaped folder: ``n`` face-free images and ``with_person`` images with a ``person``; returns the annotations."""
    (root / 'val2017').mkdir(parents=True)
    images, annotations = [], []
    for i in range(n + with_person):
        name = f'{i:012d}.jpg'
        (root / 'val2017' / name).write_bytes(b'f')
        images.append({'id': i, 'file_name': name})
        annotations.append({'image_id': i, 'category_id': 1 if i >= n else 18})
    path = root / 'instances.json'
    path.write_text(
        json.dumps(
            {
                'images': images,
                'annotations': annotations,
                'categories': [{'id': 1, 'name': 'person'}, {'id': 18, 'name': 'dog'}],
            }
        )
    )
    return path


def _fill_names(root: Path, seed: int = 0) -> list[str]:
    return mem.fill_paths(root / 'val2017', root / 'instances.json', seed)


def _eligible(root: Path, **ineligible: str) -> dict[str, str | None]:
    """Eligibility of every identity of the labels: eligible except the ones named with a reason."""
    ids = {r['identity'] for r in mem.read_labels(root / 'labels.jsonl')}
    return {i: ineligible.get(i) for i in ids}


def _boxes(root: Path) -> dict[str, list[float] | None]:
    """The main face box of every labelled photo, as ``photo_records`` of the stored extraction gives."""
    return {r['path']: MAIN_BOX for r in mem.read_labels(root / 'labels.jsonl')}


def _utility(root: Path, n: int) -> None:
    (root / 'images').mkdir(parents=True)
    with (root / 'labels.csv').open('w', newline='') as h:
        w = csv.writer(h)
        w.writerow(['path', 'source', 'class', 'confidence', 'licence'])
        for i in range(n):
            (root / 'images' / f'u{i}.jpg').write_bytes(b'u')
            w.writerow([f'images/u{i}.jpg', 'verification', 'Receipt', 1, ''])
        w.writerow(['images/u0.jpg', 'verification', 'Document', 1, ''])  # a second class


def test_series_are_one_author_and_authors_without_name_or_size_are_left_out(
    tmp_path: Path,
) -> None:
    _commons(tmp_path, 3, 10)
    rows = mem.read_labels(tmp_path / 'labels.jsonl')
    rows += [{'author': 'tiny', 'identity': 'z', 'path': 'p'}] * 3
    series = mem.series_by_author(rows, 10, 0)
    assert len(series) == 3
    assert all(len({r['author'] for r in s}) == 1 and len(s) == 10 for s in series)


def test_prepare_writes_times_days_apart_and_utility_photos_inside_the_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        mem, 'MIN_MEMORY_PHOTOS', 0
    )  # two series are far below the registered sample
    monkeypatch.setattr(mem, 'MIN_FRAMING_MEMORIES', 0)
    monkeypatch.setattr(mem, 'MIN_PHOTOS_PER_EXCLUDED', 5)  # the fixture's identities have 5 photos
    _commons(tmp_path / 'c', 5, 10)
    _utility(tmp_path / 'u', 6)
    _fill(tmp_path / 'f', 200)
    written: dict[str, str] = {}
    manifest = mem.prepare(
        tmp_path / 'c',
        tmp_path / 'u',
        tmp_path / 'f' / 'val2017',
        _fill_names(tmp_path / 'f'),
        tmp_path / 'w',
        2,
        0,
        _eligible(tmp_path / 'c'),
        _boxes(tmp_path / 'c'),
        lambda p, t: written.update({p.name: t}),
    )
    assert manifest['series'] == 5  # 2 event series and 3 small ones
    assert (
        sum(p['kind'] == 'utility' for p in manifest['photos']) == 6
    )  # the doubled path counts once
    assert len(written) == len(manifest['photos'])
    day = {
        s: {written[p['file']][:10] for p in manifest['photos'] if p['series'] == s} for s in (0, 1)
    }
    assert day[0] != day[1]
    assert len(day[0]) == len(day[1]) == 1
    assert any(p['excluded'] for p in manifest['photos'])
    assert {p['kind'] for p in manifest['photos'] if p['main_box'] is None} == {'fill', 'utility'}
    assert all(p['main_box'] == MAIN_BOX for p in manifest['photos'] if p['kind'] == 'face')
    assert all(
        p['path'] and p['path'].startswith('images/a')
        for p in manifest['photos']
        if p['kind'] == 'face'
    )
    assert {p['path'] for p in manifest['photos'] if p['kind'] != 'face'} == {None}
    assert (tmp_path / 'w' / 'calendar.ics').read_text().count('BEGIN:VEVENT') == 5


def test_the_series_are_the_authors_with_the_most_photos(tmp_path: Path) -> None:
    _commons_shaped_like_the_public_set(tmp_path)
    series = mem.series_by_author(mem.read_labels(tmp_path / 'labels.jsonl'), 50, 0)
    assert [len(s) for s in series] == [mem.MAX_SERIES_PHOTOS] * 40 + [20] * 10


def test_the_default_library_can_place_the_registered_sample_with_meanings_on_and_off(
    tmp_path: Path,
) -> None:
    _commons_shaped_like_the_public_set(tmp_path / 'c')
    _utility(tmp_path / 'u', 435)
    _fill(tmp_path / 'f', FILL)
    plan, dropped = mem.plan_library(
        mem.read_labels(tmp_path / 'c' / 'labels.jsonl'),
        mem.utility_paths(tmp_path / 'u'),
        _fill_names(tmp_path / 'f'),
        mem.DEFAULT_SERIES,
        0,
        _eligible(tmp_path / 'c'),
    )
    assert dropped == {}
    reach = mem.predictions(plan)
    assert reach['meanings_on'] >= mem.MIN_MEMORY_PHOTOS
    assert reach['meanings_off'] >= mem.MIN_MEMORY_PHOTOS
    held_out = [p for p in plan if p['excluded']]
    utility = [p for p in plan if p['kind'] == 'utility']
    assert held_out
    assert len(utility) == 435
    assert {p['series'] for p in held_out} == {p['series'] for p in plan}  # inside every window
    assert {p['series'] for p in utility} == {p['series'] for p in plan}


def test_prepare_refuses_a_library_that_cannot_reach_the_sample_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _commons(tmp_path / 'c', 20, 10)  # 200 face photos
    _utility(tmp_path / 'u', 30)
    _fill(tmp_path / 'f', 1000)
    work = tmp_path / 'w'
    with pytest.raises(mem.SampleTooSmallError, match='registered sample needs'):
        mem.prepare(
            tmp_path / 'c',
            tmp_path / 'u',
            tmp_path / 'f' / 'val2017',
            _fill_names(tmp_path / 'f'),
            work,
            3,
            0,
            _eligible(tmp_path / 'c'),
            _boxes(tmp_path / 'c'),
            lambda p, t: None,
        )
    assert not work.exists()
    monkeypatch.setattr(mem, 'identity_eligibility', lambda path: _eligible(tmp_path / 'c'))
    monkeypatch.setattr(
        mem,
        'photo_records',
        lambda path: [{'file': f, 'identity': 'x'} for f in _boxes(tmp_path / 'c')],
    )
    monkeypatch.setattr(
        mem.refs, 'boxes_by_references', lambda faces, photos, curated: (_boxes(tmp_path / 'c'), {})
    )
    (tmp_path / 'c' / 'commons_faces.npz').write_bytes(b'')
    curated = _curated(tmp_path)
    code = mem.main(
        ['--prepare', '--commons', str(tmp_path / 'c'), '--utility', str(tmp_path / 'u'),
         '--fill', str(tmp_path / 'f' / 'val2017'), '--fill-annotations', str(tmp_path / 'f' / 'instances.json'),
         '--work', str(work), '--series', '3', '--references', str(curated)]
    )  # fmt: skip
    assert code == ea.EXIT_TOO_FEW
    assert 'not prepared' in capsys.readouterr().out
    assert not work.exists()


def test_the_prepared_library_keeps_the_calendar_and_says_what_it_can_place(
    tmp_path: Path,
) -> None:
    _commons_shaped_like_the_public_set(tmp_path / 'c')
    _utility(tmp_path / 'u', 435)
    _fill(tmp_path / 'f', FILL)
    manifest = mem.prepare(
        tmp_path / 'c',
        tmp_path / 'u',
        tmp_path / 'f' / 'val2017',
        _fill_names(tmp_path / 'f'),
        tmp_path / 'w',
        mem.DEFAULT_SERIES,
        0,
        _eligible(tmp_path / 'c'),
        _boxes(tmp_path / 'c'),
        lambda p, t: None,
    )
    assert manifest['series'] == 2 * mem.DEFAULT_SERIES + 1
    assert (tmp_path / 'w' / 'calendar.ics').read_text().count('BEGIN:VEVENT') == manifest['series']
    line = mem.prediction_line(manifest['photos'], TODAY)
    assert line.startswith('predicted placement in period memories: {"meanings_on": ')
    assert '; predicted memories under the surfacing rule' in line
    assert '{"meanings_on": {"period": ' in line
    assert mem.predictions(manifest['photos'])['meanings_on'] >= mem.MIN_MEMORY_PHOTOS


def test_series_start_nine_days_apart() -> None:
    def when(text: str) -> datetime:
        return datetime.strptime(text, '%Y:%m:%d %H:%M:%S').replace(tzinfo=UTC)

    assert (when(mem.taken(1, 0)) - when(mem.taken(0, 0))).days == mem.SERIES_SPACING_DAYS == 9


def _built_by_the_product(candidates: int) -> int:
    """New event memories after builds repeated until none is made, as the product's builder makes them:
    ``pick_offers`` with the budget ``max_new_per_day`` less what the day already spent."""
    offers = [
        Offer(f'e{i}', 'event', 1.0 - i / 1000, frozenset({i})) for i in range(candidates)
    ]  # fmt: skip
    made: list[Offer] = []
    for _ in range(mem.MAX_BUILDS):
        budget = mem.PROFILE_MAX_NEW_PER_DAY - len(made)
        left = [o for o in offers if o not in made]
        picked = (
            pick_offers(left, [o.photos for o in made], limit=budget, max_overlap=0.5)
            if budget > 0
            else []
        )
        if not picked:
            break
        made += picked
    return len(made)


@pytest.mark.parametrize('candidates', [0, 7, 20, 45])
def test_predicted_events_equal_what_the_products_pick_offers_makes_over_repeated_builds(
    candidates: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mem, 'event_candidates', lambda photos, meanings_on: candidates)
    assert mem.predicted_events([], True) == _built_by_the_product(candidates)
    assert mem.predicted_events([], True) <= mem.PROFILE_MAX_NEW_PER_DAY


def test_event_memories_are_capped_by_the_day_budget_not_one_per_series(tmp_path: Path) -> None:
    plan = _event_plan(tmp_path)
    assert mem.event_candidates(plan, True) == mem.DEFAULT_SERIES == 45
    assert mem.predicted_events(plan, True) == mem.PROFILE_MAX_NEW_PER_DAY == 20


def test_period_memories_are_the_products_full_months_and_years_up_to_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_year = _library_manifest(
        40, per_series=15
    )  # 30 photos a series: Mar 2019 to Jan 2020 hold 90-120
    assert (
        mem.predicted_periods(first_year, False, TODAY) == 11
    )  # the part months and a thin year never count
    monkeypatch.setattr(mem, 'PERIOD_MIN_PHOTOS_MONTH', 100)
    assert mem.predicted_periods(first_year, False, TODAY) == 4
    monkeypatch.undo()
    two_years = _library_manifest(91, per_series=15)
    assert (
        mem.predicted_periods(two_years, False, TODAY) == 28
    )  # 26 full months and the years 2020, 2021
    monkeypatch.setattr(mem, 'PROFILE_MAX_PERIODS', 5)
    assert mem.predicted_periods(two_years, False, TODAY) == 5


def test_predicted_memories_add_the_periods_and_the_events() -> None:
    photos = _library_manifest(91, per_series=15)
    got = mem.predicted_memories(photos, False, TODAY)
    assert got['total'] == got['period'] + got['event']
    assert got['period'] == 28


def test_the_default_library_predicts_the_framing_sample_with_margin_with_meanings_on_and_off(
    tmp_path: Path,
) -> None:
    _commons_shaped_like_the_public_set(tmp_path / 'c')
    _utility(tmp_path / 'u', 435)
    _fill(tmp_path / 'f', FILL)
    plan, _ = mem.plan_library(
        mem.read_labels(tmp_path / 'c' / 'labels.jsonl'),
        mem.utility_paths(tmp_path / 'u'),
        _fill_names(tmp_path / 'f'),
        mem.DEFAULT_SERIES,
        0,
        _eligible(tmp_path / 'c'),
    )
    assert mem.PERIOD_MIN_PHOTOS_MONTH == 80  # the product's own minimum is the one under test
    for meanings_on in (True, False):
        got = mem.predicted_memories(plan, meanings_on, TODAY)
        assert got['total'] >= mem.MIN_FRAMING_MEMORIES + 8, got
    months = sorted(mem.capture_months(plan, True).items())[
        1:-1
    ]  # the library's part months are left out
    assert min(n for _, n in months) >= mem.PERIOD_MIN_PHOTOS_MONTH + 10
    assert len(plan) < 5000
    assert sum(p['kind'] == 'utility' for p in plan) == 435  # the utility share is the public set's


def test_prepare_refuses_below_the_framing_sample_with_its_own_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _commons_shaped_like_the_public_set(tmp_path / 'c')
    _utility(tmp_path / 'u', 435)
    _fill(tmp_path / 'f', FILL)
    monkeypatch.setattr(mem, 'identity_eligibility', lambda path: _eligible(tmp_path / 'c'))
    monkeypatch.setattr(
        mem,
        'photo_records',
        lambda path: [{'file': f, 'identity': 'x'} for f in _boxes(tmp_path / 'c')],
    )
    monkeypatch.setattr(
        mem.refs, 'boxes_by_references', lambda faces, photos, curated: (_boxes(tmp_path / 'c'), {})
    )
    (tmp_path / 'c' / 'commons_faces.npz').write_bytes(b'')
    curated = _curated(tmp_path)
    work = tmp_path / 'w'
    argv = ['--prepare', '--commons', str(tmp_path / 'c'), '--utility', str(tmp_path / 'u'),
            '--fill', str(tmp_path / 'f' / 'val2017'),
            '--fill-annotations', str(tmp_path / 'f' / 'instances.json'),
            '--work', str(work), '--references', str(curated)]  # fmt: skip
    monkeypatch.setattr(mem, 'MIN_FRAMING_MEMORIES', 10_000)
    code = mem.main(argv)
    assert code == mem.EXIT_BELOW_FRAMING_SAMPLE
    assert code not in (ea.EXIT_TOO_FEW, ea.EXIT_PRECONDITION, ea.EXIT_BARS_MISSED)
    assert 'under the surfacing rule' in capsys.readouterr().out
    assert not work.exists()


class Growing:
    """A fake API whose memories build makes one new memory per call while ``room`` lasts."""

    def __init__(self, room: int) -> None:
        self.room, self.total = room, 0
        self.posts: list[str] = []

    def get(self, path: str, **params: Any) -> Any:
        if path.startswith('/jobs/'):
            return {'status': 'completed'}
        assert path == '/library/memories'
        return {
            'memories': [{'memory_id': f'm{i}'} for i in range(self.total)],
            'next_cursor': None,
        }

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.posts.append(path)
        if path == '/library/memories/build' and self.room > 0:
            self.room, self.total = self.room - 1, self.total + 1
        return {'id': 'j'}


def test_the_build_repeats_until_a_build_adds_nothing_new() -> None:
    api = Growing(room=5)
    assert mem.build(api, 1.0) == 6  # five builds add one each, the sixth adds nothing
    assert api.posts == ['/library/events/rebuild', *['/library/memories/build'] * 6]
    assert api.total == 5


def test_the_build_is_bounded_by_the_day_budget_plus_two() -> None:
    api = Growing(room=1000)
    assert mem.build(api, 1.0) == mem.MAX_BUILDS == mem.PROFILE_MAX_NEW_PER_DAY + 2
    assert api.posts.count('/library/memories/build') == mem.MAX_BUILDS


def test_the_profile_leaves_the_products_month_minimum_alone() -> None:
    photos = _library_manifest(40, per_series=15)
    assert 'period_min_photos_month' not in mem.profile_numbers(photos, False)[0]


class Library:
    """A fake API: memories hold the given photos; ``details`` maps image id to its detail."""

    def __init__(
        self,
        memories: dict[str, list[str]],
        details: dict[str, dict[str, Any]],
        meanings: str = 'on',
    ) -> None:
        self.memories, self.details, self.meanings = memories, details, meanings
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.puts: list[tuple[str, dict[str, Any]]] = []
        self.profile: dict[str, Any] | None = None
        self.rules: list[dict[str, Any]] = []

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/exclusions':
            return {'rules': self.rules}
        if path == '/memories_profiles/default':
            if self.profile is None:
                request = httpx.Request('GET', 'http://stack' + path)
                raise httpx.HTTPStatusError(
                    'not found', request=request, response=httpx.Response(404, request=request)
                )
            return self.profile
        if path == '/library/memories':
            cards = [{'memory_id': m, 'kind': 'trip', 'title': m} for m in self.memories]
            return {'memories': cards, 'next_cursor': None}
        if path.startswith('/library/memories/'):
            ids = self.memories[path.rsplit('/', 1)[1]]
            return {
                'chapters': [{'photos': [{'image_id': i} for i in ids]}],
                'title_source': 'template',
            }
        if path.startswith('/jobs/'):
            return {'status': 'completed'}
        if path == '/library/meanings/status':
            return {'state': self.meanings}
        if path.startswith('/library/photos/'):
            return self.details.get(path.rsplit('/', 1)[1], {'faces': [], 'excluded_by': []})
        raise AssertionError(path)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.posts.append((path, body))
        if path == '/library/exclusions':
            self.rules.append({**body, 'enabled': True})
        return {'sweep_job_id': None, 'id': 'j'}

    def put(self, path: str, body: dict[str, Any]) -> Any:
        self.puts.append((path, body))
        return {}


def _photos(n_face: int, n_util: int, excluded: int = 0) -> list[dict[str, Any]]:
    out = [
        {
            'image_id': f'f{i}',
            'file': f'f{i}.jpg',
            'kind': 'face',
            'identity': f'i{i}',
            'excluded': i < excluded,
        }
        for i in range(n_face)
    ]
    return out + [
        {
            'image_id': f'u{i}',
            'file': f'u{i}.jpg',
            'kind': 'utility',
            'identity': None,
            'excluded': False,
        }
        for i in range(n_util)
    ]


def _clean(n: int) -> dict[str, list[str]]:
    return {f'm{i}': [f'f{i * 100 + j}' for j in range(100)] for i in range(n)}


def _truth(**judged: Any) -> pt.Truth:
    """``f3=('excluded', 'face')`` becomes ``{('f3.jpg', 'excluded'): 'face'}``."""
    return {(f'{name}.jpg', question): value for name, (question, value) in judged.items()}


def test_a_clean_library_passes_both_leak_rows() -> None:
    photos = _photos(600, 120)
    result, code = mem.score(Library(_clean(6), {}), photos, set())
    assert code == 0
    assert [r['verdict'] for r in result['bars']] == ['pass', 'pass']
    assert result['suspects'] == []


def test_the_leak_bars_are_the_owners_tolerance() -> None:
    for bar in (mem.LEAK_EXCLUDED, mem.LEAK_UTILITY):
        assert (bar.point, bar.bound, bar.side) == (0.005, 0.01, 'upper')


def _seeded(
    n: int, placed: int = 600
) -> tuple[dict[str, list[str]], list[dict[str, Any]], pt.Truth]:
    """``placed`` photos in memories, the first ``n`` of them photos of an excluded identity judged ``face``."""
    memories = {f'm{i}': [f'f{i * 100 + j}' for j in range(100)] for i in range(placed // 100)}
    for j in range(placed % 100):
        memories['m0'].append(f'f{placed - placed % 100 + j}')
    truth = _truth(**{f'f{i}': ('excluded', 'face') for i in range(n)})
    return memories, _photos(placed, 120, excluded=n), truth


@pytest.mark.parametrize(('k', 'placed'), [(1, 600), (4, 1176)])
def test_a_handful_of_seeded_excluded_photos_in_memories_passes(k: int, placed: int) -> None:
    memories, photos, truth = _seeded(k, placed)
    result, code = mem.score(Library(memories, {}), photos, set(), truth)
    assert code == 0
    assert result['bars'][0]['verdict'] == 'pass'
    assert result['bars'][0]['k'] == k
    assert result['bars'][0]['judged'] == {'face': k, 'suspects': k}


@pytest.mark.parametrize(('k', 'placed'), [(12, 600), (3, 600), (2, 600)])
def test_a_large_amount_or_one_just_over_the_bound_fails(k: int, placed: int) -> None:
    """12 in 600 is over both limits; 3 in 600 sits at the point limit, over the bound; 2 in 600 is
    under the point limit and just over the bound (upper 95 % = 1.05 %)."""
    memories, photos, truth = _seeded(k, placed)
    result, code = mem.score(Library(memories, {}), photos, set(), truth)
    assert code == 1
    assert result['bars'][0]['verdict'] == 'fail'
    assert result['bars'][0]['k'] == k


@pytest.mark.parametrize('status', ['present_no_face', 'absent'])
def test_an_excluded_identity_photo_without_the_face_is_no_leak_and_is_reported(
    status: str,
) -> None:
    photos = _photos(600, 120, excluded=1)
    result, code = mem.score(Library(_clean(6), {}), photos, set(), _truth(f0=('excluded', status)))
    assert code == 0
    assert result['bars'][0]['verdict'] == 'pass'
    assert result['bars'][0]['judged'] == {status: 1, 'suspects': 1}


def test_suspects_without_verified_truth_are_not_measured_and_exit_with_the_precondition_code() -> (
    None
):
    memories = _clean(6)
    memories['m0'][1] = 'u5'
    photos = _photos(600, 120, excluded=1)
    result, code = mem.score(Library(memories, {}), photos, set())
    assert code == ea.EXIT_PRECONDITION
    assert [r['verdict'] for r in result['bars']] == ['unverified', 'unverified']
    assert [r['reason'] for r in result['bars']] == ['no verified truth for 1 suspects'] * 2
    part = mem.score(Library(memories, {}), photos, set(), _truth(f0=('excluded', 'absent')))
    assert part[1] == ea.EXIT_PRECONDITION  # the utility suspect still has none
    assert [r['verdict'] for r in part[0]['bars']] == ['pass', 'unverified']


def test_a_missed_bar_is_a_fail_even_when_another_row_is_unverified() -> None:
    memories, photos, truth = _seeded(12)
    memories['m0'][1] = 'u5'
    code = mem.score(Library(memories, {}), photos, set(), truth)[1]
    assert code == ea.EXIT_BARS_MISSED


def test_a_face_of_an_excluded_person_or_a_covering_rule_fails() -> None:
    photos = _photos(600, 120)
    face = {'f3': {'faces': [{'person_id': 'p1'}], 'excluded_by': []}}
    assert mem.score(Library(_clean(6), face), photos, {'p1'})[1] == ea.EXIT_PRECONDITION
    truth = _truth(f3=('excluded', 'face'))
    assert mem.score(Library(_clean(6), face), photos, {'p1'}, truth)[1] == 0  # one is a handful
    many = {f'f{i}': {'faces': [{'person_id': 'p1'}], 'excluded_by': []} for i in range(12)}
    many_truth = _truth(**{f'f{i}': ('excluded', 'face') for i in range(12)})
    assert mem.score(Library(_clean(6), many), photos, {'p1'}, many_truth)[1] == 1
    rule = {'f3': {'faces': [], 'excluded_by': [{'rule_id': 'r'}]}}
    assert mem.score(Library(_clean(6), rule), photos, set(), truth)[1] == 0
    rules = {f'f{i}': {'faces': [], 'excluded_by': [{'rule_id': 'r'}]} for i in range(12)}
    assert mem.score(Library(_clean(6), rules), photos, set(), many_truth)[1] == 1
    no_face = _truth(f3=('excluded', 'absent'))
    assert mem.score(Library(_clean(6), rule), photos, set(), no_face)[1] == 0


def test_a_flagged_photo_outside_the_manifest_cannot_be_judged_and_counts_as_a_leak() -> None:
    rule = {'stranger': {'faces': [], 'excluded_by': [{'rule_id': 'r'}]}}
    memories = _clean(6)
    memories['m0'][0] = 'stranger'
    result, code = mem.score(Library(memories, rule), _photos(600, 120), set(), {})
    assert code == 0  # one is a handful, but it counted
    assert result['bars'][0]['k'] == 1
    strangers = {f'x{i}': {'faces': [], 'excluded_by': [{'rule_id': 'r'}]} for i in range(12)}
    memories = _clean(6)
    for i in range(12):
        memories['m0'][i] = f'x{i}'
    result, code = mem.score(Library(memories, strangers), _photos(600, 120), set(), {})
    assert code == 1
    assert result['bars'][0]['k'] == 12


def test_a_utility_photo_in_a_memory_is_a_handful_and_passes() -> None:
    memories = _clean(6)
    memories['m0'][0] = 'u5'
    truth = _truth(u5=('utility', True))
    result, code = mem.score(Library(memories, {}), _photos(600, 120), set(), truth)
    assert code == 0
    assert [r['verdict'] for r in result['bars']] == ['pass', 'pass']
    assert result['bars'][1]['judged'] == {'true': 1, 'suspects': 1}


def test_many_utility_photos_in_memories_fail_only_the_utility_row() -> None:
    memories = _clean(6)
    for i in range(12):
        memories['m0'][i] = f'u{i}'
    truth = _truth(**{f'u{i}': ('utility', True) for i in range(12)})
    result, code = mem.score(Library(memories, {}), _photos(600, 120), set(), truth)
    assert code == 1
    assert [r['verdict'] for r in result['bars']] == ['pass', 'fail']
    assert result['bars'][1]['judged'] == {'true': 12, 'suspects': 12}


def test_a_labelled_utility_photo_judged_an_ordinary_scene_is_no_leak_and_is_counted() -> None:
    memories = _clean(6)
    memories['m0'][0] = 'u5'
    truth = _truth(u5=('utility', False))
    result, code = mem.score(Library(memories, {}), _photos(600, 120), set(), truth)
    assert code == 0
    assert result['bars'][1]['judged'] == {'false': 1, 'suspects': 1}


def test_meanings_off_or_too_few_utility_photos_is_not_measured_and_does_not_fail() -> None:
    memories = _clean(6)
    memories['m0'][0] = 'u5'  # a suspect that would need truth if the row were measured
    result, code = mem.score(Library(memories, {}, meanings='off'), _photos(600, 120), set())
    assert code == 0
    assert result['bars'][1]['reason'] == 'meanings off'
    result, code = mem.score(Library(memories, {}), _photos(600, 99), set())
    assert code == 0
    assert 'fewer than 100' in result['bars'][1]['reason']


def test_too_few_photos_in_memories_exits_3() -> None:
    _, code = mem.score(Library({'m': ['f1', 'f2']}, {}), _photos(600, 120), set())
    assert code == 3


def _held_by_p9() -> dict[str, Any]:
    """Three photos of one identity whose main face is linked to person p9 (the vote the product needs)."""
    return {f'f{i}': {'faces': [{'box': MAIN_BOX, 'person_id': 'p9'}]} for i in range(3)}


def _identity_photos(n: int, who: str = 'a') -> list[dict[str, Any]]:
    return [
        {'image_id': f'f{i}', 'identity': who, 'excluded': True, 'main_box': MAIN_BOX}
        for i in range(n)
    ]


def test_exclusion_posts_the_person_wire_subject() -> None:
    api = Library({}, _held_by_p9())
    persons, split, ungrouped = mem.exclude(api, _identity_photos(3), 1.0, minimum=1)
    assert ungrouped == set()
    assert persons == {'p9'}
    assert split['a']['person_votes'] == 3
    assert api.posts == [
        (
            '/library/exclusions',
            {'subject_kind': 'person', 'subject': {'person_id': 'p9'}, 'level': 'block'},
        )
    ]


def test_a_person_that_already_has_a_block_rule_gets_no_second_one() -> None:
    api = Library({}, _held_by_p9())
    mem.exclude(api, _identity_photos(3), 1.0, minimum=1)
    persons, _, _ = mem.exclude(api, _identity_photos(3), 1.0, minimum=1)  # the same project again
    assert persons == {'p9'}  # still excluded
    assert [path for path, _ in api.posts] == ['/library/exclusions']
    assert len(api.rules) == 1


def test_a_rule_at_another_level_or_switched_off_does_not_count_as_a_block_rule() -> None:
    api = Library({}, _held_by_p9())
    person = {'subject_kind': 'person', 'subject': {'person_id': 'p9'}}
    api.rules = [
        {**person, 'level': 'hide', 'enabled': True},
        {**person, 'level': 'block', 'enabled': False},
    ]
    mem.exclude(api, _identity_photos(3), 1.0, minimum=1)
    assert [path for path, _ in api.posts] == ['/library/exclusions']


def test_the_person_is_the_one_of_the_identitys_own_face_not_a_bystander() -> None:
    bystander = {'box': [0.0, 0.0, 0.1, 0.1], 'person_id': 'spouse'}
    details = {
        f'f{i}': {'faces': [bystander, {'box': MAIN_BOX, 'person_id': 'own'}]} for i in range(20)
    }
    persons, split, _ = mem.exclude(Library({}, details), _identity_photos(20), 1.0, minimum=1)
    assert persons == {'own'}
    assert split['a']['person_votes'] == 20


def test_a_split_identity_is_scored_and_its_split_is_reported() -> None:
    links = ['own'] * 14 + ['other'] * 6 + [None] * 11
    details = {f'f{i}': {'faces': [{'box': MAIN_BOX, 'person_id': w}]} for i, w in enumerate(links)}
    persons, split, _ = mem.exclude(Library({}, details), _identity_photos(31), 1.0, minimum=1)
    assert persons == {'own'}
    assert split['a'] == {
        'person_votes': 14,
        'runner_up_votes': 6,
        'unassigned_main_faces': 11,
        'photos_without_matching_face': 0,
    }


def test_an_excluded_identity_with_no_person_refuses_before_any_rule_is_written() -> None:
    api = Library({}, {'f0': {'faces': []}})
    with pytest.raises(SystemExit) as stopped:
        mem.exclude(api, _identity_photos(1), 1.0)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert api.posts == []


def _crowd(
    n: int, grouped: int, per: int = 3, leaks: tuple[str, ...] = ()
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``n`` excluded identities of ``per`` face photos; the first ``grouped`` have their main faces linked to a
    person, the others none. Photos in ``leaks`` carry a face of the person of their identity."""
    photos, details = [], {}
    for k in range(n):
        for i in range(per):
            image_id = f'x{k}_{i}'
            photos.append(
                {
                    'image_id': image_id,
                    'file': f'{image_id}.jpg',
                    'identity': f'id{k}',
                    'excluded': True,
                    'main_box': MAIN_BOX,
                    'kind': 'face',
                    'series': 0,
                }
            )
            person = f'p{k}' if k < grouped else None
            details[image_id] = {'faces': [{'box': MAIN_BOX, 'person_id': person}]}
    return photos, details


def test_identities_with_no_person_are_listed_and_the_rest_are_scored() -> None:
    photos, details = _crowd(50, 36)
    api = Library({}, details)
    persons, reports, ungrouped = mem.exclude(api, photos, 1.0)
    assert len(persons) == 36
    assert ungrouped == {f'id{k}' for k in range(36, 50)}
    assert reports['id40']['person_votes'] == 0
    assert len(api.posts) == 36  # a rule for each identity that has a person, none for the others


def test_fewer_than_the_minimum_scored_refuses_naming_both_counts_before_any_rule(
    capsys: pytest.CaptureFixture[str],
) -> None:
    photos, details = _crowd(50, 25)
    api = Library({}, details)
    with pytest.raises(SystemExit) as stopped:
        mem.exclude(api, photos, 1.0)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    err = capsys.readouterr().err
    assert 'only 25 of 50' in err
    assert 'at least 30' in err
    assert api.posts == []


def test_the_floor_keeps_the_leak_bound_meaningful() -> None:
    assert mem.MIN_EXCLUDED_SCORED == 30
    assert wilson(0, mem.MIN_EXCLUDED_SCORED)[1] == pytest.approx(0.1135, abs=1e-4)


def _run_crowd(tmp_path: Path, grouped: int, leak_image: str | None, *extra: str) -> int:
    """``mem.main`` over 36 identities of 3 photos, ``grouped`` of them with a person; memories place the
    photos of the identities with no person and ``leak_image`` (a photo of a scored identity whose face is
    linked to no person), if any."""
    photos, details = _crowd(36, grouped, per=4)
    if leak_image:
        details[leak_image] = {'faces': [{'box': MAIN_BOX, 'person_id': None}], 'excluded_by': []}
    for n in range(500):
        photos.append(
            {'image_id': f'o{n}', 'identity': None, 'excluded': False, 'main_box': None,
             'kind': 'face', 'series': 0}
        )  # fmt: skip
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    placed = [f'o{n}' for n in range(500)] + [f'x{k}_0' for k in range(grouped, 36)]
    if leak_image:
        placed.append(leak_image)
    api = Library({'m': placed}, details)
    return mem.main(['--project', 'p', '--work', str(tmp_path), *extra], api=api)


def test_a_run_with_unassigned_identities_scores_the_rest_and_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run_crowd(tmp_path, 30, None)
    printed = capsys.readouterr().out
    assert (
        code == 0
    )  # the 6 identities with no person are not excluded, so their photos are not leaks
    assert '"excluded_identities_scored": 30' in printed
    assert '"identities_not_grouped": {"id30": {"person_votes": 0' in printed
    assert '"identity_leak_wilson_upper95_at_zero": 0.113' in printed


def _truth_file(path: Path, status: str) -> Path:
    path.write_text(json.dumps({'file': 'x3_3.jpg', 'question': 'excluded', 'status': status}))
    return path


def test_a_photo_of_a_scored_identity_in_a_memory_is_a_suspect_the_run_cannot_score_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_crowd(tmp_path, 30, 'x3_3') == ea.EXIT_PRECONDITION
    assert 'not measured (no verified truth for 1 suspects)' in capsys.readouterr().out
    written = json.loads((tmp_path / pt.SUSPECTS_FILE).read_text())
    assert written == [
        {'image_id': 'x3_3', 'file': 'x3_3.jpg', 'question': 'excluded', 'placements': 1}
    ]


def test_a_photo_of_a_scored_identity_in_a_memory_counts_as_a_leak_even_when_its_face_has_no_person(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    truth = _truth_file(tmp_path / 'truth.jsonl', 'face')
    assert (
        _run_crowd(tmp_path, 30, 'x3_3', '--placed-truth', str(truth)) == 0
    )  # one in 507 is a handful
    out = capsys.readouterr().out
    assert 'pass (k 1, n 507' in out
    assert 'judged suspects {"face": 1, "suspects": 1}' in out


def test_the_same_photo_judged_without_the_face_passes(tmp_path: Path) -> None:
    truth = _truth_file(tmp_path / 'truth.jsonl', 'present_no_face')
    assert _run_crowd(tmp_path, 30, 'x3_3', '--placed-truth', str(truth)) == 0


def test_an_invalid_truth_file_stops_the_run_before_it_calls_the_api(tmp_path: Path) -> None:
    truth = tmp_path / 'truth.jsonl'
    truth.write_text(json.dumps({'file': 'x3_3.jpg', 'question': 'excluded', 'status': 'maybe'}))
    with pytest.raises(SystemExit) as stopped:
        _run_crowd(tmp_path, 30, 'x3_3', '--placed-truth', str(truth))
    assert stopped.value.code == ea.EXIT_PRECONDITION


def test_scoring_alone_reads_the_memories_without_grouping_profile_or_builds(
    tmp_path: Path,
) -> None:
    truth = _truth_file(tmp_path / 'truth.jsonl', 'face')
    photos, details = _crowd(36, 30, per=4)
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    api = Library({'m': ['x3_3']}, details)
    code = mem.main(
        ['--project', 'p', '--work', str(tmp_path), '--score-only', '--placed-truth', str(truth)],
        api=api,
    )
    assert code == ea.EXIT_TOO_FEW  # one photo placed
    assert api.puts == []
    assert [path for path, _ in api.posts] == ['/library/exclusions'] * 30


def test_the_run_groups_the_people_first_and_refuses_when_an_excluded_one_has_no_person(
    tmp_path: Path,
) -> None:
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(_identity_photos(1))))
    api = Library({}, {'f0': {'faces': []}})
    with pytest.raises(SystemExit) as stopped:
        mem.main(['--project', 'p', '--work', str(tmp_path)], api=api)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert api.posts == [('/library/people/grouping/runs', {'mode': 'full'})]


def test_a_manifest_written_before_main_boxes_is_refused(tmp_path: Path) -> None:
    old = [{k: v for k, v in p.items() if k != 'main_box'} for p in _identity_photos(3)]
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(old)))
    api = Library({}, _held_by_p9())
    with pytest.raises(SystemExit) as stopped:
        mem.main(['--project', 'p', '--work', str(tmp_path)], api=api)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert api.posts == []


def _library_manifest(series: int, per_series: int = 10) -> list[dict[str, Any]]:
    """``per_series`` face photos and as many utility photos in each of ``series`` series."""
    return [
        {'series': k, 'kind': kind, 'excluded': False, 'identity': None}
        for k in range(series)
        for kind in ('face', 'utility')
        for _ in range(per_series)
    ]


def test_months_count_the_eligible_photos_and_meanings_on_leave_the_utility_photos_out() -> None:
    photos = _library_manifest(40)
    off = mem.capture_months(photos, False)
    on = mem.capture_months(photos, True)
    assert sum(off.values()) == 800
    assert sum(on.values()) == 400
    assert sorted(off)[:2] == ['2019:02', '2019:03']
    assert len(off) == 13  # 40 series of 9 days from 25 February: February 2019 to February 2020
    photos[0]['excluded'] = True
    assert sum(mem.capture_months(photos, False).values()) == 799


def test_the_profile_gives_each_memory_the_least_that_reaches_the_sample() -> None:
    photos = _library_manifest(40, per_series=15)  # 1200 photos, 3 full months of about 300
    numbers, reach = mem.profile_numbers(photos, False)
    k = numbers['selection']['photos']
    assert reach >= mem.MIN_MEMORY_PHOTOS
    assert numbers['surfacing'] == {'max_new_per_day': mem.PROFILE_MAX_NEW_PER_DAY}
    assert numbers['period_max_suggested'] == mem.PROFILE_MAX_PERIODS
    assert mem.placed(k - 1, [300, 300, 300]) < mem.MIN_MEMORY_PHOTOS
    assert 24 <= k <= 200


def test_a_library_that_cannot_reach_the_sample_gets_the_ceiling_and_its_real_reach() -> None:
    numbers, reach = mem.profile_numbers(_library_manifest(40, per_series=3), True)
    assert numbers['selection']['photos'] == mem.PROFILE_MAX_PHOTOS
    assert reach < mem.MIN_MEMORY_PHOTOS


def test_the_profile_is_created_when_none_is_saved_and_laid_over_a_saved_one() -> None:
    api = Library({}, {})
    numbers = {'surfacing': {'max_new_per_day': 20}, 'selection': {'photos': 99}}
    mem.set_memories_profile(api, numbers)
    assert api.puts[0][0] == '/memories_profiles/default'
    assert api.puts[0][1]['expected_revision'] is None
    assert api.puts[0][1]['body'] == numbers
    api.profile = {'revision': 4, 'body': {'surfacing': {'shown_days': 9}, 'weights': {'size': 2}}}
    mem.set_memories_profile(api, numbers)
    saved = api.puts[1][1]
    assert saved['expected_revision'] == 4
    assert saved['body']['surfacing'] == {'shown_days': 9, 'max_new_per_day': 20}
    assert saved['body']['weights'] == {'size': 2}


def test_the_profile_is_saved_after_the_exclusions_and_before_the_builds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos, details = _crowd(mem.MIN_EXCLUDED_SCORED, mem.MIN_EXCLUDED_SCORED)
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    api = Library({}, details)
    assert mem.main(['--project', 'p', '--work', str(tmp_path)], api=api) == ea.EXIT_TOO_FEW
    printed = capsys.readouterr().out
    assert '"identity_persons": {"id0": {"person_votes": 3' in printed
    assert [path for path, _ in api.posts] == [
        '/library/people/grouping/runs',
        *['/library/exclusions'] * mem.MIN_EXCLUDED_SCORED,
        '/library/events/rebuild',
        '/library/memories/build',
    ]
    assert [path for path, _ in api.puts] == ['/memories_profiles/default']


def _ratings(
    path: Path,
    n: int,
    selection: int = 4,
    period: int = 2,
    source: str = 'template',
    rediscover: int = 3,
    calendar: int = 2,
    calendar_kind: str = 'calendar',
) -> Path:
    kinds = ['period'] * period + ['rediscover'] * rediscover + [calendar_kind] * calendar
    with path.open('w', newline='') as h:
        w = csv.writer(h)
        w.writerow(['memory_id', 'kind', 'title_source', 'title', 'photos', *mem.CRITERIA])
        for i in range(n):
            kind = kinds[i] if i < len(kinds) else 'trip'
            w.writerow([f'm{i}', kind, source, f'T{i}', 10, selection, 4, 4, 4])
    return path


def test_the_rating_sheet_carries_the_served_title_source_of_each_memory(tmp_path: Path) -> None:
    mems = mem.memories_with_photos(Library({'m1': ['f1', 'f2']}, {}))
    assert mems[0]['title_source'] == 'template'
    sheet = tmp_path / 'sheet.csv'
    mem.write_rating_sheet(sheet, mems)
    (row,) = csv.DictReader(sheet.open(newline=''))
    assert (row['memory_id'], row['kind'], row['title_source'], row['photos']) == (
        'm1',
        'trip',
        'template',
        '2',
    )
    assert row['title'] == 'm1'
    assert [row[c] for c in mem.CRITERIA] == [''] * len(mem.CRITERIA)


def test_the_rating_sheet_carries_stage_the_reason_shown_today_and_photos_added(
    tmp_path: Path,
) -> None:
    card: dict[str, Any] = {
        'stage': 'draft',
        'surfaced': {'label': 'Years ago', 'value': '5'},
    }
    assert mem.surfaced_reason(card['surfaced']) == 'Years ago: 5'
    assert mem.surfaced_reason(None) == ''
    sheet = tmp_path / 'sheet.csv'
    mem.write_rating_sheet(
        sheet,
        [
            {
                'memory_id': 'm1', 'kind': 'trip', 'title_source': 'template', 'title': 'T',
                'stage': 'draft', 'surfaced_reason': 'Years ago: 5', 'n_added': 2, 'photos': ['a'],
            }
        ],
    )  # fmt: skip
    (row,) = csv.DictReader(sheet.open(newline=''))
    assert (row['stage'], row['surfaced_reason'], row['n_added']) == ('draft', 'Years ago: 5', '2')


def test_a_memory_card_without_the_new_fields_still_makes_a_sheet_row() -> None:
    (m,) = mem.memories_with_photos(Library({'m1': ['f1']}, {}))
    assert (m['stage'], m['surfaced_reason'], m['n_added']) == ('ready', '', 0)


@pytest.mark.parametrize('source', sorted(mem.TITLE_SOURCES_ALLOWED))
def test_every_allowed_title_source_passes_the_count(tmp_path: Path, source: str) -> None:
    result, code = mem.score_ratings(_ratings(tmp_path / 'a.csv', 30, source=source))
    assert code == 0
    assert result['title_sources'] == {source: 30}
    assert result['titles_outside_allowed'] == 0


@pytest.mark.parametrize('source', ['vlm', '', 'made_up'])
def test_a_title_from_outside_the_allowed_sources_fails_the_count(
    tmp_path: Path, source: str
) -> None:
    result, code = mem.score_ratings(_ratings(tmp_path / 'a.csv', 30, source=source))
    assert code == 1
    assert result['verdict'] == 'fail'
    assert result['titles_outside_allowed'] == 30


def test_the_rating_bar_needs_mean_floor_sample_and_period_memories(tmp_path: Path) -> None:
    assert mem.score_ratings(_ratings(tmp_path / 'a.csv', 30))[1] == 0
    assert mem.score_ratings(_ratings(tmp_path / 'b.csv', 29))[1] == 3
    assert mem.score_ratings(_ratings(tmp_path / 'c.csv', 30, period=1))[1] == 3
    assert mem.score_ratings(_ratings(tmp_path / 'd.csv', 30, selection=2))[1] == 1
    assert mem.score_ratings(_ratings(tmp_path / 'e.csv', 30, rediscover=2))[1] == 3
    assert mem.score_ratings(_ratings(tmp_path / 'f.csv', 30, calendar=1))[1] == 3


def test_a_tradition_counts_with_a_calendar_memory_for_the_calendar_minimum(tmp_path: Path) -> None:
    result, code = mem.score_ratings(_ratings(tmp_path / 'a.csv', 30, calendar_kind='tradition'))
    assert code == 0
    assert result['calendar_or_tradition_memories'] == 2
    assert result['rediscover_memories'] == 3


def test_compare_prints_both_means(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    now = _ratings(tmp_path / 'now.csv', 30)
    earlier = _ratings(tmp_path / 'earlier.csv', 20, selection=3)
    assert mem.main(['--ratings', str(now), '--compare', str(earlier)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed['mean'] == pytest.approx(4.0)
    assert printed['earlier_mean'] == pytest.approx(3.75)


# ------------------------------------------------------------------ render


def _tl(starts: list[float], beats: list[float], last: float = 4.0) -> dict[str, Any]:
    items = [{'start_s': s, 'duration_s': 2.0} for s in starts]
    items[-1]['duration_s'] = last
    return {'timeline': {'items': items, 'end_card': {'duration_s': 3.0}}, 'beats': beats}


class Renders:
    def __init__(self, statuses: list[str], doc: dict[str, Any]) -> None:
        self.statuses, self.doc, self.posted = list(statuses), doc, 0

    def get(self, path: str, **params: Any) -> Any:
        if path.endswith('/timeline'):
            return self.doc
        if path == '/library/memories':
            return {'memories': [{'memory_id': 'm'}], 'next_cursor': None}
        return {'status': self.statuses.pop(0)}

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.posted += 1
        return {'render_id': 'r', 'job_id': 'j'}


def test_cuts_are_counted_against_the_nearest_beat_within_50_ms() -> None:
    doc = _tl([0.0, 2.04, 4.2, 6.0], [2.0, 4.0, 6.0])
    assert rb.cuts_on_beat(doc) == (2, 3)  # 2.04 and 6.0 hit; 4.2 is 200 ms off
    assert rb.cuts_on_beat(_tl([0.0, 1.0], [])) == (0, 1)


def test_the_memory_is_picked_by_the_closest_timeline_length_within_tolerance() -> None:
    assert rb.duration_s(_tl([0.0, 50.0], [])['timeline']) == 57.0
    assert rb.pick_memory(Renders([], _tl([0.0, 50.0], []))) == 'm'
    assert rb.pick_memory(Renders([], _tl([0.0, 10.0], []))) is None


def test_a_render_over_budget_fails_and_a_failed_render_fails() -> None:
    clock = iter(range(0, 10_000, 40))  # every call of the clock is 40 s later
    seconds, status = rb.time_render(
        Renders(['running', 'done'], {}), 'm', 'p', 60.0, lambda: float(next(clock)), lambda s: None
    )
    assert status == 'done'
    assert seconds is not None
    assert seconds > 60.0
    assert rb.render_row([seconds] * 3, ['done'] * 3, 60.0)['verdict'] == 'fail'
    assert rb.render_row([30.0, 31.0, None], ['done', 'done', 'failed'], 60.0)['verdict'] == 'fail'
    assert rb.render_row([30.0, 31.0, 59.9], ['done'] * 3, 60.0)['verdict'] == 'pass'
    assert rb.render_row([30.0, 31.0], ['done'] * 2, 60.0)['verdict'] == 'too_few'


def test_a_render_that_never_finishes_stops_at_twice_the_budget() -> None:
    ticks = iter(range(0, 1000, 25))
    seconds, status = rb.time_render(
        Renders(['running'] * 50, {}), 'm', 'p', 60.0, lambda: float(next(ticks)), lambda s: None
    )
    assert seconds is None
    assert status == 'running'


def test_run_judges_time_and_beats_together() -> None:
    doc = _tl([0.0] + [2.0 * k for k in range(1, 60)], [2.0 * k for k in range(1, 60)])
    api = Renders(['done'] * 3, doc)
    rows, code = rb.run(api, 'm', 'landscape_1080p', 'hardware', 3, ['m'])
    assert [r['verdict'] for r in rows] == ['pass', 'pass']
    assert code == 0
    assert api.posted == 3
    late = _tl([0.0] + [2.0 * k + 0.3 for k in range(1, 60)], [2.0 * k for k in range(1, 60)])
    assert rb.run(Renders(['done'] * 3, late), 'm', 'p', 'cpu', 3, ['m'])[1] == 1


class ShortMemories:
    """Several memories of the target length, each with about 23 cuts, as the served timelines have."""

    def __init__(self, n: int, cuts: int = 23) -> None:
        starts = [2.4 * k for k in range(cuts + 1)]
        beats = [2.4 * k for k in range(1, cuts + 2)]
        self.docs = [_tl(starts, beats, last=2.4) for _ in range(n)]
        self.docs.append(_tl([0.0, 10.0], []))  # a memory far from the target length: never pooled
        self.posted: list[str] = []

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/memories':
            return {
                'memories': [{'memory_id': str(i)} for i in range(len(self.docs))],
                'next_cursor': None,
            }
        if path.endswith('/timeline'):
            return self.docs[int(path.split('/')[-2])]
        return {'status': 'done'}

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.posted.append(path)
        return {'render_id': 'r', 'job_id': 'j'}


def test_the_cuts_of_the_memories_of_the_target_length_are_pooled_for_the_bar() -> None:
    api = ShortMemories(3)
    assert rb.pool_memories(api, '0', 10) == ['0', '1', '2']
    assert rb.pool_memories(api, '0', 2) == ['0', '1']
    assert rb.pool_memories(api, '0', 1) == ['0']
    assert rb.pooled_cuts(api, ['0', '1', '2']) == (69, 69)


def test_one_memory_has_too_few_cuts_for_the_registered_bar_and_the_pool_has_enough() -> None:
    alone, code = rb.run(ShortMemories(3), '0', 'landscape_1080p', 'hardware', 3, ['0'])
    assert alone[1]['verdict'] == 'too_few'
    assert code == 3
    pooled, code = rb.run(ShortMemories(3), '0', 'landscape_1080p', 'hardware', 3, ['0', '1', '2'])
    assert [r['verdict'] for r in pooled] == ['pass', 'pass']
    assert pooled[1]['n'] == 69
    assert code == 0
    assert rb.MIN_CUTS == 50  # the bar is pooled for, never lowered


def test_an_identity_that_cannot_become_a_person_is_never_excluded_and_the_drops_are_counted(
    tmp_path: Path,
) -> None:
    _commons_shaped_like_the_public_set(tmp_path / 'c')
    _fill(tmp_path / 'f', FILL)
    rows = mem.read_labels(tmp_path / 'c' / 'labels.jsonl')
    series = mem.series_by_author(rows, mem.DEFAULT_SERIES, 0)
    everyone, _ = mem.excluded_identities(series, 0, _eligible(tmp_path / 'c'))
    assert len(everyone) > 4
    barred = sorted(everyone)[:4]
    eligibility = _eligible(
        tmp_path / 'c',
        **dict.fromkeys(barred[:2], 'too_few_gated_faces'),
        **dict.fromkeys(barred[2:], 'no_linked_group'),
    )
    excluded, dropped = mem.excluded_identities(series, 0, eligibility)
    assert not excluded & set(barred)
    assert excluded == everyone - set(barred)  # the cut of the others does not move
    assert dropped == {'too_few_gated_faces': 2, 'no_linked_group': 2}
    plan, plan_dropped = mem.plan_library(
        rows, [], _fill_names(tmp_path / 'f'), mem.DEFAULT_SERIES, 0, eligibility
    )
    assert plan_dropped == dropped
    assert not {p['identity'] for p in plan if p['excluded']} & set(barred)


def test_an_identity_missing_from_the_face_set_is_not_excluded() -> None:
    series = [[{'identity': 'x', 'path': f'p{i}'} for i in range(mem.MIN_PHOTOS_PER_EXCLUDED)]]
    assert mem.excluded_identities(series, 0, {}) == (set(), {'not_in_face_set': 1})


def _event_plan(tmp_path: Path, fill_count: int = FILL, seed: int = 0) -> list[dict[str, Any]]:
    _commons_shaped_like_the_public_set(tmp_path / 'c')
    _utility(tmp_path / 'u', 435)
    _fill(tmp_path / 'f', fill_count, with_person=300)
    plan, _ = mem.plan_library(
        mem.read_labels(tmp_path / 'c' / 'labels.jsonl'),
        mem.utility_paths(tmp_path / 'u'),
        _fill_names(tmp_path / 'f', seed),
        mem.DEFAULT_SERIES,
        seed,
        _eligible(tmp_path / 'c'),
    )
    return plan


def test_every_event_series_reaches_the_products_event_minimum_and_there_are_enough_of_them(
    tmp_path: Path,
) -> None:
    plan = _event_plan(tmp_path)
    sizes = Counter(p['series'] for p in plan)
    assert CandidateMinimums().event_photos == mem.EVENT_PHOTOS  # read from the product
    assert mem.EVENT_FILL_TO >= mem.EVENT_PHOTOS + mem.EVENT_ELIGIBLE
    assert mem.SMALL_FILL_TO < mem.EVENT_PHOTOS + mem.EVENT_ELIGIBLE
    assert len({p['series'] for p in plan}) >= mem.MIN_FRAMING_MEMORIES
    assert mem.event_candidates(plan, True) == mem.DEFAULT_SERIES >= mem.MIN_FRAMING_MEMORIES
    assert mem.event_candidates(plan, False) >= mem.MIN_FRAMING_MEMORIES
    big = [k for k, n in sizes.items() if n >= mem.EVENT_PHOTOS]
    assert len(big) >= mem.MIN_FRAMING_MEMORIES
    for k in big:
        eligible = [
            p for p in plan if p['series'] == k and not p['excluded'] and p['kind'] != 'utility'
        ]
        assert len(eligible) >= mem.EVENT_ELIGIBLE


def test_fill_photos_are_face_free_from_the_fill_set_and_used_once(tmp_path: Path) -> None:
    plan = _event_plan(tmp_path)
    fill = [p for p in plan if p['source'] == 'fill']
    allowed = set(_fill_names(tmp_path / 'f'))
    assert fill
    assert {p['path'] for p in fill} <= allowed
    assert len({p['path'] for p in fill}) == len(fill)
    assert all(
        int(Path(p['path']).stem) < FILL for p in fill
    )  # the 300 images with a person are never used
    assert all(p['identity'] is None and not p['excluded'] for p in fill)


def test_the_plan_is_the_same_for_the_same_seed_and_differs_for_another(tmp_path: Path) -> None:
    first = _event_plan(tmp_path / 'one')
    assert _event_plan(tmp_path / 'two') == first
    assert _event_plan(tmp_path / 'three', seed=1) != first


def test_a_fill_set_too_small_refuses_the_library(tmp_path: Path) -> None:
    with pytest.raises(mem.SampleTooSmallError, match='cannot fill'):
        _event_plan(tmp_path, fill_count=50)


# ------------------------------------------------------------------ verified references


def _curated(tmp_path: Path) -> Path:
    curated = tmp_path / 'identity_references.json'
    curated.write_text(json.dumps({'references': []}))
    return curated


def _prepare_argv(tmp_path: Path, work: Path, curated: Path) -> list[str]:
    return [
        '--prepare', '--commons', str(tmp_path), '--utility', str(tmp_path / 'u'),
        '--fill', str(tmp_path / 'f' / 'val2017'),
        '--fill-annotations', str(tmp_path / 'f' / 'instances.json'),
        '--work', str(work), '--references', str(curated),
    ]  # fmt: skip


def test_a_manifest_not_made_from_verified_references_is_refused_before_any_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos, details = _crowd(36, 36, per=4)
    (tmp_path / 'manifest.json').write_text(json.dumps({'photos': photos}))
    api = Library({}, details)
    with pytest.raises(SystemExit) as stopped:
        mem.main(['--project', 'p', '--work', str(tmp_path)], api=api)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert 'verified references' in capsys.readouterr().err
    assert api.posts == []


def test_an_identity_with_no_verified_reference_is_not_excluded_not_scored_and_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos, details = _crowd(36, 36, per=4)
    refused = {'id0': 'no verified reference for id0', 'id1': 'the reference box matches no face'}
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos, refused)))
    api = Library({'m': [f'x5_{i}' for i in range(4)]}, details)
    mem.main(['--project', 'p', '--work', str(tmp_path), '--score-only'], api=api)
    printed = capsys.readouterr().out
    assert [path for path, _ in api.posts].count('/library/exclusions') == 34
    assert '"identities_refused": {"id0": "no verified reference for id0"' in printed
    assert '"excluded_identities_scored": 34' in printed


def test_prepare_needs_the_curated_references(tmp_path: Path) -> None:
    (tmp_path / 'commons_faces.npz').write_bytes(b'')
    with pytest.raises(SystemExit) as stopped:
        mem.main(
            ['--prepare', '--commons', str(tmp_path), '--utility', str(tmp_path),
             '--fill', str(tmp_path), '--fill-annotations', str(tmp_path / 'i.json'),
             '--work', str(tmp_path / 'w')]
        )  # fmt: skip
    assert stopped.value.code == 2


def test_prepare_takes_the_main_boxes_from_the_curated_references_and_stamps_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / 'w'
    (tmp_path / 'commons_faces.npz').write_bytes(b'')
    curated = _curated(tmp_path)
    seen: dict[str, Any] = {}

    def boxes(faces: Path, photos: list[dict[str, Any]], references: dict[str, Any]) -> Any:
        seen.update(faces=faces, photos=photos, references=references)
        return {p['file']: MAIN_BOX for p in photos}, {'id3': 'no verified reference for id3'}

    def prepared(*args: Any) -> dict[str, Any]:
        seen['main_boxes'] = args[8]
        work.mkdir()
        manifest = {'series': 1, 'photos': [], 'identities_dropped': {}}
        (work / 'manifest.json').write_text(json.dumps(manifest))
        return manifest

    monkeypatch.setattr(mem, 'identity_eligibility', lambda path: {})
    monkeypatch.setattr(mem, 'fill_paths', lambda *a: [])
    monkeypatch.setattr(mem, 'photo_records', lambda path: [{'file': 'a/x.jpg', 'identity': 'id3'}])
    monkeypatch.setattr(mem.refs, 'boxes_by_references', boxes)
    monkeypatch.setattr(mem, 'prepare', prepared)
    monkeypatch.setattr(mem, 'prediction_line', lambda photos: 'predicted')
    code = mem.main(_prepare_argv(tmp_path, work, curated))
    manifest = json.loads((work / 'manifest.json').read_text())
    assert code == 0
    assert seen['main_boxes'] == {'a/x.jpg': MAIN_BOX}
    assert seen['photos'] == [{'file': 'a/x.jpg', 'identity': 'id3', 'path': 'a/x.jpg'}]
    assert manifest['references']['refused'] == {'id3': 'no verified reference for id3'}
    assert manifest['references']['file'] == 'identity_references.json'
