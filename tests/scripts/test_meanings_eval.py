"""The meanings evaluation: picks, sheets, verdict counting and every "not measured" path (lane L-C5)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image

from scripts.bench import library_eval_meanings as me


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

N_PHOTOS = 120


def _library(tmp: Path) -> dict[str, Path]:
    """120 tiny COCO files and 4 utility files, an ingested manifest, empty group manifest."""
    for name, count in (('coco', N_PHOTOS), ('utility', 4)):
        folder = tmp / name / ('val2017' if name == 'coco' else 'images')
        folder.mkdir(parents=True)
        for i in range(count):
            Image.new('RGB', (40, 30), (i, 10, 10)).save(folder / f'{i}.jpg')
    photos = [
        {'file': f'val2017/{i}.jpg', 'set': 'coco', 'image_id': f'c{i}'} for i in range(N_PHOTOS)
    ] + [{'file': f'images/{i}.jpg', 'set': 'utility', 'image_id': f'u{i}'} for i in range(4)]
    work = tmp / 'work'
    work.mkdir()
    (work / 'library.json').write_text(json.dumps({'photos': photos}))
    (work / 'groups.json').write_text(json.dumps([]))
    return {'coco': tmp / 'coco', 'utility': tmp / 'utility'}


class Product:
    """A fake API; ``matches`` maps a meaning name to the ids it matched."""

    def __init__(
        self,
        matches: dict[str, list[str]],
        state: str = 'on',
        events: Mapping[str, list[str] | None] | None = None,
    ) -> None:
        self.matches, self.state = matches, state
        self.events = events or {}
        self.posts: list[tuple[str, dict[str, Any]]] = []

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/meanings/status':
            return {'state': self.state}
        if path == '/library/meanings':
            items = [{'name': n, 'meaning_id': f'id_{n}'} for n in self.matches]
            return {'items': items, 'next_cursor': None}
        if path.startswith('/library/meanings/'):
            name = path.split('/')[3].removeprefix('id_')
            return {'photos': [{'image_id': i} for i in self.matches[name]], 'next_cursor': None}
        if path.endswith('/meanings') and path.startswith('/library/photos/'):
            hit = path.split('/')[3] in {'u0', 'u1'}
            return {'meanings': [{'kind': 'utility' if hit else 'theme'}]}
        if path == '/library/events':
            cards = [
                {'event_id': day, 'start_local': f'{day}T10:00:00', 'photo_count': 9}
                for day in self.events
            ]
            return {'events': cards, 'next_cursor': None}
        if path.startswith('/library/events/'):
            return {'meanings': [{'name': n} for n in self.events[path.rsplit('/', 1)[1]] or []]}
        raise AssertionError(path)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.posts.append((path, body))
        return {'id': 'j'}


def _write_groups(work: Path, days: list[str]) -> None:
    groups = [
        {'meaning': me.MEANINGS[n], 'day': day, 'photos': [{'file': f'g{n}.jpg'}]}
        for n, day in enumerate(days)
    ]
    (work / 'groups').mkdir(exist_ok=True)
    for n in range(len(days)):
        Image.new('RGB', (40, 30), 'red').save(work / 'groups' / f'g{n}.jpg')
    (work / 'groups.json').write_text(json.dumps(groups))


def _all_matches(per: int) -> dict[str, list[str]]:
    return {name: [f'c{i}' for i in range(per)] for name in me.MEANINGS}


def _verdicts(work: Path, wrong: dict[str, int]) -> Path:
    picks = json.loads((work / 'picks.json').read_text())
    seen: dict[str, int] = {}
    lines = []
    for p in picks:
        key = p['id'].split(':')[0]
        n = seen[key] = seen.get(key, 0) + 1
        bad = n <= wrong.get(key, 0)
        lines.append(json.dumps({'id': p['id'], 'verdict': 'wrong' if bad else 'right'}))
    path = work / 'verdicts.jsonl'
    path.write_text('\n'.join(lines))
    return path


def _run(api: Product, work: Path, roots: dict[str, Path], verdicts: Path | None = None):
    return me.run_score(api, work, roots, verdicts)


def test_the_sample_is_50_at_a_fixed_seed_and_all_of_a_small_meaning() -> None:
    ids = [f'c{i}' for i in range(120)]
    first = me.pick_sample(ids, 3)
    assert len(first) == 50
    assert first == me.pick_sample(list(reversed(ids)), 3)
    assert me.pick_sample(ids[:30], 3) == sorted(ids[:30])


def test_meanings_off_is_not_measured_and_exits_4(tmp_path: Path) -> None:
    roots = _library(tmp_path)
    rows, code = _run(Product({}, state='off'), tmp_path / 'work', roots)
    assert code == me.EXIT_NOT_MEASURED
    assert rows[0]['reason'] == 'meanings off'


def test_without_verdicts_the_sheets_are_written_and_the_run_is_pending(tmp_path: Path) -> None:
    roots = _library(tmp_path)
    work = tmp_path / 'work'
    rows, code = _run(Product(_all_matches(60)), work, roots)
    assert (rows, code) == ([], me.EXIT_PENDING)
    picks = json.loads((work / 'picks.json').read_text())
    assert len([p for p in picks if p['meaning'] == 'snow']) == 50
    assert max(p['cell'] for p in picks) < me.SHEET_CELLS
    assert len({p['sheet'] for p in picks if p['meaning'] == 'snow'}) == 2
    assert all((work / 'sheets' / p['sheet']).exists() for p in picks)


def test_five_wrong_of_fifty_pass_and_six_fail(tmp_path: Path) -> None:
    roots = _library(tmp_path)
    work = tmp_path / 'work'
    _run(Product(_all_matches(60)), work, roots)
    rows, code = _run(Product(_all_matches(60)), work, roots, _verdicts(work, {'snow': 5}))
    assert next(r for r in rows if r['bar'] == 'wrong_matches:snow')['verdict'] == 'pass'
    rows, code = _run(Product(_all_matches(60)), work, roots, _verdicts(work, {'snow': 6}))
    assert next(r for r in rows if r['bar'] == 'wrong_matches:snow')['verdict'] == 'fail'
    assert code == 1


def test_a_meaning_with_ten_matches_may_have_one_wrong(tmp_path: Path) -> None:
    roots = _library(tmp_path)
    work = tmp_path / 'work'
    matches = _all_matches(60) | {'food': [f'c{i}' for i in range(10)]}
    _run(Product(matches), work, roots)
    ok = _run(Product(matches), work, roots, _verdicts(work, {'food': 1}))[0]
    assert next(r for r in ok if r['bar'] == 'wrong_matches:food')['verdict'] == 'pass'
    bad = _run(Product(matches), work, roots, _verdicts(work, {'food': 2}))[0]
    assert next(r for r in bad if r['bar'] == 'wrong_matches:food')['verdict'] == 'fail'


def test_unlisted_and_matchless_meanings_are_not_measured_and_do_not_fail(tmp_path: Path) -> None:
    roots = _library(tmp_path)
    work = tmp_path / 'work'
    matches = _all_matches(60)
    del matches['pets']
    matches['city'] = []
    _run(Product(matches), work, roots)
    rows, _ = _run(Product(matches), work, roots, _verdicts(work, {}))
    by = {r['bar']: r for r in rows}
    assert by['wrong_matches:pets']['reason'] == 'not listed'
    assert by['wrong_matches:city']['reason'] == 'no stored match'
    assert by['wrong_matches:snow']['verdict'] == 'pass'


def test_a_meaning_on_the_phrase_floor_says_so(tmp_path: Path) -> None:
    roots = _library(tmp_path)
    work = tmp_path / 'work'
    _run(Product(_all_matches(60)), work, roots)
    rows, _ = _run(Product(_all_matches(60)), work, roots, _verdicts(work, {}))
    by = {r['bar']: r for r in rows}
    assert 'threshold' not in by['wrong_matches:snow']
    assert 'phrase floor' in by['wrong_matches:food']['threshold']


def test_a_missing_verdict_keeps_the_run_pending(tmp_path: Path) -> None:
    roots = _library(tmp_path)
    work = tmp_path / 'work'
    _run(Product(_all_matches(60)), work, roots)
    path = _verdicts(work, {})
    path.write_text('\n'.join(path.read_text().splitlines()[:-1]))
    assert _run(Product(_all_matches(60)), work, roots, path)[1] == me.EXIT_PENDING


def test_a_verdict_that_is_neither_right_nor_wrong_stops_the_run(tmp_path: Path) -> None:
    path = tmp_path / 'v.jsonl'
    path.write_text(json.dumps({'id': 'snow:00', 'verdict': 'maybe'}))
    with pytest.raises(SystemExit, match='neither'):
        me.count_verdicts(path)


def test_groups_two_wrong_of_ten_pass_three_fail_and_a_group_without_an_event_counts_wrong(
    tmp_path: Path,
) -> None:
    roots = _library(tmp_path)
    work = tmp_path / 'work'
    days = [f'2019-05-{d:02d}' for d in range(1, 21, 2)]
    _write_groups(work, days)
    events = {d: ['snow'] for d in days}
    product = Product(_all_matches(60), events=events)
    _run(product, work, roots)
    ok = _run(product, work, roots, _verdicts(work, {'group': 2}))[0][-2]
    assert (ok['k'], ok['n'], ok['verdict']) == (2, 10, 'pass')
    bad = _run(product, work, roots, _verdicts(work, {'group': 3}))[0][-2]
    assert bad['verdict'] == 'fail'
    events_missing = dict(events)
    del events_missing[days[0]]
    product = Product(_all_matches(60), events=events_missing)
    _run(product, work, roots)
    row = _run(product, work, roots, _verdicts(work, {'group': 2}))[0][-2]
    assert (row['k'], row['n'], row['groups_without_event']) == (3, 10, 1)
    assert row['verdict'] == 'fail'


def test_the_utility_recall_is_reported_with_its_counts(tmp_path: Path) -> None:
    roots = _library(tmp_path)
    work = tmp_path / 'work'
    _run(Product(_all_matches(60)), work, roots)
    rows, _ = _run(Product(_all_matches(60)), work, roots, _verdicts(work, {}))
    assert rows[-1] == {
        'bar': 'utility_photos_in_a_utility_meaning',
        'verdict': 'reported',
        'k': 2,
        'n': 4,
    }


def test_groups_are_written_with_times_a_day_apart_and_sizes_in_range(tmp_path: Path) -> None:
    roots = _library(tmp_path)
    library = json.loads((tmp_path / 'work' / 'library.json').read_text())['photos']
    written: dict[str, str] = {}
    groups = me.make_groups(
        Product(_all_matches(60)),
        library,
        roots,
        tmp_path / 'work',
        lambda p, t: written.update({p.name: t}),
    )
    assert len(groups) == 10
    assert all(me.GROUP_MIN <= len(g['photos']) <= me.GROUP_MAX for g in groups)
    assert len({g['day'] for g in groups}) == 10
    assert len(written) == sum(len(g['photos']) for g in groups)
    assert all(
        t.startswith(g['day'].replace('-', ':'))
        for g in groups
        for t in [written[g['photos'][0]['file']]]
    )
