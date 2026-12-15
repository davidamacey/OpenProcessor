"""The ``event_meanings`` row (scripts/bench/_eval_event_meanings.py) against a fake API: which groups are
used, a day and a capture time per group, the counting per event, the ledger lines, the registered bars,
the precondition, and the row's place in EK10's script (own project, chosen by name only)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

import pytest

from scripts.bench import (
    _eval_event_meanings as em,
    _eval_understand_data as data,
    library_eval_understand as lu,
)
from scripts.bench._eval_api import EXIT_TOO_FEW, exit_code
from scripts.bench._eval_run_ch9 import UnregisteredBarError
from tests._fake_args import fake_as


if TYPE_CHECKING:
    import argparse
    from pathlib import Path

    from scripts.bench._eval_api import Api

BARS = {b.name: b for b in em.event_meaning_bars()}


@pytest.fixture(autouse=True)
def _a_cut_is_adopted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The row's counting is tested as if fireworks had an adopted cut; no event cut ships today (see the last tests)."""
    monkeypatch.setattr(em, 'ADOPTED', ('fireworks',))


class FakeApi:
    """The routes the row reads. ``events`` maps a day to ``(photo_count, meaning names)``."""

    def __init__(
        self,
        events: dict[str, tuple[int, list[str]]] | None = None,
        *,
        listed: dict[str, list[str]] | None = None,
        memories: dict[str, list[str]] | None = None,
        ingest_status: str = 'success',
    ) -> None:
        self.events = events or {}
        self.listed = listed if listed is not None else {'fireworks': []}
        self.memories = memories if memories is not None else {}
        self.ingest_status = ingest_status
        self.posts: list[tuple[str, dict[str, Any]]] = []

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.posts.append((path, body))
        if path == '/ingest/image':
            name = body['path'].rsplit('/', 1)[1]
            return {'status': self.ingest_status, 'image_id': f'img-{name}'}
        return {'id': f'job{len(self.posts)}'}

    def get(self, path: str, **params: Any) -> Any:
        if path.startswith('/jobs/'):
            return {'status': 'completed'}
        if path == em.STATUS:
            return {'model': 'pe_core_l14_336@1'}
        if path == '/library/events':
            return {
                'events': [
                    {'event_id': day, 'start_local': f'{day}T10:00:00', 'photo_count': count}
                    for day, (count, _) in self.events.items()
                ]
            }
        if path.startswith('/library/events/'):
            names = self.events[path.rsplit('/', 1)[1]][1]
            return {'meanings': [{'name': n} for n in names]}
        if path == '/library/meanings':
            return {'items': [{'name': n, 'meaning_id': f'm-{n}'} for n in self.listed]}
        if path.endswith('/photos') and path.startswith('/library/meanings/'):
            name = path.split('/')[3].removeprefix('m-')
            return {'photos': [{'image_id': i} for i in self.listed.get(name, [])]}
        if path == em.MEMORIES:
            assert params['kind'] == 'event'
            return {'memories': [{'memory_id': m} for m in self.memories]}
        if path.startswith(f'{em.MEMORIES}/'):
            names = self.memories[path.rsplit('/', 1)[1]]
            return {'meanings': [{'name': n} for n in names]}
        raise AssertionError(path)


def _group(gid: str, kind: str, status: str, files: list[str] | None = None) -> dict[str, Any]:
    return {
        'id': gid,
        'kind': kind,
        'uploader': 'u',
        'day': '2015-01-01',
        'files': files or ['a.jpg'],
    }


def _truth(*rows: tuple[str, str, str]) -> dict[str, dict[str, Any]]:
    return {gid: {'kind': kind, 'status': status} for gid, kind, status in rows}


# ------------------------------------------------------------------ the library


def test_an_unsettled_group_and_a_group_of_a_parked_kind_are_never_used() -> None:
    groups = [
        _group('g3', 'fireworks', 'confirmed'),
        _group('g1', 'dinner', 'rejected'),
        _group('g2', 'fireworks', 'unsettled'),
        _group('g4', 'picnic', 'confirmed'),
        _group('g5', 'hiking', 'confirmed'),
    ]
    truth = _truth(
        ('g1', 'dinner', 'rejected'),
        ('g2', 'fireworks', 'unsettled'),
        ('g3', 'fireworks', 'confirmed'),
        ('g4', 'picnic', 'confirmed'),
        ('g5', 'hiking', 'confirmed'),
    )
    assert [g['id'] for g in em.selected_groups(groups, truth)] == ['g1', 'g3']


def _library(tmp_path: Path) -> tuple[Path, Path, list[dict[str, Any]], dict[str, Any]]:
    root, work = tmp_path / 'root', tmp_path / 'work'
    root.mkdir()
    work.mkdir()
    for name in ('f1.jpg', 'f2.JPG', 'f3.jpg', 'u.jpg'):
        (root / name).write_bytes(name.encode())
    groups = [
        _group('gb', 'fireworks', 'confirmed', ['f1.jpg', 'f2.JPG']),
        _group('ga', 'dinner', 'rejected', ['f3.jpg']),
        _group('gu', 'fireworks', 'unsettled', ['u.jpg']),
    ]
    truth = _truth(
        ('ga', 'dinner', 'rejected'),
        ('gb', 'fireworks', 'confirmed'),
        ('gu', 'fireworks', 'unsettled'),
    )
    return root, work, groups, truth


def test_each_group_gets_its_own_day_and_the_product_builds_events_meanings_and_memories(
    tmp_path: Path,
) -> None:
    root, work, groups, truth = _library(tmp_path)
    api = FakeApi()
    written: list[tuple[str, str]] = []
    failed = em.build_event_groups(
        api, groups, truth, root, '/data/work', work, 5.0,
        writer=lambda path, taken: written.append((path.name, taken)),
    )  # fmt: skip
    assert failed == []
    assert sorted(p.name for p in (work / 'event_groups').iterdir()) == [
        'e000_000.jpg', 'e001_000.jpg', 'e001_001.JPG',
    ]  # fmt: skip
    taken = dict(written)
    assert set(taken) == {'e000_000.jpg', 'e001_000.jpg', 'e001_001.JPG'}
    assert taken['e001_001.JPG'][:10] != taken['e000_000.jpg'][:10]  # a day of its own
    assert taken['e001_001.JPG'][:10] == taken['e001_000.jpg'][:10]
    assert [path for path, _ in api.posts] == [
        *['/ingest/image'] * 3,
        '/library/events/rebuild',
        '/library/meanings/build',
        '/library/memories/build',
    ]
    assert api.posts[3][1] == {'scope': 'full'}
    manifest = json.loads((work / em.MANIFEST).read_text())
    assert [(g['id'], g['kind'], g['status']) for g in manifest] == [
        ('ga', 'dinner', 'rejected'),
        ('gb', 'fireworks', 'confirmed'),
    ]
    assert manifest[1]['image_ids'] == ['img-e001_000.jpg', 'img-e001_001.JPG']
    assert manifest[0]['day'] != manifest[1]['day']


def test_a_failed_ingest_stops_before_the_jobs_and_writes_no_manifest(tmp_path: Path) -> None:
    root, work, groups, truth = _library(tmp_path)
    api = FakeApi(ingest_status='error')
    failed = em.build_event_groups(
        api, groups, truth, root, '/data/work', work, 5.0, writer=lambda *_: None
    )
    assert len(failed) == 3
    assert [path for path, _ in api.posts] == ['/ingest/image'] * 3
    assert not (work / em.MANIFEST).exists()


# ------------------------------------------------------------------ the row


def _manifest(rows: list[tuple[str, str, str, list[str]]]) -> list[dict[str, Any]]:
    """(id, kind, status, image ids), each on its own day ``2020-01-NN``."""
    return [
        {'id': gid, 'kind': kind, 'status': status, 'day': f'2020-01-{n + 1:02d}', 'image_ids': ids}
        for n, (gid, kind, status, ids) in enumerate(rows)
    ]


def _events(manifest: list[dict[str, Any]], names: dict[str, list[str]]) -> dict[str, Any]:
    return {g['day']: (len(g['image_ids']), names.get(g['id'], [])) for g in manifest}


def _positives(n: int) -> list[tuple[str, str, str, list[str]]]:
    return [(f'p{i}', 'fireworks', 'confirmed', [f'p{i}a', f'p{i}b', f'p{i}c']) for i in range(n)]


def _scenario(
    positives: int = 25, hits: int = 24, others: int = 10, false_hits: int = 1
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    rows = _positives(positives)
    rows += [(f'o{i}', 'dinner', 'confirmed', [f'o{i}a']) for i in range(others)]
    rows += [('rej', 'fireworks', 'rejected', ['rej-a'])]
    manifest = _manifest(rows)
    names = {f'p{i}': ['fireworks'] for i in range(hits)}
    names |= {f'o{i}': ['fireworks'] for i in range(false_hits)}
    names |= {'o5': ['dinner']}
    return manifest, names


def test_precision_and_recall_are_counted_per_event_and_a_rejected_group_that_matched_is_a_false_match() -> (
    None
):
    manifest, names = _scenario()
    without = {
        r['bar']: r
        for r in em.row_event_meanings(FakeApi(_events(manifest, names)), BARS, manifest)
    }
    assert (without[em.PRECISION]['k'], without[em.PRECISION]['n']) == (
        24,
        25,
    )  # one other-kind event
    names['rej'] = ['fireworks']
    api = FakeApi(_events(manifest, names))
    rows = {r['bar']: r for r in em.row_event_meanings(api, BARS, manifest)}
    precision, recall = rows[em.PRECISION], rows[em.RECALL]
    assert (precision['k'], precision['n']) == (
        24,
        26,
    )  # the rejected fireworks group is a false match
    assert (recall['k'], recall['n']) == (24, 25)
    assert precision['verdict'] == recall['verdict'] == 'pass'
    assert precision['encoder'] == 'pe_core_l14_336@1'
    assert 'tune half' in precision['note']


def test_the_precision_point_is_held_when_the_matched_events_are_true() -> None:
    manifest, names = _scenario(false_hits=0)
    rows = {
        r['bar']: r
        for r in em.row_event_meanings(FakeApi(_events(manifest, names)), BARS, manifest)
    }
    assert rows[em.PRECISION]['verdict'] == 'pass'
    assert rows[em.PRECISION]['rate'] == 1.0


def test_fewer_than_twenty_positive_events_is_too_few() -> None:
    manifest, names = _scenario(positives=15, hits=15, false_hits=0)
    rows = {
        r['bar']: r
        for r in em.row_event_meanings(FakeApi(_events(manifest, names)), BARS, manifest)
    }
    assert rows[em.PRECISION]['verdict'] == rows[em.RECALL]['verdict'] == 'too_few'


def test_an_event_memory_naming_the_meaning_passes_and_none_fails() -> None:
    manifest, names = _scenario()
    ok = em.row_event_meanings(
        FakeApi(_events(manifest, names), memories={'m1': ['fireworks', 'x'], 'm2': ['dinner']}),
        BARS,
        manifest,
    )
    line = next(r for r in ok if r['bar'] == 'event_memories_fireworks')
    assert (line['verdict'], line['event_memories'], line['naming_the_meaning']) == ('pass', 2, 1)
    none = em.row_event_meanings(
        FakeApi(_events(manifest, names), memories={'m2': ['dinner']}), BARS, manifest
    )
    assert next(r for r in none if r['bar'] == 'event_memories_fireworks')['verdict'] == 'fail'


def test_the_listing_shift_counts_photos_of_other_kinds_listed_under_the_meaning() -> None:
    manifest, names = _scenario()
    listed = {
        'fireworks': ['o0a', 'o1a', 'p0a']
    }  # two of the ten dinner photos; a positive is not counted
    rows = em.row_event_meanings(FakeApi(_events(manifest, names), listed=listed), BARS, manifest)
    shift = next(r for r in rows if r['bar'] == 'event_meaning_listing_shift_fireworks')
    assert (shift['verdict'], shift['k'], shift['n']) == ('ledger', 2, 10)


def test_the_floor_kept_kinds_are_ledger_lines_with_no_bar() -> None:
    manifest, names = _scenario()
    rows = em.row_event_meanings(FakeApi(_events(manifest, names)), BARS, manifest)
    ledger = {r['meaning']: r for r in rows if r['bar'].startswith('event_meaning_floor_')}
    assert set(ledger) == set(em.MEASURED_KINDS) - set(em.ADOPTED)
    assert len(ledger) == 7
    dinner = ledger['dinner']
    assert dinner['verdict'] == 'ledger'
    assert dinner['positive_events'] == 10
    assert dinner['recall'] == pytest.approx(1 / 10)  # only o5 carries dinner


def test_a_bar_that_is_not_registered_raises_before_anything_is_scored() -> None:
    manifest, names = _scenario()
    with pytest.raises(UnregisteredBarError):
        em.row_event_meanings(FakeApi(_events(manifest, names)), {}, manifest)


def test_the_bars_are_registered_with_the_row_and_the_row_is_not_a_stub() -> None:
    assert {b.name for b in lu.ROW_BARS['event_meanings']} == {em.PRECISION, em.RECALL}
    assert all(b.min_photos == 20 and b.point == 0.90 for b in lu.ROW_BARS['event_meanings'])
    assert 'event_meanings' not in lu.STUB_ROWS
    assert 'event_meanings' in lu.ROW_FUNCS


def test_fewer_than_ninety_percent_of_groups_as_one_event_exits_3(
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest, names = _scenario()  # 36 groups: five without an event leave 31, under 90 percent
    events = _events(manifest, names)
    for g in manifest[:5]:
        del events[g['day']]
    with pytest.raises(SystemExit) as exc:
        em.row_event_meanings(FakeApi(events), BARS, manifest)
    assert exc.value.code == EXIT_TOO_FEW
    assert "'missing': 5" in capsys.readouterr().err


def test_split_and_missing_groups_are_counted_apart(capsys: pytest.CaptureFixture[str]) -> None:
    manifest, names = _scenario()
    events = _events(manifest, names)
    for g in manifest[:3]:
        events[g['day']] = (1, [])  # holds one of three photos: a split event
    for g in manifest[3:5]:
        del events[g['day']]
    with pytest.raises(SystemExit):
        em.row_event_meanings(FakeApi(events), BARS, manifest)
    assert "'split': 3, 'missing': 2" in capsys.readouterr().err


# ------------------------------------------------------------------ EK10's script


def test_without_the_manifest_the_row_is_not_measured(tmp_path: Path) -> None:
    ctx = lu.Ctx(FakeApi(), 'p', tmp_path, fake_as(data.Sets, None), {})
    (row,) = lu.row_event_meanings(ctx, BARS)
    assert (row['bar'], row['verdict']) == (em.RECALL, 'not_measured')


def _args(tmp_path: Path, rows: list[str]) -> argparse.Namespace:
    parsed = lu.build_parser().parse_args(
        ['--work', str(tmp_path), '--project', 'a', *[x for r in rows for x in ('--row', r)]]
    )
    parsed.api = 'http://unused'
    return parsed


def test_a_run_of_only_the_event_row_reads_no_understanding_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert not (tmp_path / 'understand_manifest.json').exists()
    api = FakeApi()
    code = lu.run_rows(_args(tmp_path, ['event_meanings']), api)
    assert code == lu.EXIT_PRECONDITION  # not measured: no event manifest
    assert 'event_meaning_recall: not measured' in capsys.readouterr().out


def test_row_all_does_not_choose_the_event_row(tmp_path: Path) -> None:
    assert 'event_meanings' in lu.OWN_PROJECT_ROWS
    assert 'event_meanings' not in lu.rows_chosen(['all'])
    assert lu.rows_chosen(['event_meanings']) == ['event_meanings']


def test_the_build_option_takes_its_own_roots() -> None:
    args = lu.build_parser().parse_args(
        [
            '--build-event-groups', '--events-root', '/e', '--events-groups', '/g.json',
            '--events-truth', '/t.json', '--ingest-root', '/i',
        ]
    )  # fmt: skip
    assert args.build_event_groups is True
    assert (str(args.events_root), str(args.events_groups), str(args.events_truth)) == (
        '/e', '/g.json', '/t.json',
    )  # fmt: skip


# ------------------------------------------------------------------ no adopted event cut


class NoCall:
    def get(self, path: str, **params: Any) -> Any:
        raise AssertionError(f'the row asked for {path} though there is no cut to replay')

    post = get


def test_with_no_adopted_cut_the_row_says_so_and_reads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(em, 'ADOPTED', ())
    manifest, _names = _scenario()
    rows = em.row_event_meanings(cast('Api', NoCall()), BARS, manifest)
    (row,) = rows
    assert row['verdict'] == 'ledger'
    assert row['reason'] == 'not applicable: no adopted event cut'
    assert row['bar'] == 'event_meanings'
    assert exit_code(rows) == 0


def test_with_no_adopted_cut_a_run_of_the_event_row_needs_no_manifest_and_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(em, 'ADOPTED', ())
    code = lu.run_rows(_args(tmp_path, ['event_meanings']), NoCall())
    assert code == 0
    assert 'not applicable: no adopted event cut' in capsys.readouterr().out
