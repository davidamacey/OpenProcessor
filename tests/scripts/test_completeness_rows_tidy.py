"""Chapter 9 kit rows colour and cleanup (lane EK9), against hand-built libraries with counted answers."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import (
    _eval_rows_tidy as tidy,
    _eval_run_ch9 as run_mod,
    _eval_sets_ch9 as sets,
    _eval_wire_ch9 as wire,
    library_eval_completeness as kit,
)
from tests.scripts._completeness_fakes import FakeApi


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench._eval_api import Bar


def relaxed(row: str) -> dict[str, Bar]:
    return {b.name: replace(b, min_photos=1) for b in kit.ROW_BARS[row]}


def make_run(api: Any, tmp_path: Path, **kw: Any) -> run_mod.Run:
    return run_mod.Run(
        api=api, project='p', work=sets.WorkTree(tmp_path / 'work'), root='/data', timeout=5, **kw
    )


# ------------------------------------------------------------------ colour

NAMES = [f'c{i}' for i in range(11)]


def colour_world(count: int = 11) -> FakeApi:
    api = FakeApi()
    api.on(
        'GET',
        wire.COLOURS,
        lambda _p: {'colours': [{'name': n, 'label': n, 'swatch': '#000'} for n in NAMES[:count]]},
    )
    api.on(
        'GET', wire.BUCKETS, lambda p: {'buckets': [{'key': p['colour'][0]}], 'undated_count': 0}
    )
    api.on(
        'GET',
        wire.TIMELINE_PHOTOS,
        lambda p: {
            'photos': [{'image_id': f'{p["colour"][0]}-{i}'} for i in range(60)],
            'next_cursor': None,
        },
    )
    return api


def test_colour_row_writes_the_sheet_and_waits_for_the_judge(tmp_path: Path) -> None:
    out = tidy.row_colour(make_run(colour_world(), tmp_path), relaxed('colour'))
    assert [r['verdict'] for r in out] == ['not_measured']
    sheet = json.loads((tmp_path / 'work' / 'colour' / 'sheet_p.json').read_text())
    assert sorted(sheet) == sorted(NAMES)
    assert all(len(ids) == 50 for ids in sheet.values())  # the first 50 of each filter, never 60


def verdicts(good: dict[str, int]) -> dict[str, dict[str, bool]]:
    return {n: {f'{n}-{i}': i < good.get(n, 50) for i in range(50)} for n in NAMES}


def test_colour_row_counts_the_colours_that_reach_the_share(tmp_path: Path) -> None:
    # c9 judged 39 of 50 (0.78) and c10 20 of 50: both below 0.80; the other nine are 50 of 50
    run = make_run(colour_world(), tmp_path, judge_verdicts=verdicts({'c9': 39, 'c10': 20}))
    by = {(r.get('colour'), r['bar']): r for r in tidy.row_colour(run, relaxed('colour'))}
    assert by[('c9', 'colour_prominent_in_first_50')]['k'] == 39
    assert by[('c9', 'colour_prominent_in_first_50')]['verdict'] == 'fail'
    passing = by[(None, 'colours_passing')]
    assert (passing['k'], passing['n']) == (9, 11)
    assert passing['verdict'] == 'pass'  # 9 of 11 is the bar


def test_colour_row_refuses_a_library_that_does_not_serve_eleven_colours(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        tidy.row_colour(make_run(colour_world(count=10), tmp_path), relaxed('colour'))


def test_colour_row_refuses_verdicts_that_leave_a_photo_unjudged(tmp_path: Path) -> None:
    partial = verdicts({})
    del partial['c0']['c0-7']
    with pytest.raises(SystemExit):
        tidy.row_colour(
            make_run(colour_world(), tmp_path, judge_verdicts=partial), relaxed('colour')
        )


# ------------------------------------------------------------------ cleanup: counts and bytes

SIZES = {'a': 100, 'b': 200, 'c': 400}


def listing_world(blurry_count: int = 2, parts_ok: bool = True) -> FakeApi:
    api = FakeApi()
    category = {
        'kind': 'blurry', 'count': blurry_count, 'count_capped': False, 'count_unknown': False,
        'bytes': 300, 'bytes_freed': 200 if parts_ok else 250, 'bytes_moved': 100,
        'filter': {'quality': 'low', 'text': None},
    }  # fmt: skip
    dupes = {
        'kind': 'duplicate_files', 'count': 1, 'count_capped': False, 'count_unknown': False,
        'bytes': 400, 'bytes_freed': 400, 'bytes_moved': 0, 'filter': None,
    }  # fmt: skip
    api.on('GET', wire.CLEANUP, lambda _p: {'categories': [category, dupes]})
    api.on('GET', wire.BUCKETS, lambda p: {'buckets': [{'key': '2020'}], 'undated_count': 0})
    api.on(
        'GET',
        wire.TIMELINE_PHOTOS,
        lambda p: {'photos': [{'image_id': 'a'}, {'image_id': 'b'}], 'next_cursor': None},
    )
    api.on('GET', wire.PHOTO, lambda _p, key: {'file_size_bytes': SIZES[key]})
    api.on(
        'GET',
        wire.CLEANUP_DUPLICATES,
        lambda _p: {
            'files': [{'image_id': 'c', 'size_bytes': 400}],
            'next_cursor': None,
            'total': 1,
        },
    )
    return api


def test_cleanup_listing_matches_when_counts_and_bytes_are_the_lists(tmp_path: Path) -> None:
    out = tidy.cleanup_listing(make_run(listing_world(), tmp_path), relaxed('cleanup'))
    by = {r['bar']: r for r in out}
    # blurry: list a,b = 2 photos, 300 bytes; duplicates: 1 file, 400 bytes
    assert (by['cleanup_count_differences']['k'], by['cleanup_count_differences']['n']) == (0, 2)
    assert (by['cleanup_bytes_differences']['k'], by['cleanup_bytes_differences']['n']) == (0, 2)


def test_cleanup_listing_sees_a_count_that_is_not_its_list(tmp_path: Path) -> None:
    out = tidy.cleanup_listing(
        make_run(listing_world(blurry_count=3), tmp_path), relaxed('cleanup')
    )
    assert {r['bar']: r for r in out}['cleanup_count_differences']['k'] == 1


def test_cleanup_listing_sees_freed_and_moved_that_exceed_the_bytes(tmp_path: Path) -> None:
    out = tidy.cleanup_listing(
        make_run(listing_world(parts_ok=False), tmp_path), relaxed('cleanup')
    )
    assert {r['bar']: r for r in out}['cleanup_bytes_differences']['k'] == 1  # 250 + 100 > 300


# ------------------------------------------------------------------ cleanup: the merge


class Library:
    """Two near-copy stacks S0 {k0, x0, y0} and S1 {k1, x1, y1} (keeper first) and one edited_copy stack E."""

    def __init__(
        self,
        *,
        drop_location_rule: bool = False,
        skip_albums: bool = False,
        undo_as_job: bool = False,
        undo_loses: str | None = None,
    ) -> None:
        self.photos: dict[str, dict[str, Any]] = {
            i: {'albums': [], 'favourite': False, 'caption': None, 'loc': None, 'trashed': False}
            for i in ('k0', 'x0', 'y0', 'k1', 'x1', 'y1', 'e0', 'e1')
        }
        self.stacks = {
            'S0': ('near_copy', ['k0', 'x0', 'y0']),
            'S1': ('near_copy', ['k1', 'x1', 'y1']),
            'E': ('edited_copy', ['e0', 'e1']),
        }
        self.albums: dict[str, str] = {}
        self.undo_state: dict[str, Any] = {}
        self.drop_location_rule = drop_location_rule
        self.skip_albums = skip_albums
        self.undo_as_job = undo_as_job
        self.undo_loses = (
            undo_loses  # a stack whose keeper's caption the undo leaves as the merge wrote it
        )
        self.pending: dict[str, Any] | None = None

    def api(self) -> FakeApi:
        api = FakeApi()
        api.on(
            'GET',
            wire.STACKS,
            lambda _p: {
                'stacks': [{'group_id': g, 'reason': r} for g, (r, _m) in self.stacks.items()],
                'next_cursor': None,
            },
        )
        api.on(
            'GET',
            wire.STACK,
            lambda _p, key: {
                'members': [{'image_id': m} for m in self.stacks[key][1]],
                'top_image_id': self.stacks[key][1][0],
            },
        )
        api.on('POST', wire.ALBUMS, self.create_album)
        api.on('POST', wire.ALBUM_PHOTOS, self.add_to_album)
        api.on('POST', wire.ANNOTATIONS, self.annotate)
        api.on('POST', wire.MEDIA_TEXT, self.set_text)
        api.on('POST', wire.MEDIA_LOCATION, self.set_location)
        api.on('GET', wire.PHOTO, lambda _p, key: self.detail(key))
        api.on('POST', wire.CLEANUP_MERGE, self.merge)
        api.on('POST', wire.UNDO, self.undo)
        api.on('GET', '/jobs/{job}', self.job)
        api.on('GET', wire.CLEANUP, lambda _p: {'categories': []})
        return api

    def job(self, _p: Any, job: str) -> dict[str, Any]:
        if self.pending is not None:  # the undo job finishes on its first poll
            self.photos, self.pending = self.pending, None
        return {'status': 'completed'}

    def create_album(self, body: dict[str, Any]) -> dict[str, Any]:
        self.albums[f'A{len(self.albums)}'] = body['title']
        return {'album_id': f'A{len(self.albums) - 1}'}

    def add_to_album(self, body: dict[str, Any], key: str) -> dict[str, Any]:
        for i in body['selection']['image_ids']:
            self.photos[i]['albums'].append(key)
        return {}

    def annotate(self, body: dict[str, Any]) -> dict[str, Any]:
        for i in body['selection']['image_ids']:
            self.photos[i]['favourite'] = body['set']['favourite']
        return {}

    def set_text(self, body: dict[str, Any]) -> dict[str, Any]:
        for i in body['selection']['media_ids']:
            self.photos[i]['caption'] = body['caption']
        return {}

    def set_location(self, body: dict[str, Any]) -> dict[str, Any]:
        for i in body['selection']['media_ids']:
            self.photos[i]['loc'] = (body['lat'], body['lon'])
        return {}

    def detail(self, i: str) -> dict[str, Any]:
        p = self.photos[i]
        loc = {'latitude': p['loc'][0], 'longitude': p['loc'][1]} if p['loc'] else None
        return {
            'albums': [{'album_id': a, 'title': self.albums[a]} for a in p['albums']],
            'annotations': {
                'favourite': p['favourite'],
                'trashed_at': 'x' if p['trashed'] else None,
            },
            'caption': p['caption'],
            'capture': {'location': loc},
        }

    def merge(self, body: dict[str, Any]) -> dict[str, Any]:
        ids = body['stack_ids']
        if body['dry_run']:
            n = sum(len(self.stacks[g][1]) - 1 for g in ids if self.stacks[g][0] == 'near_copy')
            return {'dry_run': True, 'n_photos': n, 'op_id': None, 'job_id': None}
        self.undo_state = {i: dict(p, albums=list(p['albums'])) for i, p in self.photos.items()}
        for g in ids:
            keeper, *rest = self.stacks[g][1]
            k = self.photos[keeper]
            for i in rest:
                r = self.photos[i]
                if not self.skip_albums:
                    k['albums'] += [a for a in r['albums'] if a not in k['albums']]
                k['favourite'] = k['favourite'] or r['favourite']
                if r['caption']:
                    k['caption'] = ' | '.join(filter(None, [k['caption'], r['caption']]))
                r['trashed'] = True
            located = {self.photos[i]['loc'] for i in rest if self.photos[i]['loc']}
            if located and (len(located) == 1 or self.drop_location_rule):
                k['loc'] = sorted(located)[0]
        return {'dry_run': False, 'n_photos': 1, 'op_id': 'op-1', 'job_id': None}

    def undo(self, _body: dict[str, Any], key: str) -> dict[str, Any]:
        restored = self.undo_state
        if self.undo_loses:
            keeper = self.stacks[self.undo_loses][1][0]
            restored = {i: dict(p) for i, p in restored.items()}
            restored[keeper]['caption'] = 'left by the merge'
            restored[keeper]['favourite'] = True
        if self.undo_as_job:
            self.pending = restored
            return {'job_id': 'J1'}
        self.photos = restored
        return {}


def test_cleanup_merge_rows_score_the_union_the_undo_and_the_edited_stacks(tmp_path: Path) -> None:
    lib = Library()
    out = tidy.cleanup_merge(make_run(lib.api(), tmp_path), relaxed('cleanup'))
    by = {r['bar']: r for r in out}
    # two near_copy stacks scripted: S0 (even: both located members agree) and S1 (odd: they disagree 11 km)
    assert (by['cleanup_keeper_union_misses']['k'], by['cleanup_keeper_union_misses']['n']) == (
        0,
        2,
    )
    assert (by['cleanup_merge_undone_exactly']['k'], by['cleanup_merge_undone_exactly']['n']) == (
        2,
        2,
    )
    assert (
        by['cleanup_edited_copy_stacks_merged']['k'],
        by['cleanup_edited_copy_stacks_merged']['n'],
    ) == (0, 1)


def test_cleanup_merge_row_counts_a_stack_whose_keeper_lost_the_location_rule(
    tmp_path: Path,
) -> None:
    lib = Library(drop_location_rule=True)  # copies a location although the members disagree
    out = tidy.cleanup_merge(make_run(lib.api(), tmp_path), relaxed('cleanup'))
    assert {r['bar']: r for r in out}['cleanup_keeper_union_misses']['k'] == 1  # S1 only


def test_cleanup_merge_row_counts_a_stack_whose_albums_were_not_carried(tmp_path: Path) -> None:
    out = tidy.cleanup_merge(
        make_run(Library(skip_albums=True).api(), tmp_path), relaxed('cleanup')
    )
    assert {r['bar']: r for r in out}['cleanup_keeper_union_misses']['k'] == 2


def test_cleanup_merge_waits_for_the_undo_job_before_it_reads_the_photos(tmp_path: Path) -> None:
    # a large undo answers a job id (the product runs more than 200 photos as the job): a read before the job ends sees a half-undone library
    api = Library(undo_as_job=True).api()
    out = tidy.cleanup_merge(make_run(api, tmp_path), relaxed('cleanup'))
    assert {r['bar']: r for r in out}['cleanup_merge_undone_exactly']['k'] == 2
    assert '/jobs/J1' in api.paths('GET')


def test_cleanup_merge_writes_what_differs_for_a_group_the_undo_did_not_restore(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = Library(undo_loses='S1')
    out = tidy.cleanup_merge(make_run(lib.api(), tmp_path), relaxed('cleanup'))
    by = {r['bar']: r for r in out}
    assert (by['cleanup_merge_undone_exactly']['k'], by['cleanup_merge_undone_exactly']['n']) == (
        1,
        2,
    )
    diffs = json.loads((tmp_path / 'work' / 'cleanup' / 'undo_diffs_p.json').read_text())
    assert [d['group_id'] for d in diffs] == ['S1']
    keeper = next(m for m in diffs[0]['members'] if m['image_id'] == 'k1')
    assert keeper['differs'] == ['favourite', 'caption']
    assert keeper['fields']['caption'] == {
        'before': None,
        'after': 'left by the merge',
        'same': False,
    }
    assert keeper['fields']['albums']['same'] is True
    other = next(m for m in diffs[0]['members'] if m['image_id'] == 'x1')
    assert other['differs'] == []
    printed = capsys.readouterr().out
    assert 'cleanup_undo_not_exact [p]: group S1: caption, favourite' in printed


def test_cleanup_merge_writes_no_diff_file_when_every_group_is_restored(tmp_path: Path) -> None:
    tidy.cleanup_merge(make_run(Library().api(), tmp_path), relaxed('cleanup'))
    assert not (tmp_path / 'work' / 'cleanup').exists()


def test_cleanup_merge_prints_the_stack_counts_against_the_bar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tidy.cleanup_merge(make_run(Library().api(), tmp_path), relaxed('cleanup'))
    line = next(
        x for x in capsys.readouterr().out.splitlines() if x.startswith('cleanup_stack_counts')
    )
    assert (
        'near_copy stacks 2; with 2+ members 2 of the 200 the merge bar needs (SHORT by 198' in line
    )
    assert 'edited_copy stacks 1' in line


def test_cleanup_merge_takes_the_edited_stacks_from_the_edited_project(tmp_path: Path) -> None:
    lib = Library()
    other = Library()
    other.stacks = {
        'E1': ('edited_copy', ['e0', 'e1']),
        'E2': ('edited_copy', ['e0', 'e1']),
        'E3': ('edited_copy', ['e0', 'e1']),
    }
    run = make_run(lib.api(), tmp_path, edited_api=other.api(), edited_project='edits')
    by = {r['bar']: r for r in tidy.cleanup_merge(run, relaxed('cleanup'))}
    assert by['cleanup_edited_copy_stacks_merged']['n'] == 3
    assert (
        by['cleanup_merge_undone_exactly']['n'] == 2
    )  # the near-copy stacks stay the main project's


def test_cleanup_merge_undoes_a_stack_of_two_members(tmp_path: Path) -> None:
    lib = Library()
    lib.stacks['S2'] = ('near_copy', ['k0', 'x0'])
    lib.stacks.pop('S1')
    out = tidy.cleanup_merge(make_run(lib.api(), tmp_path), relaxed('cleanup'))
    by = {r['bar']: r for r in out}
    assert (by['cleanup_merge_undone_exactly']['k'], by['cleanup_merge_undone_exactly']['n']) == (
        2,
        2,
    )
    assert (
        by['cleanup_keeper_union_misses']['n'] == 1
    )  # only the three-member stack carries scripted claims


def test_the_edited_project_option_connects_a_second_library_for_the_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main_lib, edits = Library(), Library()
    edits.stacks = {'E1': ('edited_copy', ['e0', 'e1'])}
    libraries = {'a': main_lib.api(), 'b': edits.api()}
    argv = [
        '--work',
        str(tmp_path / 'w'),
        '--project',
        'a',
        '--edited-project',
        'b',
        '--row',
        'cleanup',
    ]
    kit.main(argv, api_for=libraries.__getitem__)
    assert libraries['b'].paths('POST') == [wire.CLEANUP_MERGE]  # the edited stack's dry run only
    assert 'edited_copy stacks 1 [b]' in capsys.readouterr().out


def test_the_colour_count_the_chapter_names_is_eleven() -> None:
    assert tidy.EXPECTED_COLOURS == 11
