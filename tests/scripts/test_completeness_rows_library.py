"""Chapter 9 kit rows over the library routes (lane EK9): folders, saved_search, edited, health, the bars.

Each fake library below is a hand-built world whose right answers are counted in the comments.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import (
    _eval_rows_library as rows,
    _eval_run_ch9 as run_mod,
    _eval_sets_ch9 as sets,
    _eval_wire_ch9 as wire,
    library_eval_completeness as kit,
)
from scripts.bench._eval_api import EXIT_PRECONDITION
from tests.scripts._completeness_fakes import FakeApi


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench._eval_api import Bar


def relaxed(row: str, **over: int) -> dict[str, Bar]:
    """The row's registered bars with a smaller minimum, so a hand-built world can be scored."""
    return {b.name: replace(b, min_photos=over.get('min', 1)) for b in kit.ROW_BARS[row]}


def make_run(api: Any, tmp_path: Path, **kw: Any) -> run_mod.Run:
    return run_mod.Run(
        api=api, project='p', work=sets.WorkTree(tmp_path / 'work'), root='/data', timeout=5, **kw
    )


# ------------------------------------------------------------------ registered bars


def test_every_row_has_a_registered_bar_and_an_unknown_row_raises() -> None:
    assert set(kit.ROW_BARS) == set(kit.ROWS)
    assert all(kit.ROW_BARS[r] for r in kit.ROWS)
    with pytest.raises(run_mod.UnregisteredBarError):
        kit.bars_for('not_a_row')
    with pytest.raises(run_mod.UnregisteredBarError):
        run_mod.score({}, 'folder_count_differences', 0, 10)


def test_the_gate_bars_are_the_numbers_of_the_chapter_file() -> None:
    by = {r: {b.name: b for b in bars} for r, bars in kit.ROW_BARS.items()}
    assert by['edited']['edited_pairs_stacked'].point == 0.95
    assert by['edited']['edited_burst_frames_stacked_as_edited_copy'].point == 0.02
    assert by['edited']['edited_burst_edits_with_their_own_frame'].point == 1.0
    assert by['colour']['colour_prominent_in_first_50'].point == 0.80
    assert by['regions']['region_names_read'].point == 0.99
    assert by['faces_drawn']['drawn_faces_with_vector'].point == 0.90
    assert by['text']['text_lines_found'].point == 0.90
    assert by['imports']['import_capture_times_match'].point == 0.99


# ------------------------------------------------------------------ folders

# 4 photos: a/1.jpg  a-b/2.jpg  a/x/3.jpg  a/x/4.jpg  -> a: 3 (itself and below), a/x: 2, a-b: 1;
# the folder a/e holds nothing and is not served (a folder is a prefix of a stored key)
FILES = {'a/1.jpg': 'a', 'a-b/2.jpg': 'a-b', 'a/x/3.jpg': 'a/x', 'a/x/4.jpg': 'a/x'}


BASE = 'source/data/folders/tree/'  # a folder source over /data/folders/tree: the tree's key prefix for it


class FoldersWorld(FakeApi):
    """The library as the product serves it: a folder source's photos appear in the tree only once the source
    has been registered and run; the top level always lists the node "Uploads" (600 uploaded photos)."""

    def __init__(self, tmp_path: Path, *, naive_prefix: bool, count_off: str | None) -> None:
        super().__init__()
        counts = sets.folder_counts(FILES, ['a/e'])
        tree = sets.WorkTree(tmp_path / 'work')
        tree.write(
            json.dumps(
                {
                    'files': [{'path': f'tree/{f}'} for f in FILES],
                    'truth': {'file_folders': FILES, 'counts': counts, 'folders': list(counts)},
                }
            ).encode(),
            'folders',
            sets.MANIFEST_NAME,
        )
        self.source: str | None = None
        self.ran = False
        self.scan_status = 'completed'
        self.naive_prefix, self.count_off = naive_prefix, count_off
        self.ids = {f: f'id-{i}' for i, f in enumerate(FILES)}
        self.on(
            'GET',
            '/ingest/sources',
            lambda _p: {
                'items': []
                if self.source is None
                else [{'source_id': 's1', 'folder': '/data/folders/tree', 'name': self.source}]
            },
        )
        self.on('POST', '/ingest/sources', self.make_source)
        self.on('POST', '/ingest/sources/{sid}/run', self.run_source)
        self.on(
            'GET',
            '/ingest/bulk/{rid}',
            lambda _p, rid: {'status': self.scan_status, 'progress': {}},
        )
        self.on('GET', wire.FOLDERS, self.children)
        self.on(
            'GET',
            wire.BUCKETS,
            lambda p: {
                'buckets': [{'key': '2021'}] if self.below(p['folder']) else [],
                'undated_count': 0,
            },
        )
        self.on(
            'GET',
            wire.TIMELINE_PHOTOS,
            lambda p: {
                'photos': [{'image_id': self.ids[f]} for f in self.below(p['folder'])],
                'next_cursor': None,
            },
        )
        by_id = {v: k for k, v in self.ids.items()}
        self.on('GET', wire.PHOTO, lambda _p, key: {'file_name': by_id[key].rsplit('/', 1)[-1]})

    def make_source(self, body: dict[str, Any]) -> dict[str, Any]:
        assert body['folder'] == '/data/folders/tree'  # the API's path of the set, not the script's
        self.source = body['name']
        return {'source_id': 's1'}

    def run_source(self, _body: dict[str, Any], sid: str) -> dict[str, Any]:
        self.ran = True
        return {'run_id': 'r1'}

    def below(self, folder: str) -> list[str]:
        rel = folder.removeprefix(BASE)  # 'a/' (ends in '/'), or '' for the source itself
        if not self.ran or not folder.startswith(BASE):
            return []
        if self.naive_prefix:
            return [f for f in FILES if f.startswith(rel.removesuffix('/'))]
        return [f for f in FILES if f.startswith(rel)]

    def children(self, params: dict[str, Any], **_: str) -> dict[str, Any]:
        base = params.get('path', '')
        if base == '':
            roots = [{'name': 'Uploads', 'path': 'store/', 'count': 600, 'has_children': False}]
            if self.source is not None:
                roots.insert(
                    0,
                    {
                        'name': self.source,
                        'path': BASE,
                        'count': len(FILES) * self.ran,
                        'has_children': self.ran,
                    },
                )
            return self.page(roots)
        rel = base.removeprefix(BASE)
        names = (
            sorted(
                {
                    f[len(rel) :].split('/')[0]
                    for f in FILES
                    if f.startswith(rel) and '/' in f[len(rel) :]
                }
            )
            if self.ran
            else []
        )
        nodes = []
        for name in names:
            path = f'{base}{name}/'
            n = len(self.below(path)) + (1 if self.count_off == f'{rel}{name}' else 0)
            deeper = any(
                o.startswith(f'{rel}{name}/') and '/' in o[len(rel) + len(name) + 1 :]
                for o in FILES
            )
            nodes.append({'name': name, 'path': path, 'count': n, 'has_children': deeper})
        return self.page(nodes)

    @staticmethod
    def page(nodes: list[dict[str, Any]]) -> dict[str, Any]:
        full = [{'count_capped': False, 'count_unknown': False, **n} for n in nodes]
        return {'folders': full, 'next_cursor': None, 'total': len(full)}


def folders_world(
    tmp_path: Path, *, naive_prefix: bool = False, count_off: str | None = None
) -> FoldersWorld:
    return FoldersWorld(tmp_path, naive_prefix=naive_prefix, count_off=count_off)


def test_folders_row_passes_on_a_right_tree(tmp_path: Path) -> None:
    rows_out = rows.row_folders(make_run(folders_world(tmp_path), tmp_path), relaxed('folders'))
    by = {r['bar']: r for r in rows_out}
    # served nodes: a, a-b, a/x -> 3 compared, none different
    assert (by['folder_count_differences']['k'], by['folder_count_differences']['n']) == (0, 3)
    assert by['folder_count_differences']['verdict'] == 'pass'
    assert (by['folder_list_differences']['k'], by['folder_list_differences']['n']) == (0, 3)


def test_folders_row_makes_the_folder_source_from_the_apis_path_and_runs_it_once(
    tmp_path: Path,
) -> None:
    world = folders_world(tmp_path)
    rows.row_folders(make_run(world, tmp_path), relaxed('folders'))
    assert world.source == rows.FOLDERS_SOURCE
    assert world.ran
    assert world.paths('POST').count('/ingest/sources/s1/run') == 1


def test_folders_row_stops_when_the_scan_did_not_store_the_set(tmp_path: Path) -> None:
    world = folders_world(tmp_path)
    world.scan_status = 'failed'
    with pytest.raises(SystemExit) as stopped:
        rows.row_folders(make_run(world, tmp_path), relaxed('folders'))
    assert stopped.value.code == EXIT_PRECONDITION


def test_folders_row_sees_one_count_that_is_off(tmp_path: Path) -> None:
    out = rows.row_folders(
        make_run(folders_world(tmp_path, count_off='a/x'), tmp_path), relaxed('folders')
    )
    by = {r['bar']: r for r in out}
    assert by['folder_count_differences']['k'] == 1  # a/x served 3, truth 2
    assert by['folder_count_differences']['verdict'] == 'fail'


def test_folders_row_catches_a_sibling_name_taken_for_a_child(tmp_path: Path) -> None:
    # a prefix match without the "/" lists a-b under "a": a has 3 below it by truth, 4 listed
    out = rows.row_folders(
        make_run(folders_world(tmp_path, naive_prefix=True), tmp_path), relaxed('folders')
    )
    by = {r['bar']: r for r in out}
    assert by['folder_list_differences']['k'] >= 1


def test_folders_row_with_too_few_folders_is_too_few(tmp_path: Path) -> None:
    out = rows.row_folders(make_run(folders_world(tmp_path), tmp_path), kit.bars_by_name('folders'))
    assert {r['verdict'] for r in out} == {'too_few'}


# ------------------------------------------------------------------ saved_search


def saved_world(same: bool) -> FakeApi:
    """A saved search is served by the search route with ``smart_album=<id>``; the album's photos route needs a
    timeline ``bucket`` and answers 400 for a saved search, so a row that opens it there raises."""
    api = FakeApi()

    def search(p: dict[str, Any]) -> dict[str, Any]:
        key = p.get('smart_album') or p['q']
        ids = [f'{key}{i}' for i in range(60)]
        if not same and p.get('smart_album') == 'cat':
            ids[3], ids[4] = ids[4], ids[3]  # the order moved: not the same first 50
        return {'photos': [{'image_id': i} for i in ids], 'next_cursor': None}

    api.on('GET', wire.SEARCH, search)
    api.on('POST', wire.SEARCH_SAVE, lambda b: {'smart_album_id': b['q']})
    return api


def test_saved_search_row_counts_the_queries_that_reopen_the_same_first_50(tmp_path: Path) -> None:
    run = make_run(saved_world(same=False), tmp_path)
    out = rows.row_saved_search(run, relaxed('saved_search'), queries=('dog', 'cat', 'sea'))
    row = out[0]
    assert (row['k'], row['n']) == (2, 3)  # dog and sea the same, cat reordered
    assert row['project'] == 'p'
    ok = rows.row_saved_search(
        make_run(saved_world(same=True), tmp_path), relaxed('saved_search'), queries=('dog', 'cat')
    )[0]
    assert (ok['k'], ok['n']) == (2, 2)


# ------------------------------------------------------------------ edited copies

# pairs (o1,e1) (o2,e2) (o3,e3); bursts f0..f3 and g0..g3; edits be1 of f1 (neighbour f2), be2 of g2 (neighbour g3)
PAIRS = [{'original': f'o{i}', 'edit': f'e{i}'} for i in (1, 2, 3)]
BURSTS = [
    {'frames': [{'file': f'f{i}'} for i in range(4)]},
    {'frames': [{'file': f'g{i}'} for i in range(4)]},
]
BURST_EDITS = [
    {'edit': 'be1', 'frame': 'f1', 'neighbour': 'f2'},
    {'edit': 'be2', 'frame': 'g2', 'neighbour': 'g3'},
]


def named(name: str) -> str:
    """A manifest names a photo by its file name; the library's ids are keyed by the stem."""
    return f'{name}.jpg'


def edited_truth() -> dict[str, Any]:
    return {
        'pairs': [{k: named(v) for k, v in p.items()} for p in PAIRS],
        'bursts': [{'frames': [{'file': named(f['file'])} for f in b['frames']]} for b in BURSTS],
        'burst_edits': [{k: named(v) for k, v in e.items()} for e in BURST_EDITS],
    }


def edited_world(tmp_path: Path, stacks: dict[str, tuple[str, list[str]]]) -> Any:
    files = [
        *(x for p in PAIRS for x in (p['original'], p['edit'])),
        *(f['file'] for b in BURSTS for f in b['frames']),
        *(e['edit'] for e in BURST_EDITS),
    ]
    sets.WorkTree(tmp_path / 'work').write(
        json.dumps(
            {
                'files': [{'path': f'photos/{f}.jpg'} for f in files],
                'truth': edited_truth(),
            }
        ).encode(),
        'edited',
        sets.MANIFEST_NAME,
    )
    api = FakeApi()
    api.on(
        'POST',
        '/ingest/image',
        lambda b: {'status': 'success', 'image_id': 'I-' + b['path'].split('/')[-1][:-4]},
    )
    built: list[bool] = []
    api.built = built  # type: ignore[attr-defined]  # the near-copy run has ended once this is set

    def start_run(body: dict[str, Any]) -> dict[str, Any]:
        assert body == wire.NEAR_DUP_BODY
        return {'job_id': 'nd-1', 'kind': 'near_dup_score'}

    def job(_p: dict[str, Any], key: str) -> dict[str, Any]:
        assert key == 'nd-1'
        built.append(True)
        return {'status': 'completed'}

    def listed(_p: dict[str, Any]) -> dict[str, Any]:
        assert built, 'stacks were read before the near-copy run ended'
        return {
            'stacks': [{'group_id': g, 'reason': r} for g, (r, _m) in stacks.items()],
            'next_cursor': None,
        }

    api.on('POST', '/near_duplicates/runs', start_run)
    api.on('GET', '/jobs/{key}', job)
    api.on('GET', wire.STACKS, listed)
    api.on(
        'GET',
        wire.STACK,
        lambda _p, key: {'members': [{'image_id': f'I-{m}'} for m in stacks[key][1]]},
    )
    return api


def test_edited_row_scores_pairs_burst_frames_and_edits_of_burst_frames(tmp_path: Path) -> None:
    stacks = {
        'S1': ('edited_copy', ['o1', 'e1']),
        'S2': ('edited_copy', ['o2', 'e2']),
        # be1 sits with f0 and f1: frame f0 is another non-edit member -> be1 wrong, f0 a wrong burst frame
        'S3': ('edited_copy', ['f0', 'f1', 'be1']),
        'S4': ('edited_copy', ['g2', 'be2']),  # right
        'S5': ('near_copy', ['g0', 'g1']),  # a plain burst stack: allowed
    }
    out = rows.row_edited(make_run(edited_world(tmp_path, stacks), tmp_path), relaxed('edited'))
    by = {r['bar']: r for r in out}
    assert (by['edited_pairs_stacked']['k'], by['edited_pairs_stacked']['n']) == (2, 3)
    wrong = by['edited_burst_frames_stacked_as_edited_copy']
    assert (wrong['k'], wrong['n']) == (1, 8)  # f0 only; f1 sits with its own edit
    own = by['edited_burst_edits_with_their_own_frame']
    assert (own['k'], own['n']) == (1, 2)


def test_edited_row_never_counts_the_neighbour_as_the_frame(tmp_path: Path) -> None:
    stacks = {'S1': ('near_copy', ['f2', 'be1']), 'S2': ('edited_copy', ['g2', 'be2'])}
    out = rows.row_edited(make_run(edited_world(tmp_path, stacks), tmp_path), relaxed('edited'))
    own = {r['bar']: r for r in out}['edited_burst_edits_with_their_own_frame']
    assert (own['k'], own['n']) == (1, 2)  # be1 stacked with f2, the neighbour: wrong


# 4 edit pairs and 3 unrelated pairs: with unrelated at most 0.93, the lowest t with none above is 0.93
def test_the_cut_is_the_lowest_value_with_no_unrelated_pair_above() -> None:
    good = {
        'edit_pair': [0.99, 0.98, 0.97, 0.96],
        'edit_vs_own_frame': [0.97, 0.96],
        'unrelated': [0.80, 0.85, 0.93],
    }
    assert rows.suggest_cut(good) == 0.93
    short = {
        'edit_pair': [0.99, 0.97, 0.96, 0.90],
        'edit_vs_own_frame': [0.97],
        'unrelated': [0.80, 0.85, 0.93],
    }
    assert rows.suggest_cut(short) is None  # 3 of 4 pairs above 0.93 is 0.75 < 0.95


# ------------------------------------------------------------------ health


def health_world(tmp_path: Path) -> tuple[Any, run_mod.Run, dict[str, Any], dict[str, Any]]:
    """A library of the health set (5 tiny photos) whose report is derived from the folder on disk."""
    folder = tmp_path / 'work' / 'health'
    photos = folder / 'photos'
    faults = folder / 'faults'
    photos.mkdir(parents=True)
    faults.mkdir()
    for i in range(5):
        (photos / f'h{i}.jpg').write_bytes(bytes([i]) * 4096)
    (faults / sets.UNKNOWN_FAULT).write_bytes(b'unknown-bytes' * 300)
    (faults / sets.DECOY_FILE).write_bytes((photos / 'h4.jpg').read_bytes())
    (faults / sets.EDITED_FILE).write_bytes(b'edited-picture' * 300)
    plan = {
        'unknown': {'file': sets.UNKNOWN_FAULT, 'kind': 'unknown_file'},
        'removed': {'file': 'h1.jpg', 'kind': 'missing_original'},
        'flipped': {'file': 'h2.jpg', 'kind': 'checksum_mismatch', 'offset': 100},
        'decoy': {'file': sets.DECOY_FILE, 'of': 'h4.jpg', 'kind': None},
        'edited': {'file': 'h3.jpg', 'replacement': sets.EDITED_FILE, 'kind': None},
    }
    (folder / sets.MANIFEST_NAME).write_text(
        json.dumps(
            {
                'files': [{'path': f'photos/{p.name}'} for p in photos.iterdir()],
                'truth': {'plan': plan},
            }
        )
    )
    stored = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in photos.iterdir()}
    findings: dict[tuple[str, str], dict[str, Any]] = {}

    def scan(_b: dict[str, Any]) -> dict[str, Any]:
        seen = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in photos.iterdir()}
        now = set()
        for name, digest in seen.items():
            if name not in stored and digest not in stored.values():
                now.add(('unknown_file', name))
            elif name in stored and digest != stored[name]:
                now.add(('checksum_mismatch', name))
        now |= {('missing_original', n) for n in stored if n not in seen}
        for key in now:
            findings.setdefault(
                key, {'kind': key[0], 'path': key[1], 'image_id': None, 'state': 'open'}
            )
            findings[key]['state'] = 'open'
        for key, f in findings.items():
            if key not in now:
                f['state'] = 'resolved'
        return {'id': 'job-1'}

    api = FakeApi()
    state: dict[str, Any] = {
        'share': 0.05,
        'revision': 1,
        'sources': [],
        'scanned': 0,
        'refreshes': True,
        'second_photos': 0,
    }

    def ingest_one(b: dict[str, Any]) -> dict[str, Any]:
        assert state['sources'], 'the folder source must be registered before the ingest'
        name = b['path'].split('/')[-1]
        answer = {'status': 'success', 'image_id': 'I-' + name}
        digest = (
            hashlib.sha256((photos / name).read_bytes()).hexdigest() if name in stored else None
        )
        if digest is not None and digest != stored[name]:
            if state['refreshes']:
                stored[name] = digest  # the product keeps the photo and takes the new content
                answer['refreshed'] = True
            else:
                state['second_photos'] += 1  # the old behaviour: a second photo at the same path
        return answer

    def patch(b: dict[str, Any]) -> dict[str, Any]:
        assert b['expected_revision'] == state['revision']
        state['share'] = b['health_check_share']
        state['revision'] += 1
        return {}

    def add_source(b: dict[str, Any]) -> dict[str, Any]:
        state['sources'].append({'source_id': 's1', 'folder': b['folder'], 'name': b['name']})
        return state['sources'][0]

    def run_scan(_b: dict[str, Any], sid: str) -> dict[str, Any]:
        state['scanned'] += 1  # the folder's ingest: it records files, it makes no health finding
        return {'run_id': 'r1'}

    def health_job(_b: dict[str, Any]) -> dict[str, Any]:
        assert state['share'] == 1.0, 'the nightly share of 0.05 would leave photos unchecked'
        scan({})  # the job reads the folder first: unknown and missing files are its findings
        return {'id': 'job-1'}

    api.on('POST', '/ingest/image', ingest_one)
    api.on('GET', '/library', lambda _p: {'photos_total': len(stored) + state['second_photos']})
    api.on('GET', '/library/settings', lambda _p: {'revision': state['revision']})
    api.on('PATCH', '/library/settings', patch)
    api.on('GET', '/ingest/sources', lambda _p: {'items': state['sources']})
    api.on('POST', '/ingest/sources', add_source)
    api.on('POST', '/ingest/sources/{sid}/run', run_scan)
    api.on('GET', '/ingest/bulk/{rid}', lambda _p, rid: {'status': 'completed', 'progress': {}})
    api.on('POST', wire.HEALTH_RUN, health_job)
    api.on('GET', '/jobs/{key}', lambda _p, key: {'status': 'completed'})
    api.on(
        'GET',
        wire.HEALTH,
        # the route serves the open findings only, and every one with closed=true
        lambda p: {
            'findings': [
                {
                    **f,
                    'finding_id': f'{k[0]}:{k[1]}',
                    'closed_at': None if f['state'] == 'open' else '2026-12-01T00:00:00Z',
                }
                for k, f in findings.items()
                if f['state'] == 'open' or p.get('closed') in (True, 'true', 'True')
            ],
            'next_cursor': None,
        },
    )
    return api, make_run(api, tmp_path), plan, state


def test_the_health_row_reports_each_planted_fault_once_and_not_the_repeat(tmp_path: Path) -> None:
    _api, run, _plan, _state = health_world(tmp_path)
    out = rows.row_health(run, relaxed('health'))
    by = {r['bar']: r for r in out}
    assert (by['health_faults_reported_once']['k'], by['health_faults_reported_once']['n']) == (
        3,
        3,
    )
    assert (by['health_repeat_reported']['k'], by['health_repeat_reported']['n']) == (0, 1)
    assert by['health_second_run_new_findings']['k'] == 0
    assert (by['health_faults_resolved']['k'], by['health_faults_resolved']['n']) == (3, 3)


def test_the_health_row_scores_a_photo_edited_in_place_as_the_same_refreshed_photo(
    tmp_path: Path,
) -> None:
    _api, run, plan, _state = health_world(tmp_path)

    by = {r['bar']: r for r in rows.row_health(run, relaxed('health'))}

    assert (by['health_edit_refreshed']['k'], by['health_edit_refreshed']['n']) == (1, 1)
    assert by['health_edit_second_photo']['k'] == 0
    assert by['health_edit_finding']['k'] == 0
    assert plan['edited']['file'] == 'h3.jpg'


def test_the_health_row_fails_when_the_edit_makes_a_second_photo_and_a_finding(
    tmp_path: Path,
) -> None:
    """The product before this change: new bytes at the same path are a second photo, and the old photo's file no
    longer matches its stored hash."""
    _api, run, _plan, state = health_world(tmp_path)
    state['refreshes'] = False

    by = {r['bar']: r for r in rows.row_health(run, relaxed('health'))}

    assert by['health_edit_refreshed']['k'] == 0
    assert by['health_edit_refreshed']['verdict'] == 'fail'
    assert by['health_edit_second_photo']['k'] == 1
    assert by['health_edit_second_photo']['verdict'] == 'fail'
    assert by['health_edit_finding']['k'] == 1


def test_the_health_row_sets_the_share_and_watches_the_planted_folder(tmp_path: Path) -> None:
    api, run, _plan, _state = health_world(tmp_path)
    rows.row_health(run, relaxed('health'))
    patched = [c for c in api.calls if c[0] == 'PATCH']
    assert [c[2]['health_check_share'] for c in patched] == [1.0]
    assert (
        api.paths('POST').count('/ingest/sources') == 1
    )  # one source, over the set's photos folder
    assert (
        api.paths('POST').count('/ingest/sources/s1/run') == 1
    )  # once, with the repeat in the folder; the faults are found by the health runs, not ingested


def test_the_health_row_fails_when_the_repeat_is_reported_unknown(tmp_path: Path) -> None:
    api, run, _plan, _state = health_world(tmp_path)
    at = next(i for i, r in enumerate(api._routes) if r[1].pattern.endswith('health_report'))
    report = api._routes[at][2]
    api._routes[at] = (
        'GET',
        api._routes[at][1],
        lambda p: {
            'findings': [
                *report(p)['findings'],
                {
                    'finding_id': 'x',
                    'kind': 'unknown_file',
                    'path': sets.DECOY_FILE,
                    'image_id': None,
                    'state': 'open',
                },
            ],
            'next_cursor': None,
        },
    )
    out = rows.row_health(run, relaxed('health'))
    by = {r['bar']: r for r in out}
    assert by['health_repeat_reported']['k'] == 1
    assert by['health_repeat_reported']['verdict'] == 'fail'
