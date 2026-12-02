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
    assert by['text']['text_words_found'].point == 0.90
    assert by['imports']['import_capture_times_match'].point == 0.99


# ------------------------------------------------------------------ folders

# 4 photos: a/1.jpg  a-b/2.jpg  a/x/3.jpg  a/x/4.jpg  -> a: 3 (itself and below), a/x: 2, a-b: 1;
# the folder a/e holds nothing and is not served (a folder is a prefix of a stored key)
FILES = {'a/1.jpg': 'a', 'a-b/2.jpg': 'a-b', 'a/x/3.jpg': 'a/x', 'a/x/4.jpg': 'a/x'}


def folders_world(
    tmp_path: Path, *, naive_prefix: bool = False, count_off: str | None = None
) -> Any:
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
    ids = {f: f'id-{i}' for i, f in enumerate(FILES)}

    def below(folder: str) -> list[str]:
        if naive_prefix:
            return [f for f in FILES if f.startswith(folder)]
        return [f for f in FILES if f.startswith(folder + '/')]

    def children(params: dict[str, Any], **_: str) -> dict[str, Any]:
        base = params.get('path', '')
        names = sorted(
            {f[len(base) + bool(base) :].split('/')[0] for f in FILES if f.startswith(base)}
        )
        nodes = []
        for name in names:
            path = f'{base}/{name}'.strip('/')
            if not below(path):
                continue
            n = len(below(path)) + (1 if count_off == path else 0)
            nodes.append(
                {
                    'name': name,
                    'path': path,
                    'count': n,
                    'count_capped': False,
                    'count_unknown': False,
                    'has_children': any(
                        o.startswith(path + '/') for o in {v for v in FILES.values() if v != path}
                    ),
                }
            )
        return {'folders': nodes, 'next_cursor': None, 'total': len(nodes)}

    api = FakeApi()
    api.on('GET', wire.FOLDERS, children)
    api.on(
        'GET',
        wire.BUCKETS,
        lambda p: {
            'buckets': [{'key': '2021'}] if below(p['folder']) else [],
            'undated_count': 0,
        },
    )
    api.on(
        'GET',
        wire.TIMELINE_PHOTOS,
        lambda p: {
            'photos': [{'image_id': ids[f]} for f in below(p['folder'])],
            'next_cursor': None,
        },
    )
    by_id = {v: k for k, v in ids.items()}
    api.on(
        'GET',
        wire.PHOTO,
        lambda _p, key: {'file_name': by_id[key].rsplit('/', 1)[-1], 'folder': FILES[by_id[key]]},
    )
    return api


def test_folders_row_passes_on_a_right_tree(tmp_path: Path) -> None:
    rows_out = rows.row_folders(make_run(folders_world(tmp_path), tmp_path), relaxed('folders'))
    by = {r['bar']: r for r in rows_out}
    # served nodes: a, a-b, a/x -> 3 compared, none different
    assert (by['folder_count_differences']['k'], by['folder_count_differences']['n']) == (0, 3)
    assert by['folder_count_differences']['verdict'] == 'pass'
    assert (by['folder_list_differences']['k'], by['folder_list_differences']['n']) == (0, 3)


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
    api = FakeApi()
    api.on(
        'GET',
        wire.SEARCH,
        lambda p: {
            'photos': [{'image_id': f'{p["q"]}{i}'} for i in range(60)],
            'next_cursor': None,
        },
    )
    api.on('POST', wire.SEARCH_SAVE, lambda b: {'smart_album_id': b['q']})

    def opened(p: dict[str, Any], key: str) -> dict[str, Any]:
        ids = [f'{key}{i}' for i in range(60)]
        if not same and key == 'cat':
            ids[3], ids[4] = ids[4], ids[3]  # the order moved: not the same first 50
        return {'photos': [{'image_id': i} for i in ids], 'next_cursor': None}

    api.on('GET', wire.SMART_ALBUM_PHOTOS, opened)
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
                'truth': {'pairs': PAIRS, 'bursts': BURSTS, 'burst_edits': BURST_EDITS},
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
    api.on(
        'GET',
        wire.STACKS,
        lambda _p: {
            'stacks': [{'group_id': g, 'reason': r} for g, (r, _m) in stacks.items()],
            'next_cursor': None,
        },
    )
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


def health_world(tmp_path: Path) -> tuple[Any, run_mod.Run, dict[str, Any]]:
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
    plan = {
        'unknown': {'file': sets.UNKNOWN_FAULT, 'kind': 'unknown_file'},
        'removed': {'file': 'h1.jpg', 'kind': 'missing_original'},
        'flipped': {'file': 'h2.jpg', 'kind': 'checksum_mismatch', 'offset': 100},
        'decoy': {'file': sets.DECOY_FILE, 'of': 'h4.jpg', 'kind': None},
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
    api.on(
        'POST',
        '/ingest/image',
        lambda b: {'status': 'success', 'image_id': 'I-' + b['path'].split('/')[-1]},
    )
    api.on('POST', wire.HEALTH_RUN, scan)
    api.on('GET', '/jobs/{key}', lambda _p, key: {'status': 'completed'})
    api.on(
        'GET',
        wire.HEALTH,
        lambda _p: {
            'findings': [{**f, 'finding_id': f'{k[0]}:{k[1]}'} for k, f in findings.items()],
            'next_cursor': None,
        },
    )
    return api, make_run(api, tmp_path), plan


def test_the_health_row_reports_each_planted_fault_once_and_not_the_repeat(tmp_path: Path) -> None:
    _api, run, _plan = health_world(tmp_path)
    out = rows.row_health(run, relaxed('health'))
    by = {r['bar']: r for r in out}
    assert (by['health_faults_reported_once']['k'], by['health_faults_reported_once']['n']) == (
        3,
        3,
    )
    assert (by['health_repeat_reported']['k'], by['health_repeat_reported']['n']) == (0, 1)
    assert by['health_second_run_new_findings']['k'] == 0
    assert (by['health_faults_resolved']['k'], by['health_faults_resolved']['n']) == (3, 3)


def test_the_health_row_fails_when_the_repeat_is_reported_unknown(tmp_path: Path) -> None:
    api, run, _plan = health_world(tmp_path)
    report = api._routes[3][2]
    api._routes[3] = (
        'GET',
        api._routes[3][1],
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
