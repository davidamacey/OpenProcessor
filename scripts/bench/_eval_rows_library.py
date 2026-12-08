"""Chapter 9 kit rows over the library's own routes: folders, saved_search, edited, health (lane EK9).

Each row takes a :class:`Run` and the registered bars of its row (by name) and returns verdict rows. Expected
values come from a set's manifest (``truth``), never from the product. Route names are in
``_eval_wire_ch9``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scripts.bench import _eval_wire_ch9 as wire
from scripts.bench._eval_api import (
    ingest,
    paged,
    post_when_free,
    refuse,
    register_folder_source,
    scan_folder_source,
    set_library_setting,
    wait_job,
)
from scripts.bench._eval_run_ch9 import score
from scripts.bench._eval_sets_ch9 import (
    apply_faults,
    plant_decoy,
    plant_edit,
    read_manifest,
    repair_faults,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from scripts.bench._eval_api import Api, Bar
    from scripts.bench._eval_run_ch9 import Run

SAVED_QUERIES = (
    'dog', 'pizza', 'beach', 'bicycle', 'street at night', 'birthday cake', 'snow', 'train',
    'red car', 'people at a table',
)  # fmt: skip
SAVED_FIRST = 50
FOLDERS_SET = 'folders'
FOLDERS_TREE = 'tree'  # the set's folder under its work folder (``make_folders``)
FOLDERS_SOURCE = 'completeness-folders'
SCAN_OK = ('completed', 'completed_with_errors')
LISTED_NAMES_MAX = 40  # a folder with at most this many photos is also checked name by name
EDIT_CLASSES = ('edit_pair', 'edit_vs_own_frame')
CUT_SHARE = 0.95
HEALTH_SET = 'health'
HEALTH_PHOTOS = 'photos'  # the set's folder the library watches (the faults are planted in it)
HEALTH_SOURCE = 'completeness-health'
HEALTH_SHARE = 1.0  # the nightly check covers 0.05 of the photos; the row needs every one checked
PHOTO_EXTENSIONS = frozenset(
    ('jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'tif', 'tiff', 'avif', 'heic', 'jp2', 'j2k', 'mpo')
)  # a set's photos are written by Pillow in these formats


# ------------------------------------------------------------------ folders


def served_tree(api: Api, start: str) -> dict[str, int]:
    """Every folder the tree reads serves below ``start`` with its count (one level per call, down the has_children)."""
    seen: dict[str, int] = {}
    pending = [start]
    while pending:
        here = pending.pop()
        for node in wire.folder_children(api, here):
            seen[node['path']] = node['count']
            if node['has_children']:
                pending.append(node['path'])
    return seen


def scan_set_photos(run: Run, set_name: str, folder: str, source: str) -> None:
    """Read the photos of ``<set>/<folder>`` into the library as a folder source: a photo run, which is what starts
    the jobs that follow a run (face names from files). A run that ended without storing them stops the row."""
    scan = scan_folder_source(run.api, source, f'{run.root}/{set_name}/{folder}', run.timeout)
    if scan['status'] not in SCAN_OK:
        refuse(
            f'the scan of the {set_name} set ended {scan["status"]}: {scan.get("error") or scan["progress"]}'
        )


def scan_folders_set(run: Run) -> str:
    """Put the folders set into the library as a folder source the way a person does, and answer the key
    prefix the tree serves for it (``source/<root>/<path>/``, ends in ``/``).

    The tree lists photos read from a folder source under that source's name; uploaded photos sit under one
    node "Uploads", so the set has to come in as a source or the tree holds none of it. A run that ended
    without storing the set stops the row (``refuse``)."""
    name = run.folder_source or FOLDERS_SOURCE
    scan = scan_folder_source(
        run.api, name, f'{run.root}/{FOLDERS_SET}/{FOLDERS_TREE}', run.timeout
    )
    if scan['status'] not in SCAN_OK:
        refuse(
            f'the scan of the folders set ended {scan["status"]}: {scan.get("error") or scan["progress"]}'
        )
    roots = [n['path'] for n in wire.folder_children(run.api, '') if n['name'] == name]
    if len(roots) != 1:
        refuse(f'the folder tree lists {len(roots)} top-level nodes named {name!r}, not one')
    return str(roots[0])


def row_folders(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    truth = read_manifest(run.work, FOLDERS_SET)['truth']
    base = scan_folders_set(run)

    def served(rel: str) -> str:
        return f'{base}{rel}/'

    expected = {served(k): v for k, v in truth['counts'].items() if v > 0}
    seen = served_tree(run.api, base)
    count_diffs = sum(seen.get(p) != expected.get(p) for p in expected.keys() | seen.keys())
    by_served = {served(k): k for k in truth['counts']}
    list_diffs = 0
    for path, count in sorted(expected.items()):
        ids = wire.list_ids(run.api, {'folder': path})
        rel = by_served[path]
        names = {
            f.rsplit('/', 1)[-1]
            for f, home in truth['file_folders'].items()
            if home == rel or home.startswith(rel + '/')
        }
        bad = len(ids) != count
        if not bad and count <= LISTED_NAMES_MAX:
            bad = {wire.photo_detail(run.api, i)['file_name'] for i in ids} != names
        list_diffs += bad
    return [
        score(bars, 'folder_count_differences', count_diffs, len(expected)),
        score(bars, 'folder_list_differences', list_diffs, len(expected)),
    ]


# ------------------------------------------------------------------ saved_search


def row_saved_search(
    run: Run, bars: Mapping[str, Bar], queries: Sequence[str] = SAVED_QUERIES
) -> list[dict[str, Any]]:
    """A search saved and opened again (``/library/search?smart_album=<id>``, how the product serves it) lists the same first 50 photos in the same order (this library's encoder)."""
    same = 0
    for q in queries:
        found = wire.first_ids(run.api, wire.SEARCH, SAVED_FIRST, q=q)
        saved = run.api.post(wire.SEARCH_SAVE, {'title': f'kit eval {q}', 'q': q})
        reopened = wire.first_ids(
            run.api, wire.SEARCH, SAVED_FIRST, smart_album=saved['smart_album_id']
        )
        same += reopened == found
    return [score(bars, 'saved_search_same_first_50', same, len(queries), project=run.project)]


# ------------------------------------------------------------------ edited copies


def stack_index(api: Api) -> dict[str, tuple[str, set[str]]]:
    """Image id -> (the stack's reason, the stack's member ids) for every stack of the library."""
    index: dict[str, tuple[str, set[str]]] = {}
    for row in paged(api, wire.STACKS, 'stacks'):
        members = set(wire.stack_members(api, row['group_id']))
        for member in members:
            index[member] = (wire.stack_reason(row), members)
    return index


def is_photo(entry: dict[str, Any]) -> bool:
    """A manifest entry that is an image file (a set also lists its own order and truth files)."""
    return entry['path'].rsplit('.', 1)[-1].lower() in PHOTO_EXTENSIONS


def ingested_ids(
    run: Run, name: str, keep: Callable[[dict[str, Any]], bool] = is_photo
) -> dict[str, str]:
    """Ingest the image files of set ``name`` that ``keep`` accepts; the answer maps a file's stem to its image id."""
    manifest = read_manifest(run.work, name)
    photos = [{'file': f['path']} for f in manifest['files'] if keep(f)]
    failed = ingest(run.api, photos, f'{run.root}/{name}', f'completeness-{name}')
    if failed:
        refuse(f'{len(failed)} photos of the {name} set did not ingest: {failed[0]}')
    return {p['file'].rsplit('/', 1)[-1].rsplit('.', 1)[0]: p['image_id'] for p in photos}


def stem(name: str) -> str:
    return name.rsplit('/', 1)[-1].rsplit('.', 1)[0]


def build_near_copies(run: Run) -> None:
    """Start the product's near-copy and edited-copy run and wait for it (``POST /near_duplicates/runs``).

    A photo ingested one at a time starts no build, so the stacks the row reads do not exist until this
    run ends; a run that did not complete stops the row (``refuse``)."""
    ref = post_when_free(run.api, wire.NEAR_DUP_RUNS, wire.NEAR_DUP_BODY, run.timeout)
    status = wait_job(run.api, ref['job_id'], run.timeout)
    if status != 'completed':
        refuse(f'the near-copy run ended {status}: no stack can be read')


def row_edited(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Pairs stacked; burst frames stacked as an edited copy; an edit of burst frame k with frame k, never k + 1.

    A burst frame is wrong when its stack has reason ``edited_copy`` and holds none of that frame's own edits. An
    edit of frame k is right when its stack holds frame k and, for reason ``edited_copy``, no other photo that is
    not an edit. A near-copy stack that holds frame k passes.
    """
    truth = read_manifest(run.work, 'edited')['truth']
    by_stem = ingested_ids(run, 'edited')
    build_near_copies(run)
    index = stack_index(run.api)

    names = {
        *(n for p in truth['pairs'] for n in (p['original'], p['edit'])),
        *(f['file'] for b in truth['bursts'] for f in b['frames']),
        *(e['edit'] for e in truth['burst_edits']),
    }
    ids = {n: by_stem[stem(n)] for n in names}
    edit_ids = {ids[p['edit']] for p in truth['pairs']} | {
        ids[e['edit']] for e in truth['burst_edits']
    }
    stacked = sum(
        ids[p['edit']] in index and ids[p['original']] in index[ids[p['edit']]][1]
        for p in truth['pairs']
    )
    frames = [f['file'] for b in truth['bursts'] for f in b['frames']]
    own_edits = {
        f: {ids[e['edit']] for e in truth['burst_edits'] if e['frame'] == f} for f in frames
    }
    wrong = 0
    for frame in frames:
        reason, members = index.get(ids[frame], (wire.NEAR_COPY, set()))
        wrong += reason == wire.EDITED_COPY and not own_edits[frame] & members
    right = 0
    for e in truth['burst_edits']:
        reason, members = index.get(ids[e['edit']], ('', set()))
        others = members - {ids[e['frame']]} - edit_ids
        right += ids[e['frame']] in members and (reason != wire.EDITED_COPY or not others)
    extra = {'project': run.project}
    return [
        score(bars, 'edited_pairs_stacked', stacked, len(truth['pairs']), **extra),
        score(bars, 'edited_burst_frames_stacked_as_edited_copy', wrong, len(frames), **extra),
        score(
            bars,
            'edited_burst_edits_with_their_own_frame',
            right,
            len(truth['burst_edits']),
            **extra,
        ),
    ]


def suggest_cut(classes: Mapping[str, Sequence[float]]) -> float | None:
    """The cosine cut from the classes of one encoder's measurement: the lowest value with no unrelated pair above it.

    That is the largest ``unrelated`` value. The cut stands only when at least ``CUT_SHARE`` of the
    ``edit_pair`` and of the ``edit_vs_own_frame`` values are at or above it; otherwise ``None`` (the curves go to
    the coordinator, the bar does not change).
    """
    cut = max(classes['unrelated'])
    for name in EDIT_CLASSES:
        values = classes[name]
        if sum(v >= cut for v in values) < CUT_SHARE * len(values):
            return None
    return float(cut)


# ------------------------------------------------------------------ health


def health_findings(api: Api) -> list[dict[str, Any]]:
    # closed=true serves every finding (the open ones and the dismissed and resolved ones with closed_at)
    return list(paged(api, wire.HEALTH, 'findings', closed='true'))


def run_health(run: Run) -> list[dict[str, Any]]:
    """The product's check now: start a health run (it reads the watched folder first, so the unknown and missing
    files are findings and the fixed ones resolve, then it checks the checksums), wait for it and read the report."""
    ref = run.api.post(wire.HEALTH_RUN, {})
    status = wait_job(run.api, ref['id'], run.timeout)
    if status != 'completed':
        refuse(f'the health run ended {status}')
    return health_findings(run.api)


def about(finding: dict[str, Any], name: str, image_id: str | None) -> bool:
    return str(finding.get('path') or '').endswith(name) or (
        image_id is not None and finding.get('image_id') == image_id
    )


def edit_in_place(run: Run, plan: Mapping[str, Any], ids: Mapping[str, str]) -> dict[str, int]:
    """Save the planned edit over its photo's file and ingest that path once more: ``refreshed`` is 1 when the product
    answers success, ``refreshed`` and the photo's own image id; ``new_photos`` is 1 when the library grew."""
    file = plan['edited']['file']
    before = run.api.get('/library')['photos_total']
    plant_edit(run.work.under(HEALTH_SET), plan)
    answer = run.api.post(
        '/ingest/image',
        {'path': f'{run.root}/{HEALTH_SET}/{HEALTH_PHOTOS}/{file}', 'source': HEALTH_SOURCE},
    )
    same = answer.get('image_id') == ids.get(stem(file))
    refreshed = answer.get('status') == 'success' and bool(answer.get('refreshed'))
    grew = run.api.get('/library')['photos_total'] > before
    return {'refreshed': int(refreshed and same), 'new_photos': int(grew)}


def row_health(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Three planted faults are each reported once; a repeat of a stored photo is not; a second run adds nothing;
    a repaired fault is marked resolved; a photo edited in place is the same photo, refreshed.

    The repeat goes in first and the folder is ingested, so the ingest records it as a duplicate. The edit follows:
    one stored photo is saved over with the edited picture and its path is ingested once more, which must answer the
    same image id as a refresh and leave the library the same size. The faults go in after that and the folder is
    not ingested again: an unknown file is one the library has no record of."""
    set_dir = run.work.under('health')
    plan = read_manifest(run.work, 'health')['truth']['plan']
    set_library_setting(run.api, 'health_check_share', HEALTH_SHARE)
    register_folder_source(run.api, HEALTH_SOURCE, f'{run.root}/{HEALTH_SET}/{HEALTH_PHOTOS}')
    ids = ingested_ids(run, 'health')
    originals = {p.name: p.read_bytes() for p in (set_dir / 'photos').iterdir()}
    plant_decoy(set_dir, plan)
    scan_set_photos(
        run, HEALTH_SET, HEALTH_PHOTOS, HEALTH_SOURCE
    )  # the repeat becomes a recorded duplicate
    edit = edit_in_place(run, plan, ids)
    apply_faults(set_dir, plan)
    after_first = run_health(run)
    first = [f for f in after_first if f['state'] == 'open']
    faults = [plan[key] for key in ('unknown', 'removed', 'flipped')]
    reported = sum(
        sum(
            about(f, x['file'], ids.get(x['file'].rsplit('.', 1)[0])) and f['kind'] == x['kind']
            for f in first
        )
        == 1
        for x in faults
    )
    repeat = sum(about(f, plan['decoy']['file'], None) for f in first)
    edited = plan['edited']['file']
    edit_findings = int(any(about(f, edited, ids.get(stem(edited))) for f in first))
    second = run_health(run)
    new = len(second) - len(after_first)
    repair_faults(set_dir, plan, originals)
    third = run_health(run)
    resolved = sum(
        sum(
            about(f, x['file'], ids.get(x['file'].rsplit('.', 1)[0]))
            and f['kind'] == x['kind']
            and f['state'] == 'resolved'
            and f.get('closed_at') is not None
            for f in third
        )
        == 1
        for x in faults
    )
    extra = {'project': run.project}
    return [
        score(bars, 'health_faults_reported_once', reported, len(faults), **extra),
        score(bars, 'health_repeat_reported', repeat, 1, **extra),
        score(bars, 'health_second_run_new_findings', new, max(len(first), 1), **extra),
        score(bars, 'health_faults_resolved', resolved, len(faults), **extra),
        score(bars, 'health_edit_refreshed', edit['refreshed'], 1, **extra),
        score(bars, 'health_edit_second_photo', edit['new_photos'], 1, **extra),
        score(bars, 'health_edit_finding', edit_findings, 1, **extra),
    ]
