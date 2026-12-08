"""Chapter 9 kit rows colour and cleanup (lane EK9).

colour: the first 50 photos of each served colour's filter go to a sheet for a vision judge (started by the
coordinator); the judge's verdicts come back as ``--judge-verdicts``. cleanup: a category's count equals its list
and its bytes the sum over the list; a bulk merge is undone exactly; no ``edited_copy`` stack is merged; the keeper
carries the union of albums, favourite, descriptions and the location rule on scripted stacks. Expected values
come from what the row scripts itself, never from the product.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from scripts.bench import _eval_wire_ch9 as wire
from scripts.bench._eval_api import paged, refuse, wait_job
from scripts.bench._eval_run_ch9 import not_measured, score


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scripts.bench._eval_api import Api, Bar
    from scripts.bench._eval_run_ch9 import Run

EXPECTED_COLOURS = 11
COLOUR_SHEET_PHOTOS = 50
COLOUR_SHARE = 0.80
BYTES_SUMMED_MAX = 2_000  # a category with more photos is not summed (a detail read per photo)
MERGE_STACKS = 200
UNION_STACKS = 50
EDITED_STACKS_TRIED = 50
MIN_MERGE_MEMBERS = 2  # a keeper and one spare: the least a merge acts on
MIN_STACK_MEMBERS = 3  # a keeper and two others to carry things from (the scripted stacks)
SNAPSHOT_FIELDS = ('albums', 'favourite', 'caption', 'latitude', 'longitude', 'trashed_at')
LOCATION_AGREE_DEGREES = 1e-4
LOCATION_APART_DEGREES = 0.1  # about 11 km: far beyond the 50 m the rule allows
BASE_POINT = (38.7223, -9.1393)


# ------------------------------------------------------------------ colour


def row_colour(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    served = [c['name'] for c in run.api.get(wire.COLOURS)['colours']]
    if len(served) != EXPECTED_COLOURS:
        refuse(f'the library serves {len(served)} colours; the gate names {EXPECTED_COLOURS}')
    # The gate reads each colour's ranked list (strongest first), the list Search shows for one colour.
    sheet = {
        name: wire.first_ids(run.api, wire.COLOUR_PHOTOS.format(colour=name), COLOUR_SHEET_PHOTOS)
        for name in served
    }
    path = run.work.write(
        json.dumps(sheet, indent=1).encode(), 'colour', f'sheet_{run.project}.json'
    )
    verdicts = run.judge_verdicts
    if verdicts is None:
        return [
            not_measured(
                bars,
                'colour_prominent_in_first_50',
                f'judge the photos of {path}, then run again with --judge-verdicts',
            )
        ]
    out: list[dict[str, Any]] = []
    passing = 0
    for name, ids in sheet.items():
        judged = verdicts.get(name, {})
        if missing := [i for i in ids if i not in judged]:
            refuse(f'the judge left {len(missing)} photos of colour {name} without a verdict')
        k = sum(judged[i] for i in ids)
        row = score(
            bars, 'colour_prominent_in_first_50', k, len(ids), colour=name, project=run.project
        )
        passing += len(ids) > 0 and k / len(ids) >= COLOUR_SHARE
        out.append(row)
    return [*out, score(bars, 'colours_passing', passing, len(sheet), project=run.project)]


# ------------------------------------------------------------------ cleanup: counts and bytes


def without_none(filt: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in filt.items() if v is not None}


def category_numbers(api: Api, category: Mapping[str, Any]) -> tuple[int, int] | None:
    """The count and the bytes the category's own list gives, or ``None`` when no list can be read here."""
    if category['kind'] == 'duplicate_files':
        files = list(paged(api, wire.CLEANUP_DUPLICATES, 'files'))
        return len(files), sum(f['size_bytes'] for f in files)
    if category.get('filter') is None:
        return None  # large videos: their list is the videos page
    ids = wire.list_ids(api, without_none(category['filter']))
    if len(ids) > BYTES_SUMMED_MAX:
        return None
    return len(ids), sum(wire.photo_detail(api, i)['file_size_bytes'] for i in ids)


def cleanup_listing(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    count_diffs = bytes_diffs = compared = 0
    for category in run.api.get(wire.CLEANUP)['categories']:
        if category['count_capped'] or category['count_unknown']:
            continue
        listed = category_numbers(run.api, category)
        if listed is None:
            continue
        compared += 1
        count_diffs += listed[0] != category['count']
        parts = category['bytes_freed'] + category['bytes_moved']
        bytes_diffs += listed[1] != category['bytes'] or parts > category['bytes']
    extra = {'project': run.project}
    return [
        score(bars, 'cleanup_count_differences', count_diffs, compared, **extra),
        score(bars, 'cleanup_bytes_differences', bytes_diffs, compared, **extra),
    ]


# ------------------------------------------------------------------ cleanup: the merge


def snapshot(api: Api, image_id: str) -> dict[str, Any]:
    """What a merge may change on a photo: its albums, favourite, description, location and trash state.

    Every value is compared as the wire serves it: both reads of a photo come from the same serializer, so a
    stored value reads back as the same float and string; nothing is rounded or trimmed here.
    """
    d = wire.photo_detail(api, image_id)
    place = d['capture'].get('location') or {}
    return {
        'albums': sorted(a['album_id'] for a in d['albums']),
        'favourite': d['annotations']['favourite'],
        'caption': d['caption'],
        'latitude': place.get('latitude'),
        'longitude': place.get('longitude'),
        'trashed_at': d['annotations']['trashed_at'],
    }


def differing_fields(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    return [f for f in SNAPSHOT_FIELDS if before[f] != after[f]]


def undo_diff(
    group: str,
    members: list[str],
    before: Sequence[Mapping[str, Any]],
    after: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Per member, every snapshot field with its value before the merge and after the undo (``same`` says which differ)."""
    return {
        'group_id': group,
        'members': [
            {
                'image_id': image_id,
                'differs': differing_fields(b, a),
                'fields': {
                    f: {'before': b[f], 'after': a[f], 'same': b[f] == a[f]}
                    for f in SNAPSHOT_FIELDS
                },
            }
            for image_id, b, a in zip(members, before, after, strict=True)
        ],
    }


def report_inexact_undo(run: Run, diffs: list[dict[str, Any]]) -> None:
    """One printed line per group not restored (the field names that differ) and the file with every value."""
    if not diffs:
        return
    path = run.work.write(
        json.dumps(diffs, indent=1, default=str).encode(),
        'cleanup',
        f'undo_diffs_{run.project}.json',
    )
    for diff in diffs:
        names = sorted({f for m in diff['members'] for f in m['differs']})
        print(
            f'cleanup_undo_not_exact [{run.project}]: group {diff["group_id"]}: {", ".join(names)}'
        )
    print(f'cleanup_undo_not_exact [{run.project}]: {len(diffs)} groups, every value in {path}')


def script_stack(api: Api, number: int, members: list[str], keeper: str) -> dict[str, Any]:
    """Give two non-keepers an album, a description and a location and one a favourite; the keeper's expected claims.

    Even-numbered stacks put both located members on one spot (the keeper must get it); odd-numbered ones 11 km
    apart (the keeper must get none).
    """
    first, second = [m for m in members if m != keeper][:2]
    album = api.post(wire.ALBUMS, {'title': f'kit eval merge {number}'})['album_id']
    api.post(wire.format_path(wire.ALBUM_PHOTOS, key=album), {'selection': {'image_ids': [first]}})
    api.post(wire.ANNOTATIONS, {'selection': {'image_ids': [second]}, 'set': {'favourite': True}})
    for who, word in ((first, 'a'), (second, 'b')):
        api.post(
            wire.MEDIA_TEXT,
            {'selection': {'media_ids': [who]}, 'caption': f'kit {word}{number}'},
        )
    lat, lon = BASE_POINT[0], BASE_POINT[1] + number * 0.01
    apart = 0.0 if number % 2 == 0 else LOCATION_APART_DEGREES
    for who, shift in ((first, 0.0), (second, apart)):
        api.post(
            wire.MEDIA_LOCATION,
            {'selection': {'media_ids': [who]}, 'lat': lat + shift, 'lon': lon},
        )
    return {
        'keeper': keeper,
        'album': album,
        'words': (f'kit a{number}', f'kit b{number}'),
        'point': (lat, lon) if number % 2 == 0 else None,
    }


def union_missed(api: Api, want: Mapping[str, Any]) -> bool:
    """Whether the keeper lacks the scripted album, favourite, either description or the right location."""
    now = snapshot(api, want['keeper'])
    albums, favourite, caption = now['albums'], now['favourite'], now['caption']
    lat, lon = now['latitude'], now['longitude']
    placed = (lat, lon) if lat is not None else None
    right_place = (
        placed is None
        if want['point'] is None
        else placed is not None
        and abs(lat - want['point'][0]) < LOCATION_AGREE_DEGREES
        and abs(lon - want['point'][1]) < LOCATION_AGREE_DEGREES
    )
    return not (
        want['album'] in albums
        and favourite
        and all(word in (caption or '') for word in want['words'])
        and right_place
    )


def merged_op(api: Api, stack_ids: list[str], timeout: float) -> str:
    """Run the merge for real; the operation id (waiting for the job a large merge starts)."""
    done = api.post(wire.CLEANUP_MERGE, {'stack_ids': stack_ids, 'dry_run': False})
    if done.get('job_id') and wait_job(api, done['job_id'], timeout) != 'completed':
        refuse('the merge job did not complete')
    if not done.get('op_id'):
        refuse('the merge returned no operation to undo')
    return str(done['op_id'])


def undone_op(api: Api, op_id: str, timeout: float) -> None:
    """Undo the operation and wait for the job a large undo starts (more than 200 photos run as a job).

    Reading the photos before that job ends compares a half-undone library, so the wait is part of the undo.
    """
    done = wire.undo(api, op_id)
    if (
        isinstance(done, dict)
        and done.get('job_id')
        and wait_job(api, done['job_id'], timeout) != 'completed'
    ):
        refuse('the undo job did not complete')


def stack_counts(api: Api) -> tuple[list[tuple[str, str]], dict[str, dict[str, Any]]]:
    """Every stack as ``(group id, reason)``, and the detail of each near-copy one."""
    listed = [(r['group_id'], wire.stack_reason(r)) for r in paged(api, wire.STACKS, 'stacks')]
    details = {
        g: api.get(wire.format_path(wire.STACK, key=g)) for g, r in listed if r == wire.NEAR_COPY
    }
    return listed, details


def report_stack_counts(run: Run, near: int, enough: int, scripted: int, edited: int) -> None:
    """The stacks the library holds against what the bar needs, so a library too small is obvious."""
    short = (
        ''
        if enough >= MERGE_STACKS
        else f' (SHORT by {MERGE_STACKS - enough}: the bar reports too_few)'
    )
    print(
        f'cleanup_stack_counts [{run.project}]: near_copy stacks {near}; with {MIN_MERGE_MEMBERS}+ members '
        f'{enough} of the {MERGE_STACKS} the merge bar needs{short}; with {MIN_STACK_MEMBERS}+ members '
        f'{scripted}; edited_copy stacks {edited} [{run.edited_project or run.project}]'
    )


def cleanup_merge(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """The merge and undo check over the first ``MERGE_STACKS`` near-copy stacks of the project.

    The edited set holds 23 bursts, too few for the bar's 200, so this row is run against the project that holds
    the chapter 5 near-copy library; on a smaller library the bar reports ``too_few`` instead of passing. The
    edited-copy part reads its stacks from ``run.edited_api`` (``--edited-project``), else from the same project.
    """
    api = run.api
    listed, details = stack_counts(api)
    enough = [g for g, d in details.items() if len(d['members']) >= MIN_MERGE_MEMBERS]
    near = enough[:MERGE_STACKS]
    members = {g: [m['image_id'] for m in details[g]['members']] for g in near}
    carrying = [g for g in near if len(members[g]) >= MIN_STACK_MEMBERS]
    wants = [
        script_stack(api, n, members[g], details[g][wire.KEEPER_FIELD])
        for n, g in enumerate(carrying[:UNION_STACKS])
    ]
    edited_api = run.edited_api or api
    edited_listed = listed if edited_api is api else stack_counts(edited_api)[0]
    edited = [g for g, r in edited_listed if r == wire.EDITED_COPY]
    report_stack_counts(run, len(details), len(enough), len(carrying), len(edited))
    before = {g: [snapshot(api, i) for i in members[g]] for g in near}
    op_id = merged_op(api, near, run.timeout)
    misses = sum(union_missed(api, w) for w in wants)
    undone_op(api, op_id, run.timeout)
    diffs = []
    for g in near:
        after = [snapshot(api, i) for i in members[g]]
        if after != before[g]:
            diffs.append(undo_diff(g, members[g], before[g], after))
    report_inexact_undo(run, diffs)
    tried = edited[:EDITED_STACKS_TRIED]
    edited_merged = sum(
        edited_api.post(wire.CLEANUP_MERGE, {'stack_ids': [g], 'dry_run': True})['n_photos'] > 0
        for g in tried
    )
    extra = {'project': run.project}
    return [
        score(bars, 'cleanup_keeper_union_misses', misses, len(wants), **extra),
        score(bars, 'cleanup_merge_undone_exactly', len(near) - len(diffs), len(near), **extra),
        score(bars, 'cleanup_edited_copy_stacks_merged', edited_merged, len(tried), **extra),
    ]


def row_cleanup(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    return [*cleanup_listing(run, bars), *cleanup_merge(run, bars)]
