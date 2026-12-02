"""Chapter 9 kit rows faces_drawn, regions, places, text, formats and imports (lane EK9).

Expected values come from a set's manifest ``truth`` (a public source's own labels, or what the set maker wrote),
never from the product. The text rule: a labelled word is found when a served line's normalised text contains the
word's normalised text and the line's box covers at least ``WORD_COVER`` of the labelled box.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from scripts.bench import _eval_rows_library as library_rows, _eval_wire_ch9 as wire
from scripts.bench._eval_api import group_people, ingest, refuse
from scripts.bench._eval_run_ch9 import score
from scripts.bench._eval_sets_ch9 import read_manifest


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scripts.bench._eval_api import Api, Bar
    from scripts.bench._eval_run_ch9 import Run

WORD_COVER = 0.5
FACE_SAME_IOU = 0.5
NEAR_WORD = 'near '  # the place line a point within 100 m adds (the point's display rule)
IMPORT_BATCH_MAX = 500
SOURCE_CHANGES = 10
PHOTO_SUFFIXES = ('.jpg', '.jpeg')
LOCATION_TOLERANCE = 1e-4


def area(box: Sequence[float]) -> float:
    return max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = overlap(a, b)
    return inter / (area(a) + area(b) - inter) if inter else 0.0


def stem(path: str) -> str:
    return path.rsplit('/', 1)[-1].rsplit('.', 1)[0]


# ------------------------------------------------------------------ drawn faces and regions


def row_faces_drawn(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Each missed face is drawn by hand; it gets a vector, and after a regrouping run it is still its person's."""
    missed = read_manifest(run.work, 'faces')['truth']['missed']
    ids = library_rows.ingested_ids(run, 'faces')
    drawn = []
    for item in missed:
        image_id = ids[stem(item['file'])]
        path = wire.format_path(wire.DRAW_FACE, key=image_id)
        answer = run.api.post(path, {'box': item['box'], 'name': item['name']})
        drawn.append((image_id, item['box'], answer))
    group_people(run.api, run.timeout)
    stays = 0
    for image_id, box, answer in drawn:
        faces = wire.photo_detail(run.api, image_id)['faces']
        stays += any(
            iou(f['box'], box) >= FACE_SAME_IOU and f['person_id'] == answer['person']['person_id']
            for f in faces
        )
    extra = {'project': run.project}
    return [
        score(
            bars,
            'drawn_faces_with_vector',
            sum(a['has_vector'] for *_, a in drawn),
            len(drawn),
            **extra,
        ),
        score(bars, 'drawn_faces_kept_with_person_after_regrouping', stays, len(drawn), **extra),
    ]


def row_regions(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Photos with written face regions, read into this library: the names that came out with no route call."""
    names = read_manifest(run.work, 'regions')['truth']['names']
    ids = library_rows.ingested_ids(run, 'regions')
    found = 0
    for file, name in names.items():
        faces = wire.photo_detail(run.api, ids[stem(file)])['faces']
        found += any(f['name'] == name for f in faces)
    return [score(bars, 'region_names_read', found, len(names), project=run.project)]


def row_places(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Share of the library's located photos whose place line names a point within 100 m ("near <name>")."""
    ids = wire.list_ids(run.api, {'has_location': True})
    near = 0
    for image_id in ids:
        place = wire.photo_detail(run.api, image_id).get('place') or {}
        near += (place.get('label') or '').startswith(NEAR_WORD)
    return [score(bars, 'places_with_a_point_within_100_m', near, len(ids), project=run.project)]


# ------------------------------------------------------------------ text


def normalised(text: str) -> str:
    return re.sub(r'[\W_]+', '', text).casefold()


def word_found(word: Mapping[str, Any], lines: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a served line holds the word and covers ``WORD_COVER`` of the labelled box."""
    target = normalised(word['text'])
    return any(
        target in normalised(line['text'])
        and overlap(line['box'], word['box']) >= WORD_COVER * area(word['box'])
        for line in lines
    )


def row_text(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    photos = read_manifest(run.work, 'text')['truth']['photos']
    ids = library_rows.ingested_ids(run, 'text')
    found = total = 0
    for file, words in photos.items():
        lines = run.api.get(wire.format_path(wire.TEXT_LINES, key=ids[stem(file)]))['lines']
        found += sum(word_found(w, lines) for w in words)
        total += len(words)
    return [score(bars, 'text_words_found', found, total, project=run.project)]


# ------------------------------------------------------------------ formats


def row_formats(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Every format's public sample is ingested by folder; a sample the API refuses is a failure."""
    manifest = read_manifest(run.work, 'formats')
    photos = [{'file': f['path']} for f in manifest['files']]
    failed = ingest(run.api, photos, f'{run.root}/formats', 'completeness-formats')
    return [score(bars, 'format_samples_failed', len(failed), len(photos), project=run.project)]


# ---- the import rows (a source file read into the library)


def import_items(
    items: Mapping[str, Mapping[str, Any]], ids: Mapping[str, str]
) -> list[dict[str, Any]]:
    return [
        {
            'subject_kind': 'photo',
            'source_ref': file,
            'image_id': ids[stem(file)],
            'taken_local': t['taken_local'],
            'albums': t['albums'],
            'favourite': t['favourite'],
            'description': t['description'],
            'latitude': t['latitude'],
            'longitude': t['longitude'],
        }
        for file, t in items.items()
    ]


def post_batches(api: Api, kind: str, items: list[dict[str, Any]]) -> dict[str, int]:
    """Send ``items`` in batches of the route's maximum; the summed counts of the answers."""
    total = {'n_items': 0, 'written': 0, 'unchanged': 0, 'kept_person_change': 0}
    for start in range(0, len(items), IMPORT_BATCH_MAX):
        answer = api.post(
            wire.format_path(wire.IMPORT_BATCH, kind=kind),
            {'items': items[start : start + IMPORT_BATCH_MAX]},
        )
        for key in total:
            total[key] += answer[key]
    return total


def place_matches(want: Mapping[str, Any], location: Mapping[str, Any] | None) -> bool:
    if want['latitude'] is None:
        return location is None
    return (
        location is not None
        and abs(location['latitude'] - want['latitude']) < LOCATION_TOLERANCE
        and abs(location['longitude'] - want['longitude']) < LOCATION_TOLERANCE
    )


def field_matches(
    items: Mapping[str, Mapping[str, Any]], ids: Mapping[str, str], api: Api
) -> dict[str, int]:
    hits = dict.fromkeys(('times', 'albums', 'favourites', 'descriptions', 'locations'), 0)
    for file, want in items.items():
        d = wire.photo_detail(api, ids[stem(file)])
        hits['times'] += d['capture']['taken_local'] == want['taken_local']
        hits['albums'] += {a['title'] for a in d['albums']} == set(want['albums'])
        hits['favourites'] += d['annotations']['favourite'] == want['favourite']
        hits['descriptions'] += d['caption'] == want['description']
        hits['locations'] += place_matches(want, d['capture'].get('location'))
    return hits


def row_imports(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """The imported fields match the source; a second identical batch changes nothing; a source change is
    applied; a person's change is kept against a later source change."""
    kind = run.import_kind
    items = read_manifest(run.work, kind)['truth']['items']
    ids = library_rows.ingested_ids(
        run, kind, keep=lambda f: f['path'].lower().endswith(PHOTO_SUFFIXES)
    )
    hits = field_matches(items, ids, run.api)
    batch = import_items(items, ids)
    again = post_batches(run.api, kind, batch)
    if len(batch) < 2 * SOURCE_CHANGES and len(batch) < 4:
        refuse('the import row needs at least 4 items to try a source change and a person change')
    cut = min(SOURCE_CHANGES, len(batch) // 2)
    source, person = batch[:cut], batch[cut : 2 * cut]
    changed = [{**i, 'description': 'changed at the source'} for i in source]
    post_batches(run.api, kind, changed)
    applied = sum(
        wire.photo_detail(run.api, i['image_id'])['caption'] == 'changed at the source'
        for i in source
    )
    for i in person:
        run.api.post(
            wire.MEDIA_TEXT,
            {'selection': {'media_ids': [i['image_id']]}, 'caption': 'a person wrote this'},
        )
    post_batches(run.api, kind, [{**i, 'description': 'the source changed again'} for i in person])
    kept = sum(
        wire.photo_detail(run.api, i['image_id'])['caption'] == 'a person wrote this'
        for i in person
    )
    n, extra = len(items), {'project': run.project}
    names = {
        'times': 'import_capture_times_match',
        'albums': 'import_albums_match',
        'favourites': 'import_favourites_match',
        'descriptions': 'import_descriptions_match',
        'locations': 'import_locations_match',
    }
    rows = [score(bars, bar, hits[field], n, **extra) for field, bar in names.items()]
    return [
        *rows,
        score(bars, 'import_second_run_changes', again['n_items'] - again['unchanged'], n, **extra),
        score(bars, 'import_source_change_applied', applied, len(source), **extra),
        score(bars, 'import_person_change_kept', kept, len(person), **extra),
    ]
