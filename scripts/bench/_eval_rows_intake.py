"""Chapter 9 kit rows faces_drawn, regions, places, text, formats and imports (lane EK9).

Expected values come from a set's manifest ``truth`` (a public source's own labels, or what the set maker wrote),
never from the product. The text rule (the card's, on lines): TextOCR labels words and carries no line grouping,
so the labelled words of a photo are grouped into lines (``group_lines``); a labelled line is found when a served
line's normalised text contains the labelled line's normalised text and the served line's box covers at least
``LINE_COVER`` of the labelled line's box. A line with one wrong word is not found. The share of single words
found by the same test is kept in the row as ``words_found`` (a diagnostic, not the verdict).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from scripts.bench import _eval_rows_library as library_rows, _eval_wire_ch9 as wire
from scripts.bench._eval_api import group_people, ingest, refuse, set_library_setting
from scripts.bench._eval_run_ch9 import score
from scripts.bench._eval_sets_ch9 import read_manifest
from scripts.library._import_common import Report, UploadError


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scripts.bench._eval_api import Api, Bar
    from scripts.bench._eval_run_ch9 import Run

LINE_COVER = 0.5
SAME_LINE_OVERLAP = 0.5  # of the shorter word's height, to share a line
SAME_LINE_GAP = 1.0  # a gap up to this many word heights still joins the line
NEAR_WORD = 'near '  # the place line a point within 100 m adds (the point's display rule)
IMPORT_BATCH_MAX = 500
SOURCE_CHANGES = 10
TAKEOUT_SET = 'takeout'
REGIONS_PHOTOS = 'photos'  # the set's folder of photos (``make_regions``)
REGIONS_SOURCE = 'completeness-regions'
LOCATION_TOLERANCE = 1e-4


def area(box: Sequence[float]) -> float:
    return max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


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
    for image_id, _box, answer in drawn:
        # the drawn face's identity is its face_id; the stored box is the engine's own, not the drawn one
        faces = wire.photo_detail(run.api, image_id)['faces']
        stays += any(
            f['face_id'] == answer['face']['face_id']
            and f['person_id'] == answer['person']['person_id']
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
    """Photos with written face regions, read into this library: the names that came out with no route call.

    The library setting that reads regions is off by default; the row turns it on for its own project and then
    reads the photos in as a photo run (a folder source's run), as the product's flow does."""
    names = read_manifest(run.work, 'regions')['truth']['names']
    set_library_setting(run.api, 'face_regions_import', True)  # off by default
    library_rows.scan_set_photos(run, 'regions', REGIONS_PHOTOS, REGIONS_SOURCE)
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


def group_lines(words: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The labelled words as lines: words left to right join a line when they share at least
    ``SAME_LINE_OVERLAP`` of the shorter height with it and sit within ``SAME_LINE_GAP`` word heights of its end.

    The line's text is its words in reading order and its box the union of theirs."""
    lines: list[dict[str, Any]] = []
    for word in sorted(words, key=lambda w: w['box'][0]):
        x1, y1, x2, y2 = word['box']
        for line in lines:
            lx1, ly1, lx2, ly2 = line['box']
            shared = min(y2, ly2) - max(y1, ly1)
            shorter = min(y2 - y1, ly2 - ly1)
            if shared >= SAME_LINE_OVERLAP * shorter and x1 - lx2 <= SAME_LINE_GAP * (y2 - y1):
                line['box'] = [min(lx1, x1), min(ly1, y1), max(lx2, x2), max(ly2, y2)]
                line['text'] += f' {word["text"]}'
                line['words'] += 1
                break
        else:
            lines.append({'text': word['text'], 'box': list(word['box']), 'words': 1})
    return lines


def found(item: Mapping[str, Any], served: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a served line holds the item's text and covers ``LINE_COVER`` of its box."""
    target = normalised(item['text'])
    return any(
        target in normalised(line['text'])
        and overlap(line['box'], item['box']) >= LINE_COVER * area(item['box'])
        for line in served
    )


def row_text(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    photos = read_manifest(run.work, 'text')['truth']['photos']
    ids = library_rows.ingested_ids(run, 'text')
    lines_found = lines_total = words_found = words_total = 0
    for file, words in photos.items():
        served = run.api.get(wire.format_path(wire.TEXT_LINES, key=ids[stem(file)]))['lines']
        labelled = group_lines(words)
        lines_found += sum(found(line, served) for line in labelled)
        lines_total += len(labelled)
        words_found += sum(found(w, served) for w in words)
        words_total += len(words)
    return [
        score(
            bars,
            'text_lines_found',
            lines_found,
            lines_total,
            project=run.project,
            words_found=words_found,
            words_total=words_total,
        )
    ]


# ------------------------------------------------------------------ formats


def row_formats(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Every format's public sample is ingested by folder; a sample the API refuses is a failure."""
    manifest = read_manifest(run.work, 'formats')
    photos = [{'file': f['path']} for f in manifest['files']]
    failed = ingest(run.api, photos, f'{run.root}/formats', 'completeness-formats')
    return [score(bars, 'format_samples_failed', len(failed), len(photos), project=run.project)]


# ---- the import rows (a source file read into the library)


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


def takeout_import(run: Run, report: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One run of the product's Takeout import script over the takeout set (``scripts/library/import_takeout.py``:
    it pairs each photo with its metadata file, uploads the photos and sends the batches). The answer is the
    photos by image id and the items the run sent; a run that could not put every photo in stops the row."""
    from scripts.library import import_takeout as takeout

    root = takeout.library_root(run.work.under(TAKEOUT_SET))
    if root is None:
        refuse('the takeout set holds no Google Photos folder: run --prepare --set takeout first')
    try:
        photos, items, sent = takeout.import_library(
            run.api, root, re.compile(takeout.DEFAULT_YEAR_PATTERN), report
        )
    except UploadError as exc:
        refuse(str(exc))
    if not sent or report.counts.get('ingest failed'):
        refuse(f'the takeout import did not finish:\n{report.render()}')
    return photos, items


def row_imports(run: Run, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """What the product's Takeout import brings in matches the source; a second identical run changes nothing;
    a source change is applied; a person's change is kept against a later source change.

    The row runs the import itself, twice: the first run is what is scored, so the library is empty of the
    set's details until it ran (a row that scored first would count the fields of photos nobody imported)."""
    if run.import_kind != TAKEOUT_SET:
        refuse(
            'the imports row drives the Takeout script; the Immich set is brought in by '
            'scripts/library/import_immich.py against the seeded bench stack, which this row does not run'
        )
    truth = read_manifest(run.work, TAKEOUT_SET)['truth']['items']
    photos, items = takeout_import(run, Report())
    ids = {stem(c.relpath): image_id for image_id, p in photos.items() for c in p.copies}
    hits = field_matches(truth, ids, run.api)
    repeat = Report()
    takeout_import(run, repeat)
    changes = repeat.counts.get('sent', 0) - repeat.counts.get('already up to date', 0)
    batch = [i for i in items if i.get('subject_kind') != 'album']
    if len(batch) < 2 * SOURCE_CHANGES and len(batch) < 4:
        refuse('the import row needs at least 4 items to try a source change and a person change')
    cut = min(SOURCE_CHANGES, len(batch) // 2)
    source, person = batch[:cut], batch[cut : 2 * cut]
    changed = [{**i, 'description': 'changed at the source'} for i in source]
    post_batches(run.api, TAKEOUT_SET, changed)
    applied = sum(
        wire.photo_detail(run.api, i['image_id'])['caption'] == 'changed at the source'
        for i in source
    )
    for i in person:
        run.api.post(
            wire.MEDIA_TEXT,
            {'selection': {'media_ids': [i['image_id']]}, 'caption': 'a person wrote this'},
        )
    post_batches(
        run.api, TAKEOUT_SET, [{**i, 'description': 'the source changed again'} for i in person]
    )
    kept = sum(
        wire.photo_detail(run.api, i['image_id'])['caption'] == 'a person wrote this'
        for i in person
    )
    n, extra = len(truth), {'project': run.project}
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
        score(bars, 'import_second_run_changes', changes, n, **extra),
        score(bars, 'import_source_change_applied', applied, len(source), **extra),
        score(bars, 'import_person_change_kept', kept, len(person), **extra),
    ]
