"""The rows ``prints``, ``sheets``: print files at standard sizes in a zip, a contact sheet and a collage."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

from scripts.bench._eval_api import refuse
from scripts.bench._print_eval_kit import (
    Kit,
    RowError,
    findings_line,
    placed_slots,
    text_matches,
    verdict,
)
from scripts.bench._print_eval_rows_layout import SOFT_LEVELS, crop_pixels


PRINT_PPI = 300
PRINT_PHOTOS = 6
PRINT_LONG_SIDE_MIN = 4300  # px: reaches 300 ppi at 11 x 14 in (4,200 px)
SIZE_TOLERANCE_PX = 1
ASPECT_TOLERANCE = 0.005
CM_PER_INCH = 2.54
MM_PER_INCH = 25.4
DENSITY_TOLERANCE = 0.5
MM_TOLERANCE = 0.1  # a page cut to a print size, against the size in millimetres
CONTACT_PROBLEMS_NAMED = 10  # the contact sheet's problems the log line names
MANIFEST_NAME = 'manifest.json'  # the pack's list of files: name, image_id, size
EXIF_GROUPS = ('GPS', 'ExifIFD', 'InteropIFD', 'MakerNotes')
DENSITY_KEYS = ('XResolution', 'YResolution', 'ResolutionUnit')
COVERAGE_MIN = 0.90
CROP_LOSS_MAX = 0.08
CONTACT_COLUMNS = 5
COLLAGE_PHOTOS = 24


def read_tags(paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Every tag ExifTool reads back from each file, with its group (``-G1``) and numeric values (``-n``)."""
    from exiftool import ExifToolHelper

    with ExifToolHelper() as et:
        return {
            Path(t['SourceFile']).name: t
            for t in et.get_metadata([str(p) for p in paths], params=['-G1', '-n'])
        }


def density_ppi(tags: dict[str, Any]) -> float | None:
    """The pixel density per inch the file states: JFIF (unit 1 inch, 2 cm) first, else the EXIF resolution (unit 2 inch, 3 cm)."""
    for group, inch, cm in (('JFIF', 1, 2), ('IFD0', 2, 3)):
        x, unit = tags.get(f'{group}:XResolution'), tags.get(f'{group}:ResolutionUnit')
        if x is not None and unit in (inch, cm):
            return float(x) if unit == inch else float(x) * CM_PER_INCH
    return None


def tag_faults(tags: dict[str, Any]) -> list[str]:
    """What is wrong with one print file's tags: no sRGB profile, no 300 ppi density, any EXIF or GPS tag."""
    faults = []
    if not any(k.endswith('ProfileDescription') and 'sRGB' in str(v) for k, v in tags.items()):
        faults.append('srgb')
    ppi = density_ppi(tags)
    if ppi is None or abs(ppi - PRINT_PPI) > DENSITY_TOLERANCE:
        faults.append('density')
    for key in tags:
        group, _, name = key.partition(':')
        if group in EXIF_GROUPS or (
            group == 'IFD0' and name not in DENSITY_KEYS and name not in ('YCbCrPositioning',)
        ):
            faults.append('exif')
            break
    return faults


def expected_pixels(size: dict[str, Any]) -> tuple[int, int]:
    """``(long, short)`` pixel counts of a print size at 300 ppi."""
    a, b = size['width_mm'] / MM_PER_INCH * PRINT_PPI, size['height_mm'] / MM_PER_INCH * PRINT_PPI
    return round(max(a, b)), round(min(a, b))


def size_fault(
    pixels: tuple[int, int], size: dict[str, Any], slot: dict[str, Any], photo: dict[str, Any]
) -> bool:
    """Whether a file breaks the bar for its own print size: the size's aspect within 0.5 percent, and the sides
    ``round(inches x 300)`` within 1 px or the crop's own pixels (a crop is never enlarged) with the level served."""
    long_side, short_side = max(pixels), min(pixels)
    want_long, want_short = expected_pixels(size)
    aspect = want_long / want_short
    if abs(long_side / short_side - aspect) / aspect > ASPECT_TOLERANCE:
        return True
    if (
        abs(long_side - want_long) <= SIZE_TOLERANCE_PX
        and abs(short_side - want_short) <= SIZE_TOLERANCE_PX
    ):
        return False
    crop_w, crop_h = crop_pixels(photo, slot)
    own_long, own_short = max(crop_w, crop_h), min(crop_w, crop_h)
    return not (
        slot['ppi_level'] in SOFT_LEVELS
        and abs(long_side - own_long) <= SIZE_TOLERANCE_PX
        and abs(short_side - own_short) <= SIZE_TOLERANCE_PX
    )


def size_slot(
    document: dict[str, Any], image_id: str, size: dict[str, Any]
) -> dict[str, Any] | None:
    """The slot that holds ``image_id`` on the page cut to ``size`` (either orientation), or None."""
    want = sorted((size['width_mm'], size['height_mm']))
    for page, slot in placed_slots(document):
        trim = sorted(page['trim_mm'])
        if slot['image_id'] == image_id and all(
            abs(a - b) <= MM_TOLERANCE for a, b in zip(trim, want, strict=True)
        ):
            return slot
    return None


def files_faults(
    kit: Kit,
    document: dict[str, Any],
    entries: list[dict[str, Any]],
    folder: Path,
    sizes: list[dict[str, Any]],
) -> int:
    """The zip manifest's files that break the size bar (a file with no page of its photo and size counts as one)."""
    by_id = {s['print_size_id']: s for s in sizes}
    bad = 0
    for entry in entries:
        size = by_id.get(entry['size'])
        slot = None if size is None else size_slot(document, entry['image_id'], size)
        if size is None or slot is None:
            print(f'prints: {entry["name"]} has no page of its photo at size {entry["size"]}')
            bad += 1
            continue
        with Image.open(folder / entry['name']) as picture:
            pixels = picture.size
        if size_fault(pixels, size, slot, kit.photo(entry['image_id'])):
            print(
                f'prints: {entry["name"]} {pixels} wrong for {entry["size"]} (level {slot["ppi_level"]})'
            )
            bad += 1
    return bad


def sharp_photos(kit: Kit, order: list[str]) -> list[str]:
    found = [
        i
        for i in order
        if max(kit.photo(i)['width'], kit.photo(i)['height']) >= PRINT_LONG_SIDE_MIN
    ]
    if len(found) < PRINT_PHOTOS:
        refuse(
            f'only {len(found)} photos of the library reach {PRINT_LONG_SIDE_MIN} px: the prints row needs {PRINT_PHOTOS}'
        )
    return found[:PRINT_PHOTOS]


def row_prints(kit: Kit) -> list[dict[str, Any]]:
    """Six high-resolution photos at every served print size: pixels, aspect, sRGB, 300 ppi, no EXIF or GPS, the zip's count."""
    kit.refuse_left_out_people()
    _album, order = kit.album()
    photos = sharp_photos(kit, order)
    catalogue = kit.api.get('/library/prints/profiles')
    sizes = catalogue['print_sizes']
    profile = next(p for p in catalogue['profiles'] if 'prints' in p['kinds'])
    body = kit.body(
        'prints', {'selection': {'image_ids': photos}}, {'size_ids': [s['print_size_id'] for s in sizes], 'border_mm': 0.0},
        profile_id=profile['profile_id'],
    )  # fmt: skip
    try:
        document, _output, path = kit.make('prints', 'sizes', body)
    except RowError as exc:
        print(f'prints: {exc}')
        return [
            verdict('prints_size', 1, 1),
            verdict('prints_tags', 1, 1),
            verdict('prints_zip', 1, 1),
        ]
    folder = kit.work / 'print_files' / kit.project / document['print_id']
    with zipfile.ZipFile(path) as pack:
        names = [n for n in pack.namelist() if n.lower().endswith(('.jpg', '.jpeg'))]
        pack.extractall(folder, members=names)
        entries = json.loads(pack.read(MANIFEST_NAME))['files']
    files = [folder / n for n in names if (folder / n).resolve().is_relative_to(folder.resolve())]
    bad_size = files_faults(kit, document, entries, folder, sizes)
    tags = read_tags(files)
    bad_tags = sum(bool(tag_faults(tags[f.name])) for f in files)
    print(f'prints: {len(files)} files, {bad_size} wrong size, {bad_tags} wrong tags')
    return [
        verdict('prints_size', bad_size, len(files) or 1),
        verdict('prints_tags', bad_tags, len(files) or 1),
        verdict('prints_zip', int(len(files) != len(photos) * len(sizes)), 1),
    ]


def contact_problems(kit: Kit, document: dict[str, Any], order: list[str]) -> list[str]:
    """One entry per problem of the contact sheet: a photo missing, repeated or out of order, or shown without its file
    name and a date beside it (the entry names the photo's id)."""
    slots = placed_slots(document)
    shown = [s['image_id'] for _p, s in slots]
    on_sheet = set(shown)
    problems = [f'missing {i}' for i in order if i not in on_sheet]
    seen: set[str] = set()
    for image_id in shown:
        if image_id in seen:
            problems.append(f'repeated {image_id}')
        seen.add(image_id)
    if [i for i in shown if i in order] != [i for i in order if i in shown]:
        problems.append('out of order')
    for page, slot in slots:
        names = [t['text'] for t in page['texts'] if t['role'] == 'file_name']
        dates = [t['text'] for t in page['texts'] if t['role'] == 'date' and t['text']]
        wanted = kit.photo(slot['image_id'])['file_name']
        if not (any(text_matches(n, wanted) for n in names) and dates):
            problems.append(f'no file name or date {slot["image_id"]}')
    return problems


def problems_line(label: str, problems: list[str]) -> str:
    """What the contact sheet's bar counted, next to the PDF findings line: the count and the first problems by name."""
    named = ', '.join(problems[:CONTACT_PROBLEMS_NAMED])
    more = ', ...' if len(problems) > CONTACT_PROBLEMS_NAMED else ''
    return (
        f'{label}: {len(problems)} contact problems ({named}{more})'
        if problems
        else f'{label}: 0 contact problems'
    )


def collage_numbers(kit: Kit, document: dict[str, Any]) -> tuple[float, int, int, int]:
    """``(coverage, slots, aspect faults, crops over 8 percent)`` of the collage's page."""
    [page] = document['pages']
    safe = float(page['safe_mm'])
    width, height = page['trim_mm']
    live = (width - 2 * safe) * (height - 2 * safe)
    slots = [s for s in page['slots'] if s.get('image_id')]
    covered = sum(
        (s['box_mm'][2] - s['box_mm'][0]) * (s['box_mm'][3] - s['box_mm'][1]) for s in slots
    )
    aspect_faults = crop_faults = 0
    for slot in slots:
        photo = kit.photo(slot['image_id'])
        x0, y0, x1, y1 = slot['crop']
        crop_aspect = photo['width'] * (x1 - x0) / (photo['height'] * (y1 - y0))
        box_aspect = (slot['box_mm'][2] - slot['box_mm'][0]) / (
            slot['box_mm'][3] - slot['box_mm'][1]
        )
        aspect_faults += abs(crop_aspect - box_aspect) / box_aspect > ASPECT_TOLERANCE
        crop_faults += (1 - (x1 - x0) * (y1 - y0)) > CROP_LOSS_MAX
    return covered / live, len(slots), aspect_faults, crop_faults


def row_sheets(kit: Kit) -> list[dict[str, Any]]:
    """A contact sheet of the album and a collage of 24 photos."""
    kit.refuse_left_out_people()
    _album, order = kit.album()
    profile = kit.profile()
    sheet_body = kit.body(
        'contact_sheet',
        {'album_id': kit.album()[0]},
        {'columns': CONTACT_COLUMNS, 'file_names': True, 'dates': True},
    )
    collage_body = kit.body('collage', {'selection': {'image_ids': order[:COLLAGE_PHOTOS]}}, {})
    rows: list[dict[str, Any]] = []
    try:
        document, _o, path = kit.make('sheets', 'contact', sheet_body)
        print(findings_line('sheets contact', kit.check_pdf(document, path, profile)))
        problems = contact_problems(kit, document, order)
        print(problems_line('sheets contact', problems))
        rows.append(verdict('sheets_contact', len(problems), len(order)))
    except RowError as exc:
        print(f'sheets contact: {exc}')
        rows.append(verdict('sheets_contact', len(order), len(order)))
    try:
        document, _o, path = kit.make('sheets', 'collage', collage_body)
        print(findings_line('sheets collage', kit.check_pdf(document, path, profile)))
        coverage, slots, aspect, crops = collage_numbers(kit, document)
        rows += [
            verdict('sheets_collage_coverage', int(coverage < COVERAGE_MIN), 1),
            verdict('sheets_collage_aspect', aspect, slots),
            verdict('sheets_collage_crop', crops, slots),
        ]
    except RowError as exc:
        print(f'sheets collage: {exc}')
        rows += [
            verdict(n, 1, 1)
            for n in ('sheets_collage_coverage', 'sheets_collage_aspect', 'sheets_collage_crop')
        ]
    return rows
