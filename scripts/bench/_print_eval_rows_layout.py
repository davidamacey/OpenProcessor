"""The rows ``faces``, ``resolution`` and ``profiles``: what the layout did to faces, pixels and page geometry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scripts.bench import _print_rules as rules
from scripts.bench._eval_api import refuse
from scripts.bench._print_eval_geometry import cut_reasons, dropped_at_edge, safe_rect
from scripts.bench._print_eval_kit import Case, Kit, RowError, findings_line, placed_slots, verdict


PPI_TOLERANCE = 0.01  # the served ppi against the ppi measured in the PDF
ENLARGE_SLACK_PX = 1  # a crop's pixel size is rounded
MM_TOLERANCE = 0.01
SOFT_LEVELS = ('soft', 'low')
PROFILE_PHOTOS = 150  # the album's first photos make each profile's book


def recorded(kit: Kit, media: str | None = None) -> list[Case]:
    """The documents the earlier rows made (``media`` narrows them); none stops the run with the missing step."""
    found = [c for c in kit.cases.all() if media is None or c.media == media]
    if not found:
        refuse(
            'no outputs recorded for this library: run --row book, calendar, prints or sheets first'
        )
    return found


def current_documents(
    kit: Kit, row: str, media: str | None = None
) -> list[tuple[Case, dict[str, Any]]]:
    """``(case, its document as served now)`` for every recorded output whose file is of the document's current revision.

    A document relaid after its file was exported (a person excluded, an edit) no longer matches that file: the case
    is named as skipped and not scored, since the difference is the case's age and not a fault of the product.
    """
    found: list[tuple[Case, dict[str, Any]]] = []
    for case in recorded(kit, media):
        document = kit.api.get(f'/library/prints/{case.print_id}')
        if case.extra.get('layout_revision') == document['revision']:
            found.append((case, document))
        else:
            print(
                f'{row}: stale case skipped: {case.row}/{case.label} ({case.print_id}), file of revision '
                f'{case.extra.get("layout_revision")}, document at {document["revision"]}'
            )
    if not found:
        refuse(
            'every recorded output is older than its document: run the rows that make them again'
        )
    return found


# ------------------------------------------------------------------ faces


def row_faces(kit: Kit) -> list[dict[str, Any]]:
    """Every grown face of every placed photo of every recorded document: cut by an edge, the bleed, the gutter or a text?"""
    placed = cut = dropped = 0
    reasons: dict[str, int] = {}
    for _case, document in current_documents(kit, 'faces'):
        for page, slot in placed_slots(document):
            photo = kit.photo(slot['image_id'])
            aspect = photo['width'] / photo['height']
            for face in photo['faces']:
                placed += 1
                dropped += dropped_at_edge(face['box'], slot, page, aspect)
                why = cut_reasons(face['box'], slot, page, aspect)
                cut += bool(why)
                for reason in why:
                    reasons[reason] = reasons.get(reason, 0) + 1
    print(
        f'faces: {placed} placed, {cut} cut, by reason {reasons}, '
        f"{dropped} dropped at the original's edge"
    )
    return [verdict('faces_cut', cut, placed)]


# ------------------------------------------------------------------ resolution


def crop_pixels(photo: dict[str, Any], slot: dict[str, Any]) -> tuple[float, float]:
    """The pixels of the photo's region the slot's crop holds (the engine never enlarges it)."""
    x0, y0, x1, y1 = slot['crop']
    return photo['width'] * (x1 - x0), photo['height'] * (y1 - y0)


def row_resolution(kit: Kit) -> list[dict[str, Any]]:
    """The served ppi of each slot against the ppi measured in the PDF, no image enlarged, every soft or low slot listed."""
    slots_n = mismatched = enlarged = unlisted = 0
    for case, document in current_documents(kit, 'resolution', 'pdf'):
        slots = placed_slots(document)
        measured = rules.measured_ppis(Path(case.file))
        pixels = rules.image_pixels(Path(case.file))
        if not len(measured) == len(pixels) == len(slots):
            print(
                f'resolution {case.print_id}: {len(measured)} images in the PDF, {len(slots)} slots'
            )
            slots_n += len(slots)
            mismatched += len(slots)
            continue
        warned = {
            w.get('slot_id')
            for w in kit.api.get(f'/library/prints/{case.print_id}/output').get('warnings', [])
        }
        for (_page, slot), ppi, (width, height) in zip(slots, measured, pixels, strict=True):
            slots_n += 1
            served = slot['ppi']
            mismatched += ppi is None or abs(ppi - served) > PPI_TOLERANCE * served
            crop_w, crop_h = crop_pixels(kit.photo(slot['image_id']), slot)
            enlarged += width > crop_w + ENLARGE_SLACK_PX or height > crop_h + ENLARGE_SLACK_PX
            unlisted += slot['ppi_level'] in SOFT_LEVELS and slot['slot_id'] not in warned
    return [
        verdict('resolution_mismatch', mismatched, slots_n),
        verdict('resolution_enlarged', enlarged, slots_n),
        verdict('resolution_unlisted', unlisted, max(slots_n, 1)),
    ]


# ------------------------------------------------------------------ profiles


def boxes_differ(
    boxes: dict[str, tuple[float, float, float, float]], size: dict[str, Any], bleed_mm: float
) -> bool:
    """Whether the page's trim, bleed and media boxes differ from the profile's size and bleed by more than 0.01 mm."""
    trim = boxes['trim']
    bleed = boxes['bleed']
    media = boxes['media']
    want_trim = (trim[0], trim[1], trim[0] + size['width_mm'], trim[1] + size['height_mm'])
    want_bleed = (
        trim[0] - bleed_mm,
        trim[1] - bleed_mm,
        want_trim[2] + bleed_mm,
        want_trim[3] + bleed_mm,
    )
    return any(
        abs(a - b) > MM_TOLERANCE
        for have, want in ((trim, want_trim), (bleed, want_bleed), (media, want_bleed))
        for a, b in zip(have, want, strict=True)
    )


def structure_faults(document: dict[str, Any], profile: dict[str, Any]) -> list[str]:
    """Covers first and last, the first inner page's side, the gutter of each inner page and text inside the safe area."""
    pages = document['pages']
    faults: list[str] = []
    if profile['cover_pages'] == 'first_last' and (
        pages[0]['role'] != 'cover' or pages[-1]['role'] != 'back'
    ):
        faults.append('covers')
    if profile['cover_pages'] == 'none' and any(p['role'] in ('cover', 'back') for p in pages):
        faults.append('covers')
    # covers are served as one sheet (side "single", gutter 0): sides and gutter are the inner pages' rule
    inner = [p for p in pages if p['role'] not in ('cover', 'back')]
    if profile['first_page_side'] == 'right':
        sides = ['right' if i % 2 == 0 else 'left' for i in range(len(inner))]
        if [p['side'] for p in inner] != sides:
            faults.append('sides')
    for page in inner:
        if abs(page['gutter_mm'] - profile['gutter_mm']) > MM_TOLERANCE:
            faults.append('gutter')
            break
    for page in pages:
        safe = safe_rect(page)
        if any(
            t['text']
            and not (safe[0] - 0.01 <= t['box_mm'][0] and t['box_mm'][2] <= safe[2] + 0.01)
            for t in page['texts']
        ):
            faults.append('text_outside_safe_area')
            break
    return faults


def row_profiles(kit: Kit) -> list[dict[str, Any]]:
    """One book per served profile from the kit's album: the boxes in millimetres and the structure the profile asks."""
    kit.refuse_left_out_people()
    catalogue = kit.api.get('/library/prints/profiles')
    sizes = {s['page_size_id']: s for s in catalogue['page_sizes']}
    _album, order = kit.album()
    boxes_bad = structure_bad = 0
    served = [p for p in catalogue['profiles'] if 'book' in p['kinds']]
    for profile in served:
        source = {'selection': {'image_ids': order[:PROFILE_PHOTOS]}}
        body = kit.body('book', source, {'captions': True}, profile_id=profile['profile_id'])
        try:
            document, _output, path = kit.make('profiles', profile['profile_id'], body)
        except RowError as exc:
            print(f'profiles {profile["profile_id"]}: {exc}')
            boxes_bad += 1
            structure_bad += 1
            continue
        size = sizes[body['page_size_id']]
        bad_boxes = [
            n
            for n, boxes in enumerate(rules.page_boxes_mm(path), start=1)
            if boxes_differ(boxes, size, profile['bleed_mm'])
        ]
        faults = structure_faults(document, profile)
        print(
            f'profiles {profile["profile_id"]}: boxes off on {len(bad_boxes)} pages, structure {faults}'
        )
        print(
            findings_line(
                f'profiles {profile["profile_id"]} rules', kit.check_pdf(document, path, profile)
            )
        )
        boxes_bad += bool(bad_boxes)
        structure_bad += bool(faults)
    return [
        verdict('profiles_boxes', boxes_bad, len(served)),
        verdict('profiles_structure', structure_bad, len(served)),
    ]
