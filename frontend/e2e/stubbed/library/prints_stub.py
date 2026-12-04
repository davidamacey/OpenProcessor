"""Stub data for the print screens: the served kinds, profiles, page sizes and templates, a book
and a printed calendar laid out from drawn photos (no real photo is ever used), the list of
documents, the candidates of a slot and the edit route with its refusals (a stale revision, a crop
of the wrong shape, a crop that would cut a face, a text that is too long).

Bodies are built from the examples of the generated library wire models
(`contracts/openapi/library_models.json`) through `fixtures.wire.library_model`: an override key a
model lacks raises, so a backend rename fails the stub instead of leaving it speaking the old wire.

`serve_prints(stub)` serves the library shell, the memories the create dialog lists (from
`memories_stub`), the albums and every print route; it returns the `Prints` a test reads to know
what is on screen and what was written. A test overrides a route with a later `stub.on(...)`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.wire import library_model as model
from memories_stub import ASPECTS, serve_memories
from stub_data import LIBRARY_PREFIX, LIBRARY_URL


L = f'{LIBRARY_PREFIX}/library'
PRINTS_URL = f'{LIBRARY_URL}/prints'

TRIM = 210.0
STALE = 'This document changed in another window. Reload to see the latest version.'
CUT_FACE = 'That crop would cut a face. Keep every face inside the frame.'
WORDS = {
    'ok': 'Prints sharp at this size.',
    'soft': 'May look soft at this size.',
    'low': 'Too small to print sharp here: choose a smaller box or another photo.',
}
KINDS = (
    ('book', 'Photo book', 'Pages of photos laid out for you.'),
    ('calendar', 'Printed calendar', 'Twelve months, each with a photo.'),
    ('prints', 'Prints', 'Photos at the sizes a print shop uses.'),
    ('collage', 'Collage', 'Many photos on one poster page.'),
    ('contact_sheet', 'Contact sheet', 'Every photo small, with its name and date.'),
)
# Template id: (kind, role, title, slot boxes as fractions of the live area, text boxes).
TEMPLATES = {
    'book_cover': (
        'book',
        'cover',
        'Cover',
        [[0.0, 0.0, 1.0, 0.8]],
        [('title', [0, 0.84, 1, 1], 40)],
    ),
    'book_1_caption': (
        'book',
        'photos',
        'One photo with a caption',
        [[0.0, 0.0, 1.0, 0.8]],
        [('caption', [0.0, 0.84, 1.0, 1.0], 80)],
    ),
    'book_1_full': ('book', 'photos', 'One photo, full page', [[0.0, 0.0, 1.0, 1.0]], []),
    'book_2_side': (
        'book',
        'photos',
        'Two side by side',
        [[0.0, 0.0, 0.48, 0.8], [0.52, 0.0, 1.0, 0.8]],
        [('caption', [0.0, 0.84, 1.0, 1.0], 80)],
    ),
    'book_2_stack': (
        'book',
        'photos',
        'Two stacked',
        [[0.0, 0.0, 1.0, 0.4], [0.0, 0.44, 1.0, 0.84]],
        [('caption', [0.0, 0.88, 1.0, 1.0], 80)],
    ),
    'calendar_month': (
        'calendar',
        'month',
        'A month with a photo',
        [[0.0, 0.0, 1.0, 0.5]],
        [('month', [0.0, 0.52, 1.0, 0.6], 20)],
    ),
}
MONTHS = [
    'January',
    'February',
    'March',
    'April',
    'May',
    'June',
    'July',
    'August',
    'September',
    'October',
    'November',
    'December',
]


@dataclass
class Prints:
    """What `serve_prints` serves; tests read and change it."""

    docs: dict[str, dict[str, Any]] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    aspects: dict[str, float] = field(default_factory=dict)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    # What `GET {L}/prints/{id}` answers on the first reads of a new document, one per read.
    layout_script: list[str] = field(default_factory=lambda: ['laying_out', 'draft'])
    reads: dict[str, int] = field(default_factory=dict)
    created: list[dict[str, Any]] = field(default_factory=list)
    writes: list[tuple[str, str, Any]] = field(default_factory=list)
    page_size: int | None = None
    list_requests: list[dict[str, list[str]]] = field(default_factory=list)


def _mm(box: list[float]) -> list[float]:
    """A box of fractions of the live area (the trim inside a 10 mm margin) in millimetres."""
    live = TRIM - 20.0
    return [
        round(10.0 + box[0] * live, 2),
        round(10.0 + box[1] * live, 2),
        round(10.0 + box[2] * live, 2),
        round(10.0 + box[3] * live, 2),
    ]


def fit_crop(photo_aspect: float, box: list[float], x_shift: float = 0.0) -> list[float]:
    """The largest crop of the box's shape that fits the photo, centred, then moved by `x_shift`."""
    box_aspect = (box[2] - box[0]) / (box[3] - box[1])
    if box_aspect <= photo_aspect:
        w, h = box_aspect / photo_aspect, 1.0
    else:
        w, h = 1.0, photo_aspect / box_aspect
    x0 = min(max((1 - w) / 2 + x_shift, 0.0), 1 - w)
    y0 = (1 - h) / 2
    return [round(x0, 5), round(y0, 5), round(x0 + w, 5), round(y0 + h, 5)]


def ppi_of(image_id: str, crop: list[float]) -> tuple[float, str]:
    """A resolution that falls with a tighter crop and with the photos that were small to begin with."""
    base = (340.0, 300.0, 140.0)[sum(map(ord, image_id)) % 3]
    ppi = round(base * (crop[2] - crop[0]), 1)
    return ppi, ('ok' if ppi >= 300 else 'soft' if ppi >= 150 else 'low')


def make_slot(
    slot_id: str, image_id: str, box: list[float], aspects: dict[str, float], **over: Any
) -> dict[str, Any]:
    aspect = aspects.setdefault(image_id, ASPECTS[sum(map(ord, image_id)) % len(ASPECTS)])
    crop = fit_crop(aspect, box)
    ppi, level = ppi_of(image_id, crop)
    return model(
        'PrintSlot',
        **{
            'slot_id': slot_id,
            'box_mm': box,
            'image_id': image_id,
            'thumb_url': f'{L}/photos/{image_id}/thumbnail',
            'crop': crop,
            'fit': 'fill',
            'ppi': ppi,
            'ppi_level': level,
            'ppi_words': WORDS[level],
            'locked': False,
            'stale': False,
            **over,
        },
    )


def make_text(
    text_id: str, role: str, text: str, box: list[float], max_chars: int, **over: Any
) -> dict[str, Any]:
    return model(
        'PrintText',
        **{
            'text_id': text_id,
            'role': role,
            'text': text,
            'box_mm': box,
            'size_pt': 14.0,
            'min_size_pt': 8.0,
            'font': 'serif' if role in ('title', 'month') else 'sans',
            'align': 'centre',
            'colour': '#1f2328',
            'editable': True,
            'max_chars': max_chars,
            **over,
        },
    )


def make_page(
    page_id: str,
    template_id: str,
    images: list[str],
    side: str,
    aspects: dict[str, float],
    text: str = '',
) -> dict[str, Any]:
    _kind, role, _title, slots, texts = TEMPLATES[template_id]
    return model(
        'PrintPage',
        page_id=page_id,
        role=role,
        template_id=template_id,
        slots=[
            make_slot(f'{page_id}-s{i + 1}', image_id, _mm(box), aspects)
            for i, (image_id, box) in enumerate(zip(images, slots, strict=False))
        ],
        texts=[
            make_text(f'{page_id}-t{i + 1}', trole, text, _mm(box), limit)
            for i, (trole, box, limit) in enumerate(texts)
        ],
        shapes=[],
        trim_mm=[TRIM, TRIM],
        bleed_mm=0.0,
        safe_mm=10.0,
        gutter_mm=0.0,
        side=side,
    )


def make_document(
    print_id: str, kind: str, title: str, aspects: dict[str, float], *, spreads: int = 4
) -> dict[str, Any]:
    """A book of a cover and `spreads` spreads of one and two photos, or a calendar of 13 pages."""
    pages = []
    photo = iter(range(1, 10_000))

    def take(n: int) -> list[str]:
        return [f'prn-{next(photo)}' for _ in range(n)]

    if kind == 'calendar':
        pages.append(make_page('pg-cover', 'book_cover', take(1), 'single', aspects, title))
        for m, name in enumerate(MONTHS):
            pages.append(
                make_page(f'pg-m{m + 1}', 'calendar_month', take(1), 'single', aspects, name)
            )
    else:
        pages.append(make_page('pg-cover', 'book_cover', take(1), 'single', aspects, title))
        for i in range(spreads):
            pages.append(
                make_page(
                    f'pg-{2 * i + 1}', 'book_1_caption', take(1), 'left', aspects, f'Day {i + 1}'
                )
            )
            pages.append(
                make_page(
                    f'pg-{2 * i + 2}', 'book_2_side', take(2), 'right', aspects, f'Evening {i + 1}'
                )
            )
    return model(
        'PrintDocument',
        print_id=print_id,
        kind=kind,
        title=title,
        profile_id='office',
        page_size_id='square_210',
        state='draft',
        revision=1,
        pages=pages,
        warnings=[],
        output=None,
        options={
            'kind': 'calendar',
            'year': 2027,
            'start_month': 1,
            'week_starts': None,
            'holidays': True,
            'birthdays': True,
        }
        if kind == 'calendar'
        else {'kind': 'book', 'captions': True},
    )


def card_of(doc: dict[str, Any], n: int) -> dict[str, Any]:
    first = doc['pages'][0]['slots'][0] if doc['pages'] and doc['pages'][0]['slots'] else None
    return model(
        'PrintCard',
        print_id=doc['print_id'],
        kind=doc['kind'],
        title=doc['title'],
        state=doc['state'],
        page_count=len(doc['pages']),
        cover_url=first['thumb_url'] if first else None,
        output_status=None,
        created_at=f'2026-12-0{1 + n % 9}T09:00:00Z',
        updated_at=f'2026-12-0{1 + n % 9}T10:00:00Z',
    )


def default_prints(n: int = 3) -> Prints:
    data = Prints()
    for i in range(n):
        kind = 'calendar' if i == 1 else 'book'
        doc = make_document(
            f'print-{i + 1}',
            kind,
            f'Lisbon 2026 ({i + 1})' if i else 'Summer in Lisbon',
            data.aspects,
        )
        data.docs[doc['print_id']] = doc
        data.order.append(doc['print_id'])
    for j in range(6):
        image_id = f'cand-{j + 1}'
        data.aspects[image_id] = ASPECTS[j % len(ASPECTS)]
        ppi, level = ppi_of(image_id, [0.0, 0.0, 1.0, 1.0])
        data.candidates.append(
            model(
                'PrintCandidate',
                image_id=image_id,
                aspect=ASPECTS[j % len(ASPECTS)],
                thumbnail_url=f'{L}/photos/{image_id}/thumbnail',
                thumbhash=None,
                alt=f'A photo from the same days, number {j + 1}',
                ppi=ppi,
                ppi_level=level,
                ppi_words=WORDS[level],
            )
        )
    return data


def profiles_body() -> dict[str, Any]:
    def profile(
        pid: str, title: str, text: str, kinds: list[str], standard: str, **over: Any
    ) -> dict[str, Any]:
        return model(
            'PrintProfile',
            **{
                'profile_id': pid,
                'title': title,
                'description': text,
                'kinds': kinds,
                'standard': standard,
                'bleed_mm': 0.0,
                'safe_mm': 10.0,
                'gutter_mm': 0.0,
                'page_size_ids': ['square_210', 'a4'],
                'min_pages': 1,
                'max_pages': 100,
                'page_step': 1,
                'cover_pages': 'none',
                'first_page_side': 'any',
                'summary': 'Plain PDF, no bleed'
                if standard == 'pdf_plain'
                else 'PDF/X-4 for print shops, no bleed',
                'source_url': None,
                'checked_on': None,
                **over,
            },
        )

    return model(
        'PrintProfiles',
        kinds=[
            model('PrintKindInfo', kind=k, label=label, description=text)
            for k, label, text in KINDS
        ],
        profiles=[
            profile(
                'office',
                'Office printer',
                'PDF for an office printer.',
                ['book', 'calendar', 'collage', 'contact_sheet'],
                'pdf_plain',
            ),
            profile(
                'shop_bleed',
                'Print shop with bleed',
                'PDF/X-4 for print shops, 3 mm bleed.',
                ['book', 'calendar'],
                'pdf_x4',
                bleed_mm=3.0,
                page_step=2,
                min_pages=20,
            ),
            profile(
                'photo_prints',
                'Photo prints',
                'JPEG files at 300 pixels per inch.',
                ['prints'],
                'pdf_plain',
            ),
        ],
        page_sizes=[
            model(
                'PageSize',
                page_size_id='square_210',
                title='Square, 21 cm',
                width_mm=210.0,
                height_mm=210.0,
            ),
            model('PageSize', page_size_id='a4', title='A4', width_mm=210.0, height_mm=297.0),
        ],
        print_sizes=[
            model(
                'PrintSize',
                print_size_id='4x6_in',
                title='4 x 6 in',
                width_mm=152.4,
                height_mm=101.6,
            ),
            model(
                'PrintSize',
                print_size_id='5x7_in',
                title='5 x 7 in',
                width_mm=177.8,
                height_mm=127.0,
            ),
        ],
        default_profile_id='office',
        default_page_size_id='square_210',
    )


def _refuse(error: str, message: str) -> tuple[int, dict[str, Any]]:
    return 422, {'detail': {'error': error, 'message': message}}


def _apply_slot(
    page: dict[str, Any], edit: dict[str, Any], aspects: dict[str, float]
) -> tuple[int, dict[str, Any]] | None:
    slot = next(s for s in page['slots'] if s['slot_id'] == edit['slot_id'])
    box = slot['box_mm']
    if edit.get('reset'):
        slot.update(make_slot(slot['slot_id'], slot['image_id'], box, aspects))
        return None
    if edit.get('image_id'):
        slot.update(make_slot(slot['slot_id'], edit['image_id'], box, aspects, locked=True))
    if edit.get('crop'):
        crop = edit['crop']
        aspect = aspects[slot['image_id']]
        shape = ((crop[2] - crop[0]) * aspect) / (crop[3] - crop[1])
        want = (box[2] - box[0]) / (box[3] - box[1])
        if abs(shape / want - 1) > 0.005:
            return _refuse('print_crop_aspect', 'That crop is not the shape of its box.')
        # The drawn photos hold a face in their left quarter: a crop that starts right of 0.25 cuts it
        # (the cover's crop of a wide photo can move from 0.15 to 0.30, so the keyboard reaches both).
        if crop[0] > 0.25:
            return _refuse('print_cut_face', CUT_FACE)
        ppi, level = ppi_of(slot['image_id'], crop)
        slot.update(crop=crop, ppi=ppi, ppi_level=level, ppi_words=WORDS[level], locked=True)
    return None


def _apply(
    doc: dict[str, Any], edit: dict[str, Any], aspects: dict[str, float]
) -> tuple[int, dict[str, Any]] | None:
    pages = doc['pages']
    counter = len(pages) + 1
    for pe in edit['pages']:
        if pe['page_id'] is None:
            after = next(
                (i for i, p in enumerate(pages) if p['page_id'] == pe['after_page_id']), -1
            )
            _kind, _role, _title, slots, _texts = TEMPLATES[pe['template_id']]
            images = [f'prn-new-{counter}-{i}' for i in range(len(slots))]
            pages.insert(
                after + 1,
                make_page(f'pg-new-{counter}', pe['template_id'], images, 'single', aspects),
            )
            continue
        page = next(p for p in pages if p['page_id'] == pe['page_id'])
        if pe['remove']:
            pages.remove(page)
            continue
        if pe['template_id']:
            _kind, _role, _title, slots, _texts = TEMPLATES[pe['template_id']]
            page['template_id'] = pe['template_id']
            for slot, box in zip(page['slots'], slots, strict=False):
                slot['box_mm'] = _mm(box)
                slot['crop'] = fit_crop(aspects[slot['image_id']], slot['box_mm'])
        for se in pe['slots']:
            refused = _apply_slot(page, se, aspects)
            if refused:
                return refused
        for te in pe['texts']:
            text = next(t for t in page['texts'] if t['text_id'] == te['text_id'])
            if len(te['text']) > text['max_chars']:
                return _refuse(
                    'print_text_too_long',
                    f'That text is longer than the {text["max_chars"]} characters its box holds.',
                )
            text['text'] = te['text']
    if edit.get('page_order'):
        by_id = {p['page_id']: p for p in pages}
        doc['pages'] = [by_id[i] for i in edit['page_order']]
    if edit.get('title'):
        doc['title'] = edit['title']
    return None


def serve_prints(stub: Any, data: Prints | None = None, **kw: Any) -> Prints:
    """Serve a library project, its memories and albums, and every print route."""
    serve_memories(stub)
    data = data or default_prints(**kw)

    stub.on('GET', r'/library/prints/profiles$', lambda _r, _m: profiles_body())

    def templates(request: Any, _m: Any) -> Any:
        kind = parse_qs(urlparse(request.url).query).get('kind', ['book'])[0]
        return model(
            'PrintTemplates',
            templates=[
                model(
                    'PrintTemplate',
                    template_id=tid,
                    kind=k,
                    role=role,
                    title=title,
                    n_photos=len(slots),
                    slots=[model('TemplateSlot', box=box, to_trim=[]) for box in slots],
                    texts=[
                        model(
                            'TemplateText',
                            role=r,
                            box=box,
                            max_chars=n,
                            alt_box=None,
                            for_slot=None,
                        )
                        for r, box, n in texts
                    ],
                )
                for tid, (k, role, title, slots, texts) in TEMPLATES.items()
                if k == kind
            ],
        )

    stub.on('GET', r'/library/prints/templates$', templates)

    def list_prints(request: Any, _m: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        data.list_requests.append(query)
        start = int(query.get('cursor', ['0'])[0])
        ids = data.order[::-1]
        end = start + data.page_size if data.page_size else len(ids)
        rows = [card_of(data.docs[i], n) for n, i in enumerate(ids[start:end], start)]
        return model('Prints', prints=rows, next_cursor=str(end) if end < len(ids) else None)

    stub.on('GET', r'/library/prints$', list_prints)

    def create(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        data.created.append(body)
        print_id = f'print-{len(data.docs) + 1}'
        title = body['title'] or (
            'Printed calendar' if body['kind'] == 'calendar' else 'Photo book'
        )
        data.docs[print_id] = make_document(print_id, body['kind'], title, data.aspects)
        data.order.append(print_id)
        return 202, model('PrintStarted', print_id=print_id, job_id=f'job-{print_id}')

    stub.on('POST', r'/library/prints$', create)

    def read(_r: Any, m: Any) -> Any:
        print_id = m.group(1)
        doc = data.docs[print_id]
        n = data.reads[print_id] = data.reads.get(print_id, 0) + 1
        fresh = (
            print_id.removeprefix('print-').isdigit() and int(print_id.removeprefix('print-')) > 3
        )
        if fresh and n <= len(data.layout_script):
            state = data.layout_script[n - 1]
            return {**doc, 'state': state, 'pages': doc['pages'] if state == 'draft' else []}
        return doc

    stub.on('GET', r'/library/prints/(?!profiles$|templates$)([^/]+)$', read)

    def put(request: Any, m: Any) -> Any:
        body = request.post_data_json
        doc = data.docs[m.group(1)]
        data.writes.append(('PUT', m.group(1), body))
        if body['expected_revision'] != doc['revision']:
            return 409, {'detail': {'error': 'print_revision_conflict', 'message': STALE}}
        refused = _apply(doc, body, data.aspects)
        if refused:
            return refused
        doc['revision'] += 1
        return doc

    stub.on('PUT', r'/library/prints/(?!profiles$|templates$)([^/]+)$', put)

    def candidates(request: Any, m: Any) -> Any:
        data.writes.append(('CANDIDATES', m.group(1), parse_qs(urlparse(request.url).query)))
        return model('PrintCandidates', candidates=data.candidates, next_cursor=None)

    stub.on('GET', r'/library/prints/([^/]+)/candidates$', candidates)
    stub.on(
        'GET',
        r'/library/albums$',
        lambda _r, _m: model(
            'Albums',
            albums=[model('Album', album_id='alb-1', title='Garden', member_count=48)],
            next_cursor=None,
            total=1,
            total_capped=False,
            total_unknown=False,
        ),
    )
    return data
