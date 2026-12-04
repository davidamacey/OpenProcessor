"""A fake of the print routes (``chapters/12_lanes/INTERFACE.md`` section 11) over memory, with real PDFs, for the
evaluation kit's tests: documents laid out as the product serves them, a stored original per photo, and the faults
each row's tests plant (lane EK12)."""

from __future__ import annotations

import calendar
import datetime as dt
import functools
import io
import json
import zipfile
from typing import TYPE_CHECKING, Any

import holidays as holidays_lib
import httpx
import numpy as np
import pytest
from PIL import Image
from test_print_rules import Plan, _real_font, build

from scripts.bench import (
    _print_eval_kit as kit_mod,
    _print_eval_rows_book as rows_book,
    _print_eval_rows_files as rows_files,
    library_eval_prints as kit,
)


if TYPE_CHECKING:
    from pathlib import Path


# ------------------------------------------------------------------ a fake API for the rows

FONT = _real_font()
needs_font = pytest.mark.skipif(
    FONT is None, reason='no TrueType font on this host: pdfium needs one to extract text'
)
PROFILE: dict[str, Any] = {
    'profile_id': 'office', 'title': 'Office', 'description': '', 'kinds': ['book', 'calendar', 'prints', 'collage', 'contact_sheet'], 'standard': 'pdf_x4',
    'bleed_mm': 3 * 25.4 / 72, 'safe_mm': 5.0, 'gutter_mm': 0.0, 'page_size_ids': ['a4'], 'min_pages': 2,
    'max_pages': 20, 'page_step': 1, 'cover_pages': 'none', 'first_page_side': 'any',
    'source_url': None, 'checked_on': None,
}  # fmt: skip
SHOP: dict[str, Any] = {
    **PROFILE, 'profile_id': 'shop', 'title': 'Shop', 'bleed_mm': 0.0, 'safe_mm': 5.0, 'gutter_mm': 6.0,
    'page_size_ids': ['sq'], 'cover_pages': 'first_last', 'first_page_side': 'right',
}  # fmt: skip
BOOK_SHOP: dict[str, Any] = {
    **SHOP, 'profile_id': 'book_shop', 'title': 'Book shop', 'min_pages': 24, 'max_pages': 100, 'page_step': 2,
}  # fmt: skip
PT_MM = (
    25.4 / 72
)  # the rules test's builder draws in points: a 210 x 216 pt trim box inside 3 pt of bleed
PAGE_SIZES = {
    'a4': {'page_size_id': 'a4', 'title': 'A4', 'width_mm': 210 * PT_MM, 'height_mm': 216 * PT_MM},
    'sq': {
        'page_size_id': 'sq',
        'title': 'Square',
        'width_mm': 216 * PT_MM,
        'height_mm': 222 * PT_MM,
    },
}
PRINT_SIZES = [
    {'print_size_id': '4x6', 'title': '4 x 6 in', 'width_mm': 101.6, 'height_mm': 152.4},
    {'print_size_id': '5x7', 'title': '5 x 7 in', 'width_mm': 127.0, 'height_mm': 177.8},
]
MEMORY = {'title': 'Summer in Lisbon', 'chapters': ['Alfama', 'Belem']}


def _birthday_on(birth: dict[str, int], month: int, day: int, year: int) -> bool:
    """29 February is shown on 28 February in a common year."""
    if (birth['month'], birth['day']) == (2, 29) and not calendar.isleap(year):
        return (month, day) == (2, 28)
    return (birth['month'], birth['day']) == (month, day)


def _page(
    number: int,
    role: str,
    texts: list[str],
    image_ids: tuple[str, ...] = (),
    crops: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    return {
        'page_id': f'pg{number}', 'role': role, 'trim_mm': [210.0, 216.0], 'bleed_mm': 1.0, 'safe_mm': 5.0,
        'gutter_mm': 0.0, 'side': 'single',
        'texts': [{'text_id': f't{number}_{i}', 'role': role, 'text': t, 'box_mm': [20, 10, 60, 20]} for i, t in enumerate(texts)],
        'slots': [
            {'slot_id': f's{number}_{i}', 'image_id': image_id, 'ppi': 300.0, 'ppi_level': 'ok',
             'box_mm': [8, 30, 66, 68], 'crop': (crops or {}).get(image_id, [0, 0, 1, 1]), 'fit': 'fill',
             'stale': False}
            for i, image_id in enumerate(image_ids)
        ],
    }  # fmt: skip


PICTURE_PX = (600, 300)  # what the rules test's builder declares for every image it draws


@functools.cache
def _original(image_id: str) -> bytes:
    """The stored original of a fake photo: smooth blobs that differ per id (a shifted or turned cut of it scores low)."""
    seed = int(image_id.removeprefix('img') or 0) + 1
    noise = np.random.default_rng(seed).integers(0, 256, (30, 40, 3), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(noise).resize((800, 600), Image.Resampling.BICUBIC).save(
        out, 'JPEG', quality=95
    )
    return out.getvalue()


def _cut(image_id: str, crop: list[float]) -> Image.Image:
    """The region ``crop`` (fractions) of the fake original, at the pixels the builder's images declare."""
    with Image.open(io.BytesIO(_original(image_id))) as photo:
        w, h = photo.size
        box = (round(crop[0] * w), round(crop[1] * h), round(crop[2] * w), round(crop[3] * h))
        return photo.crop(box).resize(PICTURE_PX, Image.Resampling.LANCZOS)


def _jpeg_of(picture: Image.Image) -> bytes:
    out = io.BytesIO()
    picture.save(out, 'JPEG', quality=95)
    return out.getvalue()


@functools.cache
def _faithful(image_id: str, crop: tuple[float, ...]) -> bytes:
    return _jpeg_of(_cut(image_id, list(crop)))


PRINTS_LIST_MAX = 50  # the maximum of GET {L}/library/prints in contracts/openapi/curation.json


class FakePrints:
    """The routes of INTERFACE section 11 over memory, with real PDFs made by the rules test's builder."""

    def __init__(self, tmp_path: Path, **faults: Any) -> None:
        self.tmp = tmp_path
        self.faults = faults
        self.documents: dict[str, dict[str, Any]] = {}
        self.pdfs: dict[str, Path] = {}
        self.created: list[dict[str, Any]] = []
        self.photos: dict[str, dict[str, Any]] = {
            f'img{i}': {'file_name': f'IMG_{i:04d}.jpg', 'capture': {'taken_local': f'2025-{i % 12 + 1:02d}-{i // 12 + 1:02d}T10:00:00'}, 'near_dup_group_id': None,
                        'width': 4000, 'height': 3000, 'faces': []}
            for i in range(300)
        }  # fmt: skip
        self.photos.update(faults.get('photos', {}))
        for photo in self.photos.values():
            if faults.get('faces'):
                photo['faces'] = [{'box': [0.45, 0.45, 0.55, 0.6]}]
            if 'photo_size' in faults:
                photo['width'], photo['height'] = faults['photo_size']
        self.profile_list = faults.get('profiles', [PROFILE])
        self.country: str | None = 'PT'
        self.rules: dict[str, dict[str, Any]] = {}
        self.exported_revision: dict[str, int] = {}
        self.outputs: dict[str, str] = {}
        self.exports: list[str] = []
        self.people: dict[str, dict[str, Any]] = {
            f'p{n}': {
                'person_id': f'p{n}',
                'name': None,
                'photo_count': 100 - n,
                'birth_date': None,
                'revision': 1,
            }
            for n in range(6)
        }
        for i in range(24):
            self.photos[f'img{i}'].update(
                {'person': 'p0', 'faces': [{'person_id': 'p0', 'box': [0.45, 0.45, 0.55, 0.6]}]}
            )
        self.album_order = [
            f'img{i}' for i in range(299, -1, -1)
        ]  # the album's own order, not the capture order

    @property
    def excluded(self) -> set[str]:
        """The people a created output leaves out: the subjects of the enabled person rules at block or hide."""
        return {
            r['subject']['person_id']
            for r in self.rules.values()
            if r['subject_kind'] == 'person' and r['enabled'] and r['level'] in ('block', 'hide')
        }

    def _decoys(self) -> dict[str, range]:
        """Memories larger than ``m1`` that hold no one (the ``decoys`` fault says how many), by id."""
        return {
            f'd{n}': range(100 + 40 * n, 140 + 40 * n) for n in range(self.faults.get('decoys', 0))
        }

    # -- reads
    def get(self, path: str, **params: Any) -> Any:
        more = self._more_get(path)
        if more is not None:
            return more
        fixed = {
            '/library/prints/profiles': {
                'profiles': self.profile_list, 'default_profile_id': 'office', 'default_page_size_id': 'a4', 'print_sizes': PRINT_SIZES,
                'page_sizes': [{**size, 'width_mm': size['width_mm'] + self.faults.get('size_off', 0.0)}
                               for size in PAGE_SIZES.values()],
            },
            '/library/memories': {
                'memories': [
                    {'memory_id': mid, 'kind': 'event', 'title': MEMORY['title']}
                    for mid in [*self._decoys(), 'm1']
                ],
                'next_cursor': None,
            },
            **{
                f'/library/memories/{mid}': {
                    'title': 'Decoy', 'title_source': 'generated',
                    'chapters': [{'title': 'One', 'photos': [{'image_id': f'img{j}'} for j in photos]}],
                }
                for mid, photos in self._decoys().items()
            },
            '/library/memories/m1': {
                'title': MEMORY['title'], 'title_source': 'generated',
                'chapters': [
                    {'title': t, 'photos': [{'image_id': f'img{j}'} for j in range(12 * i, 12 * i + 12)]}
                    for i, t in enumerate(MEMORY['chapters'])
                ],
            },
            '/library/albums': {'albums': [{'album_id': 'alb', 'title': kit_mod.KIT_ALBUM}], 'next_cursor': None},
            '/library/albums/alb/photos': {
                'photos': [{'image_id': i} for i in self.album_order], 'next_cursor': None
            },
        }  # fmt: skip
        if path == '/library/prints' and params.get('limit', 50) > PRINTS_LIST_MAX:
            raise AssertionError(
                f'422: limit {params["limit"]} above the route maximum {PRINTS_LIST_MAX}'
            )
        if path == '/library/prints':
            return self._prints_page(params)
        if path in fixed:
            return fixed[path]
        if path.startswith('/library/photos/'):
            return self.photos[path.rsplit('/', 1)[1]]
        if path.startswith('/jobs/'):
            return {'status': 'completed'}
        if path.endswith('/output'):
            document = self.documents[path.split('/')[3]]
            warned = [
                {'code': 'low_resolution', 'slot_id': s['slot_id']}
                for p in document['pages']
                for s in p['slots']
            ]
            return {
                'status': 'done',
                'layout_revision': self.exported_revision.get(path.split('/')[3], 1),
                'media': 'zip' if document['kind'] == 'prints' else 'pdf',
                'output_id': self.outputs.get(path.split('/')[3], 'o0'),
                'warnings': warned if self.faults.get('warn_all') else [],
            }
        return self.documents[path.rsplit('/', 1)[1]]

    def _prints_page(self, params: dict[str, Any]) -> dict[str, Any]:
        """``GET {L}/prints`` as the route pages it: by ``after`` (a ``cursor`` is not its name and is ignored), plus the
        ``padding`` fault's extra documents so the list runs past one page."""
        ids = [f'pad{n}' for n in range(self.faults.get('padding', 0))] + list(self.documents)
        start = int(params.get('after') or 0)
        size = int(params.get('limit', PRINTS_LIST_MAX))
        page = ids[start : start + size]
        more = start + size < len(ids)
        return {
            'prints': [{'print_id': p} for p in page],
            'next_cursor': str(start + size) if more else None,
        }

    def post(self, path: str, body: dict[str, Any]) -> Any:
        more = self._more_post(path, body)
        if more is not None:
            return more
        if path == '/library/prints':
            return self.create(body)
        return {'job_id': 'j-export'}

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> httpx.Response:
        special = self._more_request(method, path)
        if special is not None:
            return special
        assert body is not None
        profile = next(p for p in self.profile_list if p['profile_id'] == body['profile_id'])
        # the fake's rule: a selection with fewer photos than the profile's page minimum is too few
        if len(body['source'].get('selection', {}).get('image_ids', [])) < profile['min_pages']:
            if self.faults.get('accept_too_few'):
                self.create(body)
                return httpx.Response(202, json={})
            return httpx.Response(
                422, json={'detail': {'code': self.faults.get('code', 'print_too_few_photos')}}
            )
        return httpx.Response(202, json=self.create(body))

    def get_bytes(self, path: str) -> bytes:
        if path.startswith('/images/') and path.endswith('/file'):
            return _original(path.split('/')[2])
        return self.pdfs[path.split('/')[3]].read_bytes()

    def _picture(self, image_id: str, crop: list[float]) -> bytes:
        """What the export draws in a slot: the cut the layout asked for, unless the fault 'picture' draws another."""
        draw = self.faults.get('picture')
        return _jpeg_of(draw(image_id, crop)) if draw else _faithful(image_id, tuple(crop))

    # -- the documents
    def create(self, body: dict[str, Any]) -> dict[str, str]:
        print_id = f'doc{len(self.documents)}'
        source = body['source']
        self.created.append(source)
        if body['kind'] == 'calendar':
            pages = self._calendar_pages(body['options'])
        elif body['kind'] in ('contact_sheet', 'collage'):
            pages = self._files_pages(body)
        elif body['kind'] == 'prints':
            pages = []
        elif 'memory_id' in source:
            title = self.faults.get('title', MEMORY['title'])
            chapters = [c for c in MEMORY['chapters'] if c != self.faults.get('drop_chapter')]
            pages = [_page(1, 'title', [title])] + [
                _page(2 + i, 'chapter', [c], tuple(f'img{j}' for j in range(12 * i, 12 * i + 12)))
                for i, c in enumerate(chapters)
            ]
        else:
            ids = self._source_ids(source)
            if self.faults.get('shuffle'):
                ids = ids[::-1]
            crops = self.faults.get('crops')
            pages = [
                _page(1 + i, 'photos', [], (image_id,), crops)
                for i, image_id in enumerate(ids[: self.faults.get('pages', 6)])
            ]
            for slot in (s for p in pages for s in p['slots']):
                slot['ppi'] = self.faults.get('served_ppi', 300.0)
                slot['ppi_level'] = self.faults.get('level', 'ok')
        profile = next(p for p in self.profile_list if p['profile_id'] == body['profile_id'])
        pages = self._by_profile(pages, profile)
        if body['kind'] == 'prints':
            pages = self._prints_pages(body)
        document = {'print_id': print_id, 'kind': body['kind'], 'revision': 1, 'pages': pages}
        self.documents[print_id] = document
        texts = tuple(tuple(t['text'] for t in p['texts']) for p in pages)
        pictures = [
            tuple(self._picture(s['image_id'], s['crop']) for s in p['slots'] if s.get('image_id'))
            for p in pages
        ]
        if self.faults.get('drop_picture'):
            pictures[-1] = pictures[-1][:-1]
        plan = Plan(
            real_font=FONT,
            pages=texts,
            bleed=profile['bleed_mm'] > 0,
            pictures=tuple(pictures),
            **self.faults.get('pdf', {}),
        )
        if body['kind'] == 'prints':
            path = self.tmp / f'{print_id}.zip'
            self._zip_of(body, path)
        else:
            path = build(self.tmp, plan, f'{print_id}.pdf')
        self.pdfs[print_id] = path
        return {'print_id': print_id, 'job_id': f'j-{print_id}'}

    # -- people, settings, calendars, exclusions (the rows calendar and eligibility)
    def _more_get(self, path: str) -> Any:
        if path == '/library/exclusions':
            return {'rules': list(self.rules.values())}
        if path == '/library/settings':
            return {'holiday_country': self.country, 'revision': 1}
        if path == '/library/people':
            return {
                'people': [
                    {'person_id': p, 'photo_count': c['photo_count']}
                    for p, c in self.people.items()
                ],
                'next_cursor': None,
            }
        if path.startswith('/library/people/'):
            return self.people[path.rsplit('/', 1)[1]]
        if (
            path.startswith('/library/prints/')
            and path.count('/') == 3
            and path.rsplit('/', 1)[1] in self.documents
        ):
            return self._served(self.documents[path.rsplit('/', 1)[1]])
        return None

    def _served(self, document: dict[str, Any]) -> dict[str, Any]:
        """The document as the product serves it: a slot of an excluded person is stale (the fault 'no_stale' skips that)."""
        if not self.excluded or self.faults.get('no_stale'):
            return document
        pages = [
            {
                **p,
                'slots': [
                    {**s, 'stale': self.photos[s['image_id']].get('person') in self.excluded}
                    for s in p['slots']
                ],
            }
            for p in document['pages']
        ]
        return {**document, 'pages': pages}

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/library/settings':
            if set(body) <= {'expected_revision'}:
                raise AssertionError('422: an empty settings patch is refused')
            self.country = body.get('holiday_country', self.country)
            return {}
        self.people[path.rsplit('/', 1)[1]].update(
            {k: v for k, v in body.items() if k != 'expected_revision'}
        )
        return self.people[path.rsplit('/', 1)[1]]

    def _more_post(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/library/exclusions':
            rule = {**body, 'rule_id': f'r{len(self.rules) + 1}', 'enabled': True}
            self.rules[rule['rule_id']] = rule
            return {'rule': rule, 'sweep_job_id': None}
        if path.endswith('/relayout'):
            if not self.faults.get('relayout_keeps'):
                document = self.documents[path.split('/')[3]]
                document['revision'] += 1
                for page in document['pages']:
                    page['slots'] = [
                        s
                        for s in page['slots']
                        if self.photos[s['image_id']].get('person') not in self.excluded
                    ]
            return {'id': 'j-relayout'}
        if path.endswith('/export'):
            self.outputs[path.split('/')[3]] = f'o{len(self.outputs) + 1}{len(self.exports)}'
            self.exported_revision[path.split('/')[3]] = self.documents[path.split('/')[3]][
                'revision'
            ]
            self.exports.append(path)
            return {'job_id': 'j-export'}
        return None

    def _more_request(self, method: str, path: str) -> httpx.Response | None:
        if method == 'DELETE' and path.startswith('/library/exclusions/'):
            self.rules.pop(path.rsplit('/', 1)[1])
            return httpx.Response(200, json={}, request=httpx.Request(method, path))
        document = self.documents.get(path.split('/')[3]) if path.count('/') >= 3 else None
        stale = (
            bool(self.excluded)
            and not self.faults.get('no_stale')
            and document is not None
            and any(
                self.photos[s['image_id']].get('person') in self.excluded
                for p in document['pages']
                for s in p['slots']
            )
        )
        if path.endswith('/export') and stale and not self.faults.get('export_goes_through'):
            return httpx.Response(
                422, json={'detail': {'code': 'print_stale_slots', 'pages': ['pg1']}}
            )
        if path.endswith('/export'):
            return httpx.Response(202, json=self._more_post(path, {}))
        if path.endswith('/output/file') and stale and not self.faults.get('file_served'):
            code = 'print_output_swept' if self.faults.get('file_swept') else 'print_output_stale'
            return httpx.Response(410, json={'detail': {'code': code}})
        if path.endswith('/output/file'):
            return httpx.Response(200, content=b'a file')
        return None

    def _calendar_pages(self, options: dict[str, Any]) -> list[dict[str, Any]]:
        """A cover and twelve month pages with the grid, holidays, birthdays and the month's photo, as the layout serves them."""
        year, first = options['year'], options['start_month']
        firstweekday = (
            calendar.MONDAY
            if self.faults.get('grid_off')
            else {'monday': 0, 'sunday': 6}[options['week_starts']]
        )
        pages = [_page(0, 'cover', ['A year'])]
        for i in range(12):
            month, page_year = (first - 1 + i) % 12 + 1, year + (first - 1 + i) // 12
            texts: list[dict[str, Any]] = [
                {
                    'text_id': f'm{i}',
                    'role': 'month',
                    'text': f'{calendar.month_name[month]} {page_year}',
                    'box_mm': [8, 5, 60, 12],
                }
            ]
            names: Any = (
                holidays_lib.country_holidays(
                    self.country, years=page_year, observed=False, language='en_US'
                )
                if self.country
                else {}
            )
            for r, week in enumerate(
                calendar.Calendar(firstweekday).monthdayscalendar(page_year, month)
            ):
                for c, day in enumerate(week):
                    if not day:
                        continue
                    x0, y0 = 8 + c * 9, 30 + r * 7
                    texts.append(
                        {
                            'text_id': f'd{i}_{day}',
                            'role': 'day',
                            'text': str(day),
                            'box_mm': [x0, y0, x0 + 4, y0 + 3],
                        }
                    )
                    if options['holidays'] and not self.faults.get('no_holidays'):
                        texts.extend(
                            {
                                'text_id': f'h{i}_{day}',
                                'role': 'holiday',
                                'text': name,
                                'box_mm': [x0, y0 + 3, x0 + 8, y0 + 6],
                            }
                            for name in names.get_list(dt.date(page_year, month, day))
                        )
                    if (
                        options['birthdays'] or self.faults.get('birthdays_when_off')
                    ) and not self.faults.get('no_birthdays'):
                        for person in self.people.values():
                            birth = person.get('birth_date')
                            if birth and _birthday_on(birth, month, day, page_year):
                                texts.append(
                                    {
                                        'text_id': f'b{i}_{day}',
                                        'role': 'birthday',
                                        'text': person['name'].split()[0],
                                        'box_mm': [x0, y0 + 3, x0 + 8, y0 + 6],
                                    }
                                )
            wanted = month if not self.faults.get('wrong_month_photo') else month % 12 + 1
            image_id = next(
                i2
                for i2, ph in self.photos.items()
                if int(ph['capture']['taken_local'][5:7]) == wanted
            )
            page = _page(1 + i, 'month', [], (image_id,))
            page['texts'] = texts
            pages.append(page)
        return pages

    # -- print files and sheets (the rows prints and sheets)
    def _files_pages(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Contact-sheet pages (20 photos each, their file names and dates) or the collage's one page of tiles."""
        ids = self._source_ids(body['source'])
        if body['kind'] == 'contact_sheet':
            ids = [
                i for n, i in enumerate(ids) if not (self.faults.get('sheet_missing') and n == 5)
            ]
            if self.faults.get('sheet_unordered'):
                ids[3], ids[4] = ids[4], ids[3]
            pages = []
            for p in range(0, len(ids), 20):
                page = _page(p // 20 + 1, 'sheet', [], tuple(ids[p : p + 20]))
                page['texts'] = [
                    {'text_id': f'f{n}', 'role': role, 'text': text, 'box_mm': [5, 5, 20, 8]}
                    for n, image_id in enumerate(ids[p : p + 20])
                    for role, text in (
                        ('file_name', self.photos[image_id]['file_name']),
                        ('date', '' if self.faults.get('no_dates') else '1 January 2025'),
                    )
                ]
                pages.append(page)
            return pages
        crop_loss = 0.15 if self.faults.get('collage_crop') else 0.0
        tiles = 12 if self.faults.get('collage_gap') else 20
        width, height = 16.02, 12.015 * (1 - crop_loss)
        page = _page(1, 'photos', [], tuple(ids[:tiles]))
        for n, slot in enumerate(page['slots']):
            x0, y0 = 5 + (n % 4) * width, 5 + (n // 4) * height
            slot['box_mm'] = [x0, y0, x0 + width, y0 + height]
            slot['crop'] = [0, 0, 1, 1 - crop_loss]
        return [page]

    def _prints_pages(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """One page per photo and size, cut to the size; the ``own_pixels`` faults crop the first photo's first size
        to 80 percent of its 300 ppi pixels (served ``soft``, or ``ok`` with ``own_pixels_unwarned``)."""
        sizes = [s for s in PRINT_SIZES if s['print_size_id'] in body['options']['size_ids']]
        pages: list[dict[str, Any]] = []
        for n, image_id in enumerate(body['source']['selection']['image_ids']):
            for m, size in enumerate(sizes):
                page = _page(len(pages) + 1, 'photos', [], (image_id,))
                page['trim_mm'] = [size['width_mm'], size['height_mm']]
                page['bleed_mm'], page['safe_mm'] = 0.0, 0.0
                if (n, m) == (0, 0) and self._own_pixels():
                    photo = self.photos[image_id]
                    long_side, short_side = (
                        round(v * 0.8) for v in rows_files.expected_pixels(size)
                    )
                    [slot] = page['slots']
                    slot['crop'] = [0, 0, long_side / photo['width'], short_side / photo['height']]
                    slot['ppi'] = 240.0
                    slot['ppi_level'] = 'ok' if self.faults.get('own_pixels_unwarned') else 'soft'
                pages.append(page)
        return pages

    def _own_pixels(self) -> bool:
        return bool(self.faults.get('own_pixels') or self.faults.get('own_pixels_unwarned'))

    def _zip_of(self, body: dict[str, Any], path: Path) -> None:
        """A zip with one JPEG per photo and size at the 300 ppi pixel counts and the pack's manifest (a fault shortens,
        resizes or drops one, or writes the first at its crop's own pixels)."""
        sizes = [s for s in PRINT_SIZES if s['print_size_id'] in body['options']['size_ids']]
        entries = []
        with zipfile.ZipFile(path, 'w') as pack:
            for n, image_id in enumerate(body['source']['selection']['image_ids']):
                for m, size in enumerate(sizes):
                    if self.faults.get('zip_short') and (n, m) == (0, 0):
                        continue
                    long_side, short_side = rows_files.expected_pixels(size)
                    if (n, m) == (0, 0) and self._own_pixels():
                        long_side, short_side = round(long_side * 0.8), round(short_side * 0.8)
                    off = 10 if self.faults.get('wrong_pixels') else 0
                    out = io.BytesIO()
                    Image.new('RGB', (long_side + off, short_side), 'white').save(out, 'JPEG')
                    name = f'{image_id}_{size["print_size_id"]}.jpg'
                    pack.writestr(name, out.getvalue())
                    entries.append(
                        {'image_id': image_id, 'name': name, 'size': size['print_size_id']}
                    )
            pack.writestr('manifest.json', json.dumps({'files': entries}))

    def _by_profile(
        self, pages: list[dict[str, Any]], profile: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Covers, the first page's side, the gutter and the page size the profile asks (each fault of the fake undoes one)."""
        if profile['cover_pages'] == 'first_last' and not self.faults.get('no_covers'):
            pages = [_page(0, 'cover', ['A cover']), *pages, _page(99, 'back', [])]
        size = PAGE_SIZES[profile['page_size_ids'][0]]
        inner = 0
        for page in pages:
            page['trim_mm'] = [size['width_mm'], size['height_mm']]
            page['safe_mm'] = profile['safe_mm']
            if page['role'] in (
                'cover',
                'back',
            ):  # the product serves covers as one sheet: no side, no gutter
                page['gutter_mm'], page['side'] = 0.0, 'single'
                continue
            page['gutter_mm'] = profile['gutter_mm']
            if profile['first_page_side'] == 'right':
                page['side'] = (
                    'right' if (inner % 2 == 0) != bool(self.faults.get('bad_sides')) else 'left'
                )
            inner += 1
        if self.faults.get('text_in_gutter'):
            pages[0]['texts'] = [
                {'text_id': 'g', 'role': 'title', 'text': 'x', 'box_mm': [0, 10, 8, 20]}
            ]
        return pages

    def _source_ids(self, source: dict[str, Any]) -> list[str]:
        if 'album_id' in source:
            return list(self.album_order)
        if 'selection' in source:
            return sorted(
                source['selection']['image_ids'],
                key=lambda i: self.photos[i]['capture']['taken_local'],
            )
        return sorted(self.photos, key=lambda i: self.photos[i]['capture']['taken_local'])


def _args(tmp_path: Path, **over: Any) -> Any:
    from types import SimpleNamespace

    base = {
        'project': 'prj',
        'work': tmp_path,
        'derived_root': None,
        'prepare': False,
        'score': False,
    }
    return SimpleNamespace(**{**base, **over})


def _kit(tmp_path: Path, **faults: Any) -> tuple[kit_mod.Kit, FakePrints]:
    api = FakePrints(tmp_path / 'fake', **faults)
    api.tmp.mkdir(parents=True, exist_ok=True)
    (tmp_path / 'plan.json').write_text(
        json.dumps({'year': 2025, 'album_files': [], 'birth_dates': []})
    )
    return kit_mod.Kit(api, _args(tmp_path)), api


def _by_bar(rows: list[dict[str, Any]]) -> dict[str, str]:
    return {r['bar']: r['verdict'] for r in rows}


def _calendar_kit(tmp_path: Path, **faults: Any) -> tuple[kit_mod.Kit, FakePrints]:
    """A kit whose plan holds the five birth dates."""
    k, api = _kit(tmp_path, **faults)
    plan = {'year': 2025, 'album_files': [], 'birth_dates': [list(d) for d in kit.BIRTH_DATES]}
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    return k, api


def _by(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r['bar']: r for r in rows}


def _made(tmp_path: Path, **faults: Any) -> tuple[kit_mod.Kit, FakePrints]:
    """A kit that has made the three source books (the documents the rows below read)."""
    k, api = _kit(tmp_path, **faults)
    rows_book.row_book_sources(k)
    return k, api
