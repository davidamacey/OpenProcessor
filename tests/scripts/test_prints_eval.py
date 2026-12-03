"""The print outputs' evaluation kit (``scripts/bench/library_eval_prints.py``): its pre-registered bars, its
preparation and every row against a fake API (lane EK12)."""

from __future__ import annotations

import calendar
import datetime as dt
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import holidays as holidays_lib
import httpx
import pytest
from PIL import Image
from test_print_rules import Plan, _real_font, build

from scripts.bench import (
    _print_eval_geometry as geo,
    _print_eval_kit as kit_mod,
    _print_eval_rows_book as rows_book,
    _print_eval_rows_calendar as rows_calendar,
    _print_eval_rows_eligibility as rows_eligibility,
    _print_eval_rows_files as rows_files,
    _print_eval_rows_layout as rows_layout,
    _print_eval_vision as vision,
    _print_rules as pr,
    library_eval_memories as mem,
    library_eval_prints as kit,
)
from scripts.bench._eval_api import EXIT_PRECONDITION, exit_code


# ------------------------------------------------------------------ the bars, fixed before any row runs


def test_every_bar_is_registered_once_and_frozen() -> None:
    assert len(kit_mod.BARS) == len(kit_mod._BARS)
    with pytest.raises(TypeError):
        kit_mod.BARS['x'] = None  # type: ignore[index]


def test_the_chapters_bars_are_the_registered_ones() -> None:
    bars = kit_mod.BARS
    faces = bars['faces_cut']
    assert (faces.point, faces.bound, faces.side, faces.min_photos) == (0.0, 0.01, 'upper', 300)
    good = bars['vision_pages_good']
    assert (good.point, good.side) == (0.90, 'lower')
    for name in (
        'book_pdf_rules',
        'resolution_mismatch',
        'calendar_grid',
        'prints_tags',
        'sheets_contact',
    ):
        assert (bars[name].point, bars[name].side) == (0.0, 'upper')


def test_a_zero_bar_passes_on_zero_and_fails_on_one() -> None:
    assert kit_mod.verdict('book_pdf_rules', 0, 3)['verdict'] == 'pass'
    assert kit_mod.verdict('book_pdf_rules', 1, 3)['verdict'] == 'fail'
    assert kit_mod.verdict('book_pdf_rules', 0, 2)['verdict'] == 'too_few'


def test_a_not_measured_row_does_not_fail_the_run() -> None:
    assert exit_code([kit_mod.not_measured('book_disk_ladder_left', 'no --derived-root')]) == 0


# ------------------------------------------------------------------ the preparation


def _manifest(photos: int, series: int = 40) -> dict[str, Any]:
    return {
        'photos': [{'file': f'{i:06d}.jpg', 'series': i % series} for i in range(photos)],
    }


def test_the_plan_fixes_the_album_year_and_birth_dates() -> None:
    plan = kit.plan_of(_manifest(900), seed=7)
    assert len(plan['album_files']) == 300 == len(set(plan['album_files']))
    assert plan['album_files'] == kit.plan_of(_manifest(900), seed=7)['album_files']
    assert plan['album_files'] != kit.plan_of(_manifest(900), seed=8)['album_files']
    assert plan['year'] in {2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026}
    assert len(plan['birth_dates']) == 5
    assert [2, 29] in [d[:2] for d in plan['birth_dates']]


def test_a_library_below_the_album_size_refuses_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        kit.plan_of(_manifest(299), seed=0)
    assert stop.value.code == EXIT_PRECONDITION
    assert '300' in capsys.readouterr().err


def test_prepare_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_prepare(argv: list[str]) -> int:
        calls.append(argv)
        library = Path(argv[argv.index('--work') + 1])
        library.mkdir(parents=True)
        (library / 'manifest.json').write_text(json.dumps(_manifest(400)))
        return 0

    monkeypatch.setattr(mem, 'main', fake_prepare)
    args = kit.build_parser().parse_args(
        ['--prepare', '--work', str(tmp_path), '--commons', 'c', '--utility', 'u', '--fill', 'f',
         '--fill-annotations', 'a', '--references', 'r.json']
    )  # fmt: skip
    assert kit.prepare(args) == 0
    assert calls[0][calls[0].index('--references') + 1] == 'r.json'
    first = (tmp_path / 'plan.json').read_text()
    assert kit.prepare(args) == 0
    assert len(calls) == 1
    assert (tmp_path / 'plan.json').read_text() == first


def test_prepare_without_references_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ['--prepare', '--work', str(tmp_path), '--commons', 'c', '--utility', 'u', '--fill', 'f',
            '--fill-annotations', 'a']  # fmt: skip
    with pytest.raises(SystemExit):
        kit.main(argv)
    assert (
        '--prepare needs --commons, --utility, --fill, --fill-annotations, --work and --references'
        in capsys.readouterr().err
    )


def test_prepare_passes_the_memories_kits_failure_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mem, 'main', lambda argv: 3)
    args = kit.build_parser().parse_args(
        ['--prepare', '--work', str(tmp_path), '--commons', 'c', '--utility', 'u', '--fill', 'f',
         '--fill-annotations', 'a', '--references', 'r.json']
    )  # fmt: skip
    assert kit.prepare(args) == 3
    assert not (tmp_path / 'plan.json').exists()


# ------------------------------------------------------------------ small helpers


def test_a_text_cut_to_its_box_still_matches_its_source() -> None:
    assert kit_mod.text_matches('Summer in Lisbon', 'Summer in Lisbon')
    assert kit_mod.text_matches('Summer in Lis…', 'Summer in Lisbon')
    assert not kit_mod.text_matches('Winter in Lis…', 'Summer in Lisbon')
    assert not kit_mod.text_matches('Summer', 'Summer in Lisbon')


def test_the_page_range_follows_min_max_and_step() -> None:
    profile = {'min_pages': 24, 'max_pages': 100, 'page_step': 2}
    assert kit_mod.in_page_range(24, profile)
    assert kit_mod.in_page_range(100, profile)
    assert not kit_mod.in_page_range(25, profile)
    assert not kit_mod.in_page_range(22, profile)
    assert not kit_mod.in_page_range(102, profile)


@pytest.mark.parametrize(
    ('body', 'code'),
    [
        ({'code': 'print_too_few_photos'}, 'print_too_few_photos'),
        ({'detail': {'code': 'print_stale_slots', 'pages': ['a']}}, 'print_stale_slots'),
        ({'detail': 'print_too_large: more than 1,000 pages'}, 'print_too_large'),
        ({'detail': 'nothing'}, ''),
    ],
)
def test_an_error_code_is_read_from_the_body(body: dict[str, Any], code: str) -> None:
    assert kit_mod.error_code(httpx.Response(422, json=body)) == code


def test_the_disk_check_finds_a_ladder_crop_left_and_an_earlier_crop_changed(
    tmp_path: Path,
) -> None:
    from src.domain.derived_keys import variant

    root = tmp_path / 'derived'
    root.mkdir()
    (root / f'{"a" * 16}_{variant(0.0, 0, 2151)}.jpg').write_bytes(b'slideshow')
    before = kit_mod.derived_listing(root)
    ladder = root / f'{"b" * 16}_{variant(0.0, 0, 3000)}.jpg'
    ladder.write_bytes(b'print crop')
    assert kit_mod.disk_findings(before, kit_mod.derived_listing(root)) == ([ladder.name], [])
    ladder.unlink()
    assert kit_mod.disk_findings(before, kit_mod.derived_listing(root)) == ([], [])
    (root / f'{"a" * 16}_{variant(0.0, 0, 2151)}.jpg').write_bytes(b'changed slideshow')
    assert kit_mod.disk_findings(before, kit_mod.derived_listing(root))[1] != []


def test_a_slideshow_size_is_not_a_rung_of_the_ladder() -> None:
    assert 2151 not in kit_mod.PRINT_LADDER
    assert len(kit_mod.ladder_variants()) == len(kit_mod.PRINT_LADDER)


def test_ordered_photos_are_a_subsequence_of_the_source() -> None:
    assert rows_book.in_order(['b', 'd'], ['a', 'b', 'c', 'd'])
    assert not rows_book.in_order(['d', 'b'], ['a', 'b', 'c', 'd'])
    assert not rows_book.in_order(['x'], ['a'])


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
FEWEST_PHOTOS = 4  # the fake's minimum for a selection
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
        self.excluded: set[str] = set()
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
                'memories': [{'memory_id': 'm1', 'kind': 'event', 'title': MEMORY['title']}],
                'next_cursor': None,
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
            '/library/prints': {'prints': [{'print_id': p} for p in self.documents], 'next_cursor': None},
        }  # fmt: skip
        if path == '/library/prints' and params.get('limit', 50) > PRINTS_LIST_MAX:
            raise AssertionError(
                f'422: limit {params["limit"]} above the route maximum {PRINTS_LIST_MAX}'
            )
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
                'media': 'zip' if document['kind'] == 'prints' else 'pdf',
                'output_id': self.outputs.get(path.split('/')[3], 'o0'),
                'warnings': warned if self.faults.get('warn_all') else [],
            }
        return self.documents[path.rsplit('/', 1)[1]]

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
        if len(body['source'].get('selection', {}).get('image_ids', [])) < FEWEST_PHOTOS:
            if self.faults.get('accept_too_few'):
                self.create(body)
                return httpx.Response(202, json={})
            return httpx.Response(
                422, json={'detail': {'code': self.faults.get('code', 'print_too_few_photos')}}
            )
        return httpx.Response(202, json=self.create(body))

    def get_bytes(self, path: str) -> bytes:
        return self.pdfs[path.split('/')[3]].read_bytes()

    # -- the documents
    def create(self, body: dict[str, Any]) -> dict[str, str]:
        print_id = f'doc{len(self.documents)}'
        source = body['source']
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
        document = {'print_id': print_id, 'kind': body['kind'], 'pages': pages}
        self.documents[print_id] = document
        texts = tuple(tuple(t['text'] for t in p['texts']) for p in pages)
        plan = Plan(
            real_font=FONT, pages=texts, bleed=profile['bleed_mm'] > 0, **self.faults.get('pdf', {})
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
            self.excluded.add(body['subject']['person_id'])
            return {'sweep_job_id': None}
        if path.endswith('/relayout'):
            if not self.faults.get('relayout_keeps'):
                self.excluded_dropped = True
                document = self.documents[path.split('/')[3]]
                for page in document['pages']:
                    page['slots'] = [
                        s
                        for s in page['slots']
                        if self.photos[s['image_id']].get('person') not in self.excluded
                    ]
            return {'id': 'j-relayout'}
        if path.endswith('/export'):
            self.outputs[path.split('/')[3]] = f'o{len(self.outputs) + 1}{len(self.exports)}'
            self.exports.append(path)
            return {'job_id': 'j-export'}
        return None

    def _more_request(self, method: str, path: str) -> httpx.Response | None:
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
            return httpx.Response(410, json={'detail': {'code': 'print_output_stale'}})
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

    def _zip_of(self, body: dict[str, Any], path: Path) -> None:
        """A zip with one JPEG per photo and size, at the 300 ppi pixel counts (a fault shortens, resizes or drops one)."""
        sizes = [s for s in PRINT_SIZES if s['print_size_id'] in body['options']['size_ids']]
        with zipfile.ZipFile(path, 'w') as pack:
            for n, image_id in enumerate(body['source']['selection']['image_ids']):
                for size in sizes:
                    if self.faults.get('zip_short') and (n, size['print_size_id']) == (
                        0,
                        sizes[0]['print_size_id'],
                    ):
                        continue
                    long_side, short_side = rows_files.expected_pixels(size)
                    off = 10 if self.faults.get('wrong_pixels') else 0
                    out = io.BytesIO()
                    Image.new('RGB', (long_side + off, short_side), 'white').save(out, 'JPEG')
                    pack.writestr(f'{image_id}_{size["print_size_id"]}.jpg', out.getvalue())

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
        'crops': None,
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


# ------------------------------------------------------------------ the row book


@needs_font
def test_a_good_book_has_no_finding_on_any_book_bar(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows = rows_book.row_book(k)
    assert [r['k'] for r in rows[:3]] == [0, 0, 0]
    # one memory in the fake: the registered bars need three before they judge
    assert _by_bar(rows)['book_pdf_rules'] == 'too_few'


@needs_font
@pytest.mark.parametrize(
    ('faults', 'bar'),
    [
        ({'pdf': {'embed_font': False}}, 'book_pdf_rules'),
        ({'pdf': {'standard': 'pdf_plain'}}, 'book_pdf_rules'),
        ({'drop_chapter': 'Belem'}, 'book_titles'),
        ({'title': 'Another title'}, 'book_titles'),
    ],
)
def test_a_planted_fault_is_counted_by_its_bar(
    tmp_path: Path, faults: dict[str, Any], bar: str
) -> None:
    k, _api = _kit(tmp_path, **faults)
    row = next(r for r in rows_book.row_book(k) if r['bar'] == bar)
    assert row['k'] == 1


@needs_font
def test_a_book_outside_the_profiles_page_range_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    k, _api = _kit(tmp_path)
    monkeypatch.setitem(PROFILE, 'min_pages', 6)
    row = next(r for r in rows_book.row_book(k) if r['bar'] == 'book_page_range')
    assert row['k'] == 1


@needs_font
def test_the_disk_bars_are_not_measured_without_a_derived_root(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows = {r['bar']: r for r in rows_book.row_book(k)}
    assert rows['book_disk_ladder_left']['verdict'] == 'not_measured'


@needs_font
def test_a_ladder_crop_left_after_the_export_fails_the_disk_bar(tmp_path: Path) -> None:
    from src.domain.derived_keys import variant

    derived = tmp_path / 'derived'
    derived.mkdir()
    k, api = _kit(tmp_path)
    k.derived = derived
    original = api.create

    def create_and_leave_a_crop(body: dict[str, Any]) -> dict[str, str]:
        (derived / f'{"c" * 16}_{variant(0.0, 0, 3000)}.jpg').write_bytes(b'left behind')
        return original(body)

    api.create = create_and_leave_a_crop  # type: ignore[method-assign]
    rows = {r['bar']: r for r in rows_book.row_book(k)}
    assert rows['book_disk_ladder_left']['k'] == 1
    assert rows['book_disk_earlier_changed']['k'] == 0


@needs_font
def test_every_exported_book_is_recorded_for_the_rows_that_read_outputs(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    [case] = k.cases.all()
    assert (case.row, case.kind, case.media) == ('book', 'book', 'pdf')
    assert Path(case.file).is_file()


# ------------------------------------------------------------------ the row book_sources


@needs_font
def test_books_from_an_album_a_range_and_a_selection_pass(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    result = {r['bar']: r for r in rows_book.row_book_sources(k)}
    assert [
        result[b]['k']
        for b in ('sources_pdf_rules', 'sources_near_copies', 'sources_order', 'sources_too_few')
    ] == [0, 0, 0, 0]
    assert result['sources_pdf_rules']['verdict'] == 'pass'


@needs_font
def test_a_book_out_of_the_sources_order_is_counted(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path, shuffle=True)
    row = next(r for r in rows_book.row_book_sources(k) if r['bar'] == 'sources_order')
    assert row['k'] == 3


@needs_font
def test_two_photos_of_one_near_copy_stack_in_a_book_are_counted(tmp_path: Path) -> None:
    stack = {
        'near_dup_group_id': 'g1',
        'capture': {'taken_local': '2025-01-01T10:00:00'},
        'width': 1,
        'height': 1,
        'faces': [],
    }
    k, _api = _kit(tmp_path, photos={'img299': stack, 'img298': dict(stack)})
    row = next(r for r in rows_book.row_book_sources(k) if r['bar'] == 'sources_near_copies')
    assert row['k'] >= 1


@needs_font
def test_a_source_below_the_minimum_is_refused_with_its_code_and_no_document(
    tmp_path: Path,
) -> None:
    k, api = _kit(tmp_path)
    assert rows_book.too_few_refused(k, k.album()[1])
    assert len(api.documents) == 0


@needs_font
def test_a_too_small_source_that_is_accepted_fails_the_refusal_bar(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path, accept_too_few=True)
    row = next(r for r in rows_book.row_book_sources(k) if r['bar'] == 'sources_too_few')
    assert row['k'] == 1


@needs_font
def test_a_refusal_with_another_code_does_not_count_as_the_too_few_refusal(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path, code='print_source_empty')
    assert not rows_book.too_few_refused(k, k.album()[1])


# ------------------------------------------------------------------ the faces on a page


def _geo_page(**over: Any) -> dict[str, Any]:
    page: dict[str, Any] = {
        'trim_mm': [210.0, 216.0],
        'bleed_mm': 3.0,
        'safe_mm': 10.0,
        'gutter_mm': 6.0,
        'side': 'single',
        'texts': [],
    }
    page.update(over)
    return page


def _slot(box: list[float], crop: list[float] | None = None, fit: str = 'fill') -> dict[str, Any]:
    return {'box_mm': box, 'crop': crop or [0.0, 0.0, 1.0, 1.0], 'fit': fit}


# a face that, grown for hair (0.4 of its height up) and 0.2 of its width to each side, stays well inside
FACE = [0.45, 0.45, 0.55, 0.6]
SLOT = [20.0, 20.0, 190.0, 190.0]


def test_a_face_in_the_middle_of_a_slot_is_not_cut() -> None:
    assert geo.cut_reasons(FACE, _slot(SLOT), _geo_page(), 1.0) == []


def test_the_face_is_grown_before_it_is_tested() -> None:
    # the stored box is inside the crop (it starts at 0.32 of a crop that starts at 0.3), its grown box is not
    crop = [0.0, 0.3, 1.0, 1.0]
    near_top = [0.45, 0.32, 0.55, 0.42]
    assert geo.cut_reasons(near_top, _slot(SLOT, crop), _geo_page(), 1.0) == ['slot_edge']
    lower = [0.45, 0.45, 0.55, 0.55]
    assert geo.cut_reasons(lower, _slot(SLOT, crop), _geo_page(), 1.0) == []


def test_a_face_outside_the_crop_is_cut_by_the_slot_edge() -> None:
    crop = [0.0, 0.0, 0.5, 1.0]  # the face straddles the crop's right edge
    small = [20.0, 20.0, 100.0, 100.0]
    assert geo.cut_reasons(FACE, _slot(small, crop), _geo_page(), 1.0) == ['slot_edge']


def test_a_face_in_the_bleed_is_cut() -> None:
    slot = _slot([-3.0, -3.0, 213.0, 100.0])  # a full-bleed slot: its top 3 mm are trimmed away
    face = [0.45, 0.0, 0.55, 0.05]
    assert 'bleed' in geo.cut_reasons(face, slot, _geo_page(), 1.0)


def test_a_face_under_the_gutter_is_cut_on_the_inner_side_only() -> None:
    slot = _slot([100.0, 20.0, 210.0, 120.0])
    face = [
        0.9,
        0.4,
        0.98,
        0.6,
    ]  # the right edge of the slot, past the gutter band of a left page (from 204 mm)
    assert 'gutter' in geo.cut_reasons(face, slot, _geo_page(side='left'), 1.0)
    assert 'gutter' not in geo.cut_reasons(face, slot, _geo_page(side='right'), 1.0)


def test_a_face_outside_the_safe_area_but_inside_the_page_is_cut() -> None:
    slot = _slot([0.0, 0.0, 210.0, 216.0])
    face = [0.45, 0.4, 0.55, 0.5]
    assert geo.cut_reasons(face, slot, _geo_page(), 1.0) == []
    near_edge = [0.01, 0.4, 0.05, 0.5]
    assert geo.cut_reasons(near_edge, slot, _geo_page(), 1.0) == ['safe_area']


def test_a_text_box_over_a_face_cuts_it_and_an_empty_text_does_not() -> None:
    placed = geo.placed_face(FACE, _slot(SLOT), 1.0)
    box = [placed[0], placed[1], placed[2], placed[3]]
    assert geo.cut_reasons(
        FACE, _slot(SLOT), _geo_page(texts=[{'box_mm': box, 'text': 'Lisbon'}]), 1.0
    ) == ['text']
    assert (
        geo.cut_reasons(FACE, _slot(SLOT), _geo_page(texts=[{'box_mm': box, 'text': ''}]), 1.0)
        == []
    )


def test_a_photo_set_whole_places_its_face_by_the_photo_not_the_crop() -> None:
    slot = _slot(
        [20.0, 20.0, 190.0, 100.0], fit='whole'
    )  # a wide box, a square photo: 80 mm square, centred
    placed = geo.placed_face(FACE, slot, 1.0)
    assert placed[0] == pytest.approx(20.0 + (170.0 - 80.0) / 2 + 0.43 * 80.0)
    assert placed[3] == pytest.approx(20.0 + 0.6 * 80.0)
    assert geo.cut_reasons(FACE, slot, _geo_page(), 1.0) == []


# ------------------------------------------------------------------ the rows faces, resolution and profiles


def _made(tmp_path: Path, **faults: Any) -> tuple[kit_mod.Kit, FakePrints]:
    """A kit that has made the three source books (the documents the rows below read)."""
    k, api = _kit(tmp_path, **faults)
    rows_book.row_book_sources(k)
    return k, api


@needs_font
def test_faces_placed_clear_of_every_edge_are_not_cut(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, faces=True)
    [row] = rows_layout.row_faces(k)
    assert (row['k'], row['n']) == (0, 18)


@needs_font
def test_a_face_the_crop_cuts_is_counted_once_per_placement(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, faces=True, crops={'img299': [0.0, 0.0, 0.5, 1.0]})
    [row] = rows_layout.row_faces(k)
    assert row['k'] == 1


def test_the_rows_that_read_outputs_stop_without_any(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, _api = _kit(tmp_path)
    with pytest.raises(SystemExit) as stop:
        rows_layout.row_faces(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert 'no outputs recorded' in capsys.readouterr().err


@needs_font
def test_a_served_ppi_that_the_pdf_confirms_passes(tmp_path: Path) -> None:
    k, _api = _made(tmp_path)
    rows = {r['bar']: r for r in rows_layout.row_resolution(k)}
    assert [
        rows[b]['k'] for b in ('resolution_mismatch', 'resolution_enlarged', 'resolution_unlisted')
    ] == [0, 0, 0]
    assert rows['resolution_mismatch']['n'] == 18


@needs_font
def test_a_served_ppi_the_pdf_does_not_hold_is_counted(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, served_ppi=150.0)
    row = next(r for r in rows_layout.row_resolution(k) if r['bar'] == 'resolution_mismatch')
    assert row['k'] == 18


@needs_font
def test_an_image_with_more_pixels_than_its_crop_is_enlarged(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, photo_size=(300, 150))  # the PDF's 600 x 300 px image
    row = next(r for r in rows_layout.row_resolution(k) if r['bar'] == 'resolution_enlarged')
    assert row['k'] == 18


@needs_font
def test_a_low_slot_missing_from_the_export_warnings_is_counted(tmp_path: Path) -> None:
    k, _api = _made(tmp_path, level='low')
    row = next(r for r in rows_layout.row_resolution(k) if r['bar'] == 'resolution_unlisted')
    assert row['k'] == 18
    k2, _api2 = _made(tmp_path / 'listed', level='low', warn_all=True)
    row2 = next(r for r in rows_layout.row_resolution(k2) if r['bar'] == 'resolution_unlisted')
    assert row2['k'] == 0


@needs_font
def test_a_pdf_with_another_image_count_than_the_document_fails_every_slot(tmp_path: Path) -> None:
    k, api = _made(tmp_path)
    api.documents['doc0']['pages'] = api.documents['doc0']['pages'][:-1]
    row = next(r for r in rows_layout.row_resolution(k) if r['bar'] == 'resolution_mismatch')
    assert row['k'] >= 5


def test_the_pixels_of_a_crop_are_the_photos_times_its_fraction() -> None:
    photo = {'width': 4000, 'height': 3000}
    assert rows_layout.crop_pixels(photo, {'crop': [0.0, 0.0, 0.5, 1.0]}) == (2000.0, 3000.0)


def test_page_boxes_are_compared_to_the_profiles_size_and_bleed_in_mm() -> None:
    size = {'width_mm': 100.0, 'height_mm': 150.0}
    good = {
        'media': (0.0, 0.0, 103.0, 153.0),
        'trim': (1.5, 1.5, 101.5, 151.5),
        'bleed': (0.0, 0.0, 103.0, 153.0),
    }
    assert not rows_layout.boxes_differ(good, size, 1.5)
    assert rows_layout.boxes_differ(good, {'width_mm': 100.5, 'height_mm': 150.0}, 1.5)
    assert rows_layout.boxes_differ(good, size, 3.0)
    assert not rows_layout.boxes_differ(
        {
            'media': (0.0, 0.0, 100.0, 150.0),
            'trim': (0.0, 0.0, 100.0, 150.0),
            'bleed': (0.0, 0.0, 100.0, 150.0),
        },
        size,
        0.0,
    )


@needs_font
def test_every_served_profile_gets_a_book_with_the_boxes_and_structure_it_asks(
    tmp_path: Path,
) -> None:
    k, _api = _kit(tmp_path, profiles=[PROFILE, SHOP])
    rows = {r['bar']: r for r in rows_layout.row_profiles(k)}
    assert (rows['profiles_boxes']['k'], rows['profiles_boxes']['n']) == (0, 2)
    assert rows['profiles_structure']['k'] == 0


@needs_font
@pytest.mark.parametrize(
    ('faults', 'bar'),
    [
        ({'size_off': 2.0}, 'profiles_boxes'),
        ({'no_covers': True}, 'profiles_structure'),
        ({'bad_sides': True}, 'profiles_structure'),
        ({'text_in_gutter': True}, 'profiles_structure'),
    ],
)
def test_a_profile_fault_is_counted_by_its_bar(
    tmp_path: Path, faults: dict[str, Any], bar: str
) -> None:
    k, _api = _kit(tmp_path, profiles=[PROFILE, SHOP], **faults)
    row = next(r for r in rows_layout.row_profiles(k) if r['bar'] == bar)
    assert row['k'] >= 1


def test_the_boxes_of_a_pdf_are_read_in_millimetres(tmp_path: Path) -> None:
    [boxes] = pr.page_boxes_mm(build(tmp_path))
    assert boxes['media'][2] == pytest.approx(216 * 25.4 / 72)
    assert boxes['trim'][0] == pytest.approx(3 * 25.4 / 72)


# ------------------------------------------------------------------ the row calendar


def _calendar_kit(tmp_path: Path, **faults: Any) -> tuple[kit_mod.Kit, FakePrints]:
    """A kit whose plan holds the five birth dates."""
    k, api = _kit(tmp_path, **faults)
    plan = {'year': 2025, 'album_files': [], 'birth_dates': [list(d) for d in kit.BIRTH_DATES]}
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    return k, api


def _by(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r['bar']: r for r in rows}


def test_the_reference_grid_is_the_standard_librarys_padded_to_six_rows() -> None:
    grid = rows_calendar.reference_grid(2028, 2, calendar.MONDAY)  # a leap February
    assert len(grid) == 6
    assert 29 in [d for week in grid for d in week]
    assert (
        rows_calendar.reference_grid(2027, 2, calendar.SUNDAY)[0]
        != rows_calendar.reference_grid(2027, 2, calendar.MONDAY)[0]
    )


def test_a_29_february_birthday_is_accepted_on_the_28th_or_the_1st_in_a_common_year() -> None:
    assert rows_calendar.birthday_cells(2, 29, 2028) == [(2, 29)]
    assert rows_calendar.birthday_cells(2, 29, 2027) == [(2, 28), (3, 1)]
    assert rows_calendar.birthday_cells(7, 4, 2027) == [(7, 4)]
    marks = {(2027, 2): {28: ['Anna']}, (2027, 3): {}}
    assert rows_calendar.birthday_on_page('Anna', 2, 29, 2027, marks)
    assert not rows_calendar.birthday_on_page('Boris', 2, 29, 2027, marks)
    assert rows_calendar.birthday_on_page('Anna', 7, 4, 2027, marks) is None


@needs_font
def test_calendars_that_follow_the_standard_librarys_grids_pass(tmp_path: Path) -> None:
    k, _api = _calendar_kit(tmp_path)
    rows = _by(rows_calendar.row_calendar(k))
    assert {name: rows[name]['k'] for name in rows} == {
        'calendar_grid': 0, 'calendar_holidays': 0, 'calendar_birthdays': 0, 'calendar_month_photo': 0,
    }  # fmt: skip
    assert (
        rows['calendar_grid']['n'] == 192
    )  # 2 countries x 2 years x 2 week starts x birthdays on and off x 12
    assert rows['calendar_birthdays']['n'] > 5


@needs_font
@pytest.mark.parametrize(
    ('fault', 'bar'),
    [
        ('grid_off', 'calendar_grid'),
        ('no_holidays', 'calendar_holidays'),
        ('no_birthdays', 'calendar_birthdays'),
        ('birthdays_when_off', 'calendar_birthdays'),
        ('wrong_month_photo', 'calendar_month_photo'),
    ],
)
def test_a_planted_calendar_fault_is_counted_by_its_bar(
    tmp_path: Path, fault: str, bar: str
) -> None:
    k, _api = _calendar_kit(tmp_path, **{fault: True})
    assert _by(rows_calendar.row_calendar(k))[bar]['k'] > 0


@needs_font
def test_the_librarys_holiday_country_is_put_back_and_one_calendar_is_recorded(
    tmp_path: Path,
) -> None:
    k, api = _calendar_kit(tmp_path)
    rows_calendar.row_calendar(k)
    assert api.country == 'PT'
    assert [c.row for c in k.cases.all()] == ['calendar']
    assert k.plan['year'] == 2025


# ------------------------------------------------------------------ the row eligibility


@needs_font
def test_a_person_excluded_after_the_book_is_served_stale_refused_410_and_gone_after_the_relayout(
    tmp_path: Path,
) -> None:
    k, _api = _kit(tmp_path)
    rows = _by(rows_eligibility.row_eligibility(k))
    assert {name: rows[name]['k'] for name in rows} == {
        'eligibility_not_stale': 0, 'eligibility_export_refused': 0, 'eligibility_file_gone': 0, 'eligibility_after_relayout': 0,
    }  # fmt: skip
    assert rows['eligibility_not_stale']['n'] == 24


@needs_font
@pytest.mark.parametrize(
    ('fault', 'bar'),
    [
        ('no_stale', 'eligibility_not_stale'),
        ('export_goes_through', 'eligibility_export_refused'),
        ('file_served', 'eligibility_file_gone'),
        ('relayout_keeps', 'eligibility_after_relayout'),
    ],
)
def test_a_planted_eligibility_fault_is_counted_by_its_bar(
    tmp_path: Path, fault: str, bar: str
) -> None:
    k, _api = _kit(tmp_path, **{fault: True})
    assert _by(rows_eligibility.row_eligibility(k))[bar]['k'] > 0


@needs_font
def test_a_library_without_the_planted_person_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, api = _kit(tmp_path)
    for photo in api.photos.values():
        photo['faces'] = []
    with pytest.raises(SystemExit) as stop:
        rows_eligibility.row_eligibility(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert 'planted set is missing' in capsys.readouterr().err


# ------------------------------------------------------------------ the rows prints and sheets


GOOD_TAGS = {
    'JFIF:XResolution': 300, 'JFIF:YResolution': 300, 'JFIF:ResolutionUnit': 1,
    'ICC_Profile:ProfileDescription': 'sRGB IEC61966-2.1', 'File:FileName': 'x.jpg',
}  # fmt: skip


def _tags_of(extra: dict[str, Any] | None = None, drop: str | None = None) -> dict[str, Any]:
    tags = {**GOOD_TAGS, **(extra or {})}
    tags.pop(drop or '', None)
    return tags


def test_good_print_tags_have_no_fault() -> None:
    assert rows_files.tag_faults(_tags_of()) == []


@pytest.mark.parametrize(
    ('tags', 'fault'),
    [
        (_tags_of(drop='ICC_Profile:ProfileDescription'), 'srgb'),
        (_tags_of({'ICC_Profile:ProfileDescription': 'Adobe RGB (1998)'}), 'srgb'),
        (_tags_of({'JFIF:XResolution': 72}), 'density'),
        (_tags_of(drop='JFIF:ResolutionUnit'), 'density'),
        (_tags_of({'GPS:GPSLatitude': 38.7}), 'exif'),
        (_tags_of({'ExifIFD:DateTimeOriginal': '2025:01:01 10:00:00'}), 'exif'),
        (_tags_of({'IFD0:Make': 'Camera'}), 'exif'),
    ],
)
def test_a_print_tag_fault_is_named(tags: dict[str, Any], fault: str) -> None:
    assert fault in rows_files.tag_faults(tags)


def test_a_density_per_centimetre_is_read_as_per_inch() -> None:
    cm = {'JFIF:XResolution': 118.11, 'JFIF:ResolutionUnit': 2}
    assert rows_files.density_ppi(cm) == pytest.approx(300.0, abs=0.1)
    assert rows_files.density_ppi({'IFD0:XResolution': 300, 'IFD0:ResolutionUnit': 2}) == 300.0
    assert rows_files.density_ppi({}) is None


def test_print_sizes_are_300_ppi_pixel_counts_within_one() -> None:
    four_by_six = {'width_mm': 101.6, 'height_mm': 152.4}
    assert rows_files.expected_pixels(four_by_six) == (1800, 1200)
    sizes = [four_by_six, {'width_mm': 127.0, 'height_mm': 177.8}]
    assert not rows_files.size_fault((1800, 1200), sizes)
    assert not rows_files.size_fault((1200, 1801), sizes)
    assert rows_files.size_fault((1810, 1200), sizes)
    assert rows_files.size_fault((1800, 1000), sizes)


def _prints_kit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **faults: Any
) -> tuple[kit_mod.Kit, FakePrints]:
    k, api = _kit(tmp_path, profiles=[PROFILE], photo_size=(5000, 3500), **faults)
    tags = {'GPS:GPSLatitude': 1.0, **GOOD_TAGS} if faults.get('bad_tags') else GOOD_TAGS
    monkeypatch.setattr(rows_files, 'read_tags', lambda paths: {p.name: tags for p in paths})
    return k, api


@needs_font
def test_prints_at_every_size_pass_the_size_tag_and_zip_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    k, _api = _prints_kit(tmp_path, monkeypatch)
    counts = {r['bar']: r['k'] for r in rows_files.row_prints(k)}
    assert counts == {'prints_size': 0, 'prints_tags': 0, 'prints_zip': 0}


@needs_font
@pytest.mark.parametrize(
    ('fault', 'bar'),
    [('wrong_pixels', 'prints_size'), ('bad_tags', 'prints_tags'), ('zip_short', 'prints_zip')],
)
def test_a_planted_prints_fault_is_counted_by_its_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, bar: str
) -> None:
    k, _api = _prints_kit(tmp_path, monkeypatch, **{fault: True})
    assert next(r for r in rows_files.row_prints(k) if r['bar'] == bar)['k'] > 0


@needs_font
def test_too_few_high_resolution_photos_stop_the_prints_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    k, _api = _kit(tmp_path)  # the fake's photos are 4,000 px wide
    with pytest.raises(SystemExit) as stop:
        rows_files.row_prints(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert 'reach 4300 px' in capsys.readouterr().err


@needs_font
def test_a_contact_sheet_and_a_collage_that_follow_the_rules_pass(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows = {r['bar']: r for r in rows_files.row_sheets(k)}
    assert {name: row['k'] for name, row in rows.items()} == {
        'sheets_contact': 0, 'sheets_collage_coverage': 0, 'sheets_collage_aspect': 0, 'sheets_collage_crop': 0,
    }  # fmt: skip
    assert rows['sheets_contact']['n'] == 300
    assert [c.label for c in k.cases.all()] == ['contact', 'collage']


@needs_font
@pytest.mark.parametrize(
    ('fault', 'bar'),
    [
        ('sheet_missing', 'sheets_contact'),
        ('sheet_unordered', 'sheets_contact'),
        ('no_dates', 'sheets_contact'),
        ('collage_gap', 'sheets_collage_coverage'),
        ('collage_crop', 'sheets_collage_crop'),
    ],
)
def test_a_planted_sheet_fault_is_counted_by_its_bar(tmp_path: Path, fault: str, bar: str) -> None:
    k, _api = _kit(tmp_path, **{fault: True})
    assert next(r for r in rows_files.row_sheets(k) if r['bar'] == bar)['k'] > 0


# ------------------------------------------------------------------ the vision check and the timing


def test_the_rubric_names_every_question_the_judge_answers() -> None:
    assert [k for k, _ in vision.RUBRIC][:7] == list(vision.DEFECT_KEYS)
    for key, question in vision.RUBRIC:
        assert f'- {key}: {question}' in vision.RUBRIC_TEXT
    assert 'tofu' in vision.RUBRIC_TEXT
    assert vision.RATINGS == ('good', 'fair', 'poor')


def test_ssim_is_one_for_equal_images_and_low_for_different_ones() -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (64, 64)).astype(np.uint8)
    assert vision.ssim(a, a) == pytest.approx(1.0)
    assert vision.ssim(a, 255 - a) < 0.5
    assert (
        vision.ssim(np.full((32, 32), 200, np.uint8), np.full((32, 32), 20, np.uint8))
        < vision.SSIM_MIN
    )


def test_pages_are_rendered_at_100_dpi(tmp_path: Path) -> None:
    pdf = build(tmp_path, Plan(pages=(('a',), ('b',), ('c',))))
    pages = vision.render_pages(pdf, tmp_path / 'png')
    assert [p.name for p in pages] == ['p001.png', 'p002.png', 'p003.png']
    with Image.open(pages[0]) as picture:
        width, height = picture.size  # 216 x 222 pt at 100 dpi, pdfium rounds a fraction up
        assert (width, height) == (300, 309)
    vision.overview(pages, tmp_path / 'overview.png')
    assert (tmp_path / 'overview.png').is_file()


def _flat_slot() -> tuple[dict[str, Any], dict[str, Any]]:
    """The builder's one image (144 x 72 pt at 36, 100 from the bottom left) as a slot of a page with 3 pt bleed."""
    page = {'trim_mm': [210 * PT_MM, 216 * PT_MM], 'bleed_mm': 3 * PT_MM}
    slot = {'box_mm': [33 * PT_MM, 47 * PT_MM, 177 * PT_MM, 119 * PT_MM]}
    return page, slot


def test_a_slot_that_shows_its_crop_has_a_high_similarity_and_a_wrong_photo_a_low_one(
    tmp_path: Path,
) -> None:
    pages = vision.render_pages(build(tmp_path), tmp_path / 'png')
    page, slot = _flat_slot()
    same = tmp_path / 'same.jpg'
    same.write_bytes(Plan().image)
    other = tmp_path / 'other.jpg'
    out = io.BytesIO()
    Image.new('RGB', (600, 300), (10, 200, 10)).save(out, 'JPEG')
    other.write_bytes(out.getvalue())
    assert vision.slot_similarity(pages[0], slot, page, same) >= vision.SSIM_MIN
    assert vision.slot_similarity(pages[0], slot, page, other) < vision.SSIM_MIN


def _judged(path: Path, **change: Any) -> None:
    """Fill ``judgements.json`` the way a judge would: no defect, every page good, then apply ``change`` to page 1."""
    data = json.loads(path.read_text())
    for entry in data['pages'].values():
        entry['answers'] = {key: False for key, _ in vision.RUBRIC}
        entry['rating'] = 'good'
    first = next(iter(data['pages'].values()))
    first.update(change)
    path.write_text(json.dumps(data))


@needs_font
def test_prepare_renders_every_page_and_writes_the_template_the_judge_fills(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    assert vision.vision_prepare(k) == 0
    root = tmp_path / 'vision' / 'prj'
    template = json.loads((root / 'judgements.json').read_text())
    assert len(template['pages']) == 3  # title page and two chapters
    assert all(
        e['rating'] is None and set(e['answers'].values()) == {None}
        for e in template['pages'].values()
    )
    assert 'tofu' in template['rubric']
    mechanical = json.loads((root / 'mechanical.json').read_text())
    assert mechanical['measured'] is False
    assert mechanical['pages_per_minute'] > 0
    assert (root / 'doc0' / 'overview.png').is_file()


@needs_font
def test_score_refuses_a_file_with_a_page_the_judge_did_not_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    vision.vision_prepare(k)
    with pytest.raises(SystemExit) as stop:
        vision.vision_score(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert 'not judged' in capsys.readouterr().err


@needs_font
def test_score_counts_defect_pages_good_pages_and_the_mechanical_result(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    vision.vision_prepare(k)
    path = tmp_path / 'vision' / 'prj' / 'judgements.json'
    _judged(path)
    rows = _by(vision.vision_score(k))
    assert (rows['vision_defect_pages']['k'], rows['vision_pages_good']['k']) == (0, 3)
    assert rows['vision_ssim_below_95']['verdict'] == 'not_measured'
    _judged(
        path, rating='poor', answers={**{key: False for key, _ in vision.RUBRIC}, 'face_cut': True}
    )
    rows = _by(vision.vision_score(k))
    assert (rows['vision_defect_pages']['k'], rows['vision_pages_good']['k']) == (1, 2)


@needs_font
def test_the_judges_unanswered_question_counts_as_not_judged(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    vision.vision_prepare(k)
    path = tmp_path / 'vision' / 'prj' / 'judgements.json'
    _judged(path, answers={'face_cut': False})
    with pytest.raises(SystemExit):
        vision.vision_score(k)


@needs_font
def test_only_the_documents_the_judge_reads_are_rendered(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book_sources(k)  # recorded as book_sources: not part of the vision set
    with pytest.raises(SystemExit):
        vision.vision_cases(k)


@needs_font
def test_every_exported_document_records_its_timings(tmp_path: Path) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    [case] = k.cases.all()
    assert set(case.extra) >= {'layout_s', 'export_s', 'pages', 'bytes'}
    assert case.extra['pages'] == 3


@needs_font
def test_the_timing_report_lists_each_document_and_names_what_it_cannot_measure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, _api = _kit(tmp_path)
    rows_book.row_book(k)
    kit.print_timing(k)
    out = capsys.readouterr().out
    assert 'bytes per page' in out
    assert 'peak memory of the program: not measured' in out


def test_the_prints_list_is_paged_at_the_routes_own_maximum() -> None:
    assert kit_mod.route_page_limit('/library/prints') == PRINTS_LIST_MAX
