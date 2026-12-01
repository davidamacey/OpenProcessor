"""The print outputs' evaluation kit (``scripts/bench/library_eval_prints.py``): its pre-registered bars, its
preparation and every row against a fake API (lane EK12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from test_print_rules import Plan, _real_font, build

from scripts.bench import (
    _print_eval_geometry as geo,
    _print_eval_kit as kit_mod,
    _print_eval_rows_book as rows_book,
    _print_eval_rows_layout as rows_layout,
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
         '--fill-annotations', 'a']
    )  # fmt: skip
    assert kit.prepare(args) == 0
    first = (tmp_path / 'plan.json').read_text()
    assert kit.prepare(args) == 0
    assert len(calls) == 1
    assert (tmp_path / 'plan.json').read_text() == first


def test_prepare_passes_the_memories_kits_failure_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mem, 'main', lambda argv: 3)
    args = kit.build_parser().parse_args(
        ['--prepare', '--work', str(tmp_path), '--commons', 'c', '--utility', 'u', '--fill', 'f',
         '--fill-annotations', 'a']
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
    'profile_id': 'office', 'title': 'Office', 'description': '', 'kinds': ['book'], 'standard': 'pdf_x4',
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
FEWEST_PHOTOS = 4  # the fake's minimum for a selection
MEMORY = {'title': 'Summer in Lisbon', 'chapters': ['Alfama', 'Belem']}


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


class FakePrints:
    """The routes of INTERFACE section 11 over memory, with real PDFs made by the rules test's builder."""

    def __init__(self, tmp_path: Path, **faults: Any) -> None:
        self.tmp = tmp_path
        self.faults = faults
        self.documents: dict[str, dict[str, Any]] = {}
        self.pdfs: dict[str, Path] = {}
        self.created: list[dict[str, Any]] = []
        self.photos: dict[str, dict[str, Any]] = {
            f'img{i}': {'capture': {'taken_local': f'2025-01-01T{i // 60:02d}:{i % 60:02d}:00'}, 'near_dup_group_id': None,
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
        self.album_order = [
            f'img{i}' for i in range(299, -1, -1)
        ]  # the album's own order, not the capture order

    # -- reads
    def get(self, path: str, **params: Any) -> Any:
        fixed = {
            '/library/prints/profiles': {
                'profiles': self.profile_list, 'default_profile_id': 'office', 'default_page_size_id': 'a4',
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
                    {'title': t, 'photos': [{'image_id': f'img{i}'}]} for i, t in enumerate(MEMORY['chapters'])
                ],
            },
            '/library/albums': {'albums': [{'album_id': 'alb', 'title': kit_mod.KIT_ALBUM}], 'next_cursor': None},
            '/library/albums/alb/photos': {
                'photos': [{'image_id': i} for i in self.album_order], 'next_cursor': None
            },
            '/library/prints': {'prints': [{'print_id': p} for p in self.documents], 'next_cursor': None},
        }  # fmt: skip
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
                'media': 'pdf',
                'warnings': warned if self.faults.get('warn_all') else [],
            }
        return self.documents[path.rsplit('/', 1)[1]]

    def post(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/library/prints':
            return self.create(body)
        return {'job_id': 'j-export'}

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> httpx.Response:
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
        if 'memory_id' in source:
            title = self.faults.get('title', MEMORY['title'])
            chapters = [c for c in MEMORY['chapters'] if c != self.faults.get('drop_chapter')]
            pages = [_page(1, 'title', [title])] + [
                _page(2 + i, 'chapter', [c]) for i, c in enumerate(chapters)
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
        path = build(self.tmp, plan, f'{print_id}.pdf')
        self.pdfs[print_id] = path
        return {'print_id': print_id, 'job_id': f'j-{print_id}'}

    def _by_profile(
        self, pages: list[dict[str, Any]], profile: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Covers, the first page's side, the gutter and the page size the profile asks (each fault of the fake undoes one)."""
        if profile['cover_pages'] == 'first_last' and not self.faults.get('no_covers'):
            pages = [_page(0, 'cover', ['A cover']), *pages, _page(99, 'back', [])]
        size = PAGE_SIZES[profile['page_size_ids'][0]]
        for i, page in enumerate(pages):
            page['trim_mm'] = [size['width_mm'], size['height_mm']]
            page['gutter_mm'] = profile['gutter_mm']
            page['safe_mm'] = profile['safe_mm']
            if profile['first_page_side'] == 'right':
                page['side'] = (
                    'right' if (i % 2 == 0) != bool(self.faults.get('bad_sides')) else 'left'
                )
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

    base = {'project': 'prj', 'work': tmp_path, 'crops': None, 'derived_root': None}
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
