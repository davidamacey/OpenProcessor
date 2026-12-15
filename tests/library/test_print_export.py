"""The print export: the cut of each slot's crop, the render document, the job and the routes."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.clients import print_engine
from src.db.repos import print_documents, print_outputs
from src.db.repos.photos import PhotoRow
from src.domain.job_failure import JobFailedError
from src.domain.redaction import Styles
from src.services.curation.derived_files import CropCut, DerivedBusyError, DerivedPhoto
from src.services.library.prints import export_job, render_document, stale
from src.services.library.render import crops
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import Sequence

BOX_A = (0.1, 0.1, 0.6, 0.4)
BOX_B = (0.2, 0.15, 0.7, 0.45)


class Engine:
    """Stands for ``crop_store_keys``: records each call and names a file per cut."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[CropCut]]] = []

    async def __call__(self, photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        self.calls.append((photo.image_id, list(cuts)))
        return [f'store/{photo.image_id}/{c.name}' for c in cuts]


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Engine:
    fake = Engine()
    monkeypatch.setattr(crops, 'crop_store_keys', fake)
    monkeypatch.setattr(crops, 'served_file', lambda key: Path('/files') / key)
    monkeypatch.setattr(crops, 'RETRY_AFTER_SECONDS', 0)
    return fake


def _want(image_id: str, box: tuple[float, float, float, float], side: int) -> crops.CutWant:
    return crops.CutWant(DerivedPhoto(image_id, f'/photos/{image_id}.jpg'), box, side)


def test_each_want_is_cut_at_its_own_side_and_a_photo_is_one_engine_call(engine: Engine) -> None:
    wants = [_want('a', BOX_A, 1800), _want('b', BOX_B, 1200), _want('a', BOX_B, 3000)]
    made = asyncio.run(crops.cut_files(wants))
    assert [call[0] for call in engine.calls] == ['a', 'b']
    assert [(c.box, c.max_side) for c in engine.calls[0][1]] == [(BOX_A, 1800), (BOX_B, 3000)]
    assert [p.parts[3] for p in made.files] == ['a', 'b', 'a']
    assert made.new == []


def test_cut_files_names_the_files_that_did_not_exist_before_the_engine_ran(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = CropCut(BOX_A, max_side=1800)

    async def missing(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[CropCut]:
        return [c for c in cuts if c != here]

    monkeypatch.setattr(crops, 'missing_crop_cuts', missing)
    wants = [_want('a', BOX_A, 1800), _want('a', BOX_B, 1800), _want('a', BOX_B, 1800)]
    made = asyncio.run(crops.cut_files(wants, track_new=True))
    assert made.new == [crops.NewCut('a', CropCut(BOX_B, max_side=1800).name)]


def test_a_busy_engine_is_waited_for_by_cut_files_too(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {'n': 0}
    real = engine.__call__

    async def busy_once(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        calls['n'] += 1
        if calls['n'] == 1:
            raise DerivedBusyError('busy')
        return await real(photo, cuts)

    monkeypatch.setattr(crops, 'crop_store_keys', busy_once)
    made = asyncio.run(crops.cut_files([_want('a', BOX_A, 1800)]))
    assert calls['n'] == 2
    assert len(made.files) == 1


# === the render document: the stored layout as the print program reads it ===

CREATED = dt.datetime(2026, 12, 4, 10, 15, tzinfo=dt.UTC)
DOCUMENT_ID = '01934f2e-7b1c-4a3d-8e52-4c0d9a6b1f10'


def _slot(
    slot_id: str, photo_key: int, box: list[float], crop: list[float], fit: str = 'fill'
) -> dict[str, Any]:
    return {
        'slot_id': slot_id, 'box_mm': box, 'photo_key': photo_key, 'crop': crop, 'fit': fit,
        'locked': False,
    }  # fmt: skip


def _page(slots: list[dict[str, Any]], **more: Any) -> dict[str, Any]:
    return {
        'page_id': 'p1', 'role': 'photos', 'template_id': 't', 'slots': slots, 'texts': [],
        'shapes': [], 'trim_mm': [210.0, 216.0], 'bleed_mm': 3.0, 'safe_mm': 10.0,
        'gutter_mm': 0.0, 'side': 'right', **more,
    }  # fmt: skip


def _render(
    layout: dict[str, Any], sizes: dict[int, tuple[int, int]], **more: Any
) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        'title': 'Summer in Lisbon', 'standard': 'pdf_x4', 'document_id': DOCUMENT_ID,
        'created': CREATED, 'sizes': sizes,
    }  # fmt: skip
    return render_document.render_document(layout, **{**arguments, **more})


def test_a_page_counts_from_the_media_box_and_lists_shapes_then_pictures_then_texts() -> None:
    page = _page(
        [_slot('s1', 7, [-3.0, -3.0, 213.0, 147.0], [0.0, 0.0, 1.0, 1.0])],
        shapes=[{'box_mm': [-3.0, -3.0, 213.0, 219.0], 'fill': '#ffffff', 'stroke': None, 'stroke_pt': 0.0}],
        texts=[
            {
                'text_id': 't1', 'role': 'caption', 'text': 'Alfama, June 14', 'font': 'sans',
                'box_mm': [20.0, 160.0, 196.0, 175.0], 'size_pt': 11.0, 'min_size_pt': 8.0,
                'align': 'centre', 'colour': '#1f2328', 'editable': True, 'max_chars': 80,
            },
            {
                'text_id': 't2', 'role': 'date', 'text': '  ', 'font': 'sans',
                'box_mm': [20.0, 180.0, 196.0, 190.0], 'size_pt': 9.0, 'min_size_pt': 8.0,
                'align': 'left', 'colour': '#1f2328', 'editable': True, 'max_chars': 20,
            },
        ],
    )  # fmt: skip
    document = _render({'pages': [page]}, {7: (3200, 1500)})
    assert document['version'] == 1
    assert document['standard'] == 'pdf_x4'
    assert document['output_intent'] == 'fogra39'
    assert document['document_id'] == DOCUMENT_ID
    assert document['created'] == '2026-12-04T10:15:00Z'
    [out] = document['pages']
    assert out['media_mm'] == [216.0, 222.0]
    assert out['trim_mm'] == [3.0, 3.0, 213.0, 219.0]
    assert out['bleed_mm'] == [0.0, 0.0, 216.0, 222.0]
    kinds = [next(iter(item)) for item in out['items']]
    assert kinds == ['shape', 'image', 'text']
    assert out['items'][0]['shape']['box_mm'] == [0.0, 0.0, 216.0, 222.0]
    assert out['items'][1]['image'] == {'file': 'p001_s1.jpg', 'box_mm': [0.0, 0.0, 216.0, 150.0]}
    assert out['items'][2]['text']['box_mm'] == [23.0, 163.0, 199.0, 178.0]


def test_a_page_without_bleed_has_equal_boxes() -> None:
    page = _page([_slot('s1', 1, [0.0, 0.0, 210.0, 216.0], [0.0, 0.0, 1.0, 1.0])], bleed_mm=0.0)
    [out] = _render({'pages': [page]}, {1: (2100, 2160)})['pages']
    assert out['media_mm'] == [210.0, 216.0]
    assert out['trim_mm'] == out['bleed_mm'] == [0.0, 0.0, 210.0, 216.0]


def test_a_whole_slot_shows_the_photo_in_its_own_shape_centred_in_the_box() -> None:
    slot = _slot('s1', 1, [20.0, 20.0, 120.0, 100.0], [0.0, 0.0, 1.0, 1.0], fit='whole')
    [out] = _render({'pages': [_page([slot], bleed_mm=0.0)]}, {1: (2000, 1000)})['pages']
    # a 2:1 photo in a 100 x 80 box: 100 wide, 50 high, centred
    assert out['items'][0]['image']['box_mm'] == [20.0, 35.0, 120.0, 85.0]


def test_a_shape_without_a_fill_takes_the_colour_under_it_else_paper() -> None:
    page = _page(
        [],
        shapes=[
            {'box_mm': [0.0, 0.0, 50.0, 50.0], 'fill': None, 'stroke': '#b0b0b0', 'stroke_pt': 0.25},
            {'box_mm': [-3.0, -3.0, 213.0, 219.0], 'fill': '#f3e9d2', 'stroke': None, 'stroke_pt': 0.0},
            {'box_mm': [10.0, 10.0, 20.0, 20.0], 'fill': None, 'stroke': '#b0b0b0', 'stroke_pt': 0.25},
        ],
    )  # fmt: skip
    [out] = _render({'pages': [page]}, {})['pages']
    assert [i['shape']['fill'] for i in out['items']] == ['#ffffff', '#f3e9d2', '#f3e9d2']


def test_a_plain_pdf_has_no_output_intent() -> None:
    page = _page([_slot('s1', 1, [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 1.0, 1.0])])
    document = _render({'pages': [page]}, {1: (100, 100)}, standard='pdf_plain')
    assert document['standard'] == 'pdf_plain'
    assert document['output_intent'] is None


def test_an_unknown_standard_or_a_layout_without_pages_is_refused() -> None:
    page = _page([])
    with pytest.raises(render_document.LayoutShapeError):
        _render({'pages': [page]}, {}, standard='pdf_x1a')
    with pytest.raises(render_document.LayoutShapeError):
        _render({'pages': []}, {})


def test_the_slots_are_listed_in_page_order_with_safe_file_names() -> None:
    layout = {
        'pages': [
            _page([_slot('a', 1, [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 1.0, 1.0])]),
            _page(
                [
                    _slot('b', 2, [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 1.0, 1.0]),
                    _slot('c', 1, [10.0, 0.0, 20.0, 10.0], [0.0, 0.0, 0.5, 1.0]),
                ]
            ),
        ]
    }
    needs = render_document.slot_needs(layout)
    assert [(n.page, n.index, n.slot_id, n.file) for n in needs] == [
        (1, 1, 'a', 'p001_s1.jpg'),
        (2, 1, 'b', 'p002_s1.jpg'),
        (2, 2, 'c', 'p002_s2.jpg'),
    ]


def _need(
    box: list[float], crop: list[float], fit: str = 'fill', *, exact: bool = False
) -> render_document.SlotNeed:
    layout = {'pages': [_page([_slot('s', 1, box, crop, fit)])]}
    return render_document.slot_needs(layout, exact=exact)[0]


def test_the_crop_is_asked_at_the_lowest_ladder_rung_that_holds_300_ppi() -> None:
    # a 216 mm side is 8.5 inches: 2,551 pixels at 300 ppi, so the 3,000 rung
    need = _need([-3.0, -3.0, 213.0, 147.0], [0.0, 0.0, 1.0, 1.0])
    assert render_document.asked_px(need, (6000, 4000)) == 3000
    assert render_document.asked_px(need, (3200, 2400)) == 3000


def test_the_crop_is_never_asked_above_the_pixels_the_photo_has() -> None:
    need = _need([-3.0, -3.0, 213.0, 147.0], [0.0, 0.0, 0.5, 1.0])
    # half of a 1,000 pixel wide photo is 500 pixels: the lowest rung holds them
    assert render_document.asked_px(need, (1000, 400)) == 600


def test_the_ladder_of_a_whole_slot_follows_the_photo_inside_the_box() -> None:
    # 2:1 photo in a 100 x 80 mm box: shown 100 mm = 3.94 in = 1,181 px: the 1,200 rung
    need = _need([20.0, 20.0, 120.0, 100.0], [0.0, 0.0, 1.0, 1.0], fit='whole')
    assert render_document.asked_px(need, (4000, 2000)) == 1200


@pytest.mark.parametrize(
    ('mm', 'pixels'),
    [
        ((100.0, 150.0), 1772),
        ((130.0, 180.0), 2126),
        ((200.0, 300.0), 3544),
        ((152.4, 101.6), 1800),
    ],
)
def test_a_print_is_asked_at_its_size_in_inches_times_300_not_at_a_rung(
    mm: tuple[float, float], pixels: int
) -> None:
    need = _need([0.0, 0.0, max(mm), min(mm)], FULL, exact=True)
    assert render_document.asked_px(need, (6000, 4000)) == pixels
    ppi, level = render_document.resolution(need, (6000, 4000))
    assert (round(ppi), level) == (300, 'ok')


def test_a_print_is_never_asked_above_the_pixels_the_photo_has() -> None:
    need = _need([0.0, 0.0, 150.0, 100.0], [0.0, 0.0, 0.5, 1.0], exact=True)
    assert render_document.asked_px(need, (1000, 400)) == 500  # half of 1,000: its own pixels
    assert render_document.resolution(need, (1000, 400))[1] == 'low'


def test_the_resolution_is_the_crops_own_pixels_over_the_pictures_size_on_paper() -> None:
    # 216 mm = 8.5 in: a 2,551 px crop is 300 ppi, a 1,276 px one 150
    need = _need([-3.0, -3.0, 213.0, 147.0], [0.0, 0.0, 1.0, 1.0])
    assert render_document.resolution(need, (6000, 4000)) == (352.8, 'ok')  # asked at 3,000 px
    assert render_document.resolution(need, (1276, 850)) == (150.0, 'soft')
    assert render_document.resolution(need, (800, 600))[1] == 'low'


# === the job: crops, the program, the stored file ===

PROJECT = uuid.uuid4()
PRINT_ID = '01934f2e-7b1c-7a3d-8e52-4c0d9a6b1f10'
OUTPUT_ID = '01934f30-2a44-7c10-9b6e-5d1e8f3a7c21'
OUTPUT_KEY = 5
PROJECT_KEY = 12
PHOTO_SIZE = (4000, 3000)
FULL = [0.0, 0.0, 1.0, 1.0]
PAGE_BOX = [-3.0, -3.0, 213.0, 147.0]
SLIDESHOW_SIDE = 2151


class FakeStore:
    """A folder store: the part file is renamed to its final key, a prefix delete removes a file."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.deleted: list[str] = []

    def local_path_for(self, key: str, *, write: bool = False) -> Path:
        return self.root / key

    def reserve_path(self, key: str) -> Path:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def commit(self, part_key: str, final_key: str) -> None:
        (self.root / part_key).rename(self.root / final_key)

    def delete_prefix(self, key: str) -> int:
        self.deleted.append(key)
        path = self.root / key
        if path.is_file():
            path.unlink()
            return 1
        return 0


class World:
    """The faked database, engine, program and store, and what the job did to them."""

    def __init__(self, tmp: Path) -> None:
        self.store = FakeStore(tmp / 'store')
        self.crops = tmp / 'crops'
        self.crops.mkdir()
        self.layout: dict[str, Any] = {}
        self.media = 'pdf'
        self.kind = 'book'
        self.profile_id = 'shop_bleed'
        self.revision = 3
        self.output_revision = 3
        self.state = 'draft'
        self.n_photos = 0
        self.stale = False
        self.cancel_at_slice: int | None = None
        self.slices = 0
        self.engine_calls: list[tuple[str, list[CropCut]]] = []
        self.forgotten: list[dict[str, list[str]]] = []
        self.done: dict[str, Any] | None = None
        self.failed: str | None = None
        self.running = True
        self.progress: list[tuple[int, int | None, str | None]] = []
        self.program_runs: list[dict[str, Any]] = []
        self.tagged: list[str] = []
        self.program_error: print_engine.PrintEngineError | None = None
        self.queued_sweeps = 0
        self.job_id = uuid.uuid4()

    def crop_path(self, image_id: str, name: str) -> Path:
        return self.crops / f'{image_id}_{name}'


def _layout(
    photos: int, *, slots_per_page: int = 1, trim: tuple[float, float] = (210.0, 216.0)
) -> dict[str, Any]:
    pages = []
    for n in range(photos):
        slots = [
            _slot(f's{k}', n + 1, PAGE_BOX, [0.0, 0.0, 1.0 - 0.1 * k, 1.0])
            for k in range(slots_per_page)
        ]
        pages.append(_page(slots, page_id=f'p{n + 1}', trim_mm=list(trim)))
    return {'pages': pages}


def _photo_row(key: int) -> PhotoRow:
    return PhotoRow(
        key, f'{key:032x}', b'\x00' * 16, None, f'source/IMG_{key:04d}.jpg', 1000,
        PHOTO_SIZE[0], PHOTO_SIZE[1], 0, 'present', 'gpu', 'folder',
    )  # fmt: skip


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_registry: Any) -> World:
    state = World(tmp_path)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(scratch))

    def output() -> print_outputs.OutputRow:
        return print_outputs.OutputRow(
            OUTPUT_KEY, OUTPUT_ID, state.media, 'queued', state.output_revision, None, None, None,
            None, state.job_id, dt.datetime.now(dt.UTC), None,
        )  # fmt: skip

    async def load_document(_s: Any, _p: Any, _id: Any) -> print_documents.DocumentRow:
        now = dt.datetime.now(dt.UTC)
        return print_documents.DocumentRow(
            9, PRINT_ID, state.kind, 'Summer in Lisbon', 'album', None, {}, state.profile_id, 'a4', {},
            state.layout, state.revision, state.state, state.n_photos, now, now,
        )  # fmt: skip

    async def newest_output(_s: Any, _p: Any, _k: int) -> print_outputs.OutputRow:
        return output()

    async def mark_running(_s: Any, _k: int) -> bool:
        return state.running

    async def mark_done(_s: Any, _k: int, **fields: Any) -> bool:
        state.done = fields
        return True

    async def mark_failed(_s: Any, _k: int, *, report: str) -> None:
        state.failed = json.loads(report)['failed']

    async def stale_keys(_s: Any, _p: Any, _e: Any, held: Any) -> set[int]:
        return {h.print_key for h in held} if state.stale else set()

    async def photos(_s: Any, _p: Any, keys: Any) -> list[PhotoRow]:
        return [_photo_row(k) for k in sorted(set(keys))]

    async def names(_s: Any, _p: Any, keys: Any) -> dict[int, tuple[str | None, str]]:
        return {k: (f'IMG_{k:04d}.jpg', f'source/IMG_{k:04d}.jpg') for k in keys}

    async def rules(_s: Any, _p: Any) -> Any:
        return object()

    @asynccontextmanager
    async def plain_session() -> Any:
        yield None

    async def engine(photo: DerivedPhoto, cuts: Any) -> list[str]:
        state.engine_calls.append((photo.image_id, list(cuts)))
        for cut in cuts:
            path = state.crop_path(photo.image_id, cut.name)
            if not path.exists():
                path.write_bytes(f'JPEG {photo.image_id} {cut.box} {cut.max_side}'.encode())
        return [f'{photo.image_id}_{c.name}' for c in cuts]

    async def missing(photo: DerivedPhoto, cuts: Any) -> list[CropCut]:
        return [c for c in cuts if not state.crop_path(photo.image_id, c.name).exists()]

    async def tick(_project: Any) -> None:
        state.queued_sweeps += 1

    class Client:
        async def forget_derived(self, _key: int, *, names: dict[str, list[str]]) -> int:
            state.forgotten.append({k: list(v) for k, v in names.items()})
            for image_id, group in names.items():
                for name in group:
                    state.crop_path(image_id, name).unlink()
            return 1

    def render_pdf(document: Path, input_dir: Path, output: Path, **kw: Any) -> Any:
        if state.program_error is not None:
            raise state.program_error
        state.program_runs.append(
            {
                'document': json.loads(document.read_text()),
                'files': {p.name: p.read_bytes() for p in sorted(input_dir.iterdir())},
                'timeout': kw['timeout_s'],
            }
        )
        output.write_bytes(b'%PDF-1.6 fake')
        pages = len(state.program_runs[-1]['document']['pages'])
        return print_engine.PdfReport(
            pages=pages, bytes=13, images=[], texts_shrunk=[], texts_cut=[], texts_unprintable=[]
        )

    def tag_jpegs(listing: Path, input_dir: Path, output_dir: Path, **kw: Any) -> Any:
        files = json.loads(listing.read_text())['files']
        state.tagged = files
        for name in files:
            (output_dir / name).write_bytes(b'TAGGED ' + (input_dir / name).read_bytes())
        return print_engine.TagReport(files=[])

    monkeypatch.setattr(print_documents, 'load_document', load_document)
    monkeypatch.setattr(print_outputs, 'newest_output', newest_output)
    monkeypatch.setattr(print_outputs, 'mark_output_running', mark_running)
    monkeypatch.setattr(print_outputs, 'mark_output_done', mark_done)
    monkeypatch.setattr(print_outputs, 'mark_output_failed', mark_failed)
    monkeypatch.setattr(stale, 'stale_print_keys', stale_keys)

    async def every_style_show(_session: Any, _project: Any, _sends: str) -> Any:
        return Styles(), 0

    monkeypatch.setattr(export_job.outbound, 'send_styles', every_style_show)
    monkeypatch.setattr(export_job, 'load_photos', photos)
    monkeypatch.setattr(export_job, 'photo_names', names)
    monkeypatch.setattr(export_job, 'eligibility', rules)
    monkeypatch.setattr(export_job, 'async_session_factory', lambda: plain_session)
    monkeypatch.setattr(export_job, 'build_rooted_store', lambda _paths: state.store)
    monkeypatch.setattr(export_job, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(export_job, 'current_project_key', lambda: PROJECT_KEY)
    monkeypatch.setattr(export_job, 'store_is_bucket', lambda: False)
    monkeypatch.setattr(export_job, 'get_photo_path_client', lambda: Client())
    monkeypatch.setattr(export_job.sweep, 'queue_sweep', tick)
    monkeypatch.setattr(print_engine, 'render_pdf', render_pdf)
    monkeypatch.setattr(print_engine, 'tag_jpegs', tag_jpegs)
    monkeypatch.setattr(crops, 'crop_store_keys', engine)
    monkeypatch.setattr(crops, 'missing_crop_cuts', missing)
    monkeypatch.setattr(crops, 'served_file', lambda key: state.crops / key)
    monkeypatch.setattr(crops, 'RETRY_AFTER_SECONDS', 0)
    return state


def _ctx(state: World) -> SimpleNamespace:
    @asynccontextmanager
    async def session() -> Any:
        yield None

    async def progress(
        done: int, total: int | None = None, stage: str | None = None, *_a: Any, **_k: Any
    ) -> None:
        state.progress.append((done, total, stage))

    def cancelled() -> bool:
        if state.cancel_at_slice is None:
            return False
        state.slices += 1
        return state.slices > state.cancel_at_slice

    return SimpleNamespace(
        job_id=state.job_id, project_id=PROJECT, project_slug='home', session=session,
        params={'print_id': PRINT_ID}, progress=progress, cancelled=cancelled,
    )  # fmt: skip


def _run(state: World) -> dict[str, Any]:
    return asyncio.run(export_job.run(fake_job_context(_ctx(state))))


def _keys(media: str = 'pdf') -> export_job.OutputKeys:
    return export_job.output_keys(PROJECT_KEY, OUTPUT_ID, media)


def _book(state: World, photos: int = 12, **more: Any) -> None:
    state.layout = _layout(photos, **more)
    state.n_photos = photos


def test_a_twelve_page_book_is_one_pdf_whose_pictures_are_the_cut_crops(world: World) -> None:
    _book(world)
    result = _run(world)
    final = world.store.root / _keys().final
    assert final.read_bytes() == b'%PDF-1.6 fake'
    assert not (world.store.root / _keys().part).exists()
    [run] = world.program_runs
    assert len(run['document']['pages']) == 12
    assert world.done is not None
    assert (world.done['store_key'], world.done['page_count']) == (_keys().final, 12)
    assert world.done['size_bytes'] == len(b'%PDF-1.6 fake')
    assert result == {'bytes': 13, 'pages': 12, 'media': 'pdf', 'warnings': 0}
    # every picture of the document is a file the program was given, and each is the engine's crop
    images = [
        item['image']['file']
        for page in run['document']['pages']
        for item in page['items']
        if 'image' in item
    ]
    assert images == [f'p{n:03d}_s1.jpg' for n in range(1, 13)]
    for n, name in enumerate(images, start=1):
        assert run['files'][name].startswith(f'JPEG {n:032x}'.encode())
    assert run['document']['document_id'] == export_job.document_id(PRINT_ID)
    assert run['document']['standard'] == 'pdf_x4'
    assert world.queued_sweeps == 1


def test_the_captions_are_set_for_what_lies_under_them_before_the_program_draws_the_pages(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    measured: list[tuple[Path, Path, list[print_engine.GroundAsk], float]] = []

    def ground_cells(
        request: Path,
        asks: Sequence[print_engine.GroundAsk],
        input_dir: Path,
        **kw: Any,
    ) -> list[list[float]]:
        measured.append((request, input_dir, list(asks), kw['timeout_s']))
        return [[0.5] * (a.cols * a.rows) for a in asks]

    def apply(document: dict[str, Any], ground: Any) -> int:
        asked = print_engine.GroundAsk('p001_s1.jpg', 0.0, 0.5, 1.0, 1.0, 2, 3)
        assert ground([asked]) == [[0.5] * 6]
        document['pages'][0]['items'].append({'text': {'text': 'set', 'colour': '#111111'}})
        return 1

    monkeypatch.setattr(print_engine, 'ground_cells', ground_cells)
    monkeypatch.setattr(export_job.caption_contrast, 'apply', apply)
    _book(world, photos=2)
    _run(world)
    [run] = world.program_runs
    assert run['document']['pages'][0]['items'][-1] == {
        'text': {'text': 'set', 'colour': '#111111'}
    }
    [(request, inputs, asks, timeout)] = measured
    assert (request.name, inputs.name) == ('ground.json', 'in')
    assert [a.file for a in asks] == ['p001_s1.jpg']
    assert 0 < run['timeout'] <= timeout  # the same clock: the ground is measured first
    assert (
        'p001_s1.jpg' in run['files']
    )  # the crops the correction read are the ones the program gets


def test_each_photo_is_cut_in_one_engine_call_for_all_its_slots_at_its_ladder_side(
    world: World,
) -> None:
    _book(world, photos=3, slots_per_page=2)
    _run(world)
    assert [image for image, _ in world.engine_calls] == [f'{n:032x}' for n in (1, 2, 3)]
    for _image, cuts in world.engine_calls:
        assert len(cuts) == 2
        assert {c.max_side for c in cuts} == {3000}  # 216 mm is 8.5 in: 2,551 px, the 3,000 rung


def test_the_forget_names_exactly_the_crops_the_job_cut_and_never_a_slideshow_crop(
    world: World,
) -> None:
    _book(world, photos=2)
    # the library already holds a slideshow crop of photo 1 and, by chance, the ladder crop of photo 2
    slideshow = world.crop_path(
        f'{1:032x}', CropCut((0.0, 0.0, 1.0, 1.0), max_side=SLIDESHOW_SIDE).name
    )
    slideshow.write_bytes(b'slideshow')
    cached = CropCut((0.0, 0.0, 1.0, 1.0), max_side=3000)
    world.crop_path(f'{2:032x}', cached.name).write_bytes(b'already there')
    _run(world)
    [forgotten] = world.forgotten
    assert set(forgotten) == {
        f'{1:032x}'
    }  # photo 2's crop was there before the job: not the job's to forget
    assert forgotten[f'{1:032x}'] == [CropCut((0.0, 0.0, 1.0, 1.0), max_side=3000).name]
    assert slideshow.read_bytes() == b'slideshow'
    assert world.crop_path(f'{2:032x}', cached.name).exists()


def test_a_slot_with_a_stale_photo_refuses_and_writes_nothing(world: World) -> None:
    _book(world, photos=3)
    world.stale = True
    with pytest.raises(JobFailedError) as caught:
        _run(world)
    assert caught.value.code == 'print_stale_slots'
    assert world.engine_calls == []
    assert world.program_runs == []
    assert world.failed == 'print_stale_slots'
    assert not (world.store.root / _keys().final).exists()


def test_a_document_changed_since_the_press_is_not_printed(world: World) -> None:
    _book(world, photos=1)
    world.revision = 4
    with pytest.raises(JobFailedError) as caught:
        _run(world)
    assert caught.value.code == 'print_changed'
    assert world.engine_calls == []


def test_a_cancelled_job_leaves_no_file_and_no_part_file(world: World) -> None:
    _book(world, photos=45)
    world.cancel_at_slice = 1  # after the first twenty photos
    result = _run(world)
    assert result == {'cancelled': True}
    assert world.done is None
    assert world.failed == 'cancelled'
    assert not (world.store.root / _keys().final).exists()
    assert not (world.store.root / _keys().part).exists()
    assert world.program_runs == []
    assert len(world.engine_calls) == 20
    assert world.forgotten
    assert sum(len(v) for v in world.forgotten[0].values()) == 20


def test_a_program_that_is_cancelled_while_it_runs_leaves_no_part_file(world: World) -> None:
    _book(world, photos=2)
    world.program_error = print_engine.PrintEngineError('cancelled')
    assert _run(world) == {'cancelled': True}
    assert not (world.store.root / _keys().part).exists()
    assert world.failed == 'cancelled'


def test_a_program_that_refuses_fails_the_job_with_its_sentence_and_leaves_nothing(
    world: World,
) -> None:
    _book(world, photos=2)
    world.program_error = print_engine.PrintEngineError('image_aspect', log_message='p001_s1.jpg')
    with pytest.raises(JobFailedError) as caught:
        _run(world)
    assert caught.value.code == 'image_aspect'
    assert 'p001' not in str(caught.value)
    assert world.failed == 'image_aspect'
    assert not (world.store.root / _keys().final).exists()


def test_progress_is_written_every_twenty_photos(world: World) -> None:
    _book(world, photos=45)
    _run(world)
    cutting = [(done, total) for done, total, stage in world.progress if stage == 'cutting']
    assert cutting == [(20, 45), (40, 45), (45, 45)]


def test_the_program_gets_the_jobs_remaining_time_not_a_fixed_one(world: World) -> None:
    _book(world, photos=1)
    _run(world)
    [run] = world.program_runs
    assert 0 < run['timeout'] <= export_job.EXPORT_SOFT_LIMIT_S - export_job.LIMIT_MARGIN_S


def test_prints_are_tagged_and_packed_with_stored_entries_named_by_file_and_size(
    world: World,
) -> None:
    world.media, world.kind = 'zip', 'prints'
    world.layout = {
        'pages': [
            _page([_slot('s1', 1, [0.0, 0.0, 101.6, 152.4], FULL)], page_id='p1', trim_mm=[101.6, 152.4], bleed_mm=0.0),
            _page([_slot('s1', 1, [0.0, 0.0, 127.0, 177.8], FULL)], page_id='p2', trim_mm=[127.0, 177.8], bleed_mm=0.0),
            _page([_slot('s1', 2, [0.0, 0.0, 101.6, 152.4], FULL)], page_id='p3', trim_mm=[101.6, 152.4], bleed_mm=0.0),
        ]
    }  # fmt: skip
    world.n_photos = 2
    result = _run(world)
    assert result['media'] == 'zip'
    assert world.tagged == ['p001_s1.jpg', 'p002_s1.jpg', 'p003_s1.jpg']
    assert world.program_runs == []  # no PDF for prints
    with zipfile.ZipFile(world.store.root / _keys('zip').final) as pack:
        assert pack.namelist() == [
            'IMG_0001_4x6_in.jpg', 'IMG_0001_5x7_in.jpg', 'IMG_0002_4x6_in.jpg', 'manifest.json',
        ]  # fmt: skip
        assert {i.compress_type for i in pack.infolist()} == {zipfile.ZIP_STORED}
        assert pack.read('IMG_0001_4x6_in.jpg').startswith(b'TAGGED JPEG ')
        manifest = json.loads(pack.read('manifest.json'))
    assert manifest['n_files'] == 3
    assert [f['size'] for f in manifest['files']] == ['4x6_in', '5x7_in', '4x6_in']
    assert 'GPS' not in json.dumps(manifest)


def test_metric_prints_are_cut_at_their_exact_pixels_and_a_book_still_at_its_rung(
    world: World,
) -> None:
    world.media, world.kind = 'zip', 'prints'
    world.layout = {
        'pages': [
            _page([_slot('s1', k, [0.0, 0.0, w, h], FULL)], page_id=f'p{k}', trim_mm=[h, w], bleed_mm=0.0)
            for k, (w, h) in enumerate([(150.0, 100.0), (180.0, 130.0), (300.0, 200.0)], start=1)
        ]
    }  # fmt: skip
    world.n_photos = 3
    _run(world)
    sides = {image: {c.max_side for c in cuts} for image, cuts in world.engine_calls}
    # 300 mm is 3,543.3 px at 300 ppi: asked a whole pixel up so the slot is never under 300 ppi
    assert sides == {f'{1:032x}': {1772}, f'{2:032x}': {2126}, f'{3:032x}': {3544}}


def test_a_re_export_keeps_the_pdf_document_id_of_the_print() -> None:
    assert export_job.document_id(PRINT_ID) == export_job.document_id(PRINT_ID)
    assert export_job.document_id(PRINT_ID) != export_job.document_id(OUTPUT_ID)
    assert str(uuid.UUID(export_job.document_id(PRINT_ID))) == export_job.document_id(PRINT_ID)
