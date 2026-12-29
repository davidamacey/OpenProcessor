"""What ingest stores for a library project: the engine stage's faces and text, and the group's rows."""

from __future__ import annotations

import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from curation.engine_answer import engine_answer
from curation.engine_fakes import engine_service
from curation.ingest_fakes import bound_recipe

from src.clients import frame_engine
from src.config import DetectionProfile
from src.config.project_context import bind_project
from src.db.repos import analysers
from src.domain import (
    colours as colour_domain,
    frame_engine_outputs as engine_out,
    frame_engine_wire as wire,
)
from src.domain.capture_metadata import CaptureMetadata
from src.domain.content_ref import ContentRef
from src.domain.embedding_spaces import Role, Target
from src.domain.embedding_state import EMBEDDED
from src.domain.focus_grid import cell_edges, grid_shape, quantise
from src.services.curation import ingest_gpu_decode, ingest_index, ingest_library
from src.services.curation.ingest_gpu_decode import EngineCall, EngineFailure, EngineStaged
from src.services.curation.ingest_index import ImageContext, PreparedImage, commit_group
from src.services.curation.ingest_library import LibraryAnswer, face_id_of, library_answer
from src.services.curation.ingest_policy import EmbeddingPolicy, IngestPolicy
from src.services.curation.item_doc import DetectedItem
from src.services.models import model_wait
from src.services.near_duplicates.content_key import content_image_id


if TYPE_CHECKING:
    from collections.abc import Iterator

    from src.config.projects import ProjectRecord
    from src.domain.content_ref import PhotoFile
    from src.services.curation.ingest import CurationIngestService

PHOTO = SimpleNamespace(key='landing/a.jpg')
W, H = 4000, 3000

# two faces: pixel boxes and the five landmarks of each (eye, eye, nose, mouth, mouth)
BOXES = np.array([[400, 300, 800, 700], [2000, 1000, 2300, 1400]], np.float32)
LANDMARKS = np.array(
    [
        [480, 420, 720, 420, 600, 520, 500, 620, 700, 620],
        [2060, 1100, 2240, 1100, 2150, 1200, 2080, 1300, 2220, 1300],
    ],
    np.float32,
)


@pytest.fixture
def bound_library(library_record: ProjectRecord) -> Iterator[ProjectRecord]:
    """The library project, with the key the engine's derived-file spec names it by."""
    with bind_project(replace(library_record, lock_key=7)):
        yield library_record


@pytest.fixture
def bound_workspace(workspace_record: ProjectRecord) -> Iterator[ProjectRecord]:
    with bind_project(replace(workspace_record, lock_key=8)):
        yield workspace_record


def _vectors(n: int) -> np.ndarray:
    rows = np.zeros((n, 512), np.float32)
    for i in range(n):
        rows[i, i] = 2.0  # not unit: the stage normalises
    return rows


PLACEHOLDER = b'\x11\x22\x33'

# the sums of the 1024 x 768 picture a 4000 x 3000 frame is fitted to: pixels, Laplacian sum and
# sum of squares (sharpness 25.0), dark and bright counts (an eighth and three eighths: exposure 0.375)
_QUALITY_PIXELS = 1024 * 768
QUALITY_SUMS = np.array(
    [[_QUALITY_PIXELS, 0, _QUALITY_PIXELS * 25, _QUALITY_PIXELS // 8, _QUALITY_PIXELS * 3 // 8]],
    np.int64,
)
# the same picture's colours, the whole picture then its centre box (pixels per 100): blue, red, black
# (neutral, under its 0.35 bar) and pink, none unnamed. Strengths: blue 0.625, red 0.25
_COLOUR_SHARES = (
    {'blue': 55, 'red': 30, 'black': 10, 'pink': 5},
    {'blue': 70, 'red': 20, 'black': 5, 'pink': 5},
)


def _colour_counts() -> np.ndarray:
    out = np.zeros((2, colour_domain.CLASSES), np.int64)
    for row, shares in enumerate(_COLOUR_SHARES):
        for name, share in shares.items():
            out[row, colour_domain.index_of(name)] = _QUALITY_PIXELS * share // 100
    return out


COLOUR_COUNTS = _colour_counts()


def _sharpness_grid() -> np.ndarray:
    """The grid of the 1024 x 768 picture: every cell its own pixels and a variance of 25 (sums 0 and 25 * pixels)."""
    rows, cols = grid_shape(1024, 768)
    xs, ys = cell_edges(cols, 1024), cell_edges(rows, 768)
    cells = [
        [n := (xs[c + 1] - xs[c]) * (ys[r + 1] - ys[r]), 0, n * 25]
        for r in range(rows)
        for c in range(cols)
    ]
    return np.array(cells, np.int64).reshape(rows, cols, 3)


def _answer(
    plan: wire.EnginePlan,
    *,
    faces: int = 2,
    failed: str | None = None,
    lines: int = 2,
    placeholder: bytes | None = PLACEHOLDER,
) -> frame_engine.EngineAnswer:
    """The fake engine's answer for ``plan`` with face and text tensors the plan asks for, and the
    placeholder the engine adds to an answer to a request with ``derived`` (none when it has none)."""
    base = engine_answer(plan, W, H, failed_branch=failed)
    out: dict[str, Any] = dict(base.outputs)
    if placeholder is not None:
        out[engine_out.THUMBHASH] = [placeholder]
    if plan.runs('faces') and failed != 'faces':
        out.update(
            {
                engine_out.FACE_BOXES: BOXES[:faces],
                engine_out.FACE_SCORES: np.array([0.9, 0.8], np.float32)[:faces],
                engine_out.FACE_LANDMARKS: LANDMARKS[:faces],
                engine_out.FACE_BLUR_SUMS: np.zeros((faces, 3), np.int64),
                engine_out.FACE_OVERFLOW: np.array([0], np.int32),
                engine_out.FACE_EMBEDDINGS: _vectors(faces),
                engine_out.FACE_EMBEDDED: np.ones(faces, np.bool_),
            }
        )
    if plan.runs('expressions') and failed != 'expressions':
        out[engine_out.FACE_EXPRESSIONS] = np.array([[0.9, 0.1], [0.1, 0.9]], np.float32)[:faces]
        out[engine_out.FACE_EXPRESSED] = np.ones(faces, np.bool_)
    if plan.runs('ocr') and failed != 'ocr':
        quads = np.array(
            [[100, 100, 500, 100, 500, 200, 100, 200], [100, 300, 300, 300, 300, 400, 100, 400]],
            np.float32,
        )
        out.update(
            {
                engine_out.OCR_QUADS: quads[:lines],
                engine_out.OCR_TEXTS: np.array([b'MAIN ST', b'open'], np.object_)[:lines],
                engine_out.OCR_SCORES: np.array([0.95, 0.9], np.float32)[:lines],
                engine_out.OCR_CHAR_MIN: np.array([0.9, 0.8], np.float32)[:lines],
                engine_out.OCR_DET_SCORES: np.array([0.7, 0.6], np.float32)[:lines],
                engine_out.OCR_OVERFLOW: np.array([0], np.int32),
            }
        )
    if plan.runs('signals') and failed != 'signals':
        out[engine_out.QUALITY_SUMS] = QUALITY_SUMS
        out[engine_out.COLOUR_COUNTS] = COLOUR_COUNTS
        out[engine_out.SHARPNESS_GRID] = _sharpness_grid()
    return frame_engine.EngineAnswer(wire.STATUS_OK, base.decode_route, base.branches, out)


class Calls:
    """Stands in for ``call_engine_decoded``: records what the stage asked and answers ``make(plan)``."""

    def __init__(self, **options: Any) -> None:
        self.options = options
        self.plans: list[wire.EnginePlan] = []
        self.tolerated: list[frozenset[str]] = []

    async def __call__(self, _pool: Any, _photo: Any, plan: wire.EnginePlan, **kw: Any) -> Any:
        self.plans.append(plan)
        self.tolerated.append(kw.get('tolerate', frozenset()))
        return EngineCall(_answer(plan, **self.options), None)


def _stage(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, **options: Any) -> tuple[Any, Calls]:
    svc, *_ = engine_service(tmp_path)
    calls = Calls(**options)
    monkeypatch.setattr(ingest_gpu_decode, 'call_engine_decoded', calls)
    return svc, calls


async def _run(svc: Any) -> EngineStaged | EngineFailure:
    return await ingest_gpu_decode.run_engine_stage(svc, cast('PhotoFile', PHOTO), 'a' * 32)


@pytest.mark.asyncio
async def test_a_library_stage_reads_the_faces_and_the_text_of_the_answer(
    tmp_path, monkeypatch, bound_library
) -> None:
    svc, calls = _stage(tmp_path, monkeypatch)
    staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    lib = staged.frame.library
    assert lib is not None
    assert lib.faces_status == 'done'
    assert lib.faces_reason is None
    assert lib.faces is not None
    assert lib.faces['num_faces'] == 2
    assert lib.faces['face_boxes'][0] == pytest.approx([0.1, 0.1, 0.2, 0.2333333], abs=1e-6)
    assert lib.faces['face_scores'] == pytest.approx([0.9, 0.8])
    assert np.linalg.norm(lib.faces['face_embeddings'][0]) == pytest.approx(1.0)
    assert lib.text is not None
    assert lib.text['texts'] == ['MAIN ST', 'open']
    assert lib.text['boxes_normalized'][0] == pytest.approx(
        [0.025, 0.0333333, 0.125, 0.0666667], abs=1e-6
    )
    assert calls.plans[0].runs('faces')
    assert calls.tolerated[0] == frozenset({'faces', 'face_embed', 'expressions', 'ocr', 'signals'})


@pytest.mark.asyncio
async def test_a_workspace_stage_has_no_library_answer_and_tolerates_no_branch(
    tmp_path, monkeypatch, bound_workspace
) -> None:
    svc, calls = _stage(tmp_path, monkeypatch)
    staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    assert staged.frame.library is None
    assert not calls.plans[0].runs('faces')
    assert not calls.plans[0].runs('ocr')
    assert calls.tolerated[0] == frozenset()


@pytest.mark.asyncio
async def test_the_library_stage_reads_the_placeholder_of_the_answer(
    tmp_path, monkeypatch, bound_library
) -> None:
    svc, _ = _stage(tmp_path, monkeypatch)
    staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    assert staged.frame.thumbhash == PLACEHOLDER


@pytest.mark.asyncio
async def test_the_workspace_stage_reads_it_too(tmp_path, monkeypatch, bound_workspace) -> None:
    svc, _ = _stage(tmp_path, monkeypatch)
    staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    assert staged.frame.thumbhash == PLACEHOLDER


@pytest.mark.asyncio
async def test_an_answer_without_a_placeholder_leaves_it_none(
    tmp_path, monkeypatch, bound_library
) -> None:
    svc, _ = _stage(tmp_path, monkeypatch, placeholder=None)
    staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    assert staged.frame.thumbhash is None


@pytest.mark.asyncio
async def test_zero_faces_is_done_with_no_face(tmp_path, monkeypatch, bound_library) -> None:
    svc, _ = _stage(tmp_path, monkeypatch, faces=0, lines=0)
    staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    lib = staged.frame.library
    assert lib is not None
    assert lib.faces_status == 'done'
    assert lib.faces is not None
    assert lib.faces['num_faces'] == 0
    assert lib.text is not None
    assert lib.text['texts'] == []


@pytest.mark.asyncio
async def test_a_failed_faces_branch_on_a_ready_server_keeps_the_photo_and_says_failed(
    tmp_path, monkeypatch, bound_library
) -> None:
    svc, _ = _stage(tmp_path, monkeypatch, failed='faces')
    staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    lib = staged.frame.library
    assert lib is not None
    assert lib.faces_status == 'failed'
    assert lib.faces_reason == wire.MODEL_ERROR
    assert lib.faces is None
    assert lib.text is not None


@pytest.mark.asyncio
async def test_a_failed_text_branch_keeps_the_faces_and_writes_no_text(
    tmp_path, monkeypatch, bound_library
) -> None:
    svc, _ = _stage(tmp_path, monkeypatch, failed='ocr')
    staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    lib = staged.frame.library
    assert lib is not None
    assert lib.faces_status == 'done'
    assert lib.text is None


@pytest.mark.asyncio
async def test_a_failed_faces_branch_while_models_load_is_an_outage_not_a_face_row(
    tmp_path, monkeypatch, bound_library
) -> None:
    svc, _ = _stage(tmp_path, monkeypatch, failed='faces')
    loading = model_wait.ModelsState(
        3, ({'name': 'scrfd_10g_bnkps_uint8', 'state': 'LOADING', 'reason': ''},)
    )

    async def read_state(timeout_s: float = 0.0) -> model_wait.ModelsState:
        return loading

    monkeypatch.setattr(model_wait, 'read_models_state', read_state)
    out = await _run(svc)
    assert isinstance(out, EngineFailure)
    assert out.reason == ingest_gpu_decode.CALL_FAILED
    assert ingest_gpu_decode.engine_failure_kind(out) == 'engine_unavailable'
    assert 'scrfd_10g_bnkps_uint8' in out.detail


@pytest.mark.asyncio
async def test_faces_off_asks_for_no_face_branch_and_says_skipped(
    tmp_path, monkeypatch, bound_library
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    svc, calls = _stage(tmp_path, monkeypatch)
    staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    lib = staged.frame.library
    assert lib is not None
    assert lib.faces_status == 'skipped'
    assert lib.faces is None
    assert lib.text is not None
    assert not calls.plans[0].runs('faces')


# -- the group's transaction ------------------------------------------------------------------


class LibraryWrites:
    """The library repositories as recorders: each call lands in ``record.calls`` in order, so a
    test reads what ``_store_group`` asked of them and when."""

    def __init__(self, record: Any) -> None:
        self.record = record
        self.faces: list[dict[str, Any]] = []
        self.signals: list[dict[str, Any]] = []
        self.traits: list[dict[str, Any]] = []
        self.focus: list[dict[str, Any]] = []
        self.colours: dict[int, list[tuple[int, float]]] = {}
        self.text: dict[int, list[dict[str, Any]]] = {}
        self.refreshed: list[int] = []
        self.states: list[int] = []
        self.locked: list[int] = []
        self.announced: list[int] = []
        self.face_keys: dict[str, int] = {}

    async def upsert_results(self, _s: Any, _p: Any, writes: Any) -> int:
        for write in writes:
            if write.table == 'photo_signals':
                if write.rows:
                    self.record.calls.append(('upsert_signals', len(write.rows)))
                self.signals += [dict(r) for r in write.rows]
                continue
            if write.table == 'photo_face_traits':
                self.traits += [dict(r) for r in write.rows]
                continue
            if write.table == 'photo_focus_grids':
                self.focus += [dict(r) for r in write.rows]
                continue
            assert write.table == 'faces'
            if not write.rows:
                continue
            self.record.calls.append(('upsert_faces', len(write.rows)))
            for row in write.rows:
                # an upsert sets the columns the row names and keeps the others of a row that is there
                old = next((f for f in self.faces if f['face_id'] == row['face_id']), {})
                self.faces = [f for f in self.faces if f['face_id'] != row['face_id']] + [
                    {**old, **row}
                ]
                self.face_keys.setdefault(row['face_id'].hex, self.record._key())
        return sum(len(w.rows) for w in writes)

    async def replace_colours(self, _s: Any, _p: Any, colours: Any) -> None:
        self.record.calls.append(('replace_colours', sorted(colours)))
        self.colours = {k: [(h.index, h.strength) for h in v] for k, v in colours.items()}

    async def face_keys_by_id(self, _s: Any, _p: Any, ids: Any) -> dict[str, int]:
        self.record.calls.append(('face_keys_by_id', list(ids)))
        return {i: self.face_keys[i] for i in ids if i in self.face_keys}

    async def lock_faces(self, _s: Any, keys: Any) -> list[int]:
        self.record.calls.append(('lock_faces', list(keys)))
        self.locked = list(keys)
        return list(keys)

    async def store_face_states(self, _s: Any, _p: Any, keys: Any) -> int:
        self.record.calls.append(('store_face_states', list(keys)))
        self.states = list(keys)
        return len(keys)

    async def put_photo_text(self, _s: Any, _p: Any, analyser: int, lines: Any) -> None:
        self.record.calls.append(('put_photo_text', sorted(lines)))
        self.text = {k: [{**ln, 'analyser_id': analyser} for ln in v] for k, v in lines.items()}

    async def refresh(self, _s: Any, keys: Any) -> None:
        self.record.calls.append(('refresh', sorted(keys)))
        self.refreshed = sorted(keys)

    async def record_ledger(self, s: Any, p: Any, entries: Any) -> int:
        self.record.calls.append(('record_ledger', len(entries)))
        return await self.record_original(s, p, entries)

    async def announce(self, _s: Any, _p: Any, *, added: int = 0) -> None:
        self.announced.append(added)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.record_original = self.record.record_ledger
        monkeypatch.setattr(ingest_index, 'announce_library_changed', self.announce)
        monkeypatch.setattr(ingest_index, 'record_ledger', self.record_ledger)
        for name in (
            'upsert_results',
            'replace_colours',
            'face_keys_by_id',
            'lock_faces',
            'store_face_states',
            'put_photo_text',
        ):
            monkeypatch.setattr(ingest_library, name, getattr(self, name))
        monkeypatch.setattr(ingest_library, 'refresh_search_copy', self.refresh)
        monkeypatch.setattr(ingest_library, 'insert_vectors', self.record.insert_vectors)
        monkeypatch.setattr(analysers, 'get_or_create_analyser', self.record.get_or_create_analyser)


@pytest.fixture
def writes(record_rows: Any, monkeypatch: pytest.MonkeyPatch) -> LibraryWrites:
    record_rows.spaces.append(
        SimpleNamespace(
            id=uuid.uuid5(uuid.NAMESPACE_OID, 'face_space'),
            space_key='face_space',
            target=Target.FACE,
            role=Role.PRIMARY,
        )
    )
    recorder = LibraryWrites(record_rows)
    recorder.install(monkeypatch)
    return recorder


def _service() -> Any:
    async def location_policy() -> str:
        return 'drop'

    return SimpleNamespace(
        profile=DetectionProfile(
            name='primary',
            detector_model='det-a',
            detector_version='1',
            assigns_class=True,
            input_size=640,
            confidence_floor=0.25,
        ),
        later_profiles=(),
        suppression={},
        policy=IngestPolicy(embedding=EmbeddingPolicy(mode='all')),
        recipe=bound_recipe(kind='library'),
        location_policy=location_policy,
    )


def _library_answer(**kw: Any) -> LibraryAnswer:
    plan = ingest_gpu_decode.ingest_engine_plan(
        cast(
            'CurationIngestService',
            SimpleNamespace(
                profile=_service().profile,
                later_profiles=(),
                suppression={},
                policy=IngestPolicy(),
                recipe=bound_recipe(kind='library'),
            ),
        ),
        library=True,
    )
    return library_answer(
        _answer(plan, **kw), W, H, faces_on=True, expressions_on=plan.runs('expressions')
    )


def _photo(seed: str, answer: LibraryAnswer | None) -> PreparedImage:
    content = ContentRef.of_bytes(f'photo-{seed}'.encode())
    item = DetectedItem(
        bbox_pixel=(10.0, 10.0, 50.0, 60.0),
        score=0.9,
        class_id=1,
        class_name='car',
        box_detector='det-a',
        box_detector_version='1',
    )
    item.pe_embedding = np.full(3, 0.5, np.float32)
    item.embedding_state = EMBEDDED
    ctx = ImageContext(
        image_id=content_image_id(content.imohash),
        image_path=f'/p/{seed}.jpg',
        created=True,
        width=W,
        height=H,
        imohash=content.imohash,
        content=content,
        source='upload',
        gpu_frame=cast(
            'Any',
            SimpleNamespace(
                frame=1,
                storage_key=f'up/{seed}.jpg',
                photo_size=(W, H),
                grid_key='grid.jpg',
                thumbhash=PLACEHOLDER,
                library=answer,
            ),
        ),
        decode_route='gpu',
    )
    return PreparedImage(
        ctx,
        [item],
        [f'{seed}-0'],
        [[0.1, 0.1, 0.2, 0.2]],
        100.0,
        [50.0],
        np.ones(3, np.float32),
        [],
    )


def _ledger(record: Any, kind: str) -> dict[int, tuple[str, str | None]]:
    return {e.photo_key: (e.state, e.reason) for e in record.ledger if e.kind == kind}


@pytest.mark.asyncio
async def test_a_library_group_stores_faces_vectors_states_text_and_search_rows(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    one, two = _photo('one', _library_answer()), _photo('two', _library_answer(faces=1, lines=1))
    outcomes = await commit_group(_service(), [one, two])
    assert [o.result.status for o in outcomes] == ['success', 'success']
    assert writes.announced == [2], 'one library.changed for the group, counting its two photos'
    keys = {i: record_rows.photo_keys[p.ctx.image_id] for i, p in enumerate((one, two))}

    assert len(writes.faces) == 3
    by_photo = {k: [f for f in writes.faces if f['photo_key'] == k] for k in keys.values()}
    assert [len(by_photo[keys[0]]), len(by_photo[keys[1]])] == [2, 1]
    first = by_photo[keys[0]][0]
    assert first['face_id'] == face_id_of(one.ctx.image_id, 0)
    assert first['bbox'] == pytest.approx([0.1, 0.1, 0.2, 0.2333333], abs=1e-6)
    assert len(first['landmarks']) == 10
    assert first['det_score'] == pytest.approx(0.9)
    assert first['side_px'] == 400
    assert first['person_item_key'] is None
    assert first['yaw_deg'] == pytest.approx(0.0, abs=1.0)  # the nose sits between the eyes
    assert (
        first['analyser_id']
        == record_rows.analysers[('face_detector', 'scrfd_10g_bnkps_uint8', '1')]
    )

    face_vectors = record_rows.vectors_of('face_space')
    assert sorted(face_vectors) == sorted(writes.face_keys.values())
    assert face_vectors[writes.face_keys[first['face_id'].hex]][0] == pytest.approx(1.0)
    assert writes.states == sorted(writes.face_keys.values())
    assert writes.locked == writes.states

    assert sorted(writes.text) == sorted(keys.values())
    assert [ln['text'] for ln in writes.text[keys[0]]] == ['MAIN ST', 'open']
    assert [ln['text'] for ln in writes.text[keys[1]]] == ['MAIN ST']
    line = writes.text[keys[0]][0]
    assert line['box_norm'] == pytest.approx([0.025, 0.0333333, 0.125, 0.0666667], abs=1e-6)
    assert line['polygon'] == pytest.approx(
        [0.025, 0.0333333, 0.125, 0.0333333, 0.125, 0.0666667, 0.025, 0.0666667], abs=1e-6
    )
    assert line['det_score'] == pytest.approx(0.7)
    assert line['rec_score'] == pytest.approx(0.95)
    assert writes.refreshed == sorted(keys.values())


@pytest.mark.asyncio
async def test_the_library_writes_run_inside_the_one_group_before_its_ledger(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    await commit_group(_service(), [_photo('one', _library_answer())])
    names = [name for name, _ in record_rows.calls]
    # the pending face rows right after the insert, the group's ledger after the library writes
    assert names.count('record_ledger') == 2
    assert names.index('record_ledger') == names.index('insert_photos') + 1
    ledger_at = len(names) - 1 - names[::-1].index('record_ledger')
    for step in ('upsert_faces', 'lock_faces', 'store_face_states', 'put_photo_text', 'refresh'):
        assert names.index('insert_photos') < names.index(step) < ledger_at
    assert (
        names.index('upsert_faces') < names.index('lock_faces') < names.index('store_face_states')
    )
    assert names.index('put_photo_text') < names.index('refresh')


@pytest.mark.asyncio
async def test_every_new_library_photo_gets_a_face_detector_row_and_a_pending_grouping_row(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    done = _photo('done', _library_answer())
    none = _photo('none', _library_answer(faces=0, lines=0))
    broken = _photo('broken', _library_answer(failed='faces'))
    await commit_group(_service(), [done, none, broken])
    k = {
        n: record_rows.photo_keys[p.ctx.image_id]
        for n, p in (('d', done), ('n', none), ('b', broken))
    }

    assert _ledger(record_rows, 'face_detector') == {
        k['d']: ('done', None),
        k['n']: ('done', None),
        k['b']: ('failed', wire.MODEL_ERROR),
    }
    assert _ledger(record_rows, 'face_grouping') == dict.fromkeys(k.values(), ('pending', None))
    face_analyser = record_rows.analysers[('face_detector', 'scrfd_10g_bnkps_uint8', '1')]
    assert {e.analyser_id for e in record_rows.ledger if e.kind == 'face_detector'} == {
        face_analyser
    }
    grouping = record_rows.analysers[('face_grouping', 'face_grouping', 'arcface_w600k_r50')]
    assert record_rows.analyser_params[grouping] == {
        'auto_cosine': 0.45,
        'review_cosine': 0.30,
        'person_merge_cosine': 0.50,
    }
    assert {e.analyser_id for e in record_rows.ledger if e.kind == 'face_grouping'} == {grouping}
    # a failed branch stores no face of that photo
    assert {f['photo_key'] for f in writes.faces} == {k['d']}


@pytest.mark.asyncio
async def test_every_new_library_photo_gets_its_text_reader_row(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    """Audit B1: the ``text_read`` trigger of a rule waits for this row, and the meanings' keep-out band reads
    it to tell "no text found" from "text not read". Text read (with or without a line) is ``done``, a failed
    ``ocr`` branch is ``failed`` with the engine's reason, text reading off is ``skipped``."""
    lines = _photo('lines', _library_answer())
    blank = _photo('blank', _library_answer(faces=0, lines=0))
    broken = _photo('broken', _library_answer(failed='ocr'))
    off = _photo('off', replace(_library_answer(), text=None))
    await commit_group(_service(), [lines, blank, broken, off])
    k = {n: record_rows.photo_keys[p.ctx.image_id] for n, p in (('l', lines), ('b', blank), ('x', broken), ('o', off))}  # fmt: skip
    assert _ledger(record_rows, 'text_reader') == {
        k['l']: ('done', None),
        k['b']: ('done', None),
        k['x']: ('failed', wire.MODEL_ERROR),
        k['o']: ('skipped', 'stage_off'),
    }
    reader = record_rows.analysers[
        ('text_reader', 'frame_engine_photo_text', str(wire.PROTOCOL_VERSION))
    ]
    assert {e.analyser_id for e in record_rows.ledger if e.kind == 'text_reader'} == {reader}


@pytest.mark.asyncio
async def test_a_new_library_photo_with_no_library_answer_has_both_face_rows_pending(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    """INTERFACE section 7 (the M7 ruling): every path that adds a photo to a library writes its
    ``face_detector`` and ``face_grouping`` rows in the same transaction, so the hidden set of a
    person rule finds a photo not yet checked through the open rows of the ledger."""
    bare = _photo('bare', None)
    [outcome] = await commit_group(_service(), [bare])
    assert outcome.result.status == 'success'
    assert writes.faces == []
    key = record_rows.photo_keys[bare.ctx.image_id]
    assert _ledger(record_rows, 'face_detector') == {key: ('pending', None)}
    assert _ledger(record_rows, 'face_grouping') == {key: ('pending', None)}
    face_analyser = record_rows.analysers[('face_detector', 'scrfd_10g_bnkps_uint8', '1')]
    assert {e.analyser_id for e in record_rows.ledger if e.kind == 'face_detector'} == {
        face_analyser
    }


@pytest.mark.asyncio
async def test_a_new_workspace_photo_gets_no_face_ledger_row(
    record_rows: Any, bound_workspace
) -> None:
    await commit_group(_service(), [_photo('work', None)])
    assert record_rows.photo_keys
    assert not [e for e in record_rows.ledger if e.kind in ('face_detector', 'face_grouping')]


@pytest.mark.asyncio
async def test_faces_off_stores_text_and_says_skipped_with_a_skipped_grouping_row(
    record_rows: Any, writes: LibraryWrites, bound_library, monkeypatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    plan = ingest_gpu_decode.ingest_engine_plan(
        cast(
            'CurationIngestService',
            SimpleNamespace(
                profile=_service().profile,
                later_profiles=(),
                suppression={},
                policy=IngestPolicy(),
                recipe=bound_recipe(kind='library'),
            ),
        ),
        library=True,
    )
    answer = library_answer(_answer(plan), W, H, faces_on=False)
    photo = _photo('off', answer)
    await commit_group(_service(), [photo])
    key = record_rows.photo_keys[photo.ctx.image_id]
    assert _ledger(record_rows, 'face_detector') == {key: ('skipped', 'stage_off')}
    assert _ledger(record_rows, 'face_grouping') == {key: ('skipped', 'stage_off')}
    assert writes.faces == []
    assert record_rows.vectors_of('face_space') == {}
    assert sorted(writes.text) == [key]


@pytest.mark.asyncio
async def test_a_failed_text_branch_writes_no_text_row(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    await commit_group(_service(), [_photo('notext', _library_answer(failed='ocr'))])
    assert writes.text == {}
    assert not [c for c in record_rows.calls if c[0] == 'put_photo_text']


def _rows_of(answer: LibraryAnswer) -> Any:
    from src.services.curation.ingest_library import LibraryAnalysers, LibraryPhoto, library_rows

    return library_rows(
        [LibraryPhoto(7, 'ab' * 16, W, H, answer)],
        LibraryAnalysers(1, 2, 3, 4, expressions=6, focus=5),
    )


def test_a_failed_signals_branch_writes_a_row_with_no_colours_so_the_photo_is_counted() -> None:
    """A photo with no ``photo_signals`` row at all is invisible to the partial index of the photos without
    colours (``ix_photo_signals_no_colours``), so a failed branch leaves a row with NULL values and
    ``colours_read`` false."""
    answer = _library_answer(failed='signals')
    assert (answer.signals, answer.signals_failed) == (None, True)
    [row] = _rows_of(answer).signals
    assert (row['analyser_id'], row['sharpness'], row['exposure'], row['colours_read']) == (
        4, None, None, False,
    )  # fmt: skip
    assert _rows_of(answer).colours == {7: ()}, 'a failed branch leaves the photo no color rows'


def test_a_signals_branch_that_ran_or_was_not_asked_for_writes_no_failure_row() -> None:
    ran = _library_answer()
    assert ran.signals is not None
    assert not ran.signals_failed
    assert [r['photo_key'] for r in _rows_of(ran).signals] == [7]
    not_asked = LibraryAnswer(None, None, 'skipped')
    assert _rows_of(not_asked).signals == []


def test_face_ids_are_stable_for_the_same_photo_and_place() -> None:
    image_id = 'ab' * 16
    assert face_id_of(image_id, 0) == face_id_of(image_id, 0)
    assert len({face_id_of(image_id, i) for i in range(5)}) == 5
    assert face_id_of(image_id, 0) != face_id_of('cd' * 16, 0)


@pytest.mark.asyncio
async def test_the_same_bytes_again_store_no_second_face_or_row(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    photo = _photo('same', _library_answer())
    await commit_group(_service(), [photo])
    faces, ledger = list(writes.faces), list(record_rows.ledger)
    [again] = await commit_group(_service(), [_photo('same', _library_answer())])
    assert again.result.status == 'duplicate'
    assert writes.faces == faces
    assert record_rows.ledger == ledger


@pytest.mark.asyncio
async def test_a_library_without_its_face_space_is_refused_as_predating_the_record(
    record_rows: Any, monkeypatch: pytest.MonkeyPatch, bound_library
) -> None:
    [outcome] = await _commit_refused(_photo('nospace', _library_answer()))
    assert outcome == 'project_predates_record'


async def _commit_refused(photo: PreparedImage) -> list[str]:
    from src.core.exceptions import RequestRejectedError

    with pytest.raises(RequestRejectedError) as caught:
        await commit_group(_service(), [photo])
    return [caught.value.detail['error']]


@pytest.mark.asyncio
async def test_a_library_whose_face_table_is_missing_is_refused_as_predating_the_record(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    record_rows.missing_tables.add('face_space')
    [outcome] = await _commit_refused(_photo('notable', _library_answer()))
    assert outcome == 'project_predates_record'


@pytest.mark.asyncio
async def test_a_workspace_group_writes_exactly_what_it_wrote_before(
    record_rows: Any, writes: LibraryWrites, bound_workspace
) -> None:
    photo = _photo('ws', _library_answer())  # an answer a workspace never asks for is not stored
    [outcome] = await commit_group(_service(), [photo])
    assert outcome.result.status == 'success'
    names = {name for name, _ in record_rows.calls}
    assert not names & {
        'upsert_faces', 'face_keys_by_id', 'lock_faces', 'store_face_states', 'put_photo_text',
        'refresh', 'replace_colours',
    }  # fmt: skip
    # ``pose``, ``obb`` and ``classify`` are off in the default choice: the photo's rows say so (plan 13 section 4.6)
    assert {e.kind for e in record_rows.ledger} == {
        'renditions',
        'capture_parser',
        'classifier',
        'detector',
        'obb',
        'pose',
    }
    # the one column that differs from chapter 2: a workspace photo stores its placeholder too
    [(_, derivative)] = [r for r in record_rows.results if r[0] == 'photo_derivatives']
    assert derivative['thumbhash'] == PLACEHOLDER
    assert record_rows.vectors_of('face_space') == {}
    assert writes.faces == []
    assert not [
        k
        for k in record_rows.analysers
        if k[0] in ('face_detector', 'text_reader', 'face_grouping')
    ]


class _StopError(Exception):
    pass


async def _targets_checked(monkeypatch: pytest.MonkeyPatch) -> tuple[Target, ...]:
    from src.services.curation import ingest_finish

    asked: list[tuple[Target, ...]] = []

    async def require(*targets: Target) -> None:
        asked.append(targets)
        raise _StopError

    monkeypatch.setattr(ingest_finish, 'require_encoder_for', require)
    with pytest.raises(_StopError):
        await ingest_finish.finish_photos(_service(), [cast('Any', object())])
    [targets] = asked
    return targets


@pytest.mark.asyncio
async def test_a_library_ingest_checks_the_face_encoder_too(
    monkeypatch: pytest.MonkeyPatch, bound_library
) -> None:
    assert await _targets_checked(monkeypatch) == (Target.ITEM, Target.FACE)


@pytest.mark.asyncio
async def test_a_workspace_ingest_checks_the_item_encoder_only(
    monkeypatch: pytest.MonkeyPatch, bound_workspace
) -> None:
    assert await _targets_checked(monkeypatch) == (Target.ITEM,)


SIDECAR_EDITS = {
    'origin': 'a2f1c4d8-0000-4000-8000-000000000001',
    'title': 'Sunset',
    'keywords': ['Trip'],
}


def _edited(seed: str, edits: dict[str, Any] | None) -> PreparedImage:
    photo = _photo(seed, _library_answer())
    photo.ctx.capture = CaptureMetadata(exif_status='ok', exported_edits=edits)
    return photo


@pytest.mark.asyncio
async def test_a_photo_with_sidecar_edits_is_marked_pending_in_its_group_before_the_import(
    record_rows: Any, writes: LibraryWrites, bound_library, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The edits are imported after the commit; a process killed in between must leave the mark."""
    project = uuid.uuid4()

    async def bound() -> uuid.UUID:
        return project

    monkeypatch.setattr(ingest_index, 'bound_project_id', bound)
    seen: list[dict[int, tuple[str, str | None]]] = []

    async def import_edits(_project: Any, edits: Any) -> None:
        seen.append(_ledger(record_rows, 'sidecar_import'))
        assert len(edits) == 2  # the import skips a library's own export itself

    monkeypatch.setattr(ingest_index, 'import_after_commit', import_edits)
    edited = _edited('edited', SIDECAR_EDITS)
    plain = _edited('plain', None)
    own = _edited('own', {**SIDECAR_EDITS, 'origin': str(project)})
    await commit_group(_service(), [edited, plain, own])
    key = record_rows.photo_keys[edited.ctx.image_id]
    assert seen == [{key: ('pending', None)}]  # marked when the import starts; no other photo
    analyser = record_rows.analysers[('import', 'sidecar_import', '1')]
    assert {e.analyser_id for e in record_rows.ledger if e.kind == 'sidecar_import'} == {analyser}


# A stage the processing choice leaves out writes a skipped ledger row with the reason stage_off.
def _stage_off(*stages: Any) -> Any:
    svc = _service()
    svc.recipe = bound_recipe(*stages, kind='library')
    return svc


@pytest.mark.asyncio
@pytest.mark.usefixtures('writes', 'bound_library')
async def test_detect_off_writes_a_skipped_detector_row_for_each_new_photo(
    record_rows: Any,
) -> None:
    photo = _photo('one', _library_answer())
    await commit_group(_stage_off('detect'), [photo])
    key = record_rows.photo_keys[photo.ctx.image_id]
    assert _ledger(record_rows, 'detector') == {key: ('skipped', 'stage_off')}


@pytest.mark.asyncio
@pytest.mark.usefixtures('writes', 'bound_library')
async def test_detect_on_writes_a_done_detector_row(record_rows: Any) -> None:
    photo = _photo('one', _library_answer())
    await commit_group(_service(), [photo])
    key = record_rows.photo_keys[photo.ctx.image_id]
    assert _ledger(record_rows, 'detector') == {key: ('done', None)}


@pytest.mark.asyncio
@pytest.mark.usefixtures('writes', 'bound_library')
async def test_a_stored_photo_the_detector_ran_on_now_loses_its_stage_off_row(
    record_rows: Any,
) -> None:
    from src.db.repos.analysers import LedgerEntry

    photo = _photo('one', _library_answer())
    await commit_group(_stage_off('detect'), [photo])
    key = record_rows.photo_keys[photo.ctx.image_id]
    assert _ledger(record_rows, 'detector') == {key: ('skipped', 'stage_off')}
    again = _photo('one', _library_answer())
    again.ctx.created = False  # the photo is stored; a re-run of the detector reaches it
    record_rows.ledger.append(LedgerEntry(key, 'text_reader', 1, 'done'))  # another kind stays
    await commit_group(_service(), [again])
    assert _ledger(record_rows, 'detector').get(key) != ('skipped', 'stage_off')
    assert _ledger(record_rows, 'text_reader') == {key: ('done', None)}


@pytest.mark.asyncio
async def test_a_library_photo_stores_the_blink_and_smile_scores_the_counts_and_the_focus_grid(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    photo = _photo('expr', _library_answer())
    await commit_group(_service(), [photo])
    key = record_rows.photo_keys[photo.ctx.image_id]
    assert [f['eyes_closed'] for f in writes.faces] == pytest.approx([0.9, 0.1])
    assert [f['smile'] for f in writes.faces] == pytest.approx([0.1, 0.9])
    expressions = record_rows.analysers[
        ('face_expressions', 'frame_engine_face_expressions', str(wire.PROTOCOL_VERSION))
    ]
    assert writes.traits == [
        {
            'photo_key': key,
            'analyser_id': expressions,
            'judged_faces': 2,
            'closed_faces': 1,
            'smiling_faces': 1,
        }
    ]
    [grid] = writes.focus
    assert (grid['photo_key'], grid['cols'], grid['rows']) == (key, 32, 24)
    assert len(grid['grid']) == 32 * 24
    assert set(grid['grid']) == {quantise(25.0)}
    names = [name for name, _ in record_rows.calls]
    assert names.index('upsert_faces') < names.index('upsert_signals')


@pytest.mark.asyncio
async def test_a_failed_expressions_branch_keeps_the_faces_without_scores_and_writes_no_counts(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    photo = _photo('exprfail', _library_answer(failed='expressions'))
    await commit_group(_service(), [photo])
    assert len(writes.faces) == 2
    assert all('eyes_closed' not in f for f in writes.faces)
    assert writes.traits == []
