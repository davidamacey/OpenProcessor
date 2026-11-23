"""What ingest stores for a library project: the engine stage's faces and text, and the group's rows."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from curation.engine_answer import engine_answer
from curation.engine_fakes import engine_service

from src.clients import frame_engine
from src.config.project_context import bind_project
from src.domain import frame_engine_wire as wire
from src.services.curation import ingest_gpu_decode
from src.services.curation.ingest_gpu_decode import EngineFailure, EngineStaged
from src.services.models import model_wait


if TYPE_CHECKING:
    from collections.abc import Iterator

    from src.config.projects import ProjectRecord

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


def _answer(
    plan: wire.EnginePlan, *, faces: int = 2, failed: str | None = None, lines: int = 2
) -> frame_engine.EngineAnswer:
    """The fake engine's answer for ``plan`` with face and text tensors the plan asks for."""
    base = engine_answer(plan, W, H, failed_branch=failed)
    out: dict[str, Any] = dict(base.outputs)
    if plan.runs('faces') and failed != 'faces':
        out.update(
            {
                wire.FACE_BOXES: BOXES[:faces],
                wire.FACE_SCORES: np.array([0.9, 0.8], np.float32)[:faces],
                wire.FACE_LANDMARKS: LANDMARKS[:faces],
                wire.FACE_BLUR_SUMS: np.zeros((faces, 3), np.int64),
                wire.FACE_OVERFLOW: np.array([0], np.int32),
                wire.FACE_EMBEDDINGS: _vectors(faces),
                wire.FACE_EMBEDDED: np.ones(faces, np.bool_),
            }
        )
    if plan.runs('ocr') and failed != 'ocr':
        quads = np.array(
            [[100, 100, 500, 100, 500, 200, 100, 200], [100, 300, 300, 300, 300, 400, 100, 400]],
            np.float32,
        )
        out.update(
            {
                wire.OCR_QUADS: quads[:lines],
                wire.OCR_TEXTS: np.array([b'MAIN ST', b'open'], np.object_)[:lines],
                wire.OCR_SCORES: np.array([0.95, 0.9], np.float32)[:lines],
                wire.OCR_CHAR_MIN: np.array([0.9, 0.8], np.float32)[:lines],
                wire.OCR_DET_SCORES: np.array([0.7, 0.6], np.float32)[:lines],
                wire.OCR_OVERFLOW: np.array([0], np.int32),
            }
        )
    return frame_engine.EngineAnswer(wire.STATUS_OK, base.decode_route, base.branches, out)


class Calls:
    """Stands in for ``call_engine``: records what the stage asked and answers ``make(plan)``."""

    def __init__(self, **options: Any) -> None:
        self.options = options
        self.plans: list[wire.EnginePlan] = []
        self.tolerated: list[frozenset[str]] = []

    async def __call__(self, _pool: Any, _photo: Any, plan: wire.EnginePlan, **kw: Any) -> Any:
        self.plans.append(plan)
        self.tolerated.append(kw.get('tolerate', frozenset()))
        return _answer(plan, **self.options)


def _stage(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, **options: Any) -> tuple[Any, Calls]:
    svc, *_ = engine_service(tmp_path)
    calls = Calls(**options)
    monkeypatch.setattr(ingest_gpu_decode, 'call_engine', calls)
    return svc, calls


async def _run(svc: Any) -> EngineStaged | EngineFailure:
    return await ingest_gpu_decode.run_engine_stage(svc, PHOTO, 'a' * 32)  # type: ignore[arg-type]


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
    assert calls.tolerated[0] == frozenset({'faces', 'face_embed', 'ocr'})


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
