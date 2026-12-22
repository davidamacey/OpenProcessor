"""The engine plan of a library's ingest, and what must be loaded before it is sent."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from curation.engine_fakes import engine_service
from tritonclient.utils import InferenceServerException

from src.config.faces import FRAME_ENGINE_FACE_MODELS
from src.domain import frame_engine_wire as wire
from src.services.curation import ingest_gpu_decode
from src.services.engine_faces import FACE_CONFIDENCE, face_spec
from src.services.engine_inference import ocr_spec


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _fresh_ready_cache() -> None:
    ingest_gpu_decode._READY.clear()


def test_a_library_plan_adds_faces_face_vectors_and_text_with_the_existing_specs(tmp_path) -> None:
    svc, *_ = engine_service(tmp_path, kind='library')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, library=True)
    assert plan.branches == (
        'detect', 'embed_frame', 'embed_crops', 'faces', 'face_embed', 'expressions', 'ocr', 'signals',
    )  # fmt: skip
    assert plan.faces == face_spec(FACE_CONFIDENCE)
    assert plan.ocr == ocr_spec()


def test_faces_off_drops_the_two_face_branches_and_nothing_else(tmp_path, monkeypatch) -> None:
    svc, *_ = engine_service(tmp_path, kind='library')
    on = ingest_gpu_decode.ingest_engine_plan(svc, library=True)
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    off = ingest_gpu_decode.ingest_engine_plan(svc, library=True)
    assert off.branches == ('detect', 'embed_frame', 'embed_crops', 'ocr', 'signals')
    assert off.faces is None
    assert off.ocr == on.ocr
    assert off.detector == on.detector
    assert off.embed == on.embed
    assert off.crop_embed == on.crop_embed


def test_the_plan_of_a_workspace_is_todays(tmp_path) -> None:
    svc, *_ = engine_service(tmp_path)
    plan = ingest_gpu_decode.ingest_engine_plan(svc)
    assert plan == ingest_gpu_decode.ingest_engine_plan(svc, library=False)
    assert plan.branches == ('detect', 'embed_frame', 'embed_crops')
    assert plan.faces is None
    assert plan.ocr is None


def test_a_library_plan_survives_the_engine_wire(tmp_path) -> None:
    svc, *_ = engine_service(tmp_path, kind='library')
    plan = ingest_gpu_decode.ingest_engine_plan(svc, library=True)
    assert wire.parse_plan(plan.to_json().encode(), has_boxes=False, derived_work=False) == plan


def test_the_plan_build_cases_file_is_current_and_has_a_library_case_per_policy() -> None:
    script = ROOT / 'scripts' / 'codegen' / 'frame_engine_plan_build_cases.py'
    done = subprocess.run(
        [sys.executable, str(script), '--check'],
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    cases = json.loads((ROOT / 'contracts/json/frame_engine_plan_build_cases.json').read_text())
    library = {c['id']: c for c in cases['library_ingest']}
    ids = [c['id'] for c in cases['ingest']]
    assert set(library) == {f'library_{i}' for i in ids} | {f'library_{i}_faces_off' for i in ids}
    for case_id, case in library.items():
        plan = wire.parse_plan(case['text'].encode(), has_boxes=False, derived_work=False)
        assert plan.ocr is not None
        assert plan.runs('signals')
        assert (plan.faces is None) == case_id.endswith('_faces_off')
    # the workspace cases are unchanged in kind: none of them carries a face or text branch
    for case in cases['ingest']:
        assert '"faces"' not in case['text']
        assert '"ocr"' not in case['text']
        assert '"signals"' not in case['text']


@pytest.mark.asyncio
async def test_a_library_with_faces_loads_the_face_models_before_it_is_ready(
    tmp_path, bound_library
) -> None:
    svc, frame_engine, _engine, _sizes = engine_service(tmp_path)
    assert await ingest_gpu_decode.engine_ready(svc) is True
    assert set(frame_engine.loaded) >= FRAME_ENGINE_FACE_MODELS


@pytest.mark.asyncio
async def test_a_workspace_loads_no_face_model(tmp_path, bound_workspace) -> None:
    svc, frame_engine, _engine, _sizes = engine_service(tmp_path)
    assert await ingest_gpu_decode.engine_ready(svc) is True
    assert not FRAME_ENGINE_FACE_MODELS & set(frame_engine.loaded)


@pytest.mark.asyncio
async def test_a_library_with_faces_off_loads_no_face_model(
    tmp_path, bound_library, monkeypatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    svc, frame_engine, _engine, _sizes = engine_service(tmp_path)
    assert await ingest_gpu_decode.engine_ready(svc) is True
    assert not FRAME_ENGINE_FACE_MODELS & set(frame_engine.loaded)


@pytest.mark.asyncio
async def test_a_face_model_that_will_not_load_means_not_ready_never_a_failed_face_row(
    tmp_path, bound_library
) -> None:
    svc, frame_engine, _engine, _sizes = engine_service(tmp_path)

    async def load_model(model: str) -> None:
        if model in FRAME_ENGINE_FACE_MODELS:
            raise InferenceServerException('model is loading')
        frame_engine.loaded.append(model)

    frame_engine.load_model = load_model
    assert await ingest_gpu_decode.engine_ready(svc) is False
    assert ingest_gpu_decode._READY == {}
