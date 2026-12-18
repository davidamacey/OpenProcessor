"""The plan the R1e answer writer sends is the one the ingest builds for a workspace that detects and embeds.

The writer's stand-in service carried no recipe after the plan builder started reading one, so the rust-stack
tier failed before its first photo (``AttributeError: 'types.SimpleNamespace' object has no attribute
'recipe'``, round RR4, 17 Dec 2026). The script binds no project, so the test runs unbound (``unbound``): with
the default project the autouse fixture binds, it passed while the script still raised ``ProjectNotBoundError``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final

import pytest

from scripts.bench.frame_engine_client_answers import engine_service, main
from src.config import DetectionProfile
from src.services.curation import ingest_gpu_decode


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.frame_engine_branch_status import BranchState
    from src.domain.frame_engine_wire import EnginePlan


@pytest.mark.unbound
def test_the_writer_plan_detects_and_embeds_the_frame_and_every_box() -> None:
    profile = DetectionProfile(
        name='sweep',
        detector_model='yolov11_small_trt_end2end',
        input_size=640,
        letterbox_fill=(114, 114, 114),
    )
    plan = ingest_gpu_decode.ingest_engine_plan(engine_service(profile))
    assert plan.branches == ('detect', 'embed_frame', 'embed_crops')
    assert plan.detector is not None
    assert plan.crop_embed is not None


class _Control:
    """The engine's model control: ``ready`` models serve, every load is recorded in ``calls``."""

    def __init__(self, ready: set[str], calls: list[str]) -> None:
        self.ready = ready
        self.calls = calls

    async def is_ready(self, name: str) -> bool:
        return name in self.ready

    async def load(self, name: str) -> None:
        self.calls.append(f'load {name}')
        self.ready.add(name)


class _Pool:
    async def close(self) -> None:
        return None


def _write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    branches: dict[str, tuple[BranchState, str]],
    ready: set[str],
) -> tuple[int, list[str], list[dict[str, Any]]]:
    """Run the writer on one photo against a stand-in engine; its exit code, the engine calls, the lines."""
    from src.clients import engine_control, frame_engine

    calls: list[str] = []

    async def open_pool(**_kwargs: Any) -> _Pool:
        return _Pool()

    async def process(_pool: _Pool, _photo: bytes, plan: EnginePlan) -> frame_engine.EngineAnswer:
        calls.append('process')
        return frame_engine.EngineAnswer('ok', 'gpu', branches, {})

    monkeypatch.setattr(engine_control, 'EngineControl', lambda _url: _Control(ready, calls))
    monkeypatch.setattr(frame_engine, 'open_pool', open_pool)
    monkeypatch.setattr(frame_engine, 'process', process)
    photo = tmp_path / 'p.jpg'
    photo.write_bytes(b'not decoded here')
    (tmp_path / 'list.txt').write_text(f'{photo}\n')
    out = tmp_path / 'out.jsonl'
    rc = main(
        [
            '--url',
            '127.0.0.1:9',
            '--list',
            str(tmp_path / 'list.txt'),
            '--out',
            str(out),
            '--detector',
            'yolov11_small_trt_end2end',
        ]
    )
    return rc, calls, [json.loads(line) for line in out.read_text().splitlines()]


ALL_RAN: Final[dict[str, tuple[BranchState, str]]] = {
    'detect': ('ok', ''),
    'embed_frame': ('ok', ''),
    'embed_crops': ('ok', ''),
}


@pytest.mark.unbound
def test_the_writer_loads_the_plan_models_the_engine_does_not_serve_before_the_first_photo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """RR5 audit L5: the GPU stack's small preload has no crop encoder, and the writer never loaded it."""
    ready = {'yolov11_small_trt_end2end', ingest_gpu_decode.PE_IMAGE_MODEL}
    rc, calls, lines = _write(monkeypatch, tmp_path, ALL_RAN, ready)
    assert calls == [f'load {ingest_gpu_decode.PE_CROP_MODEL}', 'process']
    assert rc == 0
    assert 'expected' in lines[1]


@pytest.mark.unbound
def test_a_decoded_photo_with_a_branch_that_did_not_run_fails_the_writer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A crop branch answered with an error has no vectors, and the Rust test compares vectors only when present."""
    branches: dict[str, tuple[BranchState, str]] = {
        **ALL_RAN,
        'embed_crops': ('error', 'model pe_crop_encoder is not ready'),
    }
    ready = {'yolov11_small_trt_end2end', ingest_gpu_decode.PE_IMAGE_MODEL}
    ready.add(ingest_gpu_decode.PE_CROP_MODEL)
    rc, _calls, lines = _write(monkeypatch, tmp_path, branches, ready)
    assert rc == 1
    assert 'expected' not in lines[1]
    assert 'embed_crops=error model pe_crop_encoder is not ready' in lines[1]['error']
