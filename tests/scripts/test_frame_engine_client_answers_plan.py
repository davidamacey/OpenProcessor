"""The plan the R1e answer writer sends is the one the ingest builds for a workspace that detects and embeds.

The writer's stand-in service carried no recipe after the plan builder started reading one, so the rust-stack
tier failed before its first photo (``AttributeError: 'types.SimpleNamespace' object has no attribute
'recipe'``, round RR4, 17 Dec 2026). The script binds no project, so the test runs unbound (``unbound``): with
the default project the autouse fixture binds, it passed while the script still raised ``ProjectNotBoundError``.
"""

from __future__ import annotations

import pytest

from scripts.bench.frame_engine_client_answers import engine_service
from src.config import DetectionProfile
from src.services.curation import ingest_gpu_decode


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
