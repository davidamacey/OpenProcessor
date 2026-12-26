"""A workspace with ``face_traits`` whose face model call failed: the photo is stored without faces as long as the
engine answers for the plan's branches only (``faces`` and ``expressions``)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _content_fake import offline_files
from _switch_sets import faces_switch

from curation.engine_fakes import Engine, engine_service, register
from curation.ingest_fakes import _jpeg_bytes
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.processing_choice import resolve_choice


if TYPE_CHECKING:
    from _record_fake import Record

pytestmark = pytest.mark.usefixtures('offline_photos')

STAGES = {'detect', 'embed_frame', 'embed_crops', 'face_traits'}


FACES_FAILED = {
    'faces': ('error', wire.MODEL_ERROR),
    'expressions': ('error', wire.DEPENDENCY_FAILED),
}


class _FailedFaceModel(Engine):
    """An engine whose face model call failed: the plan's two face branches say so, and ``extra`` entries are
    answered on top."""

    def __init__(self, sizes: dict[bytes, tuple[int, int]], extra: dict[str, Any]) -> None:
        super().__init__('ok', sizes)
        self.states = {**FACES_FAILED, **extra}

    async def infer(self, model: str, inputs: list, outputs: list, **kw: Any) -> Any:
        result = await super().infer(model, inputs, outputs, **kw)
        asked = self.calls[-1]['plan'].branches
        states = {**dict.fromkeys(asked, ('ok', '')), **self.states}
        text = wire.encode_branch_status(states).encode()
        result.outputs[engine_out.BRANCH_STATUS] = np.array([text], dtype=np.object_)
        return result


async def _ingest_with_a_failed_face_model(tmp_path: Any, extra: dict[str, Any]) -> Any:
    svc, _frame_engine, _engine, sizes = engine_service(tmp_path)
    choice = resolve_choice('workspace', stages=STAGES, allowed=faces_switch(True))
    svc.recipe = dataclasses.replace(svc.recipe, choice=choice)
    svc.frame_engine = engine = _FailedFaceModel(sizes, extra)
    photo = register(sizes, _jpeg_bytes((640, 480), seed=81), (640, 480))
    result = await svc.ingest_batch(offline_files([photo]), ['/x/f.jpg'])
    assert engine.calls[0]['plan'].runs('faces')
    return result


@pytest.mark.asyncio
async def test_a_workspace_photo_whose_face_model_failed_is_stored_without_faces(
    tmp_path: Any, record_rows: Record
) -> None:
    """The answer carries the plan's branches and no other: the two face branches are tolerated."""
    result = await _ingest_with_a_failed_face_model(tmp_path, {})

    assert result.summary.successful == 1
    assert len(record_rows.detections) == 1


@pytest.mark.asyncio
async def test_an_answer_with_a_failed_branch_the_plan_never_asked_for_refuses_the_photo(
    tmp_path: Any, record_rows: Record
) -> None:
    """Fail closed: ``face_embed`` is no branch of a workspace plan and is not tolerated. An engine must not answer
    for it (``branch_status`` has one entry per requested branch)."""
    result = await _ingest_with_a_failed_face_model(
        tmp_path, {'face_embed': ('error', wire.DEPENDENCY_FAILED)}
    )

    assert (result.summary.successful, result.summary.failed) == (0, 1)
    assert 'face_embed' in result.results[0].error
    assert record_rows.detections == []
