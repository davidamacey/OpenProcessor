"""A promote stores the ``models`` row with the file the 0.8.0 engine loads, not a 0.7.0 engine name.

The promoted version folder holds ``model.safetensors`` and ``model.json``
(``src/services/models/model_folder.py``); ``models.artifact_storage_key`` names the weights file.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from promote.conftest import make_plan

from src.services.models import model_folder
from src.services.training import promote_job


if TYPE_CHECKING:
    from src.db.repos import models as repo


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def run_sync(self, work: Any) -> None:
        return None


@pytest.mark.asyncio
async def test_the_stored_artifact_is_the_weights_file_of_the_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[repo.NewModel] = []

    async def record_promotion(_session: Any, *, model: repo.NewModel, **_: Any) -> Any:
        seen.append(model)
        return (
            SimpleNamespace(id=uuid.uuid4(), labels=('car', 'truck')),
            SimpleNamespace(id=uuid.uuid4(), class_remap=None),
        )

    monkeypatch.setattr(promote_job.repo, 'record_promotion', record_promotion)
    monkeypatch.setattr(promote_job.runs_repo, 'link_model', lambda *_a, **_k: True)
    plan, _payload = make_plan()
    recorder = promote_job.DbPromotionRecorder(
        cast('Any', _Session),
        project_id=uuid.uuid4(),
        job_id=uuid.uuid4(),
        plan=plan,
        requested_by='job',
    )

    await recorder.record(served_name='cars__det', triton_version=3)

    assert seen[0].artifact_storage_key == f'models/cars__det/3/{model_folder.WEIGHTS_FILE}'
