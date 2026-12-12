"""``GET /curation/projects/{project}/models/status`` carries each model's accuracy row from the engine's accuracy
series: present for a model the engine measured or reported "not measured", absent when the engine's metrics were
unreadable (so the page shows nothing rather than a false "not measured")."""

from __future__ import annotations

from typing import Any

import pytest

from src.schemas.curation.models_status import ModelsStatusResponse
from src.services.models.server_status import ServerProbe


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.usefixtures('no_other_projects', 'reference_region_profile'),
]

DET = 'paddleocr_rec_trt_uint8'
ROW = {
    'measured': True,
    'warning': True,
    'executor': 'rust',
    'precision': 'fp16',
    'metric': 'det_line_hmean',
    'dataset': 'COCO-Text',
    'ratio': 0.97,
    'delta_points': -3.1,
    'measured_on': '2026-12-11',
    'text': 'Accuracy warning: FP16 -3.1 pts line hmean vs FP32 on COCO-Text',
}


async def _status(
    monkeypatch: pytest.MonkeyPatch, accuracy: dict[str, dict[str, Any]] | None
) -> dict[str, Any]:
    import src.routers.curation.models as models_mod

    async def probe() -> ServerProbe:
        states = {DET: {'name': DET, 'version': '1', 'state': 'READY'}}
        return ServerProbe('frame-engine:8001', True, states, accuracy=accuracy)

    monkeypatch.setattr(models_mod, 'probe_engine', probe)
    result = await models_mod.models_status(None)  # type: ignore[arg-type]
    return {m['name']: m for m in result['models']}


async def test_a_measured_model_carries_its_accuracy_row(monkeypatch: pytest.MonkeyPatch) -> None:
    models = await _status(monkeypatch, {DET: ROW})
    assert models[DET]['accuracy'] == ROW
    assert all('accuracy' not in m for name, m in models.items() if name != DET)
    wire = ModelsStatusResponse.model_validate({'models': [models[DET]]})
    assert wire.models[0].accuracy is not None
    assert wire.models[0].accuracy.warning is True


async def test_unreadable_engine_metrics_leave_the_key_out(monkeypatch: pytest.MonkeyPatch) -> None:
    models = await _status(monkeypatch, None)
    assert all('accuracy' not in m for m in models.values())
