"""A request that sends a field under its old name is refused with 422 naming the new one.

One test per renamed request field (plan 32, section 7): the promote body, the upload form, a custom
model of a bake-off run and a configured baseline model. No old value is read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _full_app import full_app
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.schemas.bakeoff.models import BaselineModel
from src.schemas.bakeoff.run import BakeoffRunRequest
from src.schemas.train_promote import PromoteRequest
from src.services.models import model_export, model_export_jobs


if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel


def _post(model: type[BaseModel], body: dict[str, Any]) -> tuple[int, str]:
    """``body`` to a route that takes ``model``, as the routes of the product do."""
    app = FastAPI()

    def route(payload: Any) -> None:
        del payload

    # the model under test is the body's type; postponed annotations cannot name a local variable
    route.__annotations__['payload'] = model
    app.post('/x')(route)
    response = TestClient(app).post('/x', json=body)
    return response.status_code, response.text


def test_promote_refuses_the_old_name_field() -> None:
    status, text = _post(PromoteRequest, {'triton_name': 'cars'})
    assert status == 422
    assert '`triton_name` was renamed: send `served_name` instead' in text


def test_a_custom_bakeoff_model_refuses_the_old_model_field() -> None:
    model = {'source': 'custom', 'name': 'm', 'backend': 'frame_engine', 'triton_model': 'cars'}
    status, text = _post(BakeoffRunRequest, {'models': [model]})
    assert status == 422
    assert '`triton_model` was renamed: send `served_model` instead' in text


def test_a_configured_baseline_model_refuses_the_old_model_field() -> None:
    status, text = _post(
        BaselineModel, {'name': 'm', 'backend': 'frame_engine', 'triton_model': 'c'}
    )
    assert status == 422
    assert '`triton_model` was renamed: send `served_model` instead' in text


def test_the_upload_form_refuses_the_old_name_field(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(model_export_jobs, '_consumer_listens', lambda: True)
    monkeypatch.setattr(model_export, 'PYTORCH_MODELS_DIR', tmp_path / 'pytorch_models')
    client = TestClient(full_app(), raise_server_exceptions=False)
    response = client.post(
        '/models/upload',
        files={'file': ('car.pt', b'x' * 2000, 'application/octet-stream')},
        data={'triton_name': 'cars'},
    )
    assert response.status_code == 422, response.text
    assert response.json()['detail'] == '`triton_name` was renamed: send `served_name` instead'
    assert not (tmp_path / 'pytorch_models').exists()


@pytest.mark.parametrize(
    'model',
    [
        {'source': 'custom', 'name': 'm', 'backend': 'triton'},
        {
            'source': 'custom',
            'name': 'm',
            'backend': 'two-stage',
            'backend_options': {'secondary_backend': 'triton'},
        },
    ],
)
def test_a_custom_bakeoff_model_with_the_old_backend_value_is_refused(
    model: dict[str, Any],
) -> None:
    status, text = _post(BakeoffRunRequest, {'models': [model]})

    assert status == 422
    assert 'backend `triton` was renamed: send `frame_engine` instead' in text


def test_a_baseline_model_with_the_old_backend_value_is_refused() -> None:
    status, text = _post(BaselineModel, {'name': 'm', 'backend': 'triton'})

    assert status == 422
    assert 'backend `triton` was renamed: send `frame_engine` instead' in text
