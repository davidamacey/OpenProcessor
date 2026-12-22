"""#153: FastAPI deprecates its orjson response class. Nothing in ``src/`` may use
it, no request may emit a ``FastAPIDeprecationWarning``, and the JSON on the wire
must be the document the old serializer produced.

orjson itself is gone from the product (four unfixed advisories on the dumps and loads
paths we use), so the reference is the standard library: ``_old_model_bytes`` (validate
against the response model, dump in JSON mode) and ``_old_dict_bytes``
(``jsonable_encoder``, the path of a route with ``response_model=None``), both
rendered compact with NaN as ``null``. Bodies are compared as parsed documents:
the Pydantic encoder spells ``1e-05`` as ``0.00001``, the same number.
"""

from __future__ import annotations

import datetime as dt
import decimal
import enum
import json
import math
import pathlib
import re
import uuid
from typing import Any

import numpy as np
import pytest
from fastapi import APIRouter, FastAPI
from fastapi.datastructures import DefaultPlaceholder
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response
from fastapi.sse import EventSourceResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, TypeAdapter

from src.app.factory import create_app
from src.core.wire_json import WireJSONResponse, WireRoute
from src.main import app as main_app
from src.schemas.detection import InferenceResult
from src.schemas.embed import BoxEmbeddingsResponse


SRC = pathlib.Path(__file__).resolve().parents[1] / 'src'
NO_DEPRECATION = pytest.mark.filterwarnings('error::fastapi.exceptions.FastAPIDeprecationWarning')


def _nan_to_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_nan_to_none(v) for v in value]
    return value


def _old_model_document(model: Any, payload: Any) -> Any:
    adapter = TypeAdapter(model)
    return _nan_to_none(
        adapter.dump_python(adapter.validate_python(payload), mode='json', by_alias=True)
    )


def _old_dict_document(payload: Any) -> Any:
    return _nan_to_none(jsonable_encoder(payload))


def _iter_routes(routes: Any) -> Any:
    for route in routes:
        if type(route).__name__ == '_IncludedRouter':
            yield from _iter_routes(route.original_router.routes)
        elif hasattr(route, 'response_class') and hasattr(route, 'methods'):
            yield route


# --- the deprecated class is gone ---------------------------------------------


def test_src_has_no_orjson_response() -> None:
    offenders = [
        str(path.relative_to(SRC))
        for path in SRC.rglob('*.py')
        if re.search(r'\bORJSONResponse\b', path.read_text())
    ]
    assert offenders == []


def test_nothing_in_src_imports_orjson() -> None:
    offenders = [
        str(path.relative_to(SRC))
        for path in SRC.rglob('*.py')
        if re.search(r'^\s*(import|from)\s+orjson\b', path.read_text(), re.MULTILINE)
    ]
    assert offenders == []


def test_model_routes_use_the_default_response_class() -> None:
    """A response class override disables FastAPI's Pydantic direct-to-bytes path."""
    routes = list(_iter_routes(main_app.routes))
    assert routes
    for route in routes:
        cls = getattr(route.response_class, 'value', route.response_class)
        assert 'ORJSON' not in [c.__name__.upper() for c in cls.__mro__], route.path
        # SSE routes stream through fastapi.sse.EventSourceResponse by design
        # (https://fastapi.tiangolo.com/tutorial/server-sent-events/); there is no body to
        # serialize direct-to-bytes. Every other route keeps the rule.
        if issubclass(cls, EventSourceResponse):
            continue
        if route.response_model is not None:
            assert isinstance(route.response_class, DefaultPlaceholder), route.path


# --- no deprecation warning on the paths that built the old class --------------


@NO_DEPRECATION
def test_error_handlers_emit_no_deprecation_warning() -> None:
    from src.utils.retry import RetryExhaustedError

    application = create_app()

    @application.get('/__t503')
    async def _unavailable() -> None:
        raise RetryExhaustedError('down')

    @application.get('/__t500')
    async def _boom() -> None:
        raise RuntimeError('boom')

    client = TestClient(application, raise_server_exceptions=False)
    r503 = client.get('/__t503')
    assert r503.status_code == 503
    assert r503.headers['retry-after'] == '5'
    assert set(r503.json()) == {'detail', 'request_id'}
    r500 = client.get('/__t500')
    assert r500.status_code == 500
    assert set(r500.json()) == {'detail', 'request_id'}


@NO_DEPRECATION
def test_curation_wire_route_emits_no_deprecation_warning() -> None:
    import pytest
    from curation.crops_route_fakes import BASE, Scripted, counts, record, scripted_client

    from src.domain.list_totals import Total
    from src.services.curation.crop_listing import CropPage

    page = CropPage([record(1), record(2)], None, counts(Total.exact(2)))
    with pytest.MonkeyPatch.context() as monkeypatch:
        r = scripted_client(monkeypatch, Scripted(page=page)).get(f'{BASE}/crops')
    assert r.status_code == 200, r.text
    assert {i['crop_id'] for i in r.json()['crops']} == {f'{n:032x}' for n in (1, 2)}
    assert r.headers['content-type'] == 'application/json'


# --- golden bodies: model routes ------------------------------------------------


def _boxes(n: int) -> list[dict[str, Any]]:
    return [
        {'box': [0.1 + i * 1e-4, 0.2, 0.3, 1e-05], 'embedding': [i * 0.001, -0.5, 1e-7, 0.0]}
        for i in range(n)
    ]


GOLDEN: list[tuple[type[BaseModel], dict[str, Any]]] = [
    (
        BoxEmbeddingsResponse,
        {'boxes': _boxes(25), 'num_boxes': 25, 'encoder': 'pe_core_l14_336_v1'},
    ),
    (
        InferenceResult,
        {
            'detections': [
                {'x1': 0.1, 'y1': 1e-05, 'x2': 0.3, 'y2': 0.4, 'confidence': 0.91, 'class': 2}
            ],
            'num_detections': 1,
            'image': {'width': 4, 'height': 2},
            'model': {'name': 'm', 'backend': 'frame_engine'},
            'total_time_ms': math.nan,
        },
    ),
]


@pytest.mark.parametrize(('model', 'payload'), GOLDEN, ids=lambda v: getattr(v, '__name__', ''))
@NO_DEPRECATION
def test_model_route_body_matches_old_serializer(
    model: type[BaseModel], payload: dict[str, Any]
) -> None:
    mini = FastAPI()

    @mini.get('/m', response_model=model)
    async def _m() -> Any:
        return payload

    response = TestClient(mini).get('/m')
    assert response.status_code == 200, response.text
    assert response.headers['content-type'] == 'application/json'
    assert json.loads(response.content) == _old_model_document(model, payload)


# --- golden bodies: wire-dict routes --------------------------------------------


class _Color(enum.Enum):
    RED = 'red'


class _Doc(BaseModel):
    name: str
    score: float


def _wire_payloads() -> dict[str, Any]:
    items = [
        {
            'id': f'c{i}',
            'crop_id': f'c{i}',
            'image_id': 'img',
            'confidence': 0.9 - i * 1e-3,
            'bbox_norm': [0.1, 0.2, 0.3, 0.4],
            'region_boxes': [
                {'box_id': 'b1', 'bbox_norm': [0.1, 0.1, 0.2, 0.2], 'state': 'accepted'}
            ],
        }
        for i in range(100)
    ]
    return {
        'review_page': {
            'total': 1234,
            'page': 1,
            'page_size': 100,
            'items': items,
            'sort_applied': 'recent',
            'sort_fallback_reason': None,
            'empty_reason': None,
        },
        'edge_types': {
            'nan': math.nan,
            'small': 1e-05,
            'text': 'é "q"\n ',
            'by_int_key': {1: 'a', 2: 'b'},
            'when': dt.datetime(2026, 1, 2, 3, 4, 5, 600, tzinfo=dt.UTC),
            'day': dt.date(2026, 1, 2),
            'color': _Color.RED,
            'id': uuid.UUID(int=7),
            'dec': decimal.Decimal('1.50'),
            'path': pathlib.PurePosixPath('/a/b'),
            'set': {3},
            'model': _Doc(name='n', score=0.5),
            'tuple': (1, 2),
            'raw': b'bytes',
        },
    }


@pytest.mark.parametrize('name', ['review_page', 'edge_types'])
@NO_DEPRECATION
def test_wire_route_body_matches_old_serializer(name: str) -> None:
    payload = _wire_payloads()[name]
    router = APIRouter(route_class=WireRoute)

    @router.get('/w', response_model=None)
    async def _w() -> dict[str, Any]:
        return payload

    mini = FastAPI()
    mini.include_router(router)
    response = TestClient(mini).get('/w')
    assert response.status_code == 200, response.text
    assert response.headers['content-type'] == 'application/json'
    body = json.loads(response.content)
    expected = _old_dict_document(payload)
    if name == 'edge_types':
        # Pydantic's serializer spells these two its own way (UTC as "Z", a Decimal as a string);
        # no wire dict carries a Decimal and both datetime spellings parse to the same instant.
        assert body.pop('when') == '2026-01-02T03:04:05.000600Z'
        assert dt.datetime.fromisoformat(expected.pop('when')) == dt.datetime(
            2026, 1, 2, 3, 4, 5, 600, tzinfo=dt.UTC
        )
        assert (body.pop('dec'), expected.pop('dec')) == ('1.50', 1.5)
    assert body == expected


def test_wire_response_keeps_numpy_non_str_keys_and_nan() -> None:
    payload = {
        'vec': np.array([0.25, 0.5], dtype=np.float32),
        'arr': np.arange(3),
        'by_id': {1: 'a'},
        'nan': math.nan,
    }
    response = WireJSONResponse(payload)
    assert response.body == b'{"vec":[0.25,0.5],"arr":[0,1,2],"by_id":{"1":"a"},"nan":null}'


def test_wire_route_only_touches_explicit_response_model_none() -> None:
    router = APIRouter(route_class=WireRoute)

    @router.get('/plain')
    async def _plain() -> dict[str, Any]:
        return {'a': 1}

    @router.post('/created', response_model=None, status_code=201)
    async def _created() -> dict[str, Any]:
        return {'a': 1}

    @router.get('/passthrough', response_model=None)
    async def _passthrough() -> Response:
        return Response(b'x', media_type='text/plain', status_code=202)

    @router.delete('/gone', response_model=None, status_code=204)
    async def _gone() -> None:
        return None

    mini = FastAPI()
    mini.include_router(router)
    client = TestClient(mini)
    assert client.get('/plain').json() == {'a': 1}
    created = client.post('/created')
    assert (created.status_code, created.content) == (201, b'{"a":1}')
    passthrough = client.get('/passthrough')
    assert (passthrough.status_code, passthrough.content) == (202, b'x')
    gone = client.delete('/gone')
    assert (gone.status_code, gone.content) == (204, b'')
