"""``detector_profiles.py``: the calls and bodies for one, two and three detectors, no server."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from scripts.bench import detector_profiles as dp


def _fake_api() -> tuple[httpx.Client, list[tuple[str, str, Any]]]:
    calls: list[tuple[str, str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.path, body))
        return httpx.Response(201 if request.url.path.endswith('ingest_profiles') else 200, json={})

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


@pytest.mark.parametrize('count', [1, 2, 3])
def test_creates_and_activates_one_profile_per_count(count: int) -> None:
    client, calls = _fake_api()
    models = ['yolo-a', 'yolo-b:raw', 'car-c:fused'][:count]
    name = dp.setup_profile(client, 'http://x', 'proj', models)
    assert name == f'bench-{count}det'
    base = '/curation/projects/proj/ingest_profiles'
    assert [(m, p) for m, p, _ in calls] == [('POST', base), ('POST', f'{base}/{name}/activate')]
    sent = calls[0][2]
    assert sent['name'] == name
    detectors = sent['body']['detectors']
    assert [d['model'] for d in detectors] == ['yolo-a', 'yolo-b', 'car-c'][:count]
    assert [d['output'] for d in detectors] == ['fused', 'raw', 'fused'][:count]


def test_first_detector_is_always_fused() -> None:
    with pytest.raises(ValueError, match='first detector'):
        dp.parse_models(['yolo-a:raw'])


def test_refuses_more_than_three_or_none() -> None:
    with pytest.raises(ValueError, match='1 to 3'):
        dp.parse_models([])
    with pytest.raises(ValueError, match='1 to 3'):
        dp.parse_models(['a', 'b', 'c', 'd'])


def test_refused_profile_raises() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(422, json={})))
    with pytest.raises(httpx.HTTPStatusError):
        dp.setup_profile(client, 'http://x', 'proj', ['a'])
