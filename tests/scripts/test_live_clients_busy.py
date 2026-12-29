"""Every live client that reads asks again when a busy server answers 503 with ``Retry-After``, and only
then: one refused read must not turn a whole tier red."""

from __future__ import annotations

import sys
import urllib.error
from typing import TYPE_CHECKING

import pytest

from tests.scripts._live_clients import (
    E2E,
    PROJECT,
    Answer,
    Api,
    Response,
    live,
    load,
    phone,
    phone_client,
    serve,
    ui,
)


if TYPE_CHECKING:
    from pathlib import Path

BUSY = Answer(503, {'code': 'database_busy'}, {'Retry-After': '0'})


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_API_KEY', 'op_k')
    for name in ('OP_GATE_STRICT', 'OP_LIVE_STEADY'):
        monkeypatch.delenv(name, raising=False)


def test_the_live_tiers_read_waits_out_a_busy_answer() -> None:
    with serve(BUSY, Answer(200, {'items': [1]})) as (url, seen):
        assert live.api_get(url, PROJECT, '/crops') == {'items': [1]}
    assert seen == ['GET /curation/projects/p/crops'] * 2


def test_a_503_that_names_no_wait_is_not_asked_again() -> None:
    with serve(Answer(503)) as (url, seen), pytest.raises(urllib.error.HTTPError):
        live.api_get(url, PROJECT, '/crops')
    assert len(seen) == 1


def test_a_server_that_asks_for_longer_than_the_budget_is_not_waited_for() -> None:
    slow = Answer(503, headers={'Retry-After': '3600'})
    with serve(slow) as (url, seen), pytest.raises(urllib.error.HTTPError):
        live.api_get(url, PROJECT, '/crops')
    assert len(seen) == 1


def test_the_health_preflight_does_not_skip_the_tier_for_one_busy_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with serve(BUSY, Answer(200)) as (url, seen):
        monkeypatch.setenv('OP_CROPWRIGHT_LIVE_URL', url)
        # A tier skipped by the preflight would read as a pass of this test.
        monkeypatch.setattr(pytest, 'skip', pytest.fail)
        assert live.live_url.__wrapped__(None) == url
    assert seen == ['GET /curation/health'] * 2


def test_the_route_resolver_waits_out_a_busy_answer() -> None:
    from fixtures import live_routes

    with serve(BUSY, Answer(200, {'projects': []})) as (url, seen):
        assert live_routes.http_get_json(url, '/curation/projects') == {'projects': []}
    assert len(seen) == 2


def test_the_video_range_read_waits_out_a_busy_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'conftest', live)
    ranges = load('live_video_range_busy', E2E / 'live' / 'test_live_video_range.py')
    with serve(BUSY, Answer(200, {'ok': True})) as (url, seen):
        status, _headers, body = ranges._get(f'{url}/file')
    assert (status, body) == (200, b'{"ok": true}')
    assert len(seen) == 2


def test_the_ui_runs_read_waits_out_a_busy_answer() -> None:
    api = Api(
        Response(503, {}, {'retry-after': '0'}),
        Response(200, {'classes': [{'class_name': 'car'}]}, {}),
    )
    assert list(ui.registry(api, '/p')) == ['car']
    assert api.asked == ['/p/classes'] * 2


def test_the_ui_runs_upload_is_sent_again_after_a_busy_answer(tmp_path: Path) -> None:
    photo = tmp_path / 'a.jpg'
    photo.write_bytes(b'jpeg')
    summary = {'successful': 1, 'duplicates': 0, 'failed': 0, 'crops_indexed': 2}
    with serve(BUSY, Answer(200, {'summary': summary})) as (url, seen):
        assert ui.upload_photos(url, {}, '/curation/projects/p', [photo]) == summary
    assert seen == ['POST /curation/projects/p/ingest/upload'] * 2


def test_the_phone_gates_read_waits_out_a_busy_answer() -> None:
    with serve(BUSY, Answer(200, {'devices': []})) as (url, seen):
        assert phone_client(url).devices('family') == []
    assert len(seen) == 2


def test_the_phone_gate_does_not_send_a_write_twice() -> None:
    with serve(BUSY, Answer(200)) as (url, seen), pytest.raises(phone.RefusedError):
        phone_client(url).forget('family', 'd1')
    assert len(seen) == 1
