"""What the metadata edit routes refuse before anything is written: a shift no camera clock needs and text the
database cannot hold. No database: the edit itself is a recorder."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.db.repos.library_metadata import EffectiveTime
from src.routers.curation import library_metadata as routes
from src.services.library.metadata import edits


SELECTION = {'media_ids': ['3fa85f6457174562b3fc2c963f66afa6']}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, list[str]]:
    reached: list[str] = []

    async def edit(kind: str, *_a: Any, **_k: Any) -> dict[str, Any]:
        reached.append(kind)
        return {'dry_run': True, 'n_media': 0, 'samples': [], 'op_id': None, 'job_id': None}

    monkeypatch.setattr(routes, '_edit', edit)
    app = FastAPI()
    app.dependency_overrides[get_db] = lambda: None
    app.add_api_route('/capture_time', routes.edit_capture_time, methods=['POST'])
    app.add_api_route('/text', routes.edit_text, methods=['POST'])
    return TestClient(app), reached


@pytest.mark.parametrize('minutes', [10**12, -(10**12), 200 * 366 * 24 * 60 + 1])
def test_a_shift_beyond_any_clock_error_is_a_422(
    client: tuple[TestClient, list[str]], minutes: int
) -> None:
    http, reached = client
    answer = http.post('/capture_time', json={'selection': SELECTION, 'shift_minutes': minutes})
    assert answer.status_code == 422
    assert reached == []


@pytest.mark.parametrize('minutes', [60, -(150 * 365 * 24 * 60)])
def test_a_shift_of_a_wrong_camera_clock_is_accepted(
    client: tuple[TestClient, list[str]], minutes: int
) -> None:
    http, reached = client
    answer = http.post('/capture_time', json={'selection': SELECTION, 'shift_minutes': minutes})
    assert answer.status_code == 200
    assert reached == ['capture_time']


@pytest.mark.parametrize('field', ['title', 'caption'])
def test_a_title_or_caption_with_a_nul_character_is_a_422(
    client: tuple[TestClient, list[str]], field: str
) -> None:
    http, reached = client
    answer = http.post('/text', json={'selection': SELECTION, field: 'Lis\x00bon'})
    assert answer.status_code == 422
    assert reached == []


def test_a_title_and_a_caption_with_line_breaks_are_accepted(
    client: tuple[TestClient, list[str]],
) -> None:
    http, reached = client
    body = {'selection': SELECTION, 'title': '', 'caption': 'Lisbon\nand the river'}
    assert http.post('/text', json=body).status_code == 200
    assert reached == ['text']


@pytest.mark.parametrize(
    ('taken', 'minutes'),
    [('9900-01-01T00:00:00', 105_408_000), ('0050-01-01T00:00:00', -105_408_000)],
)
def test_a_shift_that_would_leave_the_range_of_a_date_leaves_the_photo_alone(
    taken: str, minutes: int
) -> None:
    now = EffectiveTime(dt.datetime.fromisoformat(taken), None)
    assert edits.new_time(edits.TimeChange(shift_minutes=minutes), now) is None
