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
from src.domain.import_fields import Served, wanted_time
from src.routers.curation import library_metadata as routes
from src.schemas.curation.library_tidy import ImportBatchRequest
from src.services.library.imports import _source_values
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


@pytest.mark.parametrize('taken', ['0001-01-01T00:00', '1799-12-31T23:59', '9999-12-31T23:00'])
def test_a_set_time_outside_the_years_a_photo_can_be_from_is_refused(taken: str) -> None:
    with pytest.raises(ValueError, match='between the years 1800 and 2200'):
        edits.TimeChange(set_taken_local=dt.datetime.fromisoformat(taken))


def test_a_set_time_of_an_old_scan_is_accepted() -> None:
    scanned = dt.datetime.fromisoformat('1850-06-01T12:00')
    assert edits.TimeChange(set_taken_local=scanned).set_taken_local == scanned


@pytest.mark.parametrize(
    ('taken', 'minutes'),
    [('9900-01-01T00:00:00', 105_408_000), ('0050-01-01T00:00:00', -105_408_000)],
)
def test_a_shift_that_would_leave_the_range_of_a_date_leaves_the_photo_alone(
    taken: str, minutes: int
) -> None:
    now = EffectiveTime(dt.datetime.fromisoformat(taken), None)
    assert edits.new_time(edits.TimeChange(shift_minutes=minutes), now) is None


@pytest.mark.parametrize(
    'time',
    [
        {'taken_utc': '0001-01-01T00:00:00Z'},
        {'taken_utc': '0001-01-01T00:00:00+02:00'},
        {'taken_utc': '9999-12-31T23:59:59Z'},
        {'taken_local': '0001-01-01T00:00:00', 'offset_minutes': 120},
    ],
)
def test_one_photo_without_a_usable_date_does_not_refuse_the_phone_s_batch(
    time: dict[str, str | int],
) -> None:
    """A phone sends the date its photo library holds. A refused batch is sent again for ever, and nothing behind it
    arrives."""
    dateless = {'image_id': 'a', 'source_ref': 'a', 'favourite': True, **time}
    good = {'image_id': 'b', 'source_ref': 'b', 'taken_utc': '2026-05-01T10:00:00Z'}
    batch = ImportBatchRequest.model_validate({'items': [dateless, good]})
    values = [_source_values(item) for item in batch.items]
    assert values[0].favourite is True
    assert (values[0].taken_local, values[0].taken_utc, values[0].offset_minutes) == (None,) * 3
    assert wanted_time(values[0], Served()) is None
    assert values[1].taken_utc == dt.datetime(2026, 5, 1, 10, tzinfo=dt.UTC)
