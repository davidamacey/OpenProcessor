"""The phone's cover read with the database replaced: which answer each id gets, that the read is bounded, and that
every photo the phone may not see answers covered whole. The statements are checked on a real database in
``tests/db/test_phone_covers_plans.py`` and ``tests/phone/test_phone_covers_db.py`` (pending wave run)."""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.routers.curation import phone as phone_router
from src.schemas.curation.phone_covers import MAX_COVER_IDS, PhoneCoverRequest
from src.schemas.curation.privacy_display import RedactBox
from src.services.phone import covers
from src.services.privacy.redact_boxes import PhotoRedaction
from tests._fake_args import fake_session


PROJECT = uuid.uuid4()
SHOWN, HIDDEN, SETTLING, ABSENT = (uuid.UUID(int=n).hex for n in (1, 2, 3, 4))
FACE = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.3, 0.3])


@contextlib.asynccontextmanager
async def _tx(_session: Any, _project: Any) -> Any:
    yield


class _World:
    def __init__(self) -> None:
        self.styles_reads: list[list[int]] = []
        self.key_reads: list[list[str]] = []


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    seen = _World()
    keys = {SHOWN: 1, HIDDEN: 2, SETTLING: 3}  # ABSENT is not in the library

    async def photo_keys(_s: Any, _p: Any, ids: list[str]) -> dict[str, int]:
        seen.key_reads.append(sorted(ids))
        return {i: keys[i] for i in ids if i in keys}

    async def scope(*_a: Any, **_k: Any) -> Any:
        return object()

    async def in_view(_s: Any, _scope: Any, wanted: Any) -> set[int]:
        return {k for k in wanted if k != 2}

    async def boxes(_s: Any, _p: Any, wanted: Any) -> dict[int, PhotoRedaction]:
        seen.styles_reads.append(sorted(wanted))
        return {1: PhotoRedaction((FACE,)), 3: PhotoRedaction(pending=True)}

    monkeypatch.setattr(covers, 'project_tx', _tx)
    monkeypatch.setattr(covers, 'photo_keys_by_image_id', photo_keys)
    monkeypatch.setattr(covers.query, 'library_scope', scope)
    monkeypatch.setattr(covers, 'phone_view_keys', in_view)
    monkeypatch.setattr(covers, 'covers_by_key', boxes)
    return seen


def _read(*ids: str) -> dict[str, tuple[int, bool]]:
    import asyncio

    answer = asyncio.run(
        covers.read(fake_session(), PROJECT, PhoneCoverRequest(image_ids=list(ids)))
    )
    return {c.image_id: (len(c.redact), c.redact_pending) for c in answer.items}


def test_a_photo_in_view_is_answered_with_its_boxes_and_pending_flag(world: _World) -> None:
    assert _read(SHOWN, SETTLING) == {SHOWN: (1, False), SETTLING: (0, True)}


@pytest.mark.parametrize('image_id', [HIDDEN, ABSENT, 'not-an-id'])
def test_a_photo_outside_the_view_or_unknown_is_covered_whole(world: _World, image_id: str) -> None:
    assert _read(SHOWN, image_id)[image_id] == (0, True)


def test_the_boxes_of_a_photo_outside_the_view_are_never_read(world: _World) -> None:
    _read(SHOWN, HIDDEN, ABSENT)
    assert world.styles_reads == [[1]]


def test_the_whole_call_is_one_read_of_keys_and_one_of_boxes(world: _World) -> None:
    _read(SHOWN, SETTLING, SHOWN, 'not-an-id')
    assert world.key_reads == [sorted([SHOWN, SETTLING])]
    assert len(world.styles_reads) == 1


def test_a_repeated_id_is_answered_once_in_the_order_first_asked(world: _World) -> None:
    assert list(_read(SETTLING, SHOWN, SETTLING)) == [SETTLING, SHOWN]


@pytest.fixture
def client(world: _World, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(phone_router, 'current_project_id', lambda: PROJECT)
    app = FastAPI()
    app.include_router(phone_router.router)
    app.add_exception_handler(RequestRejectedError, request_rejected_response)  # type: ignore[arg-type]
    app.dependency_overrides[phone_router.require_phone_library] = lambda: None
    app.dependency_overrides[get_db] = lambda: None
    return TestClient(app)


def test_the_route_answers_each_id_with_the_served_fields(
    client: TestClient, world: _World
) -> None:
    sent = client.post('/library/phone/photos/redaction', json={'image_ids': [SHOWN, HIDDEN]})
    assert sent.status_code == 200
    assert sent.json() == {
        'items': [
            {
                'image_id': SHOWN,
                'redact': [{'kind': 'face', 'style': 'blur', 'box': [0.1, 0.1, 0.3, 0.3]}],
                'redact_pending': False,
            },
            {'image_id': HIDDEN, 'redact': [], 'redact_pending': True},
        ]
    }


@pytest.mark.parametrize('ids', [[], [SHOWN] * (MAX_COVER_IDS + 1)], ids=['none', 'over the cap'])
def test_the_route_refuses_an_empty_or_oversize_list(client: TestClient, ids: list[str]) -> None:
    assert (
        client.post('/library/phone/photos/redaction', json={'image_ids': ids}).status_code == 422
    )


def test_the_route_takes_the_largest_list_it_allows(client: TestClient) -> None:
    sent = client.post(
        '/library/phone/photos/redaction', json={'image_ids': [SHOWN] * MAX_COVER_IDS}
    )
    assert sent.status_code == 200
