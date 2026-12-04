"""Phone hints and title drafts with the database replaced (chapter 17, lane L-HN).

The services run with their sessions, repository calls and the view rule replaced, so what is checked is the
service's own decision: which hints are kept, what is refused while a setting is off, what a draft use sends
to the title edit. The statements are checked against a real database in ``test_hints.py`` and
``test_title_drafts.py`` (pending wave run).
"""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import phone_hints as repo
from src.schemas.curation.phone import HintBatch, HintItem
from src.schemas.curation.phone_hints import LabelsHintPayload, ScoreHintPayload
from src.services.phone import hints


PROJECT = uuid.uuid4()
DEVICE = '6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f'
IMAGE_A, IMAGE_B = uuid.UUID(int=0xA).hex, uuid.UUID(int=0xB).hex


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


@contextlib.asynccontextmanager
async def _tx(_session: Any, _project: Any) -> Any:
    yield


def _factory() -> Any:
    return _Session


def _run(coro: Any) -> Any:
    import asyncio

    return asyncio.run(coro)


def _labels(image: str) -> HintItem:
    return HintItem(
        image_id=image,
        kind='labels',
        model='Vision, iOS 26.1',
        payload=LabelsHintPayload.model_validate(
            {'labels': [{'label': 'beach', 'confidence': 0.9}]}
        ),
    )


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {'upserts': []}
    monkeypatch.setattr(hints, 'async_session_factory', _factory)
    monkeypatch.setattr(hints, 'project_tx', _tx)

    async def device_key(*_a: Any, **_k: Any) -> int:
        return 7

    monkeypatch.setattr(hints.acks, 'device_key', device_key)

    async def keys(_s: Any, _p: Any, ids: list[str]) -> dict[str, int]:
        return {i: n for n, i in enumerate(sorted(ids), start=1)}

    monkeypatch.setattr(hints, 'photo_keys_by_image_id', keys)

    async def scope(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(hints.query, 'library_scope', scope)

    async def in_view(_s: Any, _scope: Any, wanted: Any) -> set[int]:
        return {k for k in wanted if k != seen.get('hidden')}

    monkeypatch.setattr(hints, 'phone_view_keys', in_view)

    async def upsert(_s: Any, _p: Any, device: int, rows: Any) -> None:
        seen['upserts'].append((device, rows))

    monkeypatch.setattr(repo, 'upsert_hints', upsert)
    monkeypatch.setenv('OP_PHONE_HINTS', '1')
    return seen


def test_a_hint_for_a_photo_outside_the_view_is_dropped_and_counted(wired: dict[str, Any]) -> None:
    wired['hidden'] = 2  # IMAGE_B sorts second
    answer = _run(
        hints.store(
            PROJECT, HintBatch(device_id=DEVICE, items=[_labels(IMAGE_A), _labels(IMAGE_B)]), None
        )
    )
    assert (answer.stored, answer.dropped) == (1, 1)
    assert answer.dropped_sentence
    ((device, rows),) = wired['upserts']
    assert device == 7
    assert [r['photo_key'] for r in rows] == [1]


def test_a_photo_that_is_not_in_the_library_is_dropped_too(wired: dict[str, Any]) -> None:
    item = _labels(IMAGE_A).model_copy(update={'image_id': 'not-an-id'})
    answer = _run(hints.store(PROJECT, HintBatch(device_id=DEVICE, items=[item]), None))
    assert (answer.stored, answer.dropped) == (0, 1)
    assert wired['upserts'] == [(7, [])]


def test_one_hint_of_a_kind_for_a_photo_is_kept_when_a_batch_names_it_twice(
    wired: dict[str, Any],
) -> None:
    newer = _labels(IMAGE_A).model_copy(update={'model': 'Vision, iOS 26.2'})
    answer = _run(
        hints.store(PROJECT, HintBatch(device_id=DEVICE, items=[_labels(IMAGE_A), newer]), None)
    )
    ((_device, rows),) = wired['upserts']
    assert [r['model'] for r in rows] == ['Vision, iOS 26.2']
    assert answer.stored == 1


def test_the_payload_is_stored_as_the_wire_shape(wired: dict[str, Any]) -> None:
    item = HintItem(
        image_id=IMAGE_A,
        kind='quality',
        model='Vision, iOS 26.1',
        payload=ScoreHintPayload(name='faceCaptureQuality', value=0.5),
    )
    _run(hints.store(PROJECT, HintBatch(device_id=DEVICE, items=[item]), None))
    ((_d, rows),) = wired['upserts']
    assert rows[0]['payload'] == {'name': 'faceCaptureQuality', 'value': 0.5}


def test_hints_off_refuses_and_stores_nothing(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PHONE_HINTS', '0')
    with pytest.raises(RequestRejectedError) as caught:
        _run(hints.store(PROJECT, HintBatch(device_id=DEVICE, items=[_labels(IMAGE_A)]), None))
    assert caught.value.detail['error'] == 'hints_off'
    assert wired['upserts'] == []


def test_the_statements_are_the_shapes_the_plan_tests_explain() -> None:
    assert 'ON CONFLICT (photo_key, kind) DO UPDATE' in repo.UPSERT_HINTS
    assert (
        'WHERE photo_key = ANY(CAST(:photos AS bigint[])) ORDER BY photo_key, kind'
        in repo.HINTS_OF_PHOTOS
    )
