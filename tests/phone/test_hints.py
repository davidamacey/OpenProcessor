"""Phone hints on a real PostgreSQL (pending the wave run): kept for photos in the phone's view, replaced by
the next reading, served after the server's own values (chapter 17 INTERFACE section 7)."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from fixtures.job_rows import sql

from src.db.session import async_session_factory, project_tx
from src.schemas.curation.admin_settings import PhoneSettings as PhoneSection
from src.schemas.curation.phone import HintBatch, HintItem
from src.schemas.curation.phone_hints import LabelsHintPayload, ScoreHintPayload
from src.services.phone import hints


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _helpers() -> Any:
    from tests.phone import test_sync_marks

    return test_sync_marks


def _device(pg: Any, project: uuid.UUID) -> str:
    device_id = str(uuid.uuid4())
    sql(
        pg,
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, '
        "os_version, app_version) VALUES (%s, %s, gen_random_uuid(), 'Anna''s iPhone', 'ios', '26.1', '1.0')",
        project,
        device_id,
    )
    return device_id


def _labels(image: str, label: str) -> HintItem:
    return HintItem(
        image_id=image,
        kind='labels',
        model='Vision, iOS 26.1',
        payload=LabelsHintPayload.model_validate({'labels': [{'label': label, 'confidence': 0.9}]}),
    )


def _store(project: uuid.UUID, body: HintBatch) -> Any:
    return asyncio.run(asyncio.wait_for(hints.store(project, body, None, PhoneSection()), 60))


def _served(project: uuid.UUID, photo: int) -> list[Any]:
    async def run() -> list[Any]:
        async with async_session_factory()() as session, project_tx(session, project):
            return await hints.served_hints(session, project, photo)

    return asyncio.run(asyncio.wait_for(run(), 60))


def test_a_hint_is_kept_replaced_by_the_next_reading_and_served_with_its_phone(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    (photo,) = helpers._photos(project, 1)
    image = helpers._image_id(pg, photo).hex
    device_id = _device(pg, project)
    score = HintItem(
        image_id=image,
        kind='quality',
        model='Vision, iOS 26.1',
        payload=ScoreHintPayload(name='faceCaptureQuality', value=0.5),
    )
    answer = _store(project, HintBatch(device_id=device_id, items=[_labels(image, 'beach'), score]))
    assert (answer.stored, answer.dropped) == (2, 0)
    _store(project, HintBatch(device_id=device_id, items=[_labels(image, 'harbour')]))
    served = _served(project, photo)
    assert [h.kind for h in served] == ['labels', 'quality']
    assert served[0].payload.labels[0].label == 'harbour'
    assert served[0].device == "Anna's iPhone"
    assert served[0].label


def test_a_photo_the_library_does_not_hold_is_dropped_and_counted(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    device_id = _device(pg, project)
    answer = _store(project, HintBatch(device_id=device_id, items=[_labels(uuid.uuid4().hex, 'x')]))
    assert (answer.stored, answer.dropped) == (0, 1)
    assert answer.dropped_sentence


def test_a_forgotten_phone_leaves_its_hints_with_no_device_name(pg: Any) -> None:
    helpers = _helpers()
    project = helpers._library(pg)
    (photo,) = helpers._photos(project, 1)
    device_id = _device(pg, project)
    _store(
        project,
        HintBatch(device_id=device_id, items=[_labels(helpers._image_id(pg, photo).hex, 'a')]),
    )
    sql(pg, 'DELETE FROM phone_devices WHERE device_id = %s', device_id)
    (hint,) = _served(project, photo)
    assert hint.device is None
