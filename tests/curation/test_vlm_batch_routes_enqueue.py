from __future__ import annotations

import sys
import uuid
from dataclasses import replace
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixtures.job_rows import make_project, sql

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.routers.curation import vlm as vlm_mod
from src.routers.curation._vlm_route_models import VlmLabelBatchRequest


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

PINS = {'pack_name': None, 'vlm_endpoint': 'ep', 'vlm_endpoint_revision': 1}


@pytest.fixture
def bound(pg, job_env, monkeypatch):
    slug = f'vb-{uuid.uuid4().hex[:6]}'
    project = make_project(pg, slug)
    record = replace(new_project_record(slug, base_curation_config()), id=project)

    async def pins(*_a, **_k):
        return dict(PINS)

    monkeypatch.setattr(vlm_mod, 'request_pins', pins)
    with bind_project(record):
        yield project


async def _label(crop_ids):
    async with async_session_factory()() as session:
        return await vlm_mod.vlm_label_batch(VlmLabelBatchRequest(crop_ids=crop_ids), session, None)


async def test_label_batch_answers_with_a_job_and_queues_one_row(pg, bound, producer, wakes):
    out = await _label(['a', 'b'])
    assert out['status'] == 'queued'
    rows = sql(pg, 'SELECT kind, status, params FROM jobs WHERE project_id = %s', bound)
    assert [(r[0], r[1]) for r in rows] == [('vlm_label_batch', 'queued')]
    assert rows[0][2]['crop_ids'] == ['a', 'b']
    assert rows[0][2]['vlm_endpoint'] == 'ep'
    assert producer.sent() == [out['job_id']]


async def test_a_second_label_batch_while_one_is_active_is_409_and_a_broker_outage_is_503(
    pg, bound, producer, wakes
):
    first = await _label(['a'])
    with pytest.raises(RequestRejectedError) as busy:  # one active label batch per project
        await _label(['b'])
    assert (busy.value.status_code, busy.value.detail['error']) == (409, 'job_busy')
    assert busy.value.detail['active_job_id'] == first['job_id']
    assert producer.sent() == [first['job_id']]
    sql(
        pg,
        "UPDATE jobs SET status = 'cancelled', finished_at = now() WHERE id = %s",
        first['job_id'],
    )
    producer.fail_send = True
    with pytest.raises(RequestRejectedError) as down:
        await _label(['c'])
    assert (down.value.status_code, down.value.detail['error']) == (503, 'queue_unavailable')
    states = sql(pg, 'SELECT status FROM jobs WHERE project_id = %s ORDER BY created_at', bound)
    assert [s[0] for s in states] == ['cancelled', 'failed']
