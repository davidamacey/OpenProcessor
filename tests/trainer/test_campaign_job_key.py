"""The trainer's two calls to the API (the campaign's auto-promote and the quantising bake-off) carry the run's
job key, and send nothing without one (chapter 13 INTERFACE section 12)."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import campaign
import pytest

from src.schemas.train_promote import PromoteRequest
from src.tasks.runtime import job_keys


KEY = job_keys.JobKey(
    1, uuid.uuid4(), 'op_aaaaaaaa_' + '3' * 64, dt.datetime.now(dt.UTC) + dt.timedelta(days=1)
)


@pytest.fixture
def posts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    import requests

    sent: list[dict[str, Any]] = []

    def post(url: str, **kwargs: Any) -> Any:
        sent.append({'url': url, **kwargs})
        return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr(requests, 'post', post)
    return sent


def _spec() -> Any:
    return SimpleNamespace(project='p', job_id='run1')


def test_the_auto_promote_sends_the_runs_key(posts: list[dict[str, Any]]) -> None:
    with job_keys.carrying(job_keys.JobKeyHolder(KEY, lambda: KEY)):
        assert campaign._post_promote('p', 'run1', 'model') is True
    assert [p['headers'] for p in posts] == [{'Authorization': f'Bearer {KEY.raw}'}]
    assert posts[0]['url'].endswith('/projects/p/train/promote/run1')


def test_the_auto_promote_without_a_key_sends_nothing(posts: list[dict[str, Any]]) -> None:
    assert campaign._post_promote('p', 'run1', 'model') is False
    assert posts == []


def test_the_quantising_bake_off_sends_the_runs_key_and_none_without(
    posts: list[dict[str, Any]],
) -> None:
    state: Any = SimpleNamespace(checkpoint_path='/x')
    with job_keys.carrying(job_keys.JobKeyHolder(KEY, lambda: KEY)):
        campaign.write_quant_bakeoff_job(_spec(), state)
    assert [p['headers'] for p in posts] == [{'Authorization': f'Bearer {KEY.raw}'}]
    posts.clear()
    campaign.write_quant_bakeoff_job(_spec(), state)
    assert posts == []


def test_the_auto_promote_body_is_one_the_promote_route_accepts(
    posts: list[dict[str, Any]],
) -> None:
    with job_keys.carrying(job_keys.JobKeyHolder(KEY, lambda: KEY)):
        assert campaign._post_promote('p', 'run1', 'cars_best') is True
    assert PromoteRequest.model_validate(posts[0]['json']).served_name == 'cars_best'
