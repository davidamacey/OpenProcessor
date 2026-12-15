"""Field coverage and the strategy registry on the record (lane S9e-i), with no search client anywhere.

A fake session and the probe double of ``field_coverage_fakes`` stand for the Postgres record: the
registry serves ``field_coverage`` ``0`` / ``None`` and the exact item total, the VLM state is refreshed on
every call, and none of the functions of the chain takes a search client.
"""

from __future__ import annotations

import inspect
import uuid
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest

from src.services.curation import (
    field_coverage,
    review_sorts,
    strategy_defaults,
    strategy_registry,
    vlm_strategies,
)
from tests._fake_args import fake_session
from tests.curation.field_coverage_fakes import Probe, install


PROJECT = uuid.uuid4()


@pytest.fixture(autouse=True)
def _flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_SCORES_ENABLED', raising=False)
    monkeypatch.delenv('OP_SCORES_SHADOW', raising=False)


@pytest.mark.asyncio
async def test_the_registry_serves_zero_none_and_the_exact_total(
    monkeypatch: pytest.MonkeyPatch, memory_settings: object
) -> None:
    probe = install(monkeypatch, {'cluster_score': False, 'detector_confidence': True}, total=4321)
    registry = await strategy_registry.get_registry(fake_session(), PROJECT)
    by_id = {s['id']: s for s in registry['strategies'] if s['axis'] == 'sort'}
    assert by_id['representativeness']['field_coverage'] == 0  # confirmed absent: hidden
    assert by_id['detector_confidence:desc']['field_coverage'] is None  # present: not counted
    assert by_id['uncertainty_entropy']['field_coverage'] is None  # the record gave no answer
    assert by_id['representativeness']['field_coverage_total'] == 4321
    assert by_id['recent']['field_coverage'] is None
    assert by_id['recent']['field_coverage_total'] is None
    assert len(probe.asked) == 1  # one probe statement for every distinct field


@pytest.mark.asyncio
async def test_no_serving_partition_or_primary_space_reaches_the_probe_as_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = install(monkeypatch)
    probe.partition = None
    probe.primary_space = False
    seen: dict[str, object] = {}

    async def fields_present(
        _s: object, _p: object, fields: frozenset[str], **kwargs: object
    ) -> dict[str, bool | None]:
        seen.update(kwargs)
        return dict.fromkeys(fields)

    monkeypatch.setattr(field_coverage, 'fields_present', fields_present)
    await field_coverage.field_coverage(fake_session(), PROJECT, frozenset({'cluster_score'}))
    assert seen == {'partition_id': None, 'vector_field': None, 'vector_table': None}


@pytest.mark.asyncio
async def test_no_field_asked_runs_no_statement(monkeypatch: pytest.MonkeyPatch) -> None:
    probe: Probe = install(monkeypatch)
    assert await field_coverage.field_coverage(fake_session(), PROJECT, frozenset()) == {}
    assert probe.asked == []


@pytest.mark.asyncio
async def test_the_vlm_state_is_refreshed_on_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    refresh = AsyncMock()
    monkeypatch.setattr(vlm_strategies, 'refresh_vlm_state', refresh)
    await vlm_strategies.vlm_strategies()
    await vlm_strategies.vlm_strategies()
    assert refresh.await_count == 2


@pytest.mark.parametrize(
    'function',
    [
        strategy_registry.get_registry,
        vlm_strategies.vlm_strategies,
        strategy_defaults.resolve_effective_default,
        review_sorts.build_sort,
        review_sorts.sort_options,
        field_coverage.field_coverage,
        field_coverage.coverage_total,
    ],
)
def test_no_function_of_the_coverage_chain_takes_a_search_client(
    function: Callable[..., Any],
) -> None:
    assert 'opensearch' not in inspect.signature(function).parameters
