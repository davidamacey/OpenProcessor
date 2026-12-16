"""The review sorts a queue offers follow the data at once, on every worker.

``sort_options`` and the fallback of ``build_sort`` read the record on each call, with no per-process
cache, so two API workers never disagree after items gain a field. ``GET /methods`` reads the same way.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fixtures.project_features import served

from src.services.curation import review_sorts
from src.services.curation.field_coverage import field_coverage
from tests._fake_args import fake_session
from tests.curation.field_coverage_fakes import Probe, install


PROJECT = uuid.uuid4()


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> Probe:
    return install(monkeypatch)


def _ids(options: list[Any]) -> set[str]:
    return {o['id'] for o in options}


async def _options(tab: str) -> set[str]:
    return _ids(await review_sorts.sort_options(tab, fake_session(), PROJECT, served()))


@pytest.mark.asyncio
async def test_a_sort_appears_as_soon_as_items_carry_its_field(probe: Probe) -> None:
    probe.present = {'cluster_score': False}
    assert 'atypicality' not in await _options('to_label')
    probe.present = {'cluster_score': True}  # a clustering run wrote cluster_score
    assert 'atypicality' in await _options('to_label')
    probe.present = {'cluster_score': False}
    assert 'atypicality' not in await _options('to_label')


@pytest.mark.asyncio
async def test_the_sort_fallback_follows_the_data_at_once(probe: Probe) -> None:
    probe.present = {'probe_pred_entropy': False}
    _, applied, reason = await review_sorts.build_sort(
        None,
        tab='disagreements',
        session=fake_session(),
        project_id=PROJECT,
        features=served(),
    )
    assert applied != 'disagreement_entropy_asc'
    assert reason
    probe.present = {'probe_pred_entropy': True}
    _, applied, reason = await review_sorts.build_sort(
        None,
        tab='disagreements',
        session=fake_session(),
        project_id=PROJECT,
        features=served(),
    )
    assert (applied, reason) == ('disagreement_entropy_asc', None)


@pytest.mark.asyncio
async def test_the_coverage_is_asked_again_on_every_call(probe: Probe) -> None:
    fields = frozenset({'cluster_score'})
    probe.present = {'cluster_score': True}
    assert (await field_coverage(fake_session(), PROJECT, fields))['cluster_score'] is None
    probe.present = {'cluster_score': False}
    assert (await field_coverage(fake_session(), PROJECT, fields))['cluster_score'] == 0
    assert len(probe.asked) == 2
