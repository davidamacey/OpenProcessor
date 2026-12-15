"""Tests for ``src.services.curation.review_sorts`` — "the single most
important test in this file."

The golden-body regression guard: every ``GET /curation/review/{queue}`` queue that has a
default must resolve, with ``?sort`` absent, to the *exact* OpenSearch sort clause below. A drift
here silently reorders a production review queue.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.services.curation import review_sorts
from tests._fake_args import fake_session
from tests.curation.field_coverage_fakes import install


@pytest.fixture(autouse=True)
def _record_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """The record answers "not counted" for every field, so no default falls back."""
    install(monkeypatch)


async def _build_sort(sort_id: str | None, *, tab: str) -> Any:
    return await review_sorts.build_sort(
        sort_id, tab=tab, session=fake_session(), project_id=uuid.uuid4()
    )


# The record sort each queue opens with (``item_reads.object_sort`` reads these ids). Any change
# here must be deliberate.
DEFAULT_QUEUE_ORDERS: dict[str, str] = {
    'to_label': 'detector_confidence:desc',
    'check_machine': 'confidence:asc',
    'disagreements': 'probe_entropy:asc',
    'audit': 'crop_id:asc',
    'regions': 'region_score:desc',
}

# The default sort id each queue resolves to (independently declared here, not imported, so a typo
# in review_sorts._TAB_DEFAULTS can't also hide from this test).
EXPECTED_DEFAULT_IDS: dict[str, str] = {
    'to_label': 'detector_confidence:desc',
    'check_machine': 'confidence:asc',
    'disagreements': 'disagreement_entropy_asc',
    'audit': 'crop_id:asc',
    'regions': 'region_score',
}


@pytest.mark.parametrize('tab', sorted(DEFAULT_QUEUE_ORDERS))
def test_default_sort_for_queue_matches_expected_id(tab: str) -> None:
    assert review_sorts.default_sort_for_tab(tab) == EXPECTED_DEFAULT_IDS[tab]


@pytest.mark.asyncio
@pytest.mark.parametrize('tab', sorted(DEFAULT_QUEUE_ORDERS))
async def test_build_sort_none_serves_the_queue_default_clause(tab: str) -> None:
    """The regression guard: ?sort absent must resolve to the exact default order of every queue.
    The record counts no field here, so no coverage drives a fallback."""
    order, applied_id, fallback_reason = await _build_sort(None, tab=tab)
    assert order == DEFAULT_QUEUE_ORDERS[tab]
    assert applied_id == EXPECTED_DEFAULT_IDS[tab]
    assert fallback_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize('tab', sorted(DEFAULT_QUEUE_ORDERS))
async def test_build_sort_default_literal_matches_none(tab: str) -> None:
    """?sort=default must behave identically to omitting ?sort."""
    via_none = await _build_sort(None, tab=tab)
    via_default = await _build_sort('default', tab=tab)
    assert via_none == via_default


def test_default_sort_for_tab_rejects_unknown_tab() -> None:
    with pytest.raises(ValueError, match='no default review sort registered'):
        review_sorts.default_sort_for_tab('not-a-real-tab')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'sort_id',
    ['recent', 'representativeness', 'atypicality', 'uncertainty_entropy', 'region_score'],
)
async def test_stable_sorts_resolve_to_their_own_order(sort_id: str) -> None:
    registry = review_sorts.get_review_sorts()
    expected = registry[sort_id]
    assert expected.status == 'stable'
    order, applied_id, fallback_reason = await _build_sort(sort_id, tab='all')
    assert order == expected.order
    assert applied_id == sort_id
    assert fallback_reason is None


def test_representativeness_is_atypicality_flipped() -> None:
    """Same field, opposite direction."""
    registry = review_sorts.get_review_sorts()
    assert registry['representativeness'].order == 'cluster_score:desc'
    assert registry['atypicality'].order == 'cluster_score:asc'


@pytest.mark.asyncio
async def test_uniqueness_is_disabled_by_default_and_not_selectable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2: uniqueness's status now delegates to
    strategy_flags.effective_scorer_status (like mistakenness) instead
    of a hardcoded 'shadow' literal, so with no OP_SCORES_ENABLED it reads
    'disabled' — same master-switch behavior every other scorer has."""
    monkeypatch.delenv('OP_SCORES_ENABLED', raising=False)
    monkeypatch.delenv('OP_SCORES_SHADOW', raising=False)
    registry = review_sorts.get_review_sorts()
    assert registry['uniqueness'].status == 'disabled'
    with pytest.raises(ValueError, match='not selectable'):
        await _build_sort('uniqueness', tab='all')


@pytest.mark.asyncio
async def test_uniqueness_promoted_to_experimental_and_selectable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2: uniqueness is in strategy_flags.VALIDATED_SCORERS alongside
    mistakenness, so enabling scores (even shadow) promotes it one notch
    to 'experimental' and ?sort=uniqueness is honored."""
    monkeypatch.setenv('OP_SCORES_ENABLED', '1')
    monkeypatch.setenv('OP_SCORES_SHADOW', '1')
    registry = review_sorts.get_review_sorts()
    assert registry['uniqueness'].status == 'experimental'
    order, applied_id, fallback_reason = await _build_sort('uniqueness', tab='all')
    assert applied_id == 'uniqueness'
    assert fallback_reason is None
    assert order == 'uniqueness_score:desc'


@pytest.mark.asyncio
async def test_unknown_sort_id_raises() -> None:
    with pytest.raises(ValueError, match='unknown review sort'):
        await _build_sort('not-a-real-sort', tab='all')


@pytest.mark.asyncio
async def test_mistakenness_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_SCORES_ENABLED', raising=False)
    monkeypatch.delenv('OP_SCORES_SHADOW', raising=False)
    registry = review_sorts.get_review_sorts()
    assert registry['mistakenness'].status == 'disabled'
    with pytest.raises(ValueError, match='not selectable'):
        await _build_sort('mistakenness', tab='all')


@pytest.mark.asyncio
async def test_mistakenness_promoted_to_experimental_when_enabled_and_shadow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mirrors strategy_flags.VALIDATED_SCORERS's live promotion — this
    status must NEVER be hardcoded in review_sorts.py, only computed."""
    monkeypatch.setenv('OP_SCORES_ENABLED', '1')
    monkeypatch.setenv('OP_SCORES_SHADOW', '1')
    registry = review_sorts.get_review_sorts()
    assert registry['mistakenness'].status == 'experimental'
    order, applied_id, fallback_reason = await _build_sort('mistakenness', tab='all')
    assert applied_id == 'mistakenness'
    assert fallback_reason is None
    assert order == 'mistakenness_score:desc'


@pytest.mark.asyncio
async def test_mistakenness_experimental_when_enabled_not_shadow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_SCORES_ENABLED', '1')
    monkeypatch.delenv('OP_SCORES_SHADOW', raising=False)
    registry = review_sorts.get_review_sorts()
    assert registry['mistakenness'].status == 'experimental'
    await _build_sort('mistakenness', tab='all')  # must not raise


def test_every_review_sort_is_a_sort_of_the_record() -> None:
    """Each review sort reads a sort ``object_sort`` knows."""
    from src.db.repos.item_reads import object_sort

    for rs in review_sorts.get_review_sorts().values():
        if not rs.order:
            assert rs.id == 'default'
            continue
        object_sort(rs.order)


def test_every_review_sort_id_matches_dataclass_id_key() -> None:
    registry = review_sorts.get_review_sorts()
    assert registry
    for key, rs in registry.items():
        assert key == rs.id


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
