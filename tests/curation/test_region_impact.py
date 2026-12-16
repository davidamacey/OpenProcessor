"""The numbers ``ActivationImpact`` carries, pinned against known record rows (15b row 40).

The reads are the database tests' (``tests/db/test_region_impact_reads.py``); these tests pin the
arithmetic over the rows they return: every field of the impact, the unseeded items, the pending
items outside the profile's parent classes and the stale items the suggested re-run selects.
"""

from __future__ import annotations

import contextlib
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.config import DetectionProfile
from src.config.region_state import NO_PROFILE_ANALYSER, RegionStatus
from src.db.repos.region_impact import ResultGroup
from src.domain.list_totals import Total
from src.services.curation import region_impact
from src.services.curation.region_impact import compute_activation_impact, impact_of
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

DETECTED = RegionStatus.DETECTED.value
PENDING = RegionStatus.PENDING_DETECTION.value
FAILED = RegionStatus.DETECTION_FAILED.value


def _impact(groups: Sequence[ResultGroup], profile: DetectionProfile | None, **over: Any) -> Any:
    args: dict[str, Any] = {
        'items_total': 1000,
        'validated': 0,
        'pending': 0,
        'pending_in_scope': 0,
        'revision': 2,
    } | over
    return impact_of(groups, profile=profile, **args)


def test_activation_impact_arithmetic_is_pinned() -> None:
    groups = [
        ResultGroup('wheel', '3', DETECTED, False, 70),
        ResultGroup('wheel', '2', DETECTED, False, 30),
        ResultGroup(NO_PROFILE_ANALYSER, '0', DETECTED, False, 5),
    ]

    impact = _impact(
        groups,
        DetectionProfile(name='wheel', parent_classes=frozenset({'car'})),
        items_total=125,
        validated=40,
        pending=55,
        pending_in_scope=48,
    )

    assert impact.items_total == 125
    assert impact.unseeded_items == 25  # 125 items less the 100 a profile stamped
    assert impact.validated_items == 40
    assert impact.pending_items == 55
    assert impact.pending_not_matching == 7
    assert {(b.name, b.revision, b.count) for b in impact.by_profile} == {
        ('wheel', 3, 70),
        ('wheel', 2, 30),
    }


def test_the_unseeded_items_are_every_item_no_profile_stamped() -> None:
    groups = [
        ResultGroup('wheel', '3', DETECTED, False, 70),
        ResultGroup(NO_PROFILE_ANALYSER, '0', DETECTED, False, 5),
    ]

    impact = _impact(groups, None, items_total=100)

    assert impact.unseeded_items == 30  # 100 - 70 stamped; the five under no profile are unstamped


def test_a_profile_without_parent_classes_has_no_pending_item_outside_it() -> None:
    impact = _impact([], DetectionProfile(name='wheel'), pending=9, pending_in_scope=9)

    assert impact.pending_not_matching == 0


def _stale_groups() -> list[ResultGroup]:
    return [
        ResultGroup('wheel', '1', DETECTED, False, 1),  # old revision
        ResultGroup('wheel', '2', DETECTED, False, 1),  # current
        ResultGroup('plate', '3', DETECTED, False, 1),  # another profile
        ResultGroup('plate', '0', FAILED, False, 1),  # another profile, failed
        ResultGroup(
            'plate', '0', PENDING, False, 1
        ),  # pending: the new profile processes it anyway
        ResultGroup('plate', '0', DETECTED, True, 1),  # a person validated it: never re-run
        ResultGroup(NO_PROFILE_ANALYSER, '0', DETECTED, False, 1),  # no profile stamp at all
    ]


def test_activation_impact_suggests_the_reprocess_that_reruns_exactly_the_stale_items() -> None:
    """The impact carries a ``ReprocessRequest`` a client POSTs to ``/reprocess`` verbatim:
    unlocked, machine-written items the active ``wheel@2`` did not produce (not pending ones: the
    new profile processes those anyway; not validated ones)."""
    impact = _impact(_stale_groups(), DetectionProfile(name='wheel'))

    assert impact.stale_items == 4  # wheel@1, plate@3, failed plate, the unstamped one
    suggestion = impact.suggested_reprocess
    assert suggestion is not None
    assert suggestion.scopes == ['region']
    assert suggestion.dry_run is True
    assert suggestion.targets.filter is not None
    assert suggestion.targets.filter.profile_not == 'wheel'
    assert suggestion.targets.filter.profile_revision_below == 2
    # what the GUI POSTs: the dumped request, verbatim
    assert type(suggestion).model_validate(impact.model_dump()['suggested_reprocess']) == suggestion


def test_activation_impact_suggests_nothing_without_a_profile_or_stale_items() -> None:
    assert _impact(_stale_groups(), None).suggested_reprocess is None
    current = [ResultGroup('wheel', '2', DETECTED, False, 3)]

    impact = _impact(current, DetectionProfile(name='wheel'))

    assert (impact.stale_items, impact.suggested_reprocess) == (0, None)


def test_results_stamped_by_0_7_0_under_the_imported_profile_name_are_not_stale() -> None:
    """The upgrade imports the environment profile of 0.7.0 under the name that release stamped on its region results
    (revision ``0``), activated at revision 1: no re-detection is suggested for those results."""
    groups = [
        ResultGroup('license_plate', '0', DETECTED, False, 40),
        ResultGroup('license_plate', '0', FAILED, False, 2),
        ResultGroup('region', '0', DETECTED, False, 3),  # made by another profile name
    ]

    impact = _impact(groups, DetectionProfile(name='license_plate'), revision=1)

    assert impact.stale_items == 3
    assert impact.suggested_reprocess is not None
    only_same = _impact(groups[:2], DetectionProfile(name='license_plate'), revision=1)
    assert (only_same.stale_items, only_same.suggested_reprocess) == (0, None)


def test_a_profile_never_activated_through_the_store_is_stale_by_name_alone() -> None:
    groups = [
        ResultGroup('wheel', '1', DETECTED, False, 1),
        ResultGroup('x', '1', DETECTED, False, 2),
    ]

    impact = _impact(groups, DetectionProfile(name='wheel'), revision=None)

    assert impact.stale_items == 2
    assert impact.suggested_reprocess is not None
    assert impact.suggested_reprocess.targets.filter is not None
    assert impact.suggested_reprocess.targets.filter.profile_revision_below is None


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """The record reads ``compute_activation_impact`` makes, scripted; each call is logged."""
    calls: list[tuple[str, Any]] = []

    @contextlib.asynccontextmanager
    async def project_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    async def result_groups(_session: Any, _project: Any) -> list[ResultGroup]:
        calls.append(('groups', None))
        return [ResultGroup('wheel', '2', DETECTED, False, 6)]

    async def validated_region_items(_session: Any, _project: Any) -> int:
        return 3

    async def exact_total(_session: Any, *_a: Any, **_kw: Any) -> Total:
        return Total.exact(10)

    async def pending_counts(
        _session: Any, _project: Any, statuses: Any, parents: Sequence[str]
    ) -> dict[str, int]:
        calls.append(('pending', list(parents)))
        return {PENDING: 0 if parents else 6, RegionStatus.PENDING_VERIFICATION.value: 1}

    monkeypatch.setattr(region_impact, 'project_tx', project_tx)
    monkeypatch.setattr(region_impact, 'current_project_id', lambda: uuid.UUID(int=5))
    monkeypatch.setattr(region_impact, 'result_groups', result_groups)
    monkeypatch.setattr(region_impact, 'validated_region_items', validated_region_items)
    monkeypatch.setattr(region_impact, 'exact_total', exact_total)
    monkeypatch.setattr(region_impact, 'pending_counts', pending_counts)
    monkeypatch.setattr(region_impact, '_active_revision', lambda _profile: 2)
    return calls


@pytest.mark.asyncio
async def test_the_profiles_parent_classes_scope_the_pending_count_in_lower_case(
    reads: list[tuple[str, Any]],
) -> None:
    profile = DetectionProfile(name='wheel', parent_classes=frozenset({' Car ', 'Truck'}))

    impact = await compute_activation_impact(fake_session(object()), profile=profile)

    assert ('pending', ['car', 'truck']) in reads
    assert (impact.items_total, impact.validated_items) == (10, 3)
    assert (impact.pending_items, impact.pending_not_matching) == (7, 6)  # 7 pending, 1 in scope


@pytest.mark.asyncio
async def test_without_a_profile_the_pending_count_is_asked_once(
    reads: list[tuple[str, Any]],
) -> None:
    impact = await compute_activation_impact(fake_session(object()), profile=None)

    assert [name for name, _ in reads].count('pending') == 1
    assert (impact.pending_items, impact.pending_not_matching) == (7, 0)
