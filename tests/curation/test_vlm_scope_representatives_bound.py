"""Scope ``representatives`` is bounded: the VLM is asked about at most
``per_cluster`` crops of each served cluster, however often the reps refresh.

Reps are claimed per ``cluster_uid`` and the claim is persisted, so ranking the cluster's members
again after some were labelled never hands out the next K (issue #192). The ranking comes from the
record (``served_representatives``, a plan test); here a small world stands in for it and the claims
go through the real store.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from curation.settings_fakes import SettingsFakeOpenSearch
from src.config.curation_accessors import base_curation_config
from src.services.curation import vlm_scope
from src.services.curation.vlm_policy import VlmPolicy, VlmPolicyBody
from src.services.curation.vlm_policy_store import put_vlm_policy
from src.services.curation.vlm_scope import ScopeCache, _claimed_representatives, scope_filter


ITEMS = base_curation_config().items_index
PART = uuid.UUID(int=7)


def _uid(n: int) -> str:
    return f'uid-{n:04d}'


class _World:
    """Served clusters (best-scored first), the crops the VLM has been asked about, and the
    unassigned crops. A labelled crop leaves its cluster's ranking, the strongest case for a
    claim that must stay put."""

    def __init__(self, sizes: dict[int, int], unassigned: tuple[str, ...] = ()) -> None:
        self.members = {
            _uid(c): [f'k{c}_{n:02d}' for n in range(size)] for c, size in sizes.items()
        }
        self.unassigned = list(unassigned)
        self.labelled: set[str] = set()

    def ranked(self) -> dict[str, list[str]]:
        return {
            uid: [m for m in ids if m not in self.labelled]
            for uid, ids in self.members.items()
            if any(m not in self.labelled for m in ids)
        }

    async def reps(self, per_cluster: int) -> set[str]:
        return await _claimed_representatives(self.ranked(), per_cluster)

    async def pending(self, per_cluster: int) -> list[str]:
        reps = await self.reps(per_cluster)
        return sorted({*reps, *self.unassigned} - self.labelled)

    def label(self, crop_ids: list[str]) -> None:
        self.labelled.update(crop_ids)


@pytest.fixture(autouse=True)
def _store() -> SettingsFakeOpenSearch:
    return SettingsFakeOpenSearch({ITEMS: {}})


async def _run_rounds(world: _World, per_cluster: int, rounds: int = 8) -> set[str]:
    attempted: set[str] = set()
    for _ in range(rounds):
        todo = await world.pending(per_cluster)
        attempted.update(todo)
        world.label(todo)
    return attempted


def _bound(sizes: dict[int, int], k: int) -> int:
    return sum(min(k, size) for size in sizes.values())


@pytest.mark.asyncio
async def test_labelled_reps_leaving_their_cluster_are_not_replaced_by_the_next_members() -> None:
    world = _World({0: 8})
    first = await world.reps(2)
    assert first == {'k0_00', 'k0_01'}
    world.label(sorted(first))
    # The next refresh (30 s later, or after a restart) must not hand out k02, k03.
    assert await world.reps(2) == first
    assert await world.pending(2) == []


@pytest.mark.asyncio
async def test_total_attempts_over_many_refresh_rounds_stay_within_the_bound() -> None:
    sizes = {0: 12, 1: 3, 2: 40, 3: 1}
    world = _World(sizes)
    attempted = await _run_rounds(world, 5)
    assert len(attempted) == _bound(sizes, 5)
    per_cluster = {c: sum(1 for a in attempted if a.startswith(f'k{c}_')) for c in sizes}
    assert per_cluster == {c: min(5, size) for c, size in sizes.items()}


@pytest.mark.asyncio
async def test_a_policy_revision_change_or_a_restart_does_not_reopen_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes = {0: 10, 1: 10}
    world = _World(sizes)

    async def served(_session: Any, _project: Any, *, per_cluster: int) -> tuple[set[str], Any]:
        return await world.reps(per_cluster), PART

    monkeypatch.setattr(vlm_scope, 'served_representatives', served)
    await put_vlm_policy(VlmPolicyBody(scope='representatives', per_cluster=3), expected_revision=0)
    attempted: set[str] = set()
    for revision in range(1, 6):
        # a fresh cache each round = a worker restart; the revision moves too
        policy, reps, part = await ScopeCache().get(None, uuid.UUID(int=1), 'default')  # type: ignore[arg-type]
        assert (policy.revision, part) == (revision, PART)
        todo = sorted((reps or set()) - world.labelled)
        attempted.update(todo)
        world.label(todo)
        await put_vlm_policy(
            VlmPolicyBody(scope='representatives', per_cluster=3, conf_max=0.5 + revision / 100),
            expected_revision=revision,
        )
    assert len(attempted) == _bound(sizes, 3)


@pytest.mark.asyncio
async def test_raising_per_cluster_claims_only_the_difference() -> None:
    world = _World({0: 10})
    attempted = await _run_rounds(world, 2, 3)
    assert len(attempted) == 2
    attempted |= await _run_rounds(world, 5, 3)
    assert len(attempted) == 5
    # lowering it never un-claims or re-claims anything
    attempted |= await _run_rounds(world, 1, 3)
    assert len(attempted) == 5


@pytest.mark.asyncio
async def test_a_recluster_gives_the_new_clusters_a_fresh_k() -> None:
    world = _World({0: 10, 1: 10})
    assert len(await _run_rounds(world, 2, 3)) == 4
    rest = [m for ids in world.members.values() for m in ids if m not in world.labelled]
    world.members = {_uid(5): rest[::2], _uid(6): rest[1::2]}  # the old uids are gone
    assert len(await _run_rounds(world, 2, 4)) == 4  # K per NEW cluster, no cascade


@pytest.mark.asyncio
async def test_unassigned_crops_stay_in_scope() -> None:
    world = _World({0: 4}, unassigned=('u1',))
    attempted = await _run_rounds(world, 1, 3)
    assert attempted == {'k0_00', 'u1'}


def test_the_scope_filter_names_the_reps_as_uuids_and_lets_every_item_through_without_a_partition() -> (
    None
):
    crop = uuid.UUID(int=9)
    policy = VlmPolicy(scope='representatives')
    served = scope_filter(policy, reps={crop.hex}, part=PART)
    assert served is not None
    assert served.params == {'reps': [crop], 'part': PART}
    assert 'm.partition_id = :part' in served.where
    assert 's.crop_id = ANY(CAST(:reps AS uuid[]))' in served.where
    # no serving partition: the NOT EXISTS over a NULL partition holds for every item
    assert scope_filter(policy, reps=set(), part=None).params['part'] is None  # type: ignore[union-attr]
