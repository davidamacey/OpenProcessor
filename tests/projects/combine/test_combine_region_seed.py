"""Items copied into a project with an active region profile are queued for its region stage, as ingest queues the
items it creates: only those in the profile's scope that have no region result and no person's box.

Offline: the fold read and the writes are fakes at the module's seams; the same rule over real rows is in
``tests/library/test_send_carries_corrections.py`` (marker ``db``).
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.config.region_state import RegionStatus
from src.services.projects.combine import region_seed
from tests._fake_args import fake_session

from .source_fakes import item


if TYPE_CHECKING:
    from src.services.record.apply import FoldContext


PROJECT = uuid.UUID(int=3)


class _World:
    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, folded: dict[int, tuple[str | None, str | None]]
    ) -> None:
        self.reset: list[list[int]] = []
        self.applied: list[list[int]] = []
        self.reads = 0

        async def see_items(_s: Any, _p: Any, keys: Any, *, context: Any) -> dict[int, Any]:
            self.reads += 1
            return {
                k: SimpleNamespace(
                    state=SimpleNamespace(region_status=folded[k][0], class_name=folded[k][1])
                )
                for k in keys
                if k in folded
            }

        async def analyser(_s: Any, **_k: Any) -> int:
            return 4

        async def reset(_s: Any, project: uuid.UUID, keys: Any, analyser_id: int) -> int:
            assert (project, analyser_id) == (PROJECT, 4)
            self.reset.append(sorted(keys))
            return len(keys)

        async def apply(_s: Any, _p: Any, *, item_keys: Any, context: Any) -> None:
            self.applied.append(sorted(item_keys))

        monkeypatch.setattr(region_seed, 'see_items', see_items)
        monkeypatch.setattr(region_seed, 'get_or_create_analyser', analyser)
        monkeypatch.setattr(region_seed, 'reset_region_results', reset)
        monkeypatch.setattr(region_seed, 'apply', apply)

    def seed(self, items: dict[int, Any], parents: tuple[str, ...] | None) -> None:
        context = cast('FoldContext', None)  # only handed to the faked fold
        asyncio.run(
            region_seed.seed_copied(
                fake_session(), PROJECT, items, parents=parents, context=context
            )
        )


def test_only_in_scope_items_without_a_status_are_queued(monkeypatch: pytest.MonkeyPatch) -> None:
    proposed = {'detections': [{'detection_key': 1, 'proposal_name': 'Car'}]}
    world = _World(
        monkeypatch,
        {
            1: (None, 'car'),
            2: (RegionStatus.DETECTED.value, 'car'),  # a result or a person's boxes
            3: (None, 'tree'),
            4: (None, None),  # unclassed, proposed as a car
        },
    )

    world.seed({1: item(1), 2: item(2), 3: item(3), 4: item(4, results=proposed)}, ('Car',))

    assert world.reset == [[1, 4]]
    assert world.applied == [[1, 4]]


def test_a_profile_with_no_parent_classes_queues_every_item_without_a_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, {1: (None, 'tree'), 2: (None, None)})

    world.seed({1: item(1), 2: item(2)}, ())

    assert world.reset == [[1, 2]]


def test_no_active_profile_reads_and_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, {1: (None, 'car')})

    world.seed({1: item(1)}, None)

    assert (world.reads, world.reset, world.applied) == (0, [], [])


@pytest.mark.parametrize(
    ('status', 'parents'), [(None, None), (RegionStatus.PENDING_DETECTION, ('car',))]
)
def test_the_scope_is_the_bound_projects_active_profile(
    monkeypatch: pytest.MonkeyPatch,
    status: RegionStatus | None,
    parents: tuple[str, ...] | None,
) -> None:
    fresh: list[bool] = []

    class Store:
        async def ensure_fresh(self) -> None:
            fresh.append(True)

    monkeypatch.setattr(region_seed, 'get_config_store', Store)
    monkeypatch.setattr(region_seed, 'region_seed_status', lambda: status)
    monkeypatch.setattr(region_seed, 'active_parent_classes', lambda: ['car'])

    assert asyncio.run(region_seed.region_parents()) == parents
    assert fresh == [True]
