"""The two-source scenario the combine job tests share (db tests, a ``RecordWorld``).

``cars-a`` and ``cars-b`` hold three photos each; one photo is the same file in both. They name
their classes differently (``sedan`` and ``lorry`` are B's names for ``car`` and ``truck``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import record_seed as seed


if TYPE_CHECKING:
    from .world import RecordWorld

S1 = [0.1, 0.1, 0.5, 0.5]
S2 = [0.6, 0.6, 0.9, 0.9]
SHARED_SEED = 500
SOURCES = ['cars-a', 'cars-b']

MAPPING = {
    'cars-a': [
        {'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'},
        {'dataset_class': 'truck', 'action': 'create', 'new_class_name': 'truck'},
    ],
    'cars-b': [
        {'dataset_class': 'sedan', 'action': 'map', 'new_class_name': 'car'},
        {'dataset_class': 'lorry', 'action': 'map', 'new_class_name': 'truck'},
    ],
}
CLASS_NAME, CLASS_SOURCE, LABEL_SOURCE, VALIDATED = 0, 1, 2, 3  # columns of ``record_job.PARITY``


@dataclass
class Scenario:
    """The image ids of the sources and the crop id of each seeded item."""

    a1: str
    a2: str
    a_shared: str
    b1: str
    b2: str
    b_shared: str
    crops: dict[str, str]


async def build(world: RecordWorld) -> Scenario:
    """A: a person's car, a machine's truck, and the shared photo with a machine car on each box.
    B: a person's sedan, an item-less photo, and the shared photo whose first box a person labels
    sedan (the same target class as A's, from a more trusted decider: a merge B wins) and whose
    second box a machine labels lorry (a different class, the same trust: a conflict A wins)."""
    await world.project('cars-a', ['car', 'truck'])
    await world.project('cars-b', ['sedan', 'lorry'])
    a1, (a1_car,) = await world.add_image('cars-a', items=[{'cls': 'car', 'bbox': S1}])
    a2, (a2_truck,) = await world.add_image('cars-a', items=[{'bbox': S2}])
    await seed.vlm_opinion(world, 'cars-a', a2_truck, 'truck')
    a_shared, (a_s1, a_s2) = await world.add_image(
        'cars-a', seed=SHARED_SEED, items=[{'bbox': S1}, {'bbox': S2}]
    )
    await seed.vlm_opinion(world, 'cars-a', a_s1, 'car')
    await seed.vlm_opinion(world, 'cars-a', a_s2, 'car')
    b1, (b1_sedan,) = await world.add_image('cars-b', items=[{'cls': 'sedan', 'bbox': S1}])
    b2, _ = await world.add_image('cars-b')
    b_shared, (b_s1, b_s2) = await world.add_image(
        'cars-b', seed=SHARED_SEED, items=[{'cls': 'sedan', 'bbox': S1}, {'bbox': S2}]
    )
    await seed.vlm_opinion(world, 'cars-b', b_s2, 'lorry')
    crops = {
        'a1_car': a1_car,
        'a2_truck': a2_truck,
        'a_s1': a_s1,
        'a_s2': a_s2,
        'b1_sedan': b1_sedan,
        'b_s1': b_s1,
        'b_s2': b_s2,
    }
    return Scenario(a1, a2, a_shared, b1, b2, b_shared, crops)
