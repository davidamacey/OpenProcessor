"""What one run of one level needs: the space and its vector table, the cuts and the guards.

Resolved once per job from the active profile and the registry (``embedding_space``), so no
reader computes a table name and a run records the exact space it grouped. The core level reads
the core global index instead (``runs.CoreSource``): its plan has no vector table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain import near_dup as rules
from src.domain.embedding_spaces import Target
from src.services.core_encoder import core_space
from src.services.embedding_spaces.resolve import embedding_space


if TYPE_CHECKING:
    from src.services.near_duplicates.profiles import ActiveProfile

IMAGE = 'image'
ITEM = 'item'
_TARGETS = {IMAGE: Target.FRAME, ITEM: Target.ITEM}


@dataclass(frozen=True)
class LevelPlan:
    level: str
    space_key: str
    vector_table: str | None
    """The space's vector table (``embedding_spaces.vector_table``); ``None`` for the core level."""
    dim: int
    dedup_cosine: float
    leak_cosine: float
    k: int
    max_group_size: int
    same_detector_class: bool

    @property
    def lowest_cut(self) -> float:
        return min(self.dedup_cosine, self.leak_cosine)

    @property
    def is_item(self) -> bool:
        return self.level == ITEM

    @property
    def has_leak(self) -> bool:
        """Every level but the core one keeps a second, looser grouping for the train/test guard."""
        return self.level != rules.CORE

    @property
    def params(self) -> dict[str, float | int | bool]:
        """The cuts a run records (``near_dup_runs.params``)."""
        return {
            'dedup_cosine': self.dedup_cosine,
            'leak_cosine': self.leak_cosine,
            'k': self.k,
            'max_group_size': self.max_group_size,
            'same_detector_class': self.same_detector_class,
        }


async def level_plan(profile: ActiveProfile, level: str) -> LevelPlan:
    """The plan of ``level`` for the bound project. ``k`` applies to the image level only; an
    item candidate pool is already bounded by its image leak group."""
    if level not in _TARGETS:
        msg = f'level {level!r} has no project plan'
        raise ValueError(msg)
    section = profile.body.image if level == IMAGE else profile.body.item
    space = await embedding_space(_TARGETS[level], section.space_key)
    return LevelPlan(
        level=level,
        space_key=space.space_key,
        vector_table=space.vector_table,
        dim=space.dim,
        dedup_cosine=section.dedup_cosine,
        leak_cosine=section.leak_cosine,
        k=profile.body.image.k,
        max_group_size=section.max_group_size,
        same_detector_class=level == ITEM and profile.body.item.same_detector_class,
    )


def core_plan() -> LevelPlan:
    """The plan of the core global index: the core encoder's space, one cut, no profile.

    The core index belongs to no project, so there is no embedding-space registry entry to
    resolve and no profile to read: the cut is the code default and the space is the core encoder's (``core_space``).
    """
    return LevelPlan(
        level=rules.CORE,
        space_key=core_space('frame'),
        vector_table=None,
        dim=0,
        dedup_cosine=rules.DEFAULT_CORE_DEDUP_COSINE,
        leak_cosine=rules.DEFAULT_CORE_DEDUP_COSINE,
        k=rules.DEFAULT_K,
        max_group_size=rules.DEFAULT_MAX_GROUP_SIZE,
        same_detector_class=False,
    )
