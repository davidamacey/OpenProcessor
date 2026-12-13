"""The shape of a seeded bench project (plan 18, section 5.3): every number and every per-row choice, no database.

``seed_project.py`` writes the rows; this module decides them, so a test can check the shape offline and a
re-seed gives equal rows. Every choice is a pure function of an integer and of the fixed :data:`SEED`
(splitmix64, no ``random`` state), so a batch can be drawn in any order and in any process.

The counts of P1 (one vehicle project: 1M photos, 2.5M items, 300 classes) are the constants below; a smaller
project scales them by its photo count (:func:`plan_for_photos`), so a smoke run and a neighbour have the same
shape as P1. The disk estimate of each part is not here: ``size_check.py`` measures it.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from typing import Final


SEED: Final = 20_261_213
MASK: Final = (1 << 64) - 1

P1_PHOTOS: Final = 1_000_000
P2_PHOTOS: Final = 4_000_000
MEAN_ITEMS_PER_PHOTO: Final = 2.5
ITEMS_PER_PHOTO_WEIGHTS: Final = (0.32, 0.25, 0.20, 0.12, 0.07, 0.04)
"""Share of photos holding 1, 2, ... 6 items (mean 2.49)."""

BOX_EDIT_EVERY: Final = 50
"""A region box edit (a person moved box ``b0``) on item ``i`` with ``i % 50 == 7``: 2 %."""
IMPORT_EVERY: Final = 20
"""An import-validated class on item ``i`` with ``i % 20 == 3``: 5 % (never an item a person labelled)."""
IMPORT_SHARES: Final = (1.0, 0.1, 0.01)
"""Three imports: the first holds ``IMPORT_ENTRIES``, the others a tenth and a hundredth of it."""
IMPORT_ENTRIES: Final = 100_000
"""Entries of the largest of the three imports at P1 (``dataset_import_images``)."""

CLASSES_P1: Final = 300
MERGED_P1: Final = 20
DEPRECATED_P1: Final = 10
HOTKEYS: Final = 26
CLASS_EXPONENT: Final = 1.0
"""Zipf exponent of class use over the active classes (rank ``r`` has weight ``1 / (r + 1) ** s``)."""

HOLDOUT_PERCENT: Final = 5.0
CLUSTERS_P1: Final = 20_000
CLUSTER_EXPONENT: Final = 0.9
REVIEW_CLUSTER_SHARE: Final = 0.30
UNASSIGNED_SHARE: Final = 0.01
PARTITION_ROLES: Final = ('retired', 'serving', 'pending')
"""Three partitions per space, written in this order: the first is replaced by the second, which serves
once filled; the third is activated and not filled (pending)."""
PARTITION_MOVE_SHARE: Final = {'retired': 0.15, 'serving': 0.0, 'pending': 0.05}
"""The share of base vectors that a partition places in another cluster than the serving one."""

NEAR_DUP_SHARE: Final = 0.05
NEAR_DUP_BLOCK: Final = 28
NEAR_DUP_BLOCK_CHANCE: Final = 0.4
NEAR_DUP_SIZES: Final = (2, 3, 4, 5)

LABEL_OPS_P1: Final = 20_000
LABEL_OPS_UNDONE_P1: Final = 500
JOBS_P1: Final = 200_000
OPEN_JOBS: Final = 50
EVENTS_P1: Final = 2_000_000
CONFIG_DOCS: Final = 50
EXPORTS_P1: Final = 10
TRAINING_RUNS_P1: Final = 20
BAKEOFF_RUNS_P1: Final = 10

NOISE_UNGROUPED: Final = 0.20
"""The norm of the noise added to a real vector, relative to its own: copies of one real vector differ."""
NOISE_GROUPED: Final = 0.05
"""A near-duplicate group's members are closer to each other than any two other copies."""
MIN_POOL: Final = 1_000
"""Fewer real vectors than this is a small repeated pool: refused."""

SMALL_NEIGHBOURS: Final = 20
SMALL_ITEMS: Final = (1_000, 10_000)
MID_ITEMS: Final = 100_000


# ---------------------------------------------------------------- the one source of choices


def mix(*parts: int) -> int:
    """A 64-bit hash of integers (splitmix64 over the running state)."""
    state = SEED & MASK
    for part in parts:
        state = (state + (part & MASK) + 0x9E3779B97F4A7C15) & MASK
        state = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        state = ((state ^ (state >> 27)) * 0x94D049BB133111EB) & MASK
        state ^= state >> 31
    return state


def unit(*parts: int) -> float:
    """A number in ``[0, 1)`` from :func:`mix`."""
    return (mix(*parts) >> 11) / float(1 << 53)


S_PHOTO_ITEMS, S_CLASS, S_HUMAN_CLASS, S_CLUSTER, S_MOVE, S_REVIEW, S_UNASSIGNED = range(1, 8)
S_BASE, S_GROUP_BLOCK, S_GROUP_SIZE, S_SCORE, S_JOB, S_EVENT, S_OP = range(8, 15)


# ---------------------------------------------------------------- items on photos


def items_on_photo(photo: int) -> int:
    """How many items photo ``photo`` (0-based) holds: 1 to 6, mean about 2.5."""
    u = unit(S_PHOTO_ITEMS, photo)
    return 1 + bisect_right(list(accumulate(ITEMS_PER_PHOTO_WEIGHTS))[:-1], u)


def core_items_on_photo(photo: int) -> int:
    """What ``ch2_seed_rows.seed_core`` already put on photo ``photo``: it writes one item per photo and
    puts item ``i`` with ``i % 10 == 1`` on the photo of item ``i - 1`` (two on that photo, none on its own)."""
    return {0: 2, 1: 0}.get(photo % 10, 1)


def extra_items_on_photo(photo: int) -> int:
    """The items the extension adds to photo ``photo`` so that it holds :func:`items_on_photo` (at least
    what the core seed gave it)."""
    return max(0, items_on_photo(photo) - core_items_on_photo(photo))


def total_items(photos: int) -> int:
    """The items of a project of ``photos`` photos: the core seed's plus the extension's."""
    return photos + sum(extra_items_on_photo(p) for p in range(photos))


# ---------------------------------------------------------------- classes


@dataclass(frozen=True)
class ClassRow:
    class_id: int
    name: str
    deprecated: bool
    merged_into: int | None
    hotkey: str | None


def classes_for(items: int) -> int:
    return max(10, min(CLASSES_P1, items // 100))


def class_name(class_id: int) -> str:
    return f'bench_class_{class_id:03d}'


def class_rows(count: int) -> list[ClassRow]:
    """The class registry: ``count`` classes in use order (id 0 the most used); the tail holds the merged
    ones (deprecated, merged into a class of the head) and the deprecated ones, the same share as P1's
    20 and 10 of 300. Hotkeys go to the 26 most used."""
    merged = round(count * MERGED_P1 / CLASSES_P1)
    deprecated = round(count * DEPRECATED_P1 / CLASSES_P1)
    active = count - merged - deprecated
    hot = min(HOTKEYS, active)
    rows = []
    for class_id in range(count):
        is_merged = active <= class_id < active + merged
        is_deprecated = is_merged or class_id >= active + merged
        rows.append(
            ClassRow(
                class_id,
                class_name(class_id),
                is_deprecated,
                class_id % max(1, active) if is_merged else None,
                'abcdefghijklmnopqrstuvwxyz'[class_id] if class_id < hot else None,
            )
        )
    return rows


@dataclass(frozen=True)
class ClassUse:
    """Power-law use of the active classes: :meth:`pick` maps a number of ``[0, 1)`` to a class id."""

    cumulative: tuple[float, ...]

    @classmethod
    def of(cls, active: int, exponent: float = CLASS_EXPONENT) -> ClassUse:
        weights = [1.0 / (rank + 1) ** exponent for rank in range(active)]
        total = sum(weights)
        return cls(tuple(accumulate(w / total for w in weights)))

    def pick(self, u: float) -> int:
        return min(bisect_right(self.cumulative, u), len(self.cumulative) - 1)


def active_classes(count: int) -> int:
    rows = class_rows(count)
    return sum(1 for r in rows if not r.deprecated)


def detector_class(use: ClassUse, item: int) -> int:
    return use.pick(unit(S_CLASS, item))


def human_class(use: ClassUse, item: int) -> int:
    """The class a person gives item ``item``: drawn again from the same use, so it often differs from the detector's."""
    return use.pick(unit(S_HUMAN_CLASS, item))


# ---------------------------------------------------------------- claims beyond the core seed


def has_box_edit(item: int) -> bool:
    return item % BOX_EDIT_EVERY == 7


def has_import_claim(item: int) -> bool:
    return item % IMPORT_EVERY == 3


# ---------------------------------------------------------------- vectors and near-duplicate groups


def group_of_block(block: int) -> int:
    """The size of the near-duplicate group at the start of block ``block`` of :data:`NEAR_DUP_BLOCK`
    items, or 0 when it has none."""
    if unit(S_GROUP_BLOCK, block) >= NEAR_DUP_BLOCK_CHANCE:
        return 0
    return NEAR_DUP_SIZES[mix(S_GROUP_SIZE, block) % len(NEAR_DUP_SIZES)]


def group_anchor(item: int) -> int | None:
    """The first item of the near-duplicate group that holds ``item``, or ``None`` when it is in none."""
    block, offset = divmod(item, NEAR_DUP_BLOCK)
    return block * NEAR_DUP_BLOCK if offset < group_of_block(block) else None


def near_dup_groups(items: int) -> list[tuple[int, int]]:
    """``(first item, size)`` of every group of a project of ``items`` items (a block cut by the end is shorter)."""
    groups = []
    for block in range((items + NEAR_DUP_BLOCK - 1) // NEAR_DUP_BLOCK):
        size = min(group_of_block(block), items - block * NEAR_DUP_BLOCK)
        if size >= NEAR_DUP_SIZES[0]:
            groups.append((block * NEAR_DUP_BLOCK, size))
    return groups


def base_vector(item: int, pool: int) -> int:
    """The real vector (of ``pool``) that item ``item`` is a noisy copy of; the members of a group share one."""
    anchor = group_anchor(item)
    return mix(S_BASE, item if anchor is None else anchor) % pool


def noise_norm(item: int) -> float:
    return NOISE_UNGROUPED if group_anchor(item) is None else NOISE_GROUPED


# ---------------------------------------------------------------- cluster partitions


@dataclass(frozen=True)
class ClusterShape:
    """The sizes of the clusters of a partition: power law, :meth:`pick` maps a number of ``[0, 1)`` to a cluster."""

    cumulative: tuple[float, ...]

    @classmethod
    def of(cls, clusters: int, exponent: float = CLUSTER_EXPONENT) -> ClusterShape:
        weights = [1.0 / (rank + 1) ** exponent for rank in range(clusters)]
        total = sum(weights)
        return cls(tuple(accumulate(w / total for w in weights)))

    def pick(self, u: float) -> int:
        return min(bisect_right(self.cumulative, u), len(self.cumulative) - 1)


def clusters_for(items: int) -> int:
    return max(2, round(items * CLUSTERS_P1 / (P1_PHOTOS * MEAN_ITEMS_PER_PHOTO)))


def cluster_of(shape: ClusterShape, role: str, base: int) -> int | None:
    """The cluster (rank, 0 the largest) that the real vector ``base`` falls in for partition ``role``; ``None``: unassigned.

    Items that are copies of one real vector share a cluster. A partition other than the serving one moves
    :data:`PARTITION_MOVE_SHARE` of the vectors to another cluster."""
    if unit(S_UNASSIGNED, base) < UNASSIGNED_SHARE:
        return None
    number = PARTITION_ROLES.index(role) + 1
    moved = unit(S_MOVE, number, base) < PARTITION_MOVE_SHARE[role]
    return shape.pick(unit(S_CLUSTER, base, number if moved else 0))


def cluster_in_review(rank: int) -> bool:
    return unit(S_REVIEW, rank) < REVIEW_CLUSTER_SHARE


def membership(
    shape: ClusterShape, role: str, base: int, item: int
) -> tuple[int | None, str, float | None, float | None]:
    """``(cluster rank, state, score, margin)`` of item ``item`` (a copy of vector ``base``) in partition ``role``."""
    rank = cluster_of(shape, role, base)
    if rank is None:
        return None, 'unassigned', None, None
    score = 0.55 + 0.45 * unit(S_SCORE, item)
    if cluster_in_review(rank):
        return rank, 'review', round(score * 0.8, 4), round(0.02 + 0.05 * unit(S_SCORE, item, 1), 4)
    return rank, 'assigned', round(score, 4), round(0.1 + 0.3 * unit(S_SCORE, item, 1), 4)


# ---------------------------------------------------------------- the plan of a project


@dataclass(frozen=True)
class ProjectPlan:
    """What one seeded project holds; P1 is :func:`plan_for_photos` of :data:`P1_PHOTOS`."""

    photos: int
    items: int
    classes: int
    clusters: int
    jobs: int
    events: int
    label_ops: int
    label_ops_undone: int
    import_entries: int
    exports: int
    training_runs: int
    bakeoff_runs: int


def plan_for_photos(photos: int) -> ProjectPlan:
    """The plan of a project of ``photos`` photos: every count of the section 5.3 table scaled by ``photos / P1_PHOTOS``."""
    if photos < 1:
        raise ValueError('a project holds at least one photo')
    scale = photos / P1_PHOTOS
    items = total_items(photos)

    def part(at_p1: int, *, floor: int = 1) -> int:
        return max(floor, round(at_p1 * scale))

    return ProjectPlan(
        photos=photos,
        items=items,
        classes=classes_for(items),
        clusters=clusters_for(items),
        jobs=part(JOBS_P1, floor=100),
        events=part(EVENTS_P1, floor=1_000),
        label_ops=part(LABEL_OPS_P1, floor=20),
        label_ops_undone=part(LABEL_OPS_UNDONE_P1, floor=1),
        import_entries=part(IMPORT_ENTRIES, floor=10),
        exports=part(EXPORTS_P1, floor=1),
        training_runs=part(TRAINING_RUNS_P1, floor=1),
        bakeoff_runs=part(BAKEOFF_RUNS_P1, floor=1),
    )


def neighbour_photos() -> list[tuple[str, int]]:
    """``(slug, photos)`` of the neighbour projects: 20 small ones of 1,000 to 10,000 items (evenly spread)
    and one of 100,000 items (section 5.2, row N). The 50k library is the restored source, not seeded."""
    low, high = SMALL_ITEMS
    out = []
    for n in range(SMALL_NEIGHBOURS):
        items = low + (high - low) * n // (SMALL_NEIGHBOURS - 1)
        out.append((f'bench-nb-{n + 1:02d}', max(1, round(items / MEAN_ITEMS_PER_PHOTO))))
    out.append(('bench-nb-mid', round(MID_ITEMS / MEAN_ITEMS_PER_PHOTO)))
    return out
