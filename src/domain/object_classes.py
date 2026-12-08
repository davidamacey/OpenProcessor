"""The detector classes the core routes name on the wire: a COCO index, its name and its category.

The stored record keeps a class by name (``items`` carry the project's class id, never a detector
index), so the index and the category are derived from the name here, at the wire edge only. The
table is the COCO subset the old per-category indexes held: vehicles and people.
"""

from __future__ import annotations

from enum import StrEnum


class DetectionCategory(StrEnum):
    """Detection categories the core routes group classes into."""

    VEHICLE = 'vehicle'
    PERSON = 'person'
    OTHER = 'other'


#: COCO class index to the class name the library stores.
CLASS_NAMES: dict[int, str] = {
    0: 'person',
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck',
    8: 'boat',
}
_INDEX_BY_NAME = {name: index for index, name in CLASS_NAMES.items()}
_VEHICLES = frozenset({2, 3, 5, 7, 8})


def category_of_index(class_id: int) -> DetectionCategory:
    """The category of a detector's COCO class index."""
    if class_id == 0:
        return DetectionCategory.PERSON
    if class_id in _VEHICLES:
        return DetectionCategory.VEHICLE
    return DetectionCategory.OTHER


def category_of_name(name: str | None) -> DetectionCategory:
    """The category of a stored class name (``other`` for a name outside the subset)."""
    index = _INDEX_BY_NAME.get(name or '')
    return DetectionCategory.OTHER if index is None else category_of_index(index)


def index_of_name(name: str | None) -> int:
    """The COCO index of a stored class name; 0 for a name the table does not hold (the field's
    minimum), which only a class outside the vehicle and person subset can carry."""
    return _INDEX_BY_NAME.get(name or '', 0)


def names_of_category(category: DetectionCategory) -> list[str]:
    """The class names of a category, in index order."""
    return [name for index, name in CLASS_NAMES.items() if category_of_index(index) is category]


def names_of_indexes(indexes: list[int]) -> list[str]:
    """The names of the COCO indexes the table holds (an unknown index names nothing)."""
    return [CLASS_NAMES[i] for i in indexes if i in CLASS_NAMES]
