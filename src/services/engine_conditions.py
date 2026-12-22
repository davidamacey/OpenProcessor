"""The class ids an ``if_detected`` condition of an engine plan names, by the detector's labels."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.utils import class_names
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.domain.processing_plan import Branch


class UnknownClassError(ValueError):
    """An ``if_detected`` class name the detector has no label for (a 422 ``unknown_class``)."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f'unknown_class: {name}')


def condition_ids(
    model: str, if_detected: Mapping[Branch, tuple[str, ...]]
) -> dict[str, tuple[int, ...]]:
    """The class ids of ``model`` that each ``if_detected`` condition names: class identity is the
    name (:func:`normalize_class_name`), every id carrying a name counts.

    Raises:
        UnknownClassError: a name the detector has no label for.
    """
    ids_of: dict[str, list[int]] = {}
    for class_id, label in class_names.get_class_names(model).items():
        ids_of.setdefault(normalize_class_name(label), []).append(class_id)
    out: dict[str, tuple[int, ...]] = {}
    for branch, names in if_detected.items():
        ids: set[int] = set()
        for name in names:
            if name not in ids_of:
                raise UnknownClassError(name)
            ids.update(ids_of[name])
        out[branch] = tuple(sorted(ids))
    return out
