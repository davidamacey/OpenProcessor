"""Class identity by NAME, in one place.

An item's class is identified by its ``class_name`` (registry slug) or its
``proposal_name`` (the detector's own raw label, e.g. ``traffic light``);
ids are never compared. A requested name matches either one after
:func:`~src.utils.class_names.normalize_class_name` (case, spaces, hyphens). The proposal
names an item only while it has no class: an item labelled away from the detector's guess
belongs to its class alone, so a class's list and its count are the same items.
The in-memory test (ingest policy) and the stored-item query (every filtered
list, ``src/db/queries/item_filter/scope.py``) are built from the same normalization so they cannot disagree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Iterable


def normalized_names(names: Iterable[str]) -> set[str]:
    """The distinct, non-empty normalized forms of ``names``."""
    return {n for n in (normalize_class_name(x) for x in names if x) if n}


def name_matches(
    names: Iterable[str], *, class_name: str | None, proposal_name: str | None
) -> bool:
    """Whether the item's class name, or its proposal name while it has no class, is one of
    ``names``."""
    wanted = normalized_names(names)
    named = class_name or proposal_name
    return named is not None and normalize_class_name(named) in wanted
