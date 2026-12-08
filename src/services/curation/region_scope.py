"""Which items get the region stage: a region profile's ``parent_classes``.

An empty set means every item. Otherwise an item is in scope when its
``class_name`` or its ``proposal_name`` (the ingest proposer's raw class
name, kept even after a relabel) names one of the parent classes,
compared case-insensitively. Ingest seeds only in-scope items
(:func:`~src.services.curation.item_doc.region_seed_status`) and the
detection worker only fetches them (:func:`in_parent_classes`), so a
profile change also stops items seeded before it from being processed.

Scope is a query-time filter, not a stored state: items seeded before a
narrowing keep ``pending_detection`` (no write, so a human- or
import-validated item is never touched, and they re-enter the queue if the
scope widens). The pending counts the drain verdict and the stats serve
therefore apply the same clause, or the drain would never finish.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable


def _normalized(names: Iterable[str]) -> list[str]:
    return sorted({n.strip().lower() for n in names if n and n.strip()})


def in_parent_classes(
    parent_classes: Iterable[str], *, class_name: str | None, proposal_name: str | None
) -> bool:
    """Whether an item with these names gets the region stage."""
    wanted = set(_normalized(parent_classes))
    if not wanted:
        return True
    return any(
        name is not None and name.strip().lower() in wanted for name in (class_name, proposal_name)
    )


def out_of_scope_reason(
    parent_classes: Iterable[str], *, class_name: str | None, proposal_name: str | None
) -> str | None:
    """Why the region stage skips an item, or ``None`` when it applies.

    The sentence served to the config-test UI; the verdict itself is
    :func:`in_parent_classes`, the worker's predicate.
    """
    if in_parent_classes(parent_classes, class_name=class_name, proposal_name=proposal_name):
        return None
    wanted = ', '.join(_normalized(parent_classes))
    evaluated = (class_name or '').strip() or (proposal_name or '').strip() or '(none)'
    return (
        f"item class {evaluated!r} is not one of the profile's "
        f'parent classes ({wanted}); the worker skips it'
    )


def active_parent_classes() -> list[str]:
    """The active region profile's ``parent_classes`` (empty: no profile or every item)."""
    from src.services.detection.profile_registry import get_active_region_profile

    profile = get_active_region_profile()
    return [] if profile is None else list(profile.parent_classes)


__all__ = [
    'active_parent_classes',
    'in_parent_classes',
    'out_of_scope_reason',
]
