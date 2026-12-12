"""Where a combined item came from, for the item wire (plan 15a, ``origin_*`` and ``combine_*``).

Pure: the repository reads the photo's combine provenance rows and the photo's combine claims, and
:func:`item_origin` says what one item serves. The source of an item is the project named by its
oldest carried claim (actor ``combine:<job>:<source slug>``); an item with none (a machine-only
object a later source added to a duplicate photo) names the photo's first combine source, which is
inexact for that one case (coordinator ruling 1 on question 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

_CARRIED_PARTS = 3  # combine : job : source slug


@dataclass(frozen=True)
class CombineSource:
    """One ``combine`` row of ``photo_provenance``, in provenance order."""

    project: str
    image_id: uuid.UUID | None
    split: str | None
    t_s: float | None = None
    """Where in the origin video the copied still was taken (a still sent from a video), in seconds."""


@dataclass(frozen=True)
class CombineClaim:
    """One claim of actor kind ``combine`` on the item. ``payload`` is read for a conflict only."""

    kind: str
    actor: str
    payload: dict[str, Any] | None
    withdrawn: bool


@dataclass(frozen=True)
class ItemOrigin:
    project: str | None
    image_id: uuid.UUID | None
    split: str | None
    conflict_origins: tuple[str, ...]
    merged_origins: tuple[str, ...]
    t_s: float | None = None


def _carried_source(claim: CombineClaim) -> str | None:
    parts = claim.actor.split(':')
    return parts[2] if len(parts) == _CARRIED_PARTS and parts[0] == 'combine' else None


def _union(claims: Iterable[CombineClaim], key: str) -> tuple[str, ...]:
    found: dict[str, None] = {}
    for claim in claims:
        if claim.kind == 'combine_conflict' and not claim.withdrawn and claim.payload:
            found.update(dict.fromkeys(claim.payload.get(key) or ()))
    return tuple(found)


def item_origin(
    sources: Sequence[CombineSource], claims: Sequence[CombineClaim]
) -> ItemOrigin | None:
    """``None`` for an item no combine touched. ``claims`` are in claim order, withdrawn ones
    included: a withdrawn carried claim still says where the item came from."""
    if not sources and not claims:
        return None
    carried = next((s for s in map(_carried_source, claims) if s is not None), None)
    if carried is None:
        row = sources[0] if sources else None
    else:
        row = next((s for s in sources if s.project == carried), None)
    return ItemOrigin(
        project=carried if carried is not None else (row.project if row else None),
        image_id=row.image_id if row else None,
        split=row.split if row else None,
        conflict_origins=_union(claims, 'origins'),
        merged_origins=_union(claims, 'merged_origins'),
        t_s=row.t_s if row else None,
    )


__all__ = ['CombineClaim', 'CombineSource', 'ItemOrigin', 'item_origin']
