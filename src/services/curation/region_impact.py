"""Region-profile activation impact: "if I activate this
profile, what happens to existing items", served by ``GET /region_profiles/active/impact`` and embedded in the
activate response.

No silent data rewrite, ever: this module only counts; nothing
here writes to an item.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from src.config import PENDING_STATUSES, RegionStatus
from src.config.project_context import current_project_id
from src.config.region_state import NO_PROFILE_ANALYSER
from src.db.queries.item_filter import FilterScope
from src.db.queries.totals import exact_total
from src.db.repos.items import pending_region_counts as pending_counts
from src.db.repos.region_impact import ResultGroup, result_groups, validated_region_items
from src.db.session import project_tx
from src.domain.item_filter import ItemFilter
from src.services.curation.region_requeue import REQUEUEABLE_STATUSES
from src.services.curation.reprocess_models import (
    ReprocessFilter,
    ReprocessRequest,
    ReprocessTargets,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config import DetectionProfile

#: The pending statuses, sourced from the enum module and not re-literaled here.
_PENDING_STATUSES: tuple[str, ...] = tuple(status.value for status in PENDING_STATUSES)

#: What a re-run of a stale profile moves: the failed and empty results, and the detected ones.
_STALE_STATUSES = frozenset(s.value for s in (*REQUEUEABLE_STATUSES, RegionStatus.DETECTED))


class ActivationImpactByProfile(BaseModel):
    name: str | None
    revision: int | None
    count: int


class ActivationImpact(BaseModel):
    """§4.6/§7.3.

    ``suggested_reprocess`` is the explicit re-run for "every unlocked,
    machine-written item the active profile@revision did not produce": a
    :class:`~src.services.curation.reprocess_models.ReprocessRequest` (a dry
    run) a client POSTs to ``/reprocess`` verbatim; ``stale_items`` is how
    many items it selects. ``None`` when there is no active profile or
    nothing is stale. Nothing here rewrites an item: the re-run is the
    caller's explicit action.
    """

    items_total: int
    by_profile: list[ActivationImpactByProfile]
    validated_items: int
    unseeded_items: int
    pending_items: int
    pending_not_matching: int
    stale_items: int = 0
    suggested_reprocess: ReprocessRequest | None = None


def _active_revision(profile: DetectionProfile) -> int | None:
    """The revision the config store has active for ``profile`` (``None``
    for an env/file-registered profile never activated through the store);
    the same stamp the detection worker writes on every region write."""
    from src.services.config_store import get_config_store

    ref = get_config_store().current.active_profile
    return ref[1] if isinstance(ref, tuple) and ref[0] == profile.name else None


def _revision(version: str) -> int | None:
    """A region-stage analyser's version is its profile revision; ``0`` is no revision."""
    return int(version) or None


def _is_stale(group: ResultGroup, profile: DetectionProfile, revision: int | None) -> bool:
    """Whether a re-run under ``profile@revision`` would move the group: a person did not validate
    it, its status is one a re-run moves, and another profile (or an older revision) made it. A result with no
    revision (0.7.0 stamped an environment profile with ``0``, and the upgrade imported that profile under its
    name) is not older than any revision of the same profile."""
    if group.validated or group.status not in _STALE_STATUSES:
        return False
    if group.profile != profile.name:
        return True
    made = _revision(group.revision)
    return revision is not None and made is not None and made < revision


def impact_of(
    groups: Sequence[ResultGroup],
    *,
    profile: DetectionProfile | None,
    revision: int | None,
    items_total: int,
    validated: int,
    pending: int,
    pending_in_scope: int,
) -> ActivationImpact:
    """The impact over what the record holds: ``groups`` are the region results by analyser,
    ``pending`` the items waiting for the region worker and ``pending_in_scope`` those the profile's
    parent classes let it fetch. An item no profile stamped (no result row, or a result written under
    no profile) is unseeded."""
    stamped = [g for g in groups if g.profile != NO_PROFILE_ANALYSER]
    by_profile: dict[tuple[str, int | None], int] = {}
    for g in stamped:
        key = (g.profile, _revision(g.revision))
        by_profile[key] = by_profile.get(key, 0) + g.n
    stale = 0 if profile is None else sum(g.n for g in groups if _is_stale(g, profile, revision))
    suggested = (
        None
        if profile is None or stale == 0
        else ReprocessRequest(
            targets=ReprocessTargets(
                filter=ReprocessFilter(
                    profile_not=profile.name, profile_revision_below=revision, include_detected=True
                )
            ),
            scopes=['region'],
            region_mode='redetect',
            dry_run=True,
        )
    )
    return ActivationImpact(
        stale_items=stale,
        suggested_reprocess=suggested,
        items_total=items_total,
        by_profile=[
            ActivationImpactByProfile(name=name, revision=rev, count=n)
            for (name, rev), n in by_profile.items()
        ],
        validated_items=validated,
        unseeded_items=max(0, items_total - sum(by_profile.values())),
        pending_items=pending,
        pending_not_matching=pending - pending_in_scope,
    )


async def compute_activation_impact(
    session: AsyncSession, *, profile: DetectionProfile | None
) -> ActivationImpact:
    """The bound project's region results by profile and revision, plus the validated and pending
    items, and (when ``profile`` is given) the pending items outside its ``parent_classes``."""
    project_id = current_project_id()
    parents = (
        []
        if profile is None
        else sorted({n.strip().lower() for n in profile.parent_classes if n and n.strip()})
    )
    async with project_tx(session, project_id):
        total = await exact_total(
            session,
            ItemFilter(),
            FilterScope(),
            project_id=project_id,
            holdout=None,
            excluded=None,
        )
        groups = await result_groups(session, project_id)
        validated = await validated_region_items(session, project_id)
        pending = sum((await pending_counts(session, project_id, _PENDING_STATUSES, [])).values())
        in_scope = (
            sum((await pending_counts(session, project_id, _PENDING_STATUSES, parents)).values())
            if parents
            else pending
        )
    assert total is not None  # an empty filter is summary keys: always exact
    return impact_of(
        groups,
        profile=profile,
        revision=None if profile is None else _active_revision(profile),
        items_total=total.n,
        validated=validated,
        pending=pending,
        pending_in_scope=in_scope,
    )


__all__ = ['ActivationImpact', 'ActivationImpactByProfile', 'compute_activation_impact']
