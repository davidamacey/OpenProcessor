"""Adopt detector classes: give the items the detector named but nobody classed that class.

An item the detector found keeps the detector's own label (``detector_class_name``). Items stored
before ingest assigned it, or stored while the registry lacked the class, have no ``class_id``.
Adoption writes the class by NAME (class identity is the name, never the detector's index) as the
detector's machine label (:data:`~src.domain.ingest_class_sources.DETECTOR_CLASS_SOURCE`, never
validated) and creates the registry classes it needs. It runs as a recorded label operation, so it
shows in Label history and can be undone.

Never written: an item with a class, a validated or human/import-locked one, a test-holdout item, a
human-excluded one. A detector name that matches a deprecated class or the region class is skipped
and reported (the rule ``seed_from_detector`` follows), never brought back or duplicated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.db.queries.label_op_where import adoptable_where
from src.db.repos.label_op_reads import adoptable_by_name, detector_names
from src.db.repos.selection_reads import selection_crop_ids
from src.db.session import project_tx
from src.domain.class_registry import snapshot_of
from src.services.curation.detector_class_map import ensure_detector_classes
from src.services.curation.item_selection import MAX_BULK_SELECTION
from src.services.curation.label_ops import record as label_op_record
from src.services.curation.label_ops.adopt_merge import ADOPT_WRITER
from src.services.curation.label_ops.store import NewLabelOp
from src.services.curation.region_class import item_classes
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.class_registry import ClassRegistryFile, RegistryClassEntry

logger = get_logger(__name__)

MAX_DETECTOR_NAMES = 5000
"""Distinct detector labels one census reads (an LVIS-sized vocabulary is about 1,200)."""


@dataclass(frozen=True)
class DetectorCensus:
    """The detector labels the items carry, by name (registry-name form)."""

    seen: dict[str, int]
    """Every detector name, to its adoptable items (``0`` for a name no unclassed item carries). Only
    the names are read (:func:`plan_adoption`): the counts are in ``adoptable``."""
    adoptable: dict[str, int]
    """The items :func:`~src.db.queries.label_op_where.adoptable_where` matches, per name."""


@dataclass(frozen=True)
class AdoptionPlan:
    """What adoption would do, by detector name (registry-name form)."""

    create: tuple[str, ...]
    """Names the registry lacks: a class is added for each, so that every label the detector
    produced is in the registry."""
    existing: dict[str, tuple[int, str]]
    """Names an active registry class holds or held: ``(class_id, class_name)``."""
    blocked: tuple[str, ...]
    """Names of a deprecated class or the region class: skipped."""
    adoptable: dict[str, int]
    """Adoptable items per detector name."""

    @property
    def items(self) -> int:
        """Items adoption would give a class: those whose name is in ``existing`` or ``create``.
        A name with no slug is never a class (ingest ``by_name`` skips it the same way), so its
        items are neither counted here nor written."""
        written = {*self.existing, *self.create}
        return sum(n for name, n in self.adoptable.items() if name in written)

    @property
    def blocked_items(self) -> int:
        """Adoptable items whose detector name is blocked: left without a class."""
        return sum(n for name, n in self.adoptable.items() if name in self.blocked)


def plan_adoption(census: DetectorCensus, classes: Iterable[RegistryClassEntry]) -> AdoptionPlan:
    """The plan for ``census`` against the registry's ``classes``."""
    classes = list(classes)
    snapshot = snapshot_of(classes)
    usable = {c.class_id: c.class_name for c in item_classes(classes)}
    create: list[str] = []
    existing: dict[str, tuple[int, str]] = {}
    blocked: list[str] = []
    for name in sorted(census.seen):
        meant = snapshot.class_of_label(name)
        if meant is not None and meant.class_id in usable:
            existing[name] = (meant.class_id, usable[meant.class_id])
        elif meant is not None:
            blocked.append(name)
        elif normalize_class_name(name):
            create.append(name)
    return AdoptionPlan(tuple(create), existing, tuple(blocked), dict(census.adoptable))


async def detector_census(session: AsyncSession, project_id: uuid.UUID) -> DetectorCensus:
    """The detector names of the project and the adoptable items per name (call inside
    ``project_tx``). A name every item of which already has a class is in ``seen`` with ``0``, so
    the registry still gets a class for every label the detector produced."""
    adoptable = await adoptable_by_name(session, project_id, limit=MAX_DETECTOR_NAMES)
    names = await detector_names(session, project_id, limit=MAX_DETECTOR_NAMES)
    if MAX_DETECTOR_NAMES in (len(names), len(adoptable)):
        logger.warning('detector_census_truncated', names=MAX_DETECTOR_NAMES)
    return DetectorCensus({n: adoptable.get(n, 0) for n in sorted({*names, *adoptable})}, adoptable)


@dataclass(frozen=True)
class AdoptionStart:
    """What :func:`start_adoption` did."""

    plan: AdoptionPlan
    created: tuple[str, ...]
    """Classes added to the registry."""
    op_id: uuid.UUID | None
    job_id: uuid.UUID | None
    """The recorded operation and its job; ``None`` when no item was left to label."""
    remaining: int
    """Adoptable items this operation does not cover (an operation writes at most
    ``MAX_BULK_SELECTION`` items): adopt again for the rest."""


async def start_adoption(
    session: AsyncSession,
    project: uuid.UUID,
    registry: ClassRegistryFile,
) -> AdoptionStart:
    """Add the registry classes the detector's labels need, then queue the recorded operation
    that gives the unclassed items their detector's class."""
    async with project_tx(session, project):
        census = await detector_census(session, project)
    plan = plan_adoption(census, registry.classes)
    classes = dict(plan.existing)
    created = await ensure_detector_classes([(normalize_class_name(n), n) for n in plan.create])
    for name in plan.create:
        # a class renamed or retired since the plan is left out of the answer: its items wait
        if (made := created.get(normalize_class_name(name))) is not None:
            classes[name] = made
    ids: list[str] = []
    if classes and plan.items:
        async with project_tx(session, project):
            ids = await selection_crop_ids(
                session,
                project,
                adoptable_where(sorted(classes)),
                limit=MAX_BULK_SELECTION,
            )
    if not ids:
        return AdoptionStart(plan, plan.create, None, None, 0)
    op_id, job = await label_op_record.start(
        session,
        project,
        op=NewLabelOp(
            kind='adopt_detector',
            writer=ADOPT_WRITER,
            class_name=None,
            class_id=None,
            target='selection',
            selected=len(ids),
        ),
        spec={
            'kind': 'adopt_detector',
            'writer': ADOPT_WRITER,
            'classes': {normalize_class_name(n): list(v) for n, v in classes.items()},
        },
        ids=ids,
    )
    return AdoptionStart(plan, plan.create, op_id, job.id, max(0, plan.items - len(ids)))


__all__ = [
    'MAX_DETECTOR_NAMES',
    'AdoptionPlan',
    'AdoptionStart',
    'DetectorCensus',
    'detector_census',
    'plan_adoption',
    'start_adoption',
]
