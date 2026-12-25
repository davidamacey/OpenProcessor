"""Ingest items: detection of one image's items and the registry classes they name.

:class:`IngestItemsMixin` is mixed into
:class:`~src.services.curation.ingest.CurationIngestService`, which provides the
collaborators declared below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from sqlalchemy.exc import SQLAlchemyError, TimeoutError as PoolTimeoutError

from src.core.logging import get_logger
from src.db.repos.classes import ClassRegistryError
from src.domain.class_registry import snapshot_of
from src.services.curation.ingest_policy import (
    IngestPolicy,
    apply_detect_filter,
    assign_classes_by_name,
    awaits_class_by_name,
    registry_name_index,
)
from src.services.curation.ops_metrics import count_batch_fallback
from src.utils.class_names import normalize_class_name
from src.utils.stage_timing import stage_timer


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.config import DetectionProfile
    from src.domain.class_registry import ClassRegistryFile
    from src.services.curation.ingest_detect import WholeImageDetector
    from src.services.curation.ingest_models import DetectorError
    from src.services.curation.item_doc import DetectedItem


logger = get_logger(__name__)

#: What a failed class create is: the database, or the registry refusing a name.
CLASS_CREATE_ERRORS = (SQLAlchemyError, OSError, ClassRegistryError, ValueError)


class ClassEnsurer(Protocol):
    """Adds the registry classes for detector labels, all in one transaction: ``wanted`` holds
    ``(name, label)`` pairs (``name`` in registry-name form, ``label`` as the detector spells it);
    answers ``{name: (class_id, class_name)}``. A name a class holds or held is not added again;
    one that means a retired class is left out of the answer."""

    async def __call__(self, wanted: Sequence[tuple[str, str]]) -> dict[str, tuple[int, str]]: ...


@dataclass
class DetectResult:
    """``filter_detections``' output: the items to store, a secondary failure (not
    raised; the primary's items stand) and how many detections the project's
    detect filter dropped."""

    items: list[DetectedItem]
    detector_errors: list[DetectorError] = field(default_factory=list)
    n_filtered: int = 0


class IngestItemsMixin:
    """Detection and class steps of :class:`~src.services.curation.ingest.CurationIngestService`."""

    registry: ClassRegistryFile
    profile: DetectionProfile
    detector: WholeImageDetector
    policy: IngestPolicy
    # Creates a detector label's registry class; ``None`` resolves only against the registry as
    # it is (a caller with no registry to write to).
    class_ensurer: ClassEnsurer | None
    # Classes this service already created, by registry name: one registry write per name.
    ensured_classes: dict[str, tuple[int, str]]

    async def filter_detections(
        self,
        items: list[DetectedItem],
        width: int,
        height: int,
        detector_errors: list[DetectorError] | None = None,
        *,
        resolve: bool = True,
    ) -> DetectResult:
        """The project's detect filter and class resolution over detected items.

        ``resolve=False`` leaves the class resolution to the caller, which resolves the items of
        a whole batch at once (:meth:`resolve_classes`)."""
        items, n_filtered = apply_detect_filter(items, self.policy.detect, width, height)
        if resolve:
            [error] = await self.resolve_classes([items])
            if error is not None:
                raise error
        return DetectResult(items, detector_errors or [], n_filtered)

    async def resolve_classes(
        self, item_lists: Sequence[list[DetectedItem]]
    ) -> list[Exception | None]:
        """Give every item its registry class by name (``detect.class_resolution = by_name``),
        creating the classes the registry lacks first, all of them in one transaction for all
        the lists. Answers, per list, the error that kept a label of it from getting its class
        (the list's items stay without that class), else ``None``.

        A label that means a class (:meth:`~src.domain.results.RegistrySnapshot.class_of_label`:
        it holds the name, or held it before a rename), deprecated or not, the region class
        included, counts as known: none is brought back or duplicated (the rule
        ``seed_from_detector`` follows). A name this service
        created is not created again; a name another request created is in the registry snapshot
        the service was built with, or is found by name by the idempotent create. When the one
        transaction fails, each name is created alone, so a failure stays with the lists that
        carry that name.
        """
        if self.policy.detect.class_resolution != 'by_name':
            return [None] * len(item_lists)
        low_conf = f'{self.profile.name}_low_conf'
        failed: dict[str, Exception] = {}
        missing = self._missing_classes(item_lists, low_conf)
        if missing and self.class_ensurer is not None:
            with stage_timer('class_create'):
                try:
                    self.ensured_classes.update(await self.class_ensurer(list(missing.items())))
                except PoolTimeoutError as exc:  # no connection to retry with: fail them all now
                    failed = dict.fromkeys(missing, exc)
                except CLASS_CREATE_ERRORS as exc:
                    count_batch_fallback('class_create', exc)
                    logger.warning('ingest_batch_class_create_fell_back', n_names=len(missing))
                    for name, label in missing.items():
                        try:
                            self.ensured_classes.update(await self.class_ensurer([(name, label)]))
                        except CLASS_CREATE_ERRORS as one:
                            failed[name] = one
        index = {**registry_name_index(self.registry), **self.ensured_classes}
        for items in item_lists:
            assign_classes_by_name(items, index, low_conf)
        return [self._first_failure(items, failed, low_conf) for items in item_lists]

    def _missing_classes(
        self, item_lists: Sequence[list[DetectedItem]], low_conf: str
    ) -> dict[str, str]:
        """``{name: label}`` of the detector labels of these items that mean no class."""
        snapshot = snapshot_of(self.registry.classes)
        missing: dict[str, str] = {}
        for items in item_lists:
            for item in items:
                if not awaits_class_by_name(item, low_conf):
                    continue
                label = item.proposal_name or ''
                slug = normalize_class_name(label)
                if (
                    slug
                    and slug not in self.ensured_classes
                    and snapshot.class_of_label(slug) is None
                ):
                    missing.setdefault(slug, label)
        return missing

    @staticmethod
    def _first_failure(
        items: list[DetectedItem], failed: dict[str, Exception], low_conf: str
    ) -> Exception | None:
        for item in items:
            if awaits_class_by_name(item, low_conf):
                error = failed.get(normalize_class_name(item.proposal_name or ''))
                if error is not None:
                    return error
        return None
