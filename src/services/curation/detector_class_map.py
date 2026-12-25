"""Map a detector's output index to a registry class by NAME.

A detector's class index is local to that model; the class registry is append-only and gets gaps.
The only identity that crosses the boundary is the name: the model's own name for the index
(its labels), then the active registry class carrying that name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.ingest_profiles import model_class_name
from src.core.logging import get_logger
from src.services.classes.registry import get_class_registry
from src.services.classes.resolve import ensure_classes_by_name
from src.services.curation.detector_vocabulary import DETECTOR_CLASS_GROUP, detector_class_notes
from src.services.curation.ingest_detector_items import detector_identity
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.config import DetectionProfile


logger = get_logger(__name__)


def registry_class_for(
    profile: DetectionProfile, model_index: int, by_name: dict[str, tuple[int, str]]
) -> tuple[int, str] | None:
    """The active registry class ``(class_id, class_name)`` named like the model's output
    ``model_index``, or ``None`` (logged) when the model has no name for it or the registry has
    no active class of that name. ``by_name`` is ``registry_name_index(registry)``."""
    name = model_class_name(profile, model_index)
    found = by_name.get(normalize_class_name(name)) if name else None
    if found is None:
        # The index is context for the operator, never an identity.
        logger.info(
            'detector_class_unmapped',
            detector=detector_identity(profile)[0],
            model_name=name,
            model_index=model_index,
        )
    return found


async def ensure_detector_classes(
    wanted: Sequence[tuple[str, str]],
) -> dict[str, tuple[int, str]]:
    """``{name: (class_id, class_name)}`` of the bound project's active class for each ``(name,
    label)`` of ``wanted`` (``name`` the detector label in registry-name form, ``label`` as the
    detector spells it), created under the ``detector`` group where no class holds or held the
    name, all in one transaction. A label whose class was renamed answers the renamed class; one
    whose class is deprecated is left out of the answer. The same create
    ``POST /classes/seed_from_detector`` makes: append-only, idempotent, a concurrent writer of
    the same name yields the same id."""
    ordered = sorted(dict(wanted).items())
    resolved = await ensure_classes_by_name(
        get_class_registry(),
        [(name, DETECTOR_CLASS_GROUP, detector_class_notes(label)) for name, label in ordered],
        accept_former=True,
    )
    return {
        name: (r.class_id, r.class_name)
        for (name, _label), r in zip(ordered, resolved, strict=True)
        if not r.deprecated
    }
