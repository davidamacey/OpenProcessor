"""The act of the ``accept_machine`` label operation: a person bulk-accepts machine labels.

Each eligible item's current machine class becomes a validated human label with the label source
``human_bulk_accept``. Kept apart from :mod:`~src.services.curation.accept_machine` (which counts
and queues the operation) so the job body can build the act without importing the code that
starts it.

Which machine labels are accepted is decided once on the record,
:func:`~src.domain.claim_builders.accept_machine_eligible`; the dry run and the start route select
with the same rule as SQL (:func:`~src.db.queries.label_op_where.accept_where`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.claim_builders import accept_machine, accept_machine_eligible
from src.domain.ingest_class_sources import (
    DETECTOR_CLASS_SOURCE,
    HUMAN_CLASS_SOURCE,
    classifier_class_sources,
)
from src.services.curation.class_sources import VLM_SUGGESTION_CLASS_SOURCES
from src.services.record.human import Act
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Collection

    from src.services.record.human import Builder, Seen

ACCEPT_WRITER = 'human:accept_machine'
"""Writer id of the operation: a person's decision, so the lock rule treats the result as human."""

SOURCE_DETECTOR = 'detector'
SOURCE_VLM = 'vlm'


def detector_sources() -> frozenset[str]:
    """``class_source`` of a label the detector (or an ingest classifier) set."""
    return frozenset({DETECTOR_CLASS_SOURCE, *classifier_class_sources()})


def accept_class_sources(sources: Collection[str]) -> frozenset[str]:
    """The ``class_source`` values the chosen ``sources`` (``detector``, ``vlm``) stand for: the
    labels an accept may take. The builder and the selection both read this."""
    return (detector_sources() if SOURCE_DETECTOR in sources else frozenset()) | (
        VLM_SUGGESTION_CLASS_SOURCES if SOURCE_VLM in sources else frozenset()
    )


def accept_builder(spec: dict[str, Any], op_id: str) -> Builder:
    """The accept of the stored recipe ``spec`` (``classes``, ``min_confidence``, ``sources``).

    ``classes`` maps a class name (registry-name form) to the ``(class_id, class_name)`` of an
    active registry class. An item the rule of :func:`~src.domain.claim_builders.accept_machine_eligible`
    refuses (a person's, validated, held out, excluded, dismissed, in the audit, below the bar), and
    a class not in ``classes`` (deprecated, the region class or gone), is left as it is. The rule runs
    on the item as the fold shows it now, so a person's label made since the ids were snapshotted
    is never replaced."""
    classes = {k: (v[0], v[1]) for k, v in spec['classes'].items()}
    sources = set(spec['sources'])
    detectors = detector_sources() if SOURCE_DETECTOR in sources else frozenset()
    vlms = VLM_SUGGESTION_CLASS_SOURCES if SOURCE_VLM in sources else frozenset()

    def build(seen: Seen) -> Act:
        state = seen.state
        if not accept_machine_eligible(
            state,
            min_confidence=spec['min_confidence'],
            detector_sources=detectors,
            vlm_sources=vlms,
        ):
            return Act()
        found = classes.get(normalize_class_name(state.class_name or ''))
        if found is None:
            return Act()
        return Act(
            claims=accept_machine(
                seen.view, class_name=found[1], class_id_hint=found[0], op_id=op_id
            ),
            classified={
                'class_id': found[0],
                'class_name': found[1],
                'class_source': HUMAN_CLASS_SOURCE,
            },
        )

    return build


__all__ = [
    'ACCEPT_WRITER',
    'SOURCE_DETECTOR',
    'SOURCE_VLM',
    'accept_builder',
    'accept_class_sources',
    'detector_sources',
]
