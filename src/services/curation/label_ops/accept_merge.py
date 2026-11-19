"""The act of the ``accept_machine`` label operation: a person bulk-accepts machine labels.

Each eligible item's current machine class becomes a validated human label with the label source
``human_bulk_accept``. Kept apart from :mod:`~src.services.curation.accept_machine` (which counts
and queues the operation) so the job body can build the act without importing the code that
starts it.

Which machine labels are accepted is decided once on the record,
:func:`~src.domain.claim_builders.accept_machine_eligible`; :func:`accept_clause` is the same rule
as a query (what the dry run counts and the start route selects) until the selection reads move to
the record.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.claim_builders import accept_machine, accept_machine_eligible
from src.domain.ingest_class_sources import (
    DETECTOR_CLASS_SOURCE,
    HUMAN_CLASS_SOURCE,
    classifier_class_sources,
)
from src.services.curation.class_sources import VLM_CATEGORY_SCORE, VLM_SUGGESTION_CLASS_SOURCES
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


def vlm_categories(min_confidence: float) -> list[str]:
    """The VLM's confidence categories whose score reaches ``min_confidence``."""
    return sorted(c for c, score in VLM_CATEGORY_SCORE.items() if score >= min_confidence)


def accept_clause(min_confidence: float, sources: Collection[str]) -> dict[str, Any]:
    """Items carrying a class that one of ``sources`` set with at least ``min_confidence``.

    The detector's confidence is its score (``confidence``); the VLM's is its category
    (``vlm_confidence``) mapped through the shared score table."""
    should: list[dict[str, Any]] = []
    if SOURCE_DETECTOR in sources:
        should.append(
            {
                'bool': {
                    'filter': [
                        {'terms': {'class_source': sorted(detector_sources())}},
                        {'range': {'confidence': {'gte': min_confidence}}},
                    ]
                }
            }
        )
    categories = vlm_categories(min_confidence)
    if SOURCE_VLM in sources and categories:
        should.append(
            {
                'bool': {
                    'filter': [
                        {'terms': {'class_source': sorted(VLM_SUGGESTION_CLASS_SOURCES)}},
                        {'terms': {'vlm_confidence': categories}},
                    ]
                }
            }
        )
    return {
        'bool': {
            'filter': [{'exists': {'field': 'class_id'}}],
            'should': should,
            'minimum_should_match': 1,
        }
    }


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
    'accept_clause',
    'detector_sources',
    'vlm_categories',
]
