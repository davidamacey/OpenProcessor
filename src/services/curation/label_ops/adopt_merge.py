"""The act of the ``adopt_detector`` label operation: each item gets its detector's class.

Kept apart from :mod:`~src.services.curation.detector_adoption` (which queues the operation) so
the operation's job body can build the act without importing the code that starts it.

Adoption writes a machine opinion, never a claim: one ``class_opinions`` row of source
``adopted_detector`` carrying the operation's id, which the fold ranks below every other opinion
and which the operation's undo deletes (15a sections 3.5 and 4.3). A person's, an import's or a
validated class, an item that already has a class, a held-out item and an excluded one are never
given a row.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.results import ResultWrite
from src.domain.fold_class import chosen_detection
from src.domain.ingest_class_sources import DETECTOR_CLASS_SOURCE
from src.services.record.human import Act
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.record.human import Builder, Seen

ADOPT_WRITER = 'machine:adopt_detector'
"""Writer id of the operation (a machine one: the lock rule never mistakes it for a human)."""

ADOPT_ANALYSER = 'adopt_detector'
"""The analyser of the rows: a classifier, so the detector lists never name it (INTERFACE 10.9)."""


def adoption_builder(classes: dict[str, tuple[int, str]], op_id: str, analyser_id: int) -> Builder:
    """``classes`` maps a detector name (registry-name form) to ``(class_id, class_name)``.

    The item is read as the fold shows it now: a class, a validated class, an exclusion or the
    holdout leaves it as it is, and so does a name with no class in ``classes``."""

    def build(seen: Seen) -> Act:
        state = seen.state
        if state.class_id is not None or state.class_validated or state.excluded or state.holdout:
            return Act()
        detection = chosen_detection(seen.inputs.detections)
        if detection is None:
            return Act()
        found = classes.get(normalize_class_name(detection.class_name or ''))
        if found is None:
            return Act()
        row = {
            'item_key': seen.key,
            'source': 'adopted_detector',
            'analyser_id': analyser_id,
            'class_name': found[1],
            'class_id_hint': found[0],
            'outcome': 'matched',
            'confidence': detection.confidence,
            'op_id': uuid.UUID(op_id),
        }
        return Act(
            results=[ResultWrite('class_opinions', [row])],
            classified={
                'class_id': found[0],
                'class_name': found[1],
                'class_source': DETECTOR_CLASS_SOURCE,
            },
        )

    return build


async def adoption_builder_for(session: AsyncSession, spec: dict[str, Any], op_id: str) -> Builder:
    """The builder of the stored recipe ``spec`` (``classes``), with the analyser of the rows."""
    analyser_id = await get_or_create_analyser(
        session, kind='classifier', name=ADOPT_ANALYSER, version='1', params={}
    )
    classes = {k: (v[0], v[1]) for k, v in spec['classes'].items()}
    return adoption_builder(classes, op_id, analyser_id)


__all__ = ['ADOPT_ANALYSER', 'ADOPT_WRITER', 'adoption_builder', 'adoption_builder_for']
