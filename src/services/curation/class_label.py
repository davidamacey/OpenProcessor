"""The single writer of a validated class label on an item.

Every human class-label write (``label_crop``, ``batch_label_crops``
(``src/routers/curation/crops_write.py``), ``move_crops``, and
``POST /review/new_class_proposals/resolve``
(``src/routers/curation/review_resolve.py``)) and every dataset-import
class-label write (``dataset_import/job.py``) go through this module.
There is no second dict literal anywhere else that sets
``class_validated: True`` together with a human/import ``class_source`` —
``tests/test_class_label_single_writer.py`` is the gate.

:class:`ItemLabel` is the one label shape both writers build: ``.human(...)``
for a human write, ``.imported(...)`` for a dataset import. Both flow
through :func:`class_label_fields`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from src.domain.ingest_class_sources import (
    DETECTOR_CLASS_SOURCE,
    HUMAN_CLASS_SOURCE,
    LABEL_IMPORT_CLASS_SOURCE,
    LABEL_SOURCE_IMPORT,
    PROPAGATED_CLASS_SOURCE,
)
from src.services.detection.cascade_detect.sanity import class_provenance
from src.utils.timeutil import now_iso


ADOPT_DETECTOR_LABELER = 'adopt_detector'
"""``class_labeler`` of a class the detector named that an adoption wrote."""

ASSIST_LOOP = 'assist_loop'
"""``label_source``, detector and labeler of a propagated class."""


def human_class_provenance() -> dict[str, Any]:
    """Class provenance for every human class write."""
    from src.services.detection.profile_registry import region_profile_or_neutral

    human = region_profile_or_neutral()
    return class_provenance(
        detector=human.human_detector_name,
        detector_version=human.human_detector_version,
        labeler='human',
    )


def import_class_provenance(import_id: str, *, now: str | None = None) -> dict[str, Any]:
    """Class provenance for a dataset-import class write."""
    return class_provenance(
        detector='import', detector_version=import_id, labeler='import', labeled_at=now
    )


@dataclass(frozen=True)
class ItemLabel:
    """The one label shape every class-writer builds.

    ``source`` decides ``class_source``/``label_source``/provenance:
    ``"human"`` -> ``class_source=HUMAN_CLASS_SOURCE``; ``"import"`` ->
    ``class_source=LABEL_IMPORT_CLASS_SOURCE`` (``external_label``),
    ``label_source=LABEL_SOURCE_IMPORT``; ``"propagated"`` ->
    ``class_source=PROPAGATED_CLASS_SOURCE``, always unvalidated, the run id in
    ``class_detector_version``. ``validated=False`` is valid for
    ``source="import"`` (``options.label_trust: "suggestion"``) and implied for
    ``"propagated"``: the machine pipeline may still relabel it, so it must not
    be locked (:func:`src.domain.fold_locks.is_locked_class`).
    """

    class_id: int
    class_name: str
    source: Literal['human', 'import', 'propagated', 'detector']
    writer: str
    label_source: str | None = None
    validated: bool = True
    import_id: str | None = None
    labeled_at: str | None = None
    run_id: str | None = None
    op_id: str | None = None

    @classmethod
    def human(
        cls,
        *,
        class_id: int,
        class_name: str,
        label_source: str,
        writer: str,
        op_id: str | None = None,
    ) -> ItemLabel:
        return cls(
            class_id=class_id,
            class_name=class_name,
            source='human',
            writer=writer,
            label_source=label_source,
            op_id=op_id,
        )

    @classmethod
    def detector(
        cls, *, class_id: int, class_name: str, writer: str, op_id: str | None = None
    ) -> ItemLabel:
        """The class the detector itself named, adopted onto an item that had none: a machine
        label, never validated."""
        return cls(
            class_id=class_id,
            class_name=class_name,
            source='detector',
            writer=writer,
            validated=False,
            op_id=op_id,
        )

    @classmethod
    def propagated(cls, *, class_id: int, class_name: str, run_id: str, writer: str) -> ItemLabel:
        return cls(
            class_id=class_id,
            class_name=class_name,
            source='propagated',
            writer=writer,
            validated=False,
            run_id=run_id,
        )

    @classmethod
    def imported(
        cls,
        *,
        import_id: str,
        class_id: int,
        class_name: str,
        trust: Literal['validated', 'suggestion'] = 'validated',
        now: str | None = None,
        writer: str | None = None,
    ) -> ItemLabel:
        return cls(
            class_id=class_id,
            class_name=class_name,
            source='import',
            writer=writer or f'import:{import_id}',
            validated=trust == 'validated',
            import_id=import_id,
            labeled_at=now,
        )


def class_label_fields(label: ItemLabel) -> dict[str, Any]:
    """The class fields for a BRAND NEW item (no prior state to snapshot).

    The first write of a labeled object (a dataset import, or in principle any
    future first-write labeler).
    """
    if label.source == 'human':
        fields: dict[str, Any] = {
            'class_id': label.class_id,
            'class_name': label.class_name,
            'class_source': HUMAN_CLASS_SOURCE,
            'class_validated': True,
            'label_source': label.label_source or 'human',
            # Always written for a human label: a single label clears a stale tag.
            'label_op_id': label.op_id,
            **human_class_provenance(),
        }
    elif label.source == 'detector':
        fields = {
            'class_id': label.class_id,
            'class_name': label.class_name,
            'class_source': DETECTOR_CLASS_SOURCE,
            'class_validated': False,
            'label_source': DETECTOR_CLASS_SOURCE,
            'class_labeler': ADOPT_DETECTOR_LABELER,
            'class_labeled_at': now_iso(),
        }
    elif label.source == 'propagated':
        fields = {
            'class_id': label.class_id,
            'class_name': label.class_name,
            'class_source': PROPAGATED_CLASS_SOURCE,
            'class_validated': False,
            'label_source': ASSIST_LOOP,
            **class_provenance(
                detector=ASSIST_LOOP, detector_version=label.run_id or '', labeler=ASSIST_LOOP
            ),
        }
    else:
        fields = {
            'class_id': label.class_id,
            'class_name': label.class_name,
            'class_source': LABEL_IMPORT_CLASS_SOURCE,
            'class_validated': label.validated,
            'label_source': label.label_source or LABEL_SOURCE_IMPORT,
            **import_class_provenance(label.import_id or '', now=label.labeled_at),
        }
    return fields


__all__ = [
    'ItemLabel',
    'class_label_fields',
    'human_class_provenance',
    'import_class_provenance',
]
