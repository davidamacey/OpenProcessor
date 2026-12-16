"""The face predicates of a labeling project's items (plan 17 section 3.6, card F7a).

A face belongs to an item when the centre of the face box lies inside the item's detection box on the same photo. Both
boxes are normalised to the displayed frame. One ``EXISTS`` per predicate reads the faces of the item's photo through
``ix_faces_photo_key`` (the foreign key index of ``faces.photo_key``) with the project named beside row-level security,
and the item's own detections through ``uq_detections_item_analyser`` (``item_key`` leads); no statement reads a person,
a face state or a vector (a workspace makes none). Faces are served only to a scope that says so
(:attr:`~src.db.queries.item_filter.scope.FilterScope.faces_served`).

* ``face_eyes='closed'``: a judged face inside the box has its closed-eyes score at or above
  :data:`~src.domain.face_expressions.EYES_CLOSED_CUT`; ``'open'``: no such face, so an item with no face stays.
* ``face_smiling``: the same with :data:`~src.domain.face_expressions.SMILE_CUT`; ``True`` keeps the items with a
  smiling face, ``False`` every other.
* ``min_face_sharpness``: keep out an item with a measured face inside the box blurrier than the value; a face with no
  measure (``NULL``) stays, as the box-quality filters leave an unmeasured box.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.domain.face_expressions import EYES_CLOSED_CUT, SMILE_CUT


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.item_filter import ItemFilter

FIELDS: Final = frozenset({'face_eyes', 'face_smiling', 'min_face_sharpness'})

_FACE_IN_BOX: Final = (
    'SELECT 1 FROM faces f, detections d WHERE f.photo_key = s.photo_key AND f.project_id = s.project_id '
    'AND d.item_key = s.item_key '
    'AND (f.bbox[1] + f.bbox[3]) / 2 BETWEEN d.bbox[1] AND d.bbox[3] '
    'AND (f.bbox[2] + f.bbox[4]) / 2 BETWEEN d.bbox[2] AND d.bbox[4]'
)


def _exists(test: str) -> str:
    return f'EXISTS ({_FACE_IN_BOX} AND {test})'  # nosec B608  constant fragments; values are bound


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """``face_eyes``, ``face_smiling`` and ``min_face_sharpness`` of ``f``.

    Raises:
        ValueError: a face field is set and the scope does not serve faces (the route answers 400).
    """
    out: list[str] = []
    if not (FIELDS & {name for name in FIELDS if getattr(f, name) is not None}):
        return out
    if not scope.faces_served:
        msg = 'the face filters need a labeling project on a server that has faces on; faces are not served here'
        raise ValueError(msg)
    if f.face_eyes is not None:
        closed = _exists(f'f.eyes_closed >= {b.bind(EYES_CLOSED_CUT)}')
        out.append(closed if f.face_eyes == 'closed' else f'NOT {closed}')
    if f.face_smiling is not None:
        smiling = _exists(f'f.smile >= {b.bind(SMILE_CUT)}')
        out.append(smiling if f.face_smiling else f'NOT {smiling}')
    if f.min_face_sharpness is not None:
        out.append(f'NOT {_exists(f"f.sharpness < {b.bind(f.min_face_sharpness)}")}')
    return out
