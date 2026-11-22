"""The face fold: a face's claims and machine edges, as its ``face_state``.

Pure. A live ``face_confirmed`` gives ``confirmed`` and its person, at the end of the person's
merge chain; a live ``face_rejected`` removes that person from the face's candidates for good; else
the best edge of the analyser ``face_grouping`` gives ``assigned`` and of ``face_review``
``suggested``. Any other analyser (a prototype included) assigns nothing; else ``unassigned``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.claims import Claim
    from src.domain.fold_gallery_state import EdgeView, FaceRef, FaceStateRow


def fold_face(
    face: FaceRef, claims: Sequence[Claim], edges: Sequence[EdgeView], merged: Mapping[int, int]
) -> FaceStateRow:
    """The ``face_state`` values of one face from its claims (withdraws included, as
    :func:`src.db.repos.claims.load_face_claims` loads them), its edges with their analyser names
    and ``merged`` (a merged person's key to the key it was merged into)."""
    raise NotImplementedError('GF step 5')
