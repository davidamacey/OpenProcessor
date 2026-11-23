"""What ingest stores for a library project besides objects: faces, their vectors and states, the
photo's whole-photo text, its search row and the ledger rows that say which photos went through
which analyser.

The engine stage reads the engine's face and text answers into a :class:`LibraryAnswer` with the
parsers the public routes use (:func:`~src.services.engine_inference.face_result`,
:func:`~src.services.engine_inference.ocr_result`); :func:`store_library` writes it in the group's
transaction of :func:`~src.services.curation.ingest_index.commit_group`, after the photos, items
and vectors. A workspace project has no such step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.config.project_context import current_project
from src.services.engine_inference import Engine, face_result, ocr_result


if TYPE_CHECKING:
    from src.clients import frame_engine

#: The engine branches a library photo tolerates failing: the photo is still stored, the face
#: ledger row says ``failed`` and no text rows are written.
LIBRARY_BRANCHES = frozenset({'faces', 'face_embed', 'ocr'})

FaceStatus = Literal['done', 'failed', 'skipped']


@dataclass(frozen=True)
class LibraryAnswer:
    """One photo's faces and text as the engine answered them (``None`` for a part that did not
    run), and what became of the faces branch."""

    faces: dict[str, Any] | None
    """``face_result`` with vectors: normalised boxes and landmarks, scores, quality, unit vectors;
    ``None`` unless ``faces_status`` is ``done``."""
    text: dict[str, Any] | None
    """``ocr_result`` unfiltered: the text lines in reading order; ``None`` when the branch failed."""
    faces_status: FaceStatus
    faces_reason: str | None = None
    """The engine's reason when ``faces_status`` is ``failed``."""


def is_library() -> bool:
    """Whether the bound project is a library."""
    return current_project().record.kind == 'library'


def library_answer(
    answer: frame_engine.EngineAnswer, width: int, height: int, *, faces_on: bool
) -> LibraryAnswer:
    """Read the faces and text of an engine answer whose frame is ``width`` x ``height`` pixels.

    A failed branch is a status, not an exception: the photo keeps its objects and the ledger
    records the failure. With ``faces_on`` false no face branch was asked for.
    """
    eng = Engine(answer, width, height)
    faces: dict[str, Any] | None = None
    status: FaceStatus = 'skipped'
    reason: str | None = None
    if faces_on:
        reason = eng.branch_error('faces') or eng.branch_error('face_embed')
        status = 'failed' if reason else 'done'
        if not reason:
            faces = face_result(eng, embedded=True)
    text = (
        None
        if eng.branch_error('ocr')
        else ocr_result(eng, filter_by_score=False, min_det_score=0.0, min_rec_score=0.0)
    )
    return LibraryAnswer(faces, text, status, reason)
