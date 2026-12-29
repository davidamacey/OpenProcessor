"""The analyses a staged ingest or a processing choice leaves for later, and the ledger rows that say so.

A library on the ``tiny`` footprint ingests staged (``OP_STAGED_INGEST``): the engine plan of an ingest holds the
detector and the library encoder, and the faces and the whole-photo text are not read. The photo's ``face_detector``
and ``text_reader`` ledger rows are written ``pending`` with the reason :data:`STAGED_REASON`; the ``faces`` and ``ocr``
scopes of the reprocess read the photos with such a row and write the rows ``done``, ``failed`` or ``skipped`` the way
an ingest does (``docs/design/deployment_profiles_plan.md`` section 6.3).
"""

from __future__ import annotations

from typing import Final, Literal, TypeGuard, get_args


AnalysisScope = Literal[
    'faces', 'ocr', 'signals', 'pose', 'obb', 'classify', 'expressions', 'focus'
]
ANALYSIS_SCOPES: Final[tuple[AnalysisScope, ...]] = get_args(AnalysisScope)
AbsentScope = Literal['obb', 'classify', 'expressions', 'focus']
"""The scopes whose waiting photos include the ones with no ledger row at all, every photo stored before the stage
existed (:mod:`src.db.repos.absent_analysis`)."""

LEDGER_KIND: Final[dict[AnalysisScope, str]] = {
    'faces': 'face_detector',
    'ocr': 'text_reader',
    'signals': 'signals',
    'pose': 'pose',
    'obb': 'obb',
    'classify': 'classifier',
    'expressions': 'face_expressions',
    'focus': 'focus_grid',
}
"""The analysis-ledger kind of each scope. ``faces``, ``ocr`` and ``signals`` fill the library's stores; ``pose``
and ``obb``
make items (:mod:`src.services.curation.reprocess_box_models`); ``classify`` adds the classifier's opinion of the
stored boxes (:mod:`src.services.curation.reprocess_classify`); ``expressions`` and ``focus`` add the blink and smile scores
and the sharpness grid to what is stored."""

STAGED_REASON: Final = 'staged'
"""The reason of a ``pending`` row a staged ingest wrote."""

STAGE_OFF_REASON: Final = 'stage_off'
"""The reason of a ``skipped`` ledger row of a stage the project's processing choice (or the run) left out:
the photos a later switch-on finds again (the ``analysis_skipped`` selector of the reprocess; for ``open_vocab`` the
``not_run`` selector, which also finds the photos that have no row)."""

FACES_KEPT_REASON: Final = 'faces_kept'
"""The reason of a ``skipped`` face row: the photo already holds faces of the machine (a staged refresh keeps the
old faces), which the face rule of a refresh owns, so the faces scope leaves them as they are."""


def is_analysis_scope(name: str) -> TypeGuard[AnalysisScope]:
    return name in ANALYSIS_SCOPES


__all__ = [
    'ANALYSIS_SCOPES',
    'FACES_KEPT_REASON',
    'LEDGER_KIND',
    'STAGED_REASON',
    'STAGE_OFF_REASON',
    'AbsentScope',
    'AnalysisScope',
    'is_analysis_scope',
]
