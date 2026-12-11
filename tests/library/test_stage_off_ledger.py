"""A stage the project's processing choice leaves out writes a ``skipped`` ledger row with the reason ``stage_off``.

The reprocess selector ``analysis_skipped`` finds those rows, so a stage turned on later fills the photos stored
while it was off. The plate pass leaves the photos stored with ``detect`` off alone. Same fixtures as the library
ingest tests.
"""

from __future__ import annotations

from dataclasses import replace

from src.services.curation.ingest_library import (
    LibraryAnalysers,
    LibraryAnswer,
    LibraryPhoto,
    library_rows,
)


def _row_kinds(answer: LibraryAnswer) -> set[tuple[str, str, str | None]]:
    photo = LibraryPhoto(7, 'img', 100, 100, answer)
    rows = library_rows([photo], LibraryAnalysers(face=1, text=2, grouping=3, signals=4))
    return {(e.kind, e.state, e.reason) for e in rows.ledger}


def test_signals_off_writes_a_skipped_signals_row_and_no_signals_values() -> None:
    answer = replace(LibraryAnswer(None, None, 'skipped'), signals_off=True)
    photo = LibraryPhoto(7, 'img', 100, 100, answer)
    rows = library_rows([photo], LibraryAnalysers(face=1, text=2, grouping=3, signals=4))
    assert ('signals', 'skipped', 'stage_off') in {(e.kind, e.state, e.reason) for e in rows.ledger}
    assert rows.signals == []
    assert rows.colours == {}


def test_signals_on_writes_no_signals_ledger_row() -> None:
    assert not [k for k in _row_kinds(LibraryAnswer(None, None, 'skipped')) if k[0] == 'signals']


def test_faces_and_text_off_both_say_stage_off() -> None:
    got = _row_kinds(LibraryAnswer(None, None, 'skipped'))
    assert ('face_detector', 'skipped', 'stage_off') in got
    assert ('text_reader', 'skipped', 'stage_off') in got
