"""A document or an output with more warnings than the wire holds is served as a count and the first ones.

A book of low-resolution photos warns on nearly every slot, so the list of a long book passes any bound.
The read used to answer 500 (``List should have at most 1000 items``): a read never fails on a cap.
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import Any

from src.schemas.curation.library_prints import MAX_WARNINGS, PrintDocument
from src.services.library.prints import export_report, render_document, served


WARNINGS = 1_638
"""What the range book of the gate served."""


def _layout_warning(n: int) -> dict[str, Any]:
    return {
        'code': 'print_photo_shown_whole',
        'sentence': 'A photo is shown whole.',
        'page_id': f'page-{n:04d}',
        'slot_id': f'page-{n:04d}-s0',
    }


def _row(warnings: int) -> Any:
    now = dt.datetime(2026, 12, 3, tzinfo=dt.UTC)
    return SimpleNamespace(
        print_key=1,
        print_id='01934f2e-7b1c-7a3d-8e52-4c0d9a6b1f10',
        kind='book',
        title='A year',
        source_body={'range': {'start': '2026-01-01', 'end': '2026-12-31'}},
        profile_id='office',
        page_size_id='a4_portrait',
        options={'kind': 'book', 'captions': True},
        layout={'pages': [], 'warnings': [_layout_warning(n) for n in range(warnings)]},
        revision=1,
        state='draft',
        n_photos=0,
        created_at=now,
        updated_at=now,
    )


def _standing() -> served.Standing:
    return served.Standing(
        members=(), eligible=(), pictures={}, redactions={}, base='/curation/projects/p'
    )


def test_a_document_with_more_warnings_than_the_bound_serves_the_first_ones_and_the_count() -> None:
    document = served.served_document(_row(WARNINGS), _standing(), None)
    assert isinstance(document, PrintDocument)
    assert len(document.warnings) == MAX_WARNINGS
    assert document.warnings_total == WARNINGS
    assert document.warnings_note == 'Showing the first 1,000 of 1,638 notes.'
    assert document.warnings[0].page_id == 'page-0000'
    assert document.warnings[-1].page_id == f'page-{MAX_WARNINGS - 1:04d}'


def test_a_document_inside_the_bound_serves_all_and_the_same_count() -> None:
    document = served.served_document(_row(3), _standing(), None)
    assert len(document.warnings) == document.warnings_total == 3
    assert document.warnings_note is None


def _report(slots: int) -> dict[str, Any]:
    return {
        'warnings': [
            {'code': 'print_resolution_low', 'page_id': 'p1', 'slot_id': f's{n}'}
            for n in range(slots)
        ]
    }


def test_an_output_reports_how_many_warnings_there_were_beyond_the_ones_it_keeps() -> None:
    needs = [
        render_document.SlotNeed(
            page=1,
            index=n + 1,
            slot_id=f's{n}',
            photo_key=n,
            box_mm=(0.0, 0.0, 200.0, 200.0),
            crop=(0.0, 0.0, 1.0, 1.0),
            fit='fill',
        )
        for n in range(WARNINGS)
    ]
    report = export_report.report_of(
        {'pages': [{'page_id': 'p1'}]}, needs, dict.fromkeys(range(WARNINGS), (100, 100)), None
    )
    assert len(report['warnings']) == MAX_WARNINGS
    assert report['warnings_total'] == WARNINGS


def test_an_output_serves_the_count_of_its_report_and_the_old_report_its_own_length() -> None:
    out, total = served.output_warnings({**_report(MAX_WARNINGS), 'warnings_total': WARNINGS})
    assert (len(out), total) == (MAX_WARNINGS, WARNINGS)
    out, total = served.output_warnings(_report(5))
    assert (len(out), total) == (5, 5)


def test_a_capped_output_says_so_and_a_whole_one_does_not() -> None:
    report = {**_report(MAX_WARNINGS), 'warnings_total': WARNINGS}
    note = served.warnings_note(len(served.output_warnings(report)[0]), WARNINGS)
    assert note == 'Showing the first 1,000 of 1,638 notes.'
    assert served.warnings_note(5, 5) is None
