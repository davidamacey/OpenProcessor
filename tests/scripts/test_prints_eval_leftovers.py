"""What the print kit's rows leave behind, and refuse to run over: the person rule of the eligibility row, the
cases whose file is older than their document, and the rules of an earlier run (lane c12-kit12)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import (
    _print_eval_rows_book as rows_book,
    _print_eval_rows_calendar as rows_calendar,
    _print_eval_rows_eligibility as rows_eligibility,
    _print_eval_rows_files as rows_files,
    _print_eval_rows_layout as rows_layout,
)
from scripts.bench._eval_api import EXIT_PRECONDITION
from tests.scripts.prints_eval_fakes import _by, _calendar_kit, _kit, _made, needs_font


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from scripts.bench._print_eval_kit import Kit
    from tests.scripts.prints_eval_fakes import FakePrints


# ------------------------------------------------------------------ the eligibility row cleans up after itself


@needs_font
def test_the_eligibility_row_leaves_neither_its_rule_nor_its_case(tmp_path: Path) -> None:
    k, api = _kit(tmp_path)
    rows_eligibility.row_eligibility(k)
    assert api.rules == {}
    assert [c.row for c in k.cases.all()] == []


@needs_font
def test_the_eligibility_row_removes_its_rule_when_a_step_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    k, api = _kit(tmp_path)
    post = api.post

    def failing(path: str, body: dict[str, Any]) -> Any:
        if path.endswith('/relayout'):
            raise RuntimeError('the relayout route is down')
        return post(path, body)

    monkeypatch.setattr(api, 'post', failing)
    with pytest.raises(RuntimeError):
        rows_eligibility.row_eligibility(k)
    assert api.rules == {}
    assert [c.row for c in k.cases.all()] == []


# ------------------------------------------------------------------ rows refuse to run over a person's rule


def person_rule(
    api: FakePrints, person_id: str, *, level: str = 'block', enabled: bool = True
) -> str:
    rule_id = f'old{len(api.rules)}'
    api.rules[rule_id] = {
        'rule_id': rule_id, 'subject_kind': 'person', 'subject': {'person_id': person_id},
        'level': level, 'enabled': enabled,
    }  # fmt: skip
    return rule_id


@pytest.mark.parametrize(
    'row',
    [
        rows_book.row_book,
        rows_book.row_book_sources,
        rows_layout.row_profiles,
        rows_files.row_prints,
        rows_files.row_sheets,
    ],
)
def test_a_row_that_counts_photos_refuses_over_a_left_out_person(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], row: Callable[[Kit], Any]
) -> None:
    k, api = _kit(tmp_path)
    rule_id = person_rule(api, 'p3')
    with pytest.raises(SystemExit) as stop:
        row(k)
    assert stop.value.code == EXIT_PRECONDITION
    err = capsys.readouterr().err
    assert rule_id in err
    assert f'DELETE /library/exclusions/{rule_id}' in err
    assert api.documents == {}


@needs_font
def test_the_calendar_refuses_over_a_rule_on_a_planted_person_and_names_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, api = _calendar_kit(tmp_path)
    rule_id = person_rule(api, 'p0', level='hide')
    with pytest.raises(SystemExit) as stop:
        rows_calendar.row_calendar(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert rule_id in capsys.readouterr().err
    assert api.people['p0']['name'] is None
    assert api.documents == {}


@needs_font
@pytest.mark.parametrize(
    ('person', 'level', 'enabled'),
    [('p5', 'block', True), ('p0', 'show_less', True), ('p0', 'block', False)],
)
def test_a_rule_that_leaves_no_planted_person_out_does_not_stop_the_calendar(
    tmp_path: Path, person: str, level: str, enabled: bool
) -> None:
    k, api = _calendar_kit(tmp_path)
    person_rule(api, person, level=level, enabled=enabled)
    assert _by(rows_calendar.row_calendar(k))['calendar_grid']['k'] == 0


# ------------------------------------------------------------------ the contact sheet says what it counted


@needs_font
def test_the_contact_sheet_line_names_the_photos_it_counted_beside_the_pdf_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, api = _kit(tmp_path, sheet_missing=True)
    row = next(r for r in rows_files.row_sheets(k) if r['bar'] == 'sheets_contact')
    [document] = [d for d in api.documents.values() if d['kind'] == 'contact_sheet']
    _album, order = k.album()
    shown = {s['image_id'] for p in document['pages'] for s in p['slots'] if s.get('image_id')}
    [missing] = set(order) - shown
    out = capsys.readouterr().out
    assert row['k'] == 1
    assert 'sheets contact: 0 findings' in out
    assert f'sheets contact: 1 contact problems (missing {missing})' in out


@needs_font
def test_a_clean_contact_sheet_reports_no_contact_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, _api = _kit(tmp_path)
    rows_files.row_sheets(k)
    assert 'sheets contact: 0 contact problems' in capsys.readouterr().out


# ------------------------------------------------------------------ a case whose file is older than its document


def relaid(api: FakePrints, print_id: str) -> None:
    """The document is relaid after its file was exported (a new revision; the file is the old one)."""
    api.post(f'/library/prints/{print_id}/relayout', {'keep_edited': False})


@needs_font
def test_resolution_skips_a_case_older_than_its_document_and_names_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, api = _made(tmp_path)
    relaid(api, 'doc0')
    rows = _by(rows_layout.row_resolution(k))
    assert (rows['resolution_mismatch']['k'], rows['resolution_mismatch']['n']) == (0, 12)
    assert 'stale case skipped: book_sources/album (doc0)' in capsys.readouterr().out


@needs_font
def test_faces_skips_a_case_older_than_its_document_and_names_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    k, api = _made(tmp_path, faces=True)
    relaid(api, 'doc1')
    [row] = rows_layout.row_faces(k)
    assert row['n'] == 12
    assert 'stale case skipped: book_sources/range (doc1)' in capsys.readouterr().out


@needs_font
@pytest.mark.parametrize('row', [rows_layout.row_faces, rows_layout.row_resolution])
def test_a_row_with_only_stale_cases_stops_instead_of_scoring_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], row: Callable[[Kit], Any]
) -> None:
    k, api = _made(tmp_path)
    for print_id in list(api.documents):
        relaid(api, print_id)
    with pytest.raises(SystemExit) as stop:
        row(k)
    assert stop.value.code == EXIT_PRECONDITION
    assert 'every recorded output is older than its document' in capsys.readouterr().err
