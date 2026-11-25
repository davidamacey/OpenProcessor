"""The mask of a database error's data lines reaches across newlines.

A person can type a reading with a line break in it, and PostgreSQL prints it as it is in
``DETAIL:`` (``Failing row contains (...)``); libpq adds ``CONTEXT:`` lines that quote the data of a
JSON input error. A mask that stops at the end of the first line leaves the rest. The mask runs to the
next field of the error (``HINT:``, ``[SQL:``, ``(Background on this error``) or the heading of a chained
traceback, so the text around it stays readable. Synthetic marker only.
"""

from __future__ import annotations

import pytest

from src.utils.log_redaction import REDACTED, scrub_leaking_lines


MARK = 'ZZ99QQ8LEAK'


def test_a_detail_with_a_reading_that_spans_lines_is_masked_to_the_next_field() -> None:
    text = f'boom\nDETAIL:  Failing row contains (1, AB\n{MARK}\nCD).\nHINT:  keep this\n[SQL: INSERT x]'
    out = scrub_leaking_lines(text)
    assert MARK not in out
    assert out.startswith(f'boom\nDETAIL:{REDACTED}\nHINT:  keep this')
    assert out.endswith('[SQL: INSERT x]')


@pytest.mark.parametrize('field', ['CONTEXT', 'DETAIL'])
def test_a_context_and_a_detail_line_are_masked_alike(field: str) -> None:
    text = f'invalid input\n{field}:  JSON data, line 1: {{"text": "{MARK}\n"}}\nSTATEMENT:  insert'
    out = scrub_leaking_lines(text)
    assert MARK not in out
    assert f'{field}:{REDACTED}' in out
    assert out.endswith('STATEMENT:  insert')


def test_a_chained_traceback_after_a_detail_stays_readable() -> None:
    text = (
        f'DETAIL:  Key (text)=({MARK}) already exists.\n\n'
        'The above exception was the direct cause of the following exception:\n\n'
        'Traceback (most recent call last):\n  File "x.py", line 1, in f'
    )
    out = scrub_leaking_lines(text)
    assert MARK not in out
    assert 'The above exception was the direct cause' in out
    assert 'File "x.py", line 1, in f' in out


def test_the_parameters_line_is_masked_as_before() -> None:
    out = scrub_leaking_lines(
        f'[SQL: INSERT]\n[parameters: {{"text": "{MARK}"}}]\n(Background on this error)'
    )
    assert MARK not in out
    assert out.endswith('(Background on this error)')
