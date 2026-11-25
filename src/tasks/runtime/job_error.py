"""The ``error_message`` a failed job keeps.

A database error's text can hold the row or the parameters of the statement that failed
(PostgreSQL's ``DETAIL: Failing row contains (...)`` and ``Key (col)=(value)``, SQLAlchemy's
``[parameters: ...]``), and a job that wrote a reading of text on an object fails with exactly that.
So a database error is stored as its type and SQLSTATE only; any other error keeps its message, minus
the lines that carry a statement's parameters or a DETAIL (:func:`src.utils.log_redaction.scrub_leaking_lines`).
"""

from __future__ import annotations

import psycopg
from sqlalchemy.exc import StatementError

from src.utils.log_redaction import scrub_leaking_lines


def _typed(error: BaseException | None) -> str:
    """``Type (SQLSTATE xxxxx)``: the class name and the five-character code, both free of data."""
    if error is None:
        return 'no driver error (SQLSTATE unknown)'
    return f'{type(error).__name__} (SQLSTATE {getattr(error, "sqlstate", None) or "unknown"})'


def failure_message(error: BaseException | None) -> str:
    """The message of a job that failed with ``error``: the type and SQLSTATE for a database error
    (``StatementError: UniqueViolation (SQLSTATE 23505)``), ``Type: message`` for any other, with
    database detail lines masked."""
    if error is None:
        return 'the handler failed with no error'
    if isinstance(error, StatementError):
        return f'{type(error).__name__}: {_typed(error.orig)}'
    if isinstance(error, psycopg.Error):
        return _typed(error)
    return scrub_leaking_lines(f'{type(error).__name__}: {error}')
