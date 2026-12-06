"""``rows_affected`` reads the rows a DML statement changed and refuses anything that is not its result.

Unit test: an in-memory SQLite engine (no database server) stands in for the CursorResult a repository
gets back from ``session.execute``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from src.db.rowcount import rows_affected


@pytest.fixture
def session() -> Any:
    engine = create_engine('sqlite://')
    with Session(engine) as db:
        db.execute(text('CREATE TABLE t (n INTEGER)'))
        db.execute(text('INSERT INTO t VALUES (1), (2), (3)'))
        yield db


def test_an_update_and_a_delete_report_the_rows_they_changed(session: Session) -> None:
    assert rows_affected(session.execute(text('UPDATE t SET n = n + 10 WHERE n < 3'))) == 2
    assert rows_affected(session.execute(text('DELETE FROM t'))) == 3
    assert rows_affected(session.execute(text('DELETE FROM t'))) == 0


def test_a_result_with_no_rowcount_is_refused_not_counted_as_zero() -> None:
    for stub in (SimpleNamespace(), SimpleNamespace(rowcount=None), object()):
        with pytest.raises(TypeError, match='rowcount needs'):
            rows_affected(cast('Any', stub))
