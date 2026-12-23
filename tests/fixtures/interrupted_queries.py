"""A test the timeout stops in the middle of a query leaves its connection usable.

pytest-timeout's ``signal`` method raises ``pytest.fail.Exception`` where the test stands. psycopg cancels the query
of a wait that Ctrl-C ends (``psycopg.Connection.wait``), but takes this exception for no interruption: the
connection stayed active, and every later test on the same module connection failed with "another command is already
in progress" (17 tests in the round of 23 Dec). The timeout is named an interruption here, so psycopg's own path
cancels the query, reads its end, and raises the timeout as before.
"""

from __future__ import annotations

import psycopg.connection
import pytest


def pytest_configure() -> None:
    names = vars(psycopg.connection)
    known: tuple[type[BaseException], ...] = names['_INTERRUPTED']
    if pytest.fail.Exception not in known:
        names['_INTERRUPTED'] = (*known, pytest.fail.Exception)
