"""Collection policy of the ``db`` tier: a test that needs the database carries the marker.

A test under ``tests/db/`` or one that uses the ``pg`` fixture (directly or through
``pg_env`` / ``two_sessions``) without ``@pytest.mark.db`` would run in the default selection
and fail there, or worse, be skipped. Collection stops with a usage error naming it instead. So does a
marked test in a file whose text has no ``mark.db`` (a marker added by a hook or an imported name): a db run
finds its files by that text (``db_files``) and would leave the test out.
Hook reference: https://docs.pytest.org/en/stable/reference/reference.html#pytest.hookspec.pytest_collection_modifyitems
"""

from __future__ import annotations

from functools import cache
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest
from fixtures.db_files import has_db_mark


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path, PurePath

DB_FIXTURES = frozenset({'pg', 'pg_env', 'pg_server', 'two_sessions'})


@cache
def _in_db_dir(path: PurePath) -> bool:
    return any(a == 'tests' and b == 'db' for a, b in pairwise(path.parts))


def _needs_database(item: pytest.Item) -> bool:
    return _in_db_dir(item.path) or bool(DB_FIXTURES & set(getattr(item, 'fixturenames', ())))


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: Sequence[pytest.Item]) -> None:
    unmarked = [
        item.nodeid
        for item in items
        if _needs_database(item) and item.get_closest_marker('db') is None
    ]
    if unmarked:
        listing = '\n  '.join(unmarked)
        raise pytest.UsageError(
            f'these tests need the database but lack @pytest.mark.db '
            f'(add pytestmark = pytest.mark.db):\n  {listing}'
        )
    unnamed = {
        str(item.path)
        for item in items
        if item.get_closest_marker('db') is not None and not _names_the_mark(item.path)
    }
    if unnamed:
        raise pytest.UsageError(
            'these files hold db tests but never write `mark.db`, so a db run would not collect them '
            f'(tests/fixtures/db_files.py): {", ".join(sorted(unnamed))}'
        )


@cache
def _names_the_mark(path: Path) -> bool:
    return has_db_mark(path)
