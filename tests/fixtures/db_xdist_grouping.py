"""A run that selects ``db`` tests under xdist distributes them by file.

A ``db`` module's fixtures build its data once per worker that runs one of its tests, and the plan
tests seed up to 5,000,000 rows per module. With xdist's default ``--dist load`` a module's tests
are spread over all workers and each of them builds the seed again (a ten-worker run built the
500,000-photo video seed on up to ten workers). ``--dist loadfile`` sends every test of a file to one
worker (https://pytest-xdist.readthedocs.io/en/stable/distribution.html), so a seed is built once.

``loadgroup`` with an ``xdist_group`` mark per file would leave plain tests on ``load``, but
pytest-xdist 3.8 writes the group into ``item._nodeid`` and pytest 9.2 reads ``nodeid`` from ``_id``:
the mark is silently ignored.

The mode changes only when xdist chose its default (``load``) and the ``-m`` expression selects a
test that carries nothing but the ``db`` marker; a run without ``db`` tests, ``--dist each``,
``loadscope`` and the rest stay the caller's decision.
"""

from __future__ import annotations

import pytest
from _pytest.mark.expression import Expression


def selects_db(markexpr: str) -> bool:
    """Whether the ``-m`` expression is true for a test whose only marker is ``db``."""
    if not markexpr:
        return False

    def only_db(name: str, /, **_kwargs: object) -> bool:
        return name == 'db'

    return Expression.compile(markexpr).evaluate(only_db)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    if getattr(config.option, 'dist', None) == 'load' and selects_db(config.option.markexpr):
        config.option.dist = 'loadfile'
