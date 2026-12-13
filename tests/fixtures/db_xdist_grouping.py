"""A run that selects ``db`` tests under xdist distributes them by file.

A ``db`` module's fixtures build its data once per worker that runs one of its tests, and the plan
tests seed up to 5,000,000 rows per module. With xdist's default ``--dist load`` a module's tests
are spread over all workers and each of them builds the seed again (a ten-worker run built the
500,000-photo video seed on up to ten workers). ``--dist loadfile`` sends every test of a file to one
worker (https://pytest-xdist.readthedocs.io/en/stable/distribution.html), so a seed is built once.

Scheduling order: xdist 3.8 hands files out heaviest first by test count (``--loadscope-reorder``, the
default), which says little about a file whose time is its seed. Both processes that matter change
that: the controller turns the reorder off, so it keeps the order the workers collected, and every
process that collects sorts the files by the sums of ``.test_durations_db`` (pytest-split's format),
heaviest first, so a long file starts early and the rest fill in around it. xdist collects in the
workers and each one sorts by the same file, so the collections stay identical, which xdist demands.
A file with no timing counts as the median timed file; without the durations file the order is
unchanged. Order inside a file is kept.

``loadgroup`` with an ``xdist_group`` mark per file would leave plain tests on ``load``, but
pytest-xdist 3.8 writes the group into ``item._nodeid`` and pytest 9.2 reads ``nodeid`` from ``_id``:
the mark is silently ignored.

The mode changes only when xdist chose its default (``load``) and the ``-m`` expression selects a
test that carries nothing but the ``db`` marker; a run without ``db`` tests, ``--dist each``,
``loadscope`` and the rest stay the caller's decision.
"""

from __future__ import annotations

import json
import statistics

import pytest
from _pytest.mark.expression import Expression


def selects_db(markexpr: str) -> bool:
    """Whether the ``-m`` expression is true for a test whose only marker is ``db``."""
    if not markexpr:
        return False

    def only_db(name: str, /, **_kwargs: object) -> bool:
        return name == 'db'

    return Expression.compile(markexpr).evaluate(only_db)


DURATIONS_FILE = '.test_durations_db'


def _file_seconds(config: pytest.Config) -> dict[str, float]:
    """Seconds per test file from pytest-split's durations file; empty when there is none."""
    path = config.rootpath / DURATIONS_FILE
    if not path.is_file():
        return {}
    seconds: dict[str, float] = {}
    for test_id, took in json.loads(path.read_text()).items():
        file = test_id.split('::', 1)[0]
        seconds[file] = seconds.get(file, 0.0) + took
    return seconds


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    if not selects_db(config.option.markexpr):
        return
    dist = getattr(config.option, 'dist', None)
    if dist == 'load':
        config.option.dist = 'loadfile'
    if dist in ('load', 'loadfile'):
        config.option.loadscopereorder = False


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not selects_db(config.option.markexpr):
        return
    timed = _file_seconds(config)
    if not timed:
        return
    median = statistics.median(timed.values())
    items.sort(key=lambda item: -timed.get(item.nodeid.split('::', 1)[0], median))
