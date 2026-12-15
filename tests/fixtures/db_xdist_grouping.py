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

One file per recipe first: a seeded module's first test builds its seed (minutes for the large worlds) and
every other file that declares the same recipe waits for that build on the recipe's lock, so when a
worker's next file is one of those the worker idles. After the sort, the first file of each recipe that no
earlier file declares goes to the front, heaviest first, and every other file keeps its place behind them:
the builds of every recipe start at once and the waiting files come last. A layered seed (``Seed.on``) counts
under its parent until the parent has an earlier file: its file builds the parent on the way, so a later file
of the parent has nothing to start. The order is a pure function of the collected modules and the durations
file, so every worker computes the same one.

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
from collections.abc import Iterator
from pathlib import Path
from typing import Any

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
SEED_ATTRIBUTES = ('PG_SEED', 'PG_MODULE_OWN_SEED')
"""The module attributes that declare a seed (``fixtures.seed_cache.Seed``): read by name, so this plugin\nneeds nothing of the cache but ``recipe_id`` and ``on``."""


SPLIT_DEFAULT = '.test_durations'
"""The file name of pytest-split's own default for ``--durations-path`` (``<cwd>/.test_durations``): the offline
tier's file, never this tier's."""


def _durations_path(config: pytest.Config) -> Path:
    """``.test_durations_db``, or the file ``--durations-path`` names.

    The option belongs to pytest-split and is copied to every xdist worker with the rest of
    ``config.option`` (the workers' own ``invocation_params`` do not carry it). Its default is the offline
    tier's file, so a path with that name counts as not given: ``make test-db`` passes the option,
    and ``--store-durations --durations-path`` of the wave run writes the file this reads."""
    given = getattr(config.option, 'durations_path', None)
    if not given or Path(given).name == SPLIT_DEFAULT:
        return config.rootpath / DURATIONS_FILE
    return config.rootpath / given


def _file_seconds(config: pytest.Config) -> dict[str, float]:
    """Seconds per test file from pytest-split's durations file; empty when there is none."""
    path = _durations_path(config)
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


def _declared_seeds(item: pytest.Item) -> list[Any]:
    module = getattr(item, 'module', None)
    return [seed for name in SEED_ATTRIBUTES if (seed := getattr(module, name, None)) is not None]


def _chain(seed: Any) -> Iterator[Any]:
    """The seed's ancestors, root first, then the seed."""
    if getattr(seed, 'on', None) is not None:
        yield from _chain(seed.on)
    yield seed


def first_file_per_recipe(files: list[str], declared: dict[str, list[Any]]) -> list[str]:
    """``files`` (in their scheduled order) with the first file of each recipe moved to the front, in
    scheduled order; the rest keep their places. A file claims the recipes of its seeds and of the parents
    of those; it leads when one of its own seeds is not claimed yet."""
    claimed: set[str] = set()
    leading: list[str] = []
    for file in files:
        seeds = declared.get(file, [])
        if any(seed.recipe_id not in claimed for seed in seeds):
            leading.append(file)
        claimed.update(layer.recipe_id for seed in seeds for layer in _chain(seed))
    lead = set(leading)
    return [*leading, *(file for file in files if file not in lead)]


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not selects_db(config.option.markexpr):
        return
    timed = _file_seconds(config)
    if timed:
        median = statistics.median(timed.values())
        items.sort(key=lambda item: -timed.get(item.nodeid.split('::', 1)[0], median))
    files = list(dict.fromkeys(item.nodeid.split('::', 1)[0] for item in items))
    declared: dict[str, list[Any]] = {}
    for item in items:
        declared.setdefault(item.nodeid.split('::', 1)[0], _declared_seeds(item))
    place = {file: n for n, file in enumerate(first_file_per_recipe(files, declared))}
    items.sort(key=lambda item: place[item.nodeid.split('::', 1)[0]])
