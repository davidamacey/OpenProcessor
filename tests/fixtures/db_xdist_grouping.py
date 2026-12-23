"""Which xdist distribution mode a run gets: ``loadfile`` for ``db`` tests, else ``worksteal`` for a bare ``-n``.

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

One file per slow recipe first: a seeded module's first test builds its seed (minutes for the large worlds)
and every other file that declares the same recipe waits for that build on the recipe's lock, so when a
worker's next file is one of those the worker idles. After the sort, the first file of each recipe that no
earlier file declares goes to the front, in scheduled order, but only when the size log of an earlier run
(``OP_TEST_DB_SIZE_LOG``, ``build_s`` per module) says its seed took ``SLOW_BUILD_S`` or more to build; a
file with no such record keeps its place, so a light file never jumps ahead of a heavy one and a run with no
log keeps the heaviest-first order. Only a line that built its seed (``result`` ``miss``) says how long that
takes: a warm run in between, whose lines are hits of 0 s, changes nothing. A layered seed (``Seed.on``) counts
under its parent until the parent has an earlier file: its file builds the parent on the way, so a later file
of the parent has nothing to start. The other files of a slow recipe wait behind files that need none of these
builds, until those hold as many seconds as the other workers spend while the longest build runs: next in line,
they would idle every worker that took one. The order is a pure function of the collected modules, the durations
file and the size log, so every worker computes the same one.

``loadgroup`` with an ``xdist_group`` mark per file would leave plain tests on ``load``, but
pytest-xdist 3.8 writes the group into ``item._nodeid`` and pytest 9.2 reads ``nodeid`` from ``_id``:
the mark is silently ignored.

The mode changes to ``loadfile`` only when xdist chose its default (``load``) and the ``-m`` expression
selects a test that carries nothing but the ``db`` marker; ``--dist each``, ``loadscope`` and the rest stay
the caller's decision.

Every other run that gives ``-n`` and names no mode gets ``worksteal``. ``load`` hands each worker a
contiguous block of the collection and cannot take a block back; the installer tests run the real installer
for seconds each and sit in one block, so they landed on a few workers while the others were idle and the run
ended in a long serial tail. ``worksteal`` lets an idle worker take queued tests from the others (the same
page). ``make test`` and ``scripts/test/round.sh`` name the mode themselves; this covers every other run.
"""

from __future__ import annotations

import json
import os
import statistics
from collections.abc import Callable, Iterator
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
"""The module attributes that declare a seed (``fixtures.seed_cache.Seed``): read by name, so this plugin
needs nothing of the cache but ``recipe_id`` and ``on``."""


SIZE_LOG_ENV = 'OP_TEST_DB_SIZE_LOG'
"""The file the wave run's modules append one JSON line to (``fixtures.seed_cache.append_size_line``)."""
SLOW_BUILD_S = 60.0
"""A seed that took this long to build leads; a quicker one is not worth moving ahead of heavier files."""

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


def _build_seconds(config: pytest.Config) -> dict[str, float]:
    """``build_s`` of each module's latest build in the size log, by the module's name; empty without a log."""
    log = os.environ.get(SIZE_LOG_ENV)
    if not log or not Path(log).is_file():
        return {}
    latest: dict[str, float] = {}
    for line in Path(log).read_text(encoding='utf-8').splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if 'build_s' in entry and 'module' in entry and entry.get('result') != 'hit':
            latest[entry['module']] = float(entry['build_s'])
    return latest


def _file_build_seconds(file: str, by_module: dict[str, float]) -> float:
    dotted = file.removesuffix('.py').replace('/', '.')
    return by_module.get(dotted, by_module.get(dotted.rsplit('.', 1)[-1], 0.0))


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config: pytest.Config) -> None:
    # Runs before xdist's own `pytest_cmdline_main` turns a bare `-n` into `load`: the one moment "no mode
    # named" can still be told from `--dist load`. `numprocesses` is absent with `-p no:xdist`.
    if (
        getattr(config.option, 'numprocesses', None)
        and config.option.dist == 'no'
        and not selects_db(config.option.markexpr)
    ):
        config.option.dist = 'worksteal'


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


def first_file_per_recipe(
    files: list[str],
    declared: dict[str, list[Any]],
    build_s: dict[str, float],
    seconds: Callable[[str], float] = lambda _file: 0.0,
    workers: int = 1,
) -> list[str]:
    """``files`` (in their scheduled order) with the first file of each recipe moved to the front, in
    scheduled order, when its seed is slow (``build_s`` of the file is ``SLOW_BUILD_S`` or more); the rest
    keep their places, but for the files that need a recipe of a leading file: those stand behind files that do
    not, enough of them (``seconds``) to fill the longest build on every worker but the one that builds. A file
    claims the recipes of its seeds and of the parents of those; it leads when one of its own seeds is not
    claimed yet and it is slow."""
    claimed: set[str] = set()
    leading: list[str] = []
    for file in files:
        seeds = declared.get(file, [])
        if build_s.get(file, 0.0) >= SLOW_BUILD_S and any(
            seed.recipe_id not in claimed for seed in seeds
        ):
            leading.append(file)
        claimed.update(layer.recipe_id for seed in seeds for layer in _chain(seed))
    lead = set(leading)
    needs = {
        file: {layer.recipe_id for seed in declared.get(file, []) for layer in _chain(seed)}
        for file in files
    }
    slow = {recipe for file in leading for recipe in needs[file]}
    busy = (workers - 1) * max((build_s[file] for file in leading), default=0.0)
    ahead: list[str] = []
    for file in files:
        if busy <= 0:
            break
        if file not in lead and needs[file].isdisjoint(slow):
            ahead.append(file)
            busy -= seconds(file)
    placed = lead | set(ahead)
    return [*leading, *ahead, *(file for file in files if file not in placed)]


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not selects_db(config.option.markexpr):
        return
    timed = _file_seconds(config)
    median = statistics.median(timed.values()) if timed else 0.0

    def seconds(file: str) -> float:
        return timed.get(file, median)

    items.sort(key=lambda item: -seconds(item.nodeid.split('::', 1)[0]))
    files = list(dict.fromkeys(item.nodeid.split('::', 1)[0] for item in items))
    declared: dict[str, list[Any]] = {}
    for item in items:
        declared.setdefault(item.nodeid.split('::', 1)[0], _declared_seeds(item))
    by_module = _build_seconds(config)
    build_s = {file: _file_build_seconds(file, by_module) for file in files}
    workers = int(os.environ.get('PYTEST_XDIST_WORKER_COUNT', '1'))
    order = first_file_per_recipe(files, declared, build_s, seconds, workers)
    place = {file: n for n, file in enumerate(order)}
    items.sort(key=lambda item: place[item.nodeid.split('::', 1)[0]])
