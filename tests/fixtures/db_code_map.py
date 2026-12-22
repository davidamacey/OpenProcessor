"""Which functions of the product each db test file runs, recorded while the db tier runs.

``scripts/test/affected_db_tests.py`` reads the map to answer "which db tests can this change affect?". The
import graph alone cannot: a service imports the settings module, which most test files reach, so a change to one
function named nearly the whole tier.

With ``OP_TEST_DB_CODE_MAP=<file>`` set (``make test-db`` sets it to the main checkout's cache folder) every
process registers for the function-start event of ``sys.monitoring``
(https://docs.python.org/3/library/sys.monitoring.html) and returns ``DISABLE`` from the callback, so a function
costs one call per test file and nothing after it; ``restart_events`` arms them again when the next file starts.
coverage.py's per-test contexts give the same answer but record every line; they need its slower tracer
(https://coverage.readthedocs.io/en/latest/contexts.html#dynamic-contexts), and the tier is the slowest there is.

A file's entry is replaced when all its tests passed and added to when one failed, because a failed test stops
early. A process a test starts records nothing; the reader adds the tests that name a changed file for that.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest


if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import CodeType


MAP_ENV = 'OP_TEST_DB_CODE_MAP'
TREES = ('src/', 'scripts/')
MIGRATIONS = 'src/db/migrations/'
"""Run once per process, for the template every db test copies."""
_WORKER_KEY = 'db_code_map'
_LOCALS = '.<locals>'


class Recorder:
    """The functions run since the last :meth:`start_file`, by test file."""

    def __init__(self, root: Path) -> None:
        self._root = f'{root}{os.sep}'
        self._current: set[str] = set()
        self.ran: dict[str, set[str]] = {}
        self.failed: set[str] = set()
        self._tool: int | None = None

    def start(self) -> None:
        monitoring = sys.monitoring
        self._tool = next(n for n in range(6) if monitoring.get_tool(n) is None)
        monitoring.use_tool_id(self._tool, 'db_code_map')
        monitoring.register_callback(self._tool, monitoring.events.PY_START, self._on_start)
        monitoring.set_events(self._tool, monitoring.events.PY_START)

    def stop(self) -> None:
        if self._tool is not None:
            sys.monitoring.set_events(self._tool, 0)
            sys.monitoring.free_tool_id(self._tool)
            self._tool = None

    def start_file(self, file: str) -> None:
        self._current = self.ran.setdefault(file, set())
        sys.monitoring.restart_events()

    def _on_start(self, code: CodeType, _offset: int) -> object:
        name = code.co_filename
        # a module and a class body run once per process, at the import, whichever test file came first
        if name.startswith(self._root) and code.co_flags & inspect.CO_OPTIMIZED:
            rel = name[len(self._root) :]
            if rel.startswith(TREES) and not rel.startswith(MIGRATIONS):
                self._current.add(f'{rel}::{code.co_qualname.partition(_LOCALS)[0]}')
        return sys.monitoring.DISABLE


def merge_into(path: Path, ran: dict[str, list[str]], failed: set[str]) -> None:
    """Put the run's entries into the map file: ``{"functions": [...], "tests": {file: [index, ...]}}``."""
    known: dict[str, set[str]] = {}
    if path.is_file():
        stored = json.loads(path.read_text(encoding='utf-8'))
        names = stored['functions']
        known = {file: {names[i] for i in used} for file, used in stored['tests'].items()}
    for file, used in ran.items():
        known[file] = set(used) | (known.get(file, set()) if file in failed else set())
    functions = sorted(set().union(*known.values()))
    index = {name: n for n, name in enumerate(functions)}
    tests = {file: sorted(index[name] for name in used) for file, used in sorted(known.items())}
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f'{path.name}.{os.getpid()}')
    part.write_text(json.dumps({'functions': functions, 'tests': tests}), encoding='utf-8')
    part.replace(path)


class CodeMapPlugin:
    """Registered only when the variable is set. Under xdist the workers record and the controller writes."""

    def __init__(self, config: pytest.Config, path: Path) -> None:
        self._path = path
        self._worker_output: dict[str, Any] | None = getattr(config, 'workeroutput', None)
        self._recorder = Recorder(config.rootpath)
        self._file = ''
        self._ran: dict[str, list[str]] = {}
        self._failed: set[str] = set()
        self._records = self._worker_output is not None or not getattr(
            config.option, 'numprocesses', None
        )
        if self._records:
            self._recorder.start()

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Iterator[None]:
        file = item.nodeid.partition('::')[0]
        if file != self._file:
            self._file = file
            self._recorder.start_file(file)
        return (yield)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.failed:
            self._failed.add(report.nodeid.partition('::')[0])

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node: Any) -> None:
        sent = (getattr(node, 'workeroutput', None) or {}).get(_WORKER_KEY)
        if sent:
            for file, used in json.loads(sent).items():
                self._ran[file] = sorted({*self._ran.get(file, ()), *used})

    def pytest_sessionfinish(self, exitstatus: int) -> None:
        if self._records:
            self._recorder.stop()
            self._ran = {file: sorted(used) for file, used in self._recorder.ran.items()}
        if self._worker_output is not None:
            self._worker_output[_WORKER_KEY] = json.dumps(self._ran)
        elif self._ran and exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
            # an interrupted run knows only a part of the file it was in
            merge_into(self._path, self._ran, self._failed)


def pytest_configure(config: pytest.Config) -> None:
    if path := os.environ.get(MAP_ENV):
        config.pluginmanager.register(CodeMapPlugin(config, Path(path)), 'db_code_map')
