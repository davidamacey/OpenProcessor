"""The dynamic capture: a pytest plugin that records every statement a test run sends, with who sent it.

Plan 18, section 4.2. Use: ``pytest -p scripts.bench.sqlaudit.capture_plugin --sqlaudit-out PATH``.

Listeners sit on the ``Engine`` class (https://docs.sqlalchemy.org/en/20/core/events.html#sqlalchemy.events.ConnectionEvents,
as ``tests/fixtures/postgres.py`` does, so they also reach the sync engine under every ``AsyncEngine``):
``before_execute`` fires once per logical statement and ``before_cursor_execute`` once per driver call, so an
``insertmanyvalues`` batch is one logical statement and several cursor executions.

**Who sent it is read from ContextVars, never from stack frames.** An ``AsyncSession.execute`` runs on the sync
engine inside ``greenlet_spawn``, whose greenlet takes the awaiting coroutine's context
(https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html; Python ``contextvars``), so a variable set before
the ``await`` is visible in the handler:

* a request: ``request_id_ctx`` (set by ``CorrelationIdMiddleware``) with ``current_scope`` (set by
  ``http_duration_middleware``); the route template is read from the scope at the end of the run, after the router
  matched, and given to every statement of that request id, the preamble before routing included;
* a task: Celery's ``task_prerun`` and ``task_postrun`` signals
  (https://docs.celeryq.dev/en/stable/userguide/signals.html) set ``current_task`` to ``task:<name>``;
* a worker entry point (the stream workers bind a request id with structlog, no scope): ``worker:<module>`` of
  ``__main__``;
* anything else is ``background``.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pytest
import structlog
from celery.signals import task_postrun, task_prerun
from sqlalchemy import event
from sqlalchemy.engine import Engine

from scripts.bench.sqlaudit import normalise as nm
from src.core.logging import request_id_ctx
from src.core.request_path import UNMATCHED, current_scope


if TYPE_CHECKING:
    from collections.abc import Mapping, MutableMapping


SCHEMA: Final = 1
_NEW_STATEMENT: Final = 'sqlaudit.new_statement'
_UID_PRE: Final = 'sqlaudit.prerun'
_UID_POST: Final = 'sqlaudit.postrun'

current_task: ContextVar[str | None] = ContextVar('sqlaudit_current_task', default=None)
"""``task:<name>`` while a Celery task body runs."""


def current_node_id() -> str | None:
    """The pytest node id of the running test (``PYTEST_CURRENT_TEST`` without its phase)."""
    raw = os.environ.get('PYTEST_CURRENT_TEST')
    return raw.rsplit(' (', 1)[0] if raw else None


def _worker_label() -> str | None:
    if structlog.contextvars.get_contextvars().get('request_id') is None:
        return None
    main = sys.modules.get('__main__')
    spec = getattr(main, '__spec__', None)
    name = (
        spec.name
        if spec is not None
        else Path(getattr(main, '__file__', 'worker') or 'worker').stem
    )
    return f'worker:{name}'


def attribution() -> tuple[str, str | None, MutableMapping[str, Any] | None]:
    """``(entry, request id, scope)`` for the statement being sent now (see the module docstring)."""
    task = current_task.get()
    if task:
        return task, None, None
    rid, scope = request_id_ctx.get(), current_scope.get()
    if rid and scope is not None:
        return f'request:{rid}', rid, scope
    return _worker_label() or 'background', None, None


def route_of(scope: Mapping[str, Any]) -> str:
    """``METHOD template`` of a served request, from the scope after routing."""
    from fastapi import Request

    from src.core.request_path import matched_template

    template = matched_template(Request(dict(scope))) or UNMATCHED
    return f'{scope.get("method", "?")} {template}'


class Recorder:
    """Counts of statements per entry, keyed on the normalised text."""

    def __init__(self) -> None:
        self.texts: dict[str, str] = {}
        self.calls: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.cursor_executions: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.nodes: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
        self.scopes: dict[str, MutableMapping[str, Any]] = {}

    # -- listeners
    def before_execute(self, conn: Any, *_: Any, **__: Any) -> None:
        conn.info[_NEW_STATEMENT] = True

    def before_cursor_execute(self, conn: Any, _cursor: Any, statement: str, *_: Any) -> None:
        entry, rid, scope = attribution()
        if rid is not None and scope is not None:
            self.scopes.setdefault(rid, scope)
        key = nm.key(statement)
        self.texts.setdefault(key, nm.normalise(statement))
        slot = (entry, key)
        self.cursor_executions[slot] += 1
        if conn.info.pop(_NEW_STATEMENT, False):
            self.calls[slot] += 1
        node = current_node_id()
        if node:
            self.nodes[slot].add(node)

    def task_prerun(self, sender: Any = None, task: Any = None, **_: Any) -> None:
        current_task.set(f'task:{getattr(task or sender, "name", "?")}')

    def task_postrun(self, **_: Any) -> None:
        current_task.set(None)

    # -- the result
    def document(self) -> dict[str, Any]:
        entry_names: dict[str, str] = {}
        per_request: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
        calls: defaultdict[tuple[str, str], int] = defaultdict(int)
        cursor: defaultdict[tuple[str, str], int] = defaultdict(int)
        nodes: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
        for (entry, key), n in self.calls.items():
            name = self._entry_name(entry, entry_names)
            calls[(name, key)] += n
            cursor[(name, key)] += self.cursor_executions[(entry, key)]
            nodes[(name, key)] |= self.nodes[(entry, key)]
            if entry.startswith('request:'):
                per_request[(name, key)].append(n)
        rows = []
        for (name, key), n in sorted(calls.items()):
            counts = per_request.get((name, key))
            rows.append(
                {
                    'key': key,
                    'text': self.texts[key],
                    'entry': name,
                    'calls': n,
                    'cursor_executions': cursor[(name, key)],
                    'calls_per_request': (sum(counts) / len(counts)) if counts else None,
                    'requests': len(counts) if counts else 0,
                    'tests': sorted(nodes[(name, key)]),
                }
            )
        return {'schema': SCHEMA, 'statements': rows}

    def _entry_name(self, entry: str, cache: dict[str, str]) -> str:
        if not entry.startswith('request:'):
            return entry
        if entry not in cache:
            scope = self.scopes.get(entry.removeprefix('request:'))
            cache[entry] = route_of(scope) if scope is not None else 'background'
        return cache[entry]


_RECORDER: Final = pytest.StashKey[Recorder]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--sqlaudit-out', default=None, help='write the captured statement document here (JSON)'
    )


def pytest_configure(config: pytest.Config) -> None:
    if not config.getoption('--sqlaudit-out'):
        return
    recorder = config.stash[_RECORDER] = Recorder()
    event.listen(Engine, 'before_execute', recorder.before_execute)
    event.listen(Engine, 'before_cursor_execute', recorder.before_cursor_execute)
    task_prerun.connect(recorder.task_prerun, dispatch_uid=_UID_PRE, weak=False)
    task_postrun.connect(recorder.task_postrun, dispatch_uid=_UID_POST, weak=False)


def pytest_unconfigure(config: pytest.Config) -> None:
    recorder = config.stash.get(_RECORDER, None)
    if recorder is None:
        return
    event.remove(Engine, 'before_execute', recorder.before_execute)
    event.remove(Engine, 'before_cursor_execute', recorder.before_cursor_execute)
    task_prerun.disconnect(dispatch_uid=_UID_PRE)
    task_postrun.disconnect(dispatch_uid=_UID_POST)
    del config.stash[_RECORDER]


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Write the capture; an unwritable output fails the run (a silent empty capture would read as clean)."""
    recorder = session.config.stash.get(_RECORDER, None)
    if recorder is None:
        return
    out = Path(session.config.getoption('--sqlaudit-out'))
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(recorder.document(), indent=1, sort_keys=True), encoding='utf-8')
    except OSError as exc:
        raise pytest.UsageError(f'--sqlaudit-out {out} cannot be written: {exc}') from exc
