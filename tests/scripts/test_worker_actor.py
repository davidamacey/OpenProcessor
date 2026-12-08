"""A curation worker started without ``--project`` still acts as the system.

Compose starts both workers with no ``--project``: they serve every active project. The first thing such a
worker does is read the project registry, a database read that the chapter 13 binding refuses without an
actor (``actor_not_set``), so the worker crashed and restarted for ever on the first live install. Binding the
system actor only when ``--project`` is given left exactly the compose case unbound. Each ``main`` is run in an
empty context, as a process starts, and the actor it holds when it enters its event loop is read.
"""

from __future__ import annotations

import argparse
import contextvars
import importlib
from typing import TYPE_CHECKING

import pytest

from src.db import session as session_mod
from src.db.session import Actor, current_actor


if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

WORKERS = [
    pytest.param('scripts.curation.worker.__main__', 'op-detection-worker', id='detection'),
    pytest.param('scripts.curation.vlm_worker', 'op-vlm-worker', id='vlm'),
]


def _entered_with(module_name: str, monkeypatch: pytest.MonkeyPatch, project: str | None) -> Any:
    module = importlib.import_module(module_name)
    seen: list[Actor | None] = []
    monkeypatch.setattr(session_mod._PROCESS, 'actor', None)
    monkeypatch.setattr(
        module, 'parse_args', lambda _argv=None: argparse.Namespace(project=project)
    )
    monkeypatch.setattr(module, 'configure_logging_from_settings', lambda *a, **k: None)
    monkeypatch.setattr(module, 'run', lambda _args: None)
    monkeypatch.setattr(module, 'run_with_engine', lambda *_a, **_k: None)
    monkeypatch.setattr(module, 'start_worker_metrics_server', lambda *_a: None, raising=False)
    monkeypatch.setattr(module, 'bind_script_project', lambda _slug: None)

    def enter(_coro: object) -> int:
        seen.append(current_actor())
        return 0

    monkeypatch.setattr(module.asyncio, 'run', enter)
    main: Callable[[list[str] | None], int] = module.main
    assert contextvars.Context().run(main, []) == 0
    return seen


@pytest.mark.parametrize(('module_name', 'name'), WORKERS)
def test_a_worker_without_a_project_acts_as_the_system(
    module_name: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _entered_with(module_name, monkeypatch, project=None)
    assert [a.kind if a else None for a in seen] == ['system']
