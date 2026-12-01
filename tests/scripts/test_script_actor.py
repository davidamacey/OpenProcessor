"""Every script that opens a scoped transaction binds the system actor first (chapter 13 review B10).

A script runs as ``__main__``, so no module allow list can name it; it binds a process-level system actor
through ``bind_script_actor(reason)`` (``src/services/projects/script_binding.py``), directly or through
``bind_script_project`` / ``abind_script_project``. Without it the database refuses its first transaction
(``actor_not_set``): closed, but every seeding, research and worker script would break. This walk finds each
file under ``scripts/`` that names a transaction helper and fails when it does not reach a binding. A module
without a ``__main__`` guard is a library of its package: the package's ``__main__.py`` must bind.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'scripts'

_OPENS = re.compile(
    r'\b(?:project_tx|sync_project_tx|deployment_tx|sync_deployment_tx|project_sessions|'
    r'async_session_factory)\b'
)
_BINDS = re.compile(r'\b(?:bind_script_actor|bind_script_project|abind_script_project)\s*\(')
_MAIN_GUARD = re.compile(r"""^if __name__ == ['"]__main__['"]:""", re.MULTILINE)


def _binds(path: Path) -> bool:
    return bool(_BINDS.search(path.read_text(encoding='utf-8')))


def _bound_importers(path: Path, root: Path, sources: dict[Path, str]) -> bool:
    """A library module is reached through an entry point: one that imports it, or its package's
    ``__main__.py``, binds."""
    module = '.'.join(path.relative_to(root.parent).with_suffix('').parts)
    package_main = path.parent / '__main__.py'
    if package_main.is_file() and _binds(package_main):
        return True
    return any(
        module in text and _BINDS.search(text) for other, text in sources.items() if other != path
    )


def unbound_scripts(root: Path) -> list[str]:
    sources = {path: path.read_text(encoding='utf-8') for path in sorted(root.rglob('*.py'))}
    missing = []
    for path, source in sources.items():
        if not _OPENS.search(source) or _BINDS.search(source):
            continue
        is_library = not _MAIN_GUARD.search(source) and path.name != '__main__.py'
        if is_library and _bound_importers(path, root, sources):
            continue
        missing.append(str(path.relative_to(root.parent)))
    return missing


def test_the_walk_sees_the_scripts_that_open_transactions() -> None:
    opening = [p for p in SCRIPTS.rglob('*.py') if _OPENS.search(p.read_text(encoding='utf-8'))]
    assert len(opening) >= 23  # the 23 files of review B10: the check is not vacuous


def test_every_script_that_opens_a_transaction_binds_the_system_actor() -> None:
    assert unbound_scripts(SCRIPTS) == []


@pytest.mark.parametrize(
    ('files', 'expected'),
    [
        ({'tool.py': 'project_tx(s, p)\nif __name__ == "__main__":\n    main()\n'}, ['tool.py']),
        (
            {
                'tool.py': 'bind_script_actor("seed")\nproject_tx(s, p)\nif __name__ == "__main__":\n'
            },
            [],
        ),
        ({'tool.py': 'bind_script_project(slug)\ndeployment_tx(s, "r")\n'}, []),
        (
            {
                'pkg/lib.py': 'deployment_tx(s, "r")\n',
                'pkg/__main__.py': 'abind_script_project(x)\n',
            },
            [],
        ),
        ({'pkg/lib.py': 'deployment_tx(s, "r")\n', 'pkg/__main__.py': 'main()\n'}, ['pkg/lib.py']),
        (
            {
                'lib.py': 'project_tx(s, p)\n',
                'tool.py': 'from scripts.lib import x\nbind_script_project(p)\n',
            },
            [],
        ),
        (
            {'lib.py': 'project_tx(s, p)\n', 'tool.py': 'from scripts.lib import x\nmain()\n'},
            ['lib.py'],
        ),
        ({'tool.py': 'print("no database")\n'}, []),
    ],
)
def test_the_walk_flags_only_a_script_with_no_binding(
    tmp_path: Path, files: dict[str, str], expected: list[str]
) -> None:
    root = tmp_path / 'scripts'
    for name, body in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(body, encoding='utf-8')
    assert unbound_scripts(root) == [f'scripts/{name}' for name in expected]


def test_a_script_binds_a_process_actor_that_threads_see(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextvars
    import threading

    from src.db import session as session_mod
    from src.db.session import Actor, current_actor
    from src.services.projects.script_binding import bind_script_actor

    monkeypatch.setattr(session_mod._PROCESS, 'actor', None)
    seen: list[Actor | None] = []
    bind_script_actor('seed the harness')
    thread = threading.Thread(target=lambda: seen.append(current_actor()))
    thread.start()
    thread.join(timeout=10)
    assert seen == [Actor('system', None, 'seed the harness')]
    assert contextvars.Context().run(current_actor) == Actor('system', None, 'seed the harness')


def test_a_bound_person_wins_over_the_process_actor(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.db import session as session_mod
    from src.db.session import bind_user_actor, current_actor
    from src.services.projects.script_binding import bind_script_actor

    monkeypatch.setattr(session_mod._PROCESS, 'actor', None)
    bind_script_actor('seed')
    with bind_user_actor(5):
        assert current_actor() == session_mod.Actor('user', 5)


def test_only_the_script_binding_may_set_the_process_actor() -> None:
    from src.db.session import ScopeNotAllowedError, bind_process_system_actor

    code = compile('bind_process_system_actor("x")', '/srv/app/src/services/rogue.py', 'exec')
    namespace = {
        '__name__': 'src.services.rogue',
        'bind_process_system_actor': bind_process_system_actor,
    }
    with pytest.raises(ScopeNotAllowedError, match='may not use bind_process_system_actor'):
        exec(code, namespace)  # the allow list reads the caller frame's module name


def test_the_script_binding_binds_the_actor_before_it_reads_the_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextvars

    from src.db import session as session_mod
    from src.db.session import current_actor
    from src.services.projects import script_binding

    monkeypatch.setattr(session_mod._PROCESS, 'actor', None)
    seen = []

    async def resolve(slug: str) -> object:
        seen.append(current_actor())
        raise SystemExit(f"no project named '{slug}'")

    monkeypatch.setattr(script_binding, 'resolve_project', resolve)
    with pytest.raises(SystemExit):  # in an empty context, as a script starts: no actor of a test
        contextvars.Context().run(script_binding.bind_script_project, 'default')
    assert [a.kind if a else None for a in seen] == ['system']
