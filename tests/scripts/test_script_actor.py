"""Every script that opens a scoped transaction binds the system actor first (chapter 13 review B10).

A script runs as ``__main__``, so no module allow list can name it; it binds a process-level system actor
through ``bind_script_actor(reason)`` (``src/services/projects/script_binding.py``), directly or through
``bind_script_project`` / ``abind_script_project``. Without it the database refuses its first transaction
(``actor_not_set``): closed, but every seeding, research and worker script would break. This walk finds each
file under ``scripts/`` that names a transaction helper and fails when it does not reach a binding. A module
without a ``__main__`` guard is a library of its package: the package's ``__main__.py`` must bind.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from _scan import EmptyScanError, parsed, sources as scan_sources, text as source_text


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'scripts'

_OPENS = re.compile(
    r'\b(?:project_tx|sync_project_tx|deployment_tx|sync_deployment_tx|project_sessions|'
    r'async_session_factory)\b'
)
_BINDS = re.compile(r'\b(?:bind_script_actor|bind_script_project|abind_script_project)\s*\(')
_MAIN_GUARD = re.compile(r"""^if __name__ == ['"]__main__['"]:""", re.MULTILINE)


def _binds(path: Path) -> bool:
    return bool(_BINDS.search(source_text(path)))


def _bound_importers(path: Path, root: Path, sources: dict[Path, str]) -> bool:
    """A library module is reached through an entry point: one that imports it, or its package's
    ``__main__.py``, binds."""
    module = '.'.join(path.relative_to(root.parent).with_suffix('').parts)
    package_main = path.parent / '__main__.py'
    if package_main.is_file() and _binds(package_main):
        return True
    package, _, name = module.rpartition('.')
    from_import = re.compile(
        rf'from {re.escape(package)} import\s*(?:\([^)]*\b{name}\b[^)]*\)|[^\n]*\b{name}\b)'
    )
    return any(
        (module in text or from_import.search(text)) and _BINDS.search(text)
        for other, text in sources.items()
        if other != path
    )


def unbound_scripts(root: Path) -> list[str]:
    contents = {path: source_text(path) for path in scan_sources(root)}
    missing = []
    for path, source in contents.items():
        if not _OPENS.search(source) or _BINDS.search(source):
            continue
        is_library = not _MAIN_GUARD.search(source) and path.name != '__main__.py'
        if is_library and _bound_importers(path, root, contents):
            continue
        missing.append(str(path.relative_to(root.parent)))
    return missing


# An entry point that reaches the database through a service it imports (``install_places`` through
# ``places_load``, a worker through the project registry) opens no transaction in its own file, so the walk
# above cannot see it; it is found by the modules it imports. ``__main__`` modules under ``src/`` count.
_OPEN_NAMES = frozenset(
    {
        'project_tx',
        'sync_project_tx',
        'deployment_tx',
        'sync_deployment_tx',
        'project_sessions',
        'async_session_factory',
        'sync_session_factory',
    }
)
_BIND_NAMES = frozenset({'bind_script_actor', 'bind_script_project', 'abind_script_project'})

# Entry points the import walk reaches a transaction through but that never open one (each with the reason).
NO_DATABASE_ENTRY_POINTS: dict[str, str] = {
    'scripts/bench/final/reads.py': 'an HTTP read benchmark; it imports a budget table, not the database',
    'scripts/codegen/export_api_contracts.py': 'builds the OpenAPI document from the app object; opens no transaction',
    'scripts/codegen/vision_spaces.py': 'a generator: reads the product defaults with the engine calls replaced; runs in the hooks, which have no database',
    'scripts/research/idle_captions/score.py': 'scores through psql and the HTTP API; its src import is a pure ranking function',
    'scripts/research/question_model/ask.py': 'a sentence parser and a rule builder; no query',
    'scripts/validation/ch2_derived_rebuild.py': 'one-shot validation helper that runs through psql',
}


def _python_files(top: Path) -> tuple[Path, ...]:
    """The sources under ``top``; none for a planted tree that has no file there (the real trees are never empty)."""
    try:
        return scan_sources(top)
    except EmptyScanError:
        return ()


def _tree(path: Path) -> ast.Module:
    return parsed(path)


def _module_file(root: Path, name: str) -> Path | None:
    base = root.joinpath(*name.split('.'))
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if candidate.is_file():
            return candidate
    return None


def _imported_files(root: Path, path: Path) -> set[Path]:
    """The repository modules ``path`` imports (module level and inside functions), one level deep."""
    found: set[Path] = set()
    for node in ast.walk(_tree(path)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module, *(f'{node.module}.{a.name}' for a in node.names)]
        for name in names:
            if name.split('.')[0] in {'src', 'scripts'} and (file := _module_file(root, name)):
                found.add(file)
    return found


def _opens_a_transaction(path: Path) -> bool:
    if not any(name in source_text(path) for name in _OPEN_NAMES):  # a use spells the name
        return False
    return any(
        (isinstance(n, ast.Name) and n.id in _OPEN_NAMES)
        or (isinstance(n, ast.Attribute) and n.attr in _OPEN_NAMES)
        for n in ast.walk(_tree(path))
    )


def _is_main_guard(node: ast.If) -> bool:
    return any(isinstance(n, ast.Name) and n.id == '__name__' for n in ast.walk(node.test))


def _binds_unconditionally(path: Path) -> bool:
    """A binding call that no ``if`` guards: a worker that binds only when ``--project`` is given still
    reads the registry as an unbound process when it is not."""
    tree = _tree(path)
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, 'attr', '')
        if name not in _BIND_NAMES:
            continue
        guarded, parent = False, parents.get(node)
        while parent is not None:
            guarded = guarded or (isinstance(parent, ast.If) and not _is_main_guard(parent))
            parent = parents.get(parent)
        if not guarded:
            return True
    return False


def unbound_entry_points(root: Path, exempt: dict[str, str]) -> list[str]:
    """Entry points (a ``__main__`` guard, or a ``__main__.py``) that reach a transaction helper in their own
    file or in a module they import and bind no actor, in their file or in a ``scripts`` module they import."""
    missing = []
    for top in ('scripts', 'src'):
        for path in _python_files(root / top):
            source = source_text(path)
            if not (_MAIN_GUARD.search(source) or path.name == '__main__.py'):
                continue
            relative = str(path.relative_to(root))
            imported = _imported_files(root, path)
            if path.name == '__main__.py':  # the package's own modules run under its entry point
                imported |= set(scan_sources(path.parent))
            if relative in exempt or not any(map(_opens_a_transaction, {path, *imported})):
                continue
            scripts_side = {f for f in imported if f.is_relative_to(root / 'scripts')}
            if not any(map(_binds_unconditionally, {path, *scripts_side})):
                missing.append(relative)
    return missing


def test_the_walk_sees_the_scripts_that_open_transactions() -> None:
    opening = [p for p in scan_sources(SCRIPTS) if _OPENS.search(source_text(p))]
    assert len(opening) >= 23  # the 23 files of review B10: the check is not vacuous


def test_every_script_that_opens_a_transaction_binds_the_system_actor() -> None:
    assert unbound_scripts(SCRIPTS) == []


def test_every_entry_point_that_reaches_the_database_binds_the_system_actor() -> None:
    assert unbound_entry_points(ROOT, NO_DATABASE_ENTRY_POINTS) == []


def test_the_exemptions_name_entry_points_that_exist() -> None:
    assert [p for p in NO_DATABASE_ENTRY_POINTS if not (ROOT / p).is_file()] == []


@pytest.mark.parametrize(
    ('files', 'expected'),
    [
        # a service of src opens the transaction; the script imports it and binds nothing
        (
            {
                'src/svc.py': 'deployment_tx(s, "r")\n',
                'scripts/tool.py': 'from src.svc import go\nif __name__ == "__main__":\n    go()\n',
            },
            ['scripts/tool.py'],
        ),
        (
            {
                'src/svc.py': 'deployment_tx(s, "r")\n',
                'scripts/tool.py': 'from src import svc\nbind_script_actor("x")\nif __name__ == "__main__":\n    svc.go()\n',
            },
            [],
        ),
        # binding only when an option is given leaves the other run unbound
        (
            {
                'src/svc.py': 'async_session_factory()\n',
                'scripts/tool.py': 'import src.svc\nif args.project:\n    bind_script_project(args.project)\nif __name__ == "__main__":\n    pass\n',
            },
            ['scripts/tool.py'],
        ),
        # a `python -m` module of src is an entry point too
        (
            {'src/job.py': 'deployment_tx(s, "r")\nif __name__ == "__main__":\n    main()\n'},
            ['src/job.py'],
        ),
        # the modules of a package run under its __main__.py
        (
            {'scripts/pkg/lib.py': 'project_tx(s, p)\n', 'scripts/pkg/__main__.py': 'main()\n'},
            ['scripts/pkg/__main__.py'],
        ),
        # a script that imports no transaction helper is not flagged
        (
            {
                'src/pure.py': 'x = 1\n',
                'scripts/tool.py': 'import src.pure\nif __name__ == "__main__":\n    pass\n',
            },
            [],
        ),
        # a binding in a scripts helper the entry point imports counts
        (
            {
                'src/svc.py': 'project_tx(s, p)\n',
                'scripts/_cli.py': 'abind_script_project(x)\n',
                'scripts/tool.py': 'from scripts import _cli\nimport src.svc\nif __name__ == "__main__":\n    pass\n',
            },
            [],
        ),
    ],
)
def test_the_entry_point_walk_follows_imports_into_src(
    tmp_path: Path, files: dict[str, str], expected: list[str]
) -> None:
    for name, body in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(body, encoding='utf-8')
    (tmp_path / 'scripts').mkdir(exist_ok=True)
    (tmp_path / 'src').mkdir(exist_ok=True)
    assert unbound_entry_points(tmp_path, {}) == expected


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
        # a library named in a `from package import library` line is imported too
        (
            {
                'pkg/lib.py': 'project_tx(s, p)\n',
                'pkg/tool.py': 'from scripts.pkg import other, lib\nbind_script_project(p)\n',
            },
            [],
        ),
        (
            {
                'pkg/lib.py': 'project_tx(s, p)\n',
                'pkg/tool.py': 'from scripts.pkg import (\n    other,\n    lib,\n)\nbind_script_project(p)\n',
            },
            [],
        ),
        (
            {
                'pkg/lib.py': 'project_tx(s, p)\n',
                'pkg/tool.py': 'from scripts.pkg import library\nbind_script_project(p)\n',
            },
            ['pkg/lib.py'],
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
