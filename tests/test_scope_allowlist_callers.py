"""Every module that opens a deployment-wide transaction or acts as the system is on the allow list.

``deployment_tx``, ``sync_deployment_tx`` and ``system_actor`` refuse a caller whose module is not listed in
``src/db/scope_allowlist.py`` (``ScopeNotAllowedError``), and a script runs as ``__main__`` whose import name
the check reads from ``__spec__``. A caller missing from the list only fails when the code runs, which for a
command-line tool is the first live use: ``./openprocessor backup init`` and the installer's pre-upgrade
backup died with ``__main__ may not use deployment_tx`` on the first live install. This walk finds the
caller in the source tree instead.
"""

from __future__ import annotations

import ast
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
from _scan import parsed, sources, text

from src.db.scope_allowlist import DEPLOYMENT_TX_MODULES, SYSTEM_ACTOR_MODULES


ROOT = Path(__file__).resolve().parents[1]
_DEPLOYMENT = frozenset({'deployment_tx', 'sync_deployment_tx'})
_SYSTEM = frozenset({'system_actor'})


def _module_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root).with_suffix('').parts
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def _is_listed(module: str, allowed: tuple[str, ...]) -> bool:
    return any(fnmatchcase(module, p) or module.startswith(p + '.') for p in allowed)


def _calls(path: Path, names: frozenset[str]) -> bool:
    if not any(name in text(path) for name in names):  # a call spells the function it calls
        return False
    for node in ast.walk(parsed(path)):
        if isinstance(node, ast.Call):
            func = node.func
            if (isinstance(func, ast.Name) and func.id in names) or (
                isinstance(func, ast.Attribute) and func.attr in names
            ):
                return True
    return False


def unlisted_callers(
    root: Path, names: frozenset[str], allowed: tuple[str, ...], tops: tuple[str, ...]
) -> list[str]:
    return [
        _module_name(path, root)
        for top in tops
        for path in sources(root / top)
        if _calls(path, names) and not _is_listed(_module_name(path, root), allowed)
    ]


def test_every_caller_of_a_deployment_transaction_is_listed() -> None:
    skip = ('src.db.session',)  # defines the helpers
    missing = unlisted_callers(ROOT, _DEPLOYMENT, DEPLOYMENT_TX_MODULES, ('src', 'scripts'))
    assert [m for m in missing if m not in skip] == []


def test_every_caller_of_system_actor_is_listed() -> None:
    skip = ('src.db.session',)
    missing = unlisted_callers(ROOT, _SYSTEM, SYSTEM_ACTOR_MODULES, ('src', 'scripts'))
    assert [m for m in missing if m not in skip] == []


@pytest.mark.parametrize(
    ('files', 'expected'),
    [
        ({'scripts/tool.py': 'deployment_tx(s, "r")\n'}, ['scripts.tool']),
        ({'scripts/db/x.py': 'deployment_tx(s, "r")\n'}, []),
        ({'scripts/tool.py': 'x = 1\n'}, []),
        ({'scripts/pkg/__init__.py': 'sync_deployment_tx(s, "r")\n'}, ['scripts.pkg']),
    ],
)
def test_the_walk_flags_an_unlisted_caller(
    tmp_path: Path, files: dict[str, str], expected: list[str]
) -> None:
    for name, body in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(body, encoding='utf-8')
    found = unlisted_callers(tmp_path, _DEPLOYMENT, DEPLOYMENT_TX_MODULES, ('scripts',))
    assert found == expected
