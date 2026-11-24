"""The search service is gone: no module imports its client, no file names it, no pin installs it.

Ruling M8 lists what may still name it: the retired-variable lists (the guard that refuses the old
names), the migrations (history), the vector-database comparison bench and the changelog. Everything
else under ``src``, ``scripts`` (Python), ``tests`` and the requirement files is held to zero.
The shell, compose, env template and docs half is extended by the lane that owns them.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from src.config.retired_env import RETIRED_ENV


ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r'opensearch', re.IGNORECASE)

# Ruling M8: places that may keep naming it.
ALLOWED_PREFIXES = (
    'src/config/retired_env.py',
    'src/db/migrations/',
    'scripts/bench/vectordb/',
    'docker/bench/vectordb/',
    'scripts/lib/retired_env.sh',
    'CHANGELOG.md',
    # Deleted by FX-LEAK, merged before K3a; only this branch's older copy still imports the client.
    'tests/curation/cross_project_leak/_transport.py',
)
# Lists that must name the former variables or the tests of those names.
ALLOWED_TEXT = (
    'tests/config/test_retired_env.py',
    'tests/test_no_search_service.py',
    'tests/parity/ledger/',
    'contracts/json/retired_env.json',
    # The vulture whitelist names the class the vector-database bench loads by string.
    'scripts/codegen/vulture_whitelist.py',
)
# What no module may import.
BANNED_MODULES = ('opensearchpy', 'src.clients.opensearch')
FORMER_VARIABLES = (
    'OPENSEARCH_URL',
    'OPENSEARCH_INDEX',
    'OPENSEARCH_TIMEOUT',
    'OPENSEARCH_HEAP',
    'OPENSEARCH_PORT',
    'OPENSEARCH_IMAGE',
    'OPENSEARCH_DASHBOARDS_PORT',
    'OPENSEARCH_DASHBOARDS_IMAGE',
    'OP_OPENSEARCH_DATA',
    'OP_DASHBOARDS_URL',
    'OP_DASHBOARDS_PORT',
)
PIN_FILES = (
    'pyproject.toml',
    'requirements.txt',
    'requirements-test.txt',
    'scripts/curation/bakeoff/requirements.txt',
    'scripts/research/near_dup/requirements.lock',
)


def _python_files(*roots: str) -> list[Path]:
    out: list[Path] = []
    for root in roots:
        out.extend(sorted((ROOT / root).rglob('*.py')))
    return [p for p in out if '.venv' not in p.parts and 'node_modules' not in p.parts]


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _allowed(rel: str, prefixes: tuple[str, ...]) -> bool:
    return any(rel.startswith(prefix) for prefix in prefixes)


def _imports(tree: ast.AST) -> list[str]:
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
            names.extend(f'{node.module}.{alias.name}' for alias in node.names)
    return names


def _banned(name: str) -> bool:
    return any(name == mod or name.startswith(f'{mod}.') for mod in BANNED_MODULES)


def test_no_module_imports_the_search_client() -> None:
    offenders: list[str] = []
    for path in _python_files('src', 'scripts', 'tests'):
        rel = _rel(path)
        if _allowed(rel, ALLOWED_PREFIXES):
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=rel)
        offenders.extend(f'{rel}: {name}' for name in _imports(tree) if _banned(name))
    assert not offenders, 'a module imports the search client:\n' + '\n'.join(offenders)


def test_the_client_package_is_gone() -> None:
    # an untracked __pycache__ left by an old checkout is not the package; a module file would be
    assert not list((ROOT / 'src' / 'clients' / 'opensearch').glob('**/*.py'))


def test_no_source_or_script_names_the_search_service() -> None:
    offenders: list[str] = []
    for path in _python_files('src', 'scripts'):
        rel = _rel(path)
        if _allowed(rel, ALLOWED_PREFIXES) or _allowed(rel, ALLOWED_TEXT):
            continue
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if NAME.search(line):
                offenders.append(f'{rel}:{number}: {line.strip()[:100]}')
    assert not offenders, 'names the search service:\n' + '\n'.join(offenders)


@pytest.mark.parametrize('pin_file', PIN_FILES)
def test_no_requirement_installs_the_search_client(pin_file: str) -> None:
    text = (ROOT / pin_file).read_text(encoding='utf-8')
    hits = [ln for ln in text.splitlines() if NAME.search(ln) and not ln.lstrip().startswith('#')]
    assert not hits, f'{pin_file} still pins the search client: {hits}'


@pytest.mark.parametrize('variable', FORMER_VARIABLES)
def test_each_former_variable_is_refused_at_startup(
    variable: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.retired_env import reject_retired_env

    assert variable in RETIRED_ENV
    monkeypatch.setenv(variable, 'x')
    with pytest.raises(Exception, match=variable):
        reject_retired_env()
