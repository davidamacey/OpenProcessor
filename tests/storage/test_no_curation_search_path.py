"""No curation code may reach the search service again.

Curation reads and writes live in the record store. This ratchet parses every module under
``src/`` and ``scripts/`` with ``ast`` (never a text grep: ``index_name`` is a parameter of the core
visual search, and ``opensearch_client`` a parameter of its service) and fails on a module that:

- imports a module deleted with the curation search package;
- imports an index accessor (``idx``, ``images_index``, ``items_index``);
- imports or calls the curation client factories and dependencies;
- asks a job context for ``client('opensearch')`` or registers an ``'opensearch'`` factory under ``src/tasks/``;
- names ``TickOpenSearch`` or ``tick_opensearch``.

``ALLOWED`` lists the core global-index files that still trip a rule; each is removed with the core
client (chapter 4 lane K3). A listed file that no longer trips a rule fails, so the list shrinks by itself.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOTS = ('src', 'scripts')

DELETED_MODULES: tuple[str, ...] = (
    'src.clients.curation_opensearch',
    'src.services.curation.index_bootstrap',
    'src.services.curation.projection_sync',
    'src.services.clustering.projection',
    'src.config.region_fields',
    'src.config.curation_roles',
    'src.services.curation.image_join',
    'src.services.curation.class_write_guard',
    'src.clients.occ_locks',
    'src.clients.occ_upsert',
    'src.services.curation.image_completeness',
    'src.domain.history',
)
DELETED_NAMES: dict[str, frozenset[str]] = {
    'src.config.curation_accessors': frozenset({'idx', 'images_index', 'items_index'}),
    'src.services.curation.job_binding': frozenset({'opensearch_client'}),
    'src.routers.curation._common': frozenset({'OpenSearchDep', '_raw_opensearch_dep'}),
    'src.services.projects.guard': frozenset(
        {'make_curation_opensearch', 'make_script_opensearch'}
    ),
    'src.core.dependencies': frozenset(
        {'make_curation_opensearch', 'get_curation_opensearch', 'make_script_opensearch'}
    ),
}
BANNED_CALLS = frozenset(
    {'make_curation_opensearch', 'get_curation_opensearch', 'make_script_opensearch'}
)
BANNED_NAMES = frozenset({'TickOpenSearch', 'tick_opensearch'})

ALLOWED: dict[str, str] = {
    'scripts/purge_face_data.py': 'core global index, removed by chapter 4 lane K3',
    'scripts/purge_ocr_data.py': 'core global index, removed by chapter 4 lane K3',
    'src/services/near_duplicates/core_group.py': 'core global index, removed by chapter 4 lane K3',
    'src/tasks/near_dup_core.py': 'core global index, removed by chapter 4 lane K3',
}


def _in_module(module: str, banned: str) -> bool:
    return module == banned or module.startswith(banned + '.')


def _import_hits(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [
            f'{node.lineno}: imports deleted module {alias.name}'
            for alias in node.names
            if any(_in_module(alias.name, m) for m in DELETED_MODULES)
        ]
    if not (isinstance(node, ast.ImportFrom) and node.module and node.level == 0):
        return []
    hits = []
    if any(_in_module(node.module, m) for m in DELETED_MODULES):
        hits.append(f'{node.lineno}: imports deleted module {node.module}')
    banned = DELETED_NAMES.get(node.module, frozenset())
    hits.extend(
        f'{node.lineno}: imports {alias.name} from {node.module}'
        for alias in node.names
        if alias.name in banned
    )
    return hits


def _call_hit(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name) and func.id in BANNED_CALLS:
        return f'{node.lineno}: calls {func.id}'
    asks_opensearch = (
        isinstance(func, ast.Attribute)
        and func.attr == 'client'
        and bool(node.args)
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == 'opensearch'
    )
    return f"{node.lineno}: client('opensearch')" if asks_opensearch else None


def violations(source: str, *, path: str = 'src/x.py') -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        found.extend(_import_hits(node))
        if isinstance(node, ast.Call) and (hit := _call_hit(node)):
            found.append(hit)
        if (
            isinstance(node, ast.Dict)
            and path.startswith('src/tasks/')
            and any(isinstance(k, ast.Constant) and k.value == 'opensearch' for k in node.keys)
        ):
            found.append(f"{node.lineno}: 'opensearch' factory entry")
        name = node.id if isinstance(node, ast.Name) else getattr(node, 'attr', None)
        if isinstance(node, ast.alias):
            name = node.name
        if name in BANNED_NAMES:
            found.append(f'{getattr(node, "lineno", 0)}: names {name}')
    return found


def _scan() -> dict[str, list[str]]:
    flagged: dict[str, list[str]] = {}
    for root in SCAN_ROOTS:
        for file in sorted((REPO_ROOT / root).rglob('*.py')):
            rel = file.relative_to(REPO_ROOT).as_posix()
            hits = violations(file.read_text(encoding='utf-8'), path=rel)
            if hits:
                flagged[rel] = hits
    return flagged


def test_no_module_reaches_the_curation_search_path() -> None:
    flagged = {p: h for p, h in _scan().items() if p not in ALLOWED}
    assert not flagged, '\n'.join(f'{p}: {h}' for p, hits in flagged.items() for h in hits)


def test_every_allowed_entry_still_trips_a_rule() -> None:
    flagged = _scan()
    stale = sorted(p for p in ALLOWED if p not in flagged)
    assert not stale, f'ALLOWED entries that no longer trip a rule (delete them): {stale}'


@pytest.mark.parametrize(
    'snippet',
    [
        'def f():\n    from src.config.curation_accessors import items_index\n',
        "async def f(ctx):\n    return await ctx.client('opensearch')\n",
        'from src.clients.curation_opensearch.x import y\n',
        'import src.config.curation_roles\n',
        'from src.services.projects.guard import make_curation_opensearch\n',
        'x = make_script_opensearch()\n',
        'from src.services.periodic.runner import TickOpenSearch\n',
        'async with tick_opensearch() as o:\n    pass\n',
    ],
)
def test_the_scanner_flags_every_rule_shape(snippet: str) -> None:
    assert violations(snippet)


@pytest.mark.parametrize(
    'snippet',
    [
        'def f(index_name: str):\n    return index_name\n',
        'opensearch_client = x\n',
        "ctx.client('ingest')\n",
        'from src.config.curation_accessors import get_curation_config\n',
    ],
)
def test_the_scanner_ignores_the_core_shapes(snippet: str) -> None:
    assert not violations(snippet)


def test_a_task_factory_map_with_an_opensearch_key_is_flagged_only_under_tasks() -> None:
    src = "FACTORIES = {'opensearch': f}\n"
    assert violations(src, path='src/tasks/jobs_x.py')
    assert not violations(src, path='src/other.py')


def test_the_allowed_list_exempts_its_files_and_a_stale_entry_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(ALLOWED, 'src/no/such_file.py', 'test')
    with pytest.raises(AssertionError):
        test_every_allowed_entry_still_trips_a_rule()
