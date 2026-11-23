"""One path decides who is the same person (lane L-P1, step 5).

Read from the source with ``ast``: no module of ``src/`` calls the grouping merge, the person-id
assignment or the similarity components, or writes face edges, except the people service
(``src/services/face_identity/`` graph, grouping, assignment, persons) and the pure rules
(``src/domain/person_identity.py``, ``src/domain/face_merge.py``). The core persons' old modules are
allowed by name until lane K2 deletes them; ``scripts/research/`` is outside ``src/`` and calls the
product's merge rather than keeping its own copy. The people service never opens a core transaction.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.db.scope_allowlist import CORE_TX_MODULES
from src.db.session import _caller_is_allowed


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'

PEOPLE = {
    'src/services/face_identity/graph.py',
    'src/services/face_identity/grouping.py',
    'src/services/face_identity/assignment.py',
    'src/services/face_identity/persons.py',
}
RULES = {'src/domain/person_identity.py', 'src/domain/face_merge.py'}
DECIDERS = ('merge_average', 'assign_person_ids', 'similarity_components')
EDGE_WRITER = 'replace_face_edges'
EDGE_REPO = 'src/db/repos/person_faces.py'

# The core persons' old path: each line is deleted by lane K2 (a deleted file fails the test below,
# so the line goes with it).
K2_ALLOWED: dict[str, set[str]] = {
    'src/services/face_identity/person_grouping.py': {
        'similarity_components'
    },  # deleted by lane K2
    'src/services/face_identity/person_partition.py': set(DECIDERS),  # deleted by lane K2
    'src/services/face_identity/person_management.py': {  # deleted by lane K2
        'assign_person_ids',
        'similarity_components',
    },
    'src/tasks/clustering.py': set(DECIDERS),  # persons_cluster; deleted by lane K2
}
"""The old section of ``src/domain/person_identity.py`` (also deleted by lane K2) is in ``RULES``."""

_EDGE_SQL = re.compile(r'\b(INSERT\s+INTO|DELETE\s+FROM|UPDATE)\s+entity_edges\b', re.IGNORECASE)


def _called(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _uses(tree: ast.AST) -> set[str]:
    """The deciders and the edge writer a module calls or passes on (``partial(f, ...)``, a
    callback), the face-edge SQL it holds, and the generic results writer aimed at the edges."""
    found: set[str] = set()
    watched = {*DECIDERS, EDGE_WRITER}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _called(node)
            if name in watched:
                found.add(name)
            if name == 'ResultWrite' and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and first.value == 'entity_edges':
                    found.add('entity_edges results')
        elif isinstance(node, ast.Name) and node.id in watched and isinstance(node.ctx, ast.Load):
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in watched:
            found.add(node.attr)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _EDGE_SQL.search(node.value)
        ):
            found.add('entity_edges sql')
    return found


def _modules() -> dict[str, set[str]]:
    out = {}
    for path in sorted(SRC.rglob('*.py')):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith('src/db/migrations/'):
            continue  # the schema's history writes no face edge at run time
        used = _uses(ast.parse(path.read_text(encoding='utf-8'), filename=rel))
        if used:
            out[rel] = used
    return out


def _allowed(rel: str) -> set[str]:
    if rel in PEOPLE:
        return {*DECIDERS, EDGE_WRITER}
    if rel in RULES:
        return set(DECIDERS)
    if rel == EDGE_REPO:
        return {EDGE_WRITER, 'entity_edges sql'}
    return K2_ALLOWED.get(rel, set())


def test_only_the_people_service_decides_who_is_the_same_person_or_writes_face_edges() -> None:
    stray = {
        rel: sorted(used - _allowed(rel))
        for rel, used in _modules().items()
        if used - _allowed(rel)
    }
    assert stray == {}, f'a second path decides persons or writes face edges: {stray}'


def test_the_people_service_uses_the_one_merge_and_the_one_edge_writer() -> None:
    used = _modules()
    assert 'merge_average' in used['src/services/face_identity/grouping.py']
    assert EDGE_WRITER in used['src/services/face_identity/grouping.py']
    assert EDGE_WRITER in used['src/services/face_identity/assignment.py']
    assert used[EDGE_REPO] >= {'entity_edges sql'}


@pytest.mark.parametrize('rel', sorted(K2_ALLOWED))
def test_each_k2_line_names_a_module_that_still_exists(rel: str) -> None:
    assert (ROOT / rel).is_file(), f'{rel} is gone: delete its line from K2_ALLOWED'


def test_the_research_script_calls_the_products_merge_and_keeps_no_copy() -> None:
    path = ROOT / 'scripts/research/face_grouping/heldout.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert 'reference_rows' not in functions
    wrapper = functions['merge_average']  # R1's signature, the edges built for the product's merge
    delegated = [
        n
        for n in ast.walk(wrapper)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == 'merge_average'
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == 'face_merge'
    ]
    assert delegated, 'heldout.merge_average must call src.domain.face_merge.merge_average'
    assert not any(isinstance(n, ast.While | ast.For) for n in ast.walk(wrapper))


NEW_MODULES = (
    'src.services.face_identity.graph',
    'src.services.face_identity.grouping',
    'src.services.face_identity.assignment',
    'src.services.face_identity.persons',
    'src.db.repos.person_faces',
    'src.services.periodic.library_person_assign',
    'src.tasks.library_people',
)


@pytest.mark.parametrize('module', NEW_MODULES)
def test_no_core_transaction_pattern_admits_the_people_service(module: str) -> None:
    frame = SimpleNamespace(
        f_globals={'__name__': module, '__spec__': None},
        f_code=SimpleNamespace(co_filename=str(ROOT / (module.replace('.', '/') + '.py'))),
    )
    assert not _caller_is_allowed(frame, CORE_TX_MODULES)  # type: ignore[arg-type]  # a frame's fields
