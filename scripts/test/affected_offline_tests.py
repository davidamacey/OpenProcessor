#!/usr/bin/env python3
"""Which test files of the offline suite can a change affect? (the offline twin of ``affected_db_tests.py``)

For the fast loop of a lane (``make test-changed``): the whole suite stays the merged tree's check, and a run of this
selection is never recorded as a green tier. ``--base REF`` takes what differs between the merge base of REF and the
working tree. On stdout: ``tests/`` for the whole suite, or one test file per line; the reason goes to stderr.

1. ``WHOLE_SUITE``: what every test runs through selects everything.
2. A Python file selects the test files that reach it in the import graph of ``affected_db_tests.py``.
3. Any other file selects the test files that name it, or that name its top folder. When none names the file and it is
   not in a tree Python only reads by walking it (``WALKED_AREAS`` of ``tier_inputs.toml``), everything is selected.
4. Any change selects the guards that walk the tracked tree: a test, or a checker of ``scripts/codegen`` and
   ``scripts/docs`` it uses, that lists files under a repository constant (``ROOT.rglob``) or through ``git ls-files``.

A test that builds the path of a file out of pieces no rule sees is missed here and found by the whole suite.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path, PurePosixPath


sys.path.insert(0, str(Path(__file__).resolve().parent))

import affected_db_tests as graph_of
import tier_inputs


WHOLE_SUITE = ('tests/conftest.py', 'tests/fixtures/', 'requirements/', 'pyproject.toml')
WALKED_AREAS = frozenset(
    {
        'ios', 'android', 'phone-e2e', 'web', 'web-e2e', 'web-image', 'docs', 'docs-site', 'engine', 'contracts',
        'repo-meta', 'tests-parity',
    }
)  # fmt: skip
CHECKERS = ('scripts/codegen/', 'scripts/docs/')
_WALK = re.compile(
    r'ls-files|\bscan_sources\b|os\.walk\((?!tmp)'
    r'|\b[A-Z][A-Z_]+\b(?: / [^)\n]+)?\)?\.(?:rglob|glob|iterdir)\('
    r'|Path\([^)\n]*\)[^\n]*\.(?:rglob|glob|iterdir)\('
)


def is_test(rel: str) -> bool:
    return rel.startswith('tests/') and PurePosixPath(rel).name.startswith('test_')


def walkers(graph: graph_of.Graph, texts: dict[str, str]) -> set[str]:
    """The test files that walk the tree themselves, or use a top-level helper or a checker that does."""
    walking = {rel for rel, text in texts.items() if _WALK.search(text)}
    found = {rel for rel in walking if is_test(rel)}
    for rel in walking:
        helper = rel.startswith('tests/_') or rel.startswith(CHECKERS)
        if helper:
            found |= {t for t in graph.dependents(rel) if is_test(t)}
    return found


def select(
    graph: graph_of.Graph,
    texts: dict[str, str],
    changed: list[str],
    inputs: tier_inputs.InputMap,
) -> tuple[set[str] | None, str]:
    """The chosen test files, or None for the whole suite, and why."""
    if not changed:
        return set(), 'nothing changed'
    for rel in changed:
        if any(rel == p or (p.endswith('/') and rel.startswith(p)) for p in WHOLE_SUITE):
            return None, f'{rel} is used by every test'
    chosen = walkers(graph, texts)
    guards = len(chosen)
    for rel in changed:
        users = graph_of.suspects(rel, graph)
        if users is None and inputs.area_of(rel) not in WALKED_AREAS:
            return None, f'no Python file names {rel}, so its readers are not known'
        for user in users or ():
            chosen |= {t for t in graph.dependents(user) if is_test(t)}
        if not rel.endswith('.py'):
            named = re.compile(rf"/ '{re.escape(rel.partition('/')[0])}['/]")
            chosen |= {t for t, text in texts.items() if is_test(t) and named.search(text)}
    return chosen, f'{len(chosen)} test files, {guards} of them guards over the whole tree'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--base', default='int/v080', help='the ref the change started from')
    args = parser.parse_args(argv)
    base = graph_of._git('merge-base', args.base, 'HEAD')[0].strip()
    graph = graph_of.load_graph()
    texts = {
        rel: (graph_of.REPO_ROOT / rel).read_text(encoding='utf-8')
        for rel in graph.facts
        if rel.startswith(('tests/', *CHECKERS))
    }
    chosen, reason = select(graph, texts, graph_of.changed_files(base), tier_inputs.load())
    print(
        f'affected_offline_tests: {"the whole suite: " * (chosen is None)}{reason}', file=sys.stderr
    )
    for line in [graph_of.WHOLE] if chosen is None else sorted(chosen):
        print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
