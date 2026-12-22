"""The public roadmap page is generated from the feature index in ``docs/design/README.md``."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    'build_roadmap', REPO_ROOT / 'scripts' / 'docs' / 'build_roadmap.py'
)
assert _SPEC is not None
assert _SPEC.loader is not None
roadmap = importlib.util.module_from_spec(_SPEC)
sys.modules['build_roadmap'] = roadmap
_SPEC.loader.exec_module(roadmap)

INDEX = """# Design documents

## Features: in 0.8.0 and after

Words before the table.

| Feature | Status | Theme | Plan | Issue |
|---|---|---|---|---|
| Alpha | shipped in 0.8.0 | Engine | [plan](a_plan.md) | #1 |
| Beta | next | Loop | no plan yet | n/a |
| Gamma | later | Phone | no plan yet | #3 |
| Delta | research | Loop | no plan yet | #4, #5 |
| Epsilon | parked (failed its bar) | Engine | no plan yet | n/a |

## Reference docs

| Doc | Status |
|---|---|
| x.md | implemented |
"""


def test_one_row_of_each_status_gives_the_expected_releases() -> None:
    releases = roadmap.build(INDEX)['releases']
    assert [(r['version'], r['stage'], r['headline'], r['items']) for r in releases] == [
        ('v0.8.0', 'shipped', 'Engine', ['Alpha (#1)']),
        ('Next', 'next', 'Loop', ['Beta']),
        ('Later', 'later', 'Phone', ['Gamma (#3)']),
        ('Research', 'research', 'Loop', ['Delta (#4, #5)']),
        ('Parked', 'parked', 'Engine', ['Epsilon']),
    ]


@pytest.mark.parametrize(
    ('row', 'why'),
    [
        ('| Zeta | soon | Loop | no plan yet | n/a |', 'unknown status'),
        ('| Zeta | next | Loop | n/a |', '5 columns'),
    ],
)
def test_a_row_the_generator_cannot_read_is_refused(row: str, why: str) -> None:
    broken = INDEX.replace('| Beta | next | Loop | no plan yet | n/a |', row)
    with pytest.raises(roadmap.FeatureIndexError, match=why):
        roadmap.build(broken)


def test_an_index_without_the_section_is_refused() -> None:
    with pytest.raises(roadmap.FeatureIndexError, match='section'):
        roadmap.build('# Design documents\n')


def test_check_fails_on_a_stale_file_and_passes_after_writing(tmp_path: Path) -> None:
    index = tmp_path / 'README.md'
    index.write_text(INDEX, encoding='utf-8')
    out = tmp_path / 'roadmap.json'
    out.write_text('{}\n', encoding='utf-8')
    args = ['--index', str(index), '--out', str(out)]
    assert roadmap.main(['--check', *args]) == 1
    assert out.read_text(encoding='utf-8') == '{}\n'
    assert roadmap.main(args) == 0
    assert json.loads(out.read_text(encoding='utf-8')) == roadmap.build(INDEX)
    assert roadmap.main(['--check', *args]) == 0


def test_the_committed_roadmap_matches_the_feature_index() -> None:
    assert roadmap.main(['--check']) == 0
