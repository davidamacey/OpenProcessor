"""A workspace dataset export is the person's own training data and is never blurred, covered or stripped of boxes
(plan 15 section 4.2): no module of the export imports the privacy settings, the burned copies or their rules, so its
output cannot change under any action of any surface."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
EXPORT_FILES = sorted(
    [
        *(ROOT / 'src/services/curation').glob('export*.py'),
        ROOT / 'src/db/repos/export_reads.py',
        *(ROOT / 'src/routers/curation').glob('export*.py'),
    ]
)
FORBIDDEN = (
    'src.services.privacy',
    'src.domain.redaction',
    'src.domain.privacy_display',
    'src.domain.outbound_keys',
    'src.db.repos.privacy_policies',
    'src.db.repos.outbound_copies',
    'src.db.repos.redact_box_reads',
)


def _imports(path: Path) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
            found += [f'{node.module}.{a.name}' for a in node.names]
    return found


def test_the_walk_found_the_export_modules() -> None:
    names = {p.name for p in EXPORT_FILES}
    assert {'export_single_class.py', 'export_reads.py'} <= names


@pytest.mark.parametrize('path', EXPORT_FILES, ids=lambda p: p.name)
def test_no_export_module_reads_the_privacy_settings_or_the_burned_copies(path: Path) -> None:
    hits = [i for i in _imports(path) if any(i == f or i.startswith(f + '.') for f in FORBIDDEN)]
    assert hits == []


def test_the_scan_sees_each_way_of_importing_them(tmp_path: Path) -> None:
    source = tmp_path / 'x.py'
    source.write_text(
        'from src.services.privacy import outbound\nimport src.domain.redaction\n'
        'from src.db.repos import privacy_policies\n',
        encoding='utf-8',
    )
    hits = [i for i in _imports(source) if any(i == f or i.startswith(f + '.') for f in FORBIDDEN)]
    assert len(hits) == 4
