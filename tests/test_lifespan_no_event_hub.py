"""The event hub and its JSONL log are gone from the app's source and lifespan."""

from __future__ import annotations

import ast
from pathlib import Path

from _scan import parsed, spelling


SRC = Path(__file__).resolve().parents[1] / 'src'


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(parsed(path)):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f'{node.module}.{a.name}' for a in node.names)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    return names


def test_no_module_imports_the_event_hub() -> None:
    offenders = [
        str(p.relative_to(SRC))
        for p in spelling('event_hub', SRC)  # an import spells the module it names
        if any(name.endswith('event_hub') for name in _imports(p))
    ]
    assert offenders == []
    assert not (SRC / 'services/curation/event_hub.py').exists()


def test_the_lifespan_starts_the_listener_and_has_no_jsonl_path() -> None:
    text = (SRC / 'app/lifespan.py').read_text()
    assert 'start_listener' in text
    assert 'stop_listener' in text
    assert 'jsonl' not in text.lower()
    assert (
        'to_thread' not in text.split('async def _start_event_listener')[1].split('\nasync def ')[0]
    )
