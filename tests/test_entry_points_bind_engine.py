"""Every script entry point that starts an event loop binds a database engine first.

Only the API sets ``WEB_CONCURRENCY``, so ``async_session_factory`` fails closed in any other
process unless the entry point bound its own engine (``run_with_engine``, src/db/engine.py).
A new ``asyncio.run`` in these folders and files must wrap its coroutine in it, or be listed below with
the reason it never opens an async database session.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from _scan import parsed, sources, text as source_text


ROOT = Path(__file__).resolve().parents[1]
ASYNCIO_RUN = re.compile(r'asyncio\s*\.\s*run')
FOLDERS = ('scripts/curation', 'scripts/db', 'scripts/admin')

NO_ASYNC_SESSION = {
    'scripts/curation/ingest_upload.py': 'talks to the API over HTTP',
    'scripts/curation/prune_exports.py': 'works on the export files only',
    'scripts/curation/prune_training_runs.py': 'works on the run files only',
}


def _calls_of(path: Path) -> list[ast.AST]:
    """The syntax tree's nodes, only of a file that spells ``asyncio.run`` (parsing is this scan's cost at
    collection, and the call it looks for cannot exist in a file without the spelling)."""
    return list(ast.walk(parsed(path))) if ASYNCIO_RUN.search(source_text(path)) else []


def _loop_starts() -> list[tuple[str, int, ast.Call]]:
    files = [
        *sources(*(ROOT / folder for folder in FOLDERS)),
        ROOT / 'scripts/purge_face_data.py',
        ROOT / 'scripts/purge_plate_text.py',
        ROOT / 'scripts/purge_text_data.py',
        ROOT / 'src/services/library/places_load.py',
        ROOT / 'src/services/library/points_load.py',
    ]
    return [
        (str(path.relative_to(ROOT)), node.lineno, node)
        for path in sorted(files)
        for node in _calls_of(path)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'run'
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == 'asyncio'
    ]


def _wrapped(call: ast.Call) -> bool:
    arg = call.args[0] if call.args else None
    return (
        isinstance(arg, ast.Call)
        and isinstance(arg.func, ast.Name)
        and arg.func.id == 'run_with_engine'
    )


def test_the_scan_finds_the_entry_points() -> None:
    assert len(_loop_starts()) >= 18


LOOP_STARTS = _loop_starts()


@pytest.mark.parametrize(
    ('path', 'line', 'call'),
    LOOP_STARTS,
    ids=[f'{path}:{line}' for path, line, _ in LOOP_STARTS],
)
def test_an_event_loop_start_binds_an_engine_or_is_listed_as_not_needing_one(
    path: str, line: int, call: ast.Call
) -> None:
    if path in NO_ASYNC_SESSION:
        assert not _wrapped(call), f'{path} is listed as not needing an engine; drop the entry'
    else:
        assert _wrapped(call), f'{path}:{line} starts a loop without run_with_engine'
