"""One caption store, one caption parser (chapter 14, D-F2-6): the rows of ``video_captions`` and
``video_caption_text`` are written only by ``src/db/repos/video_captions.py``, and only ``src/domain/webvtt.py``
imports webvtt-py. A second writer (OpenTranscribe's transcript had one) or a second parser fails here.

``scripts/bench/library_eval_video.py`` imports webvtt on purpose and is outside ``src/``."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from _scan import sources, text


ROOT = Path(__file__).resolve().parents[2]
STORE = 'src/db/repos/video_captions.py'
PARSER = 'src/domain/webvtt.py'
_SQL_WRITE = re.compile(
    r'\b(?:insert\s+into|update|delete\s+from)\s+video_caption(?:s|_text)\b', re.IGNORECASE
)
_ORM_WRITE = {'insert', 'update', 'delete'}
_MODELS = {'VideoCaption', 'VideoCaptionText'}


def _sources() -> list[tuple[str, str]]:
    return [(path.relative_to(ROOT).as_posix(), text(path)) for path in sources(ROOT / 'src')]


def _has_a_model(source: str) -> bool:
    """An ORM write names its model class, so a file without one cannot hold it (parsing is the scan's cost)."""
    return any(model in source for model in _MODELS)


def _orm_writes(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _ORM_WRITE
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in _MODELS
        ):
            return True
    return False


def test_the_caption_rows_are_written_by_the_one_store_only() -> None:
    writers = [
        name
        for name, source in _sources()
        if name != STORE
        and (_SQL_WRITE.search(source) or (_has_a_model(source) and _orm_writes(ast.parse(source))))
    ]
    assert writers == [], f'{writers} write video_captions or video_caption_text; use {STORE}'


def test_the_store_itself_is_seen_by_the_guard() -> None:
    source = (ROOT / STORE).read_text(encoding='utf-8')
    assert _SQL_WRITE.search(source)
    assert _orm_writes(ast.parse(source))


def test_only_the_one_parser_imports_webvtt() -> None:
    importers = []
    for name, source in _sources():
        if 'webvtt' not in source:  # an import spells the module
            continue
        for node in ast.walk(ast.parse(source)):
            modules = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or '']
                if isinstance(node, ast.ImportFrom) and not node.level
                else []
            )
            if any(m == 'webvtt' or m.startswith('webvtt.') for m in modules):
                importers.append(name)
    assert sorted(set(importers)) == [PARSER], importers
