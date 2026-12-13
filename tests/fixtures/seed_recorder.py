"""Which repository files a seed recipe depended on, for the seed cache's key (plan 5.3, "The seed key").

While a recipe runs, the recorder notes (a) every repository file in which Python code started
(``sys.monitoring`` ``PY_START``, https://docs.python.org/3.12/library/sys.monitoring.html), (b) every
file opened (the ``open`` audit event, https://docs.python.org/3.12/library/audit_events.html: ``.sql``
and ``.json`` data) and (c) the repository modules the files of (a) import, one level deep, which finds
a constants-only module whose code never starts during the run. A cached seed is used again only when
every file on the list still has the content it had when the seed was built.
"""

from __future__ import annotations

import ast
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from types import CodeType, TracebackType

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_IDS = (3, 4)
"""``sys.monitoring`` tool ids 0, 1, 2 and 5 are the debugger, coverage, profiler and optimizer by
convention (https://docs.python.org/3.12/library/sys.monitoring.html#monitoring-event-tool-ids)."""
EXCLUDED_PARTS = frozenset(
    {'.venv', 'venv', 'site-packages', '.git', '.claude', 'node_modules', '__pycache__'}
)
HELPER_FOLDERS = ('tests', 'tests/db', 'tests/library', 'tests/storage')
"""Where a test helper imported by its bare name lives (``tests/conftest.py`` puts them on the path)."""


class RecorderUnavailableError(RuntimeError):
    """No ``sys.monitoring`` tool id is free for the recorder."""


@dataclass(frozen=True)
class FileRecord:
    """One recorded file: its path relative to the repository root, and what it was."""

    path: str
    size: int
    mtime_ns: int
    sha256: str

    def to_json(self) -> dict[str, Any]:
        return {
            'path': self.path,
            'size': self.size,
            'mtime_ns': self.mtime_ns,
            'sha256': self.sha256,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Self:
        return cls(data['path'], data['size'], data['mtime_ns'], data['sha256'])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_records(paths: Iterable[str], root: Path = REPO_ROOT) -> list[FileRecord]:
    """The records of ``paths`` (relative to ``root``), sorted by path."""
    records = []
    for rel in sorted(set(paths)):
        path = root / rel
        stat = path.stat()
        records.append(FileRecord(rel, stat.st_size, stat.st_mtime_ns, _sha256(path)))
    return records


def files_hash(records: Iterable[FileRecord]) -> str:
    """One digest over the sorted ``(path, sha256)`` pairs: the mtime and the order do not enter."""
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda r: r.path):
        digest.update(f'{record.path}\0{record.sha256}\n'.encode())
    return digest.hexdigest()


def files_unchanged(records: Iterable[FileRecord], root: Path = REPO_ROOT) -> bool:
    """Whether every recorded file still has its content. A file is read again only when its size or
    mtime moved."""
    for record in records:
        path = root / record.path
        try:
            stat = path.stat()
        except OSError:
            return False
        if stat.st_size == record.size and stat.st_mtime_ns == record.mtime_ns:
            continue
        if stat.st_size != record.size or _sha256(path) != record.sha256:
            return False
    return True


def _relative(path: str | os.PathLike[str], root: Path) -> str | None:
    """``path`` relative to ``root`` when it is a repository file worth recording, else ``None``."""
    try:
        resolved = Path(path).resolve()
        rel = resolved.relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    if EXCLUDED_PARTS.intersection(rel.parts) or not resolved.is_file():
        return None
    return rel.as_posix()


def _imported_files(source: Path, root: Path) -> Iterator[Path]:
    """The repository files the import statements of ``source`` name (one level, by syntax)."""
    try:
        tree = ast.parse(source.read_text(encoding='utf-8'))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return
    bases = [source.parent, root, *(root / folder for folder in HELPER_FOLDERS)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
            anchors = bases
        elif isinstance(node, ast.ImportFrom):
            anchors = bases
            if node.level:
                anchors = (
                    [source.parents[node.level - 1]] if node.level <= len(source.parents) else []
                )
            head = node.module or ''
            modules = [head] if head else []
            modules += [f'{head}.{alias.name}'.lstrip('.') for alias in node.names]
        else:
            continue
        for module in modules:
            parts = module.split('.')
            for base in anchors:
                target = base.joinpath(*parts)
                for candidate in (target.with_suffix('.py'), target / '__init__.py'):
                    if candidate.is_file():
                        yield candidate


class _State:
    """The one active recorder, and whether the audit hook (which cannot be removed) is installed."""

    active: Recorder | None = None
    audit_installed = False


def _audit(event: str, args: tuple[Any, ...]) -> None:
    recorder = _State.active
    if event != 'open' or recorder is None:
        return
    target = args[0]
    if isinstance(target, str | bytes | os.PathLike):
        recorder.opened.add(os.fsdecode(target))


class Recorder:
    """A context manager that records the files one piece of code depends on.

    One recorder is active at a time. ``files()`` is read after the block."""

    def __init__(self, root: Path = REPO_ROOT) -> None:
        self.root = root
        self.started: set[str] = set()
        self.opened: set[str] = set()
        self._tool: int | None = None

    def _on_start(self, code: CodeType, _offset: int) -> Any:
        self.started.add(code.co_filename)
        return (
            sys.monitoring.DISABLE
        )  # once per code object; ``restart_events`` re-arms the next run

    def __enter__(self) -> Self:
        for tool in TOOL_IDS:
            try:
                sys.monitoring.use_tool_id(tool, 'seed-recorder')
            except ValueError:
                continue
            self._tool = tool
            break
        else:
            msg = f'no sys.monitoring tool id of {TOOL_IDS} is free for the seed recorder'
            raise RecorderUnavailableError(msg)
        events = sys.monitoring.events
        sys.monitoring.register_callback(self._tool, events.PY_START, self._on_start)
        sys.monitoring.restart_events()
        sys.monitoring.set_events(self._tool, events.PY_START)
        if not _State.audit_installed:
            sys.addaudithook(_audit)
            _State.audit_installed = True
        _State.active = self
        return self

    def __exit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        _State.active = None
        tool = self._tool
        if tool is not None:
            sys.monitoring.set_events(tool, 0)
            sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, None)
            sys.monitoring.free_tool_id(tool)
            self._tool = None

    def files(self) -> list[FileRecord]:
        """Every repository file started, opened or imported one level from a started file."""
        found: set[str] = set()
        started: list[Path] = []
        for name in self.started | self.opened:
            rel = _relative(name, self.root)
            if rel is None:
                continue
            found.add(rel)
            if name in self.started:
                started.append(self.root / rel)
        for source in started:
            for imported in _imported_files(source, self.root):
                rel = _relative(imported, self.root)
                if rel is not None:
                    found.add(rel)
        return file_records(found, self.root)
