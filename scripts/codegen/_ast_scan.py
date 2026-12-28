"""Shared helpers of the guards that read tracked Python files with ``ast`` (see ``_baseline.py``).

Parsing is what those guards spend their time on, so :func:`map_files` spreads it over a few worker
processes (https://docs.python.org/3/library/concurrent.futures.html#processpoolexecutor). The bound is
low on purpose: the hooks themselves run side by side (``priority`` in ``.pre-commit-config.yaml``).
"""

from __future__ import annotations

import ast
import functools
import multiprocessing
import os
import subprocess
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path


MAX_WORKERS = 8
#: Below this many items starting the workers costs more than it saves.
MIN_PARALLEL = 64


def worker_count() -> int:
    """How many processes a scan uses: two in a pytest-xdist worker, whose siblings may each run a scan of their own
    (https://pytest-xdist.readthedocs.io/en/stable/how-to.html, ``PYTEST_XDIST_WORKER``)."""
    limit = 2 if 'PYTEST_XDIST_WORKER' in os.environ else MAX_WORKERS
    return min(limit, os.cpu_count() or 1)


def map_files[Item, Result](func: Callable[[Item], Result], items: Sequence[Item]) -> list[Result]:
    """``[func(item) for item in items]``, in order, on :func:`worker_count` processes.

    ``func`` is a module-level function (or a ``functools.partial`` of one); an exception it raises is
    raised here.

    The workers come from a fork server, not from a fork of this process: the caller may have threads (a pytest-xdist
    worker does), and a forked child keeps every lock another thread held at that moment, so it can wait forever
    (https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods)."""
    workers = worker_count()
    if workers <= 1 or len(items) < MIN_PARALLEL:
        return [func(item) for item in items]
    context = multiprocessing.get_context('forkserver')
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return list(pool.map(func, items, chunksize=max(1, len(items) // (workers * 8))))


def _read_one[Result](
    repo_root: Path, func: Callable[[str, str], Result], rel: str
) -> Result | None:
    try:
        return func((repo_root / rel).read_text(encoding='utf-8'), rel)
    except (SyntaxError, UnicodeDecodeError, OSError):
        return None


def scan_sources[Result](
    repo_root: Path, rels: Sequence[str], func: Callable[[str, str], Result]
) -> list[tuple[str, Result | None]]:
    """``(rel, func(source, rel))`` for every file; ``None`` for one that cannot be read or parsed."""
    return list(
        zip(rels, map_files(functools.partial(_read_one, repo_root, func), rels), strict=True)
    )


def may_name(source: str, names: Iterable[str]) -> bool:
    """``False`` only when no identifier of the module can be one of ``names``, so a walk for them can be
    skipped. The parser NFKC-normalises identifiers (https://docs.python.org/3/reference/lexical_analysis.html#identifiers),
    so a non-ASCII source is normalised the same way before the text search."""
    if not source.isascii():
        source = unicodedata.normalize('NFKC', source)
    return any(name in source for name in names)


def tracked_files(repo_root: Path) -> list[str]:
    out = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', 'ls-files', '-z'], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout
    return [p for p in out.split('\0') if p]


def docstring_ids(tree: ast.AST) -> set[int]:
    """``id()`` of every docstring constant in the module."""
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                found.add(id(body[0].value))
    return found


def string_text(node: ast.expr) -> str | None:
    """The text of a string constant or an f-string (``{}`` for each formatted value)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return ''.join(
            part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else '{}'
            for part in node.values
        )
    return None


def import_origins(tree: ast.AST, module: str = '') -> dict[str, str]:
    """Local name -> dotted origin from the module's imports (also those under ``TYPE_CHECKING``).

    ``module`` is the dotted name of the file itself, to resolve relative imports."""
    names: dict[str, str] = {}
    package = module.split('.')[:-1] if module else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names[alias.asname or alias.name.split('.')[0]] = (
                    alias.name if alias.asname else alias.name.split('.')[0]
                )
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - node.level + 1] if node.level > 1 else package
                prefix = '.'.join([*base, *([node.module] if node.module else [])])
            else:
                prefix = node.module or ''
            if not prefix:
                continue
            for alias in node.names:
                names[alias.asname or alias.name] = f'{prefix}.{alias.name}'
    return names


def dotted(node: ast.expr, origins: dict[str, str]) -> str | None:
    """The dotted origin of ``name`` or ``name.a.b``, ``None`` for anything else."""
    attrs: list[str] = []
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in origins:
        return None
    return '.'.join([origins[node.id], *reversed(attrs)])
