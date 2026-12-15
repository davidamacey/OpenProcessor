"""One streamed file digest and one tool runner: a second copy of either fails here.

``src/utils/http_download.py`` holds ``sha256_file`` and ``md5_file`` (``hashlib.file_digest``,
https://docs.python.org/3/library/hashlib.html#hashlib.file_digest); ``scripts/lib/ffmpeg_run.py`` holds
``run_tool``, the one bounded ``subprocess.run`` of the benchmark and dataset scripts. A script that needs
a different error type or flags wraps the shared function and keeps its own wrapper; it does not copy the
read loop or the ``subprocess`` call.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
TREES = ('src', 'scripts', 'export', 'tests', 'docker')
DIGEST_HOME = 'src/utils/http_download.py'
RUNNER_HOME = 'scripts/lib/ffmpeg_run.py'
#: Files that run alone inside an image that has no ``src`` package: they cannot import the shared digest.
ISOLATED = {
    'scripts/research/plates/train_plate_detector.py': 'mounted alone into the trainer image',
}
#: ``docker/`` side-car images do not all ship ``src/utils``; ``export/`` runs in the image that copies ``src/``.
ISOLATED_TREES = ('docker/',)


#: Only these words can start a copy, so a file without one is not parsed (the trees hold thousands of files).
NEEDLES = ('hashlib', 'md5', 'run_tool', 'run_ffmpeg')


@functools.cache
def _files() -> tuple[tuple[str, ast.Module], ...]:
    out = []
    for tree in TREES:
        for path in sorted((ROOT / tree).rglob('*.py')):
            text = path.read_text(encoding='utf-8')
            if any(word in text for word in NEEDLES):
                out.append((path.relative_to(ROOT).as_posix(), ast.parse(text)))
    return tuple(out)


def _calls(node: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def _attr(call: ast.Call) -> str:
    return call.func.attr if isinstance(call.func, ast.Attribute) else ''


def _is_digest_loop(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    calls = _calls(fn)
    streams = any(_attr(c) == 'file_digest' for c in calls)
    hand_rolled = (
        any(_attr(c) in {'sha256', 'md5'} and not c.args for c in calls)
        and any(_attr(c) == 'update' for c in calls)
        and any(_attr(c) == 'read' for c in calls)
        and not any(
            _attr(c) == 'write' for c in calls
        )  # hashing while copying is not a file digest
    )
    return streams or hand_rolled


def _functions(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def test_one_streamed_file_digest() -> None:
    copies = [
        f'{rel}:{fn.lineno} {fn.name}'
        for rel, tree in _files()
        if rel != DIGEST_HOME and rel not in ISOLATED and not rel.startswith(ISOLATED_TREES)
        for fn in _functions(tree)
        if _is_digest_loop(fn)
    ]
    assert not copies, f'use src.utils.http_download.sha256_file / md5_file, not a copy: {copies}'


def test_one_tool_runner() -> None:
    copies = [
        f'{rel}:{fn.lineno}'
        for rel, tree in _files()
        if rel != RUNNER_HOME
        for fn in _functions(tree)
        if fn.name == 'run_tool'
    ]
    assert not copies, f'scripts.lib.ffmpeg_run.run_tool is the one runner: {copies}'


def test_run_ffmpeg_wrappers_call_the_runner_not_subprocess() -> None:
    wrappers = [
        (rel, fn)
        for rel, tree in _files()
        if rel.startswith('scripts/')
        for fn in _functions(tree)
        if fn.name == 'run_ffmpeg'
    ]
    assert wrappers, 'the scripts keep their own error types around the shared runner'
    for rel, fn in wrappers:
        names = {c.func.id for c in _calls(fn) if isinstance(c.func, ast.Name)}
        subprocess_calls = [c for c in _calls(fn) if ast.unparse(c.func).startswith('subprocess.')]
        assert 'run_tool' in names, f'{rel}:{fn.lineno} does not call run_tool'
        assert not subprocess_calls, f'{rel}:{fn.lineno} calls subprocess itself'


def test_the_guard_sees_a_hand_rolled_digest() -> None:
    src = (
        'import hashlib\n'
        'def digest(path):\n'
        '    h = hashlib.sha256()\n'
        "    with path.open('rb') as f:\n"
        "        for b in iter(lambda: f.read(1024), b''):\n"
        '            h.update(b)\n'
        '    return h.hexdigest()\n'
    )
    (fn,) = _functions(ast.parse(src))
    assert _is_digest_loop(fn)
    (shared,) = _functions(
        ast.parse(
            "def d(p):\n    with p.open('rb') as f:\n        return hashlib.file_digest(f, 'sha256')\n"
        )
    )
    assert _is_digest_loop(shared)
    with pytest.raises(AssertionError):
        assert not _is_digest_loop(fn)
