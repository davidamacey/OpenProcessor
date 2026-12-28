"""The text of the vision golden files and their ``--check`` / write command line.

The files are read by the Rust tests of the engine's vision service and by people: one value per
line for objects, one line per list of numbers, and every invisible character of a string written
as an escape.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import _contract_runtime


if TYPE_CHECKING:
    from collections.abc import Callable


_SCALARS = (str, int, float, bool, type(None))


def _visible(char: str) -> str:
    """``char`` as it stands, or its JSON escape when a reader could not see it (controls, format
    characters, separators other than the space)."""
    if char != ' ' and unicodedata.category(char)[0] in 'CZ':
        return json.dumps(char)[1:-1]
    return char


def _scalar(value: Any) -> str:
    if isinstance(value, float) and not math.isfinite(value):
        msg = f'{value!r} is not JSON: write it as null'
        raise ValueError(msg)
    if isinstance(value, str):
        return ''.join(_visible(c) for c in json.dumps(value, ensure_ascii=False))
    return json.dumps(value)


def _render(value: Any, depth: int) -> str:
    pad, end = ' ' * (depth + 1), ' ' * depth
    if isinstance(value, dict):
        rows = [f'{pad}{_scalar(k)}: {_render(v, depth + 1)}' for k, v in value.items()]
        return '{\n' + ',\n'.join(rows) + f'\n{end}}}' if rows else '{}'
    if isinstance(value, (list, tuple)):
        if all(isinstance(v, _SCALARS) for v in value):
            return '[' + ', '.join(_scalar(v) for v in value) + ']'
        rows = [pad + _render(v, depth + 1) for v in value]
        return '[\n' + ',\n'.join(rows) + f'\n{end}]'
    return _scalar(value)


def render_json(document: dict[str, Any]) -> str:
    """The file's text for ``document``: keys in the order given, a final newline."""
    return _render(document, 0) + '\n'


def _stale(out: Path, rendered: str | dict[str, str]) -> list[Path]:
    """The files that differ from what is rendered, and the JSON files of the folder that nothing
    renders any more."""
    files = (
        {out: rendered}
        if isinstance(rendered, str)
        else {out / name: text for name, text in rendered.items()}
    )
    stale = [
        path
        for path, text in files.items()
        if not path.is_file() or path.read_text(encoding='utf-8') != text
    ]
    if isinstance(rendered, dict):
        stale += sorted(set(out.glob('*.json')) - set(files))
    return stale


def run(
    argv: list[str] | None,
    *,
    doc: str | None,
    script: Path,
    out: Path,
    render: Callable[[], str | dict[str, str]],
    sandbox: bool,
) -> int:
    """Write ``render()`` to ``out`` (a file for one text, a folder for named texts), or with
    ``--check`` compare and answer 1 when it differs.

    With ``sandbox`` the generator runs again in a clean environment, so a shell's model settings
    never reach a committed file (:mod:`_contract_runtime`).
    """
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument('--check', action='store_true', help='compare with the committed file')
    parser.add_argument('--out', type=Path, default=out)
    args = parser.parse_args(argv)
    target: Path = args.out.resolve()
    if sandbox and not _contract_runtime.in_sandbox():
        child = ['--out', str(target)] + (['--check'] if args.check else [])
        return int(_contract_runtime.reexec(script.resolve(), child))
    rendered = render()
    name = script.resolve().relative_to(_contract_runtime.REPO_ROOT).as_posix()
    if args.check:
        stale = _stale(target, rendered)
        for path in stale:
            sys.stderr.write(f'{path} is stale: run {name}\n')
        return 1 if stale else 0
    if isinstance(rendered, str):
        files = {target: rendered}
    else:
        target.mkdir(parents=True, exist_ok=True)
        files = {target / file: text for file, text in rendered.items()}
        for path in set(target.glob('*.json')) - set(files):
            path.unlink()
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        sys.stdout.write(f'wrote {path} ({len(text.encode())} bytes)\n')
    return 0
