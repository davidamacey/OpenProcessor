"""The ``--check`` / write command line of a generator that renders one committed case file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable


def run(
    argv: list[str] | None, *, doc: str | None, script: str, out: Path, render: Callable[[], str]
) -> int:
    """Write ``render()`` to ``out``, or with ``--check`` compare and answer 1 when it differs."""
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument('--check', action='store_true', help='compare with the committed file')
    parser.add_argument('--out', type=Path, default=out)
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        if not args.out.is_file() or args.out.read_text(encoding='utf-8') != text:
            sys.stderr.write(f'{args.out} is stale: run {script}\n')
            return 1
        return 0
    args.out.write_text(text, encoding='utf-8')
    sys.stdout.write(f'wrote {args.out} ({len(text)} bytes)\n')
    return 0
