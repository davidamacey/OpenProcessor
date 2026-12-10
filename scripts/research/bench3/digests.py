"""Fill stack B's ``BENCH_DIGEST_B_*`` lines of ``config.env`` from ``docker buildx imagetools inspect`` output.

``up.sh digests`` inspects each published ``davidamacey/openprocessor-*:0.7.0`` repository and pipes the text of every
inspect into ``set``. The top-level ``Digest:`` line of that output is the digest of the image index (multi-platform
manifest list), which ``docker pull repo@sha256:...`` accepts. ``check`` lists the lines still empty.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


_DIGEST = re.compile(r'^Digest:\s+(sha256:[0-9a-f]{64})\s*$', re.M)
_VAR = re.compile(r'^BENCH_DIGEST_B_[A-Z_]+$')


class DigestError(ValueError):
    """An inspect text without a digest, or a config without the line to fill."""


def parse_digest(inspect_text: str) -> str:
    """The first ``Digest:`` line of ``docker buildx imagetools inspect`` output."""
    found = _DIGEST.search(inspect_text)
    if not found:
        raise DigestError('no "Digest: sha256:..." line in the inspect output')
    return found.group(1)


def fill(config_text: str, var: str, digest: str) -> str:
    """``config_text`` with the line ``var=...`` set to ``var=digest``."""
    if not _VAR.match(var):
        raise DigestError(f'{var} is not a BENCH_DIGEST_B_* variable')
    pattern = re.compile(rf'^{re.escape(var)}=.*$', re.M)
    if not pattern.search(config_text):
        raise DigestError(f'config has no line {var}=')
    return pattern.sub(f'{var}={digest}', config_text, count=1)


def empty_vars(config_text: str) -> list[str]:
    return re.findall(r'^(BENCH_DIGEST_B_[A-Z_]+)=\s*$', config_text, re.M)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('set', help='read inspect output on stdin, fill one variable')
    s.add_argument('--config', type=Path, required=True)
    s.add_argument('--var', required=True)
    c = sub.add_parser('check', help='exit 1 while a BENCH_DIGEST_B_* line is empty')
    c.add_argument('--config', type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'set':
            digest = parse_digest(sys.stdin.read())
            args.config.write_text(fill(args.config.read_text(), args.var, digest))
            print(f'{args.var}={digest}')
            return 0
        empty = empty_vars(args.config.read_text())
        for var in empty:
            print(f'{var} is empty', file=sys.stderr)
        return 1 if empty else 0
    except DigestError as exc:
        print(f'digests: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
