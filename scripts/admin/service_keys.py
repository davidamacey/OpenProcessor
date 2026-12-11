"""``python -m scripts.admin.service_keys``: make or rotate the API keys of the services that call the API.

Run inside the API image (the database is reachable there, the host has no credentials) with the folder
that holds ``secrets/service_keys`` mounted writable at ``--out-dir``; ``./openprocessor user service-keys``
wires that. For each service of ``SERVICE_KEY_SCOPES`` it keeps a key whose file holds a live key with the
right scopes, and makes a new key (revoking every earlier live key of that service) when the file is missing, stale or
``--rotate`` is given. Each file is written at mode 0600 through a temporary file and an atomic rename, so a
service never reads half a key. The key is written to the file and nowhere else: it is not printed.

Exit status 0 when every service has a live key, 2 for a bad argument, 1 when a key could not be written.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from src.db.engine import run_with_engine
from src.services.accounts import service_keys
from src.services.projects.script_binding import bind_script_actor


DEFAULT_OUT_DIR = Path('secrets/service_keys')
FILE_MODE = 0o600
DIR_MODE = 0o700


def write_secret(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` at mode 0600, replacing it atomically."""
    path.parent.mkdir(mode=DIR_MODE, parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
    try:
        with os.fdopen(descriptor, 'w', encoding='ascii') as handle:
            handle.write(text + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _existing(path: Path) -> str | None:
    try:
        return path.read_text(encoding='ascii').strip() or None
    except (OSError, UnicodeDecodeError):
        return None


async def ensure(out_dir: Path, names: list[str], *, rotate: bool) -> dict[str, str]:
    """Bring each named service's file to a live key; answers ``name -> kept | made | rotated``."""
    outcome: dict[str, str] = {}
    for name in names:
        path = out_dir / name
        held = _existing(path)
        if not rotate and await service_keys.is_current(name, held):
            outcome[name] = 'kept'
            continue
        issued = await service_keys.issue(name)
        write_secret(path, issued.raw)
        outcome[name] = 'rotated' if issued.replaced else 'made'
    return outcome


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--out-dir', type=Path, default=DEFAULT_OUT_DIR, help='where the key files go'
    )
    parser.add_argument(
        '--rotate', action='store_true', help='make new keys even where the file is live'
    )
    parser.add_argument(
        '--service',
        action='append',
        choices=sorted(service_keys.SERVICE_KEY_SCOPES),
        help='only this service (repeatable); default every service',
    )
    args = parser.parse_args(argv)
    names = args.service or sorted(service_keys.SERVICE_KEY_SCOPES)
    bind_script_actor('admin service keys')
    try:
        outcome = asyncio.run(
            run_with_engine(
                ensure(args.out_dir, names, rotate=args.rotate),
                'op-admin-service-keys',
                one_shot=True,
            )
        )
    except OSError as exc:
        print(f'service keys: cannot write under {args.out_dir}: {exc}', file=sys.stderr)
        return 1
    for name, what in outcome.items():
        print(f'{name}: {what}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
