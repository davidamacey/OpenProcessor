"""A throwaway checkout the Makefile can run in: the pieces its compose file list reads, linked from the real tree."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def make_tree(root: Path, env: str = '') -> Path:
    """``root`` gets the Makefile and base compose file (copies), links to ``scripts``, ``deploy`` and
    ``src``'s absence on purpose (no ``src/main.py`` means not a dev checkout), and a ``.env`` with ``env``."""
    for name in ('Makefile', 'docker-compose.yml'):
        (root / name).write_text((REPO_ROOT / name).read_text())
    for name in ('scripts', 'deploy'):
        (root / name).symlink_to(REPO_ROOT / name)
    (root / '.env').write_text(env)
    return root


def dry_run(cwd: Path, *args: str, env: dict[str, str] | None = None) -> str:
    done = subprocess.run(
        ['make', '-n', '-s', *args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env=None if env is None else {**os.environ, **env},
    )
    assert done.returncode == 0, done.stderr
    return done.stdout
