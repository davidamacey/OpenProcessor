"""Where the bed writes: always under the git-ignored ``artifacts_local/`` of the main checkout.

DeepStream figures never reach a tracked path (EULA section 3.I, plan 05 section 5.6), so every raw and
private output goes through :func:`require_private_dir`.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


class NotPrivatePathError(ValueError):
    """An output path that is not under an ``artifacts_local`` folder."""


def require_private_dir(path: Path) -> Path:
    """The resolved path, or an error when it has no ``artifacts_local`` component (it might be tracked)."""
    resolved = path.resolve()
    if 'artifacts_local' not in resolved.parts:
        raise NotPrivatePathError(
            f'{path} is not under artifacts_local/: raw and private rows never go to a tracked path'
        )
    return resolved


def main_checkout(cwd: Path) -> Path:
    """The main checkout's root, found from any worktree through ``git rev-parse --git-common-dir``."""
    done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
        ['git', '-C', str(cwd), 'rev-parse', '--git-common-dir'],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    common = Path(done.stdout.strip())
    if not common.is_absolute():
        common = cwd / common
    return common.resolve().parent


def default_out(date: str, cwd: Path | None = None) -> Path:
    """``<main checkout>/artifacts_local/native_runtime/bench3/<date>``."""
    return main_checkout(cwd or Path.cwd()) / 'artifacts_local' / 'native_runtime' / 'bench3' / date
