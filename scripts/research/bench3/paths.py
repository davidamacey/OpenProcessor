"""Where the bed writes: always under the git-ignored ``artifacts_local/`` of the main checkout.

DeepStream figures never reach a tracked path (EULA section 3.I, plan 05 section 5.6), so every raw and
private output goes through :func:`require_private_dir`.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


class NotPrivatePathError(ValueError):
    """An output path that is not under an ``artifacts_local`` folder."""


def _git_says_tracked_area(resolved: Path) -> bool:
    """True when ``resolved`` is inside a git checkout and git does not ignore it (``git check-ignore -q``: exit 1).

    Exit 0 means ignored and 128 means no repository, both fine: the folder name alone is not the guarantee, an
    ``artifacts_local`` folder that nobody ignored would be committed with the next ``git add``.
    """
    probe = resolved
    while not probe.exists():
        probe = probe.parent
    done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
        [
            'git',
            '-C',
            str(probe if probe.is_dir() else probe.parent),
            'check-ignore',
            '-q',
            str(resolved),
        ],
        capture_output=True,
        timeout=30,
        check=False,
    )
    return done.returncode == 1


def require_private_dir(path: Path) -> Path:
    """The resolved path, or an error when it has no ``artifacts_local`` component or git would track it."""
    resolved = path.resolve()
    if 'artifacts_local' not in resolved.parts:
        raise NotPrivatePathError(
            f'{path} is not under artifacts_local/: raw and private rows never go to a tracked path'
        )
    if _git_says_tracked_area(resolved):
        raise NotPrivatePathError(f'{path} is inside a git checkout and is not git-ignored')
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
