"""Run a command-line tool (ffmpeg, ffprobe, exiftool) once, bounded, and read its version line.

The one subprocess call the benchmark and dataset scripts share for tools that print to stderr. A caller
keeps its own error type and its own flags; the product's argv builder is ``src/services/library/video/ffmpeg.py``.
"""

from __future__ import annotations

import subprocess  # nosec B404  fixed argument lists, no shell


def run_tool(
    argv: list[str], timeout_s: float, *, stdin_devnull: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run ``argv`` (no shell) and wait at most ``timeout_s``; the caller reads ``returncode``, ``stdout``
    and ``stderr``. ``TimeoutExpired`` and ``OSError`` are the caller's to catch."""
    return subprocess.run(  # nosec B603  fixed argument list, no shell
        argv,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
        stdin=subprocess.DEVNULL if stdin_devnull else None,
    )


def ffmpeg_version(binary: str, timeout_s: float = 30) -> str | None:
    """The first line of ``<binary> -version``, or ``None`` when the tool fails or prints nothing."""
    done = run_tool([binary, '-version'], timeout_s)
    return done.stdout.splitlines()[0] if done.returncode == 0 and done.stdout else None
