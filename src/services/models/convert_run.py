"""Run the converter of an upload, an export or a promote, and its engine build, in a process of their own.

The weights are converted by ``python -m weights.yolo convert`` (``export/weights/yolo.py``) in the
export image, the one image that carries PyTorch and Ultralytics, and the model's TensorRT engines are
built by ``export/trt/build_engines.py`` (``engine_build.py``). Each runs as a subprocess, so those
libraries never touch the job worker's process state, and a cancelled job can stop it.
"""

from __future__ import annotations

import asyncio
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.config.env import child_env


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

APP_DIR = Path(__file__).resolve().parents[3]
EXPORT_DIR = APP_DIR / 'export'
TAIL_LINES = 20
READ_LIMIT = 16 * 1024 * 1024  # a conversion prints progress bars as one very long "line"
POLL_S = 2.0
#: What the converter prints on its own refusal (a model it cannot convert or whose numbers differ).
REFUSAL_MARK = 'FAILED:'


@dataclass(frozen=True)
class ConvertResult:
    """How a conversion ended: its exit code, the last lines it printed and whether it was stopped."""

    returncode: int
    tail: list[str]
    cancelled: bool = False

    @property
    def refusal(self) -> str | None:
        """The converter's own reason when it refused the model, else ``None`` (a crash)."""
        for line in reversed(self.tail):
            if line.startswith(REFUSAL_MARK):
                return line.removeprefix(REFUSAL_MARK).strip()
        return None


def convert_command(
    source: Path,
    out_dir: Path,
    *,
    name: str,
    version: int,
    source_url: str,
    check_images: Path | None = None,
) -> list[str]:
    """The conversion subprocess of one model: convert, then verify against its source (on the photos of
    ``check_images`` when given, else the public ones)."""
    cmd = [
        sys.executable,
        '-m',
        'weights.yolo',
        'convert',
        str(source),
        '--out',
        str(out_dir),
        '--name',
        name,
        '--version',
        str(version),
        '--source-url',
        source_url,
    ]
    return [*cmd, '--check-images', str(check_images)] if check_images else cmd


async def run_convert(
    cmd: list[str],
    *,
    cancelled: Callable[[], bool] | None = None,
    stdin: str | None = None,
    on_line: Callable[[str], Awaitable[None]] | None = None,
) -> ConvertResult:
    """Run ``cmd`` from ``export/`` with the repository root on ``PYTHONPATH``, as the converter's
    docstring says, with ``stdin`` as its input (none when ``None``) and each printed line given to ``on_line``; stop it when ``cancelled()``
    turns true (checked every ``POLL_S`` seconds and on each printed line). A cancelled job, or the
    kind's time limit, never leaves it running."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=None if stdin is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=EXPORT_DIR,
        env=child_env(PYTHONPATH=str(APP_DIR)),
        limit=READ_LIMIT,
    )
    assert proc.stdout is not None  # PIPE was requested above
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    stopped = False
    try:
        if stdin is not None:
            assert proc.stdin is not None  # PIPE was requested above
            proc.stdin.write(stdin.encode())
            await proc.stdin.drain()
            proc.stdin.close()
        while True:
            try:
                raw = await asyncio.wait_for(proc.stdout.readline(), POLL_S)
            except TimeoutError:
                raw = None
            else:
                if not raw:
                    break
                tail.append(raw.decode(errors='replace').rstrip())
                if on_line is not None:
                    await on_line(tail[-1])
            if cancelled is not None and cancelled():
                stopped = True
                break
        returncode = -1 if stopped else await proc.wait()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    return ConvertResult(returncode, list(tail), stopped)
