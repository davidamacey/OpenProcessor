"""One subprocess runner for every docker call of the live harness: a failure shows what ran and why.

``subprocess.run(..., check=True, capture_output=True)`` raises ``CalledProcessError`` whose text
is only the command and the exit status; the captured stderr (``compose``'s own reason, such as
``port is already allocated`` or ``container ... is unhealthy``) stays on the exception object
and never reaches a pytest report. A timeout loses the partial output the same way. The two
errors below carry the command, the exit status and the tail of both streams in their message.
"""

from __future__ import annotations

import subprocess  # nosec B404 - drives the harness's own compose project
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


TAIL_CHARS = 3000


def _tail(text: str | bytes | None) -> str:
    if text is None:
        return ''
    if isinstance(text, bytes):
        text = text.decode(errors='replace')
    return text[-TAIL_CHARS:].rstrip()


def _detail(argv: Sequence[str], head: str, stdout: object, stderr: object) -> str:
    parts = [f'{head}: {" ".join(str(a) for a in argv)}']
    for name, text in (('stderr', stderr), ('stdout', stdout)):
        body = _tail(text if isinstance(text, bytes | str) else None)
        if body:
            parts.append(f'--- {name} (last {TAIL_CHARS} chars) ---\n{body}')
    return '\n'.join(parts)


class CallFailedError(subprocess.CalledProcessError):
    """A call that exited non-zero, with its command and both output tails in ``str()``."""

    def __str__(self) -> str:
        return _detail(self.cmd, f'exit status {self.returncode}', self.stdout, self.stderr)


class CallTimedOutError(subprocess.TimeoutExpired):
    """A call that ran past its bound, with its command and whatever it had printed."""

    def __str__(self) -> str:
        return _detail(self.cmd, f'timed out after {self.timeout:g} s', self.stdout, self.stderr)


def run_logged(
    argv: Sequence[str],
    *,
    timeout: float,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    stdin: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """``subprocess.run`` with captured text output, a bound, and failures that explain themselves."""
    try:
        return subprocess.run(  # nosec B603 - fixed argv, no shell
            list(argv),
            input=stdin,
            check=check,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        raise CallFailedError(exc.returncode, exc.cmd, exc.output, exc.stderr) from None
    except subprocess.TimeoutExpired as exc:
        raise CallTimedOutError(exc.cmd, exc.timeout, exc.output, exc.stderr) from None
