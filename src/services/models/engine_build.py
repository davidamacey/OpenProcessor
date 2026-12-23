"""Build the TensorRT engines of a model a person placed, with the script that builds the product's engines.

Owner decision (18 Dec 2026): a model a person promotes or uploads gets its TensorRT engines through the same
path as the models the product ships, so it runs at TensorRT speed. That path is two steps, and this module only
joins them for one model:

1. which engines the model needs: the running frame engine's answer (``src/clients/engine_needs.py``, the lines
   ``op-frame-engine engines needed`` prints; none when the settings run the model's family on ``rust``);
2. ``export/trt/build_engines.py --needed -`` in its own process, the script the installer's ``engines`` group
   and ``./openprocessor models engines`` run. It builds each engine from the checkpoint kept beside the model's
   weights (``model_folder.keep_source``) on the card the process sees: compose gives ``model-export-worker`` the
   frame engine's card (``FRAME_ENGINE_GPU_ID``), as it gives ``engine-build``, because an engine is tuned for the
   card it is built on (TensorRT "Optimizing TensorRT Performance": the timing cache and the tactics are
   specific to the device).

The script exits 1 when an engine the settings require (``"required": true``, the family set to ``tensorrt``)
failed; a failure of an engine ``auto`` only prefers is a ``failed`` line with the reason, and the frame engine
serves that model on ``rust``. The caller turns the first into a refusal and shows the second.
"""

from __future__ import annotations

import contextlib
import json
import re
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from src.clients import engine_needs
from src.services.models import convert_run


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

BUILD_SCRIPT = convert_run.EXPORT_DIR / 'trt' / 'build_engines.py'
FAILED = 'failed'
#: The line the script logs as it starts an engine: ``engine 1 of 2 <model>: building fp16``.
_STARTED = re.compile(r'\bengine (\d+) of (\d+) \S+: building (\w+)$')


class EngineBuildFailedError(Exception):
    """An engine the settings require could not be built, or the build crashed; the message says which and why."""


@dataclass(frozen=True)
class EngineBuild:
    """The status line ``build_engines.py`` wrote for each engine of the model (empty: none is needed)."""

    statuses: tuple[dict[str, str], ...] = ()

    @property
    def message(self) -> str | None:
        """What a person reads when an engine was not built (the frame engine then serves the model on
        ``rust``), else ``None``."""
        failed = [s for s in self.statuses if s.get('status') == FAILED]
        if not failed:
            return None
        return (
            'no TensorRT engine was built, so the frame engine serves the model on rust: '
            + '; '.join(f'{s.get("precision")}: {s.get("reason")}' for s in failed)
        )


@dataclass(frozen=True)
class EngineStarted:
    """The build of engine ``number`` of ``total`` (counted from 1) has started."""

    number: int
    total: int
    precision: str


def started(line: str) -> EngineStarted | None:
    """What a printed line of the script says about an engine that starts, else ``None``."""
    found = _STARTED.search(line)
    return None if found is None else EngineStarted(int(found[1]), int(found[2]), found[3])


class EngineBuilder(Protocol):
    """Builds the engines of the model ``name`` placed in ``models_dir``; ``None`` when ``cancelled()``
    stopped it (:func:`build_model_engines`, or a test's fake)."""

    async def __call__(
        self, name: str, models_dir: Path, *, cancelled: Callable[[], bool] | None = None
    ) -> EngineBuild | None: ...


def status_lines(lines: Sequence[str]) -> tuple[dict[str, str], ...]:
    """The JSON status lines among ``lines`` (the script's stdout comes after its log)."""
    out = []
    for line in lines:
        if not line.startswith('{'):
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict) and 'status' in parsed:
            out.append({str(k): str(v) for k, v in parsed.items()})
    return tuple(out)


def build_command(models_dir: Path) -> list[str]:
    """The build of the request lines on stdin into ``models_dir``, as the installer's ``engines`` group runs it
    (without ``--prune``: a new version has no engine to replace)."""
    return [sys.executable, str(BUILD_SCRIPT), '--needed', '-', '--models-dir', str(models_dir)]


async def build_model_engines(
    name: str,
    models_dir: Path,
    *,
    cancelled: Callable[[], bool] | None = None,
    card: Callable[[], AbstractAsyncContextManager[bool | None]] = contextlib.nullcontext,
    on_engine: Callable[[EngineStarted], Awaitable[None]] | None = None,
) -> EngineBuild | None:
    """Build the engines the frame engine needs for the model ``name`` placed in ``models_dir``.

    ``card`` is held around the build, and only when there is an engine to build; it yields True when
    the job was cancelled while waiting for the card. ``on_engine`` is told as each engine starts.

    Returns:
        The status line of each engine (none when the settings need none), or ``None`` when cancelled.

    Raises:
        EngineNeedsUnavailableError: The frame engine did not say which engines the model needs.
        EngineBuildFailedError: An engine the settings require failed, or the build crashed.
    """

    async def on_line(line: str) -> None:
        engine = started(line)
        if engine is not None and on_engine is not None:
            await on_engine(engine)

    lines = await engine_needs.needed_lines(name)
    if not lines:
        return EngineBuild()
    async with card() as cancelled_waiting:
        if cancelled_waiting or (cancelled is not None and cancelled()):
            return None
        result = await convert_run.run_convert(
            build_command(models_dir),
            cancelled=cancelled,
            stdin='\n'.join(lines) + '\n',
            on_line=on_line,
        )
    if result.cancelled:
        return None
    statuses = status_lines(result.tail)
    if result.returncode != 0:
        failed = [s for s in statuses if s.get('status') == FAILED]
        detail = (
            '; '.join(f'{s.get("precision")}: {s.get("reason")}' for s in failed)
            if failed
            else '\n'.join(result.tail)
        )
        raise EngineBuildFailedError(
            f'the TensorRT engine of {name} could not be built (exit {result.returncode}): {detail}'
        )
    return EngineBuild(statuses)
