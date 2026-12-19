"""The TensorRT engines the frame engine needs for one model, asked of the running engine.

``op-frame-engine engines needed`` is the one source of truth for which engines a model needs (family,
precisions, input shapes, batch sizes, whether the settings require them): the installer runs it as a command,
and the running engine answers the same lines for one model at ``GET /engines/needed?model=<name>`` on its
metrics port (``engine/crates/frame_engine/src/metrics.rs``). A job that places a model (the upload, the export
and the promote, on the export worker) asks here and hands the lines to ``export/trt/build_engines.py``, so it
never derives a shape or a precision itself.

HTTPX: https://www.python-httpx.org/advanced/timeouts/ (an explicit timeout on every request) and
https://www.python-httpx.org/exceptions/ (``httpx.HTTPError`` is the base of transport and status errors).
"""

from __future__ import annotations

from typing import Final

import httpx

from src.config.frame_engine import engines_needed_url


TIMEOUT_S: Final = 30.0
"""The engine reads one model's config and manifest from disk to answer."""


class EngineNeedsUnavailableError(Exception):
    """The frame engine did not say which engines the model needs (down, unreachable, or refused)."""


async def needed_lines(model: str) -> list[str]:
    """The request lines of ``model`` (empty: the settings use no TensorRT engine for it).

    Raises:
        EngineNeedsUnavailableError: The engine did not answer, or answered with an error (its sentence).
    """
    url = engines_needed_url()
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            response = await client.get(url, params={'model': model})
    except httpx.HTTPError as exc:
        raise EngineNeedsUnavailableError(
            f'the frame engine did not say which TensorRT engines {model} needs ({url}): {exc}'
        ) from exc
    if response.status_code != httpx.codes.OK:
        raise EngineNeedsUnavailableError(
            f'the frame engine refused to say which TensorRT engines {model} needs '
            f'(HTTP {response.status_code}): {response.text.strip()}'
        )
    return [line for line in response.text.splitlines() if line.strip()]
