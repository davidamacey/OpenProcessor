"""The TensorRT engines the frame engine needs for one model, asked of the running engine.

``op-frame-engine engines needed`` is the one source of truth for which engines a model needs (family,
precisions, input shapes, batch sizes, whether the settings require them): the installer runs it as a command,
and the running engine answers the same lines for one model at ``GET /engines/needed?model=<name>`` on its
metrics port (``engine/crates/frame_engine/src/metrics.rs``). A job that places a model (the upload, the export
and the promote, on the export worker) asks here and hands the lines to ``export/trt/build_engines.py``, so it
never derives a shape or a precision itself. The model catalog asks the same question
(:func:`engine_required`): a model with no TensorRT form (a segmentation model, a landmark model, a text tower) runs on
the ``rust`` executor under every setting, and only the engine knows which models those are.

HTTPX: https://www.python-httpx.org/advanced/timeouts/ (an explicit timeout on every request) and
https://www.python-httpx.org/exceptions/ (``httpx.HTTPError`` is the base of transport and status errors).
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Final

import httpx

from src.config.frame_engine import engines_needed_url
from src.core.logging import get_logger


if TYPE_CHECKING:
    from collections.abc import Iterable


logger = get_logger(__name__)


TIMEOUT_S: Final = 30.0
"""The engine reads one model's config and manifest from disk to answer."""
PAGE_TIMEOUT_S: Final = 5.0
"""The time all the questions of one page may take together."""


class EngineNeedsUnavailableError(Exception):
    """The frame engine did not say which engines the model needs (down, unreachable, or refused)."""


async def _ask(client: httpx.AsyncClient, model: str) -> list[str]:
    url = engines_needed_url()
    try:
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


async def needed_lines(model: str) -> list[str]:
    """The request lines of ``model`` (empty: the settings use no TensorRT engine for it).

    Raises:
        EngineNeedsUnavailableError: The engine did not answer, or answered with an error (its sentence).
    """
    async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
        return await _ask(client, model)


async def engine_required(models: Iterable[str]) -> dict[str, bool]:
    """Whether the frame engine refuses each model without a TensorRT engine of its own. A model it did not
    answer for within ``PAGE_TIMEOUT_S`` is left out: not known, never "none required"."""
    out: dict[str, bool] = {}
    try:
        async with (
            asyncio.timeout(PAGE_TIMEOUT_S),
            httpx.AsyncClient(timeout=PAGE_TIMEOUT_S) as client,
        ):
            for model in models:
                try:
                    lines = await _ask(client, model)
                    out[model] = any(json.loads(line)['required'] for line in lines)
                except (EngineNeedsUnavailableError, ValueError, KeyError) as exc:
                    logger.warning('engine_needs_unknown', model=model, error=str(exc))
    except TimeoutError:
        logger.warning('engine_needs_timed_out', answered=len(out))
    return out
