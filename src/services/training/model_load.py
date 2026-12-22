"""Engine control calls used by the YOLO26 promoter: warm-up inference, model load and unload.

A promoted model is loaded, warmed and unloaded through the frame engine's repository API and tensor
``ModelInfer`` (:class:`~src.clients.engine_control.EngineControl`).

Split out of ``model_promote.py``. :class:`ModelLoadControl` is mixed
into :class:`~src.services.training.model_promote.ModelPromoter`, which
supplies the attribute declared below.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import numpy as np

from src.clients.engine_control import EngineControl, EngineControlError
from src.core.logging import get_logger
from src.services.models import residency
from src.services.training.promote_errors import TritonLoadError
from src.services.training.unload_marker import set_explicitly_unloaded


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path


logger = get_logger(__name__)


class ModelLoadControl:
    """Warm-up, load and unload requests against the engine."""

    triton_models_dir: Path

    async def _warm_up(
        self,
        triton_name: str,
        input_size: int,
        max_batch_size: int,
        on_phase: Callable[[str], Awaitable[None]] | None = None,
    ) -> bool:
        """Throwaway inferences (blank images) at batch 1 and ``max_batch_size`` once the model
        is loaded, so the first real request, single or batched, does not pay the
        engine's first-run setup. Best-effort: ``False`` unless every warm-up succeeded; the
        promote itself is already complete."""
        if on_phase:
            await on_phase('warming')
        control = EngineControl()
        for batch in sorted({1, max_batch_size}):
            blank = np.zeros((batch, 3, input_size, input_size), dtype=np.uint8)
            try:
                await control.infer(triton_name, {'images': blank}, ['output0'])
            except EngineControlError as exc:
                logger.warning(
                    'train_promote_warm_up_failed',
                    triton_name=triton_name,
                    batch=batch,
                    error=str(exc),
                )
                return False
        return True

    async def _trigger_load(self, triton_name: str, *, clear_marker: bool = True) -> bool:
        """Load the model on the engine (``RepositoryModelLoad``).

        The engine refuses a load of a loaded model, so a READY one is unloaded first (a re-promote
        adds a version beside the one served). A refusal of the model itself is a 502; a transport
        failure is soft (returns False, so the API caller can surface the on-disk paths even if the
        engine is down: a follow-up manual ``model load`` will pick up the files just written). The
        model must be READY afterwards.

        A successful load clears the model's unload marker, a write to the model repo. The
        periodic reload runs where the repo is mounted read-only and only loads models that have
        no marker, so it passes ``clear_marker=False`` and writes nothing.
        """
        loaded = await self._load_on_engine(triton_name)
        if loaded and clear_marker:
            await asyncio.to_thread(
                set_explicitly_unloaded, self.triton_models_dir / triton_name, False
            )
        return loaded

    async def _load_on_engine(self, name: str) -> bool:
        control = EngineControl()
        try:
            if await control.is_ready(name):
                await control.unload(name)
            await residency.prepare([name])
            if not await control.is_ready(name):
                raise TritonLoadError(
                    f'the engine loaded {name!r} but does not serve it', status_code=502
                )
        except EngineControlError as exc:
            if exc.refused:
                logger.error('train_promote_engine_load_refused', triton_name=name, error=str(exc))
                raise TritonLoadError(
                    f'the engine refused load for {name!r}: {exc}', status_code=502
                ) from exc
            logger.warning(
                'train_promote_engine_load_unreachable', triton_name=name, error=str(exc)
            )
            return False
        return True

    async def _trigger_unload(self, triton_name: str) -> bool:
        """Unload the model from the engine.

        Unlike :meth:`_trigger_load`, a connection failure here returns
        False (not a soft-pass) — see :class:`TritonUnloadError`'s
        docstring for why the caller must treat that as fatal rather than
        proceeding to delete files anyway.
        """
        try:
            await EngineControl().unload(triton_name)
        except EngineControlError as exc:
            logger.warning('train_unload_engine_failed', triton_name=triton_name, error=str(exc))
            return False
        return True
