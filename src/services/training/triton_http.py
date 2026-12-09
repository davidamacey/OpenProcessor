"""Model-server control calls used by the YOLO26 promoter: warm-up inference, model load and unload.

A model of a native family (``OP_FRAME_ENGINE_NATIVE_FAMILIES``, decided per model by
:func:`src.clients.model_server.server_for`) is loaded, warmed and unloaded through the frame
engine's repository API and tensor ``ModelInfer`` (:class:`~src.clients.engine_control.EngineControl`);
every other model through Triton's HTTP API.

Split out of ``triton_promote.py``. :class:`TritonHttpControl` is mixed
into :class:`~src.services.training.triton_promote.TritonPromoter`, which
supplies the three attributes declared below.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import httpx
import numpy as np

from src.clients.engine_control import EngineControl, EngineControlError
from src.clients.model_server import ModelFamilyError, ModelServer, server_for
from src.core.logging import get_logger
from src.services.models.triton_control import ModelReloadError, load_model_safely
from src.services.training.promote_errors import TritonLoadError
from src.services.training.triton_repo import set_explicitly_unloaded


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path


logger = get_logger(__name__)


def _on_engine(name: str, *, unreadable: bool) -> bool:
    """Whether the engine holds ``name``. A ``model.json`` that cannot be read is the engine's when
    ``unreadable`` (an unload must reach it), else a refusal."""
    try:
        return server_for(name) is ModelServer.ENGINE
    except ModelFamilyError as exc:
        if unreadable:
            return True
        msg = f'cannot tell which server holds {name!r}: {exc}'
        raise TritonLoadError(msg, status_code=502) from exc


class TritonHttpControl:
    """Warm-up, load and unload requests against the server that holds the model."""

    triton_models_dir: Path
    triton_http_url: str
    http_timeout: float

    async def _warm_up(
        self,
        triton_name: str,
        input_size: int,
        max_batch_size: int,
        on_phase: Callable[[str], Awaitable[None]] | None = None,
    ) -> bool:
        """Throwaway inferences (blank images) at batch 1 and ``max_batch_size`` once the plan
        is loaded, so the first real request, single or dynamically batched, does not pay the
        engine's first-run setup. Best-effort: ``False`` unless every warm-up succeeded; the
        promote itself is already complete."""
        if on_phase:
            await on_phase('warming')
        if _on_engine(triton_name, unreadable=False):
            return await self._warm_up_engine(triton_name, input_size, max_batch_size)
        url = f'{self.triton_http_url}/v2/models/{triton_name}/infer'
        for batch in sorted({1, max_batch_size}):
            body = {
                'inputs': [
                    {
                        'name': 'images',
                        'shape': [batch, 3, input_size, input_size],
                        'datatype': 'UINT8',
                        # ints keep the JSON body ~2.5x smaller than 0.0
                        'data': [0] * (batch * 3 * input_size * input_size),
                    }
                ]
            }
            try:
                async with httpx.AsyncClient(timeout=self.http_timeout) as client:
                    resp = await client.post(url, json=body)
            except httpx.HTTPError as exc:
                logger.warning(
                    'train_promote_warm_up_unreachable',
                    triton_name=triton_name,
                    batch=batch,
                    error=str(exc),
                )
                return False
            if resp.status_code != 200:
                logger.warning(
                    'train_promote_warm_up_failed',
                    triton_name=triton_name,
                    batch=batch,
                    status=resp.status_code,
                    body=resp.text[:300],
                )
                return False
        return True

    async def _warm_up_engine(self, name: str, input_size: int, max_batch_size: int) -> bool:
        control = EngineControl()
        for batch in sorted({1, max_batch_size}):
            blank = np.zeros((batch, 3, input_size, input_size), dtype=np.uint8)
            try:
                await control.infer(name, {'images': blank}, ['output0'])
            except EngineControlError as exc:
                logger.warning(
                    'train_promote_warm_up_failed', triton_name=name, batch=batch, error=str(exc)
                )
                return False
        return True

    async def _trigger_load(self, triton_name: str, *, clear_marker: bool = True) -> bool:
        """Load the model on the server that holds it (Triton: ``POST /v2/repository/models/<name>/load``;
        the engine: ``RepositoryModelLoad``).

        Returns True once it is loaded, False on non-fatal errors (so the API
        caller can surface the on-disk paths even if the server's polling
        isn't enabled — a follow-up manual ``model load`` will pick up
        the files we just wrote).

        A successful load clears the model's unload marker, a write to the model repo. The
        periodic reload runs where the repo is mounted read-only and only loads models that have
        no marker, so it passes ``clear_marker=False`` and writes nothing.
        """
        if _on_engine(triton_name, unreadable=False):
            loaded = await self._load_on_engine(triton_name)
        else:
            loaded = await self._load_on_triton(triton_name)
        if loaded and clear_marker:
            await asyncio.to_thread(
                set_explicitly_unloaded, self.triton_models_dir / triton_name, False
            )
        return loaded

    async def _load_on_engine(self, name: str) -> bool:
        """The engine refuses a load of a loaded model, so a READY one is unloaded first (a re-promote
        adds a version beside the one served). A refusal of the model itself is a 502; a transport
        failure is soft. The model must be READY afterwards."""
        control = EngineControl()
        try:
            if await control.is_ready(name):
                await control.unload(name)
            await control.load(name)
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

    async def _load_on_triton(self, triton_name: str) -> bool:
        try:
            async with httpx.AsyncClient(timeout=self.http_timeout) as client:
                resp = await load_model_safely(client, self.triton_http_url, triton_name)
        except (httpx.HTTPError, ModelReloadError) as exc:
            logger.warning(
                'train_promote_triton_load_unreachable',
                triton_name=triton_name,
                error=str(exc),
            )
            return False
        if resp.status_code == 200:
            return True
        logger.error(
            'train_promote_triton_load_failed',
            triton_name=triton_name,
            status=resp.status_code,
            body=resp.text[:500],
        )
        # 4xx is a load-config error worth surfacing; 5xx may be transient.
        if 400 <= resp.status_code < 500:
            raise TritonLoadError(
                f'triton refused load for {triton_name!r}: {resp.status_code} {resp.text[:200]}',
                status_code=502,
            )
        return False

    async def _trigger_unload(self, triton_name: str) -> bool:
        """Unload the model from the server that holds it.

        Unlike :meth:`_trigger_load`, a connection failure here returns
        False (not a soft-pass) — see :class:`TritonUnloadError`'s
        docstring for why the caller must treat that as fatal rather than
        proceeding to delete files anyway.
        """
        if _on_engine(triton_name, unreadable=True):
            try:
                await EngineControl().unload(triton_name)
            except EngineControlError as exc:
                logger.warning(
                    'train_unload_engine_failed', triton_name=triton_name, error=str(exc)
                )
                return False
            return True
        url = f'{self.triton_http_url}/v2/repository/models/{triton_name}/unload'
        try:
            async with httpx.AsyncClient(timeout=self.http_timeout) as client:
                resp = await client.post(url)
        except httpx.HTTPError as exc:
            logger.warning(
                'train_unload_triton_unreachable',
                triton_name=triton_name,
                error=str(exc),
            )
            return False
        if resp.status_code == 200:
            return True
        logger.error(
            'train_unload_triton_failed',
            triton_name=triton_name,
            status=resp.status_code,
            body=resp.text[:500],
        )
        return False
