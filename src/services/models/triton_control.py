"""
Model control: dynamic loading, unloading and reading of the models of the repository.

Each call goes to the server that serves the model (:mod:`src.clients.model_server`): the frame
engine's gRPC repository API for a model of a family named in ``OP_FRAME_ENGINE_NATIVE_FAMILIES``
(:class:`~src.clients.engine_control.EngineControl`), Triton's HTTP API for every other model. The
repository index is both servers' rows, each model's row from the server that serves it. With no native
family named, the engine is never asked. The class keeps its name until the switch deletes Triton.
"""

import asyncio
import logging
import time
from typing import Any

import httpx

from src.clients.engine_control import EngineControl
from src.clients.model_server import ModelFamilyError, ModelServer, native_families, server_for
from src.config import get_settings
from src.utils.retry import RetryExhaustedError
from src.utils.upstream_errors import UpstreamError


logger = logging.getLogger(__name__)


class ModelReloadError(RuntimeError):
    """A loaded model could not be unloaded safely, or its state could not be read."""


async def _is_ready(client: httpx.AsyncClient, base_url: str, model_name: str) -> bool:
    """KServe v2 ``GET /v2/models/<name>/ready``: 200 is ready, a 4xx is not. Anything else
    (a 5xx, a dropped connection) is unknown and refuses the operation."""
    try:
        response = await client.get(f'{base_url}/v2/models/{model_name}/ready')
    except httpx.HTTPError as e:
        raise ModelReloadError(f'cannot tell whether {model_name} is loaded: {e}') from e
    if response.status_code == 200:
        return True
    if 400 <= response.status_code < 500:
        return False
    raise ModelReloadError(
        f'cannot tell whether {model_name} is loaded: HTTP {response.status_code}'
    )


async def load_model_safely(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    *,
    unload_timeout: float = 30.0,
    poll_interval: float = 0.25,
) -> httpx.Response:
    """Load ``model_name``; a READY model is unloaded first and awaited, then loaded.

    Triton's model management guide says that in explicit mode a loaded model "should be
    explicitly unloaded prior to the updated version being loaded". A reload in place after the
    model's files were rewritten crashed the server (SIGSEGV in the TensorRT backend), while
    unload, wait, load never did. For that one model the cost is a short window in which it is
    not ready; requests in the window are refused by the server (4xx), not crashed.

    Another worker may reload the same model at once: Triton serialises load and unload per
    model, an unload that finds the model gone is accepted, and each sequence ends with a load.

    Raises:
        ModelReloadError: the state is unknown, or the model is still ready after
            ``unload_timeout`` seconds (no load is sent then).
    """
    if await _is_ready(client, base_url, model_name):
        await client.post(f'{base_url}/v2/repository/models/{model_name}/unload')
        deadline = time.monotonic() + unload_timeout
        while await _is_ready(client, base_url, model_name):
            if time.monotonic() >= deadline:
                raise ModelReloadError(
                    f'{model_name} is still ready {unload_timeout:g}s after its unload; not loading'
                )
            await asyncio.sleep(poll_interval)
    return await client.post(f'{base_url}/v2/repository/models/{model_name}/load')


class TritonControlService:
    """Service for controlling Triton model repository."""

    def __init__(self) -> None:
        settings = get_settings()
        host = settings.triton_host
        self.http_url = f'http://{host}:8000'
        self.timeout = 60.0

    async def load_model(self, model_name: str) -> tuple[bool, str]:
        """Load a model into the server that serves it."""
        try:
            if server_for(model_name) is ModelServer.ENGINE:
                return await self._load_on_engine(model_name)
        except (ModelFamilyError, RetryExhaustedError) as e:
            return False, f'Load refused: {e}'
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await load_model_safely(client, self.http_url, model_name)

                if response.status_code == 200:
                    logger.info(f'Loaded model {model_name} into Triton')
                    return True, f'Model {model_name} loaded successfully'

                logger.warning(f'Failed to load {model_name}: {response.text}')
                return False, f'Load failed: {response.text}'

        except ModelReloadError as e:
            return False, f'Load refused: {e}'
        except httpx.TimeoutException:
            return False, f'Timeout loading model {model_name}'
        except httpx.ConnectError:
            return False, 'Cannot connect to Triton server'
        except httpx.HTTPError as e:
            return False, f'Load error: {e}'

    async def _load_on_engine(self, model_name: str) -> tuple[bool, str]:
        """The engine's load, with Triton's rule (``load_model_safely``): a READY model is unloaded
        first, because the engine refuses a load of a loaded model."""
        control = EngineControl()
        if await control.is_ready(model_name):
            await control.unload(model_name)
        await control.load(model_name)
        logger.info(f'Loaded model {model_name} into the frame engine')
        return True, f'Model {model_name} loaded successfully'

    async def unload_model(self, model_name: str) -> tuple[bool, str]:
        """Unload a model from the server that serves it."""
        try:
            if server_for(model_name) is ModelServer.ENGINE:
                await EngineControl().unload(model_name)
                logger.info(f'Unloaded model {model_name} from the frame engine')
                return True, f'Model {model_name} unloaded successfully'
        except (ModelFamilyError, RetryExhaustedError) as e:
            return False, f'Unload refused: {e}'
        endpoint = f'{self.http_url}/v2/repository/models/{model_name}/unload'

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(endpoint)

                if response.status_code == 200:
                    logger.info(f'Unloaded model {model_name} from Triton')
                    return True, f'Model {model_name} unloaded successfully'

                return False, f'Unload failed: {response.text}'

        except httpx.HTTPError as e:
            return False, f'Unload error: {e}'

    async def get_repository_index(self) -> list[dict[str, Any]]:
        """Every model in the repository with its state, each model's row from the server that serves it.

        Raises:
            UpstreamError: a server cannot answer (unreachable, a non-2xx reply or an unreadable
                body). An outage is not an empty repository: callers that can degrade catch it.
        """
        rows = await self._triton_index()
        if not native_families():
            return rows
        try:
            engine_rows = await EngineControl().index()
        except RetryExhaustedError as e:
            logger.warning(f'Failed to get the engine repository index: {e}')
            raise UpstreamError('frame_engine', 'engine_unavailable') from e
        return [
            *(r for r in rows if _served_by(r, ModelServer.TRITON)),
            *(_engine_row(r) for r in engine_rows if _served_by(r, ModelServer.ENGINE)),
        ]

    async def _triton_index(self) -> list[dict[str, Any]]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(f'{self.http_url}/v2/repository/index')
                response.raise_for_status()
                typed: list[dict[str, Any]] = response.json()
        except (httpx.HTTPError, ValueError) as e:
            logger.warning(f'Failed to get repository index: {e}')
            raise UpstreamError('triton', 'triton_unavailable') from e
        return typed

    async def get_model_statistics(self, model_name: str) -> dict[str, Any]:
        """The statistics extension's answer for ``model_name`` (``GET /v2/models/<name>/stats``).

        Raises:
            UpstreamError: the server cannot answer (unreachable, a non-2xx reply or an unreadable body).
        """
        try:
            if server_for(model_name) is ModelServer.ENGINE:
                return await EngineControl().statistics(model_name)
        except (ModelFamilyError, RetryExhaustedError) as e:
            logger.warning(f'Failed to get statistics of {model_name}: {e}')
            raise UpstreamError('frame_engine', 'engine_unavailable') from e
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f'{self.http_url}/v2/models/{model_name}/stats')
                response.raise_for_status()
                typed: dict[str, Any] = response.json()
        except (httpx.HTTPError, ValueError) as e:
            logger.warning(f'Failed to get statistics of {model_name}: {e}')
            raise UpstreamError('triton', 'triton_unavailable') from e
        return typed

    async def get_model_config(self, model_name: str) -> dict[str, Any] | None:
        """Get model configuration from the server that serves the model."""
        try:
            if server_for(model_name) is ModelServer.ENGINE:
                return await EngineControl().config(model_name) or None
        except (ModelFamilyError, RetryExhaustedError) as e:
            logger.debug('Could not get model config for %s: %s', model_name, e)
            return None
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f'{self.http_url}/v2/models/{model_name}/config')
                if response.status_code == 200:
                    typed: dict[str, Any] | None = response.json()
                    return typed
        except (httpx.HTTPError, ValueError) as e:
            # Model may not exist or Triton may be unavailable
            logger.debug('Could not get model config for %s: %s', model_name, e)
        return None

    async def server_ready(self) -> bool:
        """Check if Triton server is ready."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f'{self.http_url}/v2/health/ready')
                return response.status_code == 200
        except httpx.HTTPError:
            return False


def _served_by(row: dict[str, Any], server: ModelServer) -> bool:
    try:
        return server_for(str(row.get('name', ''))) is server
    except ModelFamilyError:
        # a model whose model.json cannot be read is the engine's row, reported with the reason
        return server is ModelServer.ENGINE


def _engine_row(row: dict[str, str]) -> dict[str, Any]:
    """The engine's index row in Triton's words. The engine leaves ``state`` empty for a model never
    asked to load; Triton's explicit mode lists such a model ``UNAVAILABLE`` with the reason ``unloaded``,
    which is what :mod:`src.services.models.model_readiness` reads as "loadable". A model whose
    ``model.json`` cannot be read is ``UNAVAILABLE`` with that reason (it will not load by waiting)."""
    try:
        server_for(row['name'])
    except ModelFamilyError as e:
        return {**row, 'state': 'UNAVAILABLE', 'reason': str(e)}
    if row['state']:
        return dict(row)
    return {**row, 'state': 'UNAVAILABLE', 'reason': 'unloaded'}
