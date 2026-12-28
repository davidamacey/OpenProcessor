"""
Model control: dynamic loading, unloading and reading of the models of the repository.

Every call goes to the frame engine's gRPC repository API
(:class:`~src.clients.engine_control.EngineControl`, KServe v2 model repository extension). The engine
refuses a load of a loaded model, so a load of a READY model unloads it first.
"""

import logging
from typing import Any

from src.clients.engine_control import EngineControl
from src.services.models import residency
from src.utils.retry import RetryExhaustedError, note_refused_sign_in
from src.utils.upstream_errors import UpstreamError


logger = logging.getLogger(__name__)


def _reason(error: RetryExhaustedError) -> str:
    return 'engine_credentials_refused' if note_refused_sign_in(error) else 'engine_unavailable'


class ModelControlService:
    """Service for controlling the engine's model repository."""

    def __init__(self) -> None:
        self._sign_in_refusal: RetryExhaustedError | None = None

    def raise_sign_in_refusal(self) -> None:
        """For a route, after a ``(False, message)``: raise the engine's refusal of this server's
        sign-in if that was the reason, which answers 503 ``engine_credentials_refused``."""
        if self._sign_in_refusal is not None:
            raise self._sign_in_refusal

    def _failed(self, what: str, e: RetryExhaustedError) -> tuple[bool, str]:
        if note_refused_sign_in(e):
            self._sign_in_refusal = e
        return False, f'{what} refused: {e}'

    async def load_model(self, model_name: str, *, for_person: bool = False) -> tuple[bool, str]:
        """Load a model into the engine; a READY model is unloaded first, because the engine
        refuses a load of a loaded model. A job's load is refused while another job holds the card; the model
        then loads on its first use.

        Raises:
            RequestRejectedError: 409 ``model_disabled`` for a model that is turned off.
        """
        residency.refuse_off([model_name], await residency.turned_off())
        control = EngineControl()
        try:
            if await control.is_ready(model_name):
                await control.unload(model_name)
            await residency.prepare([model_name], for_person=for_person)
        except RetryExhaustedError as e:
            return self._failed('Load', e)
        logger.info(f'Loaded model {model_name} into the frame engine')
        return True, f'Model {model_name} loaded successfully'

    async def unload_model(self, model_name: str) -> tuple[bool, str]:
        """Unload a model from the engine."""
        try:
            await EngineControl().unload(model_name)
        except RetryExhaustedError as e:
            return self._failed('Unload', e)
        logger.info(f'Unloaded model {model_name} from the frame engine')
        return True, f'Model {model_name} unloaded successfully'

    async def get_repository_index(self) -> list[dict[str, Any]]:
        """Every model in the repository with its state.

        Raises:
            UpstreamError: the engine cannot answer. An outage is not an empty repository: callers
                that can degrade catch it.
        """
        try:
            rows = await EngineControl().index()
        except RetryExhaustedError as e:
            logger.warning(f'Failed to get the engine repository index: {e}')
            raise UpstreamError('frame_engine', _reason(e)) from e
        return [dict(row) for row in rows]

    async def get_model_statistics(self, model_name: str) -> dict[str, Any]:
        """The statistics extension's answer for ``model_name``.

        Raises:
            UpstreamError: the engine cannot answer.
        """
        try:
            return await EngineControl().statistics(model_name)
        except RetryExhaustedError as e:
            logger.warning(f'Failed to get statistics of {model_name}: {e}')
            raise UpstreamError('frame_engine', _reason(e)) from e

    async def get_model_config(self, model_name: str) -> dict[str, Any] | None:
        """The model's configuration, or ``None`` when the engine cannot give it."""
        try:
            return await EngineControl().config(model_name) or None
        except RetryExhaustedError as e:
            logger.debug('Could not get model config for %s: %s', model_name, e)
            return None

    async def server_ready(self) -> bool:
        """Whether the engine is ready."""
        return await EngineControl().server_ready()
