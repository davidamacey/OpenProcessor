"""
Sync Triton client for the MobileCLIP text path.

``encode_text`` is what ``InferenceService.encode_text`` calls when ``OP_CORE_ENCODER`` is
``mobileclip``. It is sync because the caller runs on a worker thread
(:mod:`src.services.sync_model`); the shared gRPC connection comes from
:class:`~src.clients.model_client_manager.ModelClientManager`. Pictures never reach this
client: the frame engine reads them.

Active text model: ``mobileclip2_s2_text_encoder`` (``TritonModelConfig.CLIP_TEXT_MODEL``).
"""

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from tritonclient.grpc import InferInput, InferRequestedOutput
from tritonclient.utils import InferenceServerException

from src.clients.model_client_manager import ModelClientManager
from src.clients.model_deadline import infer_with_deadline
from src.clients.model_residency import call_reloading_sync
from src.config.settings import TritonModelConfig
from src.utils.retry import RetryExhaustedError, retry_sync


if TYPE_CHECKING:
    from src.clients.model_residency import MakeRoomSync


logger = logging.getLogger(__name__)


class ModelClient:
    """
    Sync Triton client with retries and a client deadline on every call.

    CRITICAL: sync gRPC only (not async) to prevent server deadlock at high concurrency
    (256+ clients). FastAPI runs the callers on its thread pool.
    """

    def __init__(
        self,
        frame_engine_url: str,
        max_retries: int = 3,
        retry_base_delay: float = 0.1,
        retry_max_delay: float = 5.0,
        make_room: 'MakeRoomSync | None' = None,
    ):
        self.frame_engine_url = frame_engine_url
        self.client = ModelClientManager.get_sync_client(frame_engine_url)
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay
        #: Frees the card when a model this client loads does not fit (``ensure_loaded_sync``).
        self.make_room = make_room
        logger.info(f'Triton client initialized (sync, retries={max_retries})')

    def _infer_with_retry(self, model_name: str, inputs: list, outputs: list) -> Any:
        """Execute Triton inference with automatic retry on transient failures."""
        return call_reloading_sync(
            self.client,
            model_name,
            lambda: retry_sync(
                infer_with_deadline,
                self.client,
                model_name,
                inputs,
                outputs,
                max_retries=self.max_retries,
                base_delay=self.retry_base_delay,
                max_delay=self.retry_max_delay,
            ),
            errors=(InferenceServerException, RetryExhaustedError),
            make_room=self.make_room,
        )

    def encode_text(self, tokens: np.ndarray) -> np.ndarray:
        """Encode tokenized text to 512-dim embedding via MobileCLIP."""
        input_tensor = InferInput('text_tokens', [1, 77], 'INT64')
        input_tensor.set_data_from_numpy(tokens.astype(np.int64))

        output = InferRequestedOutput('text_embeddings')
        clip_text_model = TritonModelConfig.CLIP_TEXT_MODEL
        response = self._infer_with_retry(clip_text_model, [input_tensor], [output])

        typed: np.ndarray = response.as_numpy('text_embeddings')[0]
        return typed
