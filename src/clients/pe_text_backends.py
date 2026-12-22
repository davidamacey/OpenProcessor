"""The text-tower contract of :class:`src.clients.pe_encoder.PEEncoder` and its model call.

:class:`FrameEngineTextBackend` maps int64 token ids ``[B, T]`` to float32 ``[B, 1024]`` with a
synchronous gRPC call to the frame engine's ``pe_text_encoder``; it is the only text backend. tritonclient
is imported inside :meth:`FrameEngineTextBackend.encode`, so this module stays importable without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.clients.model_deadline import infer_with_deadline
from src.clients.model_residency import call_reloading_sync
from src.config.settings import ServedModels
from src.utils.retry import RetryExhaustedError, retry_sync


if TYPE_CHECKING:
    from collections.abc import Callable

    from src.clients.model_residency import MakeRoomSync


PE_TEXT_CHECKPOINT = 'PE-Core-L14-336'

# Text-tower graph contract — shared with export/weights/pe_text.py.
PE_TEXT_INPUT = 'text_tokens'
PE_TEXT_OUTPUT = 'text_embeddings'
PE_TEXT_CONTEXT_LENGTH = 32
#: Extra tries of a text call that met UNAVAILABLE. A channel the server closed with GOAWAY (an
#: idle one a ping policy or a proxy timed out) fails the call in flight and reconnects for the
#: next; both calls here (inference, readiness) only read the model, so one more try is safe.
UNAVAILABLE_RETRIES = 1


def trim_text_tokens(tokens: np.ndarray) -> np.ndarray:
    """Drop the all-padding tail after the batch's last EOT position.

    PE's pooling reads each row at ``argmax(tokens)`` (EOT is the largest
    id in the vocabulary) and its attention mask is causal, so positions
    after the last EOT in the batch influence no output. Returns a
    contiguous ``int64`` ``[B, T]`` with ``T = max EOT index + 1``.
    """
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] == 0 or arr.shape[0] == 0:
        return arr
    length = int(arr.argmax(axis=1).max()) + 1
    return np.ascontiguousarray(arr[:, :length])


class FrameEngineTextBackend:
    """Synchronous gRPC call to the ``pe_text_encoder`` served model.

    Synchronous on purpose: ``encode_text`` already runs off the event loop
    in an executor thread (see ``semantic_search.semantic_text_search``).
    """

    name = 'frame_engine'

    def __init__(
        self,
        client_source: Callable[[], Any],
        model_name: str = ServedModels.PE_TEXT_MODEL,
        *,
        make_room: MakeRoomSync | None = None,
    ) -> None:
        # Asked on every call, so a router that moved to another server is followed.
        self._client_source = client_source
        self.model_name = model_name
        self._make_room = make_room

    def encode(self, tokens: np.ndarray) -> np.ndarray:
        from tritonclient.grpc import InferInput, InferRequestedOutput
        from tritonclient.utils import InferenceServerException

        inp = InferInput(PE_TEXT_INPUT, list(tokens.shape), 'INT64')
        inp.set_data_from_numpy(tokens)
        client = self._client_source()
        # The tower is not on every start list, and an idle unload or an eviction takes it off.
        result = call_reloading_sync(
            client,
            self.model_name,
            lambda: retry_sync(
                infer_with_deadline,
                self._client_source(),
                self.model_name,
                [inp],
                [InferRequestedOutput(PE_TEXT_OUTPUT)],
                max_retries=UNAVAILABLE_RETRIES,
            ),
            errors=(InferenceServerException, RetryExhaustedError),
            make_room=self._make_room,
        )
        return np.asarray(result.as_numpy(PE_TEXT_OUTPUT), dtype=np.float32)
