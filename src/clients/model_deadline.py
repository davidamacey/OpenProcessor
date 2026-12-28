"""A deadline on every model call that does not go through the async pool.

``tritonclient`` ``infer(..., client_timeout=None)`` waits forever, so a hung frame engine would hold
the caller's worker thread or request for good. The async pool already passes
``client_timeout``; this wrapper gives the sync clients the same.
A gRPC DEADLINE_EXCEEDED becomes :class:`FrameEngineDeadlineError`, which the API answers with 504.
"""

from __future__ import annotations

from typing import Any

import grpc
from tritonclient.utils import InferenceServerException

from src.config.engine_client import engine_headers
from src.utils.retry import FrameEngineDeadlineError, note_refused_sign_in


#: Seconds a sync or embedding model call may take. Above every measured call; the async pool's
#: own default is the same 30 s.
MODEL_SYNC_CLIENT_TIMEOUT_S = 30.0

_DEADLINE_STATUS = str(grpc.StatusCode.DEADLINE_EXCEEDED)


def _as_deadline(model_name: str, exc: InferenceServerException) -> FrameEngineDeadlineError | None:
    if exc.status() != _DEADLINE_STATUS:
        return None
    return FrameEngineDeadlineError(
        f'The frame engine did not answer {model_name!r} within {MODEL_SYNC_CLIENT_TIMEOUT_S:.0f}s',
        last_error=exc,
    )


def infer_with_deadline(client: Any, model_name: str, inputs: list, outputs: list) -> Any:
    """``client.infer`` with ``client_timeout``; a missed deadline raises ``FrameEngineDeadlineError``."""
    try:
        return client.infer(
            model_name,
            inputs,
            outputs=outputs,
            headers=engine_headers(),
            client_timeout=MODEL_SYNC_CLIENT_TIMEOUT_S,
        )
    except InferenceServerException as exc:
        note_refused_sign_in(exc)
        deadline = _as_deadline(model_name, exc)
        if deadline is None:
            raise
        raise deadline from exc
