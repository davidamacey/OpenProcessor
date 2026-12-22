"""The synchronous client of the frame engine, for the callers that run on worker threads.

The sync call sites (the text encoders of ``inference``) call the engine's tensor ``ModelInfer`` on
the engine's address (``OP_FRAME_ENGINE_URL``).

Client reuse: a gRPC ``InferenceServerClient`` wraps one channel, and gRPC channels are
thread-safe and meant to be shared (https://grpc.io/docs/guides/performance/), so one client per
server URL is kept for the process (``ModelClientManager``, tritonclient grpc README
https://github.com/triton-inference-server/client). The wrapper here is cached per URL too.
"""

from __future__ import annotations

from functools import cache

from src.clients.model_client import ModelClient
from src.config.frame_engine import frame_engine_url
from src.services.models import residency


# Per-process wrapper cache, one per engine URL (the channel itself is shared by the manager).
@cache
def _model_client(url: str) -> ModelClient:
    return ModelClient(url, make_room=residency.make_room_sync(url))


def engine_client() -> ModelClient:
    """The sync client of the engine at ``OP_FRAME_ENGINE_URL``."""
    return _model_client(frame_engine_url())
