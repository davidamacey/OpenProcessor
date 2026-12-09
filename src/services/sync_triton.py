"""Synchronous Triton clients routed through the process's serving router.

The sync call sites (the text encoders of ``inference``) run on worker threads, so they use
the uncounted ``TritonRouter.choose`` (the in-flight counts belong to the event loop's callers).
The router is the one the API (or job worker) pool already holds, so a serving-profile rebuild
reaches these callers too; with no pool (a script) or no active profile it is the single default
server, exactly the behaviour before routing. No ready server for the models refuses the call
(``NoServerError``). Models of a native family are not routed: they are the engine's.

Client reuse: a gRPC ``InferenceServerClient`` wraps one channel, and gRPC channels are
thread-safe and meant to be shared (https://grpc.io/docs/guides/performance/), so one client per
server URL is kept for the process (``TritonClientManager``, tritonclient grpc README
https://github.com/triton-inference-server/client). The wrappers here are cached per URL too.
"""

from __future__ import annotations

from functools import cache

from src.clients.model_server import engine_url_for
from src.clients.triton_client import TritonClient
from src.clients.triton_router import TritonRouter
from src.config import get_settings


def _process_router() -> TritonRouter:
    from src.app.resources import AppResources

    pool = AppResources.async_triton_pool
    if pool is not None:
        return pool.router
    return TritonRouter.single(get_settings().triton_url)


def routed_url(model: str, *with_models: str) -> str:
    """The gRPC address of a ready server that holds every named model: the frame engine's for models
    of a native family (``OP_FRAME_ENGINE_NATIVE_FAMILIES``), else the router's pick of a Triton server."""
    return engine_url_for(model, *with_models) or _process_router().choose(model, *with_models).url


# Per-process wrapper cache, one per server URL (the channel itself is shared by the manager).
@cache
def _triton_client(url: str) -> TritonClient:
    return TritonClient(url)


def routed_triton_client(model: str, *with_models: str) -> TritonClient:
    """The sync client for a ready server holding every model the call uses."""
    return _triton_client(routed_url(model, *with_models))
