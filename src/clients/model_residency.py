"""Load Triton models on first use when the server preloads only some of them.

``OP_TRITON_PRELOAD`` names the models Triton loads at start (``docker/triton/start.sh`` turns the
list into ``--load-model`` flags; Triton's explicit model control mode loads only those, see
https://github.com/triton-inference-server/server/blob/r26.11/docs/user_guide/model_management.md).
With ``OP_TRITON_ON_DEMAND=true`` every other model of the repository loads when a client is about to
call it, which frees the GPU memory of the models a footprint does not use. Every endpoint still
answers: the client first makes sure the model is READY and asks Triton (the model control API,
``POST /v2/repository/models/<name>/load``) to load it when it is not. A load that fails fails the
call; nothing is skipped silently.

Triton reloads a model that a load request names while it is loaded, so a READY model is never
asked for again, and a load that errors because another API worker's load won is accepted when the
model is READY afterwards. Readiness is asked of Triton on every call (no process-local memo), so a
model unloaded by hand or lost to a Triton restart is loaded again; Triton serialises loads, so
concurrent callers need no lock here.

Idle models are unloaded again by ``op.periodic.model_idle_unload`` (``OP_TRITON_IDLE_UNLOAD_S``,
``src/services/models/idle_unload.py``). Triton's documentation says nothing about calls in flight
while a model is unloaded under explicit control, so a call that fails because its model went away is
run once more after the model is loaded again (:func:`call_reloading`); a second failure fails the call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from src.config.env import env_int, env_str
from src.config.footprint import triton_on_demand


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable


#: tritonclient ``client_timeout`` (the longest the call may take end to end, DEADLINE_EXCEEDED
#: after it) of a readiness read, and of a model load (a TensorRT plan loads in tens of seconds).
READY_TIMEOUT_S = 5.0
LOAD_TIMEOUT_S = 120.0


class _SyncClient(Protocol):
    def is_model_ready(self, model_name: str) -> bool: ...
    def load_model(self, model_name: str) -> None: ...


def on_demand() -> bool:
    """``OP_TRITON_ON_DEMAND``. A value that is not a boolean is refused, never read as the default."""
    return triton_on_demand()


#: ``OP_TRITON_IDLE_UNLOAD_S`` when it is unset (Immich's model TTL is the same 300 s).
DEFAULT_IDLE_UNLOAD_S = 300


def idle_unload_s() -> int:
    """``OP_TRITON_IDLE_UNLOAD_S``: seconds a base model may sit unused before it is unloaded; 0 turns the
    tick off. A value that is not a whole number of at least 0 is refused, never read as the default."""
    return env_int('OP_TRITON_IDLE_UNLOAD_S', DEFAULT_IDLE_UNLOAD_S, minimum=0)


def preloaded_models() -> frozenset[str] | None:
    """The models of ``OP_TRITON_PRELOAD``, or ``None`` when it is unset (the compose default, every
    model of the stock list, applies and the API cannot tell which models were left out)."""
    names = [n.strip() for n in env_str('OP_TRITON_PRELOAD').split(',') if n.strip()]
    return frozenset(names) if names else None


def ensure_loaded_sync(client: _SyncClient, model_name: str) -> None:
    if not on_demand():
        return
    if client.is_model_ready(model_name):
        return
    try:
        client.load_model(model_name)
    except Exception:
        if not client.is_model_ready(model_name):
            raise


async def ensure_loaded(client: Any, model_name: str) -> bool:
    """``client`` is a ``tritonclient.grpc.aio`` client or an ``AsyncTritonPool`` on the Triton server
    (never the frame engine's pool: the engine answers for its own model only); both calls are
    bounded by ``client_timeout``. ``True`` when the model was not READY and has been loaded."""
    if not on_demand():
        return False
    if await client.is_model_ready(model_name, client_timeout=READY_TIMEOUT_S):
        return False
    try:
        await client.load_model(model_name, client_timeout=LOAD_TIMEOUT_S)
    except Exception:
        if not await client.is_model_ready(model_name, client_timeout=READY_TIMEOUT_S):
            raise
    return True


async def load_unloaded(get_client: Callable[[], Any], models: Iterable[str]) -> list[str]:
    """Load each of ``models`` that is not READY; the names that were loaded. Nothing is asked, and
    ``get_client`` is not called, unless ``OP_TRITON_ON_DEMAND`` is on. A load that fails raises."""
    names = list(dict.fromkeys(models))
    if not names or not on_demand():
        return []
    client = get_client()
    return [name for name in names if await ensure_loaded(client, name)]


async def call_reloading[T](
    get_client: Callable[[], Any],
    models: Iterable[str],
    call: Callable[[], Awaitable[T]],
    *,
    errors: tuple[type[Exception], ...],
    failed: Callable[[Any], bool],
) -> T:
    """Run ``call``; when it fails (raises one of ``errors`` that ``failed`` accepts, or returns a
    result ``failed`` rejects) and one of ``models`` turns out not to be READY, load it and run
    ``call`` once more.

    The retry happens only when a model was actually loaded: that is the evidence that an idle
    unload took the model between the caller's readiness check and the server's use of it, so
    a photo that fails for any other reason fails once, as before. The second outcome, good or bad, is
    the call's. A load that fails raises its own error.
    """
    try:
        result = await call()
    except errors as exc:
        if not failed(exc) or not await load_unloaded(get_client, models):
            raise
        return await call()
    if failed(result) and await load_unloaded(get_client, models):
        return await call()
    return result
