"""Model control on the frame engine's gRPC front: the repository calls of a native model.

The engine serves the KServe v2 server's explicit model control for the families it runs in process (plan
``docs/design/v080_rust/00_plan.md`` 6.3 and 6.4): ``RepositoryIndex``, ``RepositoryModelLoad``,
``RepositoryModelUnload``, ``ModelReady``, ``ModelConfig`` and ``ModelStatistics`` of the KServe v2
model repository extension
(https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_model_repository.md,
https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_management.md),
through ``tritonclient.grpc`` (2.75), the same client every call to the frame engine uses.

Every call has a ``client_timeout`` and fails closed: a failure raises :class:`EngineControlError`
whose text names the gRPC status and the engine's own reason (an over-budget load carries the
ledger's arithmetic), never a silent ``False`` or an empty index. The async calls open a short-lived
client (control calls are rare and a gRPC aio client belongs to one event loop; a worker's job runs
its own).
"""

from __future__ import annotations

import asyncio
import re
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Final

from src.config.engine_client import engine_headers
from src.config.frame_engine import frame_engine_url
from src.core.exceptions import ModelLoadFailure
from src.utils.retry import RetryExhaustedError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Collection, Mapping, Sequence

    import numpy as np

    from src.clients.model_residency import _SyncClient

#: ``client_timeout`` of a readiness read, of the index, config and statistics reads, of an unload
#: (the engine waits for the calls that hold the model, bounded by its own grace) and of a load.
READY_TIMEOUT_S: Final = 5.0
READ_TIMEOUT_S: Final = 10.0
UNLOAD_TIMEOUT_S: Final = 60.0
LOAD_TIMEOUT_S: Final = 120.0
#: The longest a load may take end to end including its turn: the engine loads one model at a time, so a
#: load queued behind slow ones outlives ``LOAD_TIMEOUT_S`` while its model already reads ``LOADING``.
LOAD_WAIT_S: Final = 1800.0
#: How often the index is read while a load that passed its call deadline is still ``LOADING``.
LOAD_POLL_S: Final = 0.5
#: One tensor call: the first inference of a loaded model builds its first-run state.
INFER_TIMEOUT_S: Final = 120.0


#: The gRPC statuses with which the engine refuses a model or a request (an invalid or unknown model, a
#: model in the wrong state, a load over the card's budget); any other status is the engine being
#: unreachable or busy and is worth asking again.
REFUSAL_STATUSES: Final = frozenset(
    {'INVALID_ARGUMENT', 'NOT_FOUND', 'FAILED_PRECONDITION', 'RESOURCE_EXHAUSTED'}
)


#: The status of a load that ran past its call's deadline and then stopped without serving.
STOPPED_LOADING: Final = 'FAILED'
#: The statuses of a load that waiting does not fix (``RepositoryError`` in the engine): a folder it cannot
#: read or does not have, a family it does not run, weights that do not load, a card without room.
LOAD_FAILURE_STATUSES: Final = frozenset(
    {
        'INVALID_ARGUMENT',
        'NOT_FOUND',
        'UNIMPLEMENTED',
        'INTERNAL',
        'RESOURCE_EXHAUSTED',
        STOPPED_LOADING,
    }
)


#: The figures of the governor's two refusals of a load (``gpu_runtime::VramError``): the bytes asked for,
#: and what the load could have had. A device that is full refuses when the request, the leases still to be
#: allocated and what must stay free pass what it reports free. A test reads the formats from the Rust source.
_DEVICE_FULL = re.compile(
    r'(\d+) bytes requested but the device reports (\d+) free, of which (\d+) are leased to '
    r'allocations still being made and (\d+) must stay free'
)
_OVER_BUDGET = re.compile(r'(\d+) bytes requested, (\d+) leased of a (\d+)-byte budget')
_MIB = 1024 * 1024


#: What the repository index says (``reason``; the engine's rows are put in the frame engine's words) of a model that is in the
#: repository and not loaded. The model repository extension documents ``state`` and ``reason`` as free text
#: (https://github.com/triton-inference-server/server/blob/r26.11/docs/protocol/extension_model_repository.md);
#: the server writes ``unloaded``, matched here in lower case without its ending.
UNLOADED_REASON: Final = 'unload'


def is_loadable(row: Mapping[str, str]) -> bool:
    """Whether the model of an index row serves or loads on its next use: READY, on its way up or down, or
    unloaded. A load that failed (``UNAVAILABLE`` for another reason) is not."""
    state = row['state']
    if state == 'UNAVAILABLE':
        return UNLOADED_REASON in row['reason'].lower()
    return state in ('READY', 'LOADING', 'UNLOADING')


class EngineControlError(RetryExhaustedError):
    """The engine refused or could not answer a control call; the text is the reason. A
    ``RetryExhaustedError`` so a route that meets it answers 503 like any other model-server outage
    (``src/core/error_handlers.py``) and the callers that catch ``MODEL_CALL_ERRORS`` catch it.

    ``status`` is the gRPC status (``StatusCode.INVALID_ARGUMENT``) or the exception's type name;
    :attr:`refused` tells an answer of the engine from a failure to reach it."""

    def __init__(
        self, message: str, last_error: Exception | None = None, *, status: str = ''
    ) -> None:
        super().__init__(message, last_error)
        self.status = status
        #: The model whose load this was; empty for any other call.
        self.load_of = ''
        #: The models of the refused call itself, which no eviction for it may take.
        self.keep: frozenset[str] = frozenset()

    @property
    def refused(self) -> bool:
        return any(code in self.status for code in REFUSAL_STATUSES)

    @property
    def card_full(self) -> bool:
        """Whether the engine refused because the card cannot hold what was asked."""
        return 'RESOURCE_EXHAUSTED' in self.status

    @property
    def load_failure(self) -> ModelLoadFailure | None:
        """The load the engine tried or refused, as what waiting does not fix; ``None`` for any other call and
        for a load that says nothing of the model (an engine that is away or busy, a model already loading)."""
        if not self.load_of or self.status.rpartition('.')[2] not in LOAD_FAILURE_STATUSES:
            return None
        from tritonclient.utils import InferenceServerException

        reason = str(self)
        if self.status != STOPPED_LOADING and isinstance(self.last_error, InferenceServerException):
            reason = str(self.last_error.message())
        return ModelLoadFailure(
            self.load_of,
            reason,
            card_full=self.card_full,
            needed_mib=self.needed_mib,
            free_mib=self.free_mib,
        )

    @property
    def needed_mib(self) -> int | None:
        """MiB the refused load asked for; ``None`` when the engine's reason does not say."""
        figures = self._figures()
        return None if figures is None else -(-figures[0] // _MIB)

    @property
    def free_mib(self) -> int | None:
        """MiB the load could have had of the card (or of the engine's budget); ``None`` as
        :attr:`needed_mib`."""
        figures = self._figures()
        return None if figures is None else figures[1] // _MIB

    def _figures(self) -> tuple[int, int] | None:
        if match := _DEVICE_FULL.search(str(self)):
            requested, free, pending, headroom = (int(figure) for figure in match.groups())
            return requested, max(free - pending - headroom, 0)
        if match := _OVER_BUDGET.search(str(self)):
            return int(match[1]), max(int(match[3]) - int(match[2]), 0)
        return None

    def still_short(self, unloaded: Sequence[str], keep: Collection[str]) -> EngineControlError:
        """This refusal as the one that stands: the engine's reason, what was unloaded for it and the models
        the call keeps."""
        names = ', '.join(unloaded) or 'none'
        stands = EngineControlError(
            f'{self}; unloaded: {names}; still short', self.last_error, status=self.status
        )
        stands.keep = frozenset(keep)
        stands.load_of = self.load_of
        return stands


class CardClaimedError(EngineControlError):
    """No model is loaded for this caller now: a job holds the card (``src/services/models/card_claim.py``). It
    counts as an engine that cannot take the work yet, not as a refusal: waiting ends it."""

    def __init__(self, model: str) -> None:
        super().__init__(
            f'{model} is not loaded now: a job holds the GPU', status='StatusCode.UNAVAILABLE'
        )


def _failures() -> tuple[type[Exception], ...]:
    # tritonclient is imported on the first call, not at import: the Celery app imports this module
    # and must stay free of it (tests/tasks/test_no_cuda_import.py).
    from tritonclient.utils import InferenceServerException

    return (InferenceServerException, OSError, TimeoutError)


def _fail(call: str, model: str, exc: Exception) -> EngineControlError:
    from tritonclient.utils import InferenceServerException

    from src.utils.retry import note_refused_sign_in

    note_refused_sign_in(exc)
    status = exc.status() if isinstance(exc, InferenceServerException) else type(exc).__name__
    subject = f' {model}' if model else ''
    error = EngineControlError(f'engine {call}{subject}: {status}: {exc}', exc, status=str(status))
    if call == 'load':
        error.load_of = model
    return error


def load_failure(name: str, exc: Exception) -> EngineControlError:
    """What a sync client's load raised, as the error :meth:`EngineControl.load` raises."""
    return _fail('load', name, exc)


@asynccontextmanager
async def _client(url: str | None) -> AsyncIterator[Any]:
    # Imported here: ``src.clients.frame_engine`` reaches ``src.core``, which imports the model pool,
    # which imports ``model_residency``, which imports this module.
    import tritonclient.grpc.aio as grpcclient_aio

    from src.clients.frame_engine import ENGINE_CHANNEL_OPTIONS

    client = grpcclient_aio.InferenceServerClient(
        url=url or frame_engine_url(), channel_args=list(ENGINE_CHANNEL_OPTIONS)
    )
    try:
        yield client
    finally:
        await client.close()


def _rows(index: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {key: str(row.get(key) or '') for key in ('name', 'version', 'state', 'reason')}
        for row in index.get('models') or ()
    ]


class SyncEngineControl:
    """The index, statistics and unload calls of :class:`EngineControl` over a sync ``tritonclient``
    client already connected to the engine, so the sync path makes room on the same engine it loads on.
    The methods are coroutines to fit the one eviction policy, and block: run them on a thread of their own
    (``asyncio.run`` on a worker thread)."""

    def __init__(self, client: _SyncClient) -> None:
        self._client = client

    async def index(self) -> list[dict[str, str]]:
        return self.read_index()

    def read_index(self) -> list[dict[str, str]]:
        """:meth:`index` for a caller that has no coroutine to make."""
        try:
            answer = self._client.get_model_repository_index(
                as_json=True, headers=engine_headers(), client_timeout=READ_TIMEOUT_S
            )
        except _failures() as exc:
            raise _fail('index', '', exc) from exc
        return _rows(answer)

    def can_serve(self, name: str) -> bool:
        """Whether the model serves now or can be loaded (:func:`is_loadable`, with a version on disk). Loads
        nothing, so a request's readiness probe may call it."""
        try:
            ready = self._client.is_model_ready(
                name, headers=engine_headers(), client_timeout=READY_TIMEOUT_S
            )
        except _failures() as exc:
            from src.utils.retry import note_refused_sign_in

            note_refused_sign_in(exc)
            raise
        if ready:
            return True
        return any(
            row['name'] == name and row['version'] and is_loadable(row) for row in self.read_index()
        )

    async def statistics(self, name: str) -> dict[str, Any]:
        try:
            answer = self._client.get_inference_statistics(
                name, as_json=True, headers=engine_headers(), client_timeout=READ_TIMEOUT_S
            )
        except _failures() as exc:
            raise _fail('statistics', name, exc) from exc
        return answer if isinstance(answer, dict) else {}

    async def unload(self, name: str) -> None:
        try:
            self._client.unload_model(
                name, headers=engine_headers(), client_timeout=UNLOAD_TIMEOUT_S
            )
        except _failures() as exc:
            raise _fail('unload', name, exc) from exc


class EngineControl:
    """The repository calls on one engine (``OP_FRAME_ENGINE_URL`` unless ``url`` is given)."""

    def __init__(self, url: str | None = None) -> None:
        self._url = url

    async def server_ready(self) -> bool:
        """Whether the engine answers ``ServerReady`` true; an engine that cannot be asked is not ready."""
        try:
            async with _client(self._url) as client:
                return bool(
                    await client.is_server_ready(
                        headers=engine_headers(), client_timeout=READY_TIMEOUT_S
                    )
                )
        except _failures() as exc:
            _fail('server_ready', '', exc)  # logs a refused sign-in
            return False

    async def index(self) -> list[dict[str, str]]:
        """Every model in the engine's repository, one row per version; a model never asked to load is
        ``UNAVAILABLE`` with the reason ``unloaded``, as the frame engine lists it."""
        try:
            async with _client(self._url) as client:
                answer = await client.get_model_repository_index(
                    as_json=True, headers=engine_headers(), client_timeout=READ_TIMEOUT_S
                )
        except _failures() as exc:
            raise _fail('index', '', exc) from exc
        return _rows(answer)

    async def is_ready(self, name: str) -> bool:
        """Whether the model serves now. An unknown or not-ready model is ``False``; an engine that
        cannot be asked raises, so "not ready" is never mistaken for "cannot tell"."""
        try:
            async with _client(self._url) as client:
                return bool(
                    await client.is_model_ready(
                        name, headers=engine_headers(), client_timeout=READY_TIMEOUT_S
                    )
                )
        except _failures() as exc:
            raise _fail('ready', name, exc) from exc

    async def load(self, name: str) -> None:
        """Load the model and return when it serves; raises with the engine's reason when refused.

        The call blocks until the model serves (the KServe v2 server's model control contract). The engine marks a
        model ``LOADING`` as soon as the load is accepted, before it gets its turn, so a call that passes
        ``LOAD_TIMEOUT_S`` is not a failure while the index still lists the model ``LOADING``: it is
        waited for, up to ``LOAD_WAIT_S`` in all. A model that stops loading without serving raises.
        """
        started = time.monotonic()
        try:
            async with _client(self._url) as client:
                await client.load_model(
                    name, headers=engine_headers(), client_timeout=LOAD_TIMEOUT_S
                )
        except _failures() as exc:
            if 'DEADLINE_EXCEEDED' not in _fail('load', name, exc).status:
                raise _fail('load', name, exc) from exc
            await self._wait_loading(name, started + LOAD_WAIT_S, exc)

    async def _wait_loading(self, name: str, deadline: float, cause: Exception) -> None:
        while True:
            rows = [row for row in await self.index() if row['name'] == name]
            if any(row['state'] == 'READY' for row in rows):
                return
            if not any(row['state'] == 'LOADING' for row in rows):
                reason = next((row['reason'] for row in rows if row['reason']), 'it is not loading')
                stopped = EngineControlError(
                    f'engine load {name}: stopped without serving: {reason}',
                    cause,
                    status=STOPPED_LOADING,
                )
                stopped.load_of = name
                raise stopped
            if time.monotonic() >= deadline:
                raise _fail('load', name, cause)
            await asyncio.sleep(LOAD_POLL_S)

    async def unload(self, name: str) -> None:
        """Unload the model, waiting for the calls that hold it; a model that is not loaded is accepted."""
        try:
            async with _client(self._url) as client:
                await client.unload_model(
                    name, headers=engine_headers(), client_timeout=UNLOAD_TIMEOUT_S
                )
        except _failures() as exc:
            raise _fail('unload', name, exc) from exc

    async def config(self, name: str) -> dict[str, Any]:
        """The model's ``config.pbtxt`` as the configuration extension's JSON (int64 as strings)."""
        try:
            async with _client(self._url) as client:
                answer = await client.get_model_config(
                    name, as_json=True, headers=engine_headers(), client_timeout=READ_TIMEOUT_S
                )
        except _failures() as exc:
            raise _fail('config', name, exc) from exc
        config = answer.get('config') if isinstance(answer, dict) else None
        return config if isinstance(config, dict) else {}

    async def statistics(self, name: str) -> dict[str, Any]:
        """The statistics extension's JSON (``model_stats``: one entry per version; the engine fills
        ``inference_count``, ``execution_count`` and the queue and compute durations)."""
        try:
            async with _client(self._url) as client:
                answer = await client.get_inference_statistics(
                    name, as_json=True, headers=engine_headers(), client_timeout=READ_TIMEOUT_S
                )
        except _failures() as exc:
            raise _fail('statistics', name, exc) from exc
        return answer if isinstance(answer, dict) else {}

    async def infer(
        self, name: str, inputs: Mapping[str, np.ndarray], outputs: Sequence[str]
    ) -> dict[str, np.ndarray]:
        """One tensor ``ModelInfer`` (KServe v2, raw tensor contents): the named ``outputs`` as arrays.

        The engine refuses a model that is not READY with ``UNAVAILABLE`` and a request outside the
        model's declared tensors with ``INVALID_ARGUMENT``; both raise :class:`EngineControlError`.
        """
        import tritonclient.grpc as grpcclient
        from tritonclient.utils import np_to_triton_dtype

        tensors = []
        for tensor_name, array in inputs.items():
            tensor = grpcclient.InferInput(
                tensor_name, list(array.shape), np_to_triton_dtype(array.dtype)
            )
            tensor.set_data_from_numpy(array)
            tensors.append(tensor)
        requested = [grpcclient.InferRequestedOutput(o) for o in outputs]
        try:
            async with _client(self._url) as client:
                result = await client.infer(
                    name,
                    tensors,
                    outputs=requested,
                    headers=engine_headers(),
                    client_timeout=INFER_TIMEOUT_S,
                )
        except _failures() as exc:
            raise _fail('infer', name, exc) from exc
        return {o: result.as_numpy(o) for o in outputs}
