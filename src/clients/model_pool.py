"""
Async frame engine gRPC connection pool and request helpers.

Features:
- True gRPC connection pool with round-robin selection (AsyncModelPool)
- Connection pooling enables frame engine dynamic batching (5-10x throughput)
- Backpressure via semaphore to prevent server overload
- Monitoring and statistics

Usage:
    # High-throughput async pool (for batch ingestion)
    pool = AsyncModelPool(url, pool_size=4, max_concurrent=64)
    await pool.initialize()
    result = await pool.infer(model_name, inputs, outputs)
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import grpc
import tritonclient.grpc.aio as grpcclient_aio
from tritonclient.utils import InferenceServerException

from src.clients.model_residency import READY_TIMEOUT_S, MakeRoom, call_reloading
from src.clients.model_router import ModelRouter, NoServerError
from src.config.engine_client import engine_headers
from src.config.frame_engine import CONNECT_TIMEOUT_MS
from src.utils.retry import RetryExhaustedError, is_retryable_error, note_refused_sign_in


logger = logging.getLogger(__name__)

# How long a model's metadata (input size, datatype, adapter) is trusted before it is re-read,
# so a model re-promoted under the same name is picked up.
MODEL_INFO_TTL_S = 30.0
# What closing a frame engine gRPC client can raise: a transport failure (``grpc.RpcError``, an ``OSError``), a
# server-side ``InferenceServerException`` from the stream stop, and ``RuntimeError`` from a closed event
# loop. Shutdown logs one of these and closes the next client; any other error is a bug and propagates.
CLOSE_ERRORS = (InferenceServerException, grpc.RpcError, OSError, RuntimeError)


# =============================================================================
# gRPC Channel Options - Optimized for High Throughput ML Inference
# =============================================================================
# Based on Fortune 100 best practices (Google, NVIDIA, Netflix)
# Reference: https://grpc.io/docs/guides/performance/
RECONNECT_MAX_BACKOFF_MS = 3000
GRPC_CHANNEL_OPTIONS = [
    # Keep connections alive (prevents reconnection overhead). The model server must permit
    # these idle pings (compose frame engine flags, the harness's fake server);
    # tests/test_frame_engine_keepalive.py pins them to these values.
    ('grpc.keepalive_time_ms', 30000),  # Send keepalive ping every 30s
    ('grpc.keepalive_timeout_ms', 10000),  # Wait 10s for keepalive response
    ('grpc.keepalive_permit_without_calls', 1),  # Allow keepalive when idle
    # Bounded reconnect backoff: gRPC's default grows the delay between connect attempts
    # towards 120 s, so a channel that failed repeatedly while the server restarted kept
    # failing for tens of seconds after the server was back. Capped, a restarted server is
    # reached within about RECONNECT_MAX_BACKOFF_MS.
    ('grpc.initial_reconnect_backoff_ms', 250),
    # the time one connection attempt gets, not a delay: see CONNECT_TIMEOUT_MS
    ('grpc.min_reconnect_backoff_ms', CONNECT_TIMEOUT_MS),
    ('grpc.max_reconnect_backoff_ms', RECONNECT_MAX_BACKOFF_MS),
    # Re-resolve the server's name at most once a second while connections fail (gRPC default:
    # 30 s), so a model server recreated on a new address is found within the reconnect bound.
    # Lookups only happen while failing, against the local resolver: no storm.
    ('grpc.dns_min_time_between_resolutions_ms', 1000),
    # Handle large tensors (embeddings, image batches, raw detector heads).
    # The ceiling is dominated by *output* size, not input: a raw
    # (non-end2end) detector head can emit hundreds of MB for a full
    # max-batch chunk (e.g. (N, ~100k anchors, 85) FP32). 512 MB fits a
    # full max_batch response with comfortable headroom; client-side
    # chunking already keeps inputs well under this.
    ('grpc.max_send_message_length', 512 * 1024 * 1024),  # 512MB
    ('grpc.max_receive_message_length', 512 * 1024 * 1024),  # 512MB
    # Connection pooling - allow many concurrent streams per connection
    ('grpc.max_concurrent_streams', 1000),
    # HTTP/2 flow control optimization - relaxed for high-concurrency batch processing
    ('grpc.http2.min_time_between_pings_ms', 5000),  # Min 5s between pings (was 10s)
    ('grpc.http2.max_pings_without_data', 2),  # Allow 2 pings without data (was 0 = unlimited)
    # Increase BDP (Bandwidth Delay Product) ping interval to reduce ping frequency
    ('grpc.http2.bdp_probe', 0),  # Disable BDP probing to reduce automatic pings
    # TCP optimization for low latency
    # NOTE: grpc.tcp_nodelay is not supported in Python gRPC, using socket option
    # grpc.so_reuseport (port reuse for multi-process) is deliberately left unset
    # HTTP/2 window sizes for throughput (larger = more data in flight)
    ('grpc.http2.initial_stream_window_size', 1024 * 1024),  # 1MB per stream
    ('grpc.http2.initial_connection_window_size', 2 * 1024 * 1024),  # 2MB total
]


# =============================================================================
# Pool Statistics
# =============================================================================
@dataclass
class PoolStats:
    """Statistics for AsyncModelPool."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_latency_ms: float = 0.0
    active_requests: int = 0
    peak_active_requests: int = 0
    requests_per_channel: dict = field(default_factory=dict)

    @property
    def avg_latency_ms(self) -> float:
        """Average latency in milliseconds."""
        if self.successful_requests == 0:
            return 0.0
        return self.total_latency_ms / self.successful_requests

    @property
    def success_rate(self) -> float:
        """Success rate as a percentage."""
        if self.total_requests == 0:
            return 100.0
        return (self.successful_requests / self.total_requests) * 100


# =============================================================================
# AsyncModelPool - True Connection Pool with Round-Robin Selection
# =============================================================================
class AsyncModelPool:
    """
    True gRPC connection pool with round-robin selection and backpressure.

    Fortune 100 pattern: Multiple channels with different user-agent forces
    separate TCP connections, enabling true parallel gRPC streams.

    Features:
    - pool_size channels for parallel connections
    - Round-robin client selection for load distribution
    - Semaphore-based backpressure (max_concurrent requests)
    - Statistics tracking for monitoring
    - Automatic retry with exponential backoff

    Usage:
        pool = AsyncModelPool(url='frame-engine:8001', pool_size=4)
        await pool.initialize()

        # Single inference
        result = await pool.infer('model_name', inputs, outputs)

        # Cleanup
        await pool.close()
    """

    def __init__(
        self,
        url: str,
        pool_size: int = 4,
        max_concurrent: int = 64,
        verbose: bool = False,
        router: ModelRouter | None = None,
        channel_options: Sequence[tuple[str, Any]] | None = None,
        make_room: MakeRoom | None = None,
    ):
        """
        Initialize the async frame engine connection pool.

        Args:
            url: frame engine gRPC endpoint (host:port)
            pool_size: Number of gRPC channels to create
            max_concurrent: Maximum concurrent requests (backpressure)
            verbose: Enable verbose model client logging
            router: Picks the server of each call; ``pool_size`` channels are opened to every
                server it knows. None is the single server at ``url``, as before routing.
            channel_options: The gRPC channel arguments of every channel; None is
                :data:`GRPC_CHANNEL_OPTIONS`, the model server's. A pool to another kind of server
                passes the options that server's ping policy agrees with.
            make_room: Frees the card when a model this pool loads does not fit
                (:func:`~src.clients.model_residency.ensure_loaded`).
        """
        self.url = url
        self.router = router or ModelRouter.single(url)
        self.pool_size = pool_size
        self.max_concurrent = max_concurrent
        self.verbose = verbose
        self._make_room = make_room
        self._channel_options = tuple(
            GRPC_CHANNEL_OPTIONS if channel_options is None else channel_options
        )

        self._servers: dict[str, list[grpcclient_aio.InferenceServerClient]] = {}
        self._indexes: dict[str, int] = {}
        self._semaphore: asyncio.Semaphore | None = None
        self._lock: asyncio.Lock | None = None
        self._initialized = False
        self._stats = PoolStats()
        self._output_shapes: dict[tuple[str, str], tuple[float, tuple[int, ...]]] = {}

    @property
    def _clients(self) -> list[grpcclient_aio.InferenceServerClient]:
        """The channels to the pool's own ``url`` (the default server)."""
        return self._servers.setdefault(self.url, [])

    @_clients.setter
    def _clients(self, clients: list[grpcclient_aio.InferenceServerClient]) -> None:
        self._servers[self.url] = clients

    def _first_server(self) -> grpcclient_aio.InferenceServerClient:
        """One channel to the first server: liveness, readiness and load go there."""
        return self._servers[self.router.urls()[0]][0]

    async def initialize(self) -> None:
        """
        Create pool of clients with different channel args for true parallelism.

        Each client gets a unique user-agent, forcing the gRPC library to
        create separate TCP connections (rather than multiplexing on one).
        """
        if self._initialized:
            logger.warning('AsyncModelPool already initialized')
            return

        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._lock = asyncio.Lock()

        for server_url in self.router.urls():
            self._open_channels(server_url)

        self._initialized = True
        logger.info(
            f'AsyncModelPool initialized: {self.pool_size} channels, '
            f'max_concurrent={self.max_concurrent}, url={self.url}'
        )

    def _open_channels(self, server_url: str) -> None:
        self._servers[server_url] = []
        self._indexes[server_url] = 0
        for i in range(self.pool_size):
            # CRITICAL: Different user-agent forces separate TCP connections
            channel_args = [
                *self._channel_options,
                ('grpc.primary_user_agent', f'model-pool-{i}'),
            ]
            client = grpcclient_aio.InferenceServerClient(
                url=server_url,
                verbose=self.verbose,
                channel_args=channel_args,
            )
            self._servers[server_url].append(client)
            self._stats.requests_per_channel[self._channel_key(server_url, i)] = 0

    def _channels(self, server_url: str) -> list[grpcclient_aio.InferenceServerClient]:
        """One server's channels; a server a new router dropped is refused, never guessed at."""
        try:
            return self._servers[server_url]
        except KeyError:
            msg = f'server {server_url!r} is no longer in the serving profile'
            raise NoServerError(msg) from None

    async def adopt_router(self, router: ModelRouter) -> None:
        """Serve with ``router`` from now on: open channels to its new servers, close the dropped.

        The swap has no ``await`` in it, so no call sees a router without its channels; a call
        already past routing on a dropped server finishes on the channel it holds, and a retry on
        that server is refused (``NoServerError``).
        """
        if not self._initialized:
            msg = 'AsyncModelPool not initialized - call initialize() first'
            raise RuntimeError(msg)
        wanted = router.urls()
        for server_url in wanted:
            if server_url not in self._servers:
                self._open_channels(server_url)
        self.router = router
        dropped = {u: self._servers.pop(u) for u in list(self._servers) if u not in wanted}
        for server_url, clients in dropped.items():
            self._indexes.pop(server_url, None)
            await self._close_channels(server_url, clients)

    @staticmethod
    async def _close_channels(
        server_url: str, clients: list[grpcclient_aio.InferenceServerClient]
    ) -> None:
        for i, client in enumerate(clients):
            try:
                await client.close()
                logger.debug(f'Closed pool client {server_url}/{i}')
            except CLOSE_ERRORS as e:
                logger.warning(f'Error closing pool client {server_url}/{i}: {e}')

    def _channel_key(self, server_url: str, index: int) -> int | str:
        return index if server_url == self.url else f'{server_url}/{index}'

    async def _get_client_index(self, server_url: str | None = None) -> int:
        """Round-robin client selection among one server's channels."""
        if not self._initialized or self._lock is None:
            msg = 'AsyncModelPool not initialized - call initialize() first'
            raise RuntimeError(msg)
        server_url = server_url or self.url
        async with self._lock:
            idx = self._indexes.get(server_url, 0)
            self._indexes[server_url] = (idx + 1) % self.pool_size
            return idx

    async def _reloading[T](
        self, model_name: str, server_url: str, call: Callable[[], Awaitable[T]]
    ) -> T:
        """Run ``call``; when it fails on the pool's own engine and the model turns out not to be loaded
        (never asked for, idled out or evicted), load it there and run ``call`` once more. A call that
        answers costs nothing extra. A call routed to another server of a serving profile loads
        nothing."""
        if server_url != self.url:
            return await call()
        return await call_reloading(
            (model_name,),
            call,
            errors=(InferenceServerException, RetryExhaustedError),
            failed=lambda outcome: isinstance(outcome, Exception),
            make_room=self._make_room,
            url=server_url,
        )

    async def _next_client(
        self, model_name: str
    ) -> tuple[str, grpcclient_aio.InferenceServerClient]:
        """The server the router picks for ``model_name`` and a channel to it (metadata reads)."""
        with self.router.route(model_name) as route:
            return route.url, self._channels(route.url)[await self._get_client_index(route.url)]

    async def infer(
        self,
        model_name: str,
        inputs: list,
        outputs: list,
        timeout: float = 30.0,
        retries: int = 2,
    ) -> Any:
        """
        Inference with automatic backpressure and client selection.

        Args:
            model_name: Name of the served model
            inputs: List of InferInput objects
            outputs: List of InferRequestedOutput objects
            timeout: Timeout in seconds
            retries: Number of retry attempts on failure

        Returns:
            InferResult from the frame engine

        Raises:
            Exception: If inference fails after all retries
        """
        if not self._initialized or self._semaphore is None:
            raise RuntimeError('AsyncModelPool not initialized. Call initialize() first.')

        semaphore = self._semaphore
        with self.router.route(model_name) as route:
            return await self._reloading(
                model_name,
                route.url,
                lambda: self._infer_on(
                    route.url, semaphore, model_name, inputs, outputs, timeout, retries
                ),
            )

    async def _infer_on(
        self,
        server_url: str,
        semaphore: asyncio.Semaphore,
        model_name: str,
        inputs: list,
        outputs: list,
        timeout: float,
        retries: int,
    ) -> Any:
        # Backpressure, bounded: a call that finds no free slot within its own timeout fails like
        # an exhausted retry (503) instead of waiting behind the others without limit.
        try:
            async with asyncio.timeout(timeout):
                await semaphore.acquire()
        except TimeoutError as exc:
            msg = (
                f'stage=model_pool cause=semaphore waited_s={timeout:.1f} '
                f'all {self.max_concurrent} call slots are busy'
            )
            raise RetryExhaustedError(msg) from exc

        # Track active requests
        self._stats.active_requests += 1
        self._stats.peak_active_requests = max(
            self._stats.peak_active_requests, self._stats.active_requests
        )

        self._stats.total_requests += 1
        start_time = time.perf_counter()
        last_error = None

        try:
            for attempt in range(retries + 1):
                try:
                    # Get client via round-robin
                    client_idx = await self._get_client_index(server_url)
                    client = self._channels(server_url)[client_idx]
                    self._stats.requests_per_channel[self._channel_key(server_url, client_idx)] += 1

                    # Execute inference
                    result = await client.infer(
                        model_name,
                        inputs,
                        outputs=outputs,
                        headers=engine_headers(),
                        client_timeout=timeout,
                    )

                    # Success
                    elapsed_ms = (time.perf_counter() - start_time) * 1000
                    self._stats.successful_requests += 1
                    self._stats.total_latency_ms += elapsed_ms

                    return result

                except InferenceServerException as e:
                    last_error = e
                    if note_refused_sign_in(e) or not is_retryable_error(e):
                        break
                    if attempt < retries:
                        # Exponential backoff: 10ms, 20ms, 40ms...
                        await asyncio.sleep(0.01 * (2**attempt))
                        logger.debug(f'Retry {attempt + 1}/{retries} for {model_name}: {e}')
                    continue
                except Exception:
                    self._stats.failed_requests += 1
                    raise

            # All retries failed
            self._stats.failed_requests += 1
            if last_error is not None:
                raise last_error
            raise RuntimeError(f'Inference failed for {model_name} after {retries} retries')

        finally:
            self._stats.active_requests -= 1
            semaphore.release()

    async def get_model_output_names(self, model_name: str, timeout: float = 10.0) -> list[str]:
        """Output tensor names from the model's frame engine metadata.

        Lets callers request an optional output (e.g. a detector's
        backbone feature map) only when the loaded model actually has it.
        Raises on any frame engine error — callers decide how to degrade.
        """
        return await self._metadata_names(model_name, 'outputs', timeout)

    async def get_model_output_shape(
        self, model_name: str, output_name: str, timeout: float = 10.0
    ) -> tuple[int, ...]:
        """The shape the model DECLARES for ``output_name`` (``-1`` for a dynamic dim,
        batch axis included), cached for ``MODEL_INFO_TTL_S``. Raises when the model has no
        such output."""
        now = time.monotonic()
        key = (model_name, output_name)
        cached = self._output_shapes.get(key)
        if cached is not None and cached[0] > now:
            return cached[1]
        if not self._initialized:
            raise RuntimeError('AsyncModelPool not initialized. Call initialize() first.')
        server_url, client = await self._next_client(model_name)
        metadata = await self._reloading(
            model_name,
            server_url,
            lambda: client.get_model_metadata(
                model_name, as_json=True, headers=engine_headers(), client_timeout=timeout
            ),
        )
        for tensor in metadata.get('outputs', []):
            if tensor.get('name') == output_name:
                shape = tuple(int(d) for d in tensor.get('shape', []))
                self._output_shapes[key] = (now + MODEL_INFO_TTL_S, shape)
                return shape
        msg = f"model '{model_name}' declares no '{output_name}' output"
        raise ValueError(msg)

    async def _metadata_names(self, model_name: str, key: str, timeout: float) -> list[str]:
        if not self._initialized:
            raise RuntimeError('AsyncModelPool not initialized. Call initialize() first.')
        server_url, client = await self._next_client(model_name)
        metadata = await self._reloading(
            model_name,
            server_url,
            lambda: client.get_model_metadata(
                model_name, as_json=True, headers=engine_headers(), client_timeout=timeout
            ),
        )
        return [str(t.get('name', '')) for t in metadata.get(key, [])]

    def get_stats(self) -> dict[str, Any]:
        """Get pool statistics."""
        return {
            'total_requests': self._stats.total_requests,
            'successful_requests': self._stats.successful_requests,
            'failed_requests': self._stats.failed_requests,
            'avg_latency_ms': round(self._stats.avg_latency_ms, 2),
            'success_rate': round(self._stats.success_rate, 2),
            'active_requests': self._stats.active_requests,
            'peak_active_requests': self._stats.peak_active_requests,
            'requests_per_channel': dict(self._stats.requests_per_channel),
            'pool_size': self.pool_size,
            'max_concurrent': self.max_concurrent,
            'url': self.url,
        }

    async def health_check(self) -> bool:
        """Check if all clients are healthy."""
        if not self._initialized:
            return False

        try:
            # Check first client (they all connect to same server)
            return bool(await self._first_server().is_server_live(headers=engine_headers()))
        except (InferenceServerException, OSError) as e:
            note_refused_sign_in(e)
            logger.error(f'Health check failed: {e}')
            return False

    async def is_model_ready(
        self, model_name: str, *, client_timeout: float = READY_TIMEOUT_S
    ) -> bool:
        """Is ``model_name`` READY on the server -- ``False`` on any error
        (not initialized, unreachable, unknown model, no answer within ``client_timeout``) rather
        than raising, so a startup gate can treat "can't tell" the same as "not ready"."""
        if not self._initialized:
            return False
        try:
            return bool(
                await self._first_server().is_model_ready(
                    model_name, headers=engine_headers(), client_timeout=client_timeout
                )
            )
        except (InferenceServerException, OSError) as e:
            note_refused_sign_in(e)
            logger.warning(f'is_model_ready({model_name!r}) failed: {e}')
            return False

    async def probe_model_ready(
        self, model_name: str, *, channel: int = 0, timeout: float | None = None
    ) -> bool:
        """Ask one channel of the first server whether ``model_name`` is READY.

        Unlike :meth:`is_model_ready`, a call that could not be delivered (a refused or reset
        connection, a GOAWAY, a timeout) raises: "the server answered not ready" and "the server
        could not be asked" are different facts, and the caller decides what each one costs.
        ``channel`` picks the channel (modulo the pool size), so a retry can use another one.

        Raises:
            RuntimeError: the pool is not initialized.
            InferenceServerException: the call failed (``status()`` is the gRPC code).
            OSError: the socket failed.
        """
        if not self._initialized:
            raise RuntimeError('AsyncModelPool not initialized. Call initialize() first.')
        clients = self._servers[self.router.urls()[0]]
        return bool(
            await clients[channel % len(clients)].is_model_ready(
                model_name, headers=engine_headers(), client_timeout=timeout
            )
        )

    async def close(self) -> None:
        """Close all client connections."""
        if not self._initialized:
            return

        for server_url, clients in self._servers.items():
            await self._close_channels(server_url, clients)

        self._servers.clear()
        self._initialized = False
        logger.info(f'AsyncModelPool closed (final stats: {self.get_stats()})')
