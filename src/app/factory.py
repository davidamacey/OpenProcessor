"""The FastAPI application factory: middleware, exception handlers and router mounting."""

import time
from collections.abc import Awaitable, Callable
from typing import cast

from asgi_correlation_id import CorrelationIdMiddleware
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic_core import from_json, to_json

from src.app.lifespan import lifespan
from src.config import get_settings
from src.config.accounts import account_settings
from src.config.faces import FacesDisabledError
from src.core.auth import AccessRules, authenticate, install_account_access, refuse_unsigned
from src.core.cors import add_cors
from src.core.db_session import install_database_error_handlers
from src.core.error_handlers import (
    engine_unavailable_response,
    faces_disabled_response,
    frame_engine_deadline_response,
    frame_engine_unavailable_response,
    upstream_unavailable_response,
    wire_id_not_found_response,
)
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger, get_request_id, is_safe_request_id
from src.core.maintenance import MaintenanceMiddleware
from src.core.request_origin import RequestOriginMiddleware
from src.core.request_path import current_scope, logged_path
from src.core.share_paths import is_share_path
from src.core.stream_disconnect import StreamDisconnectMiddleware
from src.core.upload_limits import (
    UploadTooLargeError,
    enforce_file_cap,
    larger_than_photos,
    own_cap,
    request_exceeds_ceiling,
    too_large_response,
    upload_too_large_handler,
)
from src.domain.wire_ids import WireIdError
from src.routers import (
    analyze_router,
    detect_router,
    embed_router,
    faces_router,
    health_router,
    ingest_router,
    models_router,
    ocr_router,
    persons_router,
    query_router,
    search_router,
)
from src.routers._access import required_scope, route_class
from src.routers.api_docs import install_api_docs
from src.routers.curation._mounting import mount_all_curation_routers
from src.routers.internal.ingest import router as internal_ingest_router
from src.routers.internal.phone import router as internal_phone_router
from src.routers.jobs import router as jobs_router
from src.utils.retry import FrameEngineDeadlineError, RetryExhaustedError
from src.utils.upstream_errors import UpstreamError


logger = get_logger(__name__)


def _signed_in(request: Request) -> bool:
    """Whether a person or a key (not a link visitor, not a stranger) made the request."""
    principal = getattr(request.state, 'principal', None)
    return principal is not None and principal.kind != 'link'


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    account_settings()  # refuses a public bind without OP_PUBLIC_URL before the app serves

    application = FastAPI(
        title='OpenProcessor',
        description=(
            'High-performance visual AI service providing object detection, '
            'face recognition, image embeddings, visual search, and OCR. '
            'All inference runs on the GPU frame engine, which decodes each photo once.'
        ),
        version=settings.api_version,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        # FastAPI adds its own /openapi.json as a plain route that skips app-level dependencies;
        # the document is served below, behind authenticate.
        openapi_url=None,
        dependencies=[Depends(authenticate), Depends(enforce_file_cap)],
    )
    install_account_access(application, AccessRules(route_class, required_scope))

    @application.get('/openapi.json', include_in_schema=False)
    def openapi_document() -> JSONResponse:
        return JSONResponse(application.openapi())

    application.exception_handler(UploadTooLargeError)(upload_too_large_handler)
    install_api_docs(application)

    # Added first, so innermost: it must see the error group of an event stream's teardown as raised,
    # before a BaseHTTPMiddleware collapses it.
    application.add_middleware(StreamDisconnectMiddleware)
    application.add_middleware(RequestOriginMiddleware)
    application.add_middleware(
        MaintenanceMiddleware
    )  # inside CORS: its 503 carries the CORS headers
    add_cors(application)

    # Performance Middleware (defined first, runs second in LIFO order)
    @application.middleware('http')
    async def performance_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """
        Monitor request performance, validate file size, and inject timing into response.

        Industry standard: timing included in both header (X-Process-Time) and response body.
        """
        start_time = time.time()
        req_id = get_request_id()  # set by CorrelationIdMiddleware

        # A body larger than any upload the server accepts is refused before it is read.
        # An exception raised in this layer never reaches the exception handlers (it would
        # answer 500), so the 413 is returned. The per-file cap is enforce_file_cap.
        if request.method == 'POST' and request_exceeds_ceiling(request):
            own = own_cap(request.url.path)
            return too_large_response(None if own is None else own // (1024 * 1024))

        if request.method == 'POST' and larger_than_photos(request):
            refusal = await refuse_unsigned(request)
            if refusal is not None:
                return refusal

        response = await call_next(request)

        # Calculate timing
        duration_ms = (time.time() - start_time) * 1000

        # Timing header: only for a signed-in person or key, and never on a share route. An answer to a stranger
        # or a share visitor must not vary with the work behind it: the time tells whether a link exists.
        timed = _signed_in(request) and not is_share_path(request.url.path)
        if timed:
            response.headers['X-Process-Time'] = f'{duration_ms:.2f}ms'

        # Inject timing into JSON response body for core inference endpoints. Curation
        # has its own serializer and wire names.
        content_type = response.headers.get('content-type', '')
        is_inference_endpoint = not request.url.path.startswith('/curation') and any(
            path in request.url.path
            for path in [
                '/detect',
                '/faces',
                '/embed',
                '/search',
                '/ingest',
                '/analyze',
                '/ocr',
            ]
        )

        if 'application/json' in content_type and is_inference_endpoint:
            # Read response body
            # Starlette's call_next always hands back a streaming response.
            streaming = cast('StreamingResponse', response)
            body_chunks = [chunk async for chunk in streaming.body_iterator]
            body = b''.join(c.encode() if isinstance(c, str) else bytes(c) for c in body_chunks)

            try:
                data = from_json(body)
            except ValueError:
                # Not JSON after all (from_json raises only ValueError for a bad document): sent as it came.
                return Response(
                    content=body,
                    status_code=response.status_code,
                    headers=dict(response.headers),
                    media_type=content_type,
                )
            if isinstance(data, dict):
                data['total_time_ms'] = round(duration_ms, 2)
                data['request_id'] = req_id
            body = to_json(data, inf_nan_mode='null')

            # Build new headers without content-length (will be recalculated)
            new_headers = {
                k: v for k, v in response.headers.items() if k.lower() != 'content-length'
            }

            # Create new response with modified body
            return Response(
                content=body,
                status_code=response.status_code,
                headers=new_headers,
                media_type='application/json',
            )

        # Log slow requests with request ID for correlation
        if duration_ms > settings.slow_request_threshold_ms:
            logger.warning(
                'slow_request',
                request_id=req_id,
                method=request.method,
                path=logged_path(request),
                duration_ms=round(duration_ms, 2),
            )

        return response

    application.exception_handler(RetryExhaustedError)(frame_engine_unavailable_response)
    application.exception_handler(FrameEngineDeadlineError)(frame_engine_deadline_response)
    application.exception_handler(UpstreamError)(upstream_unavailable_response)
    application.exception_handler(FacesDisabledError)(faces_disabled_response)
    application.exception_handler(EngineUnavailableError)(engine_unavailable_response)
    application.exception_handler(WireIdError)(wire_id_not_found_response)
    install_database_error_handlers(application)

    # Global Exception Handler - include request ID for debugging
    @application.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Handle uncaught exceptions with request context for debugging."""
        req_id = get_request_id()
        logger.error(
            'unhandled_exception',
            request_id=req_id,
            method=request.method,
            path=logged_path(request),
            error_type=type(exc).__name__,
            error=str(exc),
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={
                'detail': 'Internal server error',
                'request_id': req_id,
            },
            headers={'X-Request-ID': req_id},
        )

    @application.middleware('http')
    async def http_duration_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Record per-request latency into the Prometheus histogram."""
        from src.core.metrics import HTTP_REQUEST_DURATION_SECONDS

        started = time.monotonic()
        # Inside the correlation-id middleware and outside authentication (a dependency) and the
        # routing, so a statement of the auth preamble sees the scope too.
        current_scope.set(request.scope)
        response = await call_next(request)
        # FastAPI populates scope['route'] once a route has matched. For
        # 404s (no match) fall back to a low-cardinality truncation of
        # the raw path (first 2 segments) so the label space isn't
        # exploded by `/whatever/<random-id>` misses.
        route_obj = request.scope.get('route')
        route_template = getattr(route_obj, 'path', None)
        if not route_template:
            segments = request.url.path.strip('/').split('/')
            route_template = '/' + '/'.join(segments[:2]) if segments and segments[0] else '/'
        HTTP_REQUEST_DURATION_SECONDS.labels(
            method=request.method,
            route=route_template,
            status=str(response.status_code),
        ).observe(time.monotonic() - started)
        return response

    # Outermost, so every other middleware and handler sees the id (get_request_id()). The
    # id is validated, not trusted: it is echoed in the response and written to logs.
    application.add_middleware(
        CorrelationIdMiddleware, header_name='X-Request-ID', validator=is_safe_request_id
    )

    # Include Routers - Clean API structure without track naming
    application.include_router(health_router)  # /live, /ready - probes
    application.include_router(detect_router)  # /detect - Object detection
    application.include_router(faces_router)  # /faces - Face detection/recognition
    application.include_router(persons_router)  # /persons - Person management
    application.include_router(embed_router)  # /embed - CLIP embeddings
    application.include_router(search_router)  # /search - Visual similarity search
    application.include_router(ingest_router)  # /ingest - Data ingestion
    application.include_router(analyze_router)  # /analyze - Combined analysis
    application.include_router(query_router)  # /query - Data retrieval
    application.include_router(ocr_router)  # /ocr - Text extraction
    application.include_router(models_router)  # /models - Model management
    application.include_router(jobs_router)  # /jobs - Deployment-level jobs (read only)
    application.include_router(internal_ingest_router)  # /internal/ingest/v1 - from the Rust front
    application.include_router(internal_phone_router)  # /internal/phone/v1 - from tusd's hooks
    mount_all_curation_routers(application)  # /curation: global routes + /projects/{project}/...

    # The curation metric registry (src.services.curation.metrics) registers
    # Counter/Histogram objects on the prometheus_client default REGISTRY at
    # import time; import it here so its module-level side effects run even
    # if no curation route has been hit yet — the existing /metrics endpoint
    # (src.routers.health) picks them up automatically via generate_latest().
    import src.services.curation.metrics  # noqa: F401  # import registers the metrics on the default registry

    return application
