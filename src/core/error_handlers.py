"""Shared FastAPI exception-handler bodies, kept out of ``src/main.py`` so
the app-factory module stays under the repo's LOC ratchet.

Each function here is the *body* of an ``@application.exception_handler``
registration in ``src/main.py`` -- registration stays in ``main.py`` (it
needs the live ``application`` instance), but the response-construction
logic lives in exactly one place per exception type.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi.responses import JSONResponse

from src.core.cache_headers import keep_share_refusal_out_of_caches
from src.core.logging import get_logger, get_request_id
from src.core.request_path import logged_path


if TYPE_CHECKING:
    from fastapi import Request

    from src.config.faces import FacesDisabledError
    from src.core.exceptions import EngineUnavailableError, RequestRejectedError
    from src.domain.wire_ids import WireIdError
    from src.utils.retry import FrameEngineDeadlineError, RetryExhaustedError
    from src.utils.upstream_errors import UpstreamError


logger = get_logger(__name__)

FRAME_ENGINE_UNAVAILABLE_RETRY_AFTER_SECONDS = 5
#: An engine restart is ready again in seconds (the engine's own start-up), a model-server restart
#: in about half a minute: the bulk run's sender retries with its own backoff on top of this hint.
ENGINE_UNAVAILABLE_RETRY_AFTER_SECONDS = 5
#: The models read in a 503 answer must not hold the answer up when the frame engine is the thing that is down.
MODELS_PROBE_TIMEOUT_S = 2.0


async def frame_engine_unavailable_response(
    request: Request, exc: RetryExhaustedError
) -> JSONResponse:
    """The frame engine unreachable after retries (gRPC UNAVAILABLE / connection
    refused / etc.) -> 503, not a bare 500.

    Registered ahead of the generic ``Exception`` handler in
    ``src/main.py``, and every core route (``/detect``, ``/faces/*``,
    ``/embed/*``, ``/ocr/*``, ``/analyze``) re-raises
    :class:`RetryExhaustedError` unchanged instead of wrapping it in a
    generic ``HTTPException``, so this is the single place that decides
    the status code and ``Retry-After`` value for a frame engine outage.
    """
    req_id = get_request_id()
    logger.warning(
        'engine_unavailable',
        request_id=req_id,
        method=request.method,
        path=logged_path(request),
        error_type=type(exc).__name__,
        error=str(exc),
    )
    return JSONResponse(
        status_code=503,
        content={
            'detail': 'Inference backend (frame engine) is temporarily unavailable; retry shortly',
            'request_id': req_id,
        },
        headers={
            'Retry-After': str(FRAME_ENGINE_UNAVAILABLE_RETRY_AFTER_SECONDS),
        },
    )


async def engine_unavailable_response(
    request: Request, exc: EngineUnavailableError
) -> JSONResponse:
    """The frame engine could not take the photos of an ingest request and nothing was stored ->
    503 with ``Retry-After`` and the stable ``code`` (the bulk sender retries a 503 that carries
    ``Retry-After``; a person's upload sees a retryable busy answer, not a 500)."""
    from src.services.models.model_wait import read_models_state

    req_id = get_request_id()
    logger.warning(
        'engine_unavailable',
        request_id=req_id,
        path=logged_path(request),
        error=str(exc),
        stage_timeout=exc.stage_timeout,
    )
    detail = 'The image engine is temporarily unavailable; retry shortly'
    if exc.stage_timeout:
        detail = f'The image engine did not answer in time ({exc.stage_timeout}); retry shortly'
    content: dict[str, object] = {
        'detail': detail,
        'code': 'engine_unavailable',
        'request_id': req_id,
    }
    # A fresh install or a model-server restart loads the models for minutes: say so, with the
    # count, instead of a bare "unavailable". An unreadable index keeps the plain answer.
    state = await read_models_state(timeout_s=MODELS_PROBE_TIMEOUT_S)
    if state.waiting and not state.unreadable:
        content['detail'] = f'{state.summary()}; retry shortly'
        content['models'] = state.detail()
    return JSONResponse(
        status_code=503,
        content=content,
        headers={
            'Retry-After': str(ENGINE_UNAVAILABLE_RETRY_AFTER_SECONDS),
            'X-Request-ID': req_id,
        },
    )


async def frame_engine_deadline_response(
    request: Request, exc: FrameEngineDeadlineError
) -> JSONResponse:
    """The frame engine accepted the call but did not answer within the client deadline -> 504."""
    req_id = get_request_id()
    logger.warning(
        'frame_engine_deadline_exceeded',
        request_id=req_id,
        method=request.method,
        path=logged_path(request),
        error=str(exc),
    )
    return JSONResponse(
        status_code=504,
        content={
            'detail': 'Inference backend (frame engine) did not answer in time',
            'request_id': req_id,
            'error_type': type(exc).__name__,
        },
    )


async def upstream_unavailable_response(request: Request, exc: UpstreamError) -> JSONResponse:
    """A backing service (the database or the engine) failed -> 503 with the stable ``reason``,
    not a bare 500 and never an empty success."""
    req_id = get_request_id()
    logger.warning(
        'upstream_unavailable',
        request_id=req_id,
        method=request.method,
        path=logged_path(request),
        service=exc.service,
        reason=exc.reason,
    )
    return JSONResponse(
        status_code=503,
        content={
            'detail': f'{exc.service} is temporarily unavailable; retry shortly',
            'reason': exc.reason,
            'request_id': req_id,
        },
        headers={
            'Retry-After': str(FRAME_ENGINE_UNAVAILABLE_RETRY_AFTER_SECONDS),
        },
    )


async def request_rejected_response(request: Request, exc: RequestRejectedError) -> JSONResponse:
    """A service refused the request -> the status and ``{"detail": ...}`` body it
    carries, the same response an ``HTTPException`` with that status and detail gives."""
    return keep_share_refusal_out_of_caches(
        request,
        JSONResponse(
            status_code=exc.status_code, content={'detail': exc.detail}, headers=exc.headers
        ),
    )


async def wire_id_not_found_response(_request: Request, exc: WireIdError) -> JSONResponse:
    """An id that is not a wire id names no item or image: 404, the answer the read routes give an
    id that is well formed but unknown. A client's bad id is never the 500 catch-all."""
    return JSONResponse(status_code=404, content={'detail': str(exc)})


async def faces_disabled_response(request: Request, exc: FacesDisabledError) -> JSONResponse:
    """A face route was called while ``OP_FACES_ENABLED=false`` -> 400, the status every
    other switched-off feature answers (the project's scores, semantic search and projection
    features). The body is the ``detail`` they send plus a stable
    ``error`` code and the ``request_id`` the other core handlers carry."""
    req_id = get_request_id()
    logger.info('faces_disabled_refused', method=request.method, path=logged_path(request))
    return JSONResponse(
        status_code=400,
        content={'detail': str(exc), 'error': 'faces_disabled', 'request_id': req_id},
    )
