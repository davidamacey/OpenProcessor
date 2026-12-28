"""Shared FastAPI exception-handler bodies, kept out of ``src/main.py`` so
the app-factory module stays under the repo's LOC ratchet.

Each function here is the *body* of an ``@application.exception_handler``
registration in ``src/main.py`` -- registration stays in ``main.py`` (it
needs the live ``application`` instance), but the response-construction
logic lives in exactly one place per exception type.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from fastapi.responses import JSONResponse

from src.config.engine_client import REFUSED_MESSAGE
from src.core.cache_headers import keep_share_refusal_out_of_caches
from src.core.logging import get_logger, get_request_id
from src.core.request_path import logged_path
from src.schemas.curation.config_common import error_body


if TYPE_CHECKING:
    from fastapi import Request

    from src.clients.engine_control import EngineControlError
    from src.config.faces import FacesDisabledError
    from src.core.exceptions import EngineUnavailableError, RequestRejectedError
    from src.domain.wire_ids import WireIdError
    from src.schemas.curation.config_common import ResidentModel
    from src.utils.retry import FrameEngineDeadlineError, RetryExhaustedError
    from src.utils.upstream_errors import UpstreamError


logger = get_logger(__name__)

FRAME_ENGINE_UNAVAILABLE_RETRY_AFTER_SECONDS = 5
#: An engine restart is ready again in seconds (the engine's own start-up), a model-server restart
#: in about half a minute: the bulk run's sender retries with its own backoff on top of this hint.
ENGINE_UNAVAILABLE_RETRY_AFTER_SECONDS = 5
#: No model is unloaded to make room within 30 s of its last use, so an earlier retry finds the same card.
MODEL_MEMORY_FULL_RETRY_AFTER_SECONDS = 30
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

    A load the card cannot hold is not an outage, nor is a refused sign-in; each gets its own
    typed answer.
    """
    # Imported here: engine_control rests on tritonclient, which this module does not need to load.
    from src.clients.engine_control import EngineControlError
    from src.utils.retry import note_refused_sign_in

    if note_refused_sign_in(exc):
        return _credentials_refused_response(request)
    if isinstance(exc, EngineControlError) and exc.card_full:
        return await _model_memory_full_response(request, exc)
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


def _credentials_refused_response(request: Request) -> JSONResponse:
    """The engine refused this server's sign-in -> 503 ``engine_credentials_refused``, with no
    ``Retry-After``: the same secret is refused again."""
    req_id = get_request_id()
    logger.warning(
        'engine_credentials_refused',
        request_id=req_id,
        method=request.method,
        path=logged_path(request),
    )
    detail = error_body('engine_credentials_refused', REFUSED_MESSAGE)
    return JSONResponse(status_code=503, content={'detail': detail, 'request_id': req_id})


async def _resident_models(keep: frozenset[str]) -> list[ResidentModel] | None:
    """The models the engine holds loaded; ``None`` when it cannot be asked in time."""
    # Imported here for the reason given in frame_engine_unavailable_response.
    from src.clients.engine_control import EngineControlError
    from src.services.models import residency

    try:
        async with asyncio.timeout(MODELS_PROBE_TIMEOUT_S):
            return await residency.resident_models(keep)
    except (EngineControlError, TimeoutError):
        return None


async def _model_memory_full_response(request: Request, exc: EngineControlError) -> JSONResponse:
    """The card cannot hold a model the call needs and no idle one could make room -> 503 with
    ``Retry-After`` and the typed ``model_memory_full`` detail."""
    req_id = get_request_id()
    logger.warning(
        'model_memory_full',
        request_id=req_id,
        method=request.method,
        path=logged_path(request),
        error=str(exc),
    )
    detail = error_body(
        'model_memory_full',
        'The GPU does not have room for this model now. Retry shortly.',
        needed_mib=exc.needed_mib,
        free_mib=exc.free_mib,
        resident=await _resident_models(exc.keep),
    )
    return JSONResponse(
        status_code=503,
        content={'detail': detail, 'request_id': req_id},
        headers={'Retry-After': str(MODEL_MEMORY_FULL_RETRY_AFTER_SECONDS)},
    )


async def engine_unavailable_response(
    request: Request, exc: EngineUnavailableError
) -> JSONResponse:
    """The frame engine could not take the photos of an ingest request and nothing was stored ->
    503 with ``Retry-After`` and the stable ``code`` (the bulk sender retries a 503 that carries
    ``Retry-After``; a person's upload sees a retryable busy answer, not a 500).

    A refused sign-in answers ``engine_credentials_refused`` with no ``Retry-After`` instead: a sender that
    waited would use up its photos' attempts on a secret that stays wrong."""
    from src.services.models.model_wait import read_models_state
    from src.utils.retry import refused_sign_in_in

    if refused_sign_in_in(exc):
        return _credentials_refused_response(request)
    # A load the engine tried says nothing of the sign-in; else one bounded read of the index asks.
    state = None
    if exc.load_failure is None:
        state = await read_models_state(timeout_s=MODELS_PROBE_TIMEOUT_S)
        if state.refused:
            return _credentials_refused_response(request)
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
    if exc.load_failure is not None:
        content['detail'] = exc.load_failure.sentence()
        content['load_failed'] = {
            'model': exc.load_failure.model,
            'card_full': exc.load_failure.card_full,
        }
    elif state is not None and state.waiting and not state.unreadable:
        # A fresh install or a model-server restart loads the models for minutes: say so, with the
        # count, instead of a bare "unavailable". An unreadable index keeps the plain answer.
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
    if exc.reason == 'engine_credentials_refused':
        return _credentials_refused_response(request)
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
