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

from src.core.logging import get_logger, get_request_id


if TYPE_CHECKING:
    from fastapi import Request

    from src.clients.occ import OCCFinalConflictError
    from src.config.faces import FacesDisabledError
    from src.core.exceptions import EngineUnavailableError, RequestRejectedError
    from src.domain.nested_limit import NestedLimitError
    from src.domain.wire_ids import WireIdError
    from src.utils.retry import RetryExhaustedError, TritonDeadlineError
    from src.utils.upstream_errors import UpstreamError


logger = get_logger(__name__)

TRITON_UNAVAILABLE_RETRY_AFTER_SECONDS = 5
#: An engine restart is ready again in seconds (the engine's own start-up), a model-server restart
#: in about half a minute: the bulk run's sender retries with its own backoff on top of this hint.
ENGINE_UNAVAILABLE_RETRY_AFTER_SECONDS = 5
#: The models read in a 503 answer must not hold the answer up when Triton is the thing that is down.
MODELS_PROBE_TIMEOUT_S = 2.0


async def triton_unavailable_response(request: Request, exc: RetryExhaustedError) -> JSONResponse:
    """Triton unreachable after retries (gRPC UNAVAILABLE / connection
    refused / etc.) -> 503, not a bare 500.

    Registered ahead of the generic ``Exception`` handler in
    ``src/main.py``, and every core route (``/detect``, ``/faces/*``,
    ``/embed/*``, ``/ocr/*``, ``/analyze``) re-raises
    :class:`RetryExhaustedError` unchanged instead of wrapping it in a
    generic ``HTTPException``, so this is the single place that decides
    the status code and ``Retry-After`` value for a Triton outage.
    """
    req_id = get_request_id()
    logger.warning(
        'triton_unavailable',
        request_id=req_id,
        method=request.method,
        path=request.url.path,
        error_type=type(exc).__name__,
        error=str(exc),
    )
    return JSONResponse(
        status_code=503,
        content={
            'detail': 'Inference backend (Triton) is temporarily unavailable; retry shortly',
            'request_id': req_id,
        },
        headers={
            'Retry-After': str(TRITON_UNAVAILABLE_RETRY_AFTER_SECONDS),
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
    logger.warning('engine_unavailable', request_id=req_id, path=request.url.path, error=str(exc))
    content: dict[str, object] = {
        'detail': 'The image engine is temporarily unavailable; retry shortly',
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


async def triton_deadline_response(request: Request, exc: TritonDeadlineError) -> JSONResponse:
    """Triton accepted the call but did not answer within the client deadline -> 504."""
    req_id = get_request_id()
    logger.warning(
        'triton_deadline_exceeded',
        request_id=req_id,
        method=request.method,
        path=request.url.path,
        error=str(exc),
    )
    return JSONResponse(
        status_code=504,
        content={
            'detail': 'Inference backend (Triton) did not answer in time',
            'request_id': req_id,
            'error_type': type(exc).__name__,
        },
    )


async def upstream_unavailable_response(request: Request, exc: UpstreamError) -> JSONResponse:
    """A backing service (OpenSearch) failed -> 503 with the stable ``reason``,
    not a bare 500 and never an empty success."""
    req_id = get_request_id()
    logger.warning(
        'upstream_unavailable',
        request_id=req_id,
        method=request.method,
        path=request.url.path,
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
            'Retry-After': str(TRITON_UNAVAILABLE_RETRY_AFTER_SECONDS),
        },
    )


async def request_rejected_response(_request: Request, exc: RequestRejectedError) -> JSONResponse:
    """A service refused the request -> the status and ``{"detail": ...}`` body it
    carries, the same response an ``HTTPException`` with that status and detail gives."""
    return JSONResponse(status_code=exc.status_code, content={'detail': exc.detail})


async def wire_id_not_found_response(_request: Request, exc: WireIdError) -> JSONResponse:
    """An id that is not a wire id names no item or image: 404, the answer the read routes give an
    id that is well formed but unknown. A client's bad id is never the 500 catch-all."""
    return JSONResponse(status_code=404, content={'detail': str(exc)})


async def faces_disabled_response(request: Request, exc: FacesDisabledError) -> JSONResponse:
    """A face route was called while ``OP_FACES_ENABLED=false`` -> 400, the status every
    other switched-off feature answers (``OP_SCORES_ENABLED``, ``OP_SEMANTIC_SEARCH_ENABLED``,
    ``OP_VIZ_PROJECTION_ENABLED``). The body is the ``detail`` they send plus a stable
    ``error`` code and the ``request_id`` the other core handlers carry."""
    req_id = get_request_id()
    logger.info('faces_disabled_refused', method=request.method, path=request.url.path)
    return JSONResponse(
        status_code=400,
        content={'detail': str(exc), 'error': 'faces_disabled', 'request_id': req_id},
    )


async def nested_limit_response(request: Request, exc: NestedLimitError) -> JSONResponse:
    """A write the nested-document limit refused (OpenSearch k-NN issue 3623) -> 422 carrying the
    limit, the item's numbers and the crop id. Registered ahead of the generic ``Exception``
    handler, so no route turns it into a 404 or a 500."""
    logger.warning(
        'nested_limit_refused',
        request_id=get_request_id(),
        method=request.method,
        path=request.url.path,
        crop_id=exc.doc_id,
        nested_docs=exc.nested_docs,
    )
    return JSONResponse(status_code=422, content={'detail': exc.detail()})


async def occ_final_conflict_response(request: Request, exc: OCCFinalConflictError) -> JSONResponse:
    """A human-write route re-raised an exhausted-retry OCC conflict -> 409, so the labeler can
    tell "someone else edited this concurrently" from an opaque 500. Registered ahead of the
    generic ``Exception`` handler."""
    req_id = get_request_id()
    logger.warning(
        'occ_final_conflict',
        request_id=req_id,
        method=request.method,
        path=request.url.path,
        doc_id=exc.doc_id,
        retries=exc.retries,
    )
    return JSONResponse(
        status_code=409,
        content={
            'detail': 'concurrent write conflict; refresh and retry',
            'doc_id': exc.doc_id,
            'retries': exc.retries,
            'request_id': req_id,
        },
        headers={'X-Request-ID': req_id},
    )
