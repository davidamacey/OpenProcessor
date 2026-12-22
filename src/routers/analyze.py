"""
Combined Analysis Router - the branches you name, in one request.

Runs the branches of a ``plan`` (object detection, face recognition, the core encoder's embeddings,
OCR) on an image in one engine call.

Endpoints:
- POST /analyze - All models on single image
- POST /analyze/batch - Batch combined analysis
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile

from src.config.faces import faces_enabled
from src.core.exceptions import EngineUnavailableError, RequestRejectedError
from src.routers._errors import server_error
from src.schemas.analyze import AnalyzePlan, AnalyzeResponse, BatchAnalyzeResponse
from src.services.analyze_pipeline import (
    BatchTotals,
    analyze_batch_item,
    analyze_single_image,
    check_plan,
    plan_request,
    query_plan_refusal,
    removed_flag_refusal,
)
from src.utils.retry import RetryExhaustedError
from src.utils.upstream_errors import UpstreamError


logger = logging.getLogger(__name__)

PLAN_FIELD = (
    'The branches to run, as JSON: {"branches": ["detect", "faces"], "if_detected": '
    '{"faces": ["person"]}}. Branches: detect, embed_frame, embed_crops, faces, face_embed, ocr; '
    '"if_detected" (faces and ocr only) runs the branch when the detector finds one of the classes. '
    'Without a plan: '
)


#: The ``plan`` field's schema in the contract: a string that holds an :class:`AnalyzePlan` as JSON
#: (OpenAPI 3.1 ``contentMediaType`` + ``contentSchema``), so a client type is generated from it.
PLAN_SCHEMA = {
    'contentMediaType': 'application/json',
    'contentSchema': AnalyzePlan.model_json_schema(),
}


async def refuse_removed_flags(request: Request) -> None:
    """422 for a request that sends a flag the ``plan`` replaced (naming the replacement) or the
    ``plan`` itself in the query string, where it would be ignored."""
    if (refusal := query_plan_refusal(request.query_params.keys())) is not None:
        raise refusal
    names = [*request.query_params.keys(), *(await request.form()).keys()]
    if (refusal := removed_flag_refusal(names)) is not None:
        raise refusal


router = APIRouter(
    prefix='/analyze',
    tags=['Combined Analysis'],
    dependencies=[Depends(refuse_removed_flags)],
)


# =============================================================================
# Endpoints
# =============================================================================


@router.post('', response_model=AnalyzeResponse)
async def analyze_image(
    image: Annotated[UploadFile, File(description='Image file (JPEG/PNG)')],
    plan: Annotated[
        str | None,
        Form(description=PLAN_FIELD + 'detect, faces, ocr.', json_schema_extra=PLAN_SCHEMA),
    ] = None,
    confidence: Annotated[
        float, Query(ge=0.0, le=1.0, description='Minimum YOLO detection confidence')
    ] = 0.25,
    face_confidence: Annotated[
        float, Query(ge=0.1, le=0.99, description='Minimum face detection confidence')
    ] = 0.5,
) -> AnalyzeResponse:
    """
    Run the branches of a plan on a single image in one engine call.

    The engine decodes the picture once and runs only the branches the plan names. Each branch
    answers in ``branches``: ``ok``, ``skipped`` (its ``if_detected`` condition did not hold; null
    output, not a failure) or ``error`` (null output). The answer is 502 only when every branch that
    could run failed. A plan the route cannot
    run exactly as written is refused 422 (``plan_invalid``).

    Args:
        image: Image file (JPEG/PNG)
        plan: The branches to run (JSON, see the field), default detect, faces and ocr
        confidence: Minimum YOLO detection confidence (default: 0.25)
        face_confidence: Minimum face detection confidence (default: 0.5)

    Returns:
        The outputs of the branches that ran.
    """
    filename = image.filename or 'uploaded_image'
    requested = plan_request(plan)
    await check_plan('analyze', requested)

    try:
        image_bytes = await image.read()

        if not image_bytes:
            raise HTTPException(status_code=400, detail='Empty image file')

        return await analyze_single_image(
            image_bytes,
            requested=requested,
            confidence=confidence,
            face_confidence=face_confidence,
        )

    except HTTPException:
        raise
    except (EngineUnavailableError, UpstreamError, RequestRejectedError, RetryExhaustedError):
        raise
    except Exception as e:
        logger.error(f'Analysis failed for {filename}: {e}')
        raise server_error(500, 'Analysis failed', e) from e


@router.post('/batch', response_model=BatchAnalyzeResponse)
async def analyze_batch(
    images: Annotated[list[UploadFile], File(description='Image files (JPEG/PNG), max 32')],
    plan: Annotated[
        str | None,
        Form(description=PLAN_FIELD + 'detect, faces.', json_schema_extra=PLAN_SCHEMA),
    ] = None,
    include_full_results: Annotated[
        bool, Query(description='Include full detection/face lists (can be large)')
    ] = False,
    confidence: Annotated[
        float, Query(ge=0.0, le=1.0, description='Minimum YOLO detection confidence')
    ] = 0.25,
) -> BatchAnalyzeResponse:
    """
    Run the branches of a plan on multiple images in batch.

    Processes up to 32 images in a single request with one plan. By default, returns
    summary statistics. Set include_full_results=True for complete data, which a plan with
    embed_frame, embed_crops or face_embed needs (they return vectors).

    For large batches (50K+ images), use the ingest endpoint instead.

    Args:
        images: List of image files (max 32)
        plan: The branches to run (JSON, see the field), default detect and faces
        include_full_results: Include full detection/face lists
        confidence: Minimum YOLO detection confidence

    Returns:
        Batch analysis results with per-image summaries.
    """
    MAX_BATCH = 32

    if len(images) > MAX_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f'Batch size {len(images)} exceeds maximum {MAX_BATCH}',
        )

    requested = plan_request(plan)
    await check_plan('analyze_batch', requested, full_results=include_full_results)

    if len(images) == 0:
        return BatchAnalyzeResponse(
            status='success',
            total_images=0,
            processed_images=0,
            failed_images=0,
            results=[],
            faces_enabled=faces_enabled(),
        )

    results = []
    failures = []
    totals = BatchTotals()

    for idx, img in enumerate(images):
        filename = img.filename or f'image_{idx}'

        try:
            image_bytes = await img.read()

            if not image_bytes:
                failures.append(
                    {
                        'filename': filename,
                        'index': idx,
                        'error': 'Empty image file',
                    }
                )
                continue

            results.append(
                await analyze_batch_item(
                    image_bytes,
                    filename=filename,
                    idx=idx,
                    totals=totals,
                    requested=requested,
                    include_full_results=include_full_results,
                    confidence=confidence,
                )
            )

        except Exception as e:  # batch boundary: a failed file is a failures entry, the rest go on
            logger.warning(f'Analysis failed for {filename}: {e}', exc_info=True)
            failures.append(
                {
                    'filename': filename,
                    'index': idx,
                    'error': str(e),
                }
            )

    return BatchAnalyzeResponse(
        status='success' if results else 'all_failed',
        total_images=len(images),
        processed_images=len(results),
        failed_images=len(failures),
        results=results,
        failures=failures if failures else None,
        total_detections=totals.detections,
        total_faces=totals.faces,
        images_with_text=totals.images_with_text,
        faces_enabled=faces_enabled(),
    )
