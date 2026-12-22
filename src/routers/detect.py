"""
Object Detection Router - the frame engine decodes the picture, Triton runs the detector.

Provides YOLO object detection:
- the engine decodes the client's bytes once and letterboxes them on the GPU
- TensorRT fused detector (NMS in the engine)

Mapping of the answer: see :mod:`src.services.engine_inference` (detections come from ``det_boxes``,
``det_scores``, ``det_classes`` and ``letterbox``; the image size from ``size``).

Endpoints:
- POST /detect - Single image detection
- POST /detect/batch - Batch detection (up to 64 images)
"""

import logging
from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from src.config.settings import TritonModelConfig
from src.core.db_session import DbSessionDep
from src.core.exceptions import EngineUnavailableError
from src.domain.suppression import MAX_DET, SuppressionRefusedError, SuppressionSettings
from src.routers._errors import server_error
from src.routers._suppression import REFUSED, head_refusal, settings_refusal
from src.schemas.detection import BatchInferenceResult, InferenceResult
from src.services import engine_inference
from src.services.models import residency, suppression as suppression_service
from src.utils.retry import RetryExhaustedError
from src.utils.upstream_errors import UpstreamError


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix='/detect',
    tags=['Object Detection'],
)

# Default model configuration (env-overridable via YOLO_MODEL; both YOLO11
# `_trt_end2end` and `_trt` fused engines are accepted per-request via model_name)
DEFAULT_MODEL = TritonModelConfig.YOLO_MODEL
MAX_BATCH_SIZE = 64

Confidence = Annotated[
    float | None,
    Query(
        ge=0.0,
        le=1.0,
        description="Rows score strictly above this. Default: the model's own (settable per model "
        'with PUT /models/{model_name}/suppression).',
    ),
]
Iou = Annotated[
    float | None,
    Query(
        ge=0.0,
        le=1.0,
        description='A box is dropped when a better one overlaps it above this. Refused (422) for a '
        'model whose head keeps its top rows with no suppression.',
    ),
]
Agnostic = Annotated[
    bool | None,
    Query(
        description='True: classes share one set of boxes; false: each class suppresses alone. '
        'Refused (422) for a model whose head keeps its top rows with no suppression.'
    ),
]
MaxDet = Annotated[int | None, Query(ge=1, le=MAX_DET, description='Rows kept at most per image.')]


async def _asked(
    session: AsyncSession, model_name: str, request: SuppressionSettings
) -> SuppressionSettings:
    """What the engine is asked for: the request over the stored settings over the model's own.

    Raises:
        HTTPException: 404, 409 or 422 for a model that cannot be asked, 422 for a value its head
            cannot take.
        RequestRejectedError: 409 ``model_disabled`` for a model that is turned off.
    """
    residency.refuse_off([model_name], await residency.turned_off())
    try:
        return await suppression_service.for_request(session, model_name, request)
    except suppression_service.ModelHeadError as exc:
        raise head_refusal(exc) from exc
    except SuppressionRefusedError as exc:
        raise settings_refusal(exc, model_name) from exc


@router.post('', response_model=InferenceResult, responses=REFUSED)
async def detect_single(
    image: Annotated[UploadFile, File(description='Image file (JPEG/PNG)')],
    session: DbSessionDep,
    model_name: Annotated[str, Query(description='Triton model name')] = DEFAULT_MODEL,
    confidence: Confidence = None,
    iou: Iou = None,
    agnostic: Agnostic = None,
    max_det: MaxDet = None,
) -> dict[str, Any]:
    """
    Single image object detection (frame engine + Triton TRT).

    Pipeline:
    - GPU decode and letterbox in the frame engine
    - TensorRT fused detector with NMS compiled into the engine
    - Normalized bounding box coordinates [0, 1]

    Args:
        image: Image file (JPEG, PNG)
        model_name: Triton model name (default: settings YOLO_MODEL)
        confidence, iou, agnostic, max_det: this request's suppression, each over the model's own

    Returns:
        Detection results with normalized coordinates and metadata
    """
    filename = image.filename or 'uploaded_image'
    asked = await _asked(
        session, model_name, SuppressionSettings(confidence, iou, agnostic, max_det)
    )

    try:
        image_bytes = await image.read()

        if not image_bytes:
            raise HTTPException(status_code=400, detail='Empty image file')

        return await engine_inference.detect(image_bytes, model_name, asked)

    except ValueError as e:
        logger.warning(f'Invalid image {filename}: {e}')
        raise HTTPException(status_code=400, detail=str(e)) from e

    except (EngineUnavailableError, RetryExhaustedError, UpstreamError):
        raise
    except Exception as e:
        logger.error(f'Detection failed for {filename}: {e}')
        raise server_error(500, 'Detection failed', e) from e


@router.post('/batch', response_model=BatchInferenceResult, responses=REFUSED)
async def detect_batch(
    images: Annotated[list[UploadFile], File(description='Image files (JPEG/PNG), max 64')],
    session: DbSessionDep,
    model_name: Annotated[str, Query(description='Triton model name')] = DEFAULT_MODEL,
    confidence: Confidence = None,
    iou: Iou = None,
    agnostic: Agnostic = None,
    max_det: MaxDet = None,
) -> BatchInferenceResult:
    """
    Batch object detection (frame engine + Triton TRT).

    Processes up to 64 images in a single request for improved throughput.
    Uses batched Triton calls for efficiency.

    Args:
        images: List of image files (max 64)
        model_name: Triton model name (default: settings YOLO_MODEL)
        confidence, iou, agnostic, max_det: this request's suppression, each over the model's own

    Returns:
        Batch results with per-image detections and summary statistics
    """
    if len(images) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f'Batch size {len(images)} exceeds maximum {MAX_BATCH_SIZE}',
        )

    if len(images) == 0:
        return BatchInferenceResult(
            total_images=0,
            processed_images=0,
            failed_images=0,
            results=[],
            status='success',
        )

    asked = await _asked(
        session, model_name, SuppressionSettings(confidence, iou, agnostic, max_det)
    )
    all_results = []
    failed_images = []

    try:
        # Collect image data for batch processing
        images_data = []
        for idx, image in enumerate(images):
            filename = image.filename or f'image_{idx}'
            try:
                image_bytes = await image.read()
                if not image_bytes:
                    failed_images.append(
                        {
                            'filename': filename,
                            'index': idx,
                            'error': 'Empty image file',
                        }
                    )
                    continue
                images_data.append((image_bytes, filename, idx))
            except (
                OSError,
                ValueError,
            ) as e:  # UploadFile.read: a failed spool read, or a closed file
                logger.warning(f'Failed to read {filename}: {e}')
                failed_images.append(
                    {
                        'filename': filename,
                        'index': idx,
                        'error': str(e),
                    }
                )

        if not images_data:
            return BatchInferenceResult(
                total_images=len(images),
                processed_images=0,
                failed_images=len(failed_images),
                results=[],
                failures=failed_images,
                status='all_failed',
            )

        # Process each image through the engine and the fused TensorRT detector
        for image_bytes, filename, idx in images_data:
            try:
                result = await engine_inference.detect(image_bytes, model_name, asked)

                all_results.append(
                    {
                        'filename': filename,
                        'image_index': idx,
                        'detections': result['detections'],
                        'num_detections': result['num_detections'],
                        'status': 'success',
                        'track': 'C',
                        'image': result['image'],
                    }
                )

            except (
                Exception
            ) as e:  # batch boundary: a failed image is a failed_images entry, the rest go on
                logger.warning(f'Detection failed for {filename}: {e}', exc_info=True)
                failed_images.append(
                    {
                        'filename': filename,
                        'index': idx,
                        'error': str(e),
                    }
                )

        return BatchInferenceResult(
            total_images=len(images),
            processed_images=len(all_results),
            failed_images=len(failed_images),
            results=all_results,
            failures=failed_images if failed_images else None,
            status='success' if all_results else 'all_failed',
        )

    except HTTPException:
        raise
    except (EngineUnavailableError, RetryExhaustedError, UpstreamError):
        raise
    except Exception as e:
        logger.error(f'Batch detection failed: {e}')
        raise server_error(500, 'Batch detection failed', e) from e
