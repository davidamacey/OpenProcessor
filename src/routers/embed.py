"""
Embeddings Router

Provides endpoints for the core encoder's embeddings (``OP_CORE_ENCODER``; every answer names its
space in ``encoder``):
- Image → embedding (the frame engine decodes and cuts the picture)
- Text → embedding (the text encoder of the same family)
- Batch image embeddings
- Bounding box crop embeddings
"""

import logging
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, Body, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from src.core.exceptions import EngineUnavailableError, RequestRejectedError
from src.routers._errors import server_error
from src.schemas.embed import (
    BatchEmbeddingResponse,
    BatchEmbeddingResult,
    BoxEmbedding,
    BoxEmbeddingsResponse,
    ImageEmbeddingResponse,
    TextEmbeddingResponse,
)
from src.services import engine_inference
from src.services.inference import InferenceService, refuse_text_model_off
from src.utils.retry import RetryExhaustedError
from src.utils.upstream_errors import UpstreamError


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix='/embed',
    tags=['CLIP Embeddings'],
)


# =============================================================================
# Service Instance
# =============================================================================


@lru_cache(maxsize=1)
def get_inference_service() -> InferenceService:
    """Get or create InferenceService instance (cached)."""
    return InferenceService()


# =============================================================================
# Endpoints
# =============================================================================


@router.post('/image', response_model=ImageEmbeddingResponse)
async def embed_image(
    image: UploadFile = File(..., description='Image file (JPEG/PNG)'),
    use_cache: bool = Query(True, description='Use embedding cache'),
) -> ImageEmbeddingResponse:
    """
    Generate the core encoder's embedding for an image.

    Returns an L2-normalized embedding vector (its width follows OP_CORE_ENCODER) that can be used for:
    - Image similarity search
    - Image-to-text matching
    - Visual clustering

    **Caching**: Embeddings are cached by content hash and encoder. Identical images return
    cached embeddings instantly.

    Nothing is stored; to index an image use `/ingest`.
    """
    try:
        image_bytes = await image.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail='Empty image file')

        embedding = await engine_inference.encode_image(image_bytes, use_cache=use_cache)
        embedding_norm = float(np.linalg.norm(embedding))

        return ImageEmbeddingResponse(
            embedding=embedding.tolist(),
            embedding_norm=embedding_norm,
            encoder=engine_inference.encoder_space('frame'),
            status='success',
        )

    except HTTPException:
        raise
    except (EngineUnavailableError, RetryExhaustedError, UpstreamError, RequestRejectedError):
        raise
    except Exception as e:
        logger.error(f'Image embedding failed: {e}')
        raise server_error(500, 'Embedding generation failed', e) from e


@router.post('/text', response_model=TextEmbeddingResponse)
async def embed_text(
    text: str = Body(..., embed=True, description='Text to encode'),
    use_cache: bool = Query(True, description='Use embedding cache'),
) -> TextEmbeddingResponse:
    """
    Generate the text embedding of the core encoder's family.

    Returns an L2-normalized embedding vector (its width follows OP_CORE_ENCODER) that can be used for:
    - Text-to-image search
    - Semantic similarity comparison
    - Zero-shot classification

    **Text length**: Truncated to 77 tokens (CLIP standard).

    **Caching**: Text embeddings are cached by content hash for fast repeated queries.
    """
    service = get_inference_service()

    if not text or not text.strip():
        raise HTTPException(status_code=400, detail='Text cannot be empty')

    try:
        await refuse_text_model_off()
        embedding = await run_in_threadpool(service.encode_text, text, use_cache=use_cache)
        embedding_norm = float(np.linalg.norm(embedding))

        return TextEmbeddingResponse(
            embedding=embedding.tolist(),
            embedding_norm=embedding_norm,
            text=text,
            encoder=engine_inference.encoder_space('frame'),
            status='success',
        )

    except (EngineUnavailableError, RetryExhaustedError, UpstreamError, RequestRejectedError):
        raise
    except Exception as e:
        logger.error(f'Text embedding failed: {e}')
        raise server_error(500, 'Embedding generation failed', e) from e


@router.post('/batch', response_model=BatchEmbeddingResponse)
async def embed_batch(
    images: list[UploadFile] = File(..., description='Image files (JPEG/PNG), max 64'),
    use_cache: bool = Query(True, description='Use embedding cache'),
) -> BatchEmbeddingResponse:
    """
    Generate the core encoder's embeddings for multiple images.

    Process up to 64 images in a single request for improved throughput.
    Ideal for batch processing of photo libraries.

    **Performance**: Reduces HTTP overhead compared to individual requests.
    GPU batching provides significant speedup.

    **Error handling**: Partial failures are allowed. Check individual result
    status fields for per-image errors.
    """
    if len(images) > 64:
        raise HTTPException(status_code=400, detail='Maximum 64 images per batch')

    if len(images) == 0:
        raise HTTPException(status_code=400, detail='No images provided')

    results = []
    successful = 0
    failed = 0

    for idx, image in enumerate(images):
        filename = image.filename or f'image_{idx}'
        try:
            image_bytes = await image.read()
            if not image_bytes:
                results.append(
                    BatchEmbeddingResult(
                        index=idx,
                        filename=filename,
                        embedding=[],
                        embedding_norm=0.0,
                        status='error',
                        error='Empty image file',
                    )
                )
                failed += 1
                continue

            embedding = await engine_inference.encode_image(image_bytes, use_cache=use_cache)
            embedding_norm = float(np.linalg.norm(embedding))

            results.append(
                BatchEmbeddingResult(
                    index=idx,
                    filename=filename,
                    embedding=embedding.tolist(),
                    embedding_norm=embedding_norm,
                    status='success',
                    error=None,
                )
            )
            successful += 1

        except (
            Exception
        ) as e:  # batch boundary: a failed file is a status=error result, the rest go on
            logger.warning(f'Batch embedding failed for {filename}: {e}', exc_info=True)
            results.append(
                BatchEmbeddingResult(
                    index=idx,
                    filename=filename,
                    embedding=[],
                    embedding_norm=0.0,
                    status='error',
                    error=str(e),
                )
            )
            failed += 1

    return BatchEmbeddingResponse(
        total=len(images),
        successful=successful,
        failed=failed,
        results=results,
        encoder=engine_inference.encoder_space('frame'),
        status='success' if failed == 0 else 'partial',
    )


@router.post('/boxes', response_model=BoxEmbeddingsResponse)
async def embed_boxes(
    image: UploadFile = File(..., description='Image file (JPEG/PNG)'),
    boxes: str = Body(..., description='JSON array of boxes [[x1,y1,x2,y2], ...] normalized [0,1]'),
) -> BoxEmbeddingsResponse:
    """
    Extract the core encoder's embeddings for bounding box crops from an image.

    The frame engine cuts each bounding box region and generates an
    embedding for each crop. Useful for:
    - Object-level similarity search
    - Per-detection embeddings
    - Fine-grained visual search

    **Box format**: Normalized coordinates [x1, y1, x2, y2] in range [0, 1].

    **Example boxes parameter**:
    ```
    [[0.1, 0.2, 0.5, 0.8], [0.6, 0.1, 0.9, 0.7]]
    ```
    """
    import json

    try:
        # Parse boxes JSON
        try:
            box_list = json.loads(boxes)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f'Invalid boxes JSON: {e}') from e

        if not isinstance(box_list, list):
            raise HTTPException(status_code=400, detail='Boxes must be a JSON array')

        crop_space = engine_inference.encoder_space('crop')
        if len(box_list) == 0:
            return BoxEmbeddingsResponse(
                boxes=[], num_boxes=0, encoder=crop_space, status='success'
            )

        if len(box_list) > 100:
            raise HTTPException(status_code=400, detail='Maximum 100 boxes per request')

        # Read the picture; the engine decodes it
        image_bytes = await image.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail='Empty image file')

        # Keep the boxes that can be cut: four numbers in [0, 1] with a positive extent
        valid_boxes: list[list[float]] = []
        for box_coords in box_list:
            if not isinstance(box_coords, list) or len(box_coords) != 4:
                logger.warning(f'Invalid box format: {box_coords}')
                continue

            x1, y1, x2, y2 = box_coords

            if not all(0 <= c <= 1 for c in [x1, y1, x2, y2]):
                logger.warning(f'Box coordinates out of range: {box_coords}')
                continue

            if x2 <= x1 or y2 <= y1:
                logger.warning(f'Invalid box dimensions: {box_coords}')
                continue

            valid_boxes.append([x1, y1, x2, y2])

        if not valid_boxes:
            return BoxEmbeddingsResponse(
                boxes=[], num_boxes=0, encoder=crop_space, status='success'
            )

        embeddings = await engine_inference.embed_boxes(image_bytes, valid_boxes)

        results = [
            BoxEmbedding(box=box, embedding=embeddings[i].tolist())
            for i, box in enumerate(valid_boxes)
        ]

        return BoxEmbeddingsResponse(
            boxes=results,
            num_boxes=len(results),
            encoder=crop_space,
            status='success',
        )

    except HTTPException:
        raise
    except (EngineUnavailableError, RetryExhaustedError, UpstreamError, RequestRejectedError):
        raise
    except Exception as e:
        logger.error(f'Box embeddings failed: {e}')
        raise server_error(500, 'Box embedding extraction failed', e) from e
