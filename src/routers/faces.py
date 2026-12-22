"""
Face Detection and Recognition Router.

Provides face-related endpoints using SCRFD-10G for detection.
The frame engine decodes each picture once; the frame engine runs the face models.

Endpoints:
- POST /faces/detect - Face detection only (SCRFD)
- POST /faces/recognize - Detection + ArcFace 512-dim embeddings
- POST /faces/verify - 1:1 face comparison (two images, return similarity)
- POST /faces/search - Find similar faces among the faces of the core library
- POST /faces/identify - 1:N face identification
"""

import logging
from dataclasses import asdict

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from src.config.faces import require_faces
from src.core.db_session import DbSessionDep
from src.core.exceptions import EngineUnavailableError, RequestRejectedError
from src.domain.person_identity import AUTO_COSINE
from src.routers.core_binding import bind_core
from src.schemas.detection import ImageMetadata
from src.services import core_face_search, engine_inference
from src.utils.retry import RetryExhaustedError
from src.utils.upstream_errors import UpstreamError


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix='/faces',
    tags=['Face Recognition'],
    dependencies=[Depends(require_faces)],
)


# =============================================================================
# Response Models
# =============================================================================


class FaceBox(BaseModel):
    """Face bounding box with landmarks."""

    box: list[float] = Field(..., description='Face bounding box [x1, y1, x2, y2] normalized [0,1]')
    landmarks: list[float] = Field(
        ..., description='5-point facial landmarks [lx1,ly1,...,lx5,ly5] normalized [0,1]'
    )
    score: float = Field(..., description='Detection confidence score')
    quality: float | None = Field(
        default=None, description='Face quality score (frontality, sharpness)'
    )


class FaceDetectResponse(BaseModel):
    """Response for face detection endpoint."""

    num_faces: int = Field(..., description='Number of faces detected')
    faces: list[FaceBox] = Field(default_factory=list, description='Detected faces')
    image: ImageMetadata | None = Field(default=None, description='Original image dimensions')
    total_time_ms: float | None = Field(default=None, description='Processing time in ms')


class FaceRecognizeResponse(BaseModel):
    """Response for face recognition endpoint (detection + embeddings)."""

    num_faces: int = Field(..., description='Number of faces detected')
    faces: list[FaceBox] = Field(default_factory=list, description='Detected faces')
    embeddings: list[list[float]] = Field(
        default_factory=list, description='512-dim ArcFace embeddings per face'
    )
    image: ImageMetadata | None = Field(default=None, description='Original image dimensions')
    total_time_ms: float | None = Field(default=None, description='Processing time in ms')


class FaceVerifyResponse(BaseModel):
    """Response for 1:1 face verification."""

    match: bool = Field(..., description='Whether faces match (above threshold)')
    similarity: float = Field(..., description='Cosine similarity score (0-1)')
    threshold: float = Field(..., description='Threshold used for matching')
    image1: dict = Field(..., description='Face info from first image')
    image2: dict = Field(..., description='Face info from second image')
    total_time_ms: float | None = Field(default=None, description='Processing time in ms')


class FaceImageSearchResult(BaseModel):
    """Single face search result."""

    face_id: str = Field(..., description='Face document ID')
    image_id: str = Field(..., description='Source image ID')
    image_path: str | None = Field(default=None, description='Source image path')
    score: float = Field(..., description='Similarity score')
    person_id: str | None = Field(default=None, description='Person ID if assigned')
    person_name: str | None = Field(default=None, description='Person name if known')
    box: list[float] = Field(..., description='Face box in source image')
    confidence: float = Field(..., description='Original detection confidence')


class FaceImageSearchResponse(BaseModel):
    """Response for face similarity search."""

    query_face: FaceBox = Field(..., description='Query face used for search')
    results: list[FaceImageSearchResult] = Field(default_factory=list, description='Search results')
    total_results: int = Field(..., description='Number of results returned')
    search_time_ms: float | None = Field(default=None, description='Search execution time')
    total_time_ms: float | None = Field(default=None, description='Total processing time')


class FaceIdentifyMatch(BaseModel):
    """Single match in face identification."""

    face_id: str = Field(..., description='Matched face ID')
    image_id: str = Field(..., description='Source image ID')
    image_path: str | None = Field(default=None, description='Source image path')
    score: float = Field(..., description='Similarity score')
    person_id: str | None = Field(default=None, description='Person ID if assigned')
    person_name: str | None = Field(default=None, description='Person name if known')


class FaceIdentifyResult(BaseModel):
    """Identification result for a single query face."""

    query_face: FaceBox = Field(..., description='Query face info')
    identified: bool = Field(..., description='Whether a match was found above threshold')
    best_match: FaceIdentifyMatch | None = Field(default=None, description='Best matching face')
    all_matches: list[FaceIdentifyMatch] = Field(
        default_factory=list, description='All matches above threshold'
    )


class FaceIdentifyResponse(BaseModel):
    """Response for 1:N face identification."""

    num_faces: int = Field(..., description='Number of faces in query image')
    results: list[FaceIdentifyResult] = Field(
        default_factory=list, description='Identification results per face'
    )
    total_time_ms: float | None = Field(default=None, description='Total processing time')


# =============================================================================
# Endpoints
# =============================================================================


@router.post('/detect', response_model=FaceDetectResponse)
async def detect_faces(
    image: UploadFile = File(..., description='Image file (JPEG/PNG)'),
    confidence: float = Query(
        0.5,
        ge=0.1,
        le=0.99,
        description='Minimum face detection confidence threshold',
    ),
) -> FaceDetectResponse:
    """
    Detect faces in image using SCRFD-10G.

    Pipeline:
    1. Decode in the frame engine
    2. SCRFD face detection via TensorRT
    3. Anchor decode + NMS in the engine
    4. Returns face boxes, 5-point landmarks, and confidence scores

    Args:
        image: Image file (JPEG/PNG)
        confidence: Minimum detection confidence threshold (0.1-0.99)

    Returns:
        Face detections with normalized [0,1] coordinates and landmarks.
    """
    try:
        image_bytes = await image.read()

        result = await engine_inference.detect_faces(image_bytes, confidence, embed=False)

        orig_h, orig_w = result['orig_shape']

        faces = [
            FaceBox(
                box=f['box'],
                landmarks=f['landmarks'],
                score=f['score'],
                quality=f.get('quality'),
            )
            for f in result['faces']
        ]

        return FaceDetectResponse(
            num_faces=result['num_faces'],
            faces=faces,
            image=ImageMetadata(width=orig_w, height=orig_h),
        )

    except HTTPException:
        raise
    except (
        EngineUnavailableError,
        RetryExhaustedError,
        UpstreamError,
        RequestRejectedError,
    ):
        raise
    except Exception as e:
        logger.error(f'Face detection failed: {e}')
        raise HTTPException(500, f'Face detection failed: {e!s}') from e


@router.post('/recognize', response_model=FaceRecognizeResponse)
async def recognize_faces(
    image: UploadFile = File(..., description='Image file (JPEG/PNG)'),
    confidence: float = Query(
        0.5,
        ge=0.1,
        le=0.99,
        description='Minimum face detection confidence threshold',
    ),
) -> FaceRecognizeResponse:
    """
    Detect faces and extract ArcFace identity embeddings.

    Pipeline:
    1. Decode in the frame engine
    2. SCRFD face detection via TensorRT
    3. Umeyama affine alignment (industry standard)
    4. ArcFace embedding extraction (512-dim L2-normalized)

    Args:
        image: Image file (JPEG/PNG)
        confidence: Minimum detection confidence threshold (0.1-0.99)

    Use embeddings for:
    - Face verification (1:1 matching) - cosine similarity > 0.6
    - Face identification (1:N search) - nearest-neighbor search over the stored embeddings

    Returns:
        Face detections with normalized [0,1] coordinates and 512-dim embeddings per face.
    """
    try:
        image_bytes = await image.read()

        result = await engine_inference.detect_faces(image_bytes, confidence)

        orig_h, orig_w = result['orig_shape']

        faces = [
            FaceBox(
                box=f['box'],
                landmarks=f['landmarks'],
                score=f['score'],
                quality=f.get('quality'),
            )
            for f in result['faces']
        ]

        return FaceRecognizeResponse(
            num_faces=result['num_faces'],
            faces=faces,
            embeddings=result['embeddings'],
            image=ImageMetadata(width=orig_w, height=orig_h),
        )

    except HTTPException:
        raise
    except (
        EngineUnavailableError,
        RetryExhaustedError,
        UpstreamError,
        RequestRejectedError,
    ):
        raise
    except Exception as e:
        logger.error(f'Face recognition failed: {e}')
        raise HTTPException(500, f'Face recognition failed: {e!s}') from e


@router.post('/verify', response_model=FaceVerifyResponse)
async def verify_faces(
    image1: UploadFile = File(..., description='First image with face'),
    image2: UploadFile = File(..., description='Second image with face'),
    threshold: float = Query(
        0.6,
        ge=0.0,
        le=1.0,
        description='Similarity threshold for match decision',
    ),
    confidence: float = Query(
        0.5,
        ge=0.1,
        le=0.99,
        description='Minimum face detection confidence',
    ),
) -> FaceVerifyResponse:
    """
    Verify if two images contain the same person (1:1 verification).

    Extracts ArcFace embeddings from both images and compares using cosine similarity.

    Args:
        image1: First image with face
        image2: Second image with face
        threshold: Similarity threshold for match decision
        confidence: Minimum face detection confidence

    Threshold guidelines:
    - 0.6: High confidence (recommended for security)
    - 0.5: Balanced precision/recall
    - 0.4: More permissive (may have false positives)

    Returns:
        Match decision, similarity score, and face info from both images.
    """
    try:
        image1_bytes = await image1.read()
        image2_bytes = await image2.read()

        result1 = await engine_inference.detect_faces(image1_bytes, confidence)
        result2 = await engine_inference.detect_faces(image2_bytes, confidence)

        if result1['num_faces'] == 0:
            raise HTTPException(400, 'No face detected in first image')
        if result2['num_faces'] == 0:
            raise HTTPException(400, 'No face detected in second image')

        # Use first (largest/most confident) face from each image
        emb1 = np.array(result1['embeddings'][0])
        emb2 = np.array(result2['embeddings'][0])

        # Cosine similarity (embeddings are L2-normalized)
        similarity = float(np.dot(emb1, emb2))
        is_match = similarity >= threshold

        return FaceVerifyResponse(
            match=is_match,
            similarity=round(similarity, 4),
            threshold=threshold,
            image1={
                'num_faces': result1['num_faces'],
                'face_used': result1['faces'][0],
            },
            image2={
                'num_faces': result2['num_faces'],
                'face_used': result2['faces'][0],
            },
        )

    except HTTPException:
        raise
    except (
        EngineUnavailableError,
        RetryExhaustedError,
        UpstreamError,
        RequestRejectedError,
    ):
        raise
    except Exception as e:
        logger.error(f'Face verification failed: {e}')
        raise HTTPException(500, f'Face verification failed: {e!s}') from e


@router.post('/search', response_model=FaceImageSearchResponse, dependencies=[Depends(bind_core)])
async def search_faces(
    session: DbSessionDep,
    image: UploadFile = File(..., description='Image file with face to search'),
    face_index: int = Query(
        0,
        ge=0,
        description='Which detected face to use as query (0-indexed)',
    ),
    top_k: int = Query(
        10,
        ge=1,
        le=100,
        description='Number of results to return',
    ),
    min_score: float = Query(
        AUTO_COSINE,
        ge=0.0,
        le=1.0,
        description='Minimum ArcFace cosine (0.45 is a same-person match, 0.30 a possible one)',
    ),
    confidence: float = Query(
        0.5,
        ge=0.1,
        le=0.99,
        description='Minimum face detection confidence',
    ),
) -> FaceImageSearchResponse:
    """
    Find similar faces in the indexed database.

    Pipeline:
    1. Detect faces in query image using SCRFD
    2. Extract ArcFace embedding for selected face
    3. Nearest-neighbor search over the face vectors of the core library

    Args:
        image: Image file with face to search
        face_index: Which detected face to use as query (0-indexed)
        top_k: Number of results to return
        min_score: Minimum ArcFace cosine (default 0.45, the library's same-person cosine)
        confidence: Minimum face detection confidence

    A face in a photo in the trash or hidden is never a match.

    Returns:
        Query face info and list of similar faces from database.
    """
    try:
        found = await core_face_search.search_by_face(
            session,
            image.file.read(),
            face_index=face_index,
            top_k=top_k,
            min_score=min_score,
            confidence=confidence,
        )
        results = [FaceImageSearchResult(**asdict(m)) for m in found.matches]

        return FaceImageSearchResponse(
            query_face=FaceBox(**found.face),
            results=results,
            total_results=len(results),
        )

    except HTTPException:
        raise
    except (
        EngineUnavailableError,
        RetryExhaustedError,
        UpstreamError,
        RequestRejectedError,
    ):
        raise
    except Exception as e:
        logger.error(f'Face search failed: {e}')
        raise HTTPException(500, f'Face search failed: {e!s}') from e


@router.post('/identify', response_model=FaceIdentifyResponse, dependencies=[Depends(bind_core)])
async def identify_faces(
    session: DbSessionDep,
    image: UploadFile = File(..., description='Image file with faces to identify'),
    top_k: int = Query(
        5,
        ge=1,
        le=100,
        description='Number of matches to return per face',
    ),
    threshold: float = Query(
        AUTO_COSINE,
        ge=0.0,
        le=1.0,
        description='ArcFace cosine for a positive identification (0.45 is a same-person match)',
    ),
    confidence: float = Query(
        0.5,
        ge=0.1,
        le=0.99,
        description='Minimum face detection confidence',
    ),
) -> FaceIdentifyResponse:
    """
    1:N face identification - identify all faces in image against database.

    For each detected face:
    1. Extract ArcFace embedding
    2. Search the face vectors of the core library
    3. Return best match if above threshold

    Args:
        image: Image file with faces to identify
        top_k: Number of matches to return per face
        threshold: ArcFace cosine for a positive identification (default 0.45)
        confidence: Minimum face detection confidence

    Use cases:
    - Access control: verify person identity
    - Photo organization: auto-tag known people
    - Security: identify persons of interest

    Returns:
        Identification results for each detected face.
    """
    try:
        identified_faces = await core_face_search.identify_faces(
            session,
            image.file.read(),
            top_k=top_k,
            threshold=threshold,
            confidence=confidence,
        )
        identification_results = []
        for query in identified_faces:
            all_matches = [
                FaceIdentifyMatch(
                    **{k: v for k, v in asdict(m).items() if k not in ('box', 'confidence')}
                )
                for m in query.matches
            ]
            identification_results.append(
                FaceIdentifyResult(
                    query_face=FaceBox(**query.face),
                    identified=bool(all_matches),
                    best_match=all_matches[0] if all_matches else None,
                    all_matches=all_matches,
                )
            )

        return FaceIdentifyResponse(
            num_faces=len(identified_faces),
            results=identification_results,
        )

    except HTTPException:
        raise
    except (
        EngineUnavailableError,
        RetryExhaustedError,
        UpstreamError,
        RequestRejectedError,
    ):
        raise
    except Exception as e:
        logger.error(f'Face identification failed: {e}')
        raise HTTPException(500, f'Face identification failed: {e!s}') from e
