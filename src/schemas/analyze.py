"""Wire models of the combined analysis routes (single and batch): the ``plan`` a request names and
the answers."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.detection import ImageMetadata


class AnalyzePlan(BaseModel):
    """The ``plan`` form field of ``/analyze`` and ``/analyze/batch``, sent as JSON: the branches to run
    and, per conditional branch, the detector classes it waits for. Nothing is added or dropped: a
    plan the route cannot run exactly as written is refused 422."""

    model_config = ConfigDict(extra='forbid')

    branches: list[str] = Field(
        description=(
            'Branch names, from: detect, embed_frame, embed_crops, faces, face_embed, ocr. '
            'face_embed needs faces; embed_crops needs detect.'
        )
    )
    if_detected: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            'For faces and ocr: run the branch only when the detector finds one of these classes '
            '(needs detect). Class names, as the detector spells them.'
        ),
    )


class BranchResult(BaseModel):
    """How one branch of the plan ended. A branch the plan did not name is absent. ``skipped``: the
    branch's ``if_detected`` condition did not hold, so it did not run (not a failure; its output is
    null like an absent branch's)."""

    status: Literal['ok', 'skipped', 'error']
    error: str | None = Field(default=None, description='The reason code when status is error')


class DetectionResult(BaseModel):
    """Single detection from YOLO."""

    box: list[float] = Field(..., description='Bounding box [x1, y1, x2, y2] normalized [0,1]')
    confidence: float = Field(..., description='Detection confidence score')
    class_id: int = Field(..., description='COCO class ID (0-79)')
    class_name: str | None = Field(default=None, description='Human-readable class name')
    embedding: list[float] | None = Field(
        default=None,
        description='Crop embedding of the core encoder (when the plan runs embed_crops)',
    )


class FaceResult(BaseModel):
    """Single face detection with embedding."""

    box: list[float] = Field(..., description='Face bounding box [x1, y1, x2, y2] normalized [0,1]')
    landmarks: list[float] = Field(
        ..., description='5-point facial landmarks [lx1,ly1,...,lx5,ly5] normalized [0,1]'
    )
    score: float = Field(..., description='Detection confidence score')
    quality: float | None = Field(default=None, description='Face quality score')
    embedding: list[float] | None = Field(
        default=None, description='512-dim ArcFace embedding (when the plan runs face_embed)'
    )


class OcrResult(BaseModel):
    """OCR extraction result."""

    texts: list[str] = Field(default_factory=list, description='Detected text strings')
    boxes: list[list[float]] = Field(
        default_factory=list, description='Quad boxes [x1,y1,x2,y2,x3,y3,x4,y4]'
    )
    boxes_normalized: list[list[float]] = Field(
        default_factory=list, description='Axis-aligned boxes [x1,y1,x2,y2] normalized'
    )
    det_scores: list[float] = Field(default_factory=list, description='Detection confidence scores')
    rec_scores: list[float | None] = Field(
        default_factory=list,
        description='Recognition confidence scores; an entry is null when '
        'recognition failed for that line (see rec_errors)',
    )
    rec_errors: list[str | None] = Field(
        default_factory=list,
        description="Same length/order as rec_scores; e.g. 'recognition_failed' where "
        'rec_scores is null, null otherwise',
    )
    full_text: str = Field(default='', description='All text concatenated')
    num_texts: int = Field(default=0, description='Number of text regions')


class AnalyzeResponse(BaseModel):
    """Response for combined analysis endpoint."""

    status: str = Field(default='success', description="'success' or 'error'")
    faces_enabled: bool = Field(
        default=True,
        description='False when the deployment has face models off (OP_FACES_ENABLED=false): no face was detected',
    )
    image: ImageMetadata | None = Field(default=None, description='Original image dimensions')

    # YOLO object detection
    detections: list[DetectionResult] | None = Field(
        default=None,
        description='YOLO object detections; null when detect was not in the plan or failed',
    )
    num_detections: int | None = Field(default=None, description='Number of objects detected')

    # Face detection/recognition
    faces: list[FaceResult] | None = Field(default=None, description='Detected faces')
    num_faces: int | None = Field(default=None, description='Number of faces detected')
    faces_error: str | None = Field(
        default=None,
        description='Why face detection produced no result when it ran and failed; '
        'null when it ran (even with no faces) or the deployment has faces off',
    )

    # CLIP embedding
    global_embedding: list[float] | None = Field(
        default=None,
        description='Whole-frame embedding of the core encoder; null unless embed_frame ran and succeeded',
    )
    embedding_norm: float | None = Field(default=None, description='L2 norm of embedding')
    encoder: str | None = Field(
        default=None, description='Space of global_embedding (the deployment OP_CORE_ENCODER)'
    )
    crop_encoder: str | None = Field(
        default=None, description='Space of the detections crop embeddings'
    )

    # OCR
    ocr: OcrResult | None = Field(
        default=None, description='OCR results; null unless ocr ran and succeeded'
    )
    ocr_error: str | None = Field(
        default=None,
        description='Why OCR produced no result when it was in the plan and failed; '
        'null when OCR ran (even with no text) or was not in the plan',
    )

    branches: dict[str, BranchResult] = Field(
        default_factory=dict,
        description='One entry per branch of the plan that ran, with how it ended; the output '
        'of a branch with status error is null',
    )

    # Timing
    total_time_ms: float | None = Field(default=None, description='Total processing time in ms')

    # Per-component timing
    timing: dict[str, float] | None = Field(
        default=None, description='Per-component timing breakdown in ms'
    )


class BatchAnalyzeResult(BaseModel):
    """Single image result in batch analysis."""

    filename: str = Field(..., description='Original filename')
    image_index: int = Field(..., description='Index in batch')
    status: str = Field(default='success', description="'success' or 'error'")
    error: str | None = Field(default=None, description='Error message if failed')

    image: ImageMetadata | None = Field(default=None, description='Image dimensions')
    num_detections: int | None = Field(default=None, description='Number of objects detected')
    num_faces: int | None = Field(default=None, description='Number of faces detected')
    has_text: bool | None = Field(default=None, description='Whether OCR found text')
    branches: dict[str, BranchResult] = Field(
        default_factory=dict, description='How each branch of the plan ended for this image'
    )

    # Full results only if requested
    detections: list[DetectionResult] | None = Field(default=None)
    faces: list[FaceResult] | None = Field(default=None)
    global_embedding: list[float] | None = Field(default=None)
    encoder: str | None = Field(default=None, description='Space of global_embedding')
    crop_encoder: str | None = Field(
        default=None, description='Space of the detections crop embeddings'
    )
    ocr: OcrResult | None = Field(default=None)
    ocr_error: str | None = Field(default=None, description='Why OCR failed for this image')


class BatchAnalyzeResponse(BaseModel):
    """Response for batch combined analysis."""

    status: str = Field(default='success', description='Overall status')
    faces_enabled: bool = Field(
        default=True,
        description='False when the deployment has face models off (OP_FACES_ENABLED=false): no face was detected',
    )
    total_images: int = Field(..., description='Total images in request')
    processed_images: int = Field(..., description='Successfully processed images')
    failed_images: int = Field(..., description='Failed images count')

    results: list[BatchAnalyzeResult] = Field(default_factory=list, description='Per-image results')
    failures: list[dict] | None = Field(default=None, description='Details of failed images')

    # Aggregated stats
    total_detections: int = Field(default=0, description='Sum of detections across all images')
    total_faces: int = Field(default=0, description='Sum of faces across all images')
    images_with_text: int = Field(default=0, description='Number of images with OCR text')

    total_time_ms: float | None = Field(
        default=None, description='Total batch processing time in ms'
    )
