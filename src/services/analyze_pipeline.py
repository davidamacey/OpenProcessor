"""Shared building blocks of the combined analysis pipeline (single and batch).

One frame-engine call per image (:func:`src.services.engine_inference.core_products`) gives the
detections, the vectors, the faces and the text; this module maps them to the response models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config.faces import faces_enabled
from src.config.settings import TritonModelConfig
from src.schemas.analyze import (
    AnalyzeResponse,
    BatchAnalyzeResult,
    DetectionResult,
    FaceResult,
    OcrResult,
)
from src.schemas.detection import ImageMetadata
from src.services import engine_inference
from src.utils.affine import format_detections_from_triton


if TYPE_CHECKING:
    from src.services.engine_inference import CoreProducts


def ocr_failure(ocr_result: dict[str, Any] | None) -> str | None:
    """The message of an OCR result that failed (``None`` when it ran, even
    with no text, or was not requested): a failed OCR must not look like an
    image with no text."""
    if ocr_result and ocr_result.get('status') == 'error':
        return str(ocr_result.get('error') or 'OCR failed')
    return None


def detections_from_yolo(
    detection: dict[str, Any],
    confidence: float,
    crops: np.ndarray | None = None,
) -> list[DetectionResult]:
    """The detections at or above ``confidence``, in the response shape; ``crops`` (a vector per
    engine row) is attached by each detection's own row."""
    if detection.get('num_dets', 0) == 0:
        return []
    formatted = format_detections_from_triton(detection, model_name=TritonModelConfig.YOLO_MODEL)
    return [
        DetectionResult(
            box=[det['x1'], det['y1'], det['x2'], det['y2']],
            confidence=det['confidence'],
            class_id=det['class'],
            class_name=det.get('class_name'),
            embedding=None if crops is None else crops[row].tolist(),
        )
        for row, det in enumerate(formatted)
        if det['confidence'] >= confidence
    ]


def faces_from_result(
    faces_result: dict[str, Any], include_face_embeddings: bool
) -> list[FaceResult]:
    """The detected faces in the response shape, with embeddings on request."""
    faces = []
    embeddings = faces_result.get('face_embeddings', [])
    for i, box in enumerate(faces_result.get('face_boxes', [])):
        face_emb = embeddings[i] if include_face_embeddings and i < len(embeddings) else None
        faces.append(
            FaceResult(
                box=box,
                landmarks=faces_result['face_landmarks'][i],
                score=faces_result['face_scores'][i],
                quality=faces_result['face_quality'][i],
                embedding=face_emb,
            )
        )
    return faces


def ocr_from_result(ocr_result: dict[str, Any] | None) -> OcrResult | None:
    """The OCR text in the response shape; ``None`` unless OCR succeeded."""
    if ocr_result and ocr_result.get('status') == 'success':
        return OcrResult(
            texts=ocr_result.get('texts', []),
            boxes=ocr_result.get('boxes', []),
            boxes_normalized=ocr_result.get('boxes_normalized', []),
            det_scores=ocr_result.get('det_scores', []),
            rec_scores=ocr_result.get('rec_scores', []),
            rec_errors=ocr_result.get('rec_errors', []),
            full_text=' '.join(ocr_result.get('texts', [])),
            num_texts=ocr_result.get('num_texts', 0),
        )
    return None


def _embedding_fields(products: CoreProducts) -> tuple[list[float] | None, float | None]:
    """The whole-image embedding and its L2 norm, when it was asked for."""
    if products.frame is None:
        return None, None
    return products.frame.tolist(), float(np.linalg.norm(products.frame))


async def analyze_single_image(
    image_bytes: bytes,
    *,
    include_embedding: bool,
    include_face_embeddings: bool,
    enable_ocr: bool,
    confidence: float,
    face_confidence: float,
) -> AnalyzeResponse:
    """Detections, faces and text (and vectors on request) of one image, from one engine call."""
    faces_on = faces_enabled()
    products = await engine_inference.core_products(
        image_bytes,
        'analyze',
        frame=include_embedding,
        crops=include_embedding,
        faces=faces_on,
        face_embed=faces_on and include_face_embeddings,
        ocr=enable_ocr,
        face_confidence=face_confidence,
    )
    assert products.detection is not None
    detections = detections_from_yolo(
        products.detection, confidence, products.detection.get('box_embeddings')
    )
    global_embedding, embedding_norm = _embedding_fields(products)
    faces_result = products.faces or {'num_faces': 0}
    faces = (
        faces_from_result(faces_result, include_face_embeddings)
        if faces_result.get('num_faces')
        else []
    )
    img_width, img_height = products.width, products.height
    return AnalyzeResponse(
        status='success',
        image=ImageMetadata(width=img_width, height=img_height) if img_width > 0 else None,
        detections=detections,
        num_detections=len(detections),
        faces=faces,
        num_faces=len(faces),
        global_embedding=global_embedding,
        embedding_norm=embedding_norm,
        encoder=engine_inference.encoder_space('frame') if include_embedding else None,
        crop_encoder=engine_inference.encoder_space('crop') if include_embedding else None,
        ocr=ocr_from_result(products.ocr),
        ocr_error=ocr_failure(products.ocr),
        timing={'engine_ms': products.engine_ms},
        faces_error=products.faces_error,
        faces_enabled=faces_on,
    )


@dataclass
class BatchTotals:
    """Running summary counts of a batch, added to as each image's pipeline finishes."""

    detections: int = 0
    faces: int = 0
    images_with_text: int = 0


async def analyze_batch_item(
    image_bytes: bytes,
    *,
    filename: str,
    idx: int,
    totals: BatchTotals,
    include_embedding: bool,
    include_face_embeddings: bool,
    enable_ocr: bool,
    include_full_results: bool,
    confidence: float,
) -> BatchAnalyzeResult:
    """Run the pipeline on one image of a batch, adding its counts to ``totals``."""
    faces_on = faces_enabled()
    full_embeddings = include_full_results and include_embedding
    products = await engine_inference.core_products(
        image_bytes,
        'analyze_batch',
        frame=full_embeddings,
        crops=full_embeddings,
        faces=faces_on,
        face_embed=faces_on and include_full_results and include_face_embeddings,
        ocr=enable_ocr,
    )
    assert products.detection is not None
    faces_result = products.faces or {'num_faces': 0}
    num_dets = products.detection.get('num_dets', 0)
    num_faces = faces_result.get('num_faces', 0)
    has_text = bool(products.ocr and products.ocr.get('num_texts', 0) > 0)

    totals.detections += num_dets
    totals.faces += num_faces
    if has_text:
        totals.images_with_text += 1

    result = BatchAnalyzeResult(
        filename=filename,
        image_index=idx,
        status='success',
        image=ImageMetadata(width=products.width, height=products.height),
        num_detections=num_dets,
        num_faces=num_faces,
        has_text=has_text,
    )
    if include_full_results:
        result.detections = detections_from_yolo(
            products.detection, confidence, products.detection.get('box_embeddings')
        )
        result.faces = faces_from_result(faces_result, include_face_embeddings) if num_faces else []
        result.global_embedding = _embedding_fields(products)[0]
        if full_embeddings:
            result.encoder = engine_inference.encoder_space('frame')
            result.crop_encoder = engine_inference.encoder_space('crop')
        result.ocr = ocr_from_result(products.ocr)
        result.ocr_error = ocr_failure(products.ocr)
    return result
