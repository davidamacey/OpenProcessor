"""Shared building blocks of the combined analysis pipeline (single and batch).

A request names a ``plan`` (:class:`src.schemas.analyze.AnalyzePlan`); one frame-engine call per image
(:func:`src.services.engine_inference.core_products`) runs exactly its branches and gives the
detections, the vectors, the faces and the text; this module maps them to the response models and
turns a refused plan or removed request flag into its 422.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from pydantic import ValidationError

from src.config.faces import faces_enabled
from src.config.settings import TritonModelConfig
from src.core.exceptions import RequestRejectedError
from src.domain.processing_plan import Branch, PlanError, PlanRequest, RouteKey
from src.schemas.analyze import (
    AnalyzePlan,
    AnalyzeResponse,
    BatchAnalyzeResult,
    BranchResult,
    DetectionResult,
    FaceResult,
    OcrResult,
)
from src.schemas.detection import ImageMetadata
from src.services import engine_inference
from src.services.engine_conditions import UnknownClassError
from src.utils.affine import format_detections_from_triton


if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.services.engine_inference import CoreProducts

#: The request flags the plan replaced, with the plan that asks for the same work.
REMOVED_FLAGS: Final[dict[str, str]] = {
    'include_embedding': 'plan: {"branches": [..., "embed_frame", "embed_crops"]}',
    'include_face_embeddings': 'plan: {"branches": [..., "faces", "face_embed"]}',
    'enable_ocr': 'plan: {"branches": [..., "ocr"]}',
}

#: Branches whose vectors the batch answer carries only in its full results.
_FULL_RESULT_BRANCHES: Final[tuple[Branch, ...]] = ('embed_frame', 'embed_crops', 'face_embed')

_PLAN_WORDS: Final[dict[str, str]] = {
    'unknown_branch': 'is not a branch of the plan',
    'empty_plan': 'The plan names no branch.',
    'duplicate_branch': 'is named twice in the plan',
    'branch_not_supported': 'cannot run on this route',
    'missing_dependency': 'must be in the plan first',
    'condition_on_unconditional': 'cannot carry an if_detected condition (only faces and ocr can, and only when they run)',
    'empty_condition': 'has an if_detected condition with no class name',
    'faces_disabled': 'is off: this server runs without face models',
    'plan_required': 'needs a plan',
}


def _refused(reason: str, message: str, **fields: str) -> RequestRejectedError:
    return RequestRejectedError(
        422, {'error': 'plan_invalid', 'reason': reason, 'message': message, **fields}
    )


def removed_flag_refusal(names: Iterable[str]) -> RequestRejectedError | None:
    """The 422 for the first request parameter among ``names`` that the plan replaced, naming it and
    its replacement; ``None`` when the request sends none."""
    for name in names:
        if name in REMOVED_FLAGS:
            return RequestRejectedError(
                422,
                {
                    'error': 'parameter_removed',
                    'field': name,
                    'replacement': REMOVED_FLAGS[name],
                    'message': f'{name} was removed; send {REMOVED_FLAGS[name]} instead.',
                },
            )
    return None


def query_plan_refusal(names: Iterable[str]) -> RequestRejectedError | None:
    """The 422 for a ``plan`` sent as a query parameter: the route reads it from the form only, so a
    query ``plan`` would be ignored and the default plan run."""
    if 'plan' in names:
        return _refused(
            'plan_in_query',
            'plan is a multipart form field (JSON), not a query parameter.',
            field='plan',
        )
    return None


def plan_request(raw: str | None) -> PlanRequest | None:
    """The ``plan`` form field (JSON) as a plan request; ``None`` when the request names none.

    Raises:
        RequestRejectedError: 422 ``plan_invalid`` when the field is not an
            :class:`~src.schemas.analyze.AnalyzePlan`.
    """
    if raw is None:
        return None
    try:
        body = AnalyzePlan.model_validate_json(raw)
    except (ValidationError, json.JSONDecodeError) as exc:
        raise _refused('malformed', f'plan is not a plan object: {exc}') from exc
    return PlanRequest(body.branches, body.if_detected)


def _plan_refusal(exc: PlanError | UnknownClassError) -> RequestRejectedError:
    if isinstance(exc, UnknownClassError):
        return _refused(
            'unknown_class', f'The detector has no class named {exc.name}.', **{'class': exc.name}
        )
    words = _PLAN_WORDS[exc.reason]
    message = f'{exc.branch} {words}.' if exc.branch else words
    return _refused(exc.reason, message, **({'branch': exc.branch} if exc.branch else {}))


async def check_plan(
    route: Literal['analyze', 'analyze_batch'],
    requested: PlanRequest | None,
    *,
    full_results: bool = True,
) -> None:
    """Refuse (422) a plan the route cannot run, before any image is read. A batch that does not
    ask for full results has nowhere to put vectors, so a plan with one is refused too.

    Raises:
        RequestRejectedError: 422 ``plan_invalid``.
    """
    try:
        resolved = await engine_inference.check_plan(route, requested)
    except (PlanError, UnknownClassError) as exc:
        raise _plan_refusal(exc) from exc
    if not full_results:
        for branch in _FULL_RESULT_BRANCHES:
            if resolved.runs(branch):
                raise _refused(
                    'full_results_required',
                    f'{branch} returns vectors, which the batch answer carries only with '
                    'include_full_results=true.',
                    branch=branch,
                )


def _branches_of(products: CoreProducts) -> dict[str, BranchResult]:
    return {
        branch: BranchResult(status='error', error=products.failed[branch])
        if branch in products.failed
        else BranchResult(status='skipped')
        if branch in products.skipped
        else BranchResult(status='ok')
        for branch in products.plan.branches
    }


async def _products(
    image_bytes: bytes, route: RouteKey, requested: PlanRequest | None, **options: Any
) -> CoreProducts:
    try:
        return await engine_inference.core_products(image_bytes, route, requested, **options)
    except (PlanError, UnknownClassError) as exc:
        raise _plan_refusal(exc) from exc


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


def faces_from_result(faces_result: dict[str, Any]) -> list[FaceResult]:
    """The detected faces in the response shape, with their embeddings when the plan ran ``face_embed``."""
    faces = []
    embeddings = faces_result.get('face_embeddings', [])
    for i, box in enumerate(faces_result.get('face_boxes', [])):
        face_emb = embeddings[i] if i < len(embeddings) else None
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
    """The whole-image embedding and its L2 norm, when ``embed_frame`` ran."""
    if products.frame is None:
        return None, None
    return products.frame.tolist(), float(np.linalg.norm(products.frame))


def _faces(products: CoreProducts) -> list[FaceResult] | None:
    """The faces, ``None`` when ``faces`` did not run or failed."""
    if products.faces is None:
        return None
    return faces_from_result(products.faces) if products.faces.get('num_faces') else []


async def analyze_single_image(
    image_bytes: bytes,
    *,
    requested: PlanRequest | None,
    confidence: float,
    face_confidence: float,
) -> AnalyzeResponse:
    """The products of the plan's branches for one image, from one engine call. A failed branch is
    reported in ``branches`` with a null output and the others stay; a branch whose condition did
    not hold is ``skipped``; when every branch that could run failed the route answers 502.

    Raises:
        RequestRejectedError: 422 for a plan the route cannot run, 502 when every branch failed.
    """
    products = await _products(image_bytes, 'analyze', requested, face_confidence=face_confidence)
    detections = (
        None
        if products.detection is None
        else detections_from_yolo(
            products.detection, confidence, products.detection.get('box_embeddings')
        )
    )
    global_embedding, embedding_norm = _embedding_fields(products)
    faces = _faces(products)
    img_width, img_height = products.width, products.height
    return AnalyzeResponse(
        status='success',
        image=ImageMetadata(width=img_width, height=img_height) if img_width > 0 else None,
        detections=detections,
        num_detections=None if detections is None else len(detections),
        faces=faces,
        num_faces=None if faces is None else len(faces),
        global_embedding=global_embedding,
        embedding_norm=embedding_norm,
        encoder=engine_inference.encoder_space('frame') if global_embedding is not None else None,
        crop_encoder=engine_inference.encoder_space('crop')
        if products.detection is not None and 'box_embeddings' in products.detection
        else None,
        ocr=ocr_from_result(products.ocr),
        ocr_error=products.failed.get('ocr'),
        branches=_branches_of(products),
        timing={'engine_ms': products.engine_ms},
        faces_error=products.failed.get('faces'),
        faces_enabled=faces_enabled(),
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
    requested: PlanRequest | None,
    include_full_results: bool,
    confidence: float,
) -> BatchAnalyzeResult:
    """Run the plan on one image of a batch, adding its counts to ``totals``."""
    products = await _products(image_bytes, 'analyze_batch', requested)
    num_dets = None if products.detection is None else products.detection.get('num_dets', 0)
    num_faces = None if products.faces is None else products.faces.get('num_faces', 0)
    has_text = None if products.ocr is None else products.ocr.get('num_texts', 0) > 0

    totals.detections += num_dets or 0
    totals.faces += num_faces or 0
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
        branches=_branches_of(products),
    )
    if include_full_results:
        if products.detection is not None:
            result.detections = detections_from_yolo(
                products.detection, confidence, products.detection.get('box_embeddings')
            )
        result.faces = _faces(products)
        result.global_embedding = _embedding_fields(products)[0]
        if result.global_embedding is not None:
            result.encoder = engine_inference.encoder_space('frame')
        if products.detection is not None and 'box_embeddings' in products.detection:
            result.crop_encoder = engine_inference.encoder_space('crop')
        result.ocr = ocr_from_result(products.ocr)
        result.ocr_error = products.failed.get('ocr')
    return result
