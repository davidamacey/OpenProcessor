"""``POST /open_vocab/test``: try one unsaved target on one image.

Runs the real pass's read-only half (segment, select, dedup against the
image's items) and returns every candidate with its box, outline and what
selection did with it. Writes nothing. The client draws the boxes: the
backend serves clean data, no overlay.
"""

from __future__ import annotations

from fastapi import HTTPException

from src.config.curation_accessors import images_index
from src.routers.curation._api_error import api_error
from src.routers.curation._common import OpenSearchDep, router
from src.routers.curation._open_vocab_models import (
    OpenVocabTestGate,
    OpenVocabTestHit,
    OpenVocabTestImage,
    OpenVocabTestRequest,
    OpenVocabTestResponse,
)
from src.schemas.curation.config_common import error_body
from src.services.config_store.open_vocab_inputs import validation_inputs
from src.services.config_store.open_vocab_validation import validate_open_vocab
from src.services.curation.derived_files import DerivedBusyError
from src.services.curation.open_vocab_gate import active_vlm_visible
from src.services.curation.open_vocab_test_run import (
    TrialImageError,
    decode_upload,
    load_stored_image,
    run_open_vocab_test,
)
from src.services.curation.reprocess_targets import existing_images
from src.services.detection.segmenter_http import SegmenterCallError, segment_image_http


@router.post('/open_vocab/test', response_model=OpenVocabTestResponse)
async def test_open_vocab_target(
    body: OpenVocabTestRequest, opensearch: OpenSearchDep
) -> OpenVocabTestResponse:
    """404 ``image_not_found``; 422 ``validation_failed`` (the target, or not
    exactly one image source); 503 ``test_busy`` with ``Retry-After`` when the engine cannot cut
    the stored image now; 502 ``segmenter_error`` when the segmenter
    cannot answer (never reported as "found nothing"). Writes nothing."""
    if (body.image_id is None) == (body.image_base64 is None):
        raise api_error(422, 'validation_failed', 'give exactly one of image_id and image_base64')
    draft = {
        'targets': [body.target.model_dump()],
        'image_max_side': body.image_max_side,
        'dedup_iou': body.dedup_iou,
        'gating': body.gating.model_dump(),
    }
    report = await validate_open_vocab(None, draft, **await validation_inputs())
    if not report.ok:
        raise api_error(422, 'validation_failed', 'the target has errors', report=report)

    image_id = body.image_id or ''
    try:
        if body.image_id is not None:
            found = await existing_images(opensearch, [body.image_id], index=images_index())
            if body.image_id not in found:
                raise api_error(404, 'image_not_found', f'no image {body.image_id}')
            frame = await load_stored_image(
                body.image_id, found[body.image_id], body.image_max_side
            )
        else:
            assert body.image_base64 is not None
            frame = await decode_upload(body.image_base64, body.image_max_side)
    except TrialImageError as exc:
        raise api_error(422, 'validation_failed', str(exc)) from exc
    except DerivedBusyError as exc:
        raise HTTPException(
            status_code=503,
            detail=error_body('test_busy', 'the image engine is busy; retry shortly'),
            headers={'Retry-After': str(exc.retry_after)},
        ) from exc
    vlm_visible = await active_vlm_visible() if body.gating.tier2_vlm_precheck else None
    try:
        outcome = await run_open_vocab_test(
            opensearch,
            image_id=image_id,
            frame=frame,
            target_body=body.target.model_dump(),
            image_max_side=body.image_max_side,
            dedup_iou=body.dedup_iou,
            gating=body.gating.model_dump(),
            segment=segment_image_http,
            vlm_visible=vlm_visible,
        )
    except SegmenterCallError as exc:
        raise api_error(502, 'segmenter_error', str(exc)) from exc
    return OpenVocabTestResponse(
        image=OpenVocabTestImage(width=outcome.width, height=outcome.height),
        prompt=body.target.prompt,
        class_name=body.target.class_name,
        gate=OpenVocabTestGate(
            run=outcome.gate.run, tier=outcome.gate.tier, reason=outcome.gate.reason
        ),
        hits=[
            OpenVocabTestHit(
                bbox_norm=list(h.bbox_norm),
                score=h.score,
                mask_polygon=[list(p) for p in h.mask_polygon] if h.mask_polygon else None,
                selected=h.selected,
                drop_reason=h.drop_reason,
            )
            for h in outcome.hits
        ],
        elapsed_ms=outcome.elapsed_ms,
        validation=report,
    )
