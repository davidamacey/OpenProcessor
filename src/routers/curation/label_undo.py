"""Curation router sub-module — undo of a person's decisions, the other recorded
per-item acts (discard, VLM-suggestion dismissal) and the item's class history.

Every act of a person (``PUT /crops/{id}/label``, ``PUT /crops/batch_label``,
``POST /crops/move``, discard) is an operation whose claims carry its id. The routes here withdraw
the claims of an item's newest operation, so the labeler never has to decide whether "undo"
means re-applying an earlier label or reverting to the machine suggestion: the record
shows what the item was.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from src.routers.curation._common import router
from src.routers.curation._crop_write_models import (
    CropDiscardBatchRequest,
    CropDiscardRequest,
    CropUndoBatchRequest,
)
from src.schemas.curation.label_ops import CropUndoBatchResponse
from src.services.curation import label_undo as svc


if TYPE_CHECKING:
    from collections.abc import Iterator


@contextmanager
def _crop_errors(crop_id: str) -> Iterator[None]:
    """Map the service's typed failures to HTTP. Only a typed not-found is a 404."""
    try:
        yield
    except svc.CropNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f'crop not found: {crop_id}') from exc
    except svc.NothingToUndoError as exc:
        raise HTTPException(status_code=409, detail=f'nothing to undo for crop {crop_id}') from exc
    except svc.NoVlmSuggestionError as exc:
        raise HTTPException(status_code=409, detail=f'no VLM suggestion on {crop_id}') from exc
    except svc.NoProbeDisagreementError as exc:
        raise HTTPException(
            status_code=409, detail=f'the model does not disagree with {crop_id}'
        ) from exc


@router.post('/crops/{crop_id}/label/undo')
async def undo_crop_label(crop_id: str) -> dict[str, Any]:
    """Step the crop back over its most recent human class decision.

    Whatever that decision replaced comes back: an earlier validated human label, a VLM
    suggestion, an ingest proposal, unlabeled. A discard comes back whole, the class and the
    review state together. Repeated calls step back through successive decisions; a bulk accept is
    not stepped back over. Returns the restored item (shared wire format). ``409`` when the crop
    has no such decision left to undo.
    """
    with _crop_errors(crop_id):
        result = await svc.step_back([crop_id], require_history=True)
        if result.not_found:
            raise svc.CropNotFoundError(crop_id)
        if result.nothing_to_undo:
            raise svc.NothingToUndoError
        return await svc.item_by_id(crop_id)


@router.post('/crops/label/undo_batch', response_model=CropUndoBatchResponse)
async def undo_crop_labels(payload: CropUndoBatchRequest) -> dict[str, Any]:
    """Batch form of ``POST /crops/{crop_id}/label/undo``.

    Each crop is stepped back independently over its own most recent decision, so undoing a
    ``batch_label`` or ``move`` means passing the same ``crop_ids``. Returns ``items`` (restored
    wire items), ``undone``, and per-crop ``nothing_to_undo`` / ``not_found`` id lists. ``409``
    when no crop had anything to undo.
    """
    crop_ids = list(dict.fromkeys(payload.crop_ids))
    if not crop_ids:
        return {'items': [], 'undone': 0, 'nothing_to_undo': [], 'not_found': []}
    result = await svc.step_back(crop_ids, require_history=True)
    if not result.undone and result.nothing_to_undo and not result.not_found:
        raise HTTPException(status_code=409, detail='nothing to undo for any crop')
    return {
        'items': await svc.items_by_ids(result.undone),
        'undone': len(result.undone),
        'nothing_to_undo': result.nothing_to_undo,
        'not_found': result.not_found,
    }


@router.delete('/crops/{crop_id}/label')
async def unlabel_crop(crop_id: str) -> dict[str, Any]:
    """Undo the most recent human class label (legacy Undo route).

    Same step back as ``POST /crops/{crop_id}/label/undo``; the one difference is that with no
    human decision on record it resets the crop to unlabeled (the machine's results are hidden,
    nothing invented) instead of answering ``409``. Only the class side is touched; the
    region-side validated flag is independent.
    """
    with _crop_errors(crop_id):
        result = await svc.step_back([crop_id], require_history=False)
        if result.not_found:
            raise svc.CropNotFoundError(crop_id)
    return {'crop_id': crop_id, 'reset': True}


def _require_effect(payload: CropDiscardRequest) -> None:
    if not (payload.clear_class or payload.dismiss_from_review):
        raise HTTPException(
            status_code=422, detail='discard needs clear_class and/or dismiss_from_review'
        )


@router.post('/crops/{crop_id}/discard')
async def discard_crop(crop_id: str, payload: CropDiscardRequest) -> dict[str, Any]:
    """Discard an item, as a recorded human decision.

    ``clear_class`` (default ``true``): the item doesn't belong in its
    class/cluster: its class is cleared and it drops to the residual pool.
    ``dismiss_from_review`` (default ``false``): hide it from every
    ``/review`` tab. Both are one operation, so ``POST /crops/{crop_id}/label/undo`` brings
    them back together. Returns the post-write item. ``422`` when neither is set.
    """
    _require_effect(payload)
    with _crop_errors(crop_id):
        result = await svc.discard_many(
            [crop_id],
            clear_class=payload.clear_class,
            dismiss_from_review=payload.dismiss_from_review,
        )
        if result.missing:
            raise svc.CropNotFoundError(crop_id)
        return await svc.item_by_id(crop_id)


@router.post('/crops/discard_batch')
async def discard_crops(payload: CropDiscardBatchRequest) -> dict[str, Any]:
    """Batch form of ``POST /crops/{crop_id}/discard``. Returns ``items`` (post-write wire
    items), ``discarded`` and the ``not_found`` ids. Undo with ``POST /crops/label/undo_batch``
    passing the discarded ids."""
    _require_effect(payload)
    result = await svc.discard_many(
        list(dict.fromkeys(payload.crop_ids)),
        clear_class=payload.clear_class,
        dismiss_from_review=payload.dismiss_from_review,
    )
    return {
        'items': await svc.items_by_ids(result.written),
        'discarded': len(result.written),
        'not_found': list(result.missing),
    }


@router.post('/crops/{crop_id}/vlm_dismiss')
async def dismiss_vlm_suggestion(crop_id: str) -> dict[str, Any]:
    """Reject the VLM's class suggestion on this item.

    While the VLM's suggestion is the dismissed one, ``vlm_proposed_class_*`` are null and
    ``proposed_class_*`` no longer apply it. The class itself is untouched (label or discard it as
    a separate write). ``POST /crops/{crop_id}/vlm_dismiss/undo`` reverses it. Returns the
    post-write item; ``409`` when the item has no VLM suggestion.
    """
    with _crop_errors(crop_id):
        await svc.dismiss_vlm_suggestion(crop_id)
        return await svc.item_by_id(crop_id)


@router.post('/crops/{crop_id}/probe_dismiss')
async def dismiss_probe_disagreement(crop_id: str) -> dict[str, Any]:
    """Keep the label against the model's disagreement ("Keep my label").

    The item leaves the Disagreements queue until a new probe run scores it again. The class is
    untouched. ``POST /crops/{crop_id}/probe_dismiss/undo`` reverses it. Returns the post-write
    item; ``409`` when the model does not disagree with the label.
    """
    with _crop_errors(crop_id):
        await svc.dismiss_probe_disagreement(crop_id)
        return await svc.item_by_id(crop_id)


@router.get('/crops/{crop_id}/history')
async def crop_history(crop_id: str) -> dict[str, Any]:
    """The item's class decisions, oldest first: ``{crop_id, entries}``.

    Each entry is one claim of the class layer or one review dismissal: ``class_name``,
    ``class_id`` (the class's id when it was written), ``label_source``, ``class_validated``,
    ``writer`` (who made it, e.g. ``human:label_crop``), ``at``, ``op_id``, ``kind`` and
    ``withdrawn`` (an undo took it back). Keys a claim doesn't carry are ``null``.
    """
    with _crop_errors(crop_id):
        return {'crop_id': crop_id, 'entries': await svc.crop_history(crop_id)}


@router.post('/crops/{crop_id}/review_undismiss')
async def review_undismiss(crop_id: str) -> dict[str, Any]:
    """Return an item hidden from review to the queues. For a dismissal made
    by ``POST /crops/{id}/discard``, ``label/undo`` does the same and also
    restores the class. Returns the post-write item."""
    with _crop_errors(crop_id):
        await svc.review_undismiss(crop_id)
        return await svc.item_by_id(crop_id)
