"""Suppression settings of a detector: ``GET`` and ``PUT /models/{model_name}/suppression``.

The score floor, overlap threshold, class rule and row limit a detector runs with when a request does not
say. The values in the model file are the defaults; what is stored here replaces them for every project.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.core.db_session import DbSessionDep
from src.domain.suppression import SuppressionRefusedError
from src.routers._suppression import REFUSED, head_refusal, settings_refusal
from src.schemas.model_suppression import ModelSuppression, SuppressionValues
from src.services.models import suppression as service
from src.services.models.model_repository import checked_model_name


router = APIRouter()


def _checked(model_name: str) -> str:
    try:
        return checked_model_name(model_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get('/{model_name}/suppression', response_model=ModelSuppression, responses=REFUSED)
async def get_suppression(model_name: str, session: DbSessionDep) -> ModelSuppression:
    """The model's defaults, the stored settings and what a request that gives nothing runs with."""
    try:
        return await service.describe(session, _checked(model_name))
    except service.ModelHeadError as exc:
        raise head_refusal(exc) from exc


@router.put('/{model_name}/suppression', response_model=ModelSuppression, responses=REFUSED)
async def put_suppression(
    model_name: str, body: SuppressionValues, session: DbSessionDep
) -> ModelSuppression:
    """Replace the model's settings. A field left out or null is the model's own value again.

    A model whose head keeps its top rows with no suppression takes only `conf` and `max_det`: `iou` and
    `agnostic` answer 422 `suppression_not_supported`, naming the model and the field.
    """
    try:
        return await service.replace(session, _checked(model_name), body)
    except service.ModelHeadError as exc:
        raise head_refusal(exc) from exc
    except SuppressionRefusedError as exc:
        raise settings_refusal(exc, model_name) from exc
