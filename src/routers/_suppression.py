"""The HTTP answers of a suppression a model cannot take, shared by the routes that accept one."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import HTTPException


if TYPE_CHECKING:
    from src.domain.suppression import SuppressionRefusedError
    from src.services.models.suppression import ModelHeadError


_MISSING = {'model_not_found': 404, 'model_not_native': 409, 'not_a_box_detector': 422}
REFUSED: dict[int | str, dict[str, Any]] = {
    404: {'description': 'The model is not in the repository.'},
    409: {'description': 'The model has no manifest the engine serves.'},
    422: {'description': 'A value is out of bounds, or the model cannot take it.'},
}


def head_refusal(exc: ModelHeadError) -> HTTPException:
    """The model cannot be asked about its suppression: not found, not served, or not a box detector."""
    return HTTPException(
        status_code=_MISSING.get(exc.code, 409), detail={'error': exc.code, 'message': str(exc)}
    )


def settings_refusal(exc: SuppressionRefusedError, model: str) -> HTTPException:
    """422 naming the model and the field the head has nothing to apply it to."""
    return HTTPException(
        status_code=422,
        detail={'error': exc.code, 'message': str(exc), 'field': exc.field, 'model': model},
    )
