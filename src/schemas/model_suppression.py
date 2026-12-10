"""Wire models of ``GET`` and ``PUT /models/{model_name}/suppression``."""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, ConfigDict, Field

from src.domain.suppression import MAX_DET


class SuppressionValues(BaseModel):
    """Any of the four suppression fields; ``null`` or absent is the model's own value.

    ``iou`` and ``agnostic`` are refused (422 ``suppression_not_supported``) for a model whose head keeps its
    top rows with no suppression.
    """

    model_config = ConfigDict(extra='forbid')

    conf: float | None = Field(
        default=None, ge=0.0, le=1.0, description='Rows score strictly above this.'
    )
    iou: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description='A box is dropped when a better one overlaps it above this.',
    )
    agnostic: bool | None = Field(
        default=None,
        description='True: classes share one set of boxes; false: each class suppresses alone.',
    )
    max_det: int | None = Field(default=None, ge=1, le=MAX_DET, description='Rows kept at most.')


class ModelSuppression(BaseModel):
    """What a detector suppresses with, and where each value comes from."""

    model_name: str
    has_nms: bool = Field(
        description='False: the head keeps its top rows; only conf and max_det apply.'
    )
    defaults: SuppressionValues = Field(description='The values in the model file.')
    settings: SuppressionValues = Field(
        description='The values stored for this model; null is the default.'
    )
    effective: SuppressionValues = Field(description='What a request that gives nothing runs with.')
    updated_at: dt.datetime | None = None
