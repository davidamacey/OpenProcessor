"""The classifier of the stage ``classify`` as the engine plan takes it: ``ServedModels.CLASSIFY_MODEL`` over the
crops of a photo's boxes (the engine's branch ``classify_crops``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.settings import ServedModels
from src.domain import frame_engine_wire as wire
from src.services.engine_inference import served_input
from src.services.models.card_claim import CardClaimedError
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from src.services.engine_inference import MayLoad


#: Crops per call, the cut the classifier reads (the centre square, resized with the antialiased bilinear filter) and
#: the input side the shipped model has.
CLASSIFY_BATCH = 32
CLASSIFY_RECIPE = 'center_crop_antialias'
CLASSIFY_INPUT_SIZE = 224


def classify_spec_of(model: str, size: int) -> wire.CropClassifySpec:
    """The plan's ``crop_classify`` for ``model`` served at ``size``: the best class of each box."""
    return wire.CropClassifySpec(model, size, CLASSIFY_BATCH, CLASSIFY_RECIPE, 1)


async def classify_spec(*, may_load: MayLoad | None = None) -> wire.CropClassifySpec:
    """The classifier at the square input size it serves, loaded first as the pose model is
    (:func:`~src.services.engine_inference.pose_spec`).

    Raises:
        UpstreamError: the engine cannot say what the model's input is, or ``may_load`` held the load back.
    """
    model = ServedModels.CLASSIFY_MODEL
    try:
        served = await served_input(model, may_load)
    except CardClaimedError as exc:
        raise UpstreamError('frame_engine', 'engine_unavailable') from exc
    return classify_spec_of(model, served.input_size)


__all__ = ['CLASSIFY_INPUT_SIZE', 'classify_spec', 'classify_spec_of']
