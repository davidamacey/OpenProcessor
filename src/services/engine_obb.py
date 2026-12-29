"""The rotated-box model of the stage ``obb`` as the engine plan takes it: ``ServedModels.OBB_MODEL``, a whole-photo
branch like ``pose``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.settings import ServedModels
from src.domain import frame_engine_wire as wire
from src.domain.suppression import TOPK_DEFAULT_CONF, SuppressionSettings
from src.services.engine_inference import DETECTOR_FILL, served_input
from src.services.models.card_claim import CardClaimedError
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from src.services.engine_inference import MayLoad


def obb_spec_of(model: str, size: int) -> wire.ObbSpec:
    """The plan's ``obb`` for ``model`` served at ``size``: the detectors' grey letterbox, and the default floor of a
    head that keeps its top rows."""
    return wire.ObbSpec(model, size, DETECTOR_FILL, SuppressionSettings(conf=TOPK_DEFAULT_CONF))


async def obb_spec(*, may_load: MayLoad | None = None) -> wire.ObbSpec:
    """The rotated-box model (``OP_OBB_MODEL``) at the square input size it serves, loaded first as the pose model
    is (:func:`~src.services.engine_inference.pose_spec`).

    Raises:
        UpstreamError: the engine cannot say what the model's input is, or ``may_load`` held the load back.
    """
    model = ServedModels.OBB_MODEL
    try:
        served = await served_input(model, may_load)
    except CardClaimedError as exc:
        raise UpstreamError('frame_engine', 'engine_unavailable') from exc
    return obb_spec_of(model, served.input_size)


__all__ = ['obb_spec', 'obb_spec_of']
