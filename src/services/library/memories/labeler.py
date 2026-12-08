"""The labeler of the bound project's active VLM endpoint, for the text-only questions the memories engine
asks it: the filter rule of a memory made from words and the opt-in hosted title. Never a picture."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.services.labeling import vlm_endpoints, vlm_factory, vlm_prompt_resolution


if TYPE_CHECKING:
    from src.services.labeling.vlm_labeler import VlmLabeler

logger = get_logger(__name__)


async def active_labeler() -> VlmLabeler | None:
    """The labeler of the bound project's active VLM endpoint; ``None`` when the project has none (or
    its endpoint cannot be reached by policy: the caller then goes without a model)."""
    try:
        await vlm_endpoints.refresh_vlm_state()
        endpoint = vlm_endpoints.active_vlm_endpoint()
        if endpoint is None:
            return None
        return vlm_factory.labeler_for(
            endpoint, vlm_prompt_resolution.active_prompt_pack(), usage_source=None
        )
    except vlm_endpoints.VlmEndpointUnavailableError as exc:
        logger.info('memories_no_model', error=str(exc))
        return None
