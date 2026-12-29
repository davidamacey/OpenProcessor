"""The segmenter fact the open-vocabulary and region-profile pages show, with its words."""

from __future__ import annotations

from src.routers.curation._open_vocab_models import SegmenterAvailability
from src.services.detection.segmenter_health import segmenter_availability, segmenter_words


async def segmenter_status() -> SegmenterAvailability:
    configured, reachable, waiting = await segmenter_availability()
    message, next_step = segmenter_words(
        configured=configured, reachable=reachable, waiting=waiting
    )
    return SegmenterAvailability(
        configured=configured, reachable=reachable, message=message, next_step=next_step
    )
