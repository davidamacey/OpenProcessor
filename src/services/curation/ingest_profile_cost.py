"""The sentences the ingest-profile routes serve about a body: what it costs a photo, what it
changes about the ids photos already have, and the heading of a profile's detector list. The
screens show them as served and decide none of them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.domain.detector_ids import detector_id
from src.services.curation.ingest_detector import project_ingest_profiles


if TYPE_CHECKING:
    from src.schemas.curation.ingest_profile import IngestProfileBody


def detectors_heading(count: int) -> str:
    """The label before a profile's list of detector models."""
    return 'Detector' if count == 1 else 'Detectors'


def cost_sentence(calls: int) -> str:
    """What ``calls`` detectors cost one photo."""
    if calls == 1:
        return 'This profile runs one detector, so each photo costs one model call.'
    return (
        f'This profile runs {calls} detectors, so each photo costs {calls} model calls. '
        'Every added detector adds its own objects to the photo; none replaces another.'
    )


def main_change_sentence(body: IngestProfileBody) -> str | None:
    """A warning, never a refusal: the first detector decides the ids photos already have.

    Raises:
        IngestProfileUnresolvedError: the config store cannot say which profile is active.
    """
    active = project_ingest_profiles().detectors[0]
    if not active.detector_model:
        return None
    first = body.detectors[0]
    if (first.model, first.version) == (active.detector_model, active.detector_version):
        return None
    old = detector_id(active.detector_model, active.detector_version)
    return (
        'The first detector keeps the object ids photos already have. '
        f'Photos already in this project were found by {old}; a new ingest treats '
        f"{old}'s boxes as another detector's and adds new objects."
    )


def ingest_profile_cost(body: IngestProfileBody) -> dict[str, Any]:
    """The cost fields of ``IngestProfileCost`` for ``body``.

    Raises:
        IngestProfileUnresolvedError: see :func:`main_change_sentence`.
    """
    calls = len(body.detectors)
    return {
        'model_calls_per_photo': calls,
        'cost_sentence': cost_sentence(calls),
        'main_change_sentence': main_change_sentence(body),
    }


__all__ = ['cost_sentence', 'detectors_heading', 'ingest_profile_cost', 'main_change_sentence']
