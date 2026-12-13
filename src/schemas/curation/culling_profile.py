"""The body of the config kind ``culling_profile`` (document ``default``): how a library culls.

``weights`` holds one number per tier of the best pick (:data:`src.domain.stack_pick.TIERS`): 0 turns
the tier off, any other value keeps it. The order of the tiers is fixed, so a weight never reorders
them. ``thresholds`` are the cut-offs of the culling suggestions. Nothing is refitted: a library's
numbers are the ones the person saved. ``extra='forbid'``: a misspelt key is a 422, never ignored.
"""

from __future__ import annotations

from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from src.domain.quality_signals import DEFAULT_BLUR_MAX
from src.domain.stack_pick import DEFAULT_WEIGHTS, TIER_HELP


DEFAULT_EXPOSURE_MAX: Final = 0.25


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


def _weight(tier: str) -> Any:
    return Field(
        default=DEFAULT_WEIGHTS[tier], ge=0, description=f'{TIER_HELP[tier]} 0 turns it off.'
    )


class CullingThresholds(_Strict):
    blur_max: float = Field(
        default=DEFAULT_BLUR_MAX,
        ge=0,
        description='Whole-photo sharpness (the variance of the Laplacian of the gray picture, on a '
        'picture at most 1024 pixels on its long side) below which a reject is suggested, and the limit of the '
        '`low` quality filter. 0 suggests none.',
    )
    exposure_max: float = Field(
        default=DEFAULT_EXPOSURE_MAX,
        ge=0,
        le=1,
        description='The share of dark or bright clipped pixels above which the reason `many clipped '
        'pixels` is added to a photo that is suggested as a reject for another reason (a blur, a '
        'near-copy or a screenshot). It finds no photo by itself.',
    )
    duplicate_of_top: bool = Field(
        default=True,
        description='Suggest the members of a stack other than its top as rejects.',
    )


class CullingWeights(_Strict):
    """One weight per tier of the best pick, in the order the tiers decide. 0 turns a tier off, any
    other value keeps it; the values never reorder the tiers. ``eyes_open`` is on by default (an owner
    decision, 12 Dec 2026, not a measured pass: QB's bursts row scored 0.892 against its bar of 0.95) and a
    person can set it to 0; ``smiles`` is 0 by default (no burst set measures it)."""

    utility: float = _weight('utility')
    eyes_open: float = _weight('eyes_open')
    smiles: float = _weight('smiles')
    face_sharpness: float = _weight('face_sharpness')
    exposure: float = _weight('exposure')
    face_size: float = _weight('face_size')
    sharpness: float = _weight('sharpness')
    pixels: float = _weight('pixels')
    taken: float = _weight('taken')


class CullingProfileBody(_Strict):
    thresholds: CullingThresholds = Field(
        default_factory=CullingThresholds, description='The cut-offs of the culling suggestions.'
    )
    weights: CullingWeights = Field(
        default_factory=CullingWeights,
        description='One weight per tier of the best pick of a stack; 0 turns a tier off.',
    )
