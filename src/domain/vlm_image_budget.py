"""How many images one VLM call may carry (pure): a call holds fewer images, a crop is never shrunk to fit.

An image's cost is estimated from its size at the densest patch of the models served or hosted: 28 px
for Qwen2.5-VL (``patch_size`` 14 x ``merge_size`` 2, its ``preprocessor_config.json``) and Claude
(https://platform.claude.com/docs/en/build-with-claude/vision, "Resolution and token cost"). Qwen3-VL and
the OpenAI models use 32 px, so the estimate is an upper bound for them. A model that resizes every image, up
or down, to one budget costs that, whatever the size (``fixed_image_tokens`` of the VLM catalog).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Sequence

PATCH_PX: Final = 28
#: The least an image is counted as when the model is not known: the fixed budget of the catalog's default.
MIN_IMAGE_TOKENS: Final = 280
#: The context assumed for an endpoint that never reported one: what every catalog model is served at.
DEFAULT_CONTEXT_TOKENS: Final = 16384


@dataclass(frozen=True)
class ImageLimit:
    """The largest image a model takes without resizing it, in :data:`PATCH_PX` patches."""

    max_edge: int
    max_tokens: int

    def holds(self, size: tuple[int, int]) -> bool:
        across, down = (math.ceil(side / PATCH_PX) for side in size)
        return max(across, down) * PATCH_PX <= self.max_edge and across * down <= self.max_tokens


#: https://platform.claude.com/docs/en/build-with-claude/vision-coordinates, "How Claude resizes and pads images":
#: the high-resolution tier is Claude 4.7 and later (.../vision, "Resolution and token cost").
CLAUDE_HIGH: Final = ImageLimit(max_edge=2576, max_tokens=4784)
CLAUDE_STANDARD: Final = ImageLimit(max_edge=1568, max_tokens=1568)
#: The catalog's dynamic-resolution models limit the area, not the side: ``max_pixels`` 12845056 of Qwen2.5-VL (16384
#: patches), ``longest_edge`` 16777216 of Qwen3-VL (their ``preprocessor_config.json``); the smaller one.
QWEN_VL: Final = ImageLimit(max_edge=16384 * PATCH_PX, max_tokens=16384)


def image_tokens(size: tuple[int, int], fixed: int | None = None) -> int:
    """The vision tokens of an image of ``size``; :data:`MIN_IMAGE_TOKENS` at least."""
    if fixed is not None:
        return fixed
    width, height = size
    return max(MIN_IMAGE_TOKENS, math.ceil(width / PATCH_PX) * math.ceil(height / PATCH_PX))


def image_budget(context_tokens: int | None) -> int:
    """The tokens the images of one call may take: half the context; the text and the reply have the rest."""
    return (context_tokens or DEFAULT_CONTEXT_TOKENS) // 2


def pack_images(costs: Sequence[int], *, max_images: int, budget: int) -> list[tuple[int, int]]:
    """``(start, end)`` slices of ``costs`` in order, each of at most ``max_images`` images and ``budget``
    tokens. An image above the budget goes alone."""
    slices: list[tuple[int, int]] = []
    start, spent = 0, 0
    for i, cost in enumerate(costs):
        if i > start and (i - start >= max_images or spent + cost > budget):
            slices.append((start, i))
            start, spent = i, 0
        spent += cost
    if costs:
        slices.append((start, len(costs)))
    return slices
