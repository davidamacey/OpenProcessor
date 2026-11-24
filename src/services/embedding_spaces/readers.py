"""What a vector reader needs from the registry, in the shape its call site wants.

Every function answers for the bound project and fails closed (``EmbeddingSpaceError``) when it
has no such space. Clients never import this module: a service or router calls it and passes the
field names down (``src/clients`` may not import ``src.services``).
"""

from __future__ import annotations

from src.config.curation_accessors import get_curation_config
from src.domain.embedding_spaces import Target
from src.services.embedding_spaces.resolve import embedding_space


async def item_vector_field() -> str:
    """The vector field of the bound project's primary item space."""
    return (await embedding_space(Target.ITEM)).vector_field


async def max_boxes_per_write() -> int:
    """The most boxes one write may carry: ``OP_REGION_MAX_BOXES_PER_WRITE`` (at most ``MAX_BOXES_PER_ITEM``)."""
    return get_curation_config().region_max_boxes_per_write
