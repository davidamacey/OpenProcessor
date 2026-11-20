"""The search-document field names of the 0.6.0 layout, for fakes of modules that still read them.

The registry no longer computes these (migration 0014 names the vector table instead); the modules of
later lanes (the review, clustering and combine readers) still pass a space's ``vector_field`` and
``state_field`` to search clauses until lane S9a drops the columns. A test double of such a module's
registry needs plausible values, and they are test data, not production names.
"""

from __future__ import annotations

from typing import NamedTuple

from src.domain.embedding_spaces import (
    BOX_SPACE_NESTED_PREFIX,
    LEGACY_ITEM_STATE_FIELD,
    LEGACY_ITEM_VECTOR_FIELD,
    Target,
)


class PhysicalNames(NamedTuple):
    vector_field: str
    state_field: str | None
    nested_path: str | None


def physical_names(key: str, target: Target) -> PhysicalNames:
    """Names of a space made after the 0.6.0 layout."""
    if target is Target.BOX:
        return PhysicalNames(
            f'{BOX_SPACE_NESTED_PREFIX}{key}.embedding', None, f'{BOX_SPACE_NESTED_PREFIX}{key}'
        )
    return PhysicalNames(f'vec_{key}', None if target is Target.FRAME else f'vec_{key}_state', None)


def legacy_names(target: Target) -> PhysicalNames:
    """Names of the default space of each target in the 0.6.0 layout."""
    if target is Target.BOX:
        return PhysicalNames('region_box_embeddings.embedding', None, 'region_box_embeddings')
    state = LEGACY_ITEM_STATE_FIELD if target is Target.ITEM else None
    return PhysicalNames(LEGACY_ITEM_VECTOR_FIELD, state, None)
