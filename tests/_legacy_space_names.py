"""The ``vector_field`` names of the 0.6.0 layout, for fakes of the embedding registry.

A space's ``vector_field`` is the identity the cluster tables name it by. A project's first primary
item or box space keeps its 0.6.0 name (``embedding_spaces._vector_field``); every other space is
named by its vector table. A test double of the registry needs the same values, and they are test
data, not production names.
"""

from __future__ import annotations

from src.domain.embedding_spaces import (
    BOX_SPACE_NESTED_PREFIX,
    LEGACY_BOX_NESTED_PATH,
    LEGACY_ITEM_VECTOR_FIELD,
    Target,
)


def physical_vector_field(key: str, target: Target) -> str:
    """The field of a space made after the 0.6.0 layout (not a project's first primary)."""
    if target is Target.BOX:
        return f'{BOX_SPACE_NESTED_PREFIX}{key}.embedding'
    return f'vec_{key}'


def legacy_vector_field(target: Target, vector_table: str) -> str:
    """The field of the default space of each target: the 0.6.0 name, or the table (frame)."""
    if target is Target.BOX:
        return f'{LEGACY_BOX_NESTED_PATH}.embedding'
    return LEGACY_ITEM_VECTOR_FIELD if target is Target.ITEM else vector_table
