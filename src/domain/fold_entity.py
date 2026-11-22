"""The entity fold: an album, keyword or person's field claims, as its ``entity_state``.

Pure. Per field the newest live claim wins: the name (and its ``name_key``: NFKC, casefolded,
spaces collapsed), the parent keyword and the materialised ``path`` (the parent's path, ``/``, the
name), ``merged_into`` (the writer follows the chain to its end), hidden, description, cover (the
cover claim's ``photo_key``) and sort; ``state`` is ``merged`` once merged, else ``active``.
``revision`` is the number of the entity's field claims plus the withdraws naming them. A machine
entity takes its stored row as the base that human claims override.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.claims import Claim
    from src.domain.fold_gallery_state import EntityStateRow, EntityView


def fold_entity(
    entity: EntityView,
    claims: Sequence[Claim],
    parent: EntityStateRow | None,
    machine: EntityStateRow | None,
) -> EntityStateRow:
    """The ``entity_state`` values of one entity from its field claims (withdraws included, as
    :func:`src.db.repos.claims.load_entity_claims` loads them), its parent's folded row (a keyword's
    path) and, for a machine entity, the row its writer stored."""
    raise NotImplementedError('GF step 4')
