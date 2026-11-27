"""The warning on a person rule whose person has faces that carry little identity.

A person whose own faces are masked, blurred or tiny sits near the place unrecognisable faces collapse to
(:mod:`src.domain.exclusion_identity`), so the rule finds more look-alike photos than usual. The rule's
answers (``POST {L}/exclusions`` and its coverage) carry the sentence when the person's best faces say so.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from src.db.repos import exclusion_review as review, exclusion_sweep as sweep_repo
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.domain.exclusion_identity import identity_rule_for, low_identity_note
from src.services.embedding_spaces.resolve import embedding_space
from src.services.face_identity.grouping import face_vectors


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

NOTE_FACES: Final = 50
"""The person's best-detected faces the signal reads (a rule's answer is polled; this stays two reads)."""


async def identity_note(
    session: AsyncSession, project: uuid.UUID, rule_id: uuid.UUID
) -> str | None:
    """The sentence for the person of a person rule, or ``None``: a rule that names no person, a library
    with no face space, a face model with no fitted entry, or a person with enough identity."""
    try:
        model = (await embedding_space(Target.FACE)).model_key
    except EmbeddingSpaceError:
        return None
    rule = identity_rule_for(model)
    if rule is None:
        return None
    found = await review.person_rule(session, project, rule_id)
    if found is None:
        return None
    seeds = await sweep_repo.seed_faces(session, project, found.person_key, limit=NOTE_FACES)
    vectors = await face_vectors(session, project, seeds)
    rows = np.stack([vectors[k] for k in sorted(vectors)]) if vectors else np.empty((0, 0))
    return low_identity_note(rows, rule)
