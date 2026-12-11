"""What an embedding policy would embed over the items already stored (``POST /ingest/policy/preview``).

The rows are read from the record (:func:`~src.db.repos.policy_preview_reads.preview_rows`: photos in key
order, each photo's items in rank order, at most :data:`PREVIEW_MAX_ITEMS`), and the policy is applied one
photo's items at a time with the same function ingest runs
(:func:`~src.services.curation.ingest_policy.embedding_states`). Read-only.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.policy_preview_reads import PreviewRow, preview_rows
from src.db.repos.reindex_reads import count_subjects
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.embedding_state import DEFERRED, EMBEDDED, FAILED, NOT_SELECTED
from src.services.curation.ingest_policy import candidate_from_state, embedding_states
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.curation.ingest_policy import EmbeddingPolicy

PREVIEW_MAX_ITEMS = 100_000
_NO_VECTOR = (NOT_SELECTED, DEFERRED, FAILED)


@dataclass(frozen=True)
class PolicyClassCounts:
    name: str
    would_embed: int
    would_not_embed: int


@dataclass(frozen=True)
class PolicyPreviewCounts:
    total_items: int
    scanned: int
    truncated: bool
    would_embed: int
    would_not_embed: int
    embedded_because_labeled: int
    by_class: tuple[PolicyClassCounts, ...]
    """Busiest class first."""


async def preview_embedding(
    session: AsyncSession, project_id: uuid.UUID, policy: EmbeddingPolicy
) -> PolicyPreviewCounts:
    """The counts ``policy`` would give over the stored items of the project, as if the project's
    choice runs ``embed_crops`` (the preview answers what the embedding settings select)."""
    async with project_tx(session, project_id):
        total = await count_subjects(session, project_id, Target.ITEM)
        space = await get_primary_space(session, project_id, Target.ITEM)
        rows = await preview_rows(
            session,
            project_id,
            max_items=PREVIEW_MAX_ITEMS,
            space_id=None if space is None else space.id,
            vector_table=None if space is None else space.vector_table,
        )
    by_image: dict[int, list[PreviewRow]] = {}
    for row in rows:
        by_image.setdefault(row.photo_key, []).append(row)
    embed: Counter[str] = Counter()
    skip: Counter[str] = Counter()
    display: dict[str, str] = {}
    n_labeled = 0
    for stored in by_image.values():
        # A label given after ingest does not embed a stored vectorless item (only a
        # re-ingest applies the labeled-always-embeds rule), so it must not count here.
        cands = [
            dataclasses.replace(c, labeled=c.labeled and r.embedding_state not in _NO_VECTOR)
            for r in stored
            for c in (candidate_from_state(r),)
        ]
        states = embedding_states(cands, policy, embed_crops=True)
        unlabeled = embedding_states(
            [dataclasses.replace(c, labeled=False) for c in cands], policy, embed_crops=True
        )
        for cand, state, bare in zip(cands, states, unlabeled, strict=True):
            # Class identity is the NAME (the detector label as stored), never the slug.
            raw = cand.class_name or cand.proposal_name or ''
            name = display.setdefault(normalize_class_name(raw) or 'unnamed', raw or 'unnamed')
            (embed if state == EMBEDDED else skip)[name] += 1
            n_labeled += state == EMBEDDED and bare != EMBEDDED
    names = sorted(set(embed) | set(skip), key=lambda n: -(embed[n] + skip[n]))
    return PolicyPreviewCounts(
        total_items=int(total),
        scanned=len(rows),
        truncated=len(rows) >= PREVIEW_MAX_ITEMS and int(total) > len(rows),
        would_embed=sum(embed.values()),
        would_not_embed=sum(skip.values()),
        embedded_because_labeled=n_labeled,
        by_class=tuple(PolicyClassCounts(n, embed[n], skip[n]) for n in names),
    )


__all__ = ['PREVIEW_MAX_ITEMS', 'PolicyClassCounts', 'PolicyPreviewCounts', 'preview_embedding']
