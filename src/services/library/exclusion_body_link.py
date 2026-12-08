"""The body link of a person rule: photos where the excluded person's face is not visible.

Called once by the sweep of a person rule (:mod:`src.services.library.exclusion_sweep`) after its face
candidates are written, and only while the library setting ``body_link`` is on (off by default). Inside
one event, the person-class boxes that hold a face of the person are the anchors; the same event's
person-class boxes with no face in them whose crop vector is at least the fitted cut close to an anchor's
become ``exclusion_candidates`` rows of evidence ``body``, one per photo, never a decision. A link never
leaves its event (the search filter names the anchor's event), a photo a person already decided for the
rule is never proposed again, and a crop model with no fitted cut refuses the sweep by name.

The crop vectors are the library's own item (crop) space: the product runs no body or re-identification
model for this. The search is chapter 2's :func:`~src.services.vector_index.search.search_space`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import exclusion_body_link as repo, exclusion_sweep as sweep_repo
from src.db.repos.vector_stream import read_vectors_by_keys
from src.db.repos.vectors import vector_literal
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.domain.exclusion_body_link import (
    ANCHORS_PER_EVENT,
    MAX_ANCHORS,
    TARGETS_PER_ANCHOR,
    NoBodyCutError,
    anchors_by_event,
    body_cut_for,
    linked_photos,
)
from src.domain.job_failure import JobFailedError
from src.services.embedding_spaces.resolve import embedding_space
from src.services.library import settings
from src.services.vector_index.search import search_space


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    import numpy as np

    from src.domain.embedding_spaces import ResolvedSpace
    from src.domain.exclusion_body_link import Anchor
    from src.tasks.runtime.context import JobContext

WRITE_BATCH: Final = 1_000
"""Photos written per transaction."""


async def enabled(project: uuid.UUID) -> bool:
    """The library setting ``body_link`` (off until a person turns it on)."""
    async with async_session_factory()() as session, project_tx(session, project):
        return (await settings.read_values(session, project)).body_link


async def link_bodies(
    ctx: JobContext, project: uuid.UUID, rule_key: int, person_key: int
) -> dict[str, Any]:
    """The body-link step of one person rule's sweep: nothing while the setting is off, else the
    counts of the step (``{'body': {...}}``).

    Raises:
        JobFailedError: ``no_crop_space`` (the library has no crop space) or ``body_cut_missing``
            (no fitted cut for its crop model); each names the cause."""
    if not await enabled(project):
        return {}
    try:
        space = await embedding_space(Target.ITEM)
    except EmbeddingSpaceError as exc:
        raise JobFailedError('no_crop_space', str(exc)) from exc
    try:
        cut = body_cut_for(space.model_key)
    except NoBodyCutError as exc:
        raise JobFailedError('body_cut_missing', str(exc)) from exc
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await repo.anchor_boxes(
            session, project, person_key, per_event=ANCHORS_PER_EVENT, limit=MAX_ANCHORS
        )
        vectors = await read_vectors_by_keys(
            session,
            project,
            table=space.vector_table,
            dim=space.dim,
            keys=[item for _event, item, _photo in rows],
        )
    events = anchors_by_event(row for row in rows if row[1] in vectors)
    scores = await _neighbours(ctx, project, space, (rule_key, person_key), events, vectors)
    written, photos = await _write(project, rule_key, person_key, scores, cut)
    return {
        'body': {
            'anchors': sum(len(a) for a in events.values()),
            'events': len(events),
            'photos': photos,
            'written': written,
        }
    }


async def _neighbours(
    ctx: JobContext,
    project: uuid.UUID,
    space: ResolvedSpace,
    rule: tuple[int, int],
    events: Mapping[int, Sequence[Anchor]],
    vectors: Mapping[int, np.ndarray],
) -> dict[int, float]:
    """The best cosine of every body box to an anchor of its own event. One transaction per event; the
    search of an anchor can only reach boxes of that anchor's event."""
    rule_key, person_key = rule
    best: dict[int, float] = defaultdict(lambda: -1.0)
    for done, (event, anchors) in enumerate(sorted(events.items()), start=1):
        if ctx.cancelled():
            break
        flt = repo.target_filter(event, rule_key, person_key)
        async with async_session_factory()() as session, project_tx(session, project):
            for anchor in anchors:
                found = await search_space(
                    session,
                    project,
                    space,
                    vector_literal(vectors[anchor.item_key].tolist()),
                    flt,
                    depth=TARGETS_PER_ANCHOR,
                    count_missing=False,
                )
                for hit in found.hits:
                    best[hit.item_key] = max(best[hit.item_key], hit.score)
        await ctx.progress(done, len(events), 'body_link', {'boxes': len(best)})
    return dict(best)


async def _write(
    project: uuid.UUID, rule_key: int, person_key: int, scores: Mapping[int, float], cut: float
) -> tuple[int, int]:
    """Write the photos at or above the cut; ``(rows changed, photos linked)``."""
    items = sorted(i for i, s in scores.items() if s >= cut)
    best: dict[int, float] = {}
    for start in range(0, len(items), WRITE_BATCH):
        part = items[start : start + WRITE_BATCH]
        async with async_session_factory()() as session, project_tx(session, project):
            photo_of = await repo.photos_of_items(session, project, part)
        for photo, score in linked_photos({i: scores[i] for i in part}, photo_of, cut):
            best[photo] = max(best.get(photo, score), score)
    rows = sorted(best.items())
    written = 0
    for start in range(0, len(rows), WRITE_BATCH):
        async with async_session_factory()() as session, project_tx(session, project):
            if await sweep_repo.lock_rule(session, project, rule_key):
                written += await repo.write_candidates(
                    session, project, rule_key, person_key, rows[start : start + WRITE_BATCH]
                )
    return written, len(rows)
