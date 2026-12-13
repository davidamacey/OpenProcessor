"""The edited-copy pass: an edit made in another app joins the stack of its unedited original.

After every image-level near-duplicate run (:mod:`src.services.library.stack_chain`) the pass reads, for
the photos that can be an edit, the photos taken within two seconds with the same camera and another
software tag (``library_edited_copies.candidate_pairs``), keeps the pairs where the first is an editing
program's tag and the second no tag or the camera's own (:func:`edited_copies.is_edit_of`), reads the stored
image vectors of both in one read by keys, and lets each edit join, of the candidates at or above the library
encoder's cut, the one taken closest to its own time, then the one with the highest cosine. An edit joins only
that one candidate, so the edit of burst frame k never stacks with frame k + 1; a burst is never a pair
because its frames share one software tag.

Where the stack goes: both photos in no group make a group of reason ``edited_copy`` (the original is its
representative and its automatic top); a photo whose partner is already in a group joins it and the
group's reason stays (the clean-up merge therefore tests the pair itself, not the reason, and leaves such
a stack whole: ``cleanup_merge._groups_with_edits``); two photos in two groups stay as they are. A second pass finds every pair stacked and
writes nothing. The groups are rows of the current run, so the pass runs after each run that writes one,
for the photos the run touched (an incremental run) or for every photo that can be an edit (a full run).
An encoder with no measured cut refuses the pass (:class:`EditedCopyCutMissingError`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import structlog

from src.db.repos import library_edited_copies as repo
from src.domain import edited_copies as rule
from src.domain.near_dup import order_pair
from src.services.core_encoder import encoder_name_of_space
from src.services.library import stack_pass
from src.services.library.stack_pass import Outcome
from src.services.near_duplicates.vectors import fetch_members


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from src.services.near_duplicates.runs import Env

log = structlog.get_logger(__name__)


def matches(
    pairs: Iterable[repo.CandidatePair],
    cosines: Mapping[tuple[int, int], float],
    cut: float,
    decisions: Mapping[tuple[int, int], str],
) -> dict[int, tuple[int, float]]:
    """Each edit's best original: the pairs whose first photo is an editing program's tag and whose
    second is none or the camera's own, chosen by capture time, then by ``cosines[(edit, other)]``
    (:func:`~src.domain.edited_copies.best_original`). A pair a person broke (a ``different`` verdict,
    keyed as :func:`~src.domain.near_dup.order_pair` orders it) is no candidate: an unstack beats the rule."""
    candidates: dict[int, list[tuple[int, float, float]]] = {}
    for p in pairs:
        if decisions.get(order_pair(p.photo_key, p.other_key)) == 'different':
            continue
        cosine = cosines.get((p.photo_key, p.other_key))
        if cosine is not None and rule.is_edit_of(p.software, p.other_software, p.camera_model):
            candidates.setdefault(p.photo_key, []).append((p.other_key, cosine, p.gap_s))
    found = {e: rule.best_original(c, cut) for e, c in candidates.items()}
    return {e: m for e, m in found.items() if m is not None}


async def _edit_pairs(env: Env, page: Sequence[int]) -> list[repo.CandidatePair]:
    """The candidate pairs of every edit among ``page`` and the photos next to it: a touched photo may
    be the original of an edit that was not touched, and an edit is matched against all its candidates."""
    async with env.scope() as session:
        pairs = await repo.candidate_pairs(session, env.project_id, page)
        seen = set(page)
        extra = sorted(
            {
                p.other_key
                for p in pairs
                if p.other_key not in seen
                and rule.is_edit_of(p.other_software, p.software, p.camera_model)
            }
        )
        if extra:
            pairs = [*pairs, *await repo.candidate_pairs(session, env.project_id, extra)]
    return pairs


async def _cosines(env: Env, pairs: Sequence[repo.CandidatePair]) -> dict[tuple[int, int], float]:
    keys = {k for p in pairs for k in (p.photo_key, p.other_key)}
    docs = await fetch_members(env, keys)
    return {
        (p.photo_key, p.other_key): float(
            np.dot(docs[p.photo_key].vector, docs[p.other_key].vector)
        )
        for p in pairs
        if p.photo_key in docs and p.other_key in docs
    }


async def stack_edited_copies(
    env: Env, run_id: uuid.UUID, touched: Collection[int] | None
) -> Outcome:
    """Stack the edits of the current run's library with their originals.

    ``touched`` are the photos an incremental run regrouped (only they can be a new edit or a new original
    of one); ``None`` reads every photo that can be an edit (a full run).

    Raises:
        EditedCopyCutMissingError: the library's encoder has no measured cut (nothing is read or written).
    """
    cut = rule.edited_copy_cut(encoder_name_of_space(env.plan.space_key))
    decisions = await stack_pass.live_verdicts(env)
    total = Outcome()
    async for page in stack_pass.page_keys(env, touched, repo.edit_keys_page):
        pairs = await _edit_pairs(env, page)
        found = matches(pairs, await _cosines(env, pairs), cut, decisions)
        if found:
            done = await stack_pass.apply(env, run_id, rule.EDITED_COPY, found)
            total = Outcome(
                total.stacks + done.stacks, total.joined + done.joined, total.edits + done.edits
            )
    return total
