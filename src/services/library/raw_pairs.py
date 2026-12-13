"""The RAW+JPEG pass: a camera RAW and a still of the same shot, in different folders, join one stack.

After the edited-copy pass (:mod:`src.services.library.stack_chain`) the pass reads, for the photos it looks at,
the other photos taken in the same second (``library_raw_pairs.neighbours``) and what the rule reads of each
(``library_raw_pairs.facts``, :func:`_gather`), reads the stored image vectors of the pairs that pass the first three tests
(:func:`src.domain.raw_pairs.candidate_pairs`) and the live verdicts of the library, and lets the rule decide
(:func:`src.domain.raw_pairs.resolve`): a pair stands only when each photo is the other's one candidate, no
person broke it, and its aspects agree or its vector cosine reaches the encoder's edited-copy cut. The
neighbours of the partners are read too, so a still that a second RAW also claims is seen as ambiguous.

What is written is the edited-copy pass's own (:mod:`src.services.library.stack_pass`) with the reason
``raw_pair``: the still is the representative and the automatic top, the RAW the member. A RAW or still already
in a stack takes its partner in, the reason of that stack staying, and two photos in two stacks stay as they are.
A second pass writes nothing. An encoder with no measured cut refuses the pass
(:class:`~src.domain.edited_copies.EditedCopyCutMissingError`), as it refuses the edited-copy pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from src.db.repos import duplicate_verdicts as verdicts, library_raw_pairs as repo
from src.domain import edited_copies as edit_rule, raw_pairs as rule
from src.services.core_encoder import encoder_name_of_space
from src.services.library import stack_pass
from src.services.near_duplicates.vectors import fetch_members


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from src.services.near_duplicates.runs import Env


@dataclass(frozen=True)
class Result:
    """What a pass did: the stacks written, and the pairs it left alone for a reason it counts."""

    written: stack_pass.Outcome = field(default_factory=stack_pass.Outcome)
    ambiguous: int = 0
    """RAWs with a candidate and no unique one: nothing is stacked (fail closed)."""
    unscored: int = 0
    """Pairs that stand but have no stored vector on a side; a later pass takes them."""

    def plus(self, other: Result) -> Result:
        w, o = self.written, other.written
        return Result(
            stack_pass.Outcome(w.stacks + o.stacks, w.joined + o.joined, w.edits + o.edits),
            self.ambiguous + other.ambiguous,
            self.unscored + other.unscored,
        )


async def _gather(
    env: Env, page: Sequence[int]
) -> tuple[dict[int, rule.Facts], list[tuple[int, int]]]:
    """The facts and the photo pairs of the second of every photo of ``page``, and of every partner a pair of
    the page found: a still is seen with all the RAWs of its second, not only the one that brought it."""
    async with env.scope() as session:
        pairs = await repo.neighbours(session, env.project_id, page)
        facts = await repo.facts(
            session, env.project_id, sorted({*page, *(k for pair in pairs for k in pair)})
        )
        seen = set(page)
        partners = sorted({k for p in rule.candidate_pairs(facts, pairs) for k in p} - seen)
        if partners:
            more = await repo.neighbours(session, env.project_id, partners)
            known = set(facts)
            facts |= await repo.facts(
                session,
                env.project_id,
                sorted({k for pair in more for k in pair} - known),
            )
            pairs = [*pairs, *more]
    return facts, pairs


async def _cosines(env: Env, pairs: Sequence[rule.Pair]) -> dict[rule.Pair, float]:
    docs = await fetch_members(env, {k for p in pairs for k in p})
    return {
        (raw, still): float(np.dot(docs[raw].vector, docs[still].vector))
        for raw, still in pairs
        if raw in docs and still in docs
    }


async def _broken(env: Env) -> Mapping[tuple[int, int], str]:
    """The live verdicts of the library's photo pairs (the rule drops the ``different`` ones)."""
    async with env.scope() as session:
        return await verdicts.live_pairs(session, env.project_id, 'image')


async def stack_raw_pairs(env: Env, run_id: uuid.UUID, touched: Collection[int] | None) -> Result:
    """Stack each RAW of the current run's library with its still.

    ``touched`` are the photos an incremental run regrouped, or the photos whose time moved (only they can
    form a new pair); ``None`` reads every RAW photo (a full run).

    Raises:
        EditedCopyCutMissingError: the library's encoder has no measured cut (nothing is read or written).
    """
    cut = edit_rule.edited_copy_cut(encoder_name_of_space(env.plan.space_key))
    decisions = await _broken(env)
    total = Result()
    async for page in stack_pass.page_keys(env, touched, repo.raw_keys_page):
        facts, photo_pairs = await _gather(env, page)
        candidates = rule.candidate_pairs(facts, photo_pairs)
        found = rule.resolve(facts, photo_pairs, await _cosines(env, candidates), decisions, cut)
        written = (
            await stack_pass.apply(env, run_id, rule.RAW_PAIR, found.best)
            if found.best
            else stack_pass.Outcome()
        )
        total = total.plus(Result(written, found.ambiguous, found.unscored))
    return total
