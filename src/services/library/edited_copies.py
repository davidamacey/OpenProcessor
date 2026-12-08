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

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import structlog

from src.db.repos import library_edited_copies as repo, photo_locks
from src.domain import edited_copies as rule
from src.domain.near_dup import DEFAULT_MAX_GROUP_SIZE
from src.services.core_encoder import encoder_name_of_space
from src.services.near_duplicates.vectors import fetch_members


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Collection, Iterable, Iterator, Mapping, Sequence

    from src.services.near_duplicates.runs import Env

log = structlog.get_logger(__name__)

KEYS_PER_PAGE = 200
"""Photos read per statement: each brings the photos of its two-second window (a burst's frames)."""


@dataclass(frozen=True)
class NewStack:
    """A group to write: the original and each edit with its cosine to it."""

    original: int
    edits: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class Join:
    """``photo_key`` joins the group of its partner (``partner`` is the photo already in it)."""

    photo_key: int
    partner: int
    group_id: uuid.UUID
    pair_cosine: float


@dataclass(frozen=True)
class Plan:
    stacks: tuple[NewStack, ...] = ()
    joins: tuple[Join, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.stacks and not self.joins


@dataclass(frozen=True)
class Outcome:
    """What a pass did: stacks made, photos joined to a stack that existed, photos looked at."""

    stacks: int = 0
    joined: int = 0
    edits: int = 0


def plan_stacks(best: Mapping[int, tuple[int, float]], held: Mapping[int, repo.Held]) -> Plan:
    """What to write for the matches ``edit -> (original, cosine)`` given the groups the photos are in.

    Two photos in one group are done. An edit in no group and an original in none make one stack per
    original (all its edits together); an original in a group takes its edits in; an edit in a
    near-copy group takes its original in (an edit already stacked with another original keeps that
    stack). Two photos in different groups are left alone.
    """
    by_original: dict[int, list[tuple[int, float]]] = {}
    for edit, (original, cosine) in sorted(best.items()):
        by_original.setdefault(original, []).append((edit, cosine))
    stacks: list[NewStack] = []
    joins: list[Join] = []
    for original, edits in sorted(by_original.items()):
        home = held.get(original)
        loose = [(e, c) for e, c in edits if e not in held]
        if home is None and loose:
            stacks.append(NewStack(original, tuple(loose)))
            continue
        if home is not None:
            joins.extend(Join(e, original, home.group_id, c) for e, c in loose)
            continue
        for edit, cosine in edits:
            there = held[edit]
            if there.reason == rule.NEAR_COPY:
                joins.append(Join(original, edit, there.group_id, cosine))
                break
    return Plan(tuple(stacks), tuple(joins))


def _chunks(keys: Sequence[int]) -> Iterator[list[int]]:
    for start in range(0, len(keys), KEYS_PER_PAGE):
        yield list(keys[start : start + KEYS_PER_PAGE])


async def _page_keys(env: Env, touched: Collection[int] | None) -> AsyncIterator[list[int]]:
    if touched is not None:
        for page in _chunks(sorted(touched)):
            yield page
        return
    after: int | None = None
    while True:
        async with env.scope() as session:
            page = await repo.edit_keys_page(session, env.project_id, after, KEYS_PER_PAGE)
        if not page:
            return
        yield page
        after = page[-1]


def matches(
    pairs: Iterable[repo.CandidatePair],
    cosines: Mapping[tuple[int, int], float],
    cut: float,
) -> dict[int, tuple[int, float]]:
    """Each edit's best original: the pairs whose first photo is an editing program's tag and whose
    second is none or the camera's own, chosen by capture time, then by ``cosines[(edit, other)]``
    (:func:`~src.domain.edited_copies.best_original`)."""
    candidates: dict[int, list[tuple[int, float, float]]] = {}
    for p in pairs:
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


async def _apply(env: Env, run_id: uuid.UUID, best: Mapping[int, tuple[int, float]]) -> Outcome:
    """Plan and write one page: the groups are read and the photos locked in one transaction, the
    vectors of the representatives that photos join are read before it."""
    keys = sorted({*best, *(o for o, _c in best.values())})
    async with env.scope() as session:
        held = await repo.memberships(session, run_id, keys)
    plan = plan_stacks(best, held)
    if plan.empty:
        return Outcome()
    reps = {h.group_id: h.representative_id for h in held.values()}
    docs = await fetch_members(
        env,
        [*(j.photo_key for j in plan.joins), *(reps[j.group_id] for j in plan.joins)],
    )
    stacked = joined = 0
    async with env.scope() as session:
        await photo_locks.lock_photos(session, [*keys, *(reps[j.group_id] for j in plan.joins)])
        now = await repo.memberships(session, run_id, keys)
        if now != held:
            return Outcome()  # another writer moved a group: the next pass plans again
        for stack in plan.stacks:
            await repo.write_edited_group(session, run_id, stack.original, dict(stack.edits))
            stacked += 1
        for j in plan.joins:
            home = now[j.partner]
            rep = reps[j.group_id]
            if (
                home.member_count >= DEFAULT_MAX_GROUP_SIZE
                or j.photo_key not in docs
                or rep not in docs
            ):
                continue
            await repo.join_group(
                session,
                run_id,
                j.group_id,
                j.photo_key,
                cosine_to_rep=float(np.dot(docs[j.photo_key].vector, docs[rep].vector)),
                pair_cosine=j.pair_cosine,
                reset_top=home.reason == rule.NEAR_COPY,
            )
            joined += 1
    return Outcome(stacks=stacked, joined=joined, edits=len(best))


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
    total = Outcome()
    async for page in _page_keys(env, touched):
        pairs = await _edit_pairs(env, page)
        found = matches(pairs, await _cosines(env, pairs), cut)
        if found:
            done = await _apply(env, run_id, found)
            total = Outcome(
                total.stacks + done.stacks, total.joined + done.joined, total.edits + done.edits
            )
    return total
