"""The plan and the write the two stack-completing passes share: the edited-copy pass and the RAW+JPEG pass.

Each pass matches pairs ``second photo -> (first photo, cosine)`` (an edit and its original, a RAW and its
still); what to write for the groups the photos are in is the same for both: two loose photos make one stack of
the pass's reason with the original as its representative and automatic top, a photo whose partner is in a
group joins it and the group's reason stays, a photo in a near-copy group takes its partner in, and two photos
in two groups are left alone. A stack holding two photos in one group is done.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from src.db.repos import duplicate_verdicts as verdicts, library_edited_copies as repo, photo_locks
from src.domain import edited_copies as rule
from src.domain.near_dup import DEFAULT_MAX_GROUP_SIZE
from src.services.near_duplicates.vectors import fetch_members


if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterator,
        Awaitable,
        Callable,
        Collection,
        Iterator,
        Mapping,
        Sequence,
    )

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.near_duplicates.runs import Env

KEYS_PER_PAGE: Final = 200
"""Photos read per statement: each brings the photos of its window (a burst's frames)."""

type KeysPage = Callable[[AsyncSession, uuid.UUID, int | None, int], Awaitable[list[int]]]
"""A keyset page of the photos a full run starts from: ``(session, project, after, limit) -> keys``."""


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
    """What a pass did: stacks made, photos joined to a stack that existed, photos matched."""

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


def chunks(keys: Sequence[int]) -> Iterator[list[int]]:
    """``keys`` in pages of :data:`KEYS_PER_PAGE`."""
    for start in range(0, len(keys), KEYS_PER_PAGE):
        yield list(keys[start : start + KEYS_PER_PAGE])


async def page_keys(
    env: Env, touched: Collection[int] | None, full_page: KeysPage
) -> AsyncIterator[list[int]]:
    """The photos a pass looks at, a page at a time: ``touched`` (the photos an incremental run regrouped), or
    every photo ``full_page`` lists (a full run)."""
    if touched is not None:
        for page in chunks(sorted(touched)):
            yield page
        return
    after: int | None = None
    while True:
        async with env.scope() as session:
            page = await full_page(session, env.project_id, after, KEYS_PER_PAGE)
        if not page:
            return
        yield page
        after = page[-1]


async def live_verdicts(env: Env) -> Mapping[tuple[int, int], str]:
    """The live verdicts of the library's photo pairs, keyed as :func:`src.domain.near_dup.order_pair` orders
    them: what each pass reads so a ``different`` verdict (a person's unstack) beats its rule."""
    async with env.scope() as session:
        return await verdicts.live_pairs(session, env.project_id, 'image')


async def apply(
    env: Env, run_id: uuid.UUID, reason: str, best: Mapping[int, tuple[int, float]]
) -> Outcome:
    """Plan and write one page of stacks of ``reason``: the groups are read and the photos locked in one transaction, the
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
            await repo.write_stack_group(session, run_id, reason, stack.original, dict(stack.edits))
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
