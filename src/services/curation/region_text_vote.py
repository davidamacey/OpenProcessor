"""The vote job (``region_text_vote``): the photos of one object agree on one reading.

A group is a dedup group of the library's current item-level near-duplicate run; with the
``capture_window`` basis it is cut where two photos were taken further apart than the profile's
window. Each group is one transaction: its items are locked (rank 6, the order a person's edit also
takes), their readings read fresh, the vote decided and written as ``vote`` rows of ``box_texts``
through :mod:`src.db.repos.vote_results`, and the items refolded. A person's typed reading decides
its group and is never overwritten: the fold ranks it above every machine reading, and a group
whose typed members disagree gets no vote. A second pass over unchanged frames writes nothing.

The profile's method ``off`` (the default) and an effective text mode of ``off`` write nothing.
Counts and codes only; no reading is logged or put in a job row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.core.logging import get_logger
from src.db.repos import vote_results
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.items import lock_items
from src.db.repos.records import modify_project_state
from src.db.repos.region_text import finish_run, open_run
from src.domain.region_text import (
    TypedReadingsDisagreeError,
    VoteReading,
    decide_vote,
    normalize,
    split_by_window,
    text_tier,
    vote_id_of,
)
from src.domain.region_text_watermark import with_mark
from src.services.curation.identity_text_mode import project_mode, region_text_marked, text_admitted
from src.services.jobs.bound import bound_job_project
from src.services.record.apply import apply
from src.services.record.context import active_region_profile, fold_context


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.detection_profile import DetectionProfile
    from src.config.identity_text import IdentityTextMode
    from src.domain.region_text_watermark import Mark
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

WATERMARK_KEY = 'region_text_vote_marker'
"""The ``project_state`` row of the vote sweep. The name is pinned by the table's key check
(migration ``0020``); the document holds the marks ``seen`` and ``voted``
(:mod:`src.domain.region_text_watermark`)."""
VOTE_VERSION = 'vote-1'
_MACHINE_READERS = ('ocr', 'vlm')
"""A reading's source in the order the vote prefers it: the line reader and OCR give a probability
per character, a VLM only a line score."""


@dataclass(frozen=True)
class VotePlan:
    """What the profile asks of one pass."""

    method: str
    basis: str
    window_s: float
    min_frames: int
    confident_char_min: float

    @property
    def params(self) -> dict[str, Any]:
        return {'basis': self.basis, 'window_s': self.window_s, 'min_frames': self.min_frames}


@dataclass(frozen=True)
class Frame:
    """One object's box that can take part: its best reading, or the reading a person typed."""

    item_key: int
    box_key: int
    taken_utc: dt.datetime | None
    own_text: str
    typed: bool
    reading: VoteReading | None
    vote_id: uuid.UUID | None


def plan_of(
    profile: DetectionProfile | None, mode: IdentityTextMode, *, marked: bool
) -> VotePlan | None:
    """The pass the profile asks for, or ``None`` when nothing may be written: no profile, the
    method ``off``, or identity text (``marked``, :func:`region_text_marked`) under a mode ``off``."""
    if profile is None or profile.text_vote_method == 'off':
        return None
    if not text_admitted(mode, marked=marked):
        return None
    return VotePlan(
        profile.text_vote_method,
        profile.text_vote_basis,
        profile.text_vote_window_s,
        profile.text_vote_min_frames,
        profile.text_confident_char_min,
    )


async def _plan_now(session: AsyncSession, project: uuid.UUID) -> VotePlan | None:
    """The pass the project's profile and mode allow right now (:func:`plan_of`), read from the
    database: the job asks again before every page, so a library set to ``off`` while a vote runs
    gets no further vote row."""
    return plan_of(
        await active_region_profile(session, project),
        await project_mode(session, project),
        marked=await region_text_marked(session, project),
    )


def _reading_of(rows: Sequence[vote_results.ReadingRow]) -> tuple[str, VoteReading] | None:
    """The reading of one box: its own text and its weight, from the first source that has both a
    text and a confidence."""
    by_reader = {r.reader: r for r in rows if r.reader in _MACHINE_READERS}
    for reader in _MACHINE_READERS:
        row = by_reader.get(reader)
        if row is None or not row.text:
            continue
        text = normalize(row.text)
        mean = row.confidence if row.confidence is not None else row.conf_char_min
        low = row.conf_char_min if row.conf_char_min is not None else row.confidence
        if text and mean is not None and low is not None:
            return row.text, VoteReading(text, low, mean)
    return None


def frames_of(rows: Sequence[vote_results.ReadingRow]) -> list[Frame]:
    """One frame per object: a typed box first, else the box with the strongest reading (ties go
    to the lower ``box_key``)."""
    per_box: dict[int, list[vote_results.ReadingRow]] = {}
    for row in rows:
        per_box.setdefault(row.box_key, []).append(row)
    best: dict[int, tuple[tuple[int, float, float, int], Frame]] = {}
    for box_key in sorted(per_box):
        box = per_box[box_key]
        head = box[0]
        vote_id = next((r.vote_id for r in box if r.reader == vote_results.VOTE_READER), None)
        if head.typed:
            own = normalize(head.state_text or '')
            if not own:
                continue
            frame = Frame(head.item_key, box_key, head.taken_utc, own, True, None, vote_id)
            rank = (1, 1.0, 1.0, -box_key)
        else:
            found = _reading_of(box)
            if found is None:
                continue
            own, reading = found
            frame = Frame(head.item_key, box_key, head.taken_utc, own, False, reading, vote_id)
            rank = (0, reading.conf_min, reading.conf_mean, -box_key)
        if head.item_key not in best or rank > best[head.item_key][0]:
            best[head.item_key] = (rank, frame)
    return [frame for _, frame in sorted(best.values(), key=lambda p: p[1].box_key)]


def chains_of(frames: Sequence[Frame], plan: VotePlan) -> list[list[Frame]]:
    """The frames of one group cut into the sets that vote together."""
    if plan.basis != 'capture_window':
        return [list(frames)] if frames else []
    by_item = {f.item_key: f for f in frames}
    chains = split_by_window([(f.item_key, f.taken_utc) for f in frames], plan.window_s)
    return [[by_item[k] for k in chain] for chain in chains]


@dataclass(frozen=True)
class GroupOutcome:
    """What one group's transaction did, in counts."""

    voted: int = 0
    written: int = 0
    typed_decided: int = 0
    typed_conflict: int = 0
    too_few: int = 0
    stale_removed: int = 0


def vote_rows(
    chain: Sequence[Frame], plan: VotePlan, analyser_id: int, run_id: uuid.UUID, project: uuid.UUID
) -> tuple[list[dict[str, Any]], GroupOutcome]:
    """The ``vote`` rows of one chain, or none when it has too few readings or its typed members
    disagree. A typed member gets no row: its reading is final."""
    typed = tuple(f.own_text for f in chain if f.typed)
    readings = [f.reading for f in chain if f.reading is not None]
    try:
        vote = decide_vote(plan.method, readings, typed, min_frames=plan.min_frames)
    except TypedReadingsDisagreeError:
        return [], GroupOutcome(typed_conflict=1)
    members = [f for f in chain if not f.typed]
    if vote is None or not members:
        return [], GroupOutcome(too_few=1)
    vote_id = vote_id_of(project, [f.box_key for f in chain], plan.method)
    tier = text_tier(vote.text, vote.conf_char_min, plan.confident_char_min)
    rows = [
        {
            'box_key': f.box_key,
            'analyser_id': analyser_id,
            'text': vote.text,
            'text_raw': vote.text,
            'text_frame': f.own_text,
            'confidence': vote.confidence,
            'conf_char_min': vote.conf_char_min,
            'tier': tier,
            'run_id': run_id,
            'vote_id': vote_id,
            'n_frames': vote.n_frames,
            'n_agree': vote.n_agree,
        }
        for f in members
    ]
    return rows, GroupOutcome(voted=1, typed_decided=int(vote.typed))


async def _stale_boxes(
    session: AsyncSession, project: uuid.UUID, frames: Sequence[Frame], kept: set[int]
) -> list[int]:
    """The boxes of earlier votes of these frames that are not in a vote any more."""
    old = sorted({f.vote_id for f in frames if f.vote_id is not None})
    members = await vote_results.vote_members(session, project, old)
    return sorted({k for keys in members.values() for k in keys} - kept)


async def vote_group(
    session: AsyncSession,
    project: uuid.UUID,
    item_keys: Sequence[int],
    plan: VotePlan,
    analyser_id: int,
    run_id: uuid.UUID,
) -> GroupOutcome:
    """Vote one group in the caller's transaction (see the module doc). Items are locked before
    anything is read, so a person's edit that committed first is seen and one that comes later
    waits and then ranks above the vote at the fold."""
    held = await lock_items(session, item_keys)
    rows = await vote_results.member_readings(session, project, held)
    frames = frames_of(rows)
    total = GroupOutcome()
    written: list[dict[str, Any]] = []
    for chain in chains_of(frames, plan):
        chain_rows, outcome = vote_rows(chain, plan, analyser_id, run_id, project)
        written += chain_rows
        total = _add(total, outcome)
    kept = {r['box_key'] for r in written}
    stale = await _stale_boxes(session, project, frames, kept)
    touched = {f.item_key for f in frames if f.box_key in kept}
    if stale:
        more = await vote_results.items_of_boxes(session, project, stale)
        await lock_items(session, [k for k in more if k not in held])
        removed = await vote_results.delete_votes(session, project, stale)
        touched |= set(more)
        total = _add(total, GroupOutcome(stale_removed=removed))
    changed = await vote_results.write_votes(session, project, written)
    total = _add(total, GroupOutcome(written=changed))
    if changed or stale:
        await apply(
            session,
            project,
            item_keys=sorted(touched),
            context=await fold_context(session, project),
        )
    return total


def _add(a: GroupOutcome, b: GroupOutcome) -> GroupOutcome:
    return GroupOutcome(
        a.voted + b.voted,
        a.written + b.written,
        a.typed_decided + b.typed_decided,
        a.typed_conflict + b.typed_conflict,
        a.too_few + b.too_few,
        a.stale_removed + b.stale_removed,
    )


async def _record_voted(ctx: JobContext, project: uuid.UUID, mark: Mark) -> None:
    """Say the vote covered the readings up to ``mark``, the mark read before the first group: a
    reading that arrived while the job ran is newer than it and starts the next vote."""
    async with ctx.session() as session:
        await modify_project_state(
            session, project, WATERMARK_KEY, lambda old: with_mark(old, 'voted', mark)
        )


async def run_vote_job(ctx: JobContext) -> dict[str, int]:
    """``region_text_vote``: groups of the current item run, 200 per page in keyset order, each
    voted in its own transaction. A killed job resumes after the last finished page."""
    totals = dict.fromkeys(
        (
            'groups',
            'voted',
            'written',
            'typed_decided',
            'typed_conflict',
            'too_few',
            'stale_removed',
        ),
        0,
    )
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            covered = await vote_results.readings_mark(session, project)
            plan = await _plan_now(session, project)
            if plan is not None:
                analyser_id = await get_or_create_analyser(
                    session,
                    kind='text_vote',
                    name=plan.method,
                    version=VOTE_VERSION,
                    params=plan.params,
                )
                run_id = await open_run(
                    session,
                    project,
                    trigger='vote',
                    reader=plan.method,
                    reader_version=VOTE_VERSION,
                    created_by='job',
                    job_id=ctx.job_id,
                    params=plan.params,
                )
        if plan is None:
            await _record_voted(ctx, project, covered)
            return {**totals, 'skipped': 1}
        after: tuple[int, uuid.UUID] | None = None
        stopped = False
        while not ctx.cancelled():
            async with ctx.session() as session:
                # the mode can be set to off while the job runs: no page is voted after that
                if await _plan_now(session, project) is None:
                    stopped = True
                    break
                groups = await vote_results.group_page(
                    session, project, after=after, min_frames=plan.min_frames
                )
            if not groups:
                break
            for group in groups:
                async with ctx.session() as session:
                    outcome = await vote_group(
                        session, project, group.item_keys, plan, analyser_id, run_id
                    )
                totals['groups'] += 1
                for name in totals:
                    if name != 'groups':
                        totals[name] += getattr(outcome, name)
            after = (groups[-1].member_count, groups[-1].lineage_id)
            await ctx.progress(totals['groups'], None, 'vote', totals)
        async with ctx.session() as session:
            await finish_run(session, project, run_id, totals)
        if stopped:
            return {**totals, 'skipped': 1}
        if not ctx.cancelled():
            await _record_voted(ctx, project, covered)
    return totals
