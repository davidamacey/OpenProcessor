"""Reads and small writes behind the near-duplicate routes (status, runs, groups, decisions).

Everything runs in the caller's project scope; a run, a group or a decision of another project
is simply not found. The status tells Cropwright what to do next: ``no_run`` (start a full
build), ``pending`` (a rescore is due) or ``rebuild_required`` (the active profile or the primary
embedding space is not the one the current run grouped).
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import uuid
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    claims,
    duplicate_verdicts as verdicts,
    items,
    library_hidden,
    near_dup as repo,
    near_dup_visibility,
    photo_locks,
    photo_state,
    photos,
)
from src.db.session import project_tx
from src.domain import claim_builders, near_dup as rules
from src.domain.embedding_spaces import Target
from src.domain.wire_ids import WireIdError, parse_dashed, to_uuid
from src.schemas.curation import near_duplicates as wire
from src.services.embedding_spaces.resolve import embedding_space
from src.services.jobs.service import rejection, start_job
from src.services.library.exclusion_filters import keys_kept_by, view_filter
from src.services.near_duplicates import library_view, member_views, pending
from src.services.near_duplicates.profiles import NoActiveProfileError, active_profile


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

LEVELS: tuple[wire.Level, ...] = ('image', 'item')
_TARGETS = {'image': Target.FRAME, 'item': Target.ITEM}
DEFAULT_PAGE = 100
MAX_PAGE = 500
KIND_FOR_MODE = {'full': 'near_dup_score', 'incremental': 'near_dup_rescore'}

_NearDupRefusal = Literal[
    'cursor_invalid',
    'run_not_found',
    'group_not_found',
    'member_invalid',
    'member_not_found',
    'decision_not_found',
]


def _refused(status: int, code: _NearDupRefusal, message: str) -> RequestRejectedError:
    """The refusal for a near-duplicate code the shared job refusal does not list."""
    return RequestRejectedError(status, {'error': code, 'message': message})


def run_view(run: repo.RunRow) -> wire.NearDupRunView:
    """A run as it was written. Its counts (``dedup_groups``, ``grouped_members``, ``largest_group``)
    are statistics of the scoring run, not a list: they carry no id and name no photo, so the
    exclusion rules do not reach them. The groups and members the routes list are in view."""
    return wire.NearDupRunView(
        id=str(run.id), level=run.level, mode=run.mode, status=run.status, space=run.space,
        algorithm_version=run.algorithm_version, profile_revision=run.profile_revision,
        params=run.params, members_scored=run.members_scored, dedup_groups=run.dedup_groups,
        leak_groups=run.leak_groups, grouped_members=run.grouped_members,
        largest_group=run.largest_group, oversized_split=run.oversized_split,
        holdout_absorbed=run.holdout_absorbed, started_at=run.started_at.isoformat(),
        finished_at=None if run.finished_at is None else run.finished_at.isoformat(),
    )  # fmt: skip


async def _level_status(
    session: AsyncSession, project: uuid.UUID, level: wire.Level, profile_revision: int | None
) -> wire.NearDupLevelStatus:
    current = await repo.current_run(session, project, level)
    count = await repo.pending_count(session, project, level)
    reasons: list[wire.StaleReason] = []
    if current is None:
        reasons.append('no_run')
    else:
        space = await embedding_space(_TARGETS[level])
        if current.profile_revision != profile_revision or current.space != space.space_key:
            reasons.append('rebuild_required')
    if count:
        reasons.append('pending')
    return wire.NearDupLevelStatus(
        level=level,
        current_run=None if current is None else run_view(current),
        pending_count=count,
        stale_reasons=reasons,
    )


async def status(session: AsyncSession, project: uuid.UUID) -> wire.NearDupStatus:
    async with project_tx(session, project):
        try:
            profile = await active_profile(session, project)
            revision, active = (
                profile.revision,
                wire.NearDupActiveProfile(name='default', revision=profile.revision),
            )
        except NoActiveProfileError:
            revision, active = None, None
        levels = [await _level_status(session, project, level, revision) for level in LEVELS]
    return wire.NearDupStatus(profile=active, levels=levels)


async def start_run(
    session: AsyncSession, project: uuid.UUID, body: wire.NearDupRunRequest, requested_by: str
) -> wire.NearDupRunStarted:
    kind = KIND_FOR_MODE[body.mode]
    if body.level == 'item':
        async with project_tx(session, project):
            has_image_run = await repo.current_run(session, project, 'image') is not None
        if not has_image_run:
            raise rejection(
                409,
                'no_image_run',
                "the item level groups inside the image level's leak groups: "
                'run the image level first',
            )
    result = await start_job(
        session, kind, project, params={'level': body.level}, requested_by=requested_by
    )
    return wire.NearDupRunStarted(job_id=str(result.job.id), kind=kind)


async def runs(
    session: AsyncSession, project: uuid.UUID, level: str | None, limit: int
) -> wire.NearDupRunPage:
    async with project_tx(session, project):
        rows = await repo.list_runs(session, project, level, limit)
        return wire.NearDupRunPage(items=[run_view(r) for r in rows])


async def run(session: AsyncSession, project: uuid.UUID, run_id: uuid.UUID) -> wire.NearDupRunView:
    async with project_tx(session, project):
        found = await repo.get_run(session, run_id)
        if found is None or found.project_id != project:
            raise _refused(404, 'run_not_found', f'no near-duplicate run {run_id}')
        return run_view(found)


def _summary_view(
    level: wire.Level, row: repo.GroupSummaryRow, wire_ids: dict[int, str], keys: dict[str, str]
) -> wire.NearDupGroupSummary:
    representative = wire_ids[row.representative_id]
    return wire.NearDupGroupSummary(
        representative_thumbnail_url=member_views.thumbnail_url(
            level, representative, keys[representative]
        ),
        group_id=str(row.lineage_id), purpose=row.purpose,
        size=row.member_count, representative_id=representative,
        min_edge_cosine=row.min_edge_cosine, min_cosine_to_rep=row.min_cosine_to_rep,
        has_holdout=row.has_holdout,
    )  # fmt: skip


def _parse_cursor(cursor: str) -> list[str]:
    try:
        return base64.urlsafe_b64decode(cursor.encode()).decode().split('|')
    except (ValueError, binascii.Error):
        raise _refused(422, 'cursor_invalid', 'the cursor is not one this route issued') from None


def _make_cursor(*parts: object) -> str:
    return base64.urlsafe_b64encode('|'.join(map(str, parts)).encode()).decode()


def _decode_cursor(cursor: str | None) -> tuple[int, uuid.UUID] | None:
    if cursor is None:
        return None
    try:
        size, lineage = _parse_cursor(cursor)
        found = int(size), parse_dashed(lineage)
    except ValueError:
        found = None
    if found is None or found[1] is None:
        raise _refused(422, 'cursor_invalid', 'the cursor is not one this route issued')
    return found[0], found[1]


def _encode_cursor(row: repo.GroupSummaryRow) -> str:
    return _make_cursor(row.member_count, row.lineage_id)


MIN_GROUP_SIZE = 2
"""A group shows while at least this many of its members are in view."""


async def visible_members(
    session: AsyncSession, project: uuid.UUID, level: wire.Level, members: list[int]
) -> set[int]:
    """The members whose photo the library's exclusion rules keep in view (all of them while no
    hide-level rule is enabled): two set reads."""
    view = await view_filter(session, project)
    if not view.applies:
        return set(members)
    photos = await repo.member_photo_keys(session, project, level, members)
    kept = set(await keys_kept_by(session, view, sorted(set(photos.values()))))
    return {m for m, p in photos.items() if p in kept}


def _regrouped(row: repo.GroupSummaryRow, kept: list[int]) -> repo.GroupSummaryRow:
    """A group as its members in view make it: their number, and the closest of them to the stored
    representative when that one is out of view (``kept`` closest first)."""
    rep = row.representative_id if row.representative_id in kept else kept[0]
    return dataclasses.replace(row, member_count=len(kept), representative_id=rep)


async def viewed_groups(
    session: AsyncSession,
    project: uuid.UUID,
    level: wire.Level,
    run_id: uuid.UUID,
    purpose: wire.Purpose,
    rows: list[repo.GroupSummaryRow],
    *,
    min_size: int = MIN_GROUP_SIZE,
    library_hides: bool = False,
) -> list[repo.GroupSummaryRow]:
    """A page of groups with the members a hide rule keeps out of view taken out: a group with fewer
    than ``min_size`` (at least :data:`MIN_GROUP_SIZE`) left is not shown. ``library_hides`` also
    takes out the members of a library's trashed and hidden photos, for a caller that regroups from
    the stored members. Unchanged while no hide rule is enabled; else three or four set reads for the
    page."""
    if not rows or not (await view_filter(session, project)).applies:
        return rows
    floor = max(min_size, MIN_GROUP_SIZE)
    members = await repo.lineage_members(session, run_id, [r.lineage_id for r in rows], purpose)
    every = [m for ms in members.values() for m in ms]
    kept = await visible_members(session, project, level, every)
    if library_hides:
        kept -= await library_hidden.hidden_member_keys(session, project, level, kept)
    out = []
    for r in rows:
        shown = [m for m in members.get(r.lineage_id, []) if m in kept]
        if len(shown) >= floor:
            out.append(_regrouped(r, shown))
    return out


async def _hidden_members(
    session: AsyncSession, project: uuid.UUID, level: wire.Level, members: list[int]
) -> set[int]:
    """The members of a library that no list shows: a trashed or hidden photo's, and a photo the
    exclusion rules keep out of view. Nothing in a workspace."""
    if not await photo_state.is_library(session, project):
        return set()
    hidden = await library_hidden.hidden_member_keys(session, project, level, members)
    return hidden | (set(members) - await visible_members(session, project, level, members))


MAX_EXTRA_READS = 5
"""A library page that came up short because of hidden members reads on, at most this many more
times; then it is returned as it is, with the cursor that goes on."""


@dataclasses.dataclass(frozen=True)
class _GroupsRead:
    shown: list[repo.GroupSummaryRow]
    next_row: repo.GroupSummaryRow | None
    """The stored group the next cursor follows; ``None`` at the end of the run."""
    any_stored: bool


async def _read_groups(
    session: AsyncSession,
    project: uuid.UUID,
    current: repo.RunRow,
    *,
    level: wire.Level,
    purpose: wire.Purpose,
    min_size: int,
    has_holdout: bool | None,
    after: tuple[int, uuid.UUID] | None,
    limit: int,
) -> _GroupsRead:
    """One page of stored groups. A library lists its trashed and hidden photos only on its own
    screens, so its groups are counted over the shown members and the read goes on past groups
    left empty by that, until ``limit`` are shown, the run ends or the extra reads are used."""
    library = await photo_state.is_library(session, project)
    shown: list[repo.GroupSummaryRow] = []
    stored: dict[uuid.UUID, repo.GroupSummaryRow] = {}
    last: repo.GroupSummaryRow | None = None
    more = any_stored = False
    for _read in range(1 + (MAX_EXTRA_READS if library else 0)):
        rows = await repo.page_groups(
            session, current.id, purpose=purpose, min_size=min_size, has_holdout=has_holdout,
            after=after, limit=limit + 1,
        )  # fmt: skip
        scanned = rows[:limit]
        any_stored = any_stored or bool(rows)
        more = len(rows) > limit
        kept = scanned
        if library:
            seen = await near_dup_visibility.group_visibility(
                session, current.id, level, purpose, [r.lineage_id for r in scanned]
            )
            kept = library_view.shown_groups(scanned, seen, min_size=min_size)
            kept = await viewed_groups(
                session, project, level, current.id, purpose, kept,
                min_size=min_size, library_hides=True,
            )  # fmt: skip
        stored.update((r.lineage_id, r) for r in scanned)
        shown += kept
        if scanned:
            last = scanned[-1]
        if len(shown) >= limit or not more or last is None:
            break
        after = (last.member_count, last.lineage_id)
    if len(shown) > limit:
        shown = shown[:limit]
        return _GroupsRead(shown, stored[shown[-1].lineage_id], any_stored)
    return _GroupsRead(shown, last if more else None, any_stored)


async def groups(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    level: wire.Level,
    purpose: wire.Purpose,
    min_size: int,
    has_holdout: bool | None,
    cursor: str | None,
    limit: int,
) -> wire.NearDupGroupPage:
    after = _decode_cursor(cursor)
    async with project_tx(session, project):
        current = await repo.current_run(session, project, level)
        if current is None:
            title, reason = never_searched_words(level)
            return wire.NearDupGroupPage(
                items=[], next_cursor=None, empty_reason=reason, empty_title=title
            )
        found = await _read_groups(
            session, project, current, level=level, purpose=purpose, min_size=min_size,
            has_holdout=has_holdout, after=after, limit=limit,
        )  # fmt: skip
        wire_ids = await repo.member_wire_ids(
            session, project, level, [r.representative_id for r in found.shown]
        )
        keys = await member_views.cache_keys(session, project, level, list(wire_ids.values()))
    return wire.NearDupGroupPage(
        items=[_summary_view(level, r, wire_ids, keys) for r in found.shown],
        next_cursor=None if found.next_row is None else _encode_cursor(found.next_row),
        empty_reason=None
        if found.any_stored or cursor
        else empty_reason_text(
            current, level, purpose, await _without_vector(session, project, level)
        ),
    )


WITHOUT_VECTOR_CAP = 100_000
"""The count of members with no vector stops here: the empty page names it, it never scans on."""


async def _without_vector(session: AsyncSession, project: uuid.UUID, level: wire.Level) -> int:
    """How many photos or items hold no vector of the level's space: a run can only compare the
    others."""
    async with project_tx(session, project):
        space = await embedding_space(_TARGETS[level])
        return await repo.count_without_vector(
            session, project, level, space.vector_table, cap=WITHOUT_VECTOR_CAP
        )


def never_searched_words(level: wire.Level) -> tuple[str, str]:
    """The heading and the sentence of a level nobody has searched yet: a person is told nothing was looked
    for, not that nothing was found."""
    what = 'Duplicates' if level == 'image' else 'Duplicate items'
    return f'{what} not searched yet', f'{what} have not been searched for yet.'


def empty_reason_text(
    run: repo.RunRow, level: wire.Level, purpose: wire.Purpose, without_vector: int
) -> str:
    """Why a run's page is empty: the cut and how many members were compared, plus the members
    that could not be (no vector), which is the usual reason a run compared fewer than exist."""
    cut = rules.purpose_cut(run.params, purpose)
    noun = 'images' if level == 'image' else 'items'
    text = f'0 {purpose} groups at cosine {cut} among {run.members_scored} {noun}'
    if without_vector:
        text += (
            f'; {without_vector} {noun} have no vector in this space and were not compared '
            '(Reprocess with scope embed fills them)'
        )
    return text


async def group(
    session: AsyncSession,
    project: uuid.UUID,
    level: wire.Level,
    group_id: uuid.UUID,
) -> wire.NearDupGroupDetail:
    async with project_tx(session, project):
        current = await repo.current_run(session, project, level)
        found = None
        for purpose in ('dedup', 'leak'):
            if current is not None and found is None:
                found = await repo.group_with_members(session, current.id, group_id, purpose)
        if found is None:
            raise _refused(404, 'group_not_found', f'no current {level} group {group_id}')
        summary, keyed = found
        hidden = await _hidden_members(session, project, level, [m for m, _r, _c in keyed])
        if hidden:
            kept = library_view.shown_members(summary, keyed, hidden)
            if kept is None:
                raise _refused(404, 'group_not_found', f'no current {level} group {group_id}')
            summary, keyed = kept
        wire_ids = await repo.member_wire_ids(session, project, level, [m for m, _r, _c in keyed])
        members = [(wire_ids[m], rep, c) for m, rep, c in keyed if m in wire_ids]
        representative = wire_ids[summary.representative_id]
        pinned = await verdicts.live_verdicts(session, project, level, member=representative)
        keyed_facts = await repo.member_facts(session, project, level, wire_ids)
        keys = await member_views.cache_keys(session, project, level, list(wire_ids.values()))
    facts = {wire_ids[k]: f for k, f in keyed_facts.items()}
    cut = None if current is None else rules.purpose_cut(current.params, summary.purpose)
    pins = member_views.pins_to(representative, pinned)
    return wire.NearDupGroupDetail(
        group=_summary_view(level, summary, wire_ids, keys),
        members=[member_views.member_view(level, m, facts, pins, keys, cut=cut) for m in members],
    )


def _picture(level: str, member_id: str, keys: Mapping[str, str]) -> str | None:
    """A member's picture url, ``None`` once the member is gone: the verdict stays in the person's
    history (an undo reads it) without a picture."""
    key = keys.get(member_id)
    return None if key is None else member_views.thumbnail_url(level, member_id, key)


def _decision_view(row: verdicts.VerdictRow, keys: Mapping[str, str]) -> wire.NearDupDecisionView:
    return wire.NearDupDecisionView(
        id=str(row.verdict_id), level=row.level, a_id=row.first, b_id=row.second,
        decision=row.decision, decided_by=row.actor, decided_at=row.at.isoformat(),
        a_thumbnail_url=_picture(row.level, row.first, keys),
        b_thumbnail_url=_picture(row.level, row.second, keys),
    )  # fmt: skip


def _decode_decision_cursor(cursor: str | None) -> int:
    if cursor is None:
        return verdicts.NEWEST
    try:
        (claim_id,) = _parse_cursor(cursor)
        return int(claim_id)
    except ValueError:
        raise _refused(422, 'cursor_invalid', 'the cursor is not one this route issued') from None


def _check_members(*member_ids: str) -> None:
    """A verdict names its members by wire id; anything else is refused before a read."""
    try:
        for member_id in member_ids:
            to_uuid(member_id)
    except WireIdError as exc:
        raise _refused(422, 'member_invalid', str(exc)) from None


async def decisions(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    level: wire.Level | None,
    member_id: str | None,
    cursor: str | None,
    limit: int,
) -> wire.NearDupDecisionPage:
    """The pinned pairs, newest first; a pair with a member the library's exclusion rules hide is
    not served (its ids and thumbnails would show the photo), so a page may hold fewer than
    ``limit``."""
    before = _decode_decision_cursor(cursor)
    if member_id is not None:
        _check_members(member_id)
    async with project_tx(session, project):
        rows = await verdicts.page_verdicts(
            session, project, level=level, member=member_id, before=before, limit=limit + 1
        )
        scanned = rows[:limit]
        shown = scanned
        if await photo_state.is_library(session, project):
            hidden: set[str] = set()
            for lv in LEVELS:
                ids = [m for r in scanned if r.level == lv for m in (r.first, r.second)]
                hidden |= await library_hidden.hidden_wire_ids(session, project, lv, ids)
            shown = library_view.shown_decisions(scanned, hidden)
        shown = await _pairs_in_view(session, project, shown)
        keys: dict[str, dict[str, str]] = {
            level: await member_views.cache_keys(
                session,
                project,
                level,
                sorted({m for r in shown if r.level == level for m in (r.first, r.second)}),
            )
            for level in LEVELS
        }
    last = scanned[-1] if len(rows) > limit else None
    return wire.NearDupDecisionPage(
        items=[_decision_view(r, keys[r.level]) for r in shown],
        next_cursor=None if last is None else _make_cursor(last.claim_id),
    )


async def _pairs_in_view(
    session: AsyncSession, project: uuid.UUID, rows: list[verdicts.VerdictRow]
) -> list[verdicts.VerdictRow]:
    """The pairs whose two members the view keeps (all of them while no hide rule is enabled); a
    member that is gone counts as out of view. Per level: one key read and the two of
    :func:`visible_members`."""
    if not rows or not (await view_filter(session, project)).applies:
        return rows
    kept: set[tuple[str, str]] = set()
    for level in sorted({r.level for r in rows}):
        ids = sorted({m for r in rows if r.level == level for m in (r.first, r.second)})
        if level == 'image':
            keys = await photos.photo_keys_by_image_id(session, project, ids)
        else:
            keys = await items.item_keys_by_crop_id(session, project, ids)
        shown = await visible_members(
            session, project, cast('wire.Level', level), list(keys.values())
        )
        kept |= {(level, m) for m, k in keys.items() if k in shown}
    return [r for r in rows if (r.level, r.first) in kept and (r.level, r.second) in kept]


async def _lock_pair(
    session: AsyncSession, project: uuid.UUID, level: str, first: str, second: str
) -> dict[str, int]:
    """Lock both members of a pair, in key order, and return the keys of those that exist.

    Every verdict write on a pair holds these locks before it reads the pair's live verdict, so
    two concurrent writes on one pair queue up and the second sees the first's verdict (read
    committed: each statement reads what committed before it). An item is locked by
    ``lock_items`` (rank 6, 15a section 7); a photo by ``lock_photos`` (rank 5), since a photo
    with no items would leave nothing to lock."""
    if level == 'image':
        keys = await photos.photo_keys_by_image_id(session, project, (first, second))
        held = set(await photo_locks.lock_photos(session, keys.values()))
    else:
        keys = await items.item_keys_by_crop_id(session, project, (first, second))
        held = set(await items.lock_items(session, keys.values()))
    return {member: key for member, key in keys.items() if key in held}


class VerdictWrite(NamedTuple):
    """What a verdict write answers: the new verdict's id and the live verdicts it replaced."""

    verdict_id: uuid.UUID
    replaced: list[verdicts.VerdictRow]


async def write_verdict(
    session: AsyncSession,
    project: uuid.UUID,
    level: wire.Level,
    pair: tuple[str, str],
    decision: str,
    keys: Mapping[str, int],
    *,
    op_id: str | None = None,
) -> VerdictWrite:
    """The verdict claim of one pair, in the caller's transaction (both members already locked by the
    caller): a live verdict on the pair is withdrawn in the same write and its id carries over, both
    members are marked pending, and the verdict's id is answered with the verdicts it replaced.
    ``pair`` is in sorted order and ``keys`` holds the member key of each of its two ids. Shared by
    the decisions route (no operation) and the library's stacks (``op_id`` of the stack edit, on the
    verdict and on the withdraws, so that its undo finds them)."""
    first, second = pair
    live = await verdicts.verdicts_of_pair(
        session, project, level=level, first=first, second=second
    )
    verdict_id = live[0].verdict_id if live else uuid.uuid4()
    drafts = [claim_builders.withdraw_claim(v.claim_id, op_id=op_id) for v in live]
    drafts += claim_builders.duplicate_verdict(
        first,
        second,
        verdict_id=verdict_id,
        level=verdicts.CLAIM_LEVEL[level],
        decision=decision,
        op_id=op_id,
    )
    await claims.append_claims(session, project, drafts)
    await pending.enqueue_keys(
        session, project, level, [keys[first], keys[second]], 'vector_changed'
    )
    return VerdictWrite(verdict_id, live)


async def decide(
    session: AsyncSession, project: uuid.UUID, body: wire.NearDupDecisionIn
) -> wire.NearDupDecisionView:
    """Record the verdict as a claim and mark both members pending, so the next rescore applies
    it. A live verdict on the same pair is withdrawn in the same write and its id carries over:
    a pair holds one verdict, whose ``DELETE`` stays the same. A member that is not one of the
    project's is refused (404)."""
    first, second = sorted((body.a_id, body.b_id))
    _check_members(first, second)
    async with project_tx(session, project):
        keys = await _lock_pair(session, project, body.level, first, second)
        missing = sorted({first, second} - keys.keys())
        if missing:
            raise _refused(
                404,
                'member_not_found',
                f'no {body.level} {missing[0]} in this project',
            )
        verdict_id = (
            await write_verdict(session, project, body.level, (first, second), body.decision, keys)
        ).verdict_id
        row = await verdicts.find_verdict(session, project, verdict_id)
        if row is not None:
            pictures = await member_views.cache_keys(
                session, project, row.level, [row.first, row.second]
            )
    if row is None:
        msg = f'verdict {verdict_id} was written but is not live'
        raise RuntimeError(msg)
    return _decision_view(row, pictures)


async def undecide(session: AsyncSession, project: uuid.UUID, decision_id: uuid.UUID) -> None:
    """Withdraw the live verdict ``decision_id`` and mark both members pending. The verdict is
    read again once its pair is locked: a concurrent withdraw that committed first makes it 404."""
    async with project_tx(session, project):
        row = await verdicts.find_verdict(session, project, decision_id)
        keys: dict[str, int] = {}
        if row is not None:
            keys = await _lock_pair(session, project, row.level, row.first, row.second)
            row = await verdicts.find_verdict(session, project, decision_id)
        if row is None:
            raise _refused(404, 'decision_not_found', f'no decision {decision_id}')
        await claims.append_claims(
            session, project, [claim_builders.withdraw_claim(row.claim_id, op_id=None)]
        )
        await pending.enqueue_keys(session, project, row.level, keys.values(), 'vector_changed')
