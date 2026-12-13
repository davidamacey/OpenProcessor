"""The library's stacks: groups of exact copies and near-copies shown as one tile with a best pick.

A stack is a dedup group of the current image-level near-duplicate run; its id on the wire is the
group's stable ``lineage_id``. The top of a stack is the photo a person picked (a ``stack_pick_set``
claim; the photo picked before it gets a clearing claim in the same operation), else the best of ``src/domain/stack_pick.py`` under the library's culling
profile. Every read goes through ``query.build`` so a stack never shows a photo the view leaves out and
its size counts only the photos shown. Making a stack by hand writes the same ``duplicate_verdict``
claims the Duplicates page writes (``near_duplicates.status.write_verdict``) and, in the same
transaction, the person's group into the current run, so the answer is the stack at once and the next
run (which applies a person's ``same`` before anything else) keeps its lineage id.
"""

from __future__ import annotations

import datetime as dt
import uuid
from itertools import combinations
from typing import TYPE_CHECKING, Any, cast, get_args

from src.db.repos import (
    claims as claims_repo,
    library_stacks as repo,
    meaning_reads,
    photo_locks,
    photos,
)
from src.db.repos.duplicate_verdicts import CLAIM_LEVEL
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.records import save_label_operation
from src.db.session import project_tx
from src.domain import claim_builders, claim_builders_library_advanced as advanced
from src.domain.edited_copies import EDITED_COPY
from src.domain.library_filter import LibraryFilterSpec
from src.domain.list_totals import TOTAL_CAP, Total
from src.domain.near_dup import DEFAULT_MAX_GROUP_SIZE
from src.domain.stack_pick import PICKED_LABEL, fixed_top, rank
from src.domain.stack_words import ORIGINAL_LABEL, reason_label
from src.domain.wire_ids import WireIdError, parse_dashed
from src.schemas.curation.library_curate import (
    Stack,
    StackKeepTopRequest,
    StackMakeRequest,
    StackMember,
    StackReason,
    Stacks,
    StacksQuery,
    StackSummary,
    StackTopRequest,
)
from src.schemas.curation.library_organise import LibraryOpResponse, LibrarySelection
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.jobs.service import rejection as job_rejection
from src.services.library import (
    annotations as photo_acts,
    culling_profile,
    expressions_access,
    query,
    timeline,
)
from src.services.library.stack_ranking import member_of
from src.services.library.tiles import keyed_tiles_for
from src.services.near_duplicates import pending
from src.services.near_duplicates.status import write_verdict
from src.services.record.human import (
    LIBRARY_WRITER,
    GallerySubjects,
    RevisionConflictError,
    open_operation,
    run_gallery_one,
)
from src.services.rejections import rejection
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope
    from src.db.repos.duplicate_verdicts import VerdictRow
    from src.domain.claims import ClaimDraft
    from src.services.record.human import GalleryBuilder, GalleryBuilderFor, GallerySeen

SORT_ID = 'library_stacks'
MAX_UNSTACK_MEMBERS = 30
"""A stack is broken by one ``different`` verdict per pair of its members: more than this many members
would write too many claims for one request."""
UNDO_PAGE = 1_000
"""Claims of an edit withdrawn per read: a break writes at most 435 (30 photos), so one page."""
_NONE = LibraryFilterSpec()


def _not_found(group_id: str) -> Exception:
    return rejection(404, 'not_found', f'no stack {group_id} in this library')


def _lineage(group_id: str) -> uuid.UUID:
    parsed = parse_dashed(group_id)
    if parsed is None:
        raise _not_found(group_id)
    return parsed


def _after(cursor: str | None) -> tuple[int, uuid.UUID] | None:
    if cursor is None:
        return None
    values = decode_cursor(cursor, sort_id=SORT_ID)
    try:
        size, lineage = int(values[0]), parse_dashed(values[1])
    except (IndexError, TypeError, ValueError) as exc:
        msg = 'cursor is not one the stacks list served'
        raise CursorError(msg) from exc
    if lineage is None:
        msg = 'cursor is not one the stacks list served'
        raise CursorError(msg)
    return size, lineage


def _reason(value: str) -> StackReason:
    """The stored reason as the wire's closed type (the column's check keeps it to these three)."""
    if value not in get_args(StackReason):
        raise KeyError(value)
    return cast('StackReason', value)


def _wire(lineage: uuid.UUID) -> str:
    return str(lineage)


async def list_stacks(session: AsyncSession, project: uuid.UUID, q: StacksQuery) -> Stacks:
    """The stacks that hold two photos the filter and the view keep, largest first, each with the
    photo that stands for it and how many of its photos are shown.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
        FilterNotMovedError, ValueError: a malformed filter value (400).
    """
    f = timeline.filter_of(q)
    after = _after(q.cursor)
    async with project_tx(session, project):
        scope = await timeline.scope_for(session, project, f)
        built = query.build(scope, query.ListSpec(f))
        run = scope.stack_run_id
        if run is None:
            return Stacks(stacks=[], next_cursor=None, total=0)
        carried = query.carried_total(q.cursor, SORT_ID)
        total = carried or Total.of_count(
            await repo.count_stacks(session, run, built.where, built.params, TOTAL_CAP + 1),
            TOTAL_CAP,
        )
        rows = await repo.stack_page(session, run, built.where, built.params, after, q.limit + 1)
        page = rows[: q.limit]
        tops = await repo.shown_tops(session, [r.group_id for r in page], built.where, built.params)
        tiles = dict(await keyed_tiles_for(session, scope, [t.photo_key for t in tops.values()]))
    summaries = [
        StackSummary(
            group_id=_wire(r.lineage_id),
            size=tops[r.group_id].size,
            top=tiles[tops[r.group_id].photo_key],
            top_source='human' if tops[r.group_id].picked else 'auto',
            reason=_reason(r.reason),
            reason_label=reason_label(r.reason),
        )
        for r in page
        if r.group_id in tops and tops[r.group_id].photo_key in tiles
    ]
    last = page[-1] if len(rows) > q.limit else None
    cursor = (
        None
        if last is None
        else encode_cursor(
            SORT_ID, [last.member_count, str(last.lineage_id)], carry=total.as_wire()
        )
    )
    return Stacks(stacks=summaries, next_cursor=cursor, **total.as_wire())


async def _stack(
    session: AsyncSession, project: uuid.UUID, scope: LibraryScope, lineage: uuid.UUID
) -> tuple[Stack, list[int]]:
    """One stack as the view shows it, its members best first (the person's pick first), and the keys
    of every member of the group (the ones the view leaves out included)."""
    view = query.build(scope, query.ListSpec(_NONE))
    run = scope.stack_run_id
    group = None if run is None else await repo.group_of_lineage(session, run, lineage)
    if group is None:
        raise _not_found(_wire(lineage))
    members = await repo.group_members(session, group.group_id)
    traits = await expressions_access.served(session, project)
    facts = await repo.member_facts(session, members, view.where, view.params, traits=traits)
    if not facts:
        raise _not_found(_wire(lineage))
    keys = sorted(facts)
    utility = await meaning_reads.utility_photo_keys(session, project, keys)
    profile = await culling_profile.load(session, project)
    ranked = rank([member_of(facts[k], utility) for k in keys], profile.body.weights.model_dump())
    picked = [k for k in keys if facts[k].pick_group == lineage]
    fixed = fixed_top(group.reason, group.auto_top_key, facts)
    top = picked[0] if picked else (fixed or ranked[0].photo_key)
    order = [top, *(r.photo_key for r in ranked if r.photo_key != top)]
    by_key = {r.photo_key: r for r in ranked}
    tiles = dict(await keyed_tiles_for(session, scope, order))
    out = []
    for place, key in enumerate(order, start=1):
        r = by_key[key]
        reasons = r.reasons
        if picked and key == top:
            reasons = [PICKED_LABEL, *reasons]
        elif group.reason == EDITED_COPY and key == fixed:
            reasons = [ORIGINAL_LABEL, *reasons]
        out.append(
            StackMember(
                **tiles[key].model_dump(),
                rank=place,
                score=r.score,
                contributions=r.contributions,
                reasons=reasons,
            )
        )
    stack = Stack(
        group_id=_wire(lineage),
        members=out,
        top_image_id=tiles[top].image_id,
        top_source='human' if picked else 'auto',
        reason=_reason(group.reason),
        reason_label=reason_label(group.reason),
        revision=await repo.members_revision(session, members),
    )
    return stack, members


async def get_stack(session: AsyncSession, project: uuid.UUID, group_id: str) -> Stack:
    """``GET {L}/stacks/{group_id}``; 404 for a stack that is not in the current run or has no photo
    in view."""
    lineage = _lineage(group_id)
    async with project_tx(session, project):
        scope = await timeline.scope_for(session, project, _NONE)
        query.build(scope, query.ListSpec(_NONE))
        return (await _stack(session, project, scope, lineage))[0]


def _pick_builder(
    members: Sequence[int], lineage: uuid.UUID, photo_key: int, expected: int
) -> GalleryBuilderFor:
    """The claims of a pick: the photo is the stack's top, and each photo picked before it is not any
    more (a clearing claim, so the claims of the operation are all the undo has to withdraw: the
    earlier pick then stands again, with no claim written for it)."""

    async def build_for(session: AsyncSession, op_id: str) -> GalleryBuilder:
        # the photos are locked before the earlier picks are read, so two picks of one stack queue up
        await photo_locks.lock_photos(session, members)
        earlier = await repo.picked_photos(session, members, lineage)

        def build(seen: GallerySeen) -> list[ClaimDraft]:
            actual = sum(seen.photos.values())
            if actual != expected:
                raise RevisionConflictError('stack', members[0], expected, actual)
            return [
                *(
                    advanced.stack_pick_cleared(key, op_id=op_id)
                    for key in earlier
                    if key != photo_key
                ),
                advanced.stack_pick_set(photo_key, group_id=lineage, op_id=op_id),
            ]

        return build

    return build_for


async def set_top(
    session: AsyncSession, project: uuid.UUID, group_id: str, body: StackTopRequest
) -> Stack:
    """``POST {L}/stacks/{group_id}/top``: the person's pick, one live per stack (the earlier picks are
    withdrawn in the same operation). 409 ``revision_conflict`` when the stack changed since it was read,
    422 for a photo that is not in the stack."""
    lineage = _lineage(group_id)
    async with project_tx(session, project):
        scope = await timeline.scope_for(session, project, _NONE)
        query.build(scope, query.ListSpec(_NONE))
        stack, members = await _stack(session, project, scope, lineage)
        try:
            chosen = (await photos.photo_keys_by_image_id(session, project, [body.image_id])).get(
                body.image_id
            )
        except WireIdError:
            chosen = None
    if (
        chosen is None
        or chosen not in members
        or body.image_id not in {m.image_id for m in stack.members}
    ):
        raise rejection(422, 'invalid_request', 'that photo is not in this stack')
    try:
        done = await run_gallery_one(
            project,
            kind='stack_edit',
            params={'step': 'top', 'n_photos': 1},
            subjects=GallerySubjects(photo_keys=tuple(members)),
            build_for=_pick_builder(members, lineage, chosen, body.expected_revision),
        )
    except RevisionConflictError as exc:
        raise rejection(
            409,
            'revision_conflict',
            f'the stack is at revision {exc.actual}',
            current_revision=exc.actual,
        ) from exc
    if done.status == 'missing':
        raise _not_found(group_id)
    return await get_stack(session, project, group_id)


def photos_to_trash(members: Sequence[str], *, top: str, keep: str | None) -> list[str]:
    """Every member but the one kept: ``keep`` when a person chose one, else the stack's ``top``.
    422 ``invalid_request`` for a chosen photo that is not in the stack."""
    kept = top if keep is None else keep
    if kept not in members:
        raise rejection(422, 'invalid_request', 'that photo is not in this stack')
    return [m for m in members if m != kept]


async def keep_top(
    session: AsyncSession, project: uuid.UUID, group_id: str, body: StackKeepTopRequest
) -> LibraryOpResponse:
    """``POST {L}/stacks/{group_id}/keep_top``: the other photos of the stack go to the trash in one
    operation the library's undo takes back; no source file is touched. The photo kept is the
    stack's top, or ``body.image_id`` when a person chose another. ``dry_run`` counts them."""
    stack = await get_stack(session, project, group_id)
    others = photos_to_trash(
        [m.image_id for m in stack.members], top=stack.top_image_id, keep=body.image_id
    )
    if not others:
        return LibraryOpResponse(
            dry_run=body.dry_run, n_photos=0, changes={}, op_id=None, job_id=None
        )
    return await photo_acts.run_photo_act(
        project,
        photo_acts.trash_act(),
        LibrarySelection(image_ids=others),
        dry=body.dry_run,
    )


async def make_stack(session: AsyncSession, project: uuid.UUID, body: StackMakeRequest) -> Stack:
    """``POST {L}/stacks``: the named photos are one stack. The ``same`` verdicts are written as the
    Duplicates page writes them; the group goes into the current run at once (with the members of any
    group those photos were already in, which the next run would join anyway) under a new lineage id,
    and the next run keeps it. 409 ``no_image_run`` before the first duplicate run, 404 for an unknown
    photo, 422 for fewer than two photos or a stack over the group size limit."""
    async with project_tx(session, project):
        scope = await timeline.scope_for(session, project, _NONE)
        query.build(scope, query.ListSpec(_NONE))
        run = scope.stack_run_id
        if run is None:
            raise job_rejection(409, 'no_image_run', 'run the duplicate scan before making a stack')
        named = sorted(set(body.image_ids))
        keys = await photos.photo_keys_by_image_id(session, project, named)
        if len(keys) != len(named):
            raise rejection(404, 'not_found', 'a photo of the stack is not in this library')
        if len(named) < 2:
            raise rejection(422, 'invalid_request', 'a stack needs two different photos')
        held = await photo_locks.lock_photos(session, keys.values())
        joined = await repo.groups_holding(session, run, held)
        members = sorted({*held, *(k for ks in joined.values() for k in ks)})
        if len(members) > DEFAULT_MAX_GROUP_SIZE:
            raise rejection(422, 'invalid_request', 'that stack is larger than a group may be')
        op_id = await _open_edit(session, project, 'make', len(members))
        replaced = await repo.groups_snapshot(session, list(joined))
        prior = []
        for other in named[1:]:
            written = await write_verdict(
                session, project, 'image', (named[0], other), 'same', keys, op_id=str(op_id)
            )
            prior += written.replaced
        await repo.delete_groups(session, list(joined))
        lineage = await repo.write_manual_group(session, run, members)
        await pending.enqueue_keys(session, project, 'image', members, 'vector_changed')
        await _close_edit(
            session, project, op_id, 'make', members, run, replaced, prior, lineage=lineage
        )
        return (await _stack(session, project, scope, lineage))[0]


async def unstack(session: AsyncSession, project: uuid.UUID, group_id: str) -> LibraryOpResponse:
    """``DELETE {L}/stacks/{group_id}``: a ``different`` verdict for every pair of its members, and the
    group leaves the current run at once; the next run groups none of them together. 422 for a stack of
    more than :data:`MAX_UNSTACK_MEMBERS` photos."""
    lineage = _lineage(group_id)
    async with project_tx(session, project):
        scope = await timeline.scope_for(session, project, _NONE)
        query.build(scope, query.ListSpec(_NONE))
        run = scope.stack_run_id
        group = None if run is None else await repo.group_of_lineage(session, run, lineage)
        if run is None or group is None:
            raise _not_found(group_id)
        members = await repo.group_members(session, group.group_id)
        if len(members) > MAX_UNSTACK_MEMBERS:
            raise rejection(
                422,
                'stack_too_large',
                f'a stack of more than {MAX_UNSTACK_MEMBERS} photos is too large to break at once',
            )
        held = await photo_locks.lock_photos(session, members)
        ids = await pin_image_ids(session, held)
        by_id = {ids[k]: k for k in held}
        op_id = await _open_edit(session, project, 'unstack', len(held))
        replaced = await repo.groups_snapshot(session, [group.group_id])
        prior = []
        for a, b in combinations(sorted(ids.values()), 2):
            written = await write_verdict(
                session, project, 'image', (a, b), 'different', by_id, op_id=str(op_id)
            )
            prior += written.replaced
        await repo.delete_groups(session, [group.group_id])
        await _close_edit(session, project, op_id, 'unstack', list(held), run, replaced, prior)
    return LibraryOpResponse(
        dry_run=False,
        n_photos=len(held),
        changes={'unstacked': len(held)},
        op_id=str(op_id),
        job_id=None,
    )


async def _open_edit(
    session: AsyncSession, project: uuid.UUID, step: str, n_photos: int
) -> uuid.UUID:
    """The operation a make or a break of a stack is, opened before its first claim."""
    return await open_operation(
        session,
        project,
        kind='stack_edit',
        created_by=LIBRARY_WRITER,
        params={'step': step, 'n_photos': n_photos},
    )


async def _close_edit(
    session: AsyncSession,
    project: uuid.UUID,
    op_id: uuid.UUID,
    step: str,
    photo_keys: Sequence[int],
    run: uuid.UUID,
    replaced: Sequence[repo.GroupSnapshot],
    prior: Sequence[VerdictRow],
    *,
    lineage: uuid.UUID | None = None,
) -> None:
    """Write what the undo needs onto the operation: the run the edit was made in, the groups it took
    out of that run (and the one it put in, ``lineage``) and the verdicts it replaced."""
    params: dict[str, Any] = {
        'step': step,
        'n_photos': len(photo_keys),
        'photo_keys': sorted(photo_keys),
        'run_id': str(run),
        'replaced': [g.to_json() for g in replaced],
        'prior_verdicts': [
            {
                'level': v.level,
                'first': v.first,
                'second': v.second,
                'decision': v.decision,
                'verdict_id': str(v.verdict_id),
            }
            for v in prior
        ],
        'finished_at': now_iso(),
    }
    if lineage is not None:
        params['lineage'] = str(lineage)
    await save_label_operation(session, project, op_id, status='written', params=params)


async def _put_back(session: AsyncSession, run: uuid.UUID, params: Mapping[str, Any]) -> None:
    """The groups of an edit as the run held them: the group it made is removed and the groups it
    replaced are written again with their lineage ids, those whose photos are in no group now."""
    if params.get('lineage') is not None:
        made = await repo.group_of_lineage(session, run, uuid.UUID(params['lineage']))
        if made is not None:
            await repo.delete_groups(session, [made.group_id])
    wanted = [repo.GroupSnapshot.from_json(g) for g in params['replaced']]
    taken = await repo.groups_holding(session, run, [m for g in wanted for m in g.members])
    busy = {m for members in taken.values() for m in members}
    await repo.put_groups_back(session, run, [g for g in wanted if busy.isdisjoint(g.members)])


async def undo_edit(
    session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID, params: Mapping[str, Any]
) -> int:
    """Undo a make or a break of a stack, in one transaction (a pick is undone by the library's claim
    walk like any act): the operation's verdicts are withdrawn, the verdicts it replaced are written
    again (same ids), and, while the current run is the one the edit was made in, the groups come back
    as they were. A later run has already grouped from the verdicts, so only the claims are undone
    then and the next run groups without them. Returns the claims withdrawn."""
    withdrawn = after = 0
    keys = [int(k) for k in params.get('photo_keys', [])]
    async with project_tx(session, project):
        await photo_locks.lock_photos(session, keys)
        while True:
            live = await claims_repo.live_claims_of_operation(
                session, str(op_id), after_claim_id=after, limit=UNDO_PAGE
            )
            if not live:
                break
            await claims_repo.append_claims(
                session,
                project,
                [claim_builders.withdraw_claim(c.claim_id, op_id=str(op_id)) for c in live],
            )
            withdrawn += len(live)
            after = live[-1].claim_id
        revived = [
            draft
            for v in params.get('prior_verdicts', [])
            for draft in claim_builders.duplicate_verdict(
                v['first'],
                v['second'],
                verdict_id=uuid.UUID(v['verdict_id']),
                level=CLAIM_LEVEL[v['level']],
                decision=v['decision'],
            )
        ]
        if revived:
            await claims_repo.append_claims(session, project, revived)
        scope = await timeline.scope_for(session, project, _NONE)
        if scope.stack_run_id is not None and str(scope.stack_run_id) == params.get('run_id'):
            await _put_back(session, scope.stack_run_id, params)
        if keys:
            await pending.enqueue_keys(session, project, 'image', keys, 'vector_changed')
        await save_label_operation(
            session,
            project,
            op_id,
            status='undone',
            params=dict(params),
            undone_at=dt.datetime.now(dt.UTC),
        )
    return withdrawn
