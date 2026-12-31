"""Assisted culling: the library's profile, the suggestions of picks and rejects, and applying them.

A suggestion is computed, never stored, from what the library already holds: the stored matches of a
utility meaning, the whole-photo sharpness and exposure of ``photo_signals`` and the stacks of the current
duplicate run (``src/domain/culling.py`` is the one place that decides). Photos a person has marked are
never suggested and never overwritten, and a photo the view leaves out is in no suggestion. The list is
served in three passes (screenshots and documents, blurry photos, stacks), each paged by its own index;
a photo is listed in the first pass that finds it. The blurry pass adds, to each photo whose focus map
says, the words of why it is blurry (``blur_causes``); they explain the reason and never add one. Applying is the annotation act of the gallery, on the
photos the person names, in one operation the library's undo takes back.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_culling as repo, library_stacks as stacks_repo, meaning_reads
from src.db.repos.photo_reads import pin_image_ids
from src.db.session import async_session_factory, project_tx
from src.domain.culling import Facts, Thresholds, Verdict, judge
from src.domain.library_filter import LibraryFilterSpec
from src.domain.list_totals import Total
from src.schemas.curation.culling_profile import CullingProfileBody
from src.schemas.curation.library_curate import (
    CullingApplyRequest,
    CullingCounts,
    CullingProfile,
    CullingProfilePut,
    CullingReason,
    CullingSuggestion,
    CullingSuggestions,
    CullingSuggestionsQuery,
)
from src.schemas.curation.library_organise import LibraryOpResponse, LibrarySelection
from src.services.config_store import research_kinds
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.jobs.service import Outbox, start_job
from src.services.library import (
    annotations as photo_acts,
    blur_causes,
    culling_profile,
    expressions_access,
    query,
    timeline,
)
from src.services.library.tiles import keyed_tiles_for
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope
    from src.domain.culling import Role

SORT_ID = 'library_culling'
RANK_JOB = 'library_stack_rank'
MAX_FETCHES = 6
"""Reads of one page of suggestions: a pass that finds little (most of what it reads was listed by an
earlier pass or is marked) ends the page short, with a cursor."""
MAX_APPLY = photo_acts.INLINE_MAX_PHOTOS
"""Photos one apply writes: the act is one operation written in the request."""


def _stored_error(exc: culling_profile.StoredProfileError) -> Exception:
    return rejection(
        409, 'validation_failed', f'{exc}; save the profile again to repair it', reasons=[str(exc)]
    )


def _wire(profile: culling_profile.Profile) -> CullingProfile:
    body = profile.body
    return CullingProfile(
        thresholds=body.thresholds.model_dump(),
        weights=body.weights.model_dump(),
        revision=profile.revision,
        json_schema=CullingProfileBody.model_json_schema(),
    )


async def get_profile(session: AsyncSession, project: uuid.UUID) -> CullingProfile:
    """``GET {L}/culling/profile``: the saved profile, else the defaults at revision 0."""
    async with project_tx(session, project):
        try:
            return _wire(await culling_profile.load(session, project))
        except culling_profile.StoredProfileError as exc:
            raise _stored_error(exc) from exc


async def put_profile(
    session: AsyncSession, project: uuid.UUID, body: CullingProfilePut
) -> CullingProfile:
    """``PUT {L}/culling/profile``: save a new revision (``expected_revision`` 0 creates it; 409 on a
    stale one, 422 for a key or a value the model refuses). The stored automatic top of every stack
    is ranked again under the new weights by the job ``library_stack_rank``; until it finishes the
    stack routes serve the stored tops."""
    try:
        await research_kinds.save_document(
            culling_profile.KIND,
            culling_profile.DOCUMENT,
            {'thresholds': body.thresholds, 'weights': body.weights},
            expected_revision=body.expected_revision or None,
        )
    except research_kinds.RevisionConflictError as exc:
        raise rejection(
            409,
            'revision_conflict',
            f'the culling profile is at revision {exc.current_revision}',
            current_revision=exc.current_revision,
        ) from exc
    except research_kinds.InvalidConfigBodyError as exc:
        reasons = [f'{".".join(str(p) for p in e["loc"])}: {e["msg"]}' for e in exc.errors]
        raise rejection(422, 'validation_failed', str(exc), reasons=reasons) from exc
    # the profile is saved: a broker that is away must leave the pass queued, not fail it
    outbox = Outbox()
    async with project_tx(session, project):
        try:
            await start_job(
                session, RANK_JOB, project, params={}, requested_by='api', outbox=outbox
            )
        except RequestRejectedError as exc:
            busy = isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'
            if not busy:  # a pass that is running goes round again when it sees the new revision
                raise
    await outbox.send(session, project)
    return await get_profile(session, project)


@dataclass(frozen=True)
class _Pass:
    """What one page of suggestions reads under."""

    session: AsyncSession
    project: uuid.UUID
    scope: LibraryScope
    where: list[str]
    params: Mapping[str, Any]
    limits: Thresholds
    faces_shown: bool = False
    """Faces are on and not covered in the app: the cause of a blur may read them."""


async def _roles(p: _Pass, keys: list[int]) -> dict[int, Role]:
    run = p.scope.stack_run_id
    if run is None:
        return {}
    group_of = await repo.groups_of_members(p.session, run, keys)
    tops = await stacks_repo.shown_tops(
        p.session, sorted(set(group_of.values())), p.where, p.params
    )
    roles: dict[int, Role] = {}
    for key, group in group_of.items():
        top = tops.get(group)
        if top is not None and top.size >= 2:
            roles[key] = 'top' if top.photo_key == key else 'copy'
    return roles


async def _verdicts(p: _Pass, keys: list[int]) -> dict[int, Verdict]:
    """The suggestion for each photo, from three batch reads (never one per photo)."""
    utility = await meaning_reads.utility_photo_keys(p.session, p.project, keys)
    signals = await repo.signals_of(p.session, keys)
    roles = await _roles(p, keys)
    out = {}
    for key in keys:
        seen = signals.get(key)
        facts = Facts(
            utility=key in utility,
            sharpness=None if seen is None else seen.sharpness,
            exposure=None if seen is None else seen.exposure,
            role=roles.get(key),
        )
        out[key] = judge(facts, p.limits)
    return out


type Found = list[tuple[int, Verdict]]
type Position = tuple[Any, ...]


async def _utility_pass(p: _Pass, pos: Position | None, want: int) -> tuple[Found, Position | None]:
    page = await meaning_reads.utility_photo_page(
        p.session, p.project, None if pos is None else int(pos[0]), want
    )
    free = await repo.free_in_view(p.session, page.photo_keys, p.where, p.params)
    keys = [k for k in page.photo_keys if k in free]
    verdicts = await _verdicts(p, keys)
    found = [(k, verdicts[k]) for k in keys if verdicts[k].suggest == 'reject']
    return found, None if page.next_cursor is None else (page.next_cursor,)


async def _blur_pass(p: _Pass, pos: Position | None, want: int) -> tuple[Found, Position | None]:
    if p.limits.blur_max <= 0:
        return [], None
    after = None if pos is None else (float(pos[0]), int(pos[1]))
    rows = await repo.blurry_page(
        p.session, p.project, p.limits.blur_max, after, p.where, p.params, want + 1
    )
    page = rows[:want]
    keys = [r.photo_key for r in page]
    verdicts = await _verdicts(p, keys)
    found = [(k, verdicts[k]) for k in keys if not verdicts[k].utility]
    causes = await blur_causes.causes_of(
        p.session, p.project, [k for k, _v in found], p.limits.blur_max, faces_shown=p.faces_shown
    )
    found = [(k, v.with_blur_cause(causes[k].sentence) if k in causes else v) for k, v in found]
    more = (page[-1].sharpness, page[-1].photo_key) if len(rows) > want else None
    return found, more


async def _stack_pass(p: _Pass, pos: Position | None, want: int) -> tuple[Found, Position | None]:
    run = p.scope.stack_run_id
    if run is None:
        return [], None
    after = None if pos is None else (int(pos[0]), uuid.UUID(str(pos[1])))
    rows = await stacks_repo.stack_page(p.session, run, p.where, p.params, after, want + 1)
    page = rows[:want]
    members = await repo.members_of_groups(p.session, [r.group_id for r in page], p.where, p.params)
    keys = [k for _g, k, free in members if free]
    verdicts = await _verdicts(p, keys)
    found = [
        (k, verdicts[k]) for k in keys if verdicts[k].suggest != 'none' and not verdicts[k].earlier
    ]
    more = (page[-1].member_count, str(page[-1].lineage_id)) if len(rows) > want and page else None
    return found, more


_PASSES = (_utility_pass, _blur_pass, _stack_pass)


def _after(cursor: str | None) -> tuple[int, Position | None]:
    if cursor is None:
        return 0, None
    values = decode_cursor(cursor, sort_id=SORT_ID)
    try:
        stage = int(values[0])
        if not 0 <= stage < len(_PASSES):
            raise ValueError(stage)
        return stage, tuple(values[1:])
    except (IndexError, TypeError, ValueError) as exc:
        msg = 'cursor is not one the culling list served'
        raise CursorError(msg) from exc


def _limits(profile: culling_profile.Profile) -> Thresholds:
    t = profile.body.thresholds
    return Thresholds(t.blur_max, t.exposure_max, t.duplicate_of_top)


async def _profile(session: AsyncSession, project: uuid.UUID) -> culling_profile.Profile:
    try:
        return await culling_profile.load(session, project)
    except culling_profile.StoredProfileError as exc:
        raise _stored_error(exc) from exc


def page_counts(photos: Sequence[CullingSuggestion], *, more: bool) -> CullingCounts:
    """The picks and rejects on this page. When more pages follow, a count above zero is the least
    there are (its ``*_capped`` flag), so a page that happens to hold ``limit`` rejects is not shown
    as the total; a count of zero carries no cap marker, so a screen never reads "0+"."""
    pick = sum(s.suggest == 'pick' for s in photos)
    reject = sum(s.suggest == 'reject' for s in photos)
    return CullingCounts(
        pick=pick,
        reject=reject,
        none=0,
        pick_capped=more and pick > 0,
        reject_capped=more and reject > 0,
    )


async def suggestions(
    session: AsyncSession, project: uuid.UUID, q: CullingSuggestionsQuery
) -> CullingSuggestions:
    """``GET {L}/culling/suggestions``: the photos of the filter a person has not marked that culling
    suggests as a pick or a reject, each with its reasons and the values measured. ``counts`` are
    those of this page; the list is not counted (``total_unknown``).

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
        FilterNotMovedError, ValueError: a malformed filter value (400).
    """
    f = timeline.filter_of(q)
    stage, pos = _after(q.cursor)
    async with project_tx(session, project):
        scope = await timeline.scope_for(session, project, f)
        built = query.build(scope, query.ListSpec(f))
        p = _Pass(
            session,
            project,
            scope,
            list(built.where),
            built.params,
            _limits(await _profile(session, project)),
            await expressions_access.served(session, project),
        )
        found: Found = []
        fetches = 0
        while stage < len(_PASSES) and len(found) < q.limit and fetches < MAX_FETCHES:
            got, pos = await _PASSES[stage](p, pos, q.limit - len(found))
            found += got
            fetches += 1
            if pos is None:
                stage += 1
        tiles = dict(await keyed_tiles_for(session, scope, [k for k, _v in found]))
    photos = [
        CullingSuggestion(
            **tiles[k].model_dump(),
            suggest=v.suggest,
            reasons=[
                CullingReason(label=r.label, text=r.sentence, value=r.value, threshold=r.threshold)
                for r in v.reasons
            ],
        )
        for k, v in found
        if k in tiles
    ]
    cursor = None if stage >= len(_PASSES) else encode_cursor(SORT_ID, [stage, *(pos or ())])
    return CullingSuggestions(
        photos=photos,
        counts=page_counts(photos, more=cursor is not None),
        next_cursor=cursor,
        **Total.not_counted().as_wire(),
    )


def cull_act(chosen: Mapping[int, str], reasons: Sequence[str] = ()) -> photo_acts.PhotoAct:
    """The annotation act of the chosen picks and rejects: each photo gets its own value, and a photo
    that carries a pick mark by the time the act runs is left as it is. ``reasons`` are the labels of
    the reasons the person accepted, kept in the operation."""
    values = set(chosen.values())
    plans = {v: photo_acts.annotate_of({'pick': v}).plan for v in values}

    def plan(marks: Any, key: int, op_id: str | None) -> Any:
        value = chosen.get(key)
        if value is None or marks.pick != 'none':
            return {}
        return plans[value](marks, key, op_id)

    return photo_acts.PhotoAct(
        'annotate',
        {'pick': values.pop() if len(values) == 1 else 'mixed'},
        plan,
        reasons=tuple(reasons),
    )


async def apply(project: uuid.UUID, body: CullingApplyRequest) -> LibraryOpResponse:
    """``POST {L}/culling/apply``: the picks and rejects culling suggests, for the photos of the
    selection, as one operation (``accept`` narrows it to picks or rejects); a photo with a mark is
    left alone. ``dry_run`` counts what would change. At most :data:`MAX_APPLY` photos at a time: 422
    otherwise.

    Raises:
        FilterNotMovedError, ValueError: a malformed filter value (400).
    """
    async with async_session_factory()() as session, project_tx(session, project):
        scope = await photo_acts.selection_scope(session, project, body.selection)
        view = query.build(scope, query.ListSpec(LibraryFilterSpec()))
        if (await query.count_selection(session, scope, body.selection, cap=MAX_APPLY)).capped:
            raise rejection(
                422, 'invalid_request', f'apply to at most {MAX_APPLY} photos at a time'
            )
        keys = [
            k
            async for chunk in query.resolve_selection(session, scope, body.selection)
            for k in chunk.photo_keys
        ]
        p = _Pass(
            session,
            project,
            scope,
            list(view.where),
            view.params,
            _limits(await _profile(session, project)),
        )
        free = sorted(await repo.free_in_view(session, keys, p.where, p.params))
        verdicts = await _verdicts(p, free)
        chosen = {
            k: v.suggest
            for k, v in verdicts.items()
            if v.suggest != 'none' and body.accept in (v.suggest, 'both')
        }
        accepted = sorted({r.label for k in chosen for r in verdicts[k].reasons})
        ids = await pin_image_ids(session, sorted(chosen))
    if not chosen:
        return LibraryOpResponse(
            dry_run=body.dry_run, n_photos=0, changes={}, op_id=None, job_id=None
        )
    return await photo_acts.run_photo_act(
        project,
        cull_act(chosen, accepted),
        LibrarySelection(image_ids=[ids[k] for k in sorted(chosen)]),
        dry=body.dry_run,
    )
