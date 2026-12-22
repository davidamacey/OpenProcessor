"""Send a library selection to a labelling project: the one place a selection becomes photo keys
and the dry-run counts of what the copy will do.

:func:`resolve_photos_to_send` turns a ``LibrarySelection`` into sorted photo keys (the library
builder of :mod:`src.services.library.query`, never a second walk). Photos named by id resolve
whatever their visibility, so the trashed ones are left out here and counted; a hidden photo named
on purpose is sent. It then leaves out the photos a block- or hide-level exclusion rule covers (the
created clauses, failing closed on photos not yet checked for faces while a person rule exists) and
counts them. A video among the keys is split out: the combine's page step copies photos only, and a
video's kept stills are sent by the still phase of the same job
(:mod:`src.services.library.video.send_stills`). :func:`count_send` reads, set by set, what the copy
will do: the photos whose bytes the target does not hold yet, the objects on them and their classes by
NAME, and the kept stills of the videos with the boxes on them. The job copies through the combine's
page step with provenance ``combine``, so one copy path serves both; nothing here writes.
"""

from __future__ import annotations

import dataclasses
import uuid
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from src.db.repos import combine_reads, library_trash
from src.db.repos.fold_load import load_registry
from src.db.repos.photos import load_photos, photos_by_sha256
from src.db.repos.video_still_reads import StillCount, count_stills, video_keys_among
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_organise import ObjectCount
from src.schemas.curation.library_people import (
    ExistingProjectTarget,
    SendToProjectRequest,
    SendToProjectResponse,
)
from src.services.curation.dataset_import.mapping import ClassMappingEntry
from src.services.jobs.service import start_job
from src.services.library import query
from src.services.library.annotations import selection_scope
from src.services.library.exclusion_filters import created_photo_keys
from src.services.projects import lifecycle
from src.services.projects.combine import runs
from src.services.projects.combine.execute import mapping_document
from src.services.projects.combine.job import run_send_job
from src.services.projects.combine.mapping import resolve_combine_mapping
from src.services.projects.combine.models import CombineRequest, CombineSource, CombineTarget
from src.services.projects.combine.page_plan import is_box
from src.services.projects.combine.selection import SendSelection
from src.services.projects.combine.target import SEND_ORIGIN, require_existing_target, slug_problem
from src.services.projects.registry import get_project_registry
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord
    from src.db.repos.jobs import JobRow
    from src.schemas.curation.config_common import ErrorCode
    from src.schemas.curation.library_organise import LibrarySelection
    from src.schemas.curation.library_people import NewProjectTarget
    from src.services.projects.combine.selection import KeepPhotos
    from src.tasks.runtime.context import JobContext, JobResult

MAX_SEND_PHOTOS = 50_000
"""Photos one send takes: the keys travel in the job's parameters. A larger selection is sent in
parts (the dialog already sends one request per part)."""
LOOKUP_CHUNK = 2_000
"""Photo keys per lookup statement of the dry run."""


@dataclass(frozen=True)
class PhotosToSend:
    """A resolved selection: sorted library photo keys, and how many photos of the selection the
    exclusion rules left out of the send."""

    keys: tuple[int, ...]
    """The photos (never a video)."""
    n_left_out_by_rules: int = 0
    n_left_out_trashed: int = 0
    """Photos in the selection that are in the trash: never sent, whether named or matched."""
    video_keys: tuple[int, ...] = ()
    """The videos of the selection that may leave the library: their kept stills are what is sent."""
    hidden_keys: tuple[int, ...] = ()
    """Photos of ``keys`` that were hidden when the send was asked for (named on purpose: sent)."""


@dataclass(frozen=True)
class SendCounts:
    """What a send copies: the photo keys the target does not hold, the objects on them and the
    objects' classes by name (an object with no class is counted in ``n_items`` only)."""

    new_keys: tuple[int, ...]
    n_items: int
    classes: dict[str, int]
    video_keys: tuple[int, ...] = ()
    """The videos whose kept stills are sent (empty when none of them holds a still with a box)."""
    stills: StillCount = field(default_factory=lambda: StillCount(0, 0, {}))
    """The kept stills with boxes of those videos, the boxes on them and their classes by name."""


def _refuse(
    code: Literal['send_too_large', 'photo_unhashed'], message: str, **fields: int
) -> Exception:
    return rejection(422, code, message, **fields)


async def resolve_photos_to_send(project: uuid.UUID, selection: LibrarySelection) -> PhotosToSend:
    """The photo keys of ``selection`` in the library ``project``, ascending.

    Raises:
        RequestRejectedError: 422 ``send_too_large`` (with ``limit``) when the selection names more than :data:`MAX_SEND_PHOTOS` photos.
        FilterNotMovedError: the filter sets a pending field (400).
        ValueError: a malformed filter value or bucket (400).
    """
    async with async_session_factory()() as session, project_tx(session, project):
        scope = await selection_scope(session, project, selection)
        # the selection as named, then the created clauses: a hide rule's photos are counted as
        # left out too, not dropped unseen by the view clauses of the list builder
        named_scope = dataclasses.replace(scope, exclusion_rules=())
        total = await query.count_selection(session, named_scope, selection, cap=MAX_SEND_PHOTOS)
        if total.capped:
            raise _refuse(
                'send_too_large',
                f'a send takes at most {MAX_SEND_PHOTOS} photos; send the selection in parts',
                limit=MAX_SEND_PHOTOS,
            )
        named = sorted(
            {
                k
                async for chunk in query.resolve_selection(session, named_scope, selection)
                for k in chunk.photo_keys
            }
        )
        trashed = await _trashed(session, project, named)
        # a trashed photo is counted as trashed, not again as left out by a rule
        sendable = [k for k in named if k not in trashed]
        eligible = await created_photo_keys(session, scope, sendable)
        videos = set(await video_keys_among(session, eligible))
        hidden = await _hidden(session, project, eligible)
    return PhotosToSend(
        tuple(k for k in eligible if k not in videos),
        n_left_out_by_rules=len(sendable) - len(eligible),
        n_left_out_trashed=len(trashed),
        video_keys=tuple(sorted(videos)),
        hidden_keys=tuple(sorted(hidden)),
    )


async def _trashed(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> set[int]:
    """The ``keys`` that are in the trash. A photo named by id is resolved whatever its visibility
    (the trash view restores named trashed photos), so a send asks here: a trashed photo is left
    out, a hidden one named on purpose is sent."""
    found: set[int] = set()
    for start in range(0, len(keys), LOOKUP_CHUNK):
        found.update(
            await library_trash.trashed_at_of(session, project, keys[start : start + LOOKUP_CHUNK])
        )
    return found


async def _hidden(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> set[int]:
    found: set[int] = set()
    for start in range(0, len(keys), LOOKUP_CHUNK):
        found |= await library_trash.hidden_of(session, project, keys[start : start + LOOKUP_CHUNK])
    return found


async def still_sendable(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    *,
    named_hidden: Collection[int] = (),
) -> list[int]:
    """The keys of a send's page the library's created clauses keep as the rules are now, that are
    not in the trash and were not hidden since the send was asked for (``named_hidden``: hidden then,
    and sent). The caller holds ``project_tx``. A rule enabled, or a photo trashed or hidden, between
    the request and the copy is applied when the page is copied (INTERFACE section 7, audit L6)."""
    scope = await query.library_scope(session, project)
    kept = await created_photo_keys(session, scope, keys)
    gone = await _trashed(session, project, kept)
    gone |= (await _hidden(session, project, kept)).difference(named_hidden)
    return [k for k in kept if k not in gone]


def keep_of(send: Mapping[str, Any]) -> KeepPhotos:
    """The rules a send's job parameters (``params['send']``) are read under: :func:`still_sendable`,
    with the photos that were hidden when it was asked for."""
    named = SendSelection.from_params(send).hidden_keys
    return partial(still_sendable, named_hidden=frozenset(named)) if named else still_sendable


async def run_library_send(ctx: JobContext) -> dict[str, Any] | JobResult | None:
    """The ``library_send`` job: the combine's send job, each page read again through
    :func:`still_sendable`."""
    return await run_send_job(ctx, keep=keep_of(ctx.params['send']))


async def count_send(
    library: uuid.UUID,
    target: uuid.UUID | None,
    keys: Sequence[int],
    *,
    include_items: bool,
    video_keys: Sequence[int] = (),
) -> SendCounts:
    """The dry run of a send of library photos ``keys`` and the kept stills of the library videos
    ``video_keys``: ``target`` is the project's id, or ``None`` for a project the send will create (it
    holds nothing).

    Raises:
        RequestRejectedError: 422 ``photo_unhashed`` for a photo with no content hash: the target holds one photo per content.
    """
    new: list[int] = []
    for start in range(0, len(keys), LOOKUP_CHUNK):
        new.extend(await _not_held(library, target, keys[start : start + LOOKUP_CHUNK]))
    classes: Counter[str] = Counter()
    n_items = 0
    if include_items and new:
        async with async_session_factory()() as session, project_tx(session, library):
            names = {c.class_id: c.name for c in (await load_registry(session, library)).classes}
            for start in range(0, len(new), LOOKUP_CHUNK):
                _items, states = await combine_reads.source_items(
                    session, library, new[start : start + LOOKUP_CHUNK]
                )
                for state in states:
                    if not is_box(state.bbox):
                        continue
                    n_items += 1
                    if state.class_id is not None and state.class_id in names:
                        classes[names[state.class_id]] += 1
    stills = StillCount(0, 0, {})
    if video_keys:
        async with async_session_factory()() as session, project_tx(session, library):
            stills = await count_stills(session, video_keys)
        if not include_items:
            stills = StillCount(
                stills.stills, 0, {}
            )  # bare photos: no box becomes an item, no class is made
    return SendCounts(
        tuple(new),
        n_items,
        dict(classes),
        tuple(video_keys) if stills.stills else (),
        stills,
    )


async def _not_held(library: uuid.UUID, target: uuid.UUID | None, keys: Sequence[int]) -> list[int]:
    """The ``keys`` whose bytes the target does not hold (one lookup on ``uq_photos_sha256``)."""
    async with async_session_factory()() as session, project_tx(session, library):
        rows = await load_photos(session, library, keys)
    unhashed = next((r for r in rows if r.content_sha256 is None), None)
    if unhashed is not None:
        raise _refuse('photo_unhashed', f'photo {unhashed.image_id} has no content hash')
    if target is None:
        return [r.photo_key for r in rows]
    shas = {r.photo_key: bytes(r.content_sha256) for r in rows if r.content_sha256 is not None}
    async with async_session_factory()() as session, project_tx(session, target):
        held = await photos_by_sha256(session, target, shas.values())
    return [key for key, sha in shas.items() if sha not in held]


def object_counts(classes: dict[str, int]) -> list[ObjectCount]:
    """The class counts as the wire serves them: most objects first, then by name."""
    return [
        ObjectCount(class_name=n, count=c)
        for n, c in sorted(classes.items(), key=lambda t: (-t[1], t[0]))
    ]


async def _new_slug_is_free(target: NewProjectTarget) -> None:
    registry = get_project_registry()
    await registry.ensure_fresh()
    slug = target.new.slug
    problem = slug_problem(
        slug, taken=registry.get(slug) is not None, retired=slug in registry.retired_slugs()
    )
    if problem is not None:
        if problem.code == 'slug_invalid':
            raise rejection(422, 'slug_invalid', problem.message, project=slug)
        code: ErrorCode = 'slug_retired' if problem.code == 'slug_retired' else 'slug_taken'
        raise rejection(409, code, problem.message, project=slug)


async def send_to_project(
    project: uuid.UUID, request: SendToProjectRequest
) -> SendToProjectResponse:
    """``POST {L}/send_to_project``: the dry-run counts of copying the selection of library
    ``project`` into the target, or (not a dry run) the job that copies it.

    The target is checked first: an existing one must be an active workspace project (a library, a
    project still building or being deleted is refused), a new one needs a free slug.

    Raises:
        RequestRejectedError: the refusals of :func:`require_existing_target`, a taken or invalid
            slug, a selection over :data:`MAX_SEND_PHOTOS`, an unhashed photo.
        FilterNotMovedError: the filter sets a pending field (400).
        ValueError: a malformed filter value or bucket (400).
    """
    if isinstance(request.target, ExistingProjectTarget):
        record = await require_existing_target(request.target.slug)
        target_id = record.id
    else:
        await _new_slug_is_free(request.target)
        target_id = None
    resolved = await resolve_photos_to_send(project, request.selection)
    counts = await count_send(
        project,
        target_id,
        resolved.keys,
        include_items=request.include_items,
        video_keys=resolved.video_keys,
    )
    job_id = None
    if not request.dry_run and (counts.new_keys or counts.stills.stills):
        job_id = await _start_send(project, request, resolved, counts)
    shown = Counter(counts.classes)
    shown.update(counts.stills.classes)
    return SendToProjectResponse(
        dry_run=request.dry_run,
        n_photos=len(counts.new_keys),
        n_items=counts.n_items,
        n_video_stills=counts.stills.stills,
        n_still_boxes=counts.stills.boxes,
        classes=object_counts(dict(shown)),
        n_left_out_by_rules=resolved.n_left_out_by_rules,
        n_left_out_trashed=resolved.n_left_out_trashed,
        job_id=job_id,
    )


def _library_record(project: uuid.UUID) -> ProjectRecord:
    for record in get_project_registry().snapshot().values():
        if record.id == project:
            return record
    raise rejection(404, 'project_not_found', 'the library is not registered')


def _send_request(
    library: ProjectRecord, slug: str, display_name: str, names: list[str]
) -> CombineRequest:
    """The combine request of a send: one source (the library), every class crossing by its own
    name, no test holdout carried (a library has none)."""
    rows = [ClassMappingEntry(dataset_class=n, action='create', new_class_name=n) for n in names]
    return CombineRequest(
        target=CombineTarget(slug=slug, display_name=display_name),
        sources=[CombineSource(project=library.slug)],
        class_mapping={library.slug: rows},
        holdout='none',
    )


@dataclass(frozen=True)
class SendPlan:
    """A send ready to queue: the job parameters (the photo keys, the mapping document), the document
    for the combine run's row, and the target."""

    library: ProjectRecord
    target: ProjectRecord
    params: dict[str, Any]
    document: dict[str, Any]
    claimed: bool
    """The target was claimed by this send (a ``building`` row its job makes active)."""


async def plan_send(
    project: uuid.UUID,
    request: SendToProjectRequest,
    resolved: PhotosToSend,
    counts: SendCounts,
) -> SendPlan:
    """Claim a new target (a ``building`` row whose first job makes it active) or take the existing
    one, and build the job parameters: the photo keys travel in them, so a resumed job copies what
    the dry run counted, and every class crosses by its own name."""
    library = _library_record(project)
    claimed = False
    if isinstance(request.target, ExistingProjectTarget):
        target = await require_existing_target(request.target.slug)
    else:
        new = request.target.new
        target = await lifecycle.claim_project(
            slug=new.slug,
            display_name=new.display_name,
            origin={'kind': SEND_ORIGIN, 'sources': [library.slug]},
        )
        claimed = True
    names = sorted(counts.classes)
    combine = _send_request(library, target.slug, target.display_name, names)
    mapping = resolve_combine_mapping(
        combine, {library.slug: counts.classes}, {library.slug: set(names)}
    )
    if mapping.errors:
        raise rejection(422, 'validation_failed', 'the classes cannot cross by name')
    selection = SendSelection(
        photo_keys=counts.new_keys,
        video_keys=counts.video_keys,
        include_items=request.include_items,
        existing_target=not claimed,
        n_left_out_by_rules=resolved.n_left_out_by_rules,
        hidden_keys=resolved.hidden_keys,
    )
    document = mapping_document(mapping, len(counts.new_keys))
    params = {
        **combine.model_dump(mode='json'),
        'send': selection.to_params(),
        'target_slug': target.slug,
        'document': document,
    }
    return SendPlan(library, target, params, document, claimed)


async def retry_rows(
    session: AsyncSession, project: uuid.UUID, failed: JobRow
) -> Callable[[AsyncSession, JobRow], Awaitable[None]]:
    """The run row the new job of a retried send needs, as ``start_job``'s ``with_rows``: the sweep
    finds a live build by it and the provenance of the copied photos references it.

    Raises:
        RequestRejectedError: 409 ``invalid_transition`` when the failed job has no run or its target
            takes no photos any more.
    """
    run = await runs.find(session, failed.id)
    target = await get_project_registry().lookup(str(failed.params['target_slug']))
    if (
        run is None
        or target is None
        or target.id != run.target_project_id
        or target.status not in ('building', 'active')
    ):
        raise rejection(
            409,
            'invalid_transition',
            'The project this send went into takes no photos any more. Send the photos again.',
        )
    library = _library_record(project)

    async def with_rows(session: Any, job: Any) -> None:
        await runs.insert_rows(
            session,
            job,
            target=target,
            sources=[library],
            holdout='none',
            document=run.document,
        )

    return with_rows


async def _start_send(
    project: uuid.UUID,
    request: SendToProjectRequest,
    resolved: PhotosToSend,
    counts: SendCounts,
) -> str:
    """Queue the ``library_send`` job in the library's scope, with its combine run beside it: the
    provenance rows of the copied photos point at that run (``combine_job_id``)."""
    plan = await plan_send(project, request, resolved, counts)

    async def with_rows(session: Any, job: Any) -> None:
        await runs.insert_rows(
            session,
            job,
            target=plan.target,
            sources=[plan.library],
            holdout='none',
            document=plan.document,
        )

    try:
        async with async_session_factory()() as session:
            started = await start_job(
                session,
                'library_send',
                project,
                params=plan.params,
                requested_by='api',
                with_rows=with_rows,
            )
    except BaseException:
        if plan.claimed:
            await lifecycle.finish_building(plan.target, ok=False)
        raise
    return str(started.job.id)
