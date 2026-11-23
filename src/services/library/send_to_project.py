"""Send a library selection to a labelling project: the one place a selection becomes photo keys
and the dry-run counts of what the copy will do.

:func:`resolve_photos_to_send` turns a ``LibrarySelection`` into sorted photo keys (the library
builder of :mod:`src.services.library.query`, never a second walk); chapter 5 adds one call there
that leaves excluded photos out. :func:`count_send` reads, set by set, what the combine copy path
(:mod:`src.services.projects.combine`) will do with those photos: the photos whose bytes the target
does not hold yet, the objects on them and their classes by NAME. The job copies through the
combine's page step with provenance ``combine``, so one copy path serves both; nothing here writes.
"""

from __future__ import annotations

import uuid
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import combine_reads
from src.db.repos.fold_load import load_registry
from src.db.repos.photos import load_photos, photos_by_sha256
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_organise import ObjectCount
from src.schemas.curation.library_people import (
    ExistingProjectTarget,
    SendToProjectRequest,
    SendToProjectResponse,
)
from src.services.library import query
from src.services.library.annotations import selection_scope
from src.services.projects.combine.page_plan import is_box
from src.services.projects.combine.target import require_existing_target, slug_problem
from src.services.projects.registry import get_project_registry
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.schemas.curation.library_organise import LibrarySelection
    from src.schemas.curation.library_people import NewProjectTarget

MAX_SEND_PHOTOS = 50_000
"""Photos one send takes: the keys travel in the job's parameters. A larger selection is sent in
parts (the dialog already sends one request per part)."""
LOOKUP_CHUNK = 2_000
"""Photo keys per lookup statement of the dry run."""


@dataclass(frozen=True)
class PhotosToSend:
    """A resolved selection: sorted library photo keys, and how many photos the rules of chapter 5
    left out (``0`` until they exist)."""

    keys: tuple[int, ...]
    n_left_out_by_rules: int = 0


@dataclass(frozen=True)
class SendCounts:
    """What a send copies: the photo keys the target does not hold, the objects on them and the
    objects' classes by name (an object with no class is counted in ``n_items`` only)."""

    new_keys: tuple[int, ...]
    n_items: int
    classes: dict[str, int]


def _refuse(reason: str, message: str, **fields: int) -> Exception:
    return rejection(422, 'validation_failed', message, reason=reason, **fields)


async def resolve_photos_to_send(project: uuid.UUID, selection: LibrarySelection) -> PhotosToSend:
    """The photo keys of ``selection`` in the library ``project``, ascending.

    Raises:
        RequestRejectedError: 422 ``validation_failed`` (``reason`` ``send_too_large``, ``limit``)
            when the selection names more than :data:`MAX_SEND_PHOTOS` photos.
        FilterNotMovedError: the filter sets a pending field (400).
        ValueError: a malformed filter value or bucket (400).
    """
    async with async_session_factory()() as session, project_tx(session, project):
        scope = await selection_scope(session, project, selection)
        total = await query.count_selection(session, scope, selection, cap=MAX_SEND_PHOTOS)
        if total.capped:
            raise _refuse(
                'send_too_large',
                f'a send takes at most {MAX_SEND_PHOTOS} photos; send the selection in parts',
                limit=MAX_SEND_PHOTOS,
            )
        keys = [
            k
            async for chunk in query.resolve_selection(session, scope, selection)
            for k in chunk.photo_keys
        ]
    return PhotosToSend(tuple(sorted(set(keys))))


async def count_send(
    library: uuid.UUID, target: uuid.UUID | None, keys: Sequence[int], *, include_items: bool
) -> SendCounts:
    """The dry run of a send of library photos ``keys``: ``target`` is the project's id, or ``None``
    for a project the send will create (it holds nothing).

    Raises:
        RequestRejectedError: 422 ``validation_failed`` (``reason`` ``photo_unhashed``) for
            a photo with no content hash: the target holds one photo per content.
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
    return SendCounts(tuple(new), n_items, dict(classes))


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
        status = 422 if problem.code == 'slug_invalid' else 409
        raise rejection(status, problem.code, problem.message, project=slug)  # type: ignore[arg-type]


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
        project, target_id, resolved.keys, include_items=request.include_items
    )
    if not request.dry_run:
        raise NotImplementedError
    return SendToProjectResponse(
        dry_run=True,
        n_photos=len(counts.new_keys),
        n_items=counts.n_items,
        classes=object_counts(counts.classes),
        n_left_out_by_rules=resolved.n_left_out_by_rules,
        job_id=None,
    )
