"""A source-folder file edited in place: the photo at its key takes the new content and everything the pixels make is
written again (``docs/design/changed_file_same_photo_plan.md`` sections 4 to 6).

Resolving the file (:func:`~src.services.curation.ingest_dedup.resolve_files`) said ``refresh``: the photo at the key
keeps its ``photo_key`` and ``image_id``, so its albums, favourite, people names and shares stay. This module holds
the steps that are a refresh and nothing else:

* the engine stage forgets the photo's derived files once the engine has answered
  (:func:`forget_old_derived`), so nothing the old pixels rendered is served again;
* the commit group rewrites the rows (:func:`refresh_rows`, inside
  :func:`~src.services.curation.ingest_index.store_new_photos`, so the locks stay one sorted call): under the folder-key
  lock the photo is locked (rank 5), read again, its derived rows deleted, its content written and its findings
  resolved, and the later steps of the group write the rows of a new photo (capture, derivatives, vectors, faces, text,
  ledger);
* the faces follow the face rule (:func:`plan_faces`, :func:`forget_old_faces`): a new box that overlaps an old machine
  face keeps that face's id, its state and its claims; an old machine face with no box is deleted; a person's drawn
  faces are never deleted.

A kept item's vector (:func:`redo_kept`) and the old frame vector (:func:`clear_frame_vectors`) stood for the old
pixels, so they are replaced or deleted with a gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.clients import photo_path
from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathUnavailableError
from src.config.project_context import current_project_key
from src.core.logging import get_logger
from src.db.repos.analysers import record_ledger
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.faces import lock_faces
from src.db.repos.library_health import mark_checked, resolve_for_photos
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photo_refresh import (
    PhotoContent,
    PhotoFace,
    Reread,
    clear_derived_motion,
    clear_refreshed,
    delete_faces,
    faces_of_photos,
    forget_box_gaps,
    forget_gaps,
    reread_for_refresh,
    update_photo_contents,
)
from src.db.repos.vectors import (
    VectorRow,
    delete_box_vectors_of_items,
    delete_vectors,
    record_gaps,
    replace_vectors,
)
from src.domain import derived_keys
from src.domain.embedding_spaces import Target
from src.domain.photo_refresh import (
    DRAWN_FACE_KINDS,
    PIXEL_EDGE_KINDS,
    Geometry,
    NewFace,
    OldFace,
    geometry_kept,
    match_faces,
    refreshed_face_id,
)
from src.domain.raw_formats import is_raw_candidate
from src.services.curation.ingest_library import is_library, pending_face_work
from src.services.face_identity.grouping import face_vectors


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.embedding_spaces import SpaceRow
    from src.db.repos.library_files import StoredAtKey
    from src.db.repos.photos import NewPhoto

logger = get_logger(__name__)

CONTENT_FINDING_KINDS = ('missing_original', 'checksum_mismatch')
"""The health findings about a photo's original: a refresh makes both untrue (the file is there and is the photo's
content) and the next health run decides again."""


@dataclass(frozen=True)
class Refresh:
    """One photo a commit group rewrites: the photo as the ingest resolved it, and the content that replaces it."""

    image_id: str
    storage_key: str
    resolved: StoredAtKey
    content: PhotoContent
    text_written: bool = False
    """The engine's answer carries the photo's whole-photo text (the OCR branch ran): the group writes it, so the old
    lines go; otherwise they stay."""

    @property
    def geometry_changed(self) -> bool:
        """Whether the new pixels have another frame or aspect (a crop or rotation): boxes no longer fit."""
        before = Geometry(self.resolved.frame, self.resolved.width, self.resolved.height)
        return not geometry_kept(
            before, Geometry(self.content.frame, self.content.width, self.content.height)
        )


@dataclass
class RefreshOutcome:
    """What :func:`refresh_rows` decided, by the wire ``image_id`` of each row."""

    refreshed: dict[str, int] = field(default_factory=dict)
    """Rewritten now: image id to ``photo_key``."""
    faces: dict[int, list[PhotoFace]] = field(default_factory=dict)
    """The still-photo faces each rewritten photo had before the refresh, by ``photo_key``."""
    face_vectors: dict[int, Sequence[float]] = field(default_factory=dict)
    """The embedding of each old machine face of a photo whose geometry changed, by face key: what a new face is
    matched against when the boxes no longer fit."""
    changed: set[str] = field(default_factory=set)
    """Not rewritten: the photo is not what the ingest resolved (gone, no longer present, other content or version,
    or the call asked for it twice); the retry resolves the file again."""


def refresh_of(row: NewPhoto, resolved: StoredAtKey, *, text_written: bool) -> Refresh:
    """The refresh of ``resolved`` by the file ``row`` describes (what a new photo of it would store): the photo keeps
    its key and ``image_id``, which ``row`` already carries."""
    return Refresh(
        row.image_id,
        row.storage_key,
        resolved,
        PhotoContent(
            row.imohash,
            row.content_sha256,
            row.size_bytes,
            row.width,
            row.height,
            row.frame,
            row.decode_route,
            row.source_version,
            row.ingest_run_tag,
            row.ingest_job_id,
            row.ingest_request_id,
        ),
        text_written,
    )


def _unchanged(now: Reread | None, row: Refresh) -> bool:
    """Whether the photo is still what the ingest resolved: at the same key (a source scan repoints a photo whose file
    was renamed, and the new pixels at the old name are another photo's), present, with the same content and
    version."""
    resolved = row.resolved
    return (
        now is not None
        and now.storage_key == row.storage_key
        and now.stored.source_state == 'present'
        and now.stored.image_id == resolved.image_id
        and now.stored.content_sha256 == resolved.content_sha256
        and now.stored.source_version == resolved.source_version
    )


async def forget_old_derived(image_id: str) -> bool:
    """Delete every derived file of the photo once the engine has answered for its new pixels (the engine writes a file
    only when its key is missing, so the old ones must go); everything under the id is then rendered again from the
    file, which holds the new bytes. ``False`` when the front could not be asked (the photo ends ``engine_unavailable``
    and nothing is stored: the old record keeps its thumbnails)."""
    try:
        await photo_path.get_photo_path_client().forget_derived(current_project_key(), [image_id])
    except (PhotoPathUnavailableError, PhotoPathCallError) as exc:
        logger.warning('refresh_forget_derived_failed', image_id=image_id, error=str(exc))
        return False
    return True


async def forget_old_raw_previews(old_sha256s: Sequence[str]) -> None:
    """After the commit: delete the picture kept under the old content of each camera RAW (named by the RAW's SHA-256,
    which no photo holds now). A front that cannot be asked leaves an orphan file, which the health job's orphan check
    reports; the refresh itself is stored."""
    paths = [derived_keys.raw_preview_path(sha) for sha in old_sha256s]
    if not paths:
        return
    try:
        await photo_path.get_photo_path_client().forget_derived(current_project_key(), paths=paths)
    except (PhotoPathUnavailableError, PhotoPathCallError) as exc:
        logger.warning('refresh_forget_raw_preview_failed', n_files=len(paths), error=str(exc))


def stale_raw_previews(refreshes: Sequence[Refresh]) -> list[str]:
    """The old SHA-256 (hex) of each refreshed camera RAW: the pictures kept under them are stale."""
    return [
        r.resolved.content_sha256.hex()
        for r in refreshes
        if r.resolved.content_sha256 is not None and is_raw_candidate(r.storage_key)
    ]


async def clear_frame_vectors(
    session: AsyncSession, project: uuid.UUID, lock_key: int, photo_keys: Sequence[int]
) -> None:
    """Delete the photos' vectors and the reasons they had none in every live frame space: the old pixels made them.
    The primary space is written again by the group. A space that is not primary is not written by ingest: its
    vector is absent now, and the beat's backfill (``op.periodic.embedding_backfill``) embeds it again from the new
    pixels."""
    spaces = await list_spaces(session, project, target=Target.FRAME, live_only=True)
    await delete_vectors(session, lock_key, spaces, photo_keys)
    await forget_gaps(session, [s.id for s in spaces], photo_keys)


async def refresh_rows(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    rows: Sequence[Refresh],
) -> RefreshOutcome:
    """Rewrite the photos of ``rows`` in the caller's transaction, under the folder-key locks it holds.

    In this order: the photo lock (rank 5, key order, as ``attach`` takes it next); one read of the photos, which each
    must still be what the ingest resolved (else ``changed``); the faces they have; the delete of what the old pixels
    made (:func:`~src.db.repos.photo_refresh.clear_refreshed`), of a derived motion clip's rows
    (:func:`~src.db.repos.photo_refresh.clear_derived_motion`) and of the old frame vectors; the new content with this
    transaction as ``added_xid``; the two content findings resolved and the photos stamped checked; the face ledger
    rows ``pending`` that a new photo gets. A photo's ``photo_state``, claims, albums and shares are not touched."""
    outcome = RefreshOutcome()
    if not rows:
        return outcome
    await lock_photos(session, [r.resolved.photo_key for r in rows])
    now = await reread_for_refresh(session, project, [r.resolved.photo_key for r in rows])
    live: list[Refresh] = []
    for row in rows:
        if _unchanged(now.get(row.resolved.photo_key), row) and all(
            row.resolved.photo_key != r.resolved.photo_key for r in live
        ):
            live.append(row)
        else:
            outcome.changed.add(row.image_id)
    if not live:
        return outcome
    keys = sorted(r.resolved.photo_key for r in live)
    for face in await faces_of_photos(session, project, keys):
        outcome.faces.setdefault(face.photo_key, []).append(face)
    cropped = {r.resolved.photo_key for r in live if r.geometry_changed}
    machine = [
        f.face_key
        for key in cropped
        for f in outcome.faces.get(key, [])
        if f.analyser_kind not in DRAWN_FACE_KINDS
    ]
    if machine:
        found = await face_vectors(session, project, machine)
        outcome.face_vectors = {key: [float(x) for x in vec] for key, vec in found.items()}
    scopes = {
        'text_written': [r.resolved.photo_key for r in live if r.text_written],
        'geometry_changed': [r.resolved.photo_key for r in live if r.geometry_changed],
    }
    await clear_refreshed(session, project, keys, PIXEL_EDGE_KINDS, scopes=scopes)
    await clear_derived_motion(
        session, {r.resolved.photo_key: r.image_id for r in live}, project_key=lock_key
    )
    await clear_frame_vectors(session, project, lock_key, keys)
    await update_photo_contents(session, project, [(r.resolved.photo_key, r.content) for r in live])
    await resolve_for_photos(session, project, CONTENT_FINDING_KINDS, keys)
    await mark_checked(session, project, keys)
    if is_library():
        kinds = {k: now[k].stored.media_kind for k in keys}
        await record_ledger(session, project, await pending_face_work(session, kinds))
    outcome.refreshed = {r.image_id: r.resolved.photo_key for r in live}
    return outcome


async def redo_kept(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    space: SpaceRow,
    kept: Mapping[int, tuple[list[float] | None, str]],
    now: Mapping[int, int],
) -> None:
    """The vector of each item a refreshed photo kept (a person's claim holds it): the run's vector against the box
    token it has now, or, where the run has none, no vector and a gap, because the old one stood for the old pixels.
    ``kept`` is item key to the vector and the gap reason."""
    fresh = [
        VectorRow(k, vec, now[k]) for k, (vec, _) in kept.items() if vec is not None and k in now
    ]
    renewed = {row.subject_key for row in fresh}
    stale = sorted(k for k in kept if k not in renewed)
    await replace_vectors(session, project, lock_key, space, fresh)
    await delete_vectors(session, lock_key, [space], stale)
    await record_gaps(session, project, space.id, [(k, kept[k][1]) for k in stale])


async def clear_held_box_vectors(
    session: AsyncSession, project: uuid.UUID, lock_key: int, item_keys: Sequence[int]
) -> None:
    """Delete the box vectors of the items a refreshed photo keeps only because a person's claim holds them, which
    the run did not find again. Their box is as it was (a person's, or the machine's until the next region pass), so
    their token does not move, but the pixels under it did (a crop, a rotation or a colour edit alike): the vector
    stands for the old pixels and region "more like this" and box clustering would read it. With no vector the
    box is absent from the space, which the backfill reads (``op.periodic.embedding_backfill``) and embeds again
    from the new pixels; a box that failed on the old pixels has its gap forgotten, so the backfill tries it again."""
    if not item_keys:
        return
    spaces = await list_spaces(session, project, target=Target.BOX, live_only=True)
    await delete_box_vectors_of_items(session, lock_key, spaces, item_keys)
    await forget_box_gaps(session, [s.id for s in spaces], item_keys)


@dataclass(frozen=True)
class FaceRefresh:
    """What the face rule decided for one refreshed photo."""

    face_ids: tuple[uuid.UUID, ...]
    """The id of each face of the engine's answer, in order: an old machine face's id for a matched box, else the
    refresh id."""
    delete_keys: tuple[int, ...]
    """The old machine faces with no match: their vectors and rows go."""
    drop_vector_keys: tuple[int, ...]
    """A person's drawn or imported faces whose vector is deleted because the geometry changed; the faces stay."""
    geometry_changed: bool
    kept_keys: tuple[int, ...] = ()
    """The old machine faces the rule matched: the upsert rewrites their rows, so they are locked with the deletes."""

    @property
    def drawn_kept(self) -> int:
        """The person's faces the refresh left where they were while the pixels moved under them."""
        return len(self.drop_vector_keys)


def _vector(values: Sequence[float] | None) -> tuple[float, ...] | None:
    return None if values is None else tuple(float(v) for v in values)


def plan_faces(
    old: Sequence[PhotoFace],
    boxes: Sequence[Sequence[float]],
    image_id: str,
    content_sha256: str,
    before: Geometry,
    after: Geometry,
    *,
    old_vectors: Mapping[int, Sequence[float]] | None = None,
    new_vectors: Sequence[Sequence[float]] = (),
) -> FaceRefresh:
    """The face rule of a refreshed photo (plan section 5): ``old`` its faces now, ``boxes`` the boxes of the engine's
    answer (normalised ``[x1, y1, x2, y2]``), ``content_sha256`` the new content's hex. After a crop or rotation the
    faces are matched by embedding (``old_vectors`` by face key, ``new_vectors`` in the answer's order)."""
    still = geometry_kept(before, after)
    known = old_vectors or {}
    plan = match_faces(
        [
            OldFace(f.face_key, f.face_id, f.bbox, f.analyser_kind, _vector(known.get(f.face_key)))
            for f in old
        ],
        [
            NewFace(
                i,
                (b[0], b[1], b[2], b[3]),
                _vector(new_vectors[i] if i < len(new_vectors) else None),
            )
            for i, b in enumerate(boxes)
        ],
        still,
    )
    kept = {k.index: k.face_id for k in plan.keep}
    ids = tuple(
        kept.get(i) or refreshed_face_id(image_id, content_sha256, i) for i in range(len(boxes))
    )
    key_of = {f.face_id: f.face_key for f in old}
    kept_keys = tuple(sorted(key_of[face_id] for face_id in kept.values()))
    return FaceRefresh(ids, plan.delete_keys, plan.drop_vector_keys, not still, kept_keys)


async def forget_old_faces(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    plans: Mapping[int, FaceRefresh],
) -> None:
    """Delete the old machine faces the rule did not match (vectors first, then rows, entries and state) and the
    vectors of a person's faces that now stand on other pixels, which get a gap; the faces themselves stay."""
    delete = sorted({k for p in plans.values() for k in p.delete_keys})
    drop = sorted({k for p in plans.values() for k in p.drop_vector_keys})
    kept = {k for p in plans.values() for k in p.kept_keys}
    if not delete and not drop and not kept:
        return
    # the faces the group deletes and the ones its upsert rewrites, held together in key order (rank 7), before any
    # write: two groups that touch the same faces take their locks in one order
    await lock_faces(session, sorted({*delete, *kept}))
    if not delete and not drop:
        return
    spaces = await list_spaces(session, project, target=Target.FACE, live_only=True)
    await delete_vectors(session, lock_key, spaces, [*delete, *drop])
    await delete_faces(session, project, delete)
    for space in spaces:
        await record_gaps(session, project, space.id, [(k, 'not_selected') for k in drop])
