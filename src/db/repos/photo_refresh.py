"""The statements of a photo refresh and its backfill (``docs/design/changed_file_same_photo_plan.md`` sections 4 to 8).

Every function takes a session already inside ``project_tx`` and never commits. The caller holds the folder-key advisory
lock (:func:`~src.db.repos.photos.lock_storage_keys`, rank 3) and then the photo lock (``lock_photos``, rank 5) before
:func:`reread_for_refresh`, :func:`clear_refreshed` and :func:`update_photo_contents`. Each statement is a module
constant (or a function that builds one) so the plan test reads the very text the code sends; the index each one uses,
all in ``tests/db/test_photo_refresh_plans.py``:

* ``reread_for_refresh`` and ``update_photo_contents``: ``pk_photos``, one probe per photo of the group.
* ``CLEAR_DETECTIONS_SQL``: ``ix_detections_photo_key``; ``CLEAR_PHOTO_TEXT_SQL``: ``ix_text_lines_photo_key``;
  ``CLEAR_PLACES_SQL``: ``pk_photo_places``; ``CLEAR_KEEP_OUT_SQL``: ``pk_meaning_keep_out`` (the photo leads);
  ``CLEAR_CANDIDATES_SQL``: ``ix_exclusion_candidates_photo``; ``CLEAR_FACE_TRAITS_SQL`` and ``CLEAR_FOCUS_GRIDS_SQL``:
  ``pk_photo_face_traits`` and ``pk_photo_focus_grids``; ``CLEAR_MACHINE_CAPTIONS_SQL``:
  ``ix_photo_machine_captions_photo_key``; ``CLEAR_EDGES_SQL``: ``ix_entity_edges_subject``;
  ``CLEAR_LEDGER_SQL``: ``pk_analysis_ledger`` (the photo leads).
* ``FACES_OF_PHOTOS_SQL``: ``ix_faces_photo_key``, each face's analyser by its primary key; ``DELETE_FACES_SQL``:
  ``pk_faces``; ``FORGET_GAPS_SQL``: ``pk_vector_gaps`` (the space leads); ``FORGET_BOX_GAPS_SQL``: ``uq_region_boxes_item_box``
  then ``pk_vector_gaps``; ``HELD_ITEMS_SQL``: ``ix_items_photo``.
* ``FOLDER_FILES_SQL``: ``pk_ingest_source_files`` in key order, the project's folder sources by
  ``uq_ingest_sources_project_id_name``.

Which tables ``clear_refreshed`` deletes from is read from the policy
(:data:`~src.domain.photo_refresh.CLEARED_TABLES`), and each statement is found by its table name. Each delete is one
set statement over ``= ANY(:keys)``, never one per row (https://www.postgresql.org/docs/18/sql-delete.html); the bound
parameters are arrays of a declared type (SQLAlchemy 2.0 ``bindparam`` with ``ARRAY``,
https://docs.sqlalchemy.org/en/20/core/sqlelement.html#sqlalchemy.sql.expression.bindparam).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import BigInteger, Text, bindparam, select, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.db.models.photos import Photo
from src.db.queries.keyset import range_after
from src.db.repos.erasure import FACE_ENTRIES, ChunkRows, delete_explicit
from src.db.repos.faces import lock_faces
from src.db.repos.gallery_state import recount_persons
from src.db.repos.library_files import STORED_COLUMNS, StoredAtKey, stored_of_row
from src.db.repos.upserts import any_of
from src.db.rowcount import rows_affected
from src.domain.photo_refresh import CLEAR_CONDITION, CLEARED_TABLES
from src.domain.storage_keys import motion_clip_key


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.elements import TextClause

_KEYS = bindparam('keys', type_=ARRAY(BigInteger()))


@dataclass(frozen=True)
class PhotoContent:
    """The columns a refresh writes: the content and its version, and the run that refreshed the photo.

    ``source_state`` is ``present`` after a refresh and is not a field. ``photo_key``, ``image_id``, ``storage_key``,
    ``source``, ``source_identifier``, ``created_at``, ``client_metadata`` and ``media_kind`` are kept."""

    imohash: bytes
    content_sha256: bytes
    size_bytes: int
    width: int
    height: int
    frame: int
    decode_route: str
    source_version: str | None
    ingest_run_tag: str | None = None
    ingest_job_id: uuid.UUID | None = None
    ingest_request_id: str | None = None


@dataclass(frozen=True)
class PhotoFace:
    """A still photo's face before a refresh, with the kind of analyser that made it: what the face rule matches
    new boxes against (``face_detector`` is the machine's; ``face_drawn`` and ``face_region_import`` are a person's
    and a file's)."""

    photo_key: int
    face_key: int
    face_id: uuid.UUID
    bbox: tuple[float, float, float, float]
    analyser_kind: str


@dataclass(frozen=True)
class Reread:
    """A photo as the refresh reads it again under its lock: its stored columns and the key it holds now (a source scan
    may have repointed it to the file it moved to since the ingest resolved it)."""

    stored: StoredAtKey
    storage_key: str


@dataclass(frozen=True)
class IngestedFile:
    """One ``done`` row of a folder source's ingest queue: the file's key (path, then the version) and the photo
    it made, as the 32 hex digits of the wire id."""

    source_id: uuid.UUID
    file_key: str
    image_id: str
    updated_at: dt.datetime


def reread_statement(project_id: uuid.UUID, photo_keys: Sequence[int]) -> Any:
    """The photos by primary key (``pk_photos``), the columns of :class:`StoredAtKey` and the key they hold."""
    return select(*STORED_COLUMNS, Photo.storage_key).where(
        Photo.project_id == project_id, any_of(Photo.photo_key, photo_keys)
    )


async def reread_for_refresh(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, Reread]:
    """The photos as they are now, by primary key, in one read (a photo that is gone is absent). The caller holds
    their locks, so what this reads is what the refresh then overwrites; the refresh compares it with what it
    resolved (same storage key, still present, same ``content_sha256`` and ``source_version``) and gives up on a photo as
    ``changed_meanwhile`` otherwise."""
    keys = sorted(set(photo_keys))
    if not keys:
        return {}
    rows = await session.execute(reread_statement(project_id, keys))
    return {r.photo_key: Reread(stored_of_row(r), r.storage_key) for r in rows}


UPDATE_CONTENTS_SQL = text(
    'UPDATE photos p SET imohash = v.imohash, content_sha256 = v.content_sha256, size_bytes = v.size_bytes, '
    'width = v.width, height = v.height, frame = v.frame, decode_route = v.decode_route, '
    "source_version = v.source_version, source_state = 'present', added_xid = pg_current_xact_id(), "
    'ingest_run_tag = v.run_tag, ingest_job_id = v.job_id, ingest_request_id = v.request_id '
    'FROM unnest(CAST(:keys AS bigint[]), CAST(:imohashes AS bytea[]), CAST(:shas AS bytea[]), '
    'CAST(:sizes AS bigint[]), CAST(:widths AS integer[]), CAST(:heights AS integer[]), '
    'CAST(:frames AS smallint[]), CAST(:routes AS text[]), CAST(:versions AS text[]), CAST(:tags AS text[]), '
    'CAST(:jobs AS uuid[]), CAST(:requests AS text[])) '
    'AS v(photo_key, imohash, content_sha256, size_bytes, width, height, frame, decode_route, source_version, '
    'run_tag, job_id, request_id) '
    'WHERE p.project_id = :project AND p.photo_key = v.photo_key'
).execution_options(preserve_rowcount=True)


async def update_photo_contents(
    session: AsyncSession,
    project_id: uuid.UUID,
    rows: Sequence[tuple[int, PhotoContent]],
) -> None:
    """Write the new content of each photo, which stays the photo (its key and ``image_id`` are not touched): one
    ``UPDATE ... FROM unnest(...)`` for all of them over the primary key (the documented set form,
    https://www.postgresql.org/docs/18/functions-array.html), the one writer of a stored photo's content columns.
    ``added_xid`` is set to this transaction, so the pipeline rules that walk new photos by ``(added_xid, photo_key)``
    meet the photo again once its ledger rows are done (what each rule did before is kept: ``automation_runs``).

    The arrays are in ``photo_key`` order. The caller already holds every photo's lock (``lock_photos``, rank 5), so
    the statement waits for no row and concurrent groups never take row locks in different orders.

    Raises:
        LookupError: a photo is not in the project; the caller held its lock and re-read it, so this is a bug and
            must not pass as a refresh that wrote nothing.
    """
    ordered = sorted(rows, key=lambda row: row[0])
    if not ordered:
        return
    result = await session.execute(
        UPDATE_CONTENTS_SQL,
        {
            'project': project_id,
            'keys': [k for k, _ in ordered],
            'imohashes': [c.imohash for _, c in ordered],
            'shas': [c.content_sha256 for _, c in ordered],
            'sizes': [c.size_bytes for _, c in ordered],
            'widths': [c.width for _, c in ordered],
            'heights': [c.height for _, c in ordered],
            'frames': [c.frame for _, c in ordered],
            'routes': [c.decode_route for _, c in ordered],
            'versions': [c.source_version for _, c in ordered],
            'tags': [c.ingest_run_tag for _, c in ordered],
            'jobs': [c.ingest_job_id for _, c in ordered],
            'requests': [c.ingest_request_id for _, c in ordered],
        },
    )
    if rows_affected(result) != len(ordered):
        msg = f'{len(ordered)} photos to refresh in project {project_id}, {rows_affected(result)} written'
        raise LookupError(msg)


CLEAR_DETECTIONS_SQL = text(
    'DELETE FROM detections WHERE photo_key = ANY(:keys) AND import_id IS NULL'
).bindparams(_KEYS)
CLEAR_PHOTO_TEXT_SQL = text(
    'DELETE FROM text_lines WHERE photo_key = ANY(:keys) AND item_key IS NULL'
).bindparams(_KEYS)
CLEAR_PLACES_SQL = text('DELETE FROM photo_places WHERE photo_key = ANY(:keys)').bindparams(_KEYS)
CLEAR_KEEP_OUT_SQL = text('DELETE FROM meaning_keep_out WHERE photo_key = ANY(:keys)').bindparams(
    _KEYS
)
CLEAR_CANDIDATES_SQL = text(
    'DELETE FROM exclusion_candidates WHERE photo_key = ANY(:keys)'
).bindparams(_KEYS)
CLEAR_EDGES_SQL = text(
    "DELETE FROM entity_edges e WHERE e.project_id = :project AND e.subject_kind = 'photo' "
    'AND e.subject_key = ANY(:keys) AND e.analyser_id IN '
    '(SELECT a.analyser_id FROM analysers a WHERE a.kind = ANY(:kinds))'
).bindparams(_KEYS, bindparam('kinds', type_=ARRAY(Text())))
CLEAR_FACE_TRAITS_SQL = text(
    'DELETE FROM photo_face_traits WHERE photo_key = ANY(:keys)'
).bindparams(_KEYS)
CLEAR_FOCUS_GRIDS_SQL = text(
    'DELETE FROM photo_focus_grids WHERE photo_key = ANY(:keys)'
).bindparams(_KEYS)
CLEAR_MACHINE_CAPTIONS_SQL = text(
    'DELETE FROM photo_machine_captions WHERE photo_key = ANY(:keys)'
).bindparams(_KEYS)
CLEAR_LEDGER_SQL = text('DELETE FROM analysis_ledger WHERE photo_key = ANY(:keys)').bindparams(
    _KEYS
)

CLEAR_STATEMENTS: dict[str, TextClause] = {
    'detections': CLEAR_DETECTIONS_SQL,
    'text_lines': CLEAR_PHOTO_TEXT_SQL,
    'photo_places': CLEAR_PLACES_SQL,
    'meaning_keep_out': CLEAR_KEEP_OUT_SQL,
    'exclusion_candidates': CLEAR_CANDIDATES_SQL,
    'entity_edges': CLEAR_EDGES_SQL,
    'photo_face_traits': CLEAR_FACE_TRAITS_SQL,
    'photo_focus_grids': CLEAR_FOCUS_GRIDS_SQL,
    'photo_machine_captions': CLEAR_MACHINE_CAPTIONS_SQL,
    'analysis_ledger': CLEAR_LEDGER_SQL,
}
"""The delete of each table a refresh clears, by table name. The ledger goes last: it says what ran, so it is only
emptied once what it described is gone."""


async def clear_refreshed(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Sequence[int],
    pixel_edge_kinds: Collection[str],
    *,
    scopes: Mapping[str, Sequence[int]],
) -> None:
    """Delete what the old pixels made, so the refresh writes it again like a new photo's: for each table the policy
    clears (:data:`~src.domain.photo_refresh.CLEARED_TABLES`) one statement for all the photos. The machine detections
    (``import_id IS NULL``; a dataset import's stay), the whole-photo text lines (a crop's lines follow their item),
    the photo's place, its keep-out rows and exclusion candidates, the photo-subject entity edges of the analyser
    kinds in ``pixel_edge_kinds`` (edges from time and place stay), and every analysis-ledger row. A person's claims
    are separate rows and are never touched.

    A table is cleared for the photos its condition names (:data:`~src.domain.photo_refresh.CLEAR_CONDITION`): every
    photo for a ledger-rebuilt table, and for the others only the photos in ``scopes`` under the condition's name
    (``text_written``: the new answer carries the photo's text; ``geometry_changed``: a crop or rotation)."""
    keys = sorted(set(photo_keys))
    for table, statement in CLEAR_STATEMENTS.items():
        if table not in CLEARED_TABLES:
            continue
        condition = CLEAR_CONDITION[table]
        table_keys = keys if condition == 'ledger' else sorted(set(scopes.get(condition, ())))
        if not table_keys:
            continue
        if statement is CLEAR_EDGES_SQL:
            if pixel_edge_kinds:
                await session.execute(
                    statement,
                    {
                        'project': project_id,
                        'keys': table_keys,
                        'kinds': sorted(set(pixel_edge_kinds)),
                    },
                )
        else:
            await session.execute(statement, {'keys': table_keys})


CLEAR_MOTION_FILES_SQL = text(
    'DELETE FROM photo_files pf USING unnest(CAST(:keys AS bigint[]), CAST(:clips AS text[])) '
    "AS v(photo_key, storage_key) WHERE pf.photo_key = v.photo_key AND pf.role = 'motion' "
    'AND pf.storage_key = v.storage_key'
)
CLEAR_MOTION_CLIPS_SQL = text(
    'DELETE FROM motion_clips mc USING unnest(CAST(:keys AS bigint[]), CAST(:clips AS text[])) '
    'AS v(photo_key, storage_key) WHERE mc.photo_key = v.photo_key AND mc.storage_key = v.storage_key'
)


async def clear_derived_motion(
    session: AsyncSession,
    photos: Mapping[int, str],
    *,
    project_key: int,
) -> None:
    """Delete the ``motion`` member row and the clip facts of the clip the front derived from each photo
    (``photos`` is ``photo_key`` to wire ``image_id``): the file went with the photo's derived folder, and the clip was
    cut from the old file, which may be no motion photo now. The motion job asks again (the ledger row is cleared) and
    writes both back when the new file still is one. Only the derived key matches, exactly: an Apple Live Photo's clip
    is a member file with its own key and stays."""
    if not photos:
        return
    keys = sorted(photos)
    clips = [motion_clip_key(project_key, photos[k]) for k in keys]
    for statement in (CLEAR_MOTION_FILES_SQL, CLEAR_MOTION_CLIPS_SQL):
        await session.execute(statement, {'keys': keys, 'clips': clips})


FACES_OF_PHOTOS_SQL = text(
    'SELECT f.photo_key, f.face_key, f.face_id, f.bbox, a.kind FROM faces f '
    'JOIN analysers a ON a.analyser_id = f.analyser_id '
    'WHERE f.project_id = :project AND f.photo_key = ANY(:keys) AND f.video_frame_key IS NULL '
    'ORDER BY f.photo_key, f.face_key'
).bindparams(_KEYS)


async def faces_of_photos(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[PhotoFace]:
    """Every still-photo face of these photos with its analyser's kind, in photo and face key order: one read for the
    batch (``ix_faces_photo_key``). A video's faces (``video_frame_key``) are not among them."""
    keys = sorted(set(photo_keys))
    if not keys:
        return []
    rows = await session.execute(FACES_OF_PHOTOS_SQL, {'project': project_id, 'keys': keys})
    return [
        PhotoFace(
            r.photo_key, r.face_key, r.face_id, (r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]), r.kind
        )
        for r in rows
    ]


DELETE_FACES_SQL = text(
    'DELETE FROM faces WHERE project_id = :project AND face_key = ANY(:keys)'
).bindparams(_KEYS)


PERSONS_OF_FACES_SQL = text(
    'SELECT DISTINCT person_entity_key FROM face_state '
    'WHERE face_key = ANY(:keys) AND person_entity_key IS NOT NULL'
).bindparams(_KEYS)


async def delete_faces(
    session: AsyncSession, project_id: uuid.UUID, face_keys: Sequence[int]
) -> None:
    """Hold the faces (rank 7, in key order), delete what names them (entity edges, gaps, cluster members) and the
    rows, whose ``face_state`` cascades; their claims stay and go dormant. The vectors are deleted by the caller
    first (:func:`~src.db.repos.vectors.delete_vectors`), as the erasure does. The persons that held the faces are read
    before the rows go and recounted after (:func:`~src.db.repos.gallery_state.recount_persons`, the erasure's
    recount), so a person's ``member_count`` follows the faces that are gone."""
    keys = sorted(set(face_keys))
    if not keys:
        return
    held = await lock_faces(session, keys)
    if not held:
        return
    persons = [
        r.person_entity_key for r in await session.execute(PERSONS_OF_FACES_SQL, {'keys': held})
    ]
    await delete_explicit(
        session, project_id, ChunkRows((), (), (), tuple(held), (), (), (), ()), only=FACE_ENTRIES
    )
    await session.execute(DELETE_FACES_SQL, {'project': project_id, 'keys': held})
    await recount_persons(session, persons)


FORGET_GAPS_SQL = text(
    'DELETE FROM vector_gaps WHERE space_id = ANY(CAST(:spaces AS uuid[])) '
    'AND subject_key = ANY(CAST(:keys AS bigint[]))'
)


async def forget_gaps(
    session: AsyncSession, space_ids: Sequence[uuid.UUID], subject_keys: Sequence[int]
) -> None:
    """Forget why these subjects had no vector in these spaces, one statement (``pk_vector_gaps``: the space leads):
    what the pixels said is no longer true once they changed."""
    keys = sorted(set(subject_keys))
    if keys and space_ids:
        await session.execute(FORGET_GAPS_SQL, {'spaces': list(space_ids), 'keys': keys})


FORGET_BOX_GAPS_SQL = text(
    'DELETE FROM vector_gaps AS g USING region_boxes AS b '
    'WHERE g.space_id = ANY(CAST(:spaces AS uuid[])) AND g.subject_key = b.box_key '
    'AND b.item_key = ANY(CAST(:items AS bigint[]))'
)


async def forget_box_gaps(
    session: AsyncSession, space_ids: Sequence[uuid.UUID], item_keys: Sequence[int]
) -> None:
    """Forget why the boxes of these items had no vector in these box spaces, one statement (the boxes by
    ``uq_region_boxes_item_box``, the gaps by ``pk_vector_gaps``): a box that failed on the old pixels is tried
    again on the new ones."""
    keys = sorted(set(item_keys))
    if keys and space_ids:
        await session.execute(FORGET_BOX_GAPS_SQL, {'spaces': list(space_ids), 'items': keys})


HELD_ITEMS_SQL = text(
    'SELECT photo_key, count(*) AS n FROM items WHERE photo_key = ANY(:keys) '
    'AND item_key <> ALL(:found) GROUP BY photo_key'
).bindparams(_KEYS, bindparam('found', type_=ARRAY(BigInteger())))


async def held_item_counts(
    session: AsyncSession, photo_keys: Sequence[int], found_item_keys: Sequence[int]
) -> dict[int, int]:
    """For each photo, how many of its items the run did not find: the ones a person's claim keeps (``ix_items_photo``),
    which a refresh with another geometry leaves where they are."""
    keys = sorted(set(photo_keys))
    if not keys:
        return {}
    rows = await session.execute(
        HELD_ITEMS_SQL, {'keys': keys, 'found': sorted(set(found_item_keys))}
    )
    return {r.photo_key: r.n for r in rows}


FOLDER_FILES_SQL: TextClause = text(
    'SELECT f.source_id, f.file_key, f.image_id, f.updated_at FROM ingest_sources s '  # nosec B608  constant fragments; every value is bound
    'JOIN ingest_source_files f ON f.source_id = s.id '
    "WHERE s.project_id = :project AND s.kind = 'folder' AND f.status = 'done' "
    'AND f.image_id IS NOT NULL AND '
    + range_after([('f.source_id', ':after_source')], ('f.file_key', ':after_file'))
    + ' ORDER BY f.source_id, f.file_key LIMIT :n'
)


async def folder_files_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    after: tuple[uuid.UUID, str],
    limit: int,
) -> list[IngestedFile]:
    """The next ``done`` files of the project's folder sources after ``after`` (``(source_id, file_key)``, the
    primary key of ``ingest_source_files``), in key order: a keyset page, never ``OFFSET``
    (:func:`~src.db.queries.keyset.range_after`)."""
    rows = await session.execute(
        FOLDER_FILES_SQL,
        {'project': project_id, 'after_source': after[0], 'after_file': after[1], 'n': limit},
    )
    return [IngestedFile(r.source_id, r.file_key, r.image_id, r.updated_at) for r in rows]
