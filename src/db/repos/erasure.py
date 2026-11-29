"""The erasure runner's rows and statements (15a section 8): its ``erasure_jobs`` rows, the guard,
the lock of a chunk's photos, the chunk deletes of the catalogue's explicit entries and the pending
file list.

Every function takes the caller's session (a deployment-wide transaction of
:mod:`src.services.erasure.runner`) and the ``project_id`` it acts in, and never commits. One
``erasure_jobs`` row exists per (job, project): ``op_erasure_allows`` is true only for a ``running``
row of the project whose rows are deleted, so a job that deletes in two projects needs two rows.
Every read and delete is by set (``= ANY``): one statement per table however many photos.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, insert, select, text
from sqlalchemy.dialects.postgresql import UUID

from src.config.advisory_locks import LIBRARY_PERSON_ASSIGN
from src.db.models import ErasureJob
from src.domain.library_operations import PERSON_OPERATION_KINDS


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
_UUIDS = ARRAY(UUID(as_uuid=True))
_TEXTS = ARRAY(Text())
RUNNING = 'running'


@dataclass(frozen=True)
class JobRow:
    """One ``erasure_jobs`` row of a job: its project, state, numbers and files still to remove."""

    id: uuid.UUID
    project_id: uuid.UUID
    state: str
    counts: Mapping[str, int]
    pending_files: tuple[str, ...]


@dataclass(frozen=True)
class ChunkRows:
    """What a chunk of photos holds, read once under the chunk's locks: the keys every delete of the
    chunk is by, the wire ids the text-keyed entries name, and the storage keys of its files."""

    photo_keys: tuple[int, ...]
    item_keys: tuple[int, ...]
    box_keys: tuple[int, ...]
    face_keys: tuple[int, ...]
    image_ids: tuple[uuid.UUID, ...]
    crop_ids: tuple[uuid.UUID, ...]
    photo_storage_keys: tuple[str, ...]
    file_storage_keys: tuple[str, ...]
    """``photo_files.storage_key`` of the chunk's member files."""
    photo_sha256s: tuple[str | None, ...] = ()
    """The content hash (hex) of each of ``photo_storage_keys``, in the same order, ``None`` where the
    photo has none recorded."""

    @property
    def wire_ids(self) -> tuple[str, ...]:
        """The image and crop ids as the text columns store them (32 hex digits)."""
        return tuple(i.hex for i in (*self.image_ids, *self.crop_ids))


def _job_row(r: Any) -> JobRow:
    return JobRow(r.id, r.project_id, r.state, dict(r.counts or {}), tuple(r.pending_files or ()))


_JOB_COLUMNS = (
    ErasureJob.id,
    ErasureJob.project_id,
    ErasureJob.state,
    ErasureJob.counts,
    ErasureJob.pending_files,
)


async def open_job(
    session: AsyncSession,
    job_id: uuid.UUID,
    project_id: uuid.UUID,
    subject_kind: str,
    *,
    photo_keys: Sequence[int] | None = None,
    entity_key: int | None = None,
) -> JobRow:
    """The job's row in ``project_id``, created ``running`` when the job has none there yet (a
    resumed job finds the row of its first attempt, with its numbers and pending files).

    An explicit set (``photo_keys``) is one pass of the job: only a ``running`` row is resumed, so a
    job that erases page by page (an import undo) gets a row, and an audit row, per pass."""
    match = [ErasureJob.job_id == job_id, ErasureJob.project_id == project_id]
    if photo_keys is not None:
        match.append(ErasureJob.state == RUNNING)
    found = (await session.execute(select(*_JOB_COLUMNS).where(*match))).first()
    if found is not None:
        return _job_row(found)
    created = (
        await session.execute(
            insert(ErasureJob)
            .values(
                project_id=project_id,
                subject_kind=subject_kind,
                state=RUNNING,
                job_id=job_id,
                photo_keys=None if photo_keys is None else sorted(photo_keys),
                entity_key=entity_key,
            )
            .returning(*_JOB_COLUMNS)
        )
    ).one()
    return _job_row(created)


async def job_entity_key(
    session: AsyncSession, job_id: uuid.UUID, project_id: uuid.UUID
) -> int | None:
    """The person key a running row of the job names (a resumed person erase); ``None`` when the job
    has no running row in the project yet."""
    return (
        await session.execute(
            select(ErasureJob.entity_key).where(
                ErasureJob.job_id == job_id,
                ErasureJob.project_id == project_id,
                ErasureJob.state == RUNNING,
            )
        )
    ).scalar_one_or_none()


async def job_rows(session: AsyncSession, job_id: uuid.UUID) -> list[JobRow]:
    """Every row of the job, in every project it deletes in (``fk_index`` on ``job_id``)."""
    rows = await session.execute(
        select(*_JOB_COLUMNS).where(ErasureJob.job_id == job_id).order_by(ErasureJob.created_at)
    )
    return [_job_row(r) for r in rows]


_GUARD = text("SELECT set_config('op.erasure_job', :row, true)")


async def set_guard(session: AsyncSession, row_id: uuid.UUID) -> None:
    """Name the job's row of the project the transaction deletes in: transaction-local, so it ends
    with the commit (https://www.postgresql.org/docs/18/functions-admin.html, ``set_config``)."""
    await session.execute(_GUARD, {'row': str(row_id)})


# The first photos of the trash up to the watermark, oldest first (ix_photo_state_trashed, read
# backwards). Erased photos are gone, so each chunk reads from the start: no cursor.
_TRASHED_PAGE = text(
    """SELECT photo_key FROM photo_state
WHERE project_id = :p AND trashed_at IS NOT NULL AND trashed_at <= :watermark
ORDER BY trashed_at, photo_key LIMIT :n"""
)
# Which of the locked photos are still in the trash: a read after the lock, so an untrash that
# committed before it keeps its photo (the photo_state writer folds under the same lock).
_STILL_TRASHED = text(
    """SELECT photo_key FROM photo_state
WHERE project_id = :p AND photo_key = ANY(:keys)
  AND trashed_at IS NOT NULL AND trashed_at <= :watermark
ORDER BY photo_key"""
).bindparams(bindparam('keys', type_=_KEYS))


async def trashed_page(
    session: AsyncSession, project_id: uuid.UUID, watermark: dt.datetime, limit: int
) -> list[int]:
    rows = await session.execute(
        _TRASHED_PAGE, {'p': project_id, 'watermark': watermark, 'n': limit}
    )
    return [r.photo_key for r in rows]


async def still_trashed(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int], watermark: dt.datetime
) -> list[int]:
    rows = await session.execute(
        _STILL_TRASHED, {'p': project_id, 'keys': sorted(set(photo_keys)), 'watermark': watermark}
    )
    return [r.photo_key for r in rows]


# Rank 5 of the lock order (15a section 7), FOR UPDATE because the chunk deletes the rows: a FOR NO
# KEY UPDATE lock would have to be upgraded at the delete.
_LOCK_PHOTOS = text(
    """SELECT photo_key FROM photos WHERE project_id = :p AND photo_key = ANY(:keys)
ORDER BY photo_key FOR UPDATE"""
).bindparams(bindparam('keys', type_=_KEYS))


async def lock_photos_for_erase(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """Lock the project's photos among ``photo_keys`` in key order; the keys that still exist."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return []
    rows = await session.execute(_LOCK_PHOTOS, {'p': project_id, 'keys': wanted})
    return [r.photo_key for r in rows]


# Everything a chunk deletes by, in one statement: the photos (wire id, original), their member
# files, items (crop id), faces and region boxes. Each branch is a foreign-key index scan.
_CHUNK_ROWS = text(
    """SELECT 'photo' AS kind, photo_key AS key, image_id AS wire, storage_key,
  encode(content_sha256, 'hex') AS sha FROM photos
  WHERE project_id = :p AND photo_key = ANY(:photos)
UNION ALL SELECT 'file', photo_key, NULL, storage_key, NULL FROM photo_files
  WHERE project_id = :p AND photo_key = ANY(:photos)
UNION ALL SELECT 'item', item_key, crop_id, NULL, NULL FROM items
  WHERE project_id = :p AND photo_key = ANY(:photos)
UNION ALL SELECT 'face', face_key, face_id, NULL, NULL FROM faces
  WHERE project_id = :p AND photo_key = ANY(:photos)
UNION ALL SELECT 'box', b.box_key, NULL, NULL, NULL FROM region_boxes b JOIN items i ON i.item_key = b.item_key
  WHERE i.project_id = :p AND i.photo_key = ANY(:photos)"""
).bindparams(bindparam('photos', type_=_KEYS))


async def chunk_rows(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> ChunkRows:
    found: dict[str, list[Any]] = {'photo': [], 'file': [], 'item': [], 'face': [], 'box': []}
    for r in await session.execute(
        _CHUNK_ROWS, {'p': project_id, 'photos': sorted(set(photo_keys))}
    ):
        found[r.kind].append(r)

    def keys(kind: str) -> tuple[int, ...]:
        return tuple(sorted({r.key for r in found[kind]}))

    return ChunkRows(
        photo_keys=keys('photo'),
        item_keys=keys('item'),
        box_keys=keys('box'),
        face_keys=keys('face'),
        image_ids=tuple(r.wire for r in found['photo']),
        crop_ids=tuple(r.wire for r in found['item']),
        photo_storage_keys=tuple(r.storage_key for r in found['photo']),
        file_storage_keys=tuple(r.storage_key for r in found['file']),
        photo_sha256s=tuple(r.sha for r in found['photo']),
    )


# The project's spaces whose vector table exists now (a pending space may have none yet; a retired
# one was dropped): the primary key of embedding_spaces is not needed, the project's rows are few.
_VECTOR_SPACES = text(
    """SELECT target, space_key FROM embedding_spaces
WHERE project_id = :p AND to_regclass(vector_table) IS NOT NULL ORDER BY target, space_key"""
)


async def vector_spaces(session: AsyncSession, project_id: uuid.UUID) -> list[tuple[str, str]]:
    """``(target, space_key)`` of each of the project's spaces that has a vector table."""
    rows = await session.execute(_VECTOR_SPACES, {'p': project_id})
    return [(r.target, r.space_key) for r in rows]


async def delete_vectors(
    session: AsyncSession, statements: Sequence[tuple[str, Sequence[int]]]
) -> int:
    """Run each vector delete (a statement of ``catalogue.vector_delete_statement``, one per space)
    with its subject keys; the vectors deleted."""
    deleted = 0
    for statement, keys in statements:
        if keys:
            result = await session.execute(
                text(statement).bindparams(bindparam('keys', type_=_KEYS)), {'keys': list(keys)}
            )
            deleted += int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
    return deleted


# The explicit entries of the catalogue (no foreign key by design), one set-based delete each.
# ``membership_state`` is not here: its writer (lane GF) drops a photo's rows inside
# ``store_states(delete_photos=...)``; the pending count deltas leave through the compactor.
_EXPLICIT: dict[str, Any] = {
    # ix_entity_edges_subject, one range per subject kind
    'entity_edges': text(
        """DELETE FROM entity_edges WHERE project_id = :p AND (
  (subject_kind = 'photo' AND subject_key = ANY(:photos))
  OR (subject_kind = 'item' AND subject_key = ANY(:items))
  OR (subject_kind = 'face' AND subject_key = ANY(:faces)))"""
    ),
    # the primary key (space_id, subject_key), each space with the keys of its target
    'vector_gaps': text(
        """DELETE FROM vector_gaps g USING embedding_spaces s
WHERE s.id = g.space_id AND s.project_id = :p AND g.project_id = :p
  AND g.subject_key = ANY(CASE s.target WHEN 'item' THEN :items WHEN 'item_text' THEN :items
                          WHEN 'box' THEN :boxes WHEN 'face' THEN :faces ELSE :photos END)"""
    ),
    # the primary key (partition_id, subject_key), each partition with the keys of its target
    'cluster_memberships': text(
        """DELETE FROM cluster_memberships m USING cluster_partitions c
WHERE c.id = m.partition_id AND c.project_id = :p AND m.project_id = :p
  AND m.subject_key = ANY(CASE c.target WHEN 'item' THEN :items WHEN 'region_box' THEN :boxes
                          WHEN 'face' THEN :faces ELSE :photos END)"""
    ),
    # the primary key (run_id, purpose, member_id): a photo at the image level, an item at the item level
    'near_dup_members': text(
        """DELETE FROM near_dup_members m USING near_dup_runs r
WHERE r.id = m.run_id AND r.project_id = :p AND m.project_id = :p
  AND m.member_id = ANY(CASE r.level WHEN 'image' THEN :photos ELSE :items END)"""
    ),
    # the pair's unique index serves a_id, ix_near_dup_edges_b serves b_id
    'near_dup_edges': text(
        """DELETE FROM near_dup_edges WHERE project_id = :p AND (
  (level = 'image' AND (a_id = ANY(:photos) OR b_id = ANY(:photos)))
  OR (level = 'item' AND (a_id = ANY(:items) OR b_id = ANY(:items))))"""
    ),
    # uq_near_dup_pending_member
    'near_dup_pending': text(
        """DELETE FROM near_dup_pending WHERE project_id = :p AND (
  (level = 'image' AND member_id = ANY(:photos)) OR (level = 'item' AND member_id = ANY(:items)))"""
    ),
    # uq_holdout_near_dup_moves_item
    'holdout_near_dup_moves': text(
        'DELETE FROM holdout_near_dup_moves WHERE project_id = :p AND item_id = ANY(:items)'
    ),
    # the project's sources, then their files by the photo's wire id
    'ingest_source_files': text(
        """DELETE FROM ingest_source_files f USING ingest_sources s
WHERE s.id = f.source_id AND s.project_id = :p AND f.image_id = ANY(:wire_texts)"""
    ),
    # the project's jobs, then uq_job_items_job_id_item_id
    'job_items': text(
        """DELETE FROM job_items i USING jobs j
WHERE j.id = i.job_id AND j.project_id = :p AND i.item_id = ANY(:wire_texts)"""
    ),
    # a duplicate verdict names its second member only by wire id (ix_claims_dup_verdict)
    'claims': text(
        """DELETE FROM claims WHERE project_id = :p AND kind = 'duplicate_verdict'
  AND (subject_pair_id = ANY(:wires) OR subject_crop_id = ANY(:wires))"""
    ),
}
_EXPLICIT = {
    name: statement.bindparams(
        *(
            bindparam(p, type_=_KEYS)
            for p in ('photos', 'items', 'boxes', 'faces')
            if f':{p}' in str(statement)
        ),
        *([bindparam('wires', type_=_UUIDS)] if ':wires' in str(statement) else []),
        *([bindparam('wire_texts', type_=_TEXTS)] if ':wire_texts' in str(statement) else []),
    )
    for name, statement in _EXPLICIT.items()
}


FACE_ENTRIES = ('entity_edges', 'vector_gaps', 'cluster_memberships')
"""The explicit entries that can name a face: what a person's erased faces leave through."""


async def delete_explicit(
    session: AsyncSession,
    project_id: uuid.UUID,
    rows: ChunkRows,
    *,
    only: Sequence[str] | None = None,
) -> dict[str, int]:
    """Delete the chunk's rows of every explicit entry (or of the entries ``only`` names); the rows
    deleted per table."""
    params = {
        'p': project_id,
        'photos': list(rows.photo_keys),
        'items': list(rows.item_keys),
        'boxes': list(rows.box_keys),
        'faces': list(rows.face_keys),
        'wires': [*rows.image_ids, *rows.crop_ids],
        'wire_texts': list(rows.wire_ids),
    }
    deleted: dict[str, int] = {}
    for name, statement in _EXPLICIT.items():
        if only is not None and name not in only:
            continue
        result = await session.execute(statement, params)
        deleted[name] = int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
    return deleted


_DELETE_PHOTOS = text(
    'DELETE FROM photos WHERE project_id = :p AND photo_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))


async def delete_photos(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> int:
    """The root delete of the chunk's photos (the caller holds them); the cascades follow."""
    result = await session.execute(
        _DELETE_PHOTOS, {'p': project_id, 'keys': sorted(set(photo_keys))}
    )
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result


_APPEND_FILES = text(
    """UPDATE erasure_jobs SET counts = CAST(:counts AS jsonb), pending_files = pending_files || :files
WHERE id = :row AND project_id = :p"""
).bindparams(bindparam('files', type_=_TEXTS))


async def finish_chunk(
    session: AsyncSession,
    project_id: uuid.UUID,
    row_id: uuid.UUID,
    counts: Mapping[str, int],
    files: Sequence[str],
) -> None:
    """Store the row's numbers after the chunk and append its file entries to the pending list, in
    the chunk's transaction (the job is exclusive: no other writer moves the numbers)."""
    await session.execute(
        _APPEND_FILES,
        {'row': row_id, 'p': project_id, 'counts': json.dumps(dict(counts)), 'files': list(files)},
    )


# The photos of an import page its undo erases (lane ER-a step 9): the import created the photo
# (its ledger row, ix_dataset_import_images_photo_key), no other import and no combine names it
# (uq_photo_provenance_source leads with photo_key), and no live human claim holds it
# (ix_claims_photo, then uq_claims_withdraws). Read after the page's withdrawals, in their transaction.
_IMPORT_PHOTOS_TO_ERASE = text(
    """SELECT g.photo_key FROM dataset_import_images g
WHERE g.import_id = :import AND g.photo_key = ANY(:keys)
  AND (g.detail->>'image_created')::boolean
  AND NOT EXISTS (SELECT 1 FROM photo_provenance o
    WHERE o.photo_key = g.photo_key AND o.project_id = :p AND o.import_id IS DISTINCT FROM :import)
  AND NOT EXISTS (SELECT 1 FROM claims c
    WHERE c.photo_key = g.photo_key AND c.project_id = :p AND c.actor_kind = 'human'
      AND c.kind <> 'withdraw'
      AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id))
ORDER BY g.photo_key"""
).bindparams(bindparam('keys', type_=_KEYS))


async def import_photos_to_erase(
    session: AsyncSession, project_id: uuid.UUID, import_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """The photos among ``photo_keys`` that ``import_id`` brought in and nothing else holds."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return []
    rows = await session.execute(
        _IMPORT_PHOTOS_TO_ERASE, {'p': project_id, 'import': import_id, 'keys': wanted}
    )
    return [r.photo_key for r in rows]


_FINISH_JOB = text(
    """UPDATE erasure_jobs SET state = 'done', finished_at = now(), photo_keys = NULL, entity_key = NULL
WHERE job_id = :job AND state = 'running'"""
)


async def finish_job(session: AsyncSession, job_id: uuid.UUID) -> None:
    """Every row of the job to ``done``, its subject columns nulled (the catalogue's comment)."""
    await session.execute(_FINISH_JOB, {'job': job_id})


_FAIL_JOB = text(
    """UPDATE erasure_jobs SET state = 'failed', finished_at = now(), photo_keys = NULL, entity_key = NULL
WHERE job_id = :job AND state = 'running'"""
)


async def fail_job(session: AsyncSession, job_id: uuid.UUID) -> None:
    """Every row of the job still running to ``failed``: the run stopped (an error or a cancel) with
    its counts kept, so a row never stays ``running`` for a job that is over."""
    await session.execute(_FAIL_JOB, {'job': job_id})


# Entries done leave the list in its order; the row's file count grows by the files removed.
_CLEAR_PENDING = text(
    """UPDATE erasure_jobs SET
  pending_files = ARRAY(SELECT e FROM unnest(pending_files) WITH ORDINALITY AS u(e, o)
                        WHERE e <> ALL(:done) ORDER BY o),
  counts = counts || jsonb_build_object('files', coalesce((counts->>'files')::bigint, 0) + :removed)
WHERE id = :row AND project_id = :p
RETURNING pending_files, counts"""
).bindparams(bindparam('done', type_=_TEXTS))


async def clear_pending(
    session: AsyncSession,
    project_id: uuid.UUID,
    row_id: uuid.UUID,
    done: Sequence[str],
    removed: int,
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Drop ``done`` from the row's pending list and add ``removed`` files to its count; the list
    and the numbers after."""
    r = (
        await session.execute(
            _CLEAR_PENDING,
            {'row': row_id, 'p': project_id, 'done': list(done), 'removed': removed},
        )
    ).one()
    return tuple(r.pending_files), dict(r.counts)


# Rows of the project that still name each original by its SHA-256: uq_photos_sha256 and
# ix_photo_files_sha256 (both on (project_id, content_sha256), bytea); hex text in, hex keys out.
_ROWS_NAMING_ORIGINAL = text(
    """SELECT h AS sha,
  (SELECT count(*) FROM photos p WHERE p.project_id = :p AND p.content_sha256 = decode(h, 'hex'))
  + (SELECT count(*) FROM photo_files f
     WHERE f.project_id = :p AND f.content_sha256 = decode(h, 'hex')) AS n
FROM unnest(CAST(:hexes AS text[])) AS h"""
).bindparams(bindparam('hexes', type_=_TEXTS))


async def count_rows_naming_original(
    session: AsyncSession, project_id: uuid.UUID, sha256_hexes: Sequence[str]
) -> dict[str, int]:
    """How many ``photos`` and ``photo_files`` rows of the project name each original (hex)."""
    wanted = sorted(set(sha256_hexes))
    if not wanted:
        return {}
    rows = await session.execute(_ROWS_NAMING_ORIGINAL, {'p': project_id, 'hexes': wanted})
    return {r.sha: int(r.n) for r in rows}


@dataclass(frozen=True)
class CopyRow:
    """A photo of another project that a combine run made from, or matched to, an erased photo."""

    project_id: uuid.UUID
    photo_key: int
    image_id: uuid.UUID
    made_by_combine: bool
    """False for a photo the project ingested on its own that combine only matched by content."""


# ix_photo_provenance_origin (origin_project_slug, origin_image_id), then the photos primary key.
_FIND_COPIES = text(
    """SELECT p.project_id, p.photo_key, ph.image_id,
       (p.combine_job_id IS NULL OR ph.ingest_run_tag = p.combine_job_id::text) AS made_by_combine
  FROM photo_provenance p JOIN photos ph ON ph.photo_key = p.photo_key
 WHERE p.kind = 'combine' AND p.origin_project_slug = :slug AND p.origin_image_id = ANY(:ids)"""
).bindparams(bindparam('ids', type_=_UUIDS))


async def find_copies(
    session: AsyncSession, slug: str, image_ids: Sequence[uuid.UUID]
) -> list[CopyRow]:
    """The photos whose combine provenance names (``slug``, one of ``image_ids``): one statement,
    at most 1,000 ids (the caller's chunk). A photo with several rows is listed once per row."""
    if not image_ids:
        return []
    rows = await session.execute(_FIND_COPIES, {'slug': slug, 'ids': sorted(set(image_ids))})
    return [CopyRow(r.project_id, r.photo_key, r.image_id, bool(r.made_by_combine)) for r in rows]


# Both statements start at uq_photo_provenance_source (leading photo_key). A cleared row has no origin;
# the unique index treats NULLs as equal, so a photo keeps at most one: the first drops what would collide.
_DROP_COLLIDING_ORIGINS = text(
    """DELETE FROM photo_provenance p
 WHERE p.photo_key = ANY(:keys) AND p.kind = 'combine'
   AND p.origin_project_slug = :slug AND p.origin_image_id = ANY(:erased)
   AND EXISTS (SELECT 1 FROM photo_provenance q
                WHERE q.photo_key = p.photo_key AND q.kind = 'combine' AND q.import_id IS NULL
                  AND q.provenance_key <> p.provenance_key
                  AND ((q.origin_project_slug IS NULL AND q.origin_image_id IS NULL)
                       OR (q.origin_project_slug = :slug AND q.origin_image_id = ANY(:erased)
                           AND q.provenance_key < p.provenance_key)))"""
).bindparams(bindparam('keys', type_=_KEYS), bindparam('erased', type_=_UUIDS))
_CLEAR_ORIGINS = text(
    """UPDATE photo_provenance SET origin_project_slug = NULL, origin_image_id = NULL
 WHERE photo_key = ANY(:keys) AND kind = 'combine'
   AND origin_project_slug = :slug AND origin_image_id = ANY(:erased)"""
).bindparams(bindparam('keys', type_=_KEYS), bindparam('erased', type_=_UUIDS))


async def clear_origin(
    session: AsyncSession,
    keys: Sequence[int],
    slug: str,
    erased: Sequence[uuid.UUID],
) -> int:
    """Make the combine provenance rows of ``keys`` (at most 1,000 photos of one project) that name
    (``slug``, one of ``erased``) name nothing; the rows cleared. The photo, its files and labels stay."""
    if not keys or not erased:
        return 0
    params = {'keys': sorted(set(keys)), 'slug': slug, 'erased': sorted(set(erased))}
    await session.execute(_DROP_COLLIDING_ORIGINS, params)
    result = await session.execute(_CLEAR_ORIGINS, params)
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result


# The copies a trained model of their own project saw, among the combine copies of a set of library
# photos, in one recursive statement. A level is the combine provenance rows naming (origin slug, origin
# image id): the first level names the library and the seed photos' image ids
# (ix_photo_provenance_origin), the next the copies a combine run made that no trained model saw (the
# copies the run erases, whose own copies it then looks for). ``UNION`` drops a row seen before, so a
# cycle of provenance ends. The protection test is ``models_protecting``'s join, with the literal
# ``IS NOT NULL`` predicates that let the planner prove the partial indexes.
_PROTECTED = """EXISTS (
    SELECT 1 FROM dataset_export_photos dep
      JOIN training_runs tr ON tr.dataset_export_id = dep.export_id AND tr.dataset_export_id IS NOT NULL
      JOIN models m ON m.training_run_id = tr.id AND m.training_run_id IS NOT NULL
     WHERE dep.photo_key = pv.photo_key AND m.project_id = pv.project_id AND m.origin = 'trained')"""
_COPY_COLUMNS = f"""pv.project_id, pv.photo_key, ph.image_id, pr.slug,
       (pv.combine_job_id IS NULL OR ph.ingest_run_tag = pv.combine_job_id::text) AS made_by_combine,
       {_PROTECTED} AS protected"""  # nosec B608  constants
_KEPT_COUNTS = """WITH RECURSIVE seed AS ({seed}),
walk AS (
  SELECT {columns}
    FROM photo_provenance pv JOIN photos ph ON ph.photo_key = pv.photo_key
    JOIN projects pr ON pr.id = pv.project_id
   WHERE pv.kind = 'combine' AND pv.origin_image_id IN (SELECT image_id FROM seed)
     AND pv.origin_project_slug = (SELECT slug FROM projects WHERE id = :p)
  UNION
  SELECT {columns}
    FROM walk w
    JOIN photo_provenance pv ON pv.origin_project_slug = w.slug AND pv.origin_image_id = w.image_id
    JOIN photos ph ON ph.photo_key = pv.photo_key
    JOIN projects pr ON pr.id = pv.project_id
   WHERE pv.kind = 'combine' AND w.made_by_combine AND NOT w.protected
)
SELECT slug, count(DISTINCT photo_key) AS n FROM walk
 WHERE made_by_combine AND protected GROUP BY slug"""  # nosec B608  constants
_TRASH_SEED = """SELECT ph.image_id FROM photo_state ps JOIN photos ph ON ph.photo_key = ps.photo_key
   WHERE ps.project_id = :p AND ps.trashed_at IS NOT NULL AND ps.trashed_at <= :watermark"""
_KEYS_SEED = 'SELECT image_id FROM photos WHERE photo_key = ANY(:keys)'
_KEPT_OF_TRASH = text(_KEPT_COUNTS.format(seed=_TRASH_SEED, columns=_COPY_COLUMNS))
_KEPT_OF_KEYS = text(_KEPT_COUNTS.format(seed=_KEYS_SEED, columns=_COPY_COLUMNS)).bindparams(
    bindparam('keys', type_=_KEYS)
)


async def kept_counts_of_trash(
    session: AsyncSession, project_id: uuid.UUID, watermark: dt.datetime
) -> dict[str, int]:
    """Per project slug, the copies of the trashed photos (up to ``watermark``) that stay because a
    trained model of their own project saw them: one read-only statement, whatever the size of the trash."""
    rows = await session.execute(_KEPT_OF_TRASH, {'p': project_id, 'watermark': watermark})
    return {r.slug: int(r.n) for r in rows}


async def kept_counts_of_keys(
    session: AsyncSession, project_id: uuid.UUID, keys: Sequence[int]
) -> dict[str, int]:
    """:func:`kept_counts_of_trash` for the given photo keys of the project."""
    if not keys:
        return {}
    rows = await session.execute(_KEPT_OF_KEYS, {'p': project_id, 'keys': sorted(set(keys))})
    return {r.slug: int(r.n) for r in rows}


# --- quarantine: a folder original another project still names (chapter 9 FX3b) -------------------
#
# Deployment-wide on purpose: a combine copy shares a folder original's ``source/<root>/...`` key as it
# is, and a second library may read the same root, so whether a file may move is a question about every
# project. One probe of ix_photos_storage_key (project_id, storage_key, photo_key) per project row, its
# leading column bound by the lateral join; run inside the runner's deployment transaction.
_SOURCE_KEYS_HELD = text(
    """SELECT DISTINCT h.storage_key FROM projects pr
  CROSS JOIN LATERAL (SELECT ph.storage_key FROM photos ph
                       WHERE ph.project_id = pr.id AND ph.storage_key = ANY(:keys)) h"""
).bindparams(bindparam('keys', type_=ARRAY(Text())))


async def source_keys_held(session: AsyncSession, storage_keys: Sequence[str]) -> set[str]:
    """The keys among ``storage_keys`` that some photo row of any project still names."""
    if not storage_keys:
        return set()
    rows = await session.execute(_SOURCE_KEYS_HELD, {'keys': sorted(set(storage_keys))})
    return set(rows.scalars())


# --- a person (step 4) -----------------------------------------------------------------------------

_ERASED_FACE_STATES = ('assigned', 'confirmed')


@dataclass(frozen=True)
class PersonFace:
    """A face of the person set, read under the face lock."""

    face_key: int
    face_id: uuid.UUID
    photo_key: int
    image_id: uuid.UUID
    bbox: tuple[float, ...]
    person_state: str

    @property
    def erased_with_the_person(self) -> bool:
        """An ``assigned`` or ``confirmed`` face is the person's; a ``suggested`` one is not."""
        return self.person_state in _ERASED_FACE_STATES


# The person and every person entity whose merge chain ends at it. The writer stores the chain's
# end in merged_into, so one level is the rule; the recursion keeps a chain written otherwise.
# The project's person entities (ix_entity_state_list) are read per level: no index on merged_into.
_PERSON_SET = text(
    """WITH RECURSIVE s(entity_key) AS (
  SELECT entity_key FROM entities WHERE project_id = :p AND entity_key = :k AND kind = 'person'
  UNION
  SELECT e.entity_key FROM entity_state e JOIN s ON e.merged_into = s.entity_key
  WHERE e.project_id = :p AND e.kind = 'person')
SELECT entity_key FROM s ORDER BY entity_key"""
)


async def person_set(session: AsyncSession, project_id: uuid.UUID, entity_key: int) -> list[int]:
    """The person's key and the keys merged into it; empty when the person is gone."""
    rows = await session.execute(_PERSON_SET, {'p': project_id, 'k': entity_key})
    return [r.entity_key for r in rows]


# The people lock of the project (the two-key advisory form,
# https://www.postgresql.org/docs/18/explicit-locking.html#ADVISORY-LOCKS): every writer of person
# edges takes it before its faces, so a chunk that holds it sees no assignment run in flight.
_LOCK_PEOPLE = text('SELECT pg_advisory_xact_lock(:c, :k)')


async def lock_people(session: AsyncSession, project_lock_key: int) -> None:
    """Wait for the project's people lock (released at commit), before any row lock."""
    await session.execute(_LOCK_PEOPLE, {'c': LIBRARY_PERSON_ASSIGN, 'k': project_lock_key})


# Rank 4, FOR UPDATE: a writer that would name the entities (a claim, an edge, a face_state row)
# waits on its foreign-key check (FOR KEY SHARE) until the chunk commits, and the chunk that finds no
# face left deletes the rows.
_LOCK_ENTITIES = text(
    """SELECT entity_key FROM entities WHERE project_id = :p AND entity_key = ANY(:keys)
ORDER BY entity_key FOR UPDATE"""
).bindparams(bindparam('keys', type_=_KEYS))


async def lock_entities_for_erase(
    session: AsyncSession, project_id: uuid.UUID, entity_keys: Sequence[int]
) -> list[int]:
    wanted = sorted(set(entity_keys))
    if not wanted:
        return []
    rows = await session.execute(_LOCK_ENTITIES, {'p': project_id, 'keys': wanted})
    return [r.entity_key for r in rows]


# The first faces of the set in key order (ix_face_state_person_entity_key): a face leaves the set
# when its chunk erases or detaches it, so each chunk reads from the start.
_PERSON_FACE_PAGE = text(
    """SELECT face_key FROM face_state
WHERE project_id = :p AND person_entity_key = ANY(:set) ORDER BY face_key LIMIT :n"""
).bindparams(bindparam('set', type_=_KEYS))
# Rank 7, FOR UPDATE: the chunk deletes the faces it erases.
_LOCK_FACES = text(
    """SELECT face_key FROM faces WHERE project_id = :p AND face_key = ANY(:keys)
ORDER BY face_key FOR UPDATE"""
).bindparams(bindparam('keys', type_=_KEYS))
# The locked faces still in the set, with what their delete and their crop files need.
_PERSON_FACES = text(
    """SELECT s.face_key, f.face_id, f.photo_key, p.image_id, f.bbox, s.person_state
FROM face_state s JOIN faces f ON f.face_key = s.face_key JOIN photos p ON p.photo_key = f.photo_key
WHERE s.project_id = :p AND s.face_key = ANY(:keys) AND s.person_entity_key = ANY(:set)
ORDER BY s.face_key"""
).bindparams(bindparam('keys', type_=_KEYS), bindparam('set', type_=_KEYS))


_SET_HAS_FACES = text(
    """SELECT EXISTS (SELECT 1 FROM face_state
WHERE project_id = :p AND person_entity_key = ANY(:set))"""
).bindparams(bindparam('set', type_=_KEYS))


async def set_has_faces(
    session: AsyncSession, project_id: uuid.UUID, person_keys: Sequence[int]
) -> bool:
    """Whether a face still names a person of the set (ix_face_state_person_entity_key), in any
    ``person_state``: ``suggested`` faces included."""
    found = await session.execute(_SET_HAS_FACES, {'p': project_id, 'set': list(person_keys)})
    return bool(found.scalar_one())


async def lock_person_faces(
    session: AsyncSession, project_id: uuid.UUID, person_keys: Sequence[int], limit: int
) -> list[PersonFace]:
    """Lock the first ``limit`` faces of the set (rank 7) and read those still in it."""
    page = await session.execute(
        _PERSON_FACE_PAGE, {'p': project_id, 'set': list(person_keys), 'n': limit}
    )
    keys = [r.face_key for r in page]
    if not keys:
        return []
    locked = [
        r.face_key for r in await session.execute(_LOCK_FACES, {'p': project_id, 'keys': keys})
    ]
    rows = await session.execute(
        _PERSON_FACES, {'p': project_id, 'keys': locked, 'set': list(person_keys)}
    )
    return [
        PersonFace(r.face_key, r.face_id, r.photo_key, r.image_id, tuple(r.bbox), r.person_state)
        for r in rows
    ]


# The claims on the faces (ix_claims_photo, then the face id); with :set, only those naming the set.
_FACE_CLAIMS = text(
    """DELETE FROM claims WHERE project_id = :p AND photo_key = ANY(:photos)
  AND subject_face_id = ANY(:face_ids)
  AND (CAST(:only AS bigint[]) IS NULL OR subject_entity_key = ANY(:only))
RETURNING op_id, subject_entity_key"""
).bindparams(
    bindparam('photos', type_=_KEYS),
    bindparam('face_ids', type_=_UUIDS),
    bindparam('only', type_=_KEYS),
)
_DETACH_EDGES = text(
    """DELETE FROM entity_edges WHERE project_id = :p AND subject_kind = 'face'
  AND subject_key = ANY(:faces) AND entity_key = ANY(:set)"""
).bindparams(bindparam('faces', type_=_KEYS), bindparam('set', type_=_KEYS))
_DELETE_FACES = text(
    'DELETE FROM faces WHERE project_id = :p AND face_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))


def _face_params(project_id: uuid.UUID, faces: Sequence[PersonFace]) -> dict[str, Any]:
    return {
        'p': project_id,
        'photos': sorted({f.photo_key for f in faces}),
        'face_ids': [f.face_id for f in faces],
    }


async def _delete_face_claims(
    session: AsyncSession,
    project_id: uuid.UUID,
    faces: Sequence[PersonFace],
    person_keys: Sequence[int],
    *,
    only_the_set: bool,
    every_operation: bool = False,
) -> int:
    """Delete the claims on the faces (all, or only those naming the set) and the person operations
    of the deleted claims that named the set (``every_operation``: of every deleted claim); the
    operations deleted."""
    gone = await session.execute(
        _FACE_CLAIMS,
        {**_face_params(project_id, faces), 'only': list(person_keys) if only_the_set else None},
    )
    wanted = set(person_keys)
    ops = sorted(
        {
            r.op_id
            for r in gone
            if r.op_id is not None and (every_operation or r.subject_entity_key in wanted)
        }
    )
    if not ops:
        return 0
    result = await session.execute(
        _OPERATIONS_BY_ID, {'p': project_id, 'ops': ops, 'kinds': list(PERSON_OPERATION_KINDS)}
    )
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result


async def delete_faces(
    session: AsyncSession,
    project_id: uuid.UUID,
    faces: Sequence[PersonFace],
    person_keys: Sequence[int],
    *,
    every_operation: bool = False,
) -> int:
    """Erase locked faces: their claims (and the set's operations among them, or with
    ``every_operation`` all person operations of those claims), their explicit entries, then the rows
    (``face_state`` cascades); the operations deleted. The caller deleted their vectors first."""
    if not faces:
        return 0
    operations = await _delete_face_claims(
        session, project_id, faces, person_keys, only_the_set=False, every_operation=every_operation
    )
    keys = sorted(f.face_key for f in faces)
    only_faces = ChunkRows((), (), (), tuple(keys), (), (), (), ())
    await delete_explicit(session, project_id, only_faces, only=FACE_ENTRIES)
    await session.execute(_DELETE_FACES, {'p': project_id, 'keys': keys})
    return operations


async def detach_faces(
    session: AsyncSession,
    project_id: uuid.UUID,
    faces: Sequence[PersonFace],
    person_keys: Sequence[int],
) -> int:
    """Remove what ties locked faces to the set (the claims on them naming it and their person
    operations, the machine edges to it); the operations deleted. The caller refolds the faces
    through the ``face_state`` writer."""
    if not faces:
        return 0
    operations = await _delete_face_claims(
        session, project_id, faces, person_keys, only_the_set=True
    )
    await session.execute(
        _DETACH_EDGES,
        {'p': project_id, 'faces': sorted(f.face_key for f in faces), 'set': list(person_keys)},
    )
    return operations


# The operations of the set's claims (ix_claims_entity), of the kinds whose params may hold a name.
_PERSON_OPERATIONS = text(
    """DELETE FROM label_operations WHERE project_id = :p AND kind = ANY(:kinds)
  AND id IN (SELECT op_id FROM claims WHERE subject_entity_key = ANY(:set) AND op_id IS NOT NULL)"""
).bindparams(bindparam('set', type_=_KEYS), bindparam('kinds', type_=_TEXTS))


# The person operations among the op ids of claims a chunk deleted (the primary key).
_OPERATIONS_BY_ID = text(
    """DELETE FROM label_operations WHERE project_id = :p AND kind = ANY(:kinds) AND id = ANY(:ops)"""
).bindparams(bindparam('ops', type_=_UUIDS), bindparam('kinds', type_=_TEXTS))


async def delete_person_operations(
    session: AsyncSession, project_id: uuid.UUID, person_keys: Sequence[int]
) -> int:
    result = await session.execute(
        _PERSON_OPERATIONS,
        {'p': project_id, 'set': list(person_keys), 'kinds': list(PERSON_OPERATION_KINDS)},
    )
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result


# A rule names a person by its wire id; an id is unique, so its quoted text names nothing else.
_SMART_ALBUMS_NAMING = text(
    """SELECT smart_album_key, rule::text AS rule FROM smart_albums
WHERE project_id = :p AND rule::text LIKE ANY(:patterns)"""
).bindparams(bindparam('patterns', type_=_TEXTS))
_REWRITE_RULES = text(
    """UPDATE smart_albums a SET rule = CAST(u.rule AS jsonb), revision = a.revision + 1,
  updated_at = now()
FROM unnest(:keys, :rules) AS u(key, rule)
WHERE a.project_id = :p AND a.smart_album_key = u.key"""
).bindparams(bindparam('keys', type_=_KEYS), bindparam('rules', type_=_TEXTS))
FORGOTTEN = 'forgotten'


async def forget_in_smart_albums(
    session: AsyncSession, project_id: uuid.UUID, entity_ids: Sequence[uuid.UUID]
) -> int:
    """Replace each id by ``forgotten`` in the rules that name it (a clause that matches nothing);
    the albums changed."""
    quoted = [f'"{i}"' for i in entity_ids]
    if not quoted:
        return 0
    found = await session.execute(
        _SMART_ALBUMS_NAMING, {'p': project_id, 'patterns': [f'%{q}%' for q in quoted]}
    )
    keys, rules = [], []
    for r in found:
        rule = r.rule
        for q in quoted:
            rule = rule.replace(q, f'"{FORGOTTEN}"')
        keys.append(r.smart_album_key)
        rules.append(rule)
    if keys:
        await session.execute(_REWRITE_RULES, {'p': project_id, 'keys': keys, 'rules': rules})
    return len(keys)


_ENTITY_IDS = text(
    'SELECT entity_id FROM entities WHERE project_id = :p AND entity_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))
_DELETE_ENTITIES = text(
    'DELETE FROM entities WHERE project_id = :p AND entity_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))


async def entity_ids(
    session: AsyncSession, project_id: uuid.UUID, entity_keys: Sequence[int]
) -> list[uuid.UUID]:
    rows = await session.execute(_ENTITY_IDS, {'p': project_id, 'keys': sorted(entity_keys)})
    return [r.entity_id for r in rows]


async def delete_entities(
    session: AsyncSession, project_id: uuid.UUID, entity_keys: Sequence[int]
) -> int:
    """The root delete of the set (the caller holds it): ``entity_state``, ``entity_edges``,
    ``membership_state`` and every claim of the entities cascade; the rows deleted."""
    result = await session.execute(_DELETE_ENTITIES, {'p': project_id, 'keys': sorted(entity_keys)})
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
