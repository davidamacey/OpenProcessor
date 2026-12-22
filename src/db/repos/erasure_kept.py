"""What an erasure leaves whole, read without writing (lane ER-b, chapter 9 FX3b).

The copies of erased library photos that a trained model of their own project saw (the empty-trash
dialog's counts, and the clean-up merge's ``model_used`` skip), and the folder originals another photo
row of the deployment still names (quarantine leaves them in place). Every statement here reads across
projects, so each runs inside a deployment-wide transaction (``src.services.erasure``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())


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


# The library photos among :keys whose copy (at any depth of the walk above) a trained model of its own
# project saw: the clean-up merge's "model_used" skip. The walk carries the seed photo as ``root``.
_KEPT_ROOTS_OF_KEYS = text(
    f"""WITH RECURSIVE seed AS (
  SELECT photo_key, image_id FROM photos WHERE project_id = :p AND photo_key = ANY(:keys)),
walk AS (
  SELECT sd.photo_key AS root, {_COPY_COLUMNS}
    FROM seed sd JOIN photo_provenance pv ON pv.origin_image_id = sd.image_id
    JOIN photos ph ON ph.photo_key = pv.photo_key
    JOIN projects pr ON pr.id = pv.project_id
   WHERE pv.kind = 'combine' AND pv.origin_project_slug = (SELECT slug FROM projects WHERE id = :p)
  UNION
  SELECT w.root, {_COPY_COLUMNS}
    FROM walk w
    JOIN photo_provenance pv ON pv.origin_project_slug = w.slug AND pv.origin_image_id = w.image_id
    JOIN photos ph ON ph.photo_key = pv.photo_key
    JOIN projects pr ON pr.id = pv.project_id
   WHERE pv.kind = 'combine' AND w.made_by_combine AND NOT w.protected
)
SELECT DISTINCT root FROM walk WHERE made_by_combine AND protected"""  # nosec B608  constants
).bindparams(bindparam('keys', type_=_KEYS))


async def kept_roots_of_keys(
    session: AsyncSession, project_id: uuid.UUID, keys: Sequence[int]
) -> set[int]:
    """The photos among ``keys`` of the project with a copy a trained model of its project saw: one
    read-only statement (run in a deployment-wide transaction)."""
    if not keys:
        return set()
    rows = await session.execute(_KEPT_ROOTS_OF_KEYS, {'p': project_id, 'keys': sorted(set(keys))})
    return {int(k) for k in rows.scalars()}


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
# project: as a photo or as a member file of one. Per project row, one probe of ix_photos_storage_key and
# one of ix_photo_files_storage_key, their leading column bound by the lateral join; run inside the
# runner's deployment transaction.
_SOURCE_KEYS_HELD = text(
    """SELECT DISTINCT h.storage_key FROM projects pr
  CROSS JOIN LATERAL (SELECT ph.storage_key FROM photos ph
                       WHERE ph.project_id = pr.id AND ph.storage_key = ANY(:keys)
                      UNION ALL SELECT f.storage_key FROM photo_files f
                       WHERE f.project_id = pr.id AND f.storage_key = ANY(:keys)) h"""
).bindparams(bindparam('keys', type_=ARRAY(Text())))


async def source_keys_held(session: AsyncSession, storage_keys: Sequence[str]) -> set[str]:
    """The keys among ``storage_keys`` that some photo or member-file row of any project still names."""
    if not storage_keys:
        return set()
    rows = await session.execute(_SOURCE_KEYS_HELD, {'keys': sorted(set(storage_keys))})
    return set(rows.scalars())
