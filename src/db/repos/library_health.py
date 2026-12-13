"""The statements of the health report: the findings table, the photos the nightly check walks and the ingest
records the scan's findings step reads.

Every function takes a session already inside the project's transaction and never commits. Each statement
is a module constant so the plan test reads the very text the code sends; the index each one uses:

* ``H1_NEXT_TO_CHECK_SQL``, ``H1_CHECKED_SINCE_SQL``: the next photos to check, never-checked first (a photo
  under a folder that is not connected is left out by key prefix), and how many were checked lately:
  ``ix_photos_checked``.
* ``H2_OPEN_SQL``, ``H2B_CLOSED_SQL``: the open findings and the dismissed or resolved ones, newest first, by
  keyset on ``finding_key``: ``ix_library_health_open`` and ``ix_library_health_closed`` (partial). ``closed``
  asks for all of them, so it is two ordered reads merged.
* ``H3_UPSERT_SQL``, the resolve statements and ``H3_OPEN_PATHS_SQL`` (the open findings of one kind):
  ``uq_library_health_findings_target`` (project, kind, ...).
* ``H3_UPSERT_IF_CURRENT_SQL`` and ``H1_MARK_CHECKED_IF_CURRENT_SQL``: the same two writes for the photos whose
  ``content_sha256`` still equals the hash the batch read, so a refresh that committed in between is not undone
  by a stale finding: ``pk_photos`` for each photo (the batch's keys), then ``uq_library_health_findings_target``.
* ``H4_UPLOADED_SQL``: the photos whose original the product kept, by ``photo_key``: ``ix_photos_project_photo``.
* ``H5_INGEST_KNOWN_SQL``: the folder files an ingest source has a row for: ``pk_ingest_source_files``.

``ON CONFLICT`` with an index expression as its target is PostgreSQL 18, INSERT, "conflict_target"
(https://www.postgresql.org/docs/18/sql-insert.html); ``starts_with`` is a string function, a byte-wise prefix test
that no collation can bend (https://www.postgresql.org/docs/18/functions-string.html).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

COUNT_CAP: Final = 10_000
"""A list's total stops here (the storage design's rule); the count reads one row more to know it was capped."""
FIRST_PAGE: Final = 2**63 - 1
"""``finding_key`` bound of the first page: every key is below it."""


H1_NEXT_TO_CHECK_SQL = text(
    'SELECT photo_key, storage_key, content_sha256, source_identifier FROM photos '
    'WHERE project_id = :project AND photo_key <> ALL(CAST(:skip AS bigint[])) '
    'AND NOT EXISTS (SELECT 1 FROM unnest(CAST(:away AS text[])) a(prefix) '
    'WHERE starts_with(storage_key, a.prefix)) '
    'ORDER BY checked_at ASC NULLS FIRST, photo_key LIMIT :n'
)
H1_MARK_CHECKED_IF_CURRENT_SQL = text(
    'UPDATE photos p SET checked_at = now() '
    'FROM unnest(CAST(:keys AS bigint[]), CAST(:hashes AS bytea[])) AS e(photo_key, sha) '
    'WHERE p.project_id = :project AND p.photo_key = e.photo_key '
    'AND p.content_sha256 IS NOT DISTINCT FROM e.sha'
)
H1_COUNT_SQL = text('SELECT count(*)::bigint FROM photos WHERE project_id = :project')
H1_MARK_CHECKED_SQL = text(
    'UPDATE photos SET checked_at = now() '
    'WHERE project_id = :project AND photo_key = ANY(CAST(:keys AS bigint[]))'
)
H1_CHECKED_SINCE_SQL = text(
    'SELECT count(*)::bigint FROM photos WHERE project_id = :project AND checked_at >= :since'
)
H2_OPEN_SQL = text(
    'SELECT u.*, p.image_id FROM (SELECT finding_key, kind, photo_key, path, detail, found_at, '
    'dismissed_at, resolved_at FROM library_health_findings '
    'WHERE project_id = :project AND dismissed_at IS NULL AND resolved_at IS NULL '
    'AND finding_key < :after '
    'ORDER BY finding_key DESC LIMIT :n) u LEFT JOIN photos p ON p.photo_key = u.photo_key '
    'ORDER BY u.finding_key DESC'
)
H2B_CLOSED_SQL = text(
    'SELECT u.*, p.image_id FROM ('
    'SELECT * FROM (SELECT finding_key, kind, photo_key, path, detail, found_at, '
    'dismissed_at, resolved_at FROM library_health_findings '
    'WHERE project_id = :project AND dismissed_at IS NULL AND resolved_at IS NULL '
    'AND finding_key < :after '
    'ORDER BY finding_key DESC LIMIT :n) o '
    'UNION ALL '
    'SELECT * FROM (SELECT finding_key, kind, photo_key, path, detail, found_at, '
    'dismissed_at, resolved_at FROM library_health_findings '
    'WHERE project_id = :project AND (dismissed_at IS NOT NULL OR resolved_at IS NOT NULL) '
    'AND finding_key < :after '
    'ORDER BY finding_key DESC LIMIT :n) c '
    'ORDER BY finding_key DESC LIMIT :n) u LEFT JOIN photos p ON p.photo_key = u.photo_key '
    'ORDER BY u.finding_key DESC'
)
H2_COUNT_OPEN_SQL = text(
    'SELECT count(*)::bigint FROM (SELECT 1 FROM library_health_findings '
    'WHERE project_id = :project AND dismissed_at IS NULL AND resolved_at IS NULL LIMIT :cap) c'
)
H2_COUNT_CLOSED_SQL = text(
    'SELECT count(*)::bigint FROM (SELECT 1 FROM library_health_findings '
    'WHERE project_id = :project AND (dismissed_at IS NOT NULL OR resolved_at IS NOT NULL) '
    'LIMIT :cap) c'
)
H2_DISMISS_SQL = text(
    'UPDATE library_health_findings SET dismissed_at = '
    'CASE WHEN :dismissed THEN COALESCE(dismissed_at, now()) END '
    'WHERE project_id = :project AND finding_key = :key RETURNING finding_key'
)
# upsert kept as written: found_at and the dismissal follow resolved_at, and the conflict target is an expression index
H3_UPSERT_SQL = text(
    'INSERT INTO library_health_findings AS f (project_id, job_id, kind, photo_key, path, detail) '
    'SELECT CAST(:project AS uuid), CAST(:job AS uuid), u.kind, u.photo_key, u.path, CAST(u.detail AS jsonb) '
    'FROM unnest(CAST(:kinds AS text[]), CAST(:photo_keys AS bigint[]), CAST(:paths AS text[]), '
    'CAST(:details AS text[])) AS u(kind, photo_key, path, detail) '
    "ON CONFLICT (project_id, kind, (coalesce(photo_key, 0)), (coalesce(path, ''))) DO UPDATE SET "
    'job_id = EXCLUDED.job_id, detail = EXCLUDED.detail, '
    'found_at = CASE WHEN f.resolved_at IS NULL THEN f.found_at ELSE now() END, '
    'dismissed_at = CASE WHEN f.resolved_at IS NULL THEN f.dismissed_at END, '
    'resolved_at = NULL'
)
# The photos are locked inside the WITH query (a locking clause does not reach a WITH query from outside,
# https://www.postgresql.org/docs/18/sql-select.html, "The Locking Clause"): a refresh that is changing a photo
# is waited for, and one that committed after this statement's snapshot makes the row fail the hash test again
# (READ COMMITTED re-checks a locked row), so the finding of the old bytes is never written over the refresh.
# A photo stored without a hash (NULL) is compared with ``IS NOT DISTINCT FROM``; the rows are locked in key order,
# the order a refresh locks them in.
# upsert kept as written: found_at and the dismissal follow resolved_at, and the conflict target is an expression index
H3_UPSERT_IF_CURRENT_SQL = text(
    'WITH held AS (SELECT p.photo_key FROM photos p '
    'JOIN unnest(CAST(:exp_keys AS bigint[]), CAST(:exp_hashes AS bytea[])) AS e(photo_key, sha) '
    'ON e.photo_key = p.photo_key '
    'WHERE p.project_id = :project AND p.content_sha256 IS NOT DISTINCT FROM e.sha '
    'ORDER BY p.photo_key FOR SHARE OF p) '
    'INSERT INTO library_health_findings AS f (project_id, job_id, kind, photo_key, path, detail) '
    'SELECT CAST(:project AS uuid), CAST(:job AS uuid), u.kind, u.photo_key, u.path, CAST(u.detail AS jsonb) '
    'FROM unnest(CAST(:kinds AS text[]), CAST(:photo_keys AS bigint[]), CAST(:paths AS text[]), '
    'CAST(:details AS text[])) AS u(kind, photo_key, path, detail) '
    'JOIN held c ON c.photo_key = u.photo_key '
    "ON CONFLICT (project_id, kind, (coalesce(photo_key, 0)), (coalesce(path, ''))) DO UPDATE SET "
    'job_id = EXCLUDED.job_id, detail = EXCLUDED.detail, '
    'found_at = CASE WHEN f.resolved_at IS NULL THEN f.found_at ELSE now() END, '
    'dismissed_at = CASE WHEN f.resolved_at IS NULL THEN f.dismissed_at END, '
    'resolved_at = NULL'
)
H3_RESOLVE_UNSEEN_SQL = text(
    'UPDATE library_health_findings SET resolved_at = now() '
    'WHERE project_id = :project AND kind = :kind AND resolved_at IS NULL '
    'AND starts_with(path, :prefix) AND job_id IS DISTINCT FROM CAST(:job AS uuid)'
)
H3_RESOLVE_PHOTOS_SQL = text(
    'UPDATE library_health_findings SET resolved_at = now() '
    'WHERE project_id = :project AND kind = ANY(CAST(:kinds AS text[])) '
    'AND photo_key = ANY(CAST(:keys AS bigint[])) AND resolved_at IS NULL'
)
H3_RESOLVE_PATHS_SQL = text(
    'UPDATE library_health_findings SET resolved_at = now() '
    'WHERE project_id = :project AND kind = :kind AND resolved_at IS NULL '
    'AND path = ANY(CAST(:paths AS text[]))'
)
H3_OPEN_PATHS_SQL = text(
    'SELECT path FROM library_health_findings '
    'WHERE project_id = :project AND kind = :kind AND resolved_at IS NULL ORDER BY path'
)
H4_UPLOADED_SQL = text(
    'SELECT photo_key, storage_key, source_identifier FROM photos '
    "WHERE project_id = :project AND photo_key > :after AND starts_with(storage_key, 'store/') "
    'ORDER BY photo_key LIMIT :n'
)
H5_INGEST_KNOWN_SQL = text(
    'SELECT file_key FROM ingest_source_files '
    'WHERE source_id = CAST(:source AS uuid) AND file_key = ANY(CAST(:keys AS text[]))'
)


@dataclass(frozen=True)
class NewFinding:
    """A finding to record. ``detail`` holds names and short hashes only (the sentence is made at read)."""

    kind: str
    path: str | None = None
    photo_key: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FindingRow:
    """A finding as a page serves it; ``image_id`` is the photo's wire uuid (``None``: no photo)."""

    finding_key: int
    kind: str
    photo_key: int | None
    path: str | None
    detail: dict[str, Any]
    found_at: dt.datetime
    dismissed_at: dt.datetime | None
    resolved_at: dt.datetime | None
    image_id: uuid.UUID | None


@dataclass(frozen=True)
class CheckPhoto:
    """A photo the nightly check reads: its key in the store or on a folder and the hash it was stored with."""

    photo_key: int
    storage_key: str
    content_sha256: bytes | None
    source_identifier: str | None


@dataclass(frozen=True)
class UploadedPhoto:
    photo_key: int
    storage_key: str
    source_identifier: str | None


def _unique(findings: Sequence[NewFinding]) -> list[NewFinding]:
    """One finding per (kind, photo, path), the last one given."""
    return list({(f.kind, f.photo_key or 0, f.path or ''): f for f in findings}.values())


def _columns(rows: Sequence[NewFinding]) -> dict[str, Any]:
    return {
        'kinds': [f.kind for f in rows],
        'photo_keys': [f.photo_key for f in rows],
        'paths': [f.path for f in rows],
        'details': [json.dumps(f.detail, sort_keys=True) for f in rows],
    }


async def upsert_findings(
    session: AsyncSession,
    project: uuid.UUID,
    job_id: uuid.UUID | None,
    findings: Sequence[NewFinding],
) -> int:
    """Record the findings. A finding the table already holds (same kind, photo and path) is kept, stamped with
    this job so :func:`resolve_unseen` can tell it was seen again; one a later run had marked resolved is
    opened again as new. The number of rows written."""
    rows = _unique(findings)
    if not rows:
        return 0
    result = await session.execute(
        H3_UPSERT_SQL, {'project': project, 'job': job_id, **_columns(rows)}
    )
    return rows_affected(result)


async def upsert_findings_if_current(
    session: AsyncSession,
    project: uuid.UUID,
    job_id: uuid.UUID | None,
    findings: Sequence[NewFinding],
    expected: Mapping[int, bytes | None],
) -> int:
    """:func:`upsert_findings` for the findings of photos whose ``content_sha256`` still equals the hash in
    ``expected`` (``{photo_key: hash the batch read}``). A finding about a photo that is not in ``expected`` (or none
    at all) is not written, and neither is one about a photo a refresh changed since the read: the next run looks at
    it again. One statement; the number of rows written."""
    rows = [f for f in _unique(findings) if f.photo_key in expected]
    if not rows:
        return 0
    keys = sorted({f.photo_key for f in rows if f.photo_key is not None})
    result = await session.execute(
        H3_UPSERT_IF_CURRENT_SQL,
        {
            'project': project,
            'job': job_id,
            'exp_keys': keys,
            'exp_hashes': [expected[k] for k in keys],
            **_columns(rows),
        },
    )
    return rows_affected(result)


async def resolve_unseen(
    session: AsyncSession, project: uuid.UUID, kind: str, prefix: str, job_id: uuid.UUID | None
) -> int:
    """Mark resolved the open findings of ``kind`` whose path starts with ``prefix`` that ``job_id`` did not
    see again (a person's ``dismissed_at`` is a different fact and stays)."""
    result = await session.execute(
        H3_RESOLVE_UNSEEN_SQL, {'project': project, 'kind': kind, 'prefix': prefix, 'job': job_id}
    )
    return rows_affected(result)


async def resolve_for_photos(
    session: AsyncSession, project: uuid.UUID, kinds: Sequence[str], photo_keys: Sequence[int]
) -> int:
    """Mark resolved the open findings of these kinds about these photos."""
    if not photo_keys:
        return 0
    result = await session.execute(
        H3_RESOLVE_PHOTOS_SQL,
        {'project': project, 'kinds': list(kinds), 'keys': sorted(photo_keys)},
    )
    return rows_affected(result)


async def resolve_paths(
    session: AsyncSession, project: uuid.UUID, kind: str, paths: Sequence[str]
) -> int:
    """Mark resolved the open findings of ``kind`` at exactly these paths."""
    if not paths:
        return 0
    result = await session.execute(
        H3_RESOLVE_PATHS_SQL, {'project': project, 'kind': kind, 'paths': sorted(paths)}
    )
    return rows_affected(result)


async def open_paths(session: AsyncSession, project: uuid.UUID, kind: str) -> list[str]:
    """The paths of the open (not resolved) findings of ``kind``; a dismissed one is still open here."""
    rows = await session.execute(H3_OPEN_PATHS_SQL, {'project': project, 'kind': kind})
    return [r.path for r in rows]


def _row(r: Any) -> FindingRow:
    return FindingRow(
        r.finding_key, r.kind, r.photo_key, r.path, dict(r.detail or {}), r.found_at,
        r.dismissed_at, r.resolved_at, r.image_id,
    )  # fmt: skip


async def findings_page(
    session: AsyncSession, project: uuid.UUID, *, everything: bool, after: int | None, limit: int
) -> list[FindingRow]:
    """Up to ``limit`` findings below ``after`` (``None``: the first page), newest first: the open ones, or with
    ``everything`` the open, dismissed and resolved ones together."""
    statement = H2B_CLOSED_SQL if everything else H2_OPEN_SQL
    rows = await session.execute(
        statement,
        {'project': project, 'after': FIRST_PAGE if after is None else after, 'n': limit},
    )
    return [_row(r) for r in rows]


async def count_findings(
    session: AsyncSession, project: uuid.UUID, *, closed: bool
) -> tuple[int, bool]:
    """How many open (or closed) findings there are, stopping at :data:`COUNT_CAP`; and whether it stopped."""
    statement = H2_COUNT_CLOSED_SQL if closed else H2_COUNT_OPEN_SQL
    found = int(
        (await session.execute(statement, {'project': project, 'cap': COUNT_CAP + 1})).scalar_one()
    )
    return min(found, COUNT_CAP), found > COUNT_CAP


async def set_dismissed(
    session: AsyncSession, project: uuid.UUID, finding_key: int, dismissed: bool
) -> bool:
    """Hide a finding (or show it again); ``False`` when the project has no such finding."""
    found = await session.execute(
        H2_DISMISS_SQL, {'project': project, 'key': finding_key, 'dismissed': dismissed}
    )
    return found.first() is not None


async def photo_count(session: AsyncSession, project: uuid.UUID) -> int:
    return int((await session.execute(H1_COUNT_SQL, {'project': project})).scalar_one())


async def checked_since(session: AsyncSession, project: uuid.UUID, since: dt.datetime) -> int:
    """How many photos were checked at or after ``since`` (``ix_photos_checked`` range)."""
    found = await session.execute(H1_CHECKED_SINCE_SQL, {'project': project, 'since': since})
    return int(found.scalar_one())


async def next_to_check(
    session: AsyncSession,
    project: uuid.UUID,
    skip: Sequence[int],
    limit: int,
    *,
    away: Sequence[str] = (),
) -> list[CheckPhoto]:
    """The photos checked longest ago (never-checked first), leaving out ``skip`` and every photo whose
    storage key starts with one of the ``away`` prefixes (folders that are not connected)."""
    rows = await session.execute(
        H1_NEXT_TO_CHECK_SQL,
        {'project': project, 'skip': sorted(skip), 'n': limit, 'away': list(away)},
    )
    return [
        CheckPhoto(r.photo_key, r.storage_key, r.content_sha256, r.source_identifier) for r in rows
    ]


async def mark_checked(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> None:
    if photo_keys:
        await session.execute(H1_MARK_CHECKED_SQL, {'project': project, 'keys': sorted(photo_keys)})


async def mark_checked_if_current(
    session: AsyncSession, project: uuid.UUID, expected: Mapping[int, bytes | None]
) -> int:
    """:func:`mark_checked` for the photos whose ``content_sha256`` still equals the hash in ``expected``: a photo a
    refresh changed since the batch read it keeps its never-checked place and is checked in the next run. One
    statement; the number of photos stamped."""
    if not expected:
        return 0
    keys = sorted(expected)
    result = await session.execute(
        H1_MARK_CHECKED_IF_CURRENT_SQL,
        {'project': project, 'keys': keys, 'hashes': [expected[k] for k in keys]},
    )
    return rows_affected(result)


async def uploaded_page(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[UploadedPhoto]:
    """The photos whose original the product kept, by ``photo_key`` after ``after``."""
    rows = await session.execute(H4_UPLOADED_SQL, {'project': project, 'after': after, 'n': limit})
    return [UploadedPhoto(r.photo_key, r.storage_key, r.source_identifier) for r in rows]


async def ingest_known(session: AsyncSession, source_id: str, file_keys: Sequence[str]) -> set[str]:
    """The ``file_key`` values among ``file_keys`` that the ingest source has a row for."""
    if not file_keys:
        return set()
    rows = await session.execute(
        H5_INGEST_KNOWN_SQL, {'source': source_id, 'keys': list(file_keys)}
    )
    return {r.file_key for r in rows}
