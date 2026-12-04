"""``print_documents`` and ``print_members`` as the print routes and jobs read and write them; the files a
document's exports make are :mod:`src.db.repos.print_outputs`.

Every function takes a session already inside a project transaction (``project_tx`` or a job's own
session) and never commits. The statements are module constants named after the statement of
``INTERFACE.md`` section 4 they serve; ``tests/db/test_prints_plans.py`` reads each plan as the
application role. A list never selects ``layout`` as a column: a card selects the page count and the
cover photo as expressions of it, and a document is read whole by its wire id only.

* P1 ``LIST_SQL``: ``ix_print_documents_recent``, keyset on ``print_key``; the newest output of each card is
  read as a lateral subquery (P5, the statement of ``print_outputs``).
* P2 ``LOAD_SQL``, ``HEAD_SQL``: ``uq_print_documents_print_id``.
* P3 ``MEMBERS_SQL``: the primary key of ``print_members``.
* P4 ``HOLDING_SQL``: ``ix_print_members_photo``.
* ``CANDIDATES_SQL``: the primary key of ``photo_state`` (the photos of a source by key).

A document is edited against its revision: ``UPDATE ... WHERE revision = :expected`` and the caller tells
a missing document from a stale revision by reading :func:`head` afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

NO_CURSOR: Final = 2**63 - 1
"""The first page of the list: every ``print_key`` is below it."""


@dataclass(frozen=True)
class DocumentRow:
    """A document as the routes and jobs read it: the stored ``layout`` included."""

    print_key: int
    print_id: str
    kind: str
    title: str
    source_kind: str
    source_entity_key: int | None
    source_body: dict[str, Any]
    profile_id: str
    page_size_id: str
    options: dict[str, Any]
    layout: dict[str, Any]
    revision: int
    state: str
    n_photos: int
    created_at: dt.datetime
    updated_at: dt.datetime


@dataclass(frozen=True)
class DocumentHead:
    """What an edit, an export or a delete needs of a document, without its ``layout``."""

    print_key: int
    kind: str
    state: str
    revision: int
    n_photos: int
    title: str


@dataclass(frozen=True)
class CardRow:
    """One document of the list: the page count and the cover photo are read out of the layout."""

    print_key: int
    print_id: str
    kind: str
    title: str
    state: str
    page_count: int
    cover_photo_key: int | None
    output_status: str | None
    created_at: dt.datetime
    updated_at: dt.datetime
    n_photos: int
    output_file_deleted_at: dt.datetime | None
    """When the newest output's file was swept; null while it is stored (and when there is no output)."""
    profile_id: str
    page_size_id: str


@dataclass(frozen=True)
class CandidateRow:
    """A photo that could fill a slot: the keyset position is (``taken_local``, ``photo_key``)."""

    photo_key: int
    taken_local: dt.datetime


_INSERT_SQL = text(
    'INSERT INTO print_documents (project_id, print_id, kind, title, source_kind, source_entity_key, source_body, '
    'profile_id, page_size_id, options, layout, state, job_id, n_photos) VALUES (:project, :print_id, :kind, :title, '
    ':source_kind, :source_entity_key, CAST(:source_body AS jsonb), :profile_id, :page_size_id, '
    "CAST(:options AS jsonb), '{}'::jsonb, 'laying_out', :job_id, 0) RETURNING print_key"
)
"""An insert: no index is read."""

_COLUMNS = (
    'print_key, print_id, kind, title, source_kind, source_entity_key, source_body, profile_id, '
    'page_size_id, options, layout, revision, state, n_photos, created_at, updated_at'
)
LOAD_SQL = text(
    f'SELECT {_COLUMNS} FROM print_documents '  # nosec B608  constant column list
    'WHERE project_id = :project AND print_id = :print_id'
)
"""P2, one document by wire id: the unique index ``uq_print_documents_print_id``."""

HEAD_SQL = text(
    'SELECT print_key, kind, state, revision, n_photos, title FROM print_documents '
    'WHERE project_id = :project AND print_id = :print_id'
)
"""P2 without the layout."""

LIST_SQL = text(
    'SELECT d.print_key, d.print_id, d.kind, d.title, d.state, d.created_at, d.updated_at, '
    "COALESCE(jsonb_array_length(d.layout -> 'pages'), 0) AS page_count, "
    "CAST(d.layout ->> 'cover_photo_key' AS bigint) AS cover_photo_key, o.status AS output_status, "
    'd.n_photos, o.file_deleted_at AS output_file_deleted_at, d.profile_id, d.page_size_id '
    'FROM print_documents d LEFT JOIN LATERAL ('
    'SELECT x.status, x.file_deleted_at FROM print_outputs x WHERE x.print_key = d.print_key '
    'ORDER BY x.output_key DESC LIMIT 1) o ON TRUE '
    'WHERE d.project_id = :project AND d.print_key < :after ORDER BY d.print_key DESC LIMIT :limit'
)
"""P1, the list of documents, newest first: ``ix_print_documents_recent`` (``project_id``, ``print_key DESC``),
then P5 for each of the at most ``limit`` rows."""

MEMBERS_SQL = text(
    'SELECT print_key, photo_key FROM print_members '
    'WHERE project_id = :project AND print_key = ANY(CAST(:keys AS bigint[]))'
)
"""P3, the members of a set of documents: the primary key of ``print_members``."""

HOLDING_SQL = text(
    'SELECT DISTINCT print_key FROM print_members '
    'WHERE project_id = :project AND photo_key = ANY(CAST(:photos AS bigint[]))'
)
"""P4, the documents that hold any of a set of photos: ``ix_print_members_photo``."""

_DROP_MEMBERS_SQL = text('DELETE FROM print_members WHERE print_key = :key')
_ADD_MEMBERS_SQL = text(
    'INSERT INTO print_members (print_key, photo_key, project_id) '
    'SELECT :key, k, :project FROM unnest(CAST(:photos AS bigint[])) AS t(k)'
)
_FINISH_SQL = text(
    "UPDATE print_documents SET layout = CAST(:layout AS jsonb), n_photos = :n, state = 'draft', "
    "title = CASE WHEN title = '' THEN :title ELSE title END, "
    'revision = revision + 1, updated_at = now() '
    "WHERE print_key = :key AND state = 'laying_out' RETURNING revision"
)
"""The layout job's result: only a document still waiting for it takes it. The primary key."""

_FAIL_SQL = text(
    "UPDATE print_documents SET state = CASE WHEN n_photos > 0 THEN 'draft' ELSE 'failed' END, "
    'layout = CASE WHEN n_photos > 0 THEN layout ELSE CAST(:layout AS jsonb) END, updated_at = now() '
    "WHERE print_key = :key AND state = 'laying_out'"
)
"""A layout job that did not finish: a document that has a layout keeps it (and is a draft again); one that never
had one is ``failed`` with the refusal in its ``layout``. The primary key."""

_RELAYOUT_SQL = text(
    "UPDATE print_documents SET state = 'laying_out', job_id = :job, updated_at = now() "
    "WHERE print_key = :key AND state IN ('draft', 'failed') RETURNING print_key"
)
_EDIT_SQL = text(
    'UPDATE print_documents SET layout = CAST(:layout AS jsonb), n_photos = :n, '
    'title = COALESCE(:title, title), revision = revision + 1, updated_at = now() '
    "WHERE project_id = :project AND print_id = :print_id AND revision = :expected AND state = 'draft' "
    'RETURNING print_key, revision'
)
"""An edit against its revision (``uq_print_documents_print_id``): no row is changed when the revision is behind."""

_DELETE_SQL = text(
    'DELETE FROM print_documents WHERE project_id = :project AND print_id = :print_id RETURNING print_key'
)

CANDIDATES_SQL_HEAD = (
    'SELECT s.photo_key, s.taken_local FROM photo_state s '
    'WHERE s.project_id = :project AND s.photo_key = ANY(CAST(:keys AS bigint[])) '
    "AND s.photo_key <> ALL(CAST(:skip AS bigint[])) AND s.media_kind = 'photo'"
)
CANDIDATES_SQL_TAIL = (
    ' AND (CAST(:after_taken AS timestamp) IS NULL '
    'OR (s.taken_local, s.photo_key) < (CAST(:after_taken AS timestamp), :after_key)) '
    'ORDER BY s.taken_local DESC, s.photo_key DESC LIMIT :limit'
)


def candidates_sql(where: Sequence[str]) -> str:
    """The candidate page over the photos of a source by key, under the eligibility conjuncts ``where``
    (over ``photo_state s``): the primary key of ``photo_state``, then the keyset order of the memories'
    candidates (``taken_local`` and ``photo_key`` descending)."""
    conjuncts = ''.join(f' AND {w}' for w in where)
    return f'{CANDIDATES_SQL_HEAD}{conjuncts}{CANDIDATES_SQL_TAIL}'


def _document(row: Any) -> DocumentRow:
    return DocumentRow(
        print_key=row.print_key,
        print_id=str(row.print_id),
        kind=row.kind,
        title=row.title,
        source_kind=row.source_kind,
        source_entity_key=row.source_entity_key,
        source_body=row.source_body,
        profile_id=row.profile_id,
        page_size_id=row.page_size_id,
        options=row.options,
        layout=row.layout,
        revision=row.revision,
        state=row.state,
        n_photos=row.n_photos,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


async def insert_document(
    session: AsyncSession,
    project: uuid.UUID,
    print_id: uuid.UUID,
    *,
    kind: str,
    title: str,
    source_kind: str,
    source_entity_key: int | None,
    source_body: str,
    profile_id: str,
    page_size_id: str,
    options: str,
    job_id: uuid.UUID,
) -> int:
    """A document waiting for its layout job, under the wire id the job's parameters name: its ``print_key``.
    ``source_body`` and ``options`` are JSON text; ``source_entity_key`` is the memory or album, which may be
    ``None`` (a range, a selection)."""
    row = (
        await session.execute(
            _INSERT_SQL,
            {
                'project': project,
                'print_id': print_id,
                'kind': kind,
                'title': title,
                'source_kind': source_kind,
                'source_entity_key': source_entity_key,
                'source_body': source_body,
                'profile_id': profile_id,
                'page_size_id': page_size_id,
                'options': options,
                'job_id': job_id,
            },
        )
    ).one()
    return int(row.print_key)


async def load_document(
    session: AsyncSession, project: uuid.UUID, print_id: uuid.UUID
) -> DocumentRow | None:
    """P2: the document of the wire id with its layout, or ``None`` for another library's or none."""
    row = (
        await session.execute(LOAD_SQL, {'project': project, 'print_id': print_id})
    ).one_or_none()
    return None if row is None else _document(row)


async def head(
    session: AsyncSession, project: uuid.UUID, print_id: uuid.UUID
) -> DocumentHead | None:
    """P2 without the layout: what an edit, a relayout or a delete checks first."""
    row = (
        await session.execute(HEAD_SQL, {'project': project, 'print_id': print_id})
    ).one_or_none()
    return None if row is None else DocumentHead(*row)


async def list_page(
    session: AsyncSession, project: uuid.UUID, after: int | None, limit: int
) -> list[CardRow]:
    """P1: up to ``limit`` documents newest first, those with a ``print_key`` below ``after``."""
    rows = await session.execute(
        LIST_SQL,
        {'project': project, 'after': NO_CURSOR if after is None else after, 'limit': limit},
    )
    return [
        CardRow(
            r.print_key, str(r.print_id), r.kind, r.title, r.state, r.page_count,
            r.cover_photo_key, r.output_status, r.created_at, r.updated_at, r.n_photos,
            r.output_file_deleted_at, r.profile_id, r.page_size_id,
        )
        for r in rows
    ]  # fmt: skip


async def members_of(
    session: AsyncSession, project: uuid.UUID, print_keys: Sequence[int]
) -> dict[int, set[int]]:
    """P3: ``print_key -> photo keys`` of the documents (a document with none is absent)."""
    if not print_keys:
        return {}
    found: dict[int, set[int]] = {}
    rows = await session.execute(MEMBERS_SQL, {'project': project, 'keys': sorted(set(print_keys))})
    for r in rows:
        found.setdefault(r.print_key, set()).add(r.photo_key)
    return found


async def documents_holding(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """P4: the ``print_key`` of every document that holds any of the photos."""
    if not photo_keys:
        return []
    rows = await session.execute(
        HOLDING_SQL, {'project': project, 'photos': sorted(set(photo_keys))}
    )
    return sorted(r.print_key for r in rows)


async def replace_members(
    session: AsyncSession, project: uuid.UUID, print_key: int, photo_keys: Sequence[int]
) -> int:
    """The photos the document holds, as one set; the count. A job that starts again writes the same set."""
    distinct = sorted(set(photo_keys))
    await session.execute(_DROP_MEMBERS_SQL, {'key': print_key})
    if distinct:
        await session.execute(
            _ADD_MEMBERS_SQL, {'key': print_key, 'project': project, 'photos': distinct}
        )
    return len(distinct)


async def finish_layout(
    session: AsyncSession, print_key: int, *, layout: str, n_photos: int, title: str
) -> int | None:
    """The layout job's result (``layout`` is JSON text): ``laying_out`` becomes ``draft`` at the next revision.
    A document made with no title of its own takes ``title`` (the source's). ``None`` when the document is gone
    or is no longer waiting for a layout."""
    row = (
        await session.execute(
            _FINISH_SQL, {'key': print_key, 'layout': layout, 'n': n_photos, 'title': title}
        )
    ).one_or_none()
    return None if row is None else int(row.revision)


async def fail_layout(session: AsyncSession, print_key: int, *, refusal_layout: str) -> None:
    """A layout job that ended without a layout: see ``_FAIL_SQL``. ``refusal_layout`` is JSON text."""
    await session.execute(_FAIL_SQL, {'key': print_key, 'layout': refusal_layout})


async def start_relayout(session: AsyncSession, print_key: int, job_id: uuid.UUID) -> bool:
    """A ``draft`` (or a ``failed`` one, which this retries) becomes ``laying_out`` for ``job_id``; ``False``
    when the document is already being laid out or is gone."""
    row = await session.execute(_RELAYOUT_SQL, {'key': print_key, 'job': job_id})
    return row.first() is not None


async def edit_document(
    session: AsyncSession,
    project: uuid.UUID,
    print_id: uuid.UUID,
    *,
    expected_revision: int,
    layout: str,
    n_photos: int,
    title: str | None,
) -> tuple[int, int] | None:
    """The edit of a draft against ``expected_revision``: ``(print_key, new revision)``, or ``None`` when no
    draft of the library has that revision. ``layout`` is JSON text."""
    row = (
        await session.execute(
            _EDIT_SQL,
            {
                'project': project,
                'print_id': print_id,
                'expected': expected_revision,
                'layout': layout,
                'n': n_photos,
                'title': title,
            },
        )
    ).one_or_none()
    return None if row is None else (int(row.print_key), int(row.revision))


async def delete_document(
    session: AsyncSession, project: uuid.UUID, print_id: uuid.UUID
) -> int | None:
    """Delete the document (its members and outputs cascade): its ``print_key``, or ``None`` when none."""
    row = (
        await session.execute(_DELETE_SQL, {'project': project, 'print_id': print_id})
    ).one_or_none()
    return None if row is None else int(row.print_key)


async def candidate_page(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    skip: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[CandidateRow]:
    """A page of the photos among ``keys`` that are not in ``skip`` and pass ``where`` (the rule of a photo a
    person chose), newest first after a keyset position."""
    if not keys:
        return []
    rows = await session.execute(
        text(candidates_sql(where)),
        {
            **params,
            'project': project,
            'keys': sorted(set(keys)),
            'skip': sorted(set(skip)),
            'after_taken': None if after is None else after[0],
            'after_key': 0 if after is None else after[1],
            'limit': limit,
        },
    )
    return [CandidateRow(int(r.photo_key), r.taken_local) for r in rows]
