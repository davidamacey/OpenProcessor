"""Grow a bench library to millions of photo rows by replicating a real library's rows (bench only).

A latency budget at 5 million photos needs 5 million rows; a real library of that size does not exist
for a public test. This copies the rows of a SOURCE library (a normal ingest of lane L-S0's set) into a
separate TARGET bench library ``--copies`` times: the photo rows (new content ids, new imohash, no
SHA-256), their ``photo_state``, ``photo_capture``, ``photo_places``, ``photo_search`` and photo
``membership_state`` rows, and the still-photo faces with their ``face_state`` and, where the target already has
the same space, their face and frame vectors. Copy ``c`` takes every time ``c`` whole years back and moves every
position by a stable jitter of up to ``--jitter-deg`` degrees, so the months and the map cells spread out instead
of piling up. A fixed share of the people (:data:`PERSON_SHARE_PCT` in a hundred, chosen by a stable hash of the
person) is copied as new person entities in every copy, and the copy's faces of such a person go to the copy's
person; the other people, and the albums and keywords, are shared with the source, not copied. A copied person's
photo count is set from its copied faces. The result is a LATENCY replica, never a quality claim: label every
report "replica". Events, memories and the grouping of people are built afterwards by the product's own jobs.

    library_build_scale_replica.py --source <library-slug> --project bench-<name> --copies 10

The TARGET must exist already (create it as a library through the API), be of kind ``library``, have a
slug that starts with ``bench-`` and hold no photos; the script refuses otherwise. Rows move by
``COPY ... TO STDOUT`` of a ``SELECT`` into ``COPY ... FROM STDIN`` in binary format
(https://www.postgresql.org/docs/18/sql-copy.html), as the superuser (a bulk load: it bypasses row
security). Afterwards it runs ``ANALYZE`` (https://www.postgresql.org/docs/18/sql-analyze.html), then
the product's own ``rebuild_tallies`` for the timeline and photo summaries and compacts the deltas, so
every summary is true. The product image ships no ``scripts/bench``: run it in a throwaway container of the
install's ``api-py`` service with this file and ``scripts/validation/ch2_seed_rows.py`` mounted read-only
(``docker compose -p <name> run --rm --no-deps -T -v <file>:/app/<file>:ro api-py python -I
scripts/bench/library_build_scale_replica.py ...``; the chapter 6 gate's ``replica_run``), so the database role
and network are the service's. It takes no lock itself: run it under the host lock. A failed run leaves a
partial target: delete the project and run again.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from psycopg import sql


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TARGET_PREFIX: Final = 'bench-'
LIBRARY_KIND: Final = 'library'
DEFAULT_JITTER_DEG: Final = 0.01
DEFAULT_MAX_GB: Final = 100.0
MAX_COMPACT_BATCHES: Final = 1_000
PHOTO_TABLE: Final = 'photos'
PERSON_SHARE_PCT: Final = 25
VECTOR_TARGETS: Final = ('face', 'frame')


class ReplicaError(RuntimeError):
    """The replica cannot be built as asked; the message says what to change."""


@dataclass(frozen=True)
class TableCopy:
    """One table of the replica: how its rows are chosen and which columns change."""

    table: str
    where: str = ''
    """An extra predicate on the source row ``s``."""
    join_key: str = 'photo_key'
    """The column of ``s`` that holds the source photo key."""
    new_key_columns: tuple[str, ...] = ('photo_key',)
    """The columns that take the replica photo's key."""
    null_columns: tuple[str, ...] = ()
    shifted_columns: tuple[str, ...] = ()
    jittered: Mapping[str, float] = field(default_factory=dict)
    """Column to its limit in degrees (``lat`` 90, ``lon`` 180)."""


_SHIFTED = ('taken_local', 'taken_utc')
_POSITION = {'lat': 90.0, 'lon': 180.0}

PLAN: Final = (
    TableCopy(
        PHOTO_TABLE,
        null_columns=('content_sha256', 'ingest_job_id'),
        new_key_columns=(),
    ),
    TableCopy('photo_state', null_columns=('stack_pick_group',), shifted_columns=_SHIFTED, jittered=_POSITION),
    TableCopy('photo_capture', shifted_columns=_SHIFTED, jittered=_POSITION),
    TableCopy('photo_places'),
    TableCopy('photo_search'),
    TableCopy(
        'faces',
        where='s.video_frame_key IS NULL',
        null_columns=('person_item_key', 'video_frame_key', 'track_no'),
    ),
    TableCopy(
        'membership_state',
        where="s.subject_kind = 'photo'",
        join_key='subject_key',
        new_key_columns=('subject_key',),
    ),
)  # fmt: skip
ANALYZED: Final = tuple(spec.table for spec in PLAN)
PEOPLE_TABLES: Final = ('entities', 'entity_state', 'face_state')


def check_target(slug: str, kind: str, photos: int) -> None:
    """Refuse a target that is not an empty bench library (fail closed)."""
    if not slug.startswith(TARGET_PREFIX):
        raise ReplicaError(f'target {slug!r} does not start with {TARGET_PREFIX!r}: refusing')
    if kind != LIBRARY_KIND:
        raise ReplicaError(f'target {slug!r} is of kind {kind!r}, not {LIBRARY_KIND!r}: refusing')
    if photos:
        raise ReplicaError(f'target {slug!r} already holds {photos} photos: delete it and recreate')


def check_source(slug: str, kind: str, photos: int, target: str) -> None:
    if slug == target:
        raise ReplicaError('the source and the target are the same project')
    if kind != LIBRARY_KIND:
        raise ReplicaError(f'source {slug!r} is of kind {kind!r}, not {LIBRARY_KIND!r}')
    if not photos:
        raise ReplicaError(f'source {slug!r} holds no photos')


def replica_image_id(copy: int) -> str:
    """SQL for the wire id of the replica of source photo ``op`` in copy ``copy`` (stable, so the
    dependants find their photo again by it)."""
    return f"md5(op.image_id::text || ':{int(copy)}')::uuid"


def replica_face_id(copy: int) -> str:
    """SQL for the wire id of the replica of source face ``sf`` in copy ``copy``."""
    return f"md5(sf.face_id::text || ':{int(copy)}')::uuid"


def replica_entity_id(copy: int) -> str:
    """SQL for the wire id of the replica of source person ``se`` in copy ``copy``."""
    return f"md5(se.entity_id::text || ':{int(copy)}')::uuid"


def person_in_share(alias: str) -> str:
    """SQL: the person ``alias`` is one of the :data:`PERSON_SHARE_PCT` copied as new entities (a stable hash of its id)."""
    return f'((hashtextextended({alias}.entity_id::text, 0) & 9223372036854775807) % 100) < {PERSON_SHARE_PCT}'


def _jitter(column: str, limit: float, copy: int, deg: float) -> str:
    bound = f'{limit:g}'
    offset = f"(hashtextextended(s.photo_key::text || ':{int(copy)}:{column}', 0) % 2001)::float8 / 1000.0"
    return f'greatest(-{bound}, least({bound}, s.{column} + {offset} * {deg!r}))'


def column_expression(
    spec: TableCopy, column: str, *, copy: int, project: uuid.UUID, deg: float
) -> str:
    """The SQL that gives ``column`` of the replica row (``s`` is the source row, ``np`` the replica photo)."""
    if column == 'project_id':
        return f"'{project}'::uuid"
    if column in spec.new_key_columns:
        return 'np.photo_key'
    if column in spec.null_columns:
        return 'NULL'
    if column in spec.shifted_columns:
        return f's.{column} - make_interval(years => {int(copy)})'
    if column in spec.jittered:
        return _jitter(column, spec.jittered[column], copy, deg)
    return _table_expressions(copy).get((spec.table, column), f's.{column}')


def _table_expressions(copy: int) -> dict[tuple[str, str], str]:
    """The columns that take a new value in copy ``copy`` whatever the table's spec says: the wire ids and the hash."""
    return {
        ('faces', 'face_id'): replica_face_id(copy).replace('sf.', 's.'),
        (PHOTO_TABLE, 'image_id'): replica_image_id(copy).replace('op.', 's.'),
        (
            PHOTO_TABLE,
            'imohash',
        ): f"substring(sha256(s.imohash || '\\x{copy:02x}'::bytea) from 1 for 16)",
    }


def build_select(
    spec: TableCopy,
    columns: Sequence[str],
    *,
    copy: int,
    source: uuid.UUID,
    target: uuid.UUID,
    deg: float = DEFAULT_JITTER_DEG,
) -> sql.Composed:
    """The ``SELECT`` whose rows are copy ``copy`` of ``spec.table``, in the order of ``columns``."""
    items = sql.SQL(', ').join(
        sql.SQL('{} AS {}').format(
            sql.SQL(column_expression(spec, c, copy=copy, project=target, deg=deg)),
            sql.Identifier(c),
        )
        for c in columns
    )
    table = sql.Identifier(spec.table)
    extra = sql.SQL(f' AND {spec.where}' if spec.where else '')
    if spec.table == PHOTO_TABLE:
        return sql.SQL('SELECT {} FROM {} s WHERE s.project_id = {}{} ORDER BY s.photo_key').format(
            items, table, sql.Literal(source), extra
        )
    return sql.SQL(
        'SELECT {items} FROM {table} s '
        'JOIN photos op ON op.photo_key = s.{join} AND op.project_id = {src} '
        'JOIN photos np ON np.project_id = {dst} AND np.image_id = {rid}'
        ' WHERE s.project_id = {src}{extra} ORDER BY np.photo_key'
    ).format(
        items=items,
        table=table,
        join=sql.Identifier(spec.join_key),
        src=sql.Literal(source),
        dst=sql.Literal(target),
        rid=sql.SQL(replica_image_id(copy)),
        extra=extra,
    )


def _select_of(columns: Sequence[str], exprs: Mapping[str, str], tail: str) -> sql.Composed:
    """``SELECT <expression of each column> AS <column> <tail>``; a column with no entry in ``exprs`` is ``s.<column>``."""
    items = sql.SQL(', ').join(
        sql.SQL('{} AS {}').format(sql.SQL(exprs.get(c, f's.{c}')), sql.Identifier(c))
        for c in columns
    )
    return sql.SQL('SELECT {} {}').format(items, sql.SQL(tail))


def build_person_select(
    spec: str, columns: Sequence[str], *, copy: int, source: uuid.UUID, target: uuid.UUID
) -> sql.Composed:
    """The replica people of copy ``copy``: ``spec`` is ``entities`` or ``entity_state`` (a shared person has no replica)."""
    new_id = replica_entity_id(copy)
    exprs = {'project_id': f"'{target}'::uuid", 'cluster_uid': 'NULL'}
    if spec == 'entities':
        exprs['entity_id'] = new_id.replace('se.', 's.')
        tail = (
            f"FROM entities s WHERE s.project_id = '{source}' AND s.kind = 'person' "
            f'AND {person_in_share("s")} ORDER BY s.entity_key'
        )
        return _select_of(columns, exprs, tail)
    exprs.update(
        entity_key='ne.entity_key',
        parent_key='NULL',
        cover_photo_key='NULL',
        merged_into='NULL',
        member_count='0',
    )
    tail = (
        'FROM entity_state s JOIN entities se ON se.entity_key = s.entity_key '
        f"JOIN entities ne ON ne.project_id = '{target}' AND ne.entity_id = {new_id} "
        f"WHERE s.project_id = '{source}' AND se.kind = 'person' AND {person_in_share('se')} ORDER BY ne.entity_key"
    )
    return _select_of(columns, exprs, tail)


def build_face_state_select(
    columns: Sequence[str], *, copy: int, source: uuid.UUID, target: uuid.UUID
) -> sql.Composed:
    """The ``face_state`` of the replica faces of copy ``copy``; a face of a copied person goes to that person's replica."""
    exprs = {
        'face_key': 'nf.face_key',
        'project_id': f"'{target}'::uuid",
        'person_entity_key': f'CASE WHEN se.entity_key IS NULL THEN NULL WHEN {person_in_share("se")} THEN ne.entity_key ELSE s.person_entity_key END',
    }
    tail = (
        'FROM face_state s JOIN faces sf ON sf.face_key = s.face_key '
        f"JOIN faces nf ON nf.project_id = '{target}' AND nf.face_id = {replica_face_id(copy)} "
        'LEFT JOIN entities se ON se.entity_key = s.person_entity_key '
        f"LEFT JOIN entities ne ON ne.project_id = '{target}' AND ne.entity_id = {replica_entity_id(copy)} "
        f"WHERE s.project_id = '{source}' ORDER BY nf.face_key"
    )
    return _select_of(columns, exprs, tail)


def copy_columns(conn: Any, table: str) -> list[str]:
    """The writable columns of ``table`` (no identity, no generated column), in table order."""
    rows = conn.execute(
        'SELECT column_name FROM information_schema.columns WHERE table_schema = current_schema() '
        "AND table_name = %s AND is_identity = 'NO' AND is_generated = 'NEVER' "
        'ORDER BY ordinal_position',
        (table,),
    ).fetchall()
    if not rows:
        raise ReplicaError(f'no table {table!r}')
    return [r[0] for r in rows]


def copy_one(
    read: Any, write: Any, select: sql.Composed, table: str, columns: Sequence[str]
) -> int:
    """Stream ``select`` from ``read`` into ``table`` on ``write``; the rows written."""
    out = sql.SQL('COPY ({}) TO STDOUT (FORMAT binary)').format(select)
    into = sql.SQL('COPY {} ({}) FROM STDIN (FORMAT binary)').format(
        sql.Identifier(table), sql.SQL(', ').join(sql.Identifier(c) for c in columns)
    )
    with write.cursor() as sink:
        with sink.copy(into) as writer, read.cursor().copy(out) as reader:
            for block in reader:
                writer.write(block)
        return int(sink.rowcount)


def commit_with_stats(write: Any, table: str) -> None:
    """Commit the rows just copied into ``table`` with fresh statistics: the next select joins them, and with
    statistics from before the copy the planner takes the target for empty and loops over every pair of rows
    (https://www.postgresql.org/docs/18/populate.html, "Run ANALYZE Afterwards")."""
    write.execute(sql.SQL('ANALYZE {}').format(sql.Identifier(table)))
    write.commit()


def project_row(conn: Any, slug: str) -> tuple[uuid.UUID, str, int]:
    """``(project id, kind, photo count)`` of ``slug``."""
    row = conn.execute('SELECT id, kind FROM projects WHERE slug = %s', (slug,)).fetchone()
    if row is None:
        raise ReplicaError(f'no project {slug!r}')
    photos = conn.execute(
        'SELECT count(*) FROM photos WHERE project_id = %s', (row[0],)
    ).fetchone()[0]
    return uuid.UUID(str(row[0])), row[1], int(photos)


def vector_pairs(
    conn: Any, source: uuid.UUID, target: uuid.UUID
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """``(target kind, source table, target table)`` of every face or frame vector space that both libraries have,
    and the ``kind:space`` names the target lacks (reported, never skipped silently)."""
    from src.db import vector_ddl

    def spaces(project: uuid.UUID) -> dict[tuple[str, str], str]:
        rows = conn.execute(
            'SELECT s.target, s.space_key, p.lock_key FROM embedding_spaces s JOIN projects p ON p.id = s.project_id '
            'WHERE s.project_id = %s AND s.target = ANY(%s)',
            (project, list(VECTOR_TARGETS)),
        ).fetchall()
        return {(t, k): vector_ddl.qualified(lock, t, k) for t, k, lock in rows}

    there, here = spaces(source), spaces(target)
    pairs = [(t, table, here[t, k]) for (t, k), table in there.items() if (t, k) in here]
    missing = [f'{t}:{k}' for (t, k) in there if (t, k) not in here]
    return pairs, missing


def build_vector_select(
    kind: str, table: str, *, copy: int, source: uuid.UUID, target: uuid.UUID
) -> sql.Composed:
    """The vectors of the replica faces (or photos) of copy ``copy``, keyed by the replica's key."""
    if kind == 'face':
        join = (
            f"JOIN faces sf ON sf.face_key = s.subject_key AND sf.project_id = '{source}' "
            f"JOIN faces nk ON nk.project_id = '{target}' AND nk.face_id = {replica_face_id(copy)}"
        )
        key = 'nk.face_key'
    else:
        join = (
            f"JOIN photos op ON op.photo_key = s.subject_key AND op.project_id = '{source}' "
            f"JOIN photos nk ON nk.project_id = '{target}' AND nk.image_id = {replica_image_id(copy)}"
        )
        key = 'nk.photo_key'
    return sql.SQL(
        'SELECT {key}, {project}::uuid, s.input_rev, s.embedding FROM {table} s {join}'
    ).format(
        key=sql.SQL(key),
        project=sql.Literal(str(target)),
        table=sql.SQL(table),
        join=sql.SQL(join),
    )


VECTOR_COLUMNS: Final = ('subject_key', 'project_id', 'input_rev', 'embedding')


def copy_people(
    read: Any,
    write: Any,
    *,
    copy: int,
    source: uuid.UUID,
    target: uuid.UUID,
    written: dict[str, int],
) -> None:
    """The copied share of the people, then the ``face_state`` of the replica faces (which names them)."""
    for table in ('entities', 'entity_state'):
        cols = copy_columns(read, table)
        select = build_person_select(table, cols, copy=copy, source=source, target=target)
        written[table] += copy_one(read, write, select, table, cols)
        commit_with_stats(write, table)
    cols = copy_columns(read, 'face_state')
    select = build_face_state_select(cols, copy=copy, source=source, target=target)
    written['face_state'] += copy_one(read, write, select, 'face_state', cols)


def set_person_counts(write: Any, target: uuid.UUID) -> int:
    """The photo count of every copied person, from its copied faces (assigned or confirmed): the replica's people list
    sorts by it. Only the replica's own persons carry the target's project id, so the shared ones keep the source's."""
    done = write.execute(
        'UPDATE entity_state e SET member_count = c.n FROM (SELECT f.person_entity_key AS k, count(DISTINCT '
        'faces.photo_key) AS n FROM face_state f JOIN faces ON faces.face_key = f.face_key WHERE f.project_id = %s '
        "AND f.person_state IN ('assigned', 'confirmed') AND f.person_entity_key IS NOT NULL "
        'GROUP BY f.person_entity_key) c WHERE e.entity_key = c.k AND e.project_id = %s',
        (target, target),
    )
    write.commit()
    return int(done.rowcount)


def estimate_bytes(conn: Any, rows: int, copies: int) -> int:
    """The size of the replica: the planner's bytes per row of each table times the rows to write."""
    total = 0.0
    for spec in PLAN:
        stats = conn.execute(
            'SELECT pg_total_relation_size(c.oid)::float8, greatest(c.reltuples, 1) '
            'FROM pg_class c WHERE c.oid = to_regclass(%s)',
            (spec.table,),
        ).fetchone()
        total += stats[0] / stats[1] * rows * copies
    return int(total)


def build(
    read: Any,
    write: Any,
    *,
    source_slug: str,
    target_slug: str,
    copies: int,
    deg: float,
    max_bytes: int,
    log: Any = None,
) -> dict[str, int]:
    """Copy the source into the target ``copies`` times; the rows written per table."""
    if copies < 1:
        raise ReplicaError('--copies must be at least 1')
    source, source_kind, rows = project_row(read, source_slug)
    target, target_kind, target_photos = project_row(read, target_slug)
    check_target(target_slug, target_kind, target_photos)
    check_source(source_slug, source_kind, rows, target_slug)
    need = estimate_bytes(read, rows, copies)
    if need > max_bytes:
        raise ReplicaError(
            f'the replica needs about {need / 1e9:.1f} GB, more than --max-gb '
            f'{max_bytes / 1e9:.1f}: state the free disk and raise it'
        )
    columns = {spec.table: copy_columns(read, spec.table) for spec in PLAN}
    written = dict.fromkeys((*ANALYZED, *PEOPLE_TABLES), 0)
    pairs, missing = vector_pairs(read, source, target)
    if missing and log:
        log(f'vector spaces the target lacks (not copied): {missing}')
    for copy in range(copies):
        for index, spec in enumerate(PLAN):
            select = build_select(
                spec, columns[spec.table], copy=copy, source=source, target=target, deg=deg
            )
            written[spec.table] += copy_one(read, write, select, spec.table, columns[spec.table])
            if index == 0:
                # the dependants find the replica photos by id on the other connection
                commit_with_stats(write, PHOTO_TABLE)
        commit_with_stats(write, 'faces')
        copy_people(read, write, copy=copy, source=source, target=target, written=written)
        for kind, from_table, to_table in pairs:
            select = build_vector_select(kind, from_table, copy=copy, source=source, target=target)
            written[to_table] = written.get(to_table, 0) + copy_one(
                read, write, select, to_table, VECTOR_COLUMNS
            )
        write.commit()
        if log:
            log(f'copy {copy + 1}/{copies}: {written[PHOTO_TABLE]} photos')
    written['person_counts_set'] = set_person_counts(write, target)
    return written


async def settle(target: uuid.UUID) -> dict[int, int]:
    """Make the summaries true: the correcting deltas (``rebuild_tallies``), then fold them in."""
    from src.db.repos.sum_compact import compact_batch, rebuild_tallies
    from src.db.session import async_session_factory, project_tx
    from src.domain import tallies

    corrected = await rebuild_tallies(
        async_session_factory(), target, kinds=tallies.LIBRARY_SUMMARY_KINDS
    )
    for _ in range(MAX_COMPACT_BATCHES):
        async with async_session_factory()() as session, project_tx(session, target):
            if not await compact_batch(session, target):
                return corrected
    raise ReplicaError(f'the compactor still moved rows after {MAX_COMPACT_BATCHES} batches')


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--source', required=True, help='slug of the library to copy')
    parser.add_argument(
        '--project', required=True, help=f'slug of the empty target ({TARGET_PREFIX}...)'
    )
    parser.add_argument(
        '--copies', type=int, required=True, help='copies of the source (10 turns 500k into 5M)'
    )
    parser.add_argument('--jitter-deg', type=float, default=DEFAULT_JITTER_DEG)
    parser.add_argument(
        '--max-gb', type=float, default=DEFAULT_MAX_GB, help='refuse above this estimate'
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from scripts.validation.ch2_seed_rows import connect_super, raw_of
    from src.db.engine import run_with_engine
    from src.services.projects.script_binding import bind_script_actor

    a = parse(argv)
    bind_script_actor('library scale replica')
    with connect_super() as sa_read, connect_super() as sa_write:
        read, write = raw_of(sa_read), raw_of(sa_write)
        read.autocommit = True
        written = build(
            read,
            write,
            source_slug=a.source,
            target_slug=a.project,
            copies=a.copies,
            deg=a.jitter_deg,
            max_bytes=int(a.max_gb * 1e9),
            log=lambda m: sys.stderr.write(m + '\n'),
        )
        write.autocommit = True
        for table in (*ANALYZED, *PEOPLE_TABLES):
            write.execute(sql.SQL('ANALYZE {}').format(sql.Identifier(table)))
        target = project_row(read, a.project)[0]
    corrected = asyncio.run(run_with_engine(settle(target), 'op-scale-replica'))
    sys.stderr.write(f'rows written: {written}\nsummary keys corrected per kind: {corrected}\n')
    sys.stdout.write(f'{a.project}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
