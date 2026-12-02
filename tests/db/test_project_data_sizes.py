"""The kept data sizes (``project_data_sizes``, ruling M16): the counters equal a full recount after any
sequence of writes, concurrent writers lose nothing, the reconcile job fixes a corrupted slot, and the
triggers follow a project's delete and a table's truncate.

The counted tables are ``items`` and ``text_lines`` (shared by every project) and a frame vector table
made by the product's DDL. The recount sums the logical row size of the table's rows
(``src/db/size_counters.py``), the expression the triggers add and the reconcile job counts;
PostgreSQL 18 CREATE TRIGGER (transition tables): https://www.postgresql.org/docs/18/sql-createtrigger.html.
"""

from __future__ import annotations

import random
import threading
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import _plan_seed as plan
import psycopg
import pytest
from _research_seed import make_project
from sqlalchemy import text

from src.db import vector_ddl
from src.db.repos import project_sizes as repo
from src.db.session import async_session_factory, project_tx
from src.db.size_counters import ROW_SIZES, VECTOR_ROW_SIZE
from src.services import project_sizes as service
from src.services.project_sizes import reconcile_kind, reconcile_project


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

DIM = 8
_RECOUNT = (
    'SELECT r.project_id, coalesce(sum({size}), 0)::bigint, count(*) FROM {table} r '
    'GROUP BY r.project_id'
)
_KEPT = (
    'SELECT project_id, sum(bytes)::bigint, sum(rows)::bigint FROM project_data_sizes '
    'WHERE kind = %s GROUP BY project_id'
)


class World:
    def __init__(self, conn: Any, app_role: str) -> None:
        self.conn = conn
        self.a = make_project(conn, f'sizes-a-{uuid.uuid4().hex[:8]}')
        self.b = make_project(conn, f'sizes-b-{uuid.uuid4().hex[:8]}')
        plan.photos_only(conn, self.a, 40)
        plan.photos_only(conn, self.b, 40)
        conn.execute(
            'INSERT INTO analysers (kind, name, version, config_sha256) VALUES '
            "('face_detector', 'sizes', '1', %s) ON CONFLICT DO NOTHING",
            ('s' * 64,),
        )
        self.analyser = conn.execute(
            "SELECT analyser_id FROM analysers WHERE name = 'sizes'"
        ).fetchone()[0]
        lock_key = conn.execute(
            'SELECT lock_key FROM projects WHERE id = %s', (self.a,)
        ).fetchone()[0]
        for statement in vector_ddl.create_statements(
            lock_key, 'frame', 'sizes_frame', DIM, app_role=app_role
        ):
            conn.execute(statement)
        self.vector = vector_ddl.qualified(lock_key, 'frame', 'sizes_frame')
        self.kind = vector_ddl.table_name(lock_key, 'frame', 'sizes_frame')
        self.text_seq = 0

    def sql(self, statement: str, *args: Any) -> Any:
        return self.conn.execute(statement, args or None)

    def photos(self, project: uuid.UUID) -> list[int]:
        rows = self.sql('SELECT photo_key FROM photos WHERE project_id = %s ORDER BY 1', project)
        return [r[0] for r in rows.fetchall()]

    def add_items(self, project: uuid.UUID, photos: list[int]) -> None:
        self.sql(
            'INSERT INTO items (project_id, photo_key, crop_id) '
            'SELECT %s, p, gen_random_uuid() FROM unnest(%s::bigint[]) p',
            project,
            photos,
        )

    def add_lines(self, project: uuid.UUID, photos: list[int], length: int) -> None:
        # md5 text is incompressible: above ~2 kB the value goes to the TOAST table; repeat() compresses
        body = 'md5(random()::text)' if length % 2 else "'ab'"
        self.sql(
            'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
            f'SELECT %s, p, %s, %s, left(repeat({body}, %s), %s), %s::real[] '  # nosec B608  constants
            'FROM unnest(%s::bigint[]) p',
            project,
            self.analyser,
            self.text_seq,
            length,
            length,
            [0.1, 0.1, 0.2, 0.2],
            photos,
        )
        self.text_seq += 1

    def add_vectors(self, project: uuid.UUID, photos: list[int]) -> None:
        self.sql(
            f'INSERT INTO {self.vector} (subject_key, project_id, embedding) '  # nosec B608  built by the DDL
            f'SELECT p, %s, array_fill(0.1::real, ARRAY[{DIM}])::halfvec FROM unnest(%s::bigint[]) p '
            'ON CONFLICT DO NOTHING',
            project,
            photos,
        )

    def counted(self) -> dict[str, dict[str, Any]]:
        """The recount and the kept counters of each counted table, by project."""
        out = {}
        for kind, table, size in (
            ('items', 'items', ROW_SIZES['items']),
            ('text_lines', 'text_lines', ROW_SIZES['text_lines']),
            (self.kind, self.vector, VECTOR_ROW_SIZE),
        ):
            recount = {
                r[0]: (r[1], r[2])
                for r in self.sql(_RECOUNT.format(table=table, size=size)).fetchall()
            }
            kept = {r[0]: (r[1], r[2]) for r in self.sql(_KEPT, kind).fetchall()}
            out[kind] = {'recount': recount, 'kept': {p: v for p, v in kept.items() if v != (0, 0)}}
        return out

    def assert_exact(self, when: str) -> None:
        for kind, found in self.counted().items():
            assert found['kept'] == found['recount'], f'{when}: {kind} drifted: {found}'


@pytest.fixture
def world(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield World(conn, pg.settings.user('app'))


def test_counters_equal_a_full_recount_after_random_writes(world: World) -> None:
    """Inserts (small, compressible and incompressible text), updates that change a row's size,
    deletes, an upsert, a cascaded delete (the way an erasure removes a photo) and a truncate."""
    rng = random.Random(23)
    world.assert_exact('empty')
    for step in range(30):
        project = rng.choice([world.a, world.b])
        photos = world.photos(project)
        chosen = rng.sample(photos, rng.randint(1, len(photos)))
        action = rng.choice(['items', 'lines', 'vectors', 'update', 'delete'])
        if action == 'items':
            world.add_items(project, chosen)
        elif action == 'lines':
            world.add_lines(project, chosen, rng.choice([10, 700, 3000, 9001]))
        elif action == 'vectors':
            world.add_vectors(project, chosen)
        elif action == 'update':
            world.sql(
                'UPDATE text_lines SET text = repeat(%s, %s) WHERE project_id = %s '
                'AND photo_key = ANY(%s)',
                'z',
                rng.randint(1, 4000),
                project,
                chosen,
            )
            world.sql(
                'UPDATE items SET region_seq = region_seq + 1 WHERE project_id = %s '
                'AND photo_key = ANY(%s)',
                project,
                chosen,
            )
        else:
            world.sql(
                'DELETE FROM text_lines WHERE project_id = %s AND photo_key = ANY(%s) AND seq = %s',
                project,
                chosen,
                rng.randint(0, 3),
            )
            world.sql(
                f'DELETE FROM {world.vector} WHERE project_id = %s AND subject_key = ANY(%s)',  # nosec B608
                project,
                chosen[: len(chosen) // 2],
            )
        world.assert_exact(f'step {step} {action}')
    victims = world.photos(world.a)[:10]
    world.sql('DELETE FROM photos WHERE photo_key = ANY(%s)', victims)  # cascades to items, lines
    world.assert_exact('cascaded erase of ten photos')
    world.sql(f'TRUNCATE {world.vector}')
    world.assert_exact('truncate')
    found = world.counted()
    assert found['items']['recount'], 'the run never wrote an item: the check proved nothing'
    assert found['text_lines']['recount'], 'the run never wrote a text line'


def test_two_concurrent_writers_lose_nothing(pg: PgDatabase, world: World) -> None:
    """Eight threads, each its own connection and transaction per batch, writing the two tables in
    opposite orders: the slot rows take the additions, nothing is lost and nothing deadlocks."""
    photos = world.photos(world.a)
    errors: list[BaseException] = []
    per_thread, batches = 5, 40

    def writer(n: int) -> None:
        try:
            with psycopg.connect(pg.conninfo('super')) as conn:
                for i in range(batches):
                    first = 'items' if (n + i) % 2 else 'text_lines'
                    order = [first, 'text_lines' if first == 'items' else 'items']
                    chunk = random.Random(n * 1000 + i).sample(photos, per_thread)
                    for table in order:
                        if table == 'items':
                            conn.execute(
                                'INSERT INTO items (project_id, photo_key, crop_id) '
                                'SELECT %s, p, gen_random_uuid() FROM unnest(%s::bigint[]) p',
                                (world.a, chunk),
                            )
                        else:
                            conn.execute(
                                'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, '
                                "text, box_norm) SELECT %s, p, %s, %s, 'word', '{0.1,0.1,0.2,0.2}' "
                                'FROM unnest(%s::bigint[]) p',
                                (world.a, world.analyser, n, chunk),
                            )
                    conn.commit()
        except BaseException as exc:  # re-raised in the test thread below
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=300)
    assert not errors, errors
    found = world.counted()
    expected_rows = 8 * batches * per_thread
    assert found['items']['kept'][world.a][1] == expected_rows
    assert found['text_lines']['kept'][world.a][1] == expected_rows
    world.assert_exact('after the concurrent writers')
    slots = world.sql(
        "SELECT count(*) FROM project_data_sizes WHERE kind = 'items' AND project_id = %s", world.a
    ).fetchone()[0]
    assert 1 < slots <= 16, 'concurrent writers spread over the slot rows'


def test_the_application_role_writes_the_counters_under_row_security(
    pg: PgDatabase, world: World
) -> None:
    """The trigger runs as the writer: the app role, bound to one project, adds to that project's
    counters (the policy checks the row) and reads only its own."""
    photos = world.photos(world.a)
    with psycopg.connect(pg.conninfo('app')) as conn:
        conn.execute("SELECT set_config('op.scope', 'project', true)")
        conn.execute("SELECT set_config('op.project_id', %s, true)", (str(world.a),))
        conn.execute(
            'INSERT INTO items (project_id, photo_key, crop_id) '
            'SELECT %s, p, gen_random_uuid() FROM unnest(%s::bigint[]) p',
            (world.a, photos[:7]),
        )
        seen = conn.execute(
            "SELECT sum(rows) FROM project_data_sizes WHERE kind = 'items'"
        ).fetchone()
        conn.commit()
    assert seen is not None
    assert seen[0] == 7
    world.assert_exact('written by the application role')


def test_a_project_delete_takes_its_counters_with_it(world: World) -> None:
    world.add_items(world.b, world.photos(world.b))
    world.add_lines(world.b, world.photos(world.b), 100)
    world.add_vectors(world.b, world.photos(world.b))
    assert world.sql(
        'SELECT count(*) FROM project_data_sizes WHERE project_id = %s', world.b
    ).fetchone()[0]
    world.sql('DELETE FROM projects WHERE id = %s', world.b)
    assert (
        world.sql(
            'SELECT count(*) FROM project_data_sizes WHERE project_id = %s', world.b
        ).fetchone()[0]
        == 0
    )


def _opener(project: uuid.UUID):
    @asynccontextmanager
    async def open_session() -> AsyncIterator[Any]:
        async with async_session_factory()() as session, project_tx(session, project):
            yield session

    return open_session


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_reconcile_corrects_a_corrupted_slot_and_drops_a_gone_table(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add_items(world.a, world.photos(world.a))
    world.add_lines(world.a, world.photos(world.a), 3000)
    world.add_vectors(world.a, world.photos(world.a))
    world.assert_exact('before the damage')
    # a slot that drifted in both columns, a table nobody counts any more, and a table whose
    # rows were written while the triggers were off
    world.sql(
        'UPDATE project_data_sizes SET bytes = bytes + 12345, rows = rows - 3 '
        "WHERE project_id = %s AND kind = 'items' AND slot = (SELECT min(slot) FROM "
        "project_data_sizes WHERE project_id = %s AND kind = 'items')",
        world.a,
        world.a,
    )
    world.sql(
        'INSERT INTO project_data_sizes (project_id, kind, slot, bytes, rows) '
        "VALUES (%s, 'v999_f_retired', 4, 99, 1)",
        world.a,
    )
    world.sql('ALTER TABLE text_lines DISABLE TRIGGER size_counter_insert')
    world.add_lines(world.a, world.photos(world.a)[:5], 50)
    world.sql('ALTER TABLE text_lines ENABLE TRIGGER size_counter_insert')
    assert world.counted()['items']['kept'] != world.counted()['items']['recount']

    async def kinds(_session: Any, _project: uuid.UUID) -> list[str]:
        return ['items', 'text_lines', world.kind]

    monkeypatch.setattr(service, 'counted_kinds', kinds)
    seen: list[str] = []
    original = repo.sizes_of

    async def spy(session: Any, project: uuid.UUID, wanted: Any) -> Any:
        seen.append((await session.execute(text('SHOW transaction_isolation'))).scalar_one())
        return await original(session, project, wanted)

    monkeypatch.setattr(repo, 'sizes_of', spy)
    result = await reconcile_project(_opener(world.a), world.a, window=7)
    assert seen == ['repeatable read'] * 3, 'the recount reads one snapshot'
    assert result['items'] == repo.Size(-12345, 3)
    assert result['text_lines'] is not None
    assert result['text_lines'].rows == 5
    assert result[world.kind] == repo.Size(0, 0)
    world.assert_exact('after the reconcile')
    assert not world.sql(
        "SELECT 1 FROM project_data_sizes WHERE kind = 'v999_f_retired'"
    ).fetchall()
    again = await reconcile_project(_opener(world.a), world.a)
    assert all(d == repo.Size(0, 0) for d in again.values()), 'a second run finds nothing to fix'


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_recount_that_does_not_finish_writes_nothing(world: World) -> None:
    world.add_lines(world.a, world.photos(world.a), 100)
    world.sql(
        'UPDATE project_data_sizes SET bytes = bytes + 1 WHERE project_id = %s '
        "AND kind = 'text_lines'",
        world.a,
    )
    before = world.counted()['text_lines']['kept']
    outcome = await reconcile_kind(
        _opener(world.a), world.a, 'text_lines', window=1, should_stop=lambda: True
    )
    assert outcome is None
    assert world.counted()['text_lines']['kept'] == before


def test_every_column_of_a_counted_table_is_in_its_row_size(world: World) -> None:
    """A column added to a counted table must be added to its size expression: a fixed-width column
    by its width, a variable one by a logical length (``ROW_SIZES``)."""
    for table, expression in (
        ('items', ROW_SIZES['items']),
        ('text_lines', ROW_SIZES['text_lines']),
        (world.vector, VECTOR_ROW_SIZE),
    ):
        schema, _, name = table.rpartition('.')
        rows = world.sql(
            'SELECT a.attname, t.typlen FROM pg_attribute a JOIN pg_type t ON t.oid = a.atttypid '
            'WHERE a.attrelid = %s::regclass AND a.attnum > 0 AND NOT a.attisdropped',
            f'{schema + "." if schema else ""}{name}',
        ).fetchall()
        variable = [name_ for name_, length in rows if length < 0]
        assert all(f'r.{column}' in expression for column in variable), (table, variable)
        fixed = sum(length for _name, length in rows if length > 0)
        written = sum(int(n) for n in expression.split('+') if n.strip().isdigit())
        assert written == fixed, (
            f'{table}: the fixed widths are {fixed}, the expression has {written}'
        )


def test_the_row_size_is_the_logical_size_of_the_stored_values(world: World) -> None:
    world.add_lines(world.a, world.photos(world.a)[:1], 3000)
    kept = world.sql(
        "SELECT sum(bytes) FROM project_data_sizes WHERE kind = 'text_lines' AND project_id = %s",
        world.a,
    ).fetchone()[0]
    # 8+16+8+8+4+2 fixed, 3000 bytes of text, no raw text, a 4-element box, no polygon, 3 reals, no language,
    # and the 8 bytes of the video frame key (a bigint, counted whether or not it is null)
    assert kept == 8 + 16 + 8 + 8 + 4 + 2 + 3000 + 16 + 12 + 8
