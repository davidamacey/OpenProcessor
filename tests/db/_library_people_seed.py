"""Faces and persons of a photo library, small for the rule tests and at size for the plan tests.

:func:`new_people_world` makes a real library project (its face space and vector table included) and
:class:`PeopleWorld` writes what the people service reads: photos, faces and their vectors, persons,
machine edges, a person's confirm and reject claims, names, merges and a running forget. Tests in
``tests/library/`` import it as ``db._library_people_seed``, so this part imports only ``src``.

:func:`seed_people` is the plan tests' library: 100,000 faces (one per photo) with ``face_state`` and
edges, 2,000 persons with ten reference faces each, a ``face_grouping`` ledger row on every photo
(one in a hundred ``pending``), 50,000 registered videos not analysed yet (a ``face_detector`` row ``pending``
and no grouping row) and 200 analysed ones (a grouping row ``pending``, half with their face tracks) and more
than a million ``done`` rows of other kinds, beside another
project of 200,000 photos with faces, states, edges and ledger rows of its own; the library's face
vector table (the product's DDL, one 512-wide vector per face) and finished erasures of both
projects beside one running forget; one ``INSERT ... SELECT`` per kind of row, then ``ANALYZE``; no
planner option.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import psycopg
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.config.project_context import bind_project
from src.db.repos.analysers import LedgerEntry, face_grouping_analyser, record_ledger
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.faces import lock_faces
from src.db.repos.gallery_state import create_machine_entity, store_face_states
from src.db.repos.photos import NewPhoto, insert_photos
from src.db.repos.vectors import VectorRow, insert_vectors
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target
from src.services.embedding_spaces.catalog import sync_catalog
from src.services.face_identity.grouping import people_analysers
from src.services.projects import lifecycle
from src.services.projects.records import record_from_row
from src.services.projects.store import run_repo


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from contextlib import AbstractContextManager

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord
    from src.db.repos.embedding_spaces import SpaceRow

DIM = 512
GOOD = (0.9, 80)
"""``det_score`` and longest side of a face that passes the gate."""
BLURRED = (0.4, 20)
"""``det_score`` and longest side of a face that fails it."""


# Measured seeds at -n 1, load 25-30: people_planner 430 s, planner 138 s, library_planner 118 s.
# A module that seeds the people world sets this as its timeout: about three times the heaviest,
# so host load cannot fake a red and a hung seed still ends.
SEED_TIMEOUT_S = 1200


def look(axis: int) -> np.ndarray:
    """A unit vector along one axis of the face space: two looks are at cosine 0."""
    v = np.zeros(DIM, np.float32)
    v[axis] = 1.0
    return v


def blend(a: np.ndarray, b: np.ndarray, cosine: float) -> np.ndarray:
    """A unit vector at ``cosine`` to unit ``a``, leaning towards ``b`` (orthogonal to ``a``)."""
    return (cosine * a + np.sqrt(1 - cosine**2) * b).astype(np.float32)


@dataclass
class PeopleWorld:
    """A library project of the test database and the writes the people service reads."""

    pg: Any
    record: ProjectRecord
    space: SpaceRow
    photos: dict[int, int] = field(default_factory=dict)

    @property
    def project(self) -> uuid.UUID:
        assert self.record.id is not None
        return self.record.id

    def bound(self) -> AbstractContextManager[Any]:
        return bind_project(self.record)

    def run[T](self, fn: Callable[[AsyncSession], Awaitable[T]]) -> T:
        """``fn(session)`` in one project transaction, the project bound."""

        async def go() -> T:
            with self.bound():
                async with async_session_factory()() as session, project_tx(session, self.project):
                    return await fn(session)

        return asyncio.run(go())

    def sql(self, statement: str, *args: Any) -> list[tuple[Any, ...]]:
        """One statement as the superuser; its rows (none for a write)."""
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            cur = conn.execute(statement, args)
            return cur.fetchall() if cur.description else []

    def photo(self, n: int) -> int:
        """The key of the test's photo ``n``, inserted on first use."""
        if n not in self.photos:

            async def put(session: AsyncSession) -> int:
                new = NewPhoto(
                    uuid.uuid4().hex, os.urandom(16), os.urandom(32), f'source/p/{n}.jpg',
                    10, 4000, 3000, 1, 'gpu', 'upload',
                )  # fmt: skip
                return next(iter((await insert_photos(session, self.project, [new])).values()))

            self.photos[n] = self.run(put)
        return self.photos[n]

    def person(self) -> int:
        async def make(session: AsyncSession) -> int:
            analyser = await face_grouping_analyser(session)
            made = await create_machine_entity(
                session, self.project, 'person', None, {'analyser_id': analyser}
            )
            return made.entity_key

        return self.run(make)

    def name(self, person: int, name: str) -> None:
        self.sql('UPDATE entity_state SET name = %s WHERE entity_key = %s', name, person)

    def merge(self, person: int, into: int) -> None:
        self.sql('UPDATE entity_state SET merged_into = %s WHERE entity_key = %s', into, person)

    def forget(self, person: int) -> None:
        self.sql(
            "INSERT INTO erasure_jobs (project_id, subject_kind, entity_key, state) "
            "VALUES (%s, 'person', %s, 'running')",
            self.project, person,
        )  # fmt: skip

    def delete_person(self, person: int) -> None:
        self.sql('DELETE FROM entities WHERE entity_key = %s', person)

    def edge(self, face: int, person: int, analyser: str, weight: float | None = 0.9) -> None:
        """A machine edge of the people service, then the face refolded."""

        async def put(session: AsyncSession) -> None:
            ids = (await people_analysers(session)).by_name
            await session.execute(
                text(
                    'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
                    "analyser_id, weight) VALUES (:e, :p, 'face', :f, :a, :w)"
                ),
                {'e': person, 'p': self.project, 'f': face, 'a': ids[analyser], 'w': weight},
            )

        self.run(put)
        self.fold([face])

    def assign(self, face: int, person: int, *, state: str = 'assigned') -> None:
        """Make the face ``state`` in the person the way the product does: a grouping or review
        edge, or a person's confirm claim."""
        if state == 'confirmed':
            self.claim(face, person, 'face_confirmed')
        else:
            self.edge(face, person, 'face_grouping' if state == 'assigned' else 'face_review')

    def prototype(self, face: int, person: int) -> None:
        self.edge(face, person, 'face_prototype', None)

    def claim(self, face: int, person: int, kind: str) -> None:
        (entity_id,) = self.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0]
        photo, face_id = self.sql('SELECT photo_key, face_id FROM faces WHERE face_key = %s', face)[
            0
        ]
        self.sql(
            'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
            "subject_face_id, subject_entity_key, payload) VALUES (%s, 'human', 'api', %s, 'face', "
            "%s, %s, %s, jsonb_build_object('person_entity_id', %s::text))",
            self.project, kind, photo, face_id, person, str(entity_id),
        )  # fmt: skip
        self.fold([face])

    def reject(self, face: int, person: int) -> None:
        self.claim(face, person, 'face_rejected')

    def fold(self, faces: Sequence[int]) -> None:
        async def go(session: AsyncSession) -> None:
            await store_face_states(session, self.project, await lock_faces(session, faces))

        self.run(go)

    def pending(self, photos: Sequence[int]) -> None:
        """G0b's ``pending`` ``face_grouping`` row of each photo (written at ingest)."""

        async def go(session: AsyncSession) -> None:
            analyser = await face_grouping_analyser(session)
            await record_ledger(
                session,
                self.project,
                [LedgerEntry(p, 'face_grouping', analyser, 'pending') for p in photos],
            )

        self.run(go)

    def state(self, face: int) -> tuple[int | None, str]:
        row = self.sql(
            'SELECT person_entity_key, person_state FROM face_state WHERE face_key = %s', face
        )[0]
        return row[0], row[1]

    def ledger(self, photo: int) -> str | None:
        rows = self.sql(
            "SELECT state FROM analysis_ledger WHERE photo_key = %s AND kind = 'face_grouping'",
            photo,
        )
        return rows[0][0] if rows else None


def new_people_world(pg: Any) -> PeopleWorld:
    """A fresh library project with its spaces and vector tables (the caller binds the test's engine
    and settings: ``bound_async_engine``)."""
    with Session(pg.engine('app')) as session:
        sync_catalog(session)
    slug = f'people-{uuid.uuid4().hex[:8]}'

    async def create() -> tuple[ProjectRecord, SpaceRow]:
        row = await run_repo(
            'a test library', lifecycle.building_row_for(slug, display_name=slug, kind='library')
        )
        record = record_from_row(row)
        await lifecycle.create_vector_tables(record)
        spaces = await run_repo('read the spaces', list_spaces, row.id, target=Target.FACE)
        return record, spaces[0]

    record, space = asyncio.run(create())
    return PeopleWorld(pg, replace(record), space)


def put_faces(
    world: PeopleWorld,
    faces: Sequence[tuple[np.ndarray, int]],
    quality: tuple[float, int] = GOOD,
) -> list[int]:
    """Faces with vectors (``(vector, photo n)``), unassigned; their keys in order."""
    photos = [world.photo(n) for _, n in faces]
    analyser = world.sql(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('face_detector', "
        "'people-test', '1', %s) ON CONFLICT DO NOTHING RETURNING analyser_id",
        'e' * 64,
    ) or world.sql("SELECT analyser_id FROM analysers WHERE name = 'people-test'")
    keys = [
        world.sql(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
            "det_score, side_px) VALUES (%s, %s, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}', "
            '%s::real[], %s, %s) RETURNING face_key',
            world.project, photo, analyser[0][0], [0.5] * 10, quality[0], quality[1],
        )[0][0]
        for photo in photos
    ]  # fmt: skip

    async def vectors(session: AsyncSession) -> None:
        rows = [VectorRow(k, [float(x) for x in v]) for k, (v, _) in zip(keys, faces, strict=True)]
        assert world.record.lock_key is not None
        await insert_vectors(session, world.project, world.record.lock_key, world.space, rows)

    world.run(vectors)
    world.fold(keys)
    return keys


# --- the plan tests' library (imported by tests/db/test_face_identity_plans.py) ---------------------

LIBRARY_FACES = 100_000
PERSONS = 2_000
REFERENCE_FACES = 10
PENDING_EVERY = 100
NEIGHBOUR_PHOTOS = 200_000
VIDEO_BACKLOG = 50_000
"""Registered videos not analysed yet: a ``face_detector`` row ``pending`` and no ``face_grouping`` row."""
ANALYSED_VIDEOS = 200
"""Videos whose analysis finished: a ``face_grouping`` row ``pending``, half with their face tracks made."""
OTHER_KINDS = ('detector', 'encoder', 'face_detector', 'text_reader', 'capture_parser')


FACE_DIM = 512
"""The face model's dimension (``arcface_w600k_r50``): the vector rows are as wide as the product's."""
ERASURES = 2_000


@dataclass(frozen=True)
class PeopleSeed:
    project: uuid.UUID
    photo_keys: list[int]
    face_keys: list[int]
    person_keys: list[int]
    analysers: dict[str, int]
    face_table: str


def _analyser(conn: Any, kind: str, name: str) -> int:
    conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
        'ON CONFLICT DO NOTHING',
        (kind, name, 'seed', 'f' * 64),
    )
    return int(
        conn.execute(
            "SELECT analyser_id FROM analysers WHERE kind = %s AND name = %s AND version = 'seed'",
            (kind, name),
        ).fetchone()[0]
    )


def _faces_and_people(conn: Any, project: uuid.UUID, ids: dict[str, int], persons: int) -> None:
    """One face per photo; persons hold faces round robin (every other face has one), three in
    four of those ``assigned``, the rest ``confirmed``; the review band on one face in ten; ten
    reference faces per person."""
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score, '
        "side_px) SELECT project_id, photo_key, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}', "
        'array_fill(0.5::real, ARRAY[10]), 0.9, 80 FROM photos WHERE project_id = %s ORDER BY photo_key',
        (ids['detector'], project),
    )
    conn.execute(
        "INSERT INTO entities (project_id, kind, analyser_id) SELECT %s, 'person', %s "
        'FROM generate_series(1, %s)',
        (project, ids['face_grouping'], persons),
    )
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, state, revision, updated_at) '
        "SELECT entity_key, project_id, 'person', 'active', 1, now() FROM entities "
        "WHERE project_id = %s AND kind = 'person' ORDER BY entity_key",
        (project,),
    )
    numbered = (
        'SELECT f.face_key, f.project_id, row_number() OVER (ORDER BY f.face_key) AS n FROM faces f '
        'WHERE f.project_id = %(p)s'
    )
    people = (
        'SELECT entity_key, row_number() OVER (ORDER BY entity_key) - 1 AS i FROM entities '
        "WHERE project_id = %(p)s AND kind = 'person'"
    )
    conn.execute(
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        'SELECT f.face_key, f.project_id, CASE WHEN f.n %% 2 = 0 THEN e.entity_key END, '
        "CASE WHEN f.n %% 2 = 1 THEN 'unassigned' WHEN f.n %% 8 = 0 THEN 'confirmed' "
        "WHEN f.n %% 10 = 4 THEN 'suggested' ELSE 'assigned' END "
        f'FROM ({numbered}) f JOIN ({people}) e ON e.i = (f.n / 2) %% %(k)s ORDER BY f.face_key',
        {'p': project, 'k': persons},
    )
    conn.execute(
        'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, analyser_id, '
        "weight) SELECT person_entity_key, project_id, 'face', face_key, CASE person_state "
        "WHEN 'suggested' THEN %(review)s ELSE %(grouping)s END, 0.6 FROM face_state "
        "WHERE project_id = %(p)s AND person_state IN ('assigned', 'suggested') ORDER BY face_key",
        {'p': project, 'review': ids['face_review'], 'grouping': ids['face_grouping']},
    )
    conn.execute(
        'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, analyser_id) '
        "SELECT person_entity_key, project_id, 'face', face_key, %(proto)s FROM ("
        'SELECT *, row_number() OVER (PARTITION BY person_entity_key ORDER BY face_key) AS r '
        "FROM face_state WHERE project_id = %(p)s AND person_state = 'assigned') s "
        'WHERE r <= %(refs)s ORDER BY face_key',
        {'p': project, 'proto': ids['face_prototype'], 'refs': REFERENCE_FACES},
    )


def _ledger(conn: Any, project: uuid.UUID, ids: dict[str, int], kinds: Sequence[str]) -> None:
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT photo_key, project_id, 'face_grouping', %s, CASE WHEN photo_key %% %s = 0 "
        "THEN 'pending' ELSE 'done' END FROM photos WHERE project_id = %s ORDER BY photo_key",
        (ids['face_grouping'], PENDING_EVERY, project),
    )
    for kind in kinds:
        conn.execute(
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "SELECT photo_key, project_id, %s, %s, 'done' FROM photos WHERE project_id = %s "
            'ORDER BY photo_key',
            (kind, ids['detector'], project),
        )


def _videos(conn: Any, project: uuid.UUID, ids: dict[str, int]) -> None:
    """The library's videos: :data:`VIDEO_BACKLOG` registered and unanalysed, then :data:`ANALYSED_VIDEOS` at the
    highest keys (the people work list's window), each with a grouping row and one in two with its tracks."""
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source, media_kind) SELECT %s, gen_random_uuid(), decode(repeat('00', 16), "
        "'hex'), 'v/' || n, 10, 640, 480, 1, 'gpu', 'test', 'video' FROM generate_series(1, %s) AS n "
        'ORDER BY n',
        (project, VIDEO_BACKLOG + ANALYSED_VIDEOS),
    )
    numbered = (
        'SELECT photo_key, project_id, row_number() OVER (ORDER BY photo_key) AS rn FROM photos '
        "WHERE project_id = %(p)s AND media_kind = 'video'"
    )
    args = {
        'p': project,
        'detector': ids['detector'],
        'grouping': ids['face_grouping'],
        'n': VIDEO_BACKLOG,
    }
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT photo_key, project_id, 'face_detector', %(detector)s, "
        f"CASE WHEN rn > %(n)s THEN 'done' ELSE 'pending' END FROM ({numbered}) v ORDER BY photo_key",
        args,
    )
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        f"SELECT photo_key, project_id, 'face_grouping', %(grouping)s, 'pending' FROM ({numbered}) v "
        'WHERE rn > %(n)s ORDER BY photo_key',
        args,
    )
    conn.execute(
        'INSERT INTO video_face_tracks (project_id, photo_key, track_no, start_s, end_s, '
        'exemplar_face_key, n_faces) SELECT v.project_id, v.photo_key, 1, 0, 2, f.face_key, 1 '
        f'FROM ({numbered}) v JOIN (SELECT face_key, row_number() OVER (ORDER BY face_key) AS fr FROM '
        '(SELECT face_key FROM faces WHERE project_id = %(p)s ORDER BY face_key LIMIT 300) q) f '
        'ON f.fr = v.rn - %(n)s WHERE v.rn > %(n)s AND v.rn %% 2 = 0 ORDER BY v.photo_key',
        args,
    )


def _face_vectors(conn: Any, project: uuid.UUID, app_role: str) -> str:
    """The library's face vector table, made by the product's DDL, one vector per face."""
    from src.db import vector_ddl

    lock_key = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()[0]
    for statement in vector_ddl.create_statements(
        lock_key, 'face', 'face_plan', FACE_DIM, app_role=app_role
    ):
        conn.execute(statement)
    table = vector_ddl.qualified(lock_key, 'face', 'face_plan')
    conn.execute(
        f'INSERT INTO {table} (subject_key, project_id, embedding) '  # nosec B608  built by the DDL
        'SELECT face_key, project_id, array_fill(0.1::real, ARRAY[%s])::halfvec FROM faces '
        'WHERE project_id = %s ORDER BY face_key',
        (FACE_DIM, project),
    )
    return table


def _erasures(conn: Any, projects: Sequence[uuid.UUID], persons: Sequence[int]) -> None:
    """Finished erasures of both projects, and one running forget of a library person."""
    for project in projects:
        conn.execute(
            'INSERT INTO erasure_jobs (project_id, subject_kind, photo_keys, state) '
            "SELECT %s, 'photo', ARRAY[n], 'done' FROM generate_series(1, %s) n",
            (project, ERASURES),
        )
    conn.execute(
        'INSERT INTO erasure_jobs (project_id, subject_kind, entity_key, state) '
        "VALUES (%s, 'person', %s, 'running')",
        (projects[0], persons[0]),
    )


def seed_people(conn: Any, *, app_role: str) -> PeopleSeed:
    """The library of :data:`LIBRARY_FACES` faces and its persons, beside the neighbour's."""
    from _plan_seed import analyse, photos_only
    from _research_seed import make_project

    ids = {
        'detector': _analyser(conn, 'face_detector', 'people-seed'),
        **{n: _analyser(conn, 'face_grouping', n) for n in ('face_grouping', 'face_review')},
        'face_prototype': _analyser(conn, 'face_grouping', 'face_prototype'),
    }
    project = make_project(conn, f'people-{uuid.uuid4().hex[:8]}')
    conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
    photos_only(conn, project, LIBRARY_FACES, spread=True)
    other = make_project(conn, f'people-nb-{uuid.uuid4().hex[:8]}')
    photos_only(conn, other, NEIGHBOUR_PHOTOS, spread=True)
    for p, persons in ((project, PERSONS), (other, PERSONS * 2)):
        _faces_and_people(conn, p, ids, persons)
    _ledger(conn, project, ids, OTHER_KINDS)
    _ledger(conn, other, ids, OTHER_KINDS[:3])
    _videos(conn, project, ids)
    table = _face_vectors(conn, project, app_role)
    first_person = conn.execute(
        "SELECT min(entity_key) FROM entities WHERE project_id = %s AND kind = 'person'", (project,)
    ).fetchone()[0]
    _erasures(conn, [project, other], [first_person])
    analyse(
        conn, 'photos', 'faces', 'face_state', 'entities', 'entity_state', 'entity_edges',
        'analysis_ledger', 'analysers', 'erasure_jobs', 'video_face_tracks', table,
    )  # fmt: skip

    def keys(sql: str) -> list[int]:
        return [r[0] for r in conn.execute(sql, (project,))]

    return PeopleSeed(
        project,
        keys('SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 1000'),
        keys('SELECT face_key FROM faces WHERE project_id = %s ORDER BY face_key LIMIT 1000'),
        keys(
            "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'person' "
            'ORDER BY entity_key LIMIT 3'
        ),
        ids,
        table,
    )


def text_world(conn: Any, people: PeopleSeed) -> None:
    """A search copy and one whole-photo text line for every photo of the library (a thousand
    different words), and a client identifier on one photo in ten."""
    conn.execute(
        'INSERT INTO photo_search (photo_key, project_id, doc) SELECT photo_key, project_id, '
        "to_tsvector('simple', 'word' || (photo_key %% 1000) || ' sign') FROM photos "
        'WHERE project_id = %s ON CONFLICT (photo_key) DO NOTHING',
        (people.project,),
    )
    conn.execute(
        'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
        "SELECT project_id, photo_key, %s, 0, 'word' || (photo_key %% 1000) || ' sign', "
        "'{0.1,0.1,0.2,0.2}' FROM photos WHERE project_id = %s",
        (people.analysers['detector'], people.project),
    )
    conn.execute(
        "UPDATE photos SET source_identifier = 'client-' || photo_key WHERE project_id = %s "
        'AND photo_key %% 10 = 0',
        (people.project,),
    )
    conn.execute('ANALYZE photo_search')
    conn.execute('ANALYZE text_lines')
    conn.execute('ANALYZE photos')
