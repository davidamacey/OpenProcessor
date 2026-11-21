"""Shared builders for the near-duplicate engine tests: vectors, a seeded library, the run environment.

A project level reads the record: photos with a frame vector, items with an item vector (member
keys are ``photos.photo_key`` and ``item_state.item_key``). ``Library`` seeds them under readable
names and maps keys back to those names. The core level reads the core global index (a fake
search client) and keys its members by ``image_contents.id``: ``CoreLibrary``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import psycopg

from src.clients.opensearch.names import IndexName
from src.db.repos.embedding_spaces import SpaceRow, list_spaces
from src.db.session import async_session_factory, core_tx
from src.domain.embedding_spaces import Role, Target
from src.domain.wire_ids import to_wire
from src.services.near_duplicates import status
from src.services.near_duplicates.core_group import core_env
from src.services.near_duplicates.plan import LevelPlan
from src.services.near_duplicates.profiles import active_profile
from src.services.near_duplicates.runs import Env
from src.services.projects.store import run_repo

from .conftest import scope_for
from .fake_opensearch import FakeNearDupOpenSearch


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Mapping

    import pytest
    from sqlalchemy.ext.asyncio import AsyncSession

CORE_DIM = 32
GLOBAL = IndexName.GLOBAL.value


def basis(count: int, dim: int = CORE_DIM) -> np.ndarray:
    """``count`` orthonormal directions: two different directions have cosine 0."""
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.normal(size=(dim, count)))
    return q.T.astype(np.float32)


def near(direction: np.ndarray, seed: int) -> list[float]:
    """A vector within cosine ~0.9999 of ``direction``."""
    noise = np.random.default_rng(seed).normal(size=direction.shape).astype(np.float32)
    vec = direction + 0.005 * noise / np.linalg.norm(noise)
    return (vec / np.linalg.norm(vec)).tolist()


def vectors_of(
    groups: Mapping[str, list[str]], singles: list[str], dim: int = CORE_DIM
) -> dict[str, list[float]]:
    """Member name -> vector: one direction per group (its members within cosine ~0.9999), then one
    direction per single."""
    directions = basis(len(groups) + len(singles), dim)
    vectors: dict[str, list[float]] = {}
    seed = 0
    for i, members in enumerate(groups.values()):
        for member in members:
            seed += 1
            vectors[member] = near(directions[i], seed)
    for j, single in enumerate(singles):
        vectors[single] = directions[len(groups) + j].tolist()
    return vectors


def literal(vector: Iterable[float]) -> str:
    return '[' + ','.join(f'{x:.6f}' for x in vector) + ']'


def level_plan_of(space: SpaceRow, level: str) -> LevelPlan:
    """The plan of a project level with the cuts the tests were written for."""
    return LevelPlan(
        level=level,
        space_key=space.space_key,
        vector_table=space.vector_table,
        dim=space.dim,
        dedup_cosine=0.98,
        leak_cosine=0.98,
        k=64,
        max_group_size=1000,
        same_detector_class=level == 'item',
    )


def make_job(pg: Any, project: uuid.UUID | None, kind: str = 'noop') -> uuid.UUID:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(  # type: ignore[index]
            'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, 'jobs', 'queued', interval '1 hour', 'test') RETURNING id",
            (project, kind),
        ).fetchone()[0]


async def _primary_space(project: uuid.UUID, target: Target) -> SpaceRow:
    spaces = await run_repo('read the spaces', list_spaces, project, target=target)
    return next(s for s in spaces if s.role == Role.PRIMARY.value)


async def patch_space_resolution(monkeypatch: pytest.MonkeyPatch, project: uuid.UUID) -> None:
    """Make the status service resolve the project's primary spaces without a bound project."""
    rows = {t: await _primary_space(project, t) for t in (Target.FRAME, Target.ITEM)}

    async def resolved(target: Target, _key: str | None = None) -> SimpleNamespace:
        row = rows[target]
        return SimpleNamespace(
            space_key=row.space_key,
            index_role=row.index_role,
            vector_field=row.vector_field,
            vector_table=row.vector_table,
        )

    monkeypatch.setattr(status, 'embedding_space', resolved)


@dataclass
class Library:
    """A project's seeded photos and items, by name."""

    pg: Any
    project: uuid.UUID
    frame: SpaceRow
    item: SpaceRow
    photos: dict[str, int] = field(default_factory=dict)
    images: dict[str, uuid.UUID] = field(default_factory=dict)
    items: dict[str, int] = field(default_factory=dict)
    crops: dict[str, uuid.UUID] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return self.frame.dim

    def wire(self, name: str) -> str:
        """The wire id (``image_id``) of a seeded photo."""
        return to_wire(self.images[name])

    def crop_wire(self, name: str) -> str:
        """The wire id (``crop_id``) of a seeded item."""
        return to_wire(self.crops[name])

    def photo_names(self, keys: Iterable[int]) -> frozenset[str]:
        by_key = {k: n for n, k in self.photos.items()}
        return frozenset(by_key[k] for k in keys)

    def item_names(self, keys: Iterable[int]) -> frozenset[str]:
        by_key = {k: n for n, k in self.items.items()}
        return frozenset(by_key[k] for k in keys)

    def add_photos(self, vectors: Mapping[str, list[float]]) -> None:
        """One photo per name with its frame vector."""
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            for name, vector in vectors.items():
                image_id = uuid.uuid4()
                row = conn.execute(
                    'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, '
                    'width, height, frame, decode_route, source) '
                    "VALUES (%s, %s, decode(repeat('00', 16), 'hex'), %s, 1, 1, 1, 1, 'x', 'camera') "
                    'RETURNING photo_key',
                    (self.project, image_id, f'k-{image_id.hex}'),
                ).fetchone()
                assert row is not None
                self.photos[name] = row[0]
                self.images[name] = image_id
                self._put(conn, self.frame, row[0], vector)

    def add_items(self, specs: Mapping[str, tuple[str, list[float], str | None]]) -> None:
        """One item per name: ``(photo name, item vector, detector class)``."""
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            for name, (photo, vector, detector_class) in specs.items():
                crop_id = uuid.uuid4()
                row = conn.execute(
                    'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s) '
                    'RETURNING item_key',
                    (self.project, self.photos[photo], crop_id),
                ).fetchone()
                assert row is not None
                conn.execute(
                    'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, '
                    'rank, geometry_source, geometry_revision, class_validated, region_revision, '
                    'created_at, updated_at, detector_class_name) '
                    "VALUES (%s, %s, %s, %s, '{0,0,1,1}', 0.5, 1, 'detector', 0, false, 0, "
                    'now(), now(), %s)',
                    (row[0], self.project, self.photos[photo], crop_id, detector_class),
                )
                # a detection keeps the item in the record: the fold of an item with none deletes it
                conn.execute(
                    'INSERT INTO analysers (kind, name, version, config_sha256) '
                    "VALUES ('detector', 'nd-test', '1', repeat('0', 64)) ON CONFLICT DO NOTHING"
                )
                analyser = conn.execute(
                    "SELECT analyser_id FROM analysers WHERE kind = 'detector' AND name = 'nd-test'"
                ).fetchone()
                assert analyser is not None
                conn.execute(
                    'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, '
                    "class_name, confidence) VALUES (%s, %s, %s, %s, '{0,0,1,1}'::real[], %s, 0.9)",
                    (
                        self.project,
                        self.photos[photo],
                        row[0],
                        analyser[0],
                        detector_class or 'object',
                    ),
                )
                self.items[name] = row[0]
                self.crops[name] = crop_id
                self._put(conn, self.item, row[0], vector)

    def set_vector(self, name: str, vector: list[float]) -> None:
        """Replace the frame vector of a photo."""
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            self._put(conn, self.frame, self.photos[name], vector)

    def drop_vector(self, name: str) -> None:
        """Delete the frame vector of a photo; the photo stays."""
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                f'DELETE FROM {self.frame.vector_table} WHERE subject_key = %s',
                (self.photos[name],),
            )

    def drop_photo(self, name: str) -> None:
        """Delete a photo and its frame vector."""
        self.drop_vector(name)
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            conn.execute('DELETE FROM photos WHERE photo_key = %s', (self.photos[name],))

    def hold_out(self, name: str) -> None:
        """Mark a seeded item held out on its state row (what the fold of a freeze stores)."""
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                'UPDATE item_state SET holdout = true WHERE item_key = %s', (self.items[name],)
            )

    def _put(
        self, conn: psycopg.Connection[Any], space: SpaceRow, key: int, vector: list[float]
    ) -> None:
        conn.execute(
            f'INSERT INTO {space.vector_table} (subject_key, project_id, input_rev, embedding) '
            'VALUES (%s, %s, 0, CAST(%s AS halfvec)) '
            'ON CONFLICT (subject_key) DO UPDATE SET embedding = EXCLUDED.embedding',
            (key, self.project, literal(vector)),
        )

    def snapshot(
        self, run_id: uuid.UUID, purpose: str
    ) -> dict[frozenset[str], tuple[str, uuid.UUID]]:
        """``member names -> (representative name, lineage)`` of one image run's groups."""
        return _snapshot(self.pg, run_id, purpose, self.photo_names)

    def item_snapshot(
        self, run_id: uuid.UUID, purpose: str
    ) -> dict[frozenset[str], tuple[str, uuid.UUID]]:
        return _snapshot(self.pg, run_id, purpose, self.item_names)


async def make_library(pg: Any, project: uuid.UUID) -> Library:
    """An empty library over the project's primary frame and item spaces (the create made their
    vector tables)."""
    return Library(
        pg,
        project,
        await _primary_space(project, Target.FRAME),
        await _primary_space(project, Target.ITEM),
    )


async def seed_images(
    pg: Any, project: uuid.UUID, groups: Mapping[str, list[str]], singles: list[str]
) -> Library:
    """A library of photos: groups of near-identical frames and lone frames."""
    lib = await make_library(pg, project)
    lib.add_photos(vectors_of(groups, singles, lib.dim))
    return lib


async def make_env(pg: Any, lib: Library, *, level: str = 'image') -> Env:
    """The run environment of a project level over the record."""
    scope = scope_for(lib.project)
    async with scope() as session:
        profile = await active_profile(session, lib.project)
    return Env(
        scope=scope,
        project_id=lib.project,
        profile=profile,
        plan=level_plan_of(lib.item if level == 'item' else lib.frame, level),
        job_id=make_job(pg, lib.project),
    )


def _snapshot(
    pg: Any, run_id: uuid.UUID, purpose: str, names: Any
) -> dict[frozenset[str], tuple[str, uuid.UUID]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT g.id, g.representative_id, g.lineage_id, m.member_id FROM near_dup_groups g '
            'JOIN near_dup_members m ON m.group_id = g.id WHERE g.run_id = %s AND g.purpose = %s',
            (run_id, purpose),
        ).fetchall()
    by_group: dict[uuid.UUID, tuple[int, uuid.UUID, set[int]]] = {}
    for gid, rep, lineage, member in rows:
        by_group.setdefault(gid, (rep, lineage, set()))[2].add(member)
    out: dict[frozenset[str], tuple[str, uuid.UUID]] = {}
    for rep, lineage, members in by_group.values():
        (rep_name,) = names([rep])
        out[names(members)] = (rep_name, lineage)
    return out


@asynccontextmanager
async def core_scope() -> AsyncIterator[AsyncSession]:
    """A session over the rows that belong to no project (the core level's scope)."""
    async with async_session_factory()() as session, core_tx(session, 'test'):
        yield session


@dataclass
class CoreLibrary:
    """Core images (``image_contents`` rows with no project) and their vectors in the fake core
    global index, by name."""

    pg: Any
    client: FakeNearDupOpenSearch
    keys: dict[str, int] = field(default_factory=dict)
    image_ids: dict[str, str] = field(default_factory=dict)

    @property
    def docs(self) -> dict[str, dict[str, Any]]:
        return self.client.docs[GLOBAL]

    def add(self, vectors: Mapping[str, list[float]]) -> None:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            for name, vector in vectors.items():
                image_id = f'core-{uuid.uuid4().hex}'
                row = conn.execute(
                    'INSERT INTO image_contents (project_id, imohash, image_id, image_path, '
                    'size_bytes) VALUES (NULL, %s, %s, %s, 1) RETURNING id',
                    (uuid.uuid4().hex, image_id, f'/up/{image_id}.jpg'),
                ).fetchone()
                assert row is not None
                self.keys[name] = row[0]
                self.image_ids[name] = image_id
                self.docs[image_id] = {'global_embedding': vector}

    def doc(self, name: str) -> dict[str, Any]:
        return self.docs[self.image_ids[name]]

    def set_vector(self, name: str, vector: list[float]) -> None:
        self.doc(name)['global_embedding'] = vector

    def names(self, keys: Iterable[int]) -> frozenset[str]:
        by_key = {k: n for n, k in self.keys.items()}
        return frozenset(by_key[k] for k in keys)

    def snapshot(self, run_id: uuid.UUID) -> dict[frozenset[str], tuple[str, uuid.UUID]]:
        return _snapshot(self.pg, run_id, 'dedup', self.names)

    def env(self) -> Env:
        return core_env(self.client, scope=core_scope, job_id=make_job(self.pg, None))  # type: ignore[arg-type]


def new_core_library(pg: Any, vectors: Mapping[str, list[float]]) -> CoreLibrary:
    lib = CoreLibrary(pg, FakeNearDupOpenSearch({GLOBAL: {}}))
    lib.add(vectors)
    return lib
