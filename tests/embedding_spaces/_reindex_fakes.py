"""An in-memory index and a counting encoder for the re-index job tests (no OpenSearch, no Triton)."""

from __future__ import annotations

import uuid
from collections import Counter
from typing import Any

import psycopg
from sqlalchemy.orm import Session

from src.db.repos import embedding_spaces as repo
from src.db.vector_ddl import TARGET_CODES
from src.domain.embedding_spaces import Target, index_role_for
from src.services.embedding_spaces.catalog import sync_catalog
from src.services.embedding_spaces.reindex import DocRef, Outcome, ReindexMode, VectorWrite
from tests._legacy_space_names import physical_names


KEY = 'mobileclip2_s2'


def seed_space(
    pg: Any, project: uuid.UUID, *, status: str = 'pending', target: Target = Target.ITEM
) -> uuid.UUID:
    """A candidate space of the shipped catalog's first image model, inserted past the service."""
    with Session(pg.engine('app')) as session:
        sync_catalog(session)
    names = physical_names(KEY, target)
    space = uuid.uuid4()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        version = conn.execute(
            'SELECT id, native_dim FROM embedding_model_versions WHERE model_key = %s AND version = 1',
            (KEY,),
        ).fetchone()
        assert version is not None
        conn.execute(
            'INSERT INTO embedding_spaces (id, project_id, space_key, model_version_id, target, dim, '
            'role, status, index_role, vector_field, state_field, nested_path, vector_table, vector_index, '
            "created_by) VALUES (%s, %s, %s, %s, %s, %s, 'candidate', %s, %s, %s, %s, %s, "
            "(SELECT 'vec.v' || lock_key || '_' || %s || '_' || %s FROM projects WHERE id = %s), "
            "'{}'::jsonb, 'test')",
            (
                space,
                project,
                KEY,
                version[0],
                target.value,
                version[1],
                status,
                index_role_for(target),
                names.vector_field,
                names.state_field,
                names.nested_path,
                TARGET_CODES[target],
                KEY,
                project,
            ),
        )
    return space


def vector_for(key: int) -> list[float]:
    return [1.0, (key % 7) / 7, (key % 11) / 11]


class FakeIndex:
    """Subjects ``1..count`` in key order; one whose revision moved after it was read is skipped."""

    def __init__(self, count: int) -> None:
        self.rev: dict[int, int] = dict.fromkeys(range(1, count + 1), 0)
        self.vectors: dict[int, list[float]] = {}
        self.gaps: dict[int, str] = {}
        self.mapped: list[str] = []
        self.finished: list[str] = []
        self.on_write: Any = None

    async def prepare(self, space: Any) -> None:
        self.mapped.append(space.vector_table)

    def _keys(self, mode: ReindexMode) -> list[int]:
        keys = sorted(self.rev)
        if mode is ReindexMode.BACKFILL:
            keys = [k for k in keys if k not in self.vectors]
        return keys

    async def count(self, _space: Any, mode: ReindexMode, _scope: Any) -> int:
        return len(self._keys(mode))

    async def page(
        self, _space: Any, mode: ReindexMode, _scope: Any, after: int | None, size: int
    ) -> list[DocRef]:
        keys = [k for k in self._keys(mode) if after is None or k > after][:size]
        return [DocRef(k, input_rev=self.rev[k]) for k in keys]

    async def write(self, _space: Any, writes: Any) -> dict[int, Outcome]:
        if self.on_write is not None:
            self.on_write(self)
        out: dict[int, Outcome] = {}
        for w in writes:
            if w.key not in self.rev:
                out[w.key] = 'missing'
            elif self.rev[w.key] != w.input_rev:
                out[w.key] = 'moved'
            else:
                self.vectors[w.key] = list(w.vector)
                self.gaps.pop(w.key, None)
                out[w.key] = 'written'
        return out

    async def mark(self, _space: Any, keys: Any, state: str) -> None:
        if state == 'failed':
            for k in keys:
                self.gaps[k] = state

    async def count_with_vector(self, _space: Any) -> int:
        return len(self.vectors)

    async def sample(self, _space: Any, _size: int) -> list[DocRef]:
        return [DocRef(k, input_rev=self.rev[k]) for k in sorted(self.vectors)[-5:]]

    async def read_vectors(self, _space: Any, keys: Any) -> dict[int, list[float]]:
        return {k: self.vectors[k] for k in keys if k in self.vectors}

    async def finish(self, space: Any) -> None:
        self.finished.append(space.vector_table)

    async def clear(self, _space: Any) -> None:
        self.vectors.clear()
        self.gaps.clear()


class CountingEncoder:
    """Counts encodes per subject; ``die_at`` raises SystemExit (a killed worker) at that call."""

    def __init__(self, *, die_at: int | None = None, skip: frozenset[int] = frozenset()) -> None:
        self.calls: Counter[int] = Counter()
        self.die_at = die_at
        self.skip = skip
        self._n = 0

    async def encode(self, _space: Any, docs: Any) -> dict[int, list[float]]:
        self._n += 1
        if self.die_at is not None and self._n == self.die_at:
            raise SystemExit(1)
        for d in docs:
            self.calls[d.key] += 1
        return {d.key: vector_for(d.key) for d in docs if d.key not in self.skip}


__all__ = ['KEY', 'CountingEncoder', 'FakeIndex', 'VectorWrite', 'repo', 'seed_space', 'vector_for']
