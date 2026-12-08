"""A small library with meaning entities, their stored matches and the ledger of the meanings build.

Writes what lane L-C7b's build writes (one entity of kind ``meaning`` and one ``meaning_details`` row per
meaning, an ``entity_edges`` row per match folded into ``membership_state`` by ``store_memberships``, a
``meanings`` ledger row per photo) through the product's own repositories, so the readers of lane L-C7a
are tested on what the build leaves behind. Database tier (pending the wave run).
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.db.repos.gallery_state import create_machine_entity, store_memberships
from src.db.session import async_session_factory, project_tx


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_organise_seed import OrganiseWorld, organise_world


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass
class MeaningWorld:
    base: OrganiseWorld
    keys: dict[str, int] = field(default_factory=dict)
    """meaning name -> entity key."""
    _analyser: int | None = None

    @property
    def project(self) -> uuid.UUID:
        return self.base.project

    def photo(self, n: int) -> int:
        return self.base.keys[n]

    def run[T](self, fn: Callable[[AsyncSession], Awaitable[T]]) -> T:
        async def go() -> T:
            async with async_session_factory()() as session, project_tx(session, self.project):
                return await fn(session)

        return asyncio.run(go())

    def analyser(self) -> int:
        if self._analyser is None:

            async def make(session: AsyncSession) -> int:
                return await get_or_create_analyser(
                    session, kind='meanings', name='meaning_set', version='1@test@1', params={}
                )

            self._analyser = self.run(make)
        return self._analyser

    def meaning(
        self, name: str, kind: str = 'theme', *, active: bool = True, mode: str = 'photo'
    ) -> int:
        """A meaning entity with its state row (member count 0) and its details row."""
        analyser = self.analyser()

        async def make(session: AsyncSession) -> int:
            ref = await create_machine_entity(
                session, self.project, 'meaning', name, {'analyser_id': analyser}
            )
            await session.execute(
                text(
                    'INSERT INTO meaning_details (entity_key, project_id, meaning_kind, mode, '
                    'active, document_revision) VALUES (:k, :project, :kind, :mode, :active, 1)'
                ),
                {
                    'k': ref.entity_key,
                    'project': self.project,
                    'kind': kind,
                    'mode': mode,
                    'active': active,
                },
            )
            return ref.entity_key

        key = self.run(make)
        self.keys[name] = key
        return key

    def match(self, name: str, photos: Sequence[int], weight: float = 0.3) -> None:
        """Machine matches of the meaning ``name``, folded into ``membership_state``."""
        entity, analyser = self.keys[name], self.analyser()
        keys = [self.photo(n) for n in photos]

        async def put(session: AsyncSession) -> None:
            await session.execute(
                text(
                    'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
                    "analyser_id, weight) SELECT :e, :project, 'photo', k, :a, :w FROM unnest(CAST(:ks AS bigint[])) k "
                    'ON CONFLICT ON CONSTRAINT pk_entity_edges DO UPDATE SET weight = EXCLUDED.weight'
                ),
                {'e': entity, 'project': self.project, 'a': analyser, 'w': weight, 'ks': keys},
            )
            await store_memberships(session, self.project, [(entity, k) for k in keys])

        self.run(put)

    def seen(self, photos: Sequence[int], state: str = 'done') -> None:
        """The ``meanings`` ledger row of each photo."""
        analyser = self.analyser()
        entries = [LedgerEntry(self.photo(n), 'meanings', analyser, state) for n in photos]

        async def put(session: AsyncSession) -> None:
            await record_ledger(session, self.project, entries)

        self.run(put)


def meaning_world(pg: Any, slug: str = 'meanings', photos: int = 12) -> MeaningWorld:
    return MeaningWorld(organise_world(pg, slug, photos))
