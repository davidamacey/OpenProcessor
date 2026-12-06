"""The vector-table side of the re-index job (15c slice S3, I10): the ``ReindexIndex`` over the record.

A run reads the subjects of the space's target from the record in key order
(:mod:`src.db.repos.reindex_reads`), and a batch's vectors go in through the vectors repository
(:func:`~src.db.repos.vectors.replace_vectors`, :func:`~src.db.repos.vectors.replace_box_vectors`),
each against the revision the page read: a subject that moved since is skipped and left for the next
pass. A subject the encoder could not embed gets a ``vector_gaps`` row. After the fill the space's
vchordrq index is built concurrently, its lists sized for the rows the table holds, swapped in and checked
valid before the space can become ``ready`` (:mod:`src.services.vector_index.build`); the spec it was built
with is recorded on the space. A ``relist`` run does only that, for a ready space with no valid index or one that outgrew its lists.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos import embedding_spaces as repo, reindex_reads as reads
from src.db.repos.items import lock_items
from src.db.repos.vectors import VectorRow, record_gaps, replace_box_vectors, replace_vectors
from src.db.session import async_session_factory, project_tx
from src.db.vector_names import lock_key_of
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.embedding_spaces import Status, Target
from src.services.embedding_spaces import ddl
from src.services.embedding_spaces.reindex import (
    STATE_FAILED,
    DocRef,
    Outcome,
    ReindexIndex,
    ReindexMode,
    VectorWrite,
)
from src.services.vector_index import build


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SAMPLE_OVERSAMPLE = 10
"""A page sample returns whole pages (about three rows of a 1,024-dimension vector): ask for ten times
the rows wanted and keep the first."""


def _photo(doc: reads.ReadDoc) -> PhotoFile | None:
    if doc.content_sha256 is None:
        return None
    return PhotoFile(doc.storage_key, ContentRef(doc.size_bytes, doc.imohash, doc.content_sha256))


def _ref(doc: reads.ReadDoc) -> DocRef:
    return DocRef(doc.key, doc.bbox, doc.input_rev, _photo(doc))


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.strip('[]').split(',')]


class RecordReindexIndex(ReindexIndex):
    """Fills one space's table from the record; every call is its own short transaction."""

    @staticmethod
    def _no_scope(scope: Mapping[str, Any]) -> None:
        if scope:
            msg = f'the re-index scope {sorted(scope)} is not supported'
            raise ValueError(msg)

    async def prepare(self, space: repo.SpaceRow) -> None:
        await ddl.create_space_tables(lock_key_of(space.vector_table), [space])

    async def count(self, space: repo.SpaceRow, mode: ReindexMode, scope: Mapping[str, Any]) -> int:
        self._no_scope(scope)
        async with async_session_factory()() as session, project_tx(session, space.project_id):
            total = await reads.count_subjects(session, space.project_id, space.target)
            if mode is not ReindexMode.BACKFILL:
                return total
            return max(0, total - await reads.count_stored(session, space.vector_table))

    async def page(
        self,
        space: repo.SpaceRow,
        mode: ReindexMode,
        scope: Mapping[str, Any],
        after: int | None,
        size: int,
    ) -> list[DocRef]:
        self._no_scope(scope)
        async with async_session_factory()() as session, project_tx(session, space.project_id):
            docs = await reads.page_docs(
                session,
                space.project_id,
                space.target,
                space.vector_table,
                after=0 if after is None else after,
                limit=size,
                missing_only=mode is ReindexMode.BACKFILL,
            )
        return [_ref(d) for d in docs]

    async def write(
        self, space: repo.SpaceRow, writes: Sequence[VectorWrite]
    ) -> dict[int, Outcome]:
        project = space.project_id
        keys = [w.key for w in writes]
        async with async_session_factory()() as session, project_tx(session, project):
            if space.target is Target.ITEM:
                await lock_items(session, keys)
            elif space.target is Target.BOX:
                await lock_items(session, await reads.item_keys_of_boxes(session, project, keys))
            now = await reads.current_revisions(session, project, space.target, keys)
            outcomes: dict[int, Outcome] = {}
            live: list[VectorWrite] = []
            for w in writes:
                if w.key not in now:
                    outcomes[w.key] = 'missing'
                elif now[w.key] != w.input_rev:
                    outcomes[w.key] = 'moved'
                else:
                    outcomes[w.key] = 'written'
                    live.append(w)
            if space.target is Target.BOX:
                await replace_box_vectors(
                    session, project, space.space_key, [(w.key, w.vector) for w in live]
                )
            else:
                await replace_vectors(
                    session,
                    project,
                    lock_key_of(space.vector_table),
                    space,
                    [VectorRow(w.key, w.vector, w.input_rev) for w in live],
                )
        return outcomes

    async def mark(self, space: repo.SpaceRow, keys: Sequence[int], state: str) -> None:
        """A subject that could not be embedded says why; one that moved writes nothing (it has no
        vector, which is what the table says)."""
        if state != STATE_FAILED or not keys:
            return
        async with async_session_factory()() as session, project_tx(session, space.project_id):
            await record_gaps(
                session, space.project_id, space.id, [(k, STATE_FAILED) for k in keys]
            )

    async def count_with_vector(self, space: repo.SpaceRow) -> int:
        async with async_session_factory()() as session, project_tx(session, space.project_id):
            return await reads.count_stored(session, space.vector_table)

    async def sample(self, space: repo.SpaceRow, size: int) -> list[DocRef]:
        async with async_session_factory()() as session, project_tx(session, space.project_id):
            held = await reads.count_stored(session, space.vector_table)
            if held == 0:
                return []
            percent = min(100.0, max(0.0001, 100.0 * size * SAMPLE_OVERSAMPLE / held))
            keys = await reads.sample_keys(session, space.vector_table, size, percent=percent)
            docs = await reads.docs_by_keys(session, space.project_id, space.target, keys)
        return [_ref(d) for d in docs]

    async def read_vectors(
        self, space: repo.SpaceRow, keys: Sequence[int]
    ) -> dict[int, Sequence[float]]:
        async with async_session_factory()() as session, project_tx(session, space.project_id):
            stored = await reads.stored_texts(session, space.vector_table, keys)
        return {k: _floats(v) for k, v in stored.items()}

    async def finish(self, space: repo.SpaceRow) -> None:
        rows = await self.count_with_vector(space)
        spec = space.vector_index.sized(rows=rows, dim=space.dim)
        await build.build_index(space.vector_table, spec)
        if spec != space.vector_index:
            async with async_session_factory()() as session, project_tx(session, space.project_id):
                await repo.set_vector_index(session, space.project_id, space.id, spec)

    async def clear(self, space: repo.SpaceRow) -> None:
        """``failed`` empties the table (the fill starts again); ``retiring`` drops it."""
        if space.status is Status.RETIRING:
            await build.retire_table(
                lock_key_of(space.vector_table), space.target.value, space.space_key
            )
        else:
            await build.reset_table(space.vector_table)


__all__ = ['RecordReindexIndex']
