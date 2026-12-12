"""What a re-run of a stored photo does to the record besides attach (slice S8d).

:class:`Replaces` names the earlier output a re-run removes before its new objects are attached;
:func:`redo_moved` gives a kept item whose box token moved (GEOREV, 15a section 6.1) the vector of
the box it has now. Both run inside the group transaction of
:mod:`~src.services.curation.ingest_index`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos.rerun_writes import (
    analyser_ids_named,
    analyser_ids_of_kind,
    analyser_ids_of_pairs,
    delete_detections,
)
from src.db.repos.vectors import VectorRow, delete_vectors, replace_vectors


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.embedding_spaces import SpaceRow


@dataclass(frozen=True)
class Replaces:
    """The earlier output of a re-run that a stored photo loses before its new objects are
    attached: the ``detections`` of the service's detectors (``detectors``) or of the
    open-vocabulary set ``open_vocab_set`` at any revision, except the rows of the prompts in
    ``keep_prompts`` (targets the run did not look at), or of the pose model ``pose_model`` (a detector of its own
    outside the project's list, which a re-detect never replaces), or the boxes of a video's kept still: the
    detections of the analysers ``video_still`` names (the pose model among them) and of every ``video_objects``
    analyser, so a send made with another detector model replaces the earlier items too. A person's claims are never
    touched."""

    detectors: bool = False
    open_vocab_set: str | None = None
    keep_prompts: tuple[str, ...] = ()
    pose_model: str | None = None
    video_still: tuple[int, ...] = ()


async def delete_replaced(
    session: AsyncSession,
    detector_pairs: Sequence[tuple[str, str | None]],
    by_replaces: Mapping[Replaces, Sequence[int]],
) -> None:
    """Delete the earlier detections each ``Replaces`` names on its photos (the photo locks are
    next: ``attach`` takes them, and the fold of every item of the photos finds the items that lost
    their last detection). ``detector_pairs`` are the (name, version) of the service's detectors."""
    for replaces, keys in by_replaces.items():
        ids: list[int] = []
        if replaces.detectors:
            ids += await analyser_ids_of_pairs(
                session, 'detector', [(n, v or '') for n, v in detector_pairs]
            )
        if replaces.open_vocab_set is not None:
            ids += await analyser_ids_named(session, 'open_vocab', replaces.open_vocab_set)
        if replaces.pose_model is not None:
            ids += await analyser_ids_named(session, 'detector', replaces.pose_model)
        if replaces.video_still:
            kind_ids = await analyser_ids_of_kind(session, 'video_objects')
            ids += sorted({*replaces.video_still, *kind_ids})
        await delete_detections(session, keys, ids, keep_prompts=replaces.keep_prompts)


async def redo_moved(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    space: SpaceRow,
    kept: Mapping[int, tuple[list[float] | None, str]],
    before: Mapping[int, int],
    now: Mapping[int, int],
) -> list[tuple[int, str]]:
    """Replace the vector of each kept item whose box token changed (``before`` to ``now``) with the
    run's (``kept``: item key to its vector and its gap reason); an item the run has no vector for
    loses its old one, and is returned as a gap. An item that is gone (``now`` lacks it) was cleaned
    up by ``attach``."""
    moved = [k for k, rev in before.items() if k in now and now[k] != rev]
    fresh = [
        VectorRow(k, vector, now[k])
        for k in moved
        if (vector := (kept.get(k) or (None,))[0]) is not None
    ]
    renewed = {row.subject_key for row in fresh}
    stale = [k for k in moved if k not in renewed]
    await replace_vectors(session, project, lock_key, space, fresh)
    await delete_vectors(session, lock_key, [space], stale)
    return [(k, kept[k][1] if k in kept else 'not_selected') for k in stale]


__all__ = ['Replaces', 'delete_replaced', 'redo_moved']
