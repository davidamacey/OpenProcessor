"""The fenced flip of a target's primary space (embeddings plan 5.5).

One transaction demotes the old primary and promotes the candidate, each guarded by the
``revision`` read at the start (a concurrent flip or status move makes the fence fail with 409),
then bumps ``projects.config_epoch`` so every worker re-resolves its spaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import embedding_spaces as repo
from src.db.session import project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class FlipResult:
    primary: repo.SpaceRow
    previous: repo.SpaceRow | None
    config_epoch: int


type AfterFlip = Callable[[AsyncSession, list[FlipResult]], Awaitable[None]]
"""What :func:`promote_all` runs inside its transaction once every target has flipped."""


async def promote_all(
    session: AsyncSession,
    project_id: uuid.UUID,
    keys: Sequence[tuple[Target, str]],
    *,
    force: bool = False,
    retire_previous: bool = False,
    in_transaction: AfterFlip | None = None,
) -> list[FlipResult]:
    """Make each ``(target, key)`` the primary space of its target in ONE transaction.

    Each flip is fenced: 409 ``embedding_space_not_ready`` unless the candidate is ``ready``; 409
    ``embedding_evaluation_missing`` unless an evaluation run for (current primary, candidate)
    exists, which ``force=True`` waives (RD-35); promoting the current primary is refused too
    (nothing would change). Any refusal rolls all of them back, and ``config_epoch`` is bumped
    once (every result carries it). A library's encoder switch flips its
    frame, item and box spaces together this way, so a reader never sees half of them. With
    ``retire_previous`` each demoted primary also moves ``ready -> retiring`` in the same
    transaction (its ``previous`` is that retiring row), so demoting and retiring succeed or fail
    together and the caller only has to queue the clear runs.

    A single flip is a list of one. ``in_transaction`` runs once the fences have held and the epoch
    is bumped, still inside the transaction: what it writes commits with the flip, and an error
    it raises rolls the flip back (the caller queues the jobs that follow a flip this way, so the
    library is never primary on the new space with those jobs missing).
    """
    async with project_tx(session, project_id):
        flipped = [
            await _flip_one(
                session, project_id, target, key, force=force, retire_previous=retire_previous
            )
            for target, key in keys
        ]
        epoch = await repo.bump_config_epoch(session, project_id)
        results = [FlipResult(primary=p, previous=d, config_epoch=epoch) for p, d in flipped]
        if in_transaction is not None:
            await in_transaction(session, results)
        return results


async def _flip_one(
    session: AsyncSession,
    project_id: uuid.UUID,
    target: Target,
    key: str,
    *,
    force: bool,
    retire_previous: bool = False,
) -> tuple[repo.SpaceRow, repo.SpaceRow | None]:
    """The fenced demote-and-promote of one target, inside the caller's ``project_tx``: the new
    primary and the old one (now optional, or retiring), or ``None`` when the target had no
    primary."""
    candidate = await repo.get_space(session, project_id, target, key)
    if candidate is None:
        raise EmbeddingSpaceError(
            'embedding_space_not_found', f'no {target.value} space {key}', status=404
        )
    if candidate.role is Role.PRIMARY:
        raise EmbeddingSpaceError(
            'embedding_space_already_primary', f'{key} is already the primary'
        )
    if candidate.status is not Status.READY:
        raise EmbeddingSpaceError(
            'embedding_space_not_ready', f'{key} is {candidate.status.value}, not ready'
        )
    old = await repo.get_primary_space(session, project_id, target)
    if (
        old is not None
        and not force
        and not await repo.has_evaluation(session, project_id, old.id, candidate.id)
    ):
        raise EmbeddingSpaceError(
            'embedding_evaluation_missing',
            f'no evaluation of {key} against {old.space_key}; run one or pass force',
        )
    demoted = None
    if old is not None:
        demoted = await repo.set_role(
            session, old.id, expected_revision=old.revision, role=Role.OPTIONAL
        )
        if demoted is None:
            raise EmbeddingSpaceError(
                'embedding_space_changed', f'{old.space_key} changed during the flip'
            )
        if retire_previous:
            demoted = await repo.move_status(
                session, old.id, expected=Status.READY, to=Status.RETIRING
            )
            if demoted is None:
                raise EmbeddingSpaceError(
                    'embedding_space_changed', f'{old.space_key} changed during the flip'
                )
    promoted = await repo.set_role(
        session, candidate.id, expected_revision=candidate.revision, role=Role.PRIMARY
    )
    if promoted is None:
        raise EmbeddingSpaceError('embedding_space_changed', f'{key} changed during the flip')
    return promoted, demoted
