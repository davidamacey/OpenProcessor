"""The policy of text on an object: read it, create it, change its mode.

A project with no row reads as ``raw`` (text on an object is read by default); the first ``PUT``
(``expected_revision`` 0) creates the row and later ones carry the revision they read. The mode a project asks for may not be above the
deployment ceiling (``OP_IDENTITY_TEXT_MAX_MODE``); the mode it gets is the lower of the two
(:func:`src.config.identity_text.effective_mode`). Going from ``raw`` to ``off`` keeps what is stored
until a purge (``./openprocessor identity-text purge``): this module deletes nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.identity_text import MODES, effective_mode, identity_text_ceiling
from src.db.repos.config import DEFAULT_ACTOR
from src.db.repos.identity_text_policies import (
    PolicyRevisionConflictError,
    PolicyRow,
    put_policy,
    read_policy,
)
from src.db.session import project_tx
from src.schemas.curation.library_identity_text import (
    MODES_OFFERED,
    IdentityTextPolicy,
    IdentityTextPolicyUpdate,
)


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


class PolicyRefusedError(ValueError):
    """The policy write is refused: ``status`` and ``code`` are the route's answer (409
    ``revision_conflict``, 422 ``identity_text_mode_above_ceiling``)."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def _wire(row: PolicyRow | None) -> IdentityTextPolicy:
    ceiling = identity_text_ceiling()
    mode = 'raw' if row is None else row.mode
    return IdentityTextPolicy(
        mode=mode,
        ceiling=ceiling,
        effective_mode=effective_mode(mode),
        modes_offered=list(MODES_OFFERED),
        raw_retention_days=None if row is None else row.raw_retention_days,
        revision=0 if row is None else row.revision,
    )


async def get_policy(session: AsyncSession, project_id: uuid.UUID) -> IdentityTextPolicy:
    async with project_tx(session, project_id):
        return _wire(await read_policy(session, project_id))


async def clone_policy(session: AsyncSession, source_id: uuid.UUID, target_id: uuid.UUID) -> bool:
    """Copy the source's mode and retention to the target (sink S12 of text on an object: the mode
    is copied, no reading is). A source with no row leaves the target with none, which reads as
    ``raw``. Returns whether a row was written."""
    async with project_tx(session, source_id):
        source = await read_policy(session, source_id)
    if source is None:
        return False
    async with project_tx(session, target_id):
        current = await read_policy(session, target_id)
        await put_policy(
            session,
            target_id,
            mode=source.mode,
            raw_retention_days=source.raw_retention_days,
            expected_revision=0 if current is None else current.revision,
            by=DEFAULT_ACTOR,
        )
    return True


async def change_policy(
    session: AsyncSession, project_id: uuid.UUID, body: IdentityTextPolicyUpdate
) -> IdentityTextPolicy:
    """Write the policy and answer it as it now reads.

    Raises:
        PolicyRefusedError: the mode is above the ceiling (422), or the revision is stale (409).
    """
    ceiling = identity_text_ceiling()
    if MODES.index(body.mode) > MODES.index(ceiling):
        raise PolicyRefusedError(
            422,
            'identity_text_mode_above_ceiling',
            f'The deployment ceiling is {ceiling}; the mode cannot be {body.mode}.',
        )
    try:
        async with project_tx(session, project_id):
            row = await put_policy(
                session,
                project_id,
                mode=body.mode,
                raw_retention_days=body.raw_retention_days,
                expected_revision=body.expected_revision,
                by=DEFAULT_ACTOR,
            )
    except PolicyRevisionConflictError as exc:
        raise PolicyRefusedError(
            409,
            'revision_conflict',
            f'The policy changed since you read it (revision {exc.current_revision}).',
        ) from exc
    return _wire(row)
