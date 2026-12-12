"""The policy of plate text: read it, create it, change its mode.

A project with no row reads as ``raw`` (plate text is read by default); the first ``PUT``
(``expected_revision`` 0) creates the row and later ones carry the revision they read. The mode a project asks for may not be above the
deployment ceiling (``OP_PLATE_TEXT_MAX_MODE``); the mode it gets is the lower of the two
(:func:`src.config.plate_text.effective_mode`). A mode change deletes nothing here: a library that turns to
``off`` through :func:`change_policy` has the purge job (``plate_text_purge``) queued in the same request; a
library that turns ``off`` any other way (the deployment ceiling) is found by the periodic check
(:mod:`src.services.periodic.plate_text_purge`); a workspace is purged by ``./openprocessor plate-text
purge``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.plate_text import MODES, effective_mode, plate_text_ceiling
from src.core.exceptions import RequestRejectedError
from src.db.repos.config import DEFAULT_ACTOR
from src.db.repos.privacy_policies import (
    PolicyRevisionConflictError,
    PolicyRow,
    put_policy,
    read_policy,
)
from src.db.session import project_tx
from src.schemas.curation.library_plate_text import (
    MODES_OFFERED,
    PlateTextPolicy,
    PlateTextPolicyUpdate,
)
from src.services.curation.plate_text_mode import project_is_library
from src.services.jobs.service import start_job
from src.services.system_capabilities import plate_text_status


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


PURGE_KIND = 'plate_text_purge'
REQUESTER = 'api'


class PolicyRefusedError(ValueError):
    """The policy write is refused: ``status`` and ``code`` are the route's answer (409
    ``revision_conflict``, 422 ``plate_text_mode_above_ceiling``)."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def _wire(row: PolicyRow | None) -> PlateTextPolicy:
    ceiling = plate_text_ceiling()
    mode = 'raw' if row is None else row.plate_mode
    return PlateTextPolicy(
        mode=mode,
        ceiling=ceiling,
        effective_mode=effective_mode(mode),
        modes_offered=list(MODES_OFFERED),
        raw_retention_days=None if row is None else row.raw_retention_days,
        revision=0 if row is None else row.revision,
    )


async def get_policy(session: AsyncSession, project_id: uuid.UUID) -> PlateTextPolicy:
    async with project_tx(session, project_id):
        return _wire(await read_policy(session, project_id))


async def clone_policy(session: AsyncSession, source_id: uuid.UUID, target_id: uuid.UUID) -> bool:
    """Copy the source's mode and retention to the target (sink S12 of plate text: the mode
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
            plate_mode=source.plate_mode,
            raw_retention_days=source.raw_retention_days,
            expected_revision=0 if current is None else current.revision,
            by=DEFAULT_ACTOR,
        )
    return True


async def _start_purge(session: AsyncSession, project_id: uuid.UUID) -> str | None:
    """Queue the library's purge; the job id, or ``None`` when another text job holds the project's
    exclusive group (``job_busy``): the periodic check starts the purge once that job ends."""
    try:
        started = await start_job(session, PURGE_KIND, project_id, requested_by=REQUESTER)
    except RequestRejectedError as exc:
        if isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy':
            return None
        raise
    return str(started.job.id)


async def change_policy(
    session: AsyncSession, project_id: uuid.UUID, body: PlateTextPolicyUpdate
) -> PlateTextPolicy:
    """Write the policy and answer it as it now reads. A library whose effective mode turns to
    ``off`` here (it was not ``off`` before) gets its purge job queued after the write commits; the
    answer names it in ``purge_job_id``. The job is not run inline.

    Raises:
        PolicyRefusedError: the mode is above the ceiling (422), the revision is stale (409), or a
            library asks for ``raw`` while the plate detector is not installed (409
            ``plate_text_unavailable``: a workspace brings its own detector).
    """
    ceiling = plate_text_ceiling()
    if MODES.index(body.mode) > MODES.index(ceiling):
        raise PolicyRefusedError(
            422,
            'plate_text_mode_above_ceiling',
            f'The deployment ceiling is {ceiling}; the mode cannot be {body.mode}.',
        )
    if body.mode == 'raw':
        async with project_tx(session, project_id):
            asks_library = await project_is_library(session, project_id)
        status = await plate_text_status() if asks_library else None
        if status is not None and not status.available:
            raise PolicyRefusedError(409, 'plate_text_unavailable', status.words)
    try:
        async with project_tx(session, project_id):
            before = await read_policy(session, project_id)
            row = await put_policy(
                session,
                project_id,
                plate_mode=body.mode,
                raw_retention_days=body.raw_retention_days,
                expected_revision=body.expected_revision,
                by=DEFAULT_ACTOR,
            )
            library = await project_is_library(session, project_id)
    except PolicyRevisionConflictError as exc:
        raise PolicyRefusedError(
            409,
            'revision_conflict',
            f'The policy changed since you read it (revision {exc.current_revision}).',
        ) from exc
    policy = _wire(row)
    was_off = effective_mode(None if before is None else before.plate_mode) == 'off'
    if library and policy.effective_mode == 'off' and not was_off:
        return policy.model_copy(update={'purge_job_id': await _start_purge(session, project_id)})
    return policy
