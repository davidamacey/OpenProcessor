"""The privacy settings of a project: read them, create them, change them.

One row holds the plate mode and its retention (the plate switch) and the display action of faces and plates on each
surface. A project with no row reads as plate mode ``raw`` and every action ``show``; the first ``PUT``
(``expected_revision`` 0) creates the row and later ones carry the revision they read. The mode a project asks for may
not be above the deployment ceiling (``OP_PLATE_TEXT_MAX_MODE``); the mode it gets is the lower of the two
(:func:`src.config.plate_text.effective_mode`). A mode change deletes nothing here: a library that turns to ``off``
through :func:`change_policy` has the purge job (``plate_text_purge``) queued in the same request; a library that turns
``off`` any other way (the deployment ceiling) is found by the periodic check
(:mod:`src.services.periodic.plate_text_purge`); a workspace is purged by ``./openprocessor plate-text purge``. A
library that turns back on has its plate passes started (the photo pass and the video follow-up pass), so the photos and
videos that arrived while plates were off are read. A library's face switch (``faces_enabled``) is served here read only: it is changed through the library
settings.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, get_args

from sqlalchemy.exc import SQLAlchemyError

from src.config.plate_text import MODES, effective_mode, plate_text_ceiling
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos.config import DEFAULT_ACTOR
from src.db.repos.privacy_policies import (
    PolicyRevisionConflictError,
    PolicyRow,
    put_policy,
    read_policy,
)
from src.db.session import project_tx
from src.domain import redaction
from src.domain.privacy_display import (
    ACTION_COLUMNS,
    PrivacyValues,
    Subject,
    Surface,
    effective_action,
    parse_values,
)
from src.schemas.curation.library_plate_text import MODES_OFFERED
from src.schemas.curation.privacy import PrivacySettings, PrivacyUpdate, SurfaceActions
from src.services.curation.plate_text_mode import project_is_library
from src.services.jobs.service import start_job
from src.services.library import plate_job
from src.services.library.settings import read_values
from src.services.library.video import objects_job
from src.services.privacy import outbound_sweep
from src.services.system_capabilities import plate_text_status


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

PURGE_KIND: Final = 'plate_text_purge'
REQUESTER: Final = 'api'
SURFACES: Final[tuple[Surface, ...]] = get_args(Surface)


class PolicyRefusedError(ValueError):
    """The write is refused: ``status`` and ``code`` are the route's answer (409 ``revision_conflict``, 409
    ``plate_text_unavailable``, 422 ``plate_text_mode_above_ceiling``)."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def _surfaces(values: PrivacyValues, subject: Subject) -> SurfaceActions:
    return SurfaceActions(**{s: effective_action(values, subject, s) for s in SURFACES})


def values_of(body: PrivacyUpdate) -> PrivacyValues:
    """The six actions of a write, by column."""
    groups: dict[Subject, SurfaceActions] = {'face': body.faces, 'plate': body.plates}
    return parse_values(
        {
            ACTION_COLUMNS[subject, surface]: getattr(groups[subject], surface)
            for subject in groups
            for surface in SURFACES
        }
    )


def _wire(row: PolicyRow | None, *, faces_enabled: bool | None) -> PrivacySettings:
    ceiling = plate_text_ceiling()
    mode = 'raw' if row is None else row.plate_mode
    actions = PrivacyValues() if row is None else row.actions
    return PrivacySettings(
        plate_mode=mode,
        ceiling=ceiling,
        effective_mode=effective_mode(mode),
        modes_offered=list(MODES_OFFERED),
        raw_retention_days=None if row is None else row.raw_retention_days,
        faces=_surfaces(actions, 'face'),
        plates=_surfaces(actions, 'plate'),
        faces_enabled=faces_enabled,
        outbound_covers=redaction.OUTBOUND_COVERS_ENABLED,
        revision=0 if row is None else row.revision,
    )


async def _faces_enabled(
    session: AsyncSession, project_id: uuid.UUID, *, library: bool
) -> bool | None:
    """The library's own face setting; ``None`` for a workspace, which has none. Inside ``project_tx``."""
    return (await read_values(session, project_id)).faces_enabled if library else None


async def get_policy(session: AsyncSession, project_id: uuid.UUID) -> PrivacySettings:
    async with project_tx(session, project_id):
        library = await project_is_library(session, project_id)
        return _wire(
            await read_policy(session, project_id),
            faces_enabled=await _faces_enabled(session, project_id, library=library),
        )


async def clone_policy(session: AsyncSession, source_id: uuid.UUID, target_id: uuid.UUID) -> bool:
    """Copy the source's plate mode, retention and display actions to the target (sink S12 of plate text: the settings
    are copied, no reading is). A source with no row leaves the target with none, which reads as ``raw`` and every
    action ``show``. Returns whether a row was written."""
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
            actions=source.actions,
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


async def _start_plate_passes(project_id: uuid.UUID, revision: int) -> None:
    """The plate passes of a library that turned plates back on: the photo pass and the video follow-up pass, each on
    its own (one that cannot start does not stop the other). The write is committed, so a start that fails (a queue
    that is down) does not undo it; the next photo run's or video analysis' end starts the pass again."""
    for kind, start in (
        (plate_job.JOB_KIND, plate_job.start_for_mode_on),
        (objects_job.JOB_KIND, objects_job.start_for_mode_on),
    ):
        try:
            await start(project_id, revision)
        except (RequestRejectedError, SQLAlchemyError, OSError) as exc:
            logger.warning('plate_pass_not_started', job=kind, revision=revision, error=str(exc))


async def _start_sweep(session: AsyncSession, project_id: uuid.UUID, revision: int) -> None:
    """Start the sweep of the burned copies of a library whose display action changed: the copies of the older
    revision are never served again. The write is committed, so a start that fails does not undo it; the daily tick
    starts the sweep again."""
    try:
        await start_job(
            session,
            outbound_sweep.JOB_KIND,
            project_id,
            requested_by=REQUESTER,
            idempotency_key=f'{outbound_sweep.JOB_KIND}:{project_id}:revision:{revision}',
        )
    except RequestRejectedError as exc:
        if not (isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'):
            logger.warning('outbound_sweep_not_started', revision=revision, error=str(exc))
    except (SQLAlchemyError, OSError) as exc:
        logger.warning('outbound_sweep_not_started', revision=revision, error=str(exc))


async def change_policy(
    session: AsyncSession, project_id: uuid.UUID, body: PrivacyUpdate
) -> PrivacySettings:
    """Write the row and answer it as it now reads. A library whose effective mode turns to ``off`` here (it was
    not ``off`` before) gets its purge job queued after the write commits; the answer names it in ``purge_job_id``.
    A library whose effective mode turns from ``off`` to ``raw`` has its plate pass started. Neither job is run
    inline.

    Raises:
        PolicyRefusedError: the mode is above the ceiling (422), the revision is stale (409), or a
            library asks for ``raw`` while the plate detector is not installed (409
            ``plate_text_unavailable``: a workspace brings its own detector).
    """
    ceiling = plate_text_ceiling()
    if MODES.index(body.plate_mode) > MODES.index(ceiling):
        raise PolicyRefusedError(
            422,
            'plate_text_mode_above_ceiling',
            f'The deployment ceiling is {ceiling}; the mode cannot be {body.plate_mode}.',
        )
    if body.plate_mode == 'raw':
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
                plate_mode=body.plate_mode,
                raw_retention_days=body.raw_retention_days,
                actions=values_of(body),
                expected_revision=body.expected_revision,
                by=DEFAULT_ACTOR,
            )
            library = await project_is_library(session, project_id)
            faces_enabled = await _faces_enabled(session, project_id, library=library)
    except PolicyRevisionConflictError as exc:
        raise PolicyRefusedError(
            409,
            'revision_conflict',
            f'The settings changed since you read them (revision {exc.current_revision}).',
        ) from exc
    policy = _wire(row, faces_enabled=faces_enabled)
    if library and (PrivacyValues() if before is None else before.actions) != row.actions:
        await _start_sweep(session, project_id, row.revision)
    was_off = effective_mode(None if before is None else before.plate_mode) == 'off'
    if library and policy.effective_mode == 'off' and not was_off:
        return policy.model_copy(update={'purge_job_id': await _start_purge(session, project_id)})
    if library and was_off and policy.effective_mode != 'off':
        await _start_plate_passes(project_id, row.revision)
    return policy
