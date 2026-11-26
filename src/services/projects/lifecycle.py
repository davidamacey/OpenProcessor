"""Project lifecycle service: create / patch / archive / unarchive /
clone_settings / delete (dry-run and guarded).

See the project-isolation design §4, §7, the
owner decision in §13 (D5 ``default`` is undeletable), and
the Cropwright rev-3 deltas 2 (envelope + revision), 3 (list membership,
implemented in P1's projects wire models), 10 (delete fits a proxy
timeout) and 11 (structured refusals). There is no unscoped alias and no back-compat shim anywhere in
this module (owner decision, 2026-09-26): every route this backs lives
only under the global router or a project's scoped prefix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.installed_tiers import PROJECT_TIERS, tiers_command_list, workspace_tiers_missing
from src.config.project_context import bind_project
from src.config.projects import (
    ARCHIVABLE_STATUSES,
    UNARCHIVABLE_STATUSES,
    ProjectRecord,
    is_valid_slug,
)
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import projects as repo
from src.db.repos.embedding_spaces import list_spaces
from src.services.embedding_spaces.ddl import create_space_tables
from src.services.jobs.service import StartResult, start_job
from src.services.projects.create_stages import CreateStages
from src.services.projects.lifecycle_checks import (
    _last_active_check,
    _require_revision,
    _require_transition,
    blocking_jobs,
    busy_message,
    require_not_reserved,
)
from src.services.projects.records import new_project_for, record_from_row
from src.services.projects.registry import get_project_registry
from src.services.projects.store import (
    create_with_default_spaces,
    find_row,
    get_row,
    rejection_for,
    run_repo,
)
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)


async def _resolve_existing(slug: str) -> ProjectRecord | None:
    registry = get_project_registry()
    await registry.ensure_fresh()
    return registry.get(slug)


def _require_found(record: ProjectRecord | None, slug: str) -> ProjectRecord:
    if record is None:
        raise rejection(404, 'project_not_found', f"no project named '{slug}'", project=slug)
    return record


async def _get_mutable_record(slug: str) -> ProjectRecord:
    """The stored record, read fresh from the database (never the snapshot); a reserved project
    is refused, so every mutator that starts here leaves the built-in library alone."""
    record = record_from_row(await get_row(slug))
    require_not_reserved(record)
    return record


def _require_project_tiers() -> None:
    """A workspace needs the ``curation`` tier; refuse with the one installer command that adds the
    project tiers (409: the install's state conflicts with the request)."""
    missing = workspace_tiers_missing()
    if 'curation' not in missing:
        return
    raise rejection(
        409,
        'project_tiers_off',
        'This install has the photo library only. Workspaces for labelling and training need the '
        f'tiers {", ".join(PROJECT_TIERS)}: run the installer again with '
        f'--tiers {tiers_command_list()}.',
    )


async def validate_create(
    *,
    slug: str,
    clone_settings_from: str | None = None,
    clone_axes: list[str] | None = None,
    stages: CreateStages | None = None,
    kind: str = 'workspace',
) -> None:
    """Every refusal a create can raise before its first write.

    A refused create burns no slug and leaves no dirs. ``kind`` is the project kind; the other
    creators (a send's new target, a combine) make workspaces, so the default is the workspace."""
    stages = stages or CreateStages()
    with stages.stage('project_create_validate'):
        if not is_valid_slug(slug):
            raise rejection(
                422, 'slug_invalid', f"'{slug}' is not a valid project slug", project=slug
            )
        if kind == 'workspace':
            _require_project_tiers()

        if clone_settings_from:
            from src.services.projects.clone_validate import _validate_clone_source

            await _validate_clone_source(
                target_slug=slug, from_slug=clone_settings_from, axes=clone_axes
            )


def building_row_for(
    slug: str,
    *,
    display_name: str,
    description: str = '',
    origin: dict | None = None,
    kind: str = 'workspace',
) -> Callable[[AsyncSession], Awaitable[repo.ProjectRow]]:
    """The ``building`` project row and its default spaces, as a ``start_job(with_rows=...)``-ready
    write. The slug claim inside the transaction is the one duplicate check: a second creator of
    the same slug waits for the first and loses with 409 ``slug_taken`` (or ``slug_retired``)."""
    new = new_project_for(
        slug, display_name=display_name, description=description, origin=origin, kind=kind
    )

    async def write(session: AsyncSession) -> repo.ProjectRow:
        return await create_with_default_spaces(session, new)

    return write


async def create_vector_tables(record: ProjectRecord) -> list[str]:
    """The vector tables of the new project's spaces (the ones its create transaction stored), made
    once here and never at write time; the tables created."""
    if record.id is None or record.lock_key is None:
        msg = f"project '{record.slug}' has no database row, so it cannot have vector tables"
        raise RuntimeError(msg)
    spaces = await run_repo('read the spaces of a new project', list_spaces, record.id)
    return await create_space_tables(record.lock_key, spaces)


async def claim_project(
    *,
    slug: str,
    display_name: str,
    description: str = '',
    clone_settings_from: str | None = None,
    clone_axes: list[str] | None = None,
    origin: dict | None = None,
    stages: CreateStages | None = None,
) -> ProjectRecord:
    """Validate and write the ``building`` row (Postgres first), nothing else.

    No directory, vector table or clone is made: those need the ``op_vector`` role, which only the
    job workers hold, so an API request that claims a slug leaves :func:`build_project` to a job.
    ``origin`` is stored on the row (a combine's target names its sources)."""
    stages = stages or CreateStages()
    await validate_create(
        slug=slug,
        clone_settings_from=clone_settings_from,
        clone_axes=clone_axes,
        stages=stages,
    )
    with stages.stage('project_create_row'):
        row = await run_repo(
            'create a project',
            building_row_for(
                slug, display_name=display_name, description=description, origin=origin
            ),
        )
    return record_from_row(row)


async def create_project(
    *,
    slug: str,
    display_name: str,
    description: str = '',
    clone_settings_from: str | None = None,
    clone_axes: list[str] | None = None,
) -> tuple[ProjectRecord, list[dict[str, Any]]]:
    """:func:`claim_project`, then :func:`build_project`, in the calling process.

    Only a process that holds the ``op_vector`` role may call this; the create route queues the
    ``project_create`` job instead, and a combine claims its target and builds it in its job."""
    stages = CreateStages()
    record = await claim_project(
        slug=slug,
        display_name=display_name,
        description=description,
        clone_settings_from=clone_settings_from,
        clone_axes=clone_axes,
        stages=stages,
    )
    warnings = await build_project(
        record,
        clone_settings_from=clone_settings_from,
        clone_axes=clone_axes,
        stages=stages,
    )
    return record_from_row(await get_row(record.slug)), warnings


async def build_project(
    record: ProjectRecord,
    *,
    clone_settings_from: str | None = None,
    clone_axes: list[str] | None = None,
    activate: bool = True,
    stages: CreateStages | None = None,
) -> list[dict[str, Any]]:
    """Everything after the ``building`` row: dirs, vector tables, optional clone, class seed,
    then ``active``. Each step checks what exists, so a re-run after a crash
    finishes the same project. A failure midway leaves the row ``failed``, never partially
    ``active``. Returns the clone warnings."""
    stages = stages or CreateStages()
    slug = record.slug
    warnings: list[dict[str, Any]] = []
    resources = record.resources
    registry = get_project_registry()

    try:
        # refresh_strict() raises on any failure (unlike ensure_fresh's swallow-and-log), so a
        # registry that cannot see this project yet aborts the create through the handler below.
        with stages.stage('project_create_registry_refresh'):
            await registry.refresh_strict()

        with bind_project(record):
            with stages.stage('project_create_dirs'):
                resources.upload_root.mkdir(parents=True, exist_ok=True)
                resources.project_state_dir.mkdir(parents=True, exist_ok=True)
            with stages.stage('project_create_vector_tables'):
                await create_vector_tables(record)
            from src.services.projects.vlm_default import pin_new_project_vlm_off

            with stages.stage('project_create_vlm_pin'):
                await pin_new_project_vlm_off()
        if clone_settings_from:
            with stages.stage('project_create_clone'):
                clone_conflicts = await clone_settings(
                    target_record=record,
                    from_slug=clone_settings_from,
                    axes=clone_axes,
                )
            if clone_conflicts:
                # `keymap_clone_conflicts` on the 201 response is always `[]` for a create (that
                # field belongs to the standalone clone_settings route), so a dropped keymap
                # conflict is surfaced as one ProjectWarning per conflict.
                logger.warning(
                    'project_create_keymap_clone_conflicts',
                    slug=slug,
                    from_slug=clone_settings_from,
                    conflicts=clone_conflicts,
                )
                warnings.extend(
                    {
                        'code': 'keymap_clone_conflict',
                        'message': (
                            f"keymap action '{conflict['action_id']}' combo "
                            f"'{conflict['combo']}' collides with class "
                            f"'{conflict['class_name']}' (id {conflict['class_id']}) "
                            'so the keymap was not cloned'
                        ),
                    }
                    for conflict in clone_conflicts
                )
        # Idempotent: a clone that copied 'classes' (or _apply_clone's own
        # no-classes-copied branch) may already have seeded it, but every
        # new project gets one guaranteed call under its own binding.
        from src.services.classes.registry import get_class_registry
        from src.services.curation.region_class import ensure_region_class

        with bind_project(record), stages.stage('project_create_class_seed'):
            # The registry document exists from the first moment (new project, empty).
            await get_class_registry().snapshot()
            await ensure_region_class()
    except Exception as exc:
        logger.error('project_create_failed', slug=slug, error=str(exc))
        # `from_states=('building',)` refuses to write 'failed' over a status this handler never
        # validated (e.g. a delete that raced in), so a slug is never resurrected.
        await run_repo(
            'fail a create',
            repo.set_status,
            slug,
            to='failed',
            from_states=('building',),
            bump_revision=False,
        )
        await registry.ensure_fresh()
        raise

    if activate:
        with stages.stage('project_create_finish'):
            await finish_building(record)
    return warnings


async def start_project_create(
    session: AsyncSession,
    *,
    slug: str,
    display_name: str,
    description: str = '',
    clone_settings_from: str | None = None,
    clone_axes: list[str] | None = None,
    idempotency_key: str | None = None,
    kind: str = 'workspace',
) -> tuple[StartResult, repo.ProjectRow]:
    """Claim the slug (the ``building`` row) and queue the ``project_create`` job in one
    transaction (deployment-level, exclusive per slug).

    A taken or retired slug is a 409 and writes nothing, the job included. A repeat with the same
    ``idempotency_key`` and parameters answers the first job (``created`` false) and the stored
    row; when that project was deleted since, the key is spent and the answer is 409
    ``idempotency_key_spent``. The handler is :func:`build_project`."""
    write = building_row_for(slug, display_name=display_name, description=description, kind=kind)
    claimed: list[repo.ProjectRow] = []

    async def with_rows(tx: AsyncSession, _job: Any) -> None:
        claimed.append(await write(tx))

    params = {
        'slug': slug,
        'clone_settings_from': clone_settings_from,
        'clone_axes': clone_axes,
        'kind': kind,
    }
    try:
        started = await start_job(
            session,
            'project_create',
            None,
            params=params,
            scope=slug,
            idempotency_key=idempotency_key,
            requested_by='api',
            with_rows=with_rows,
        )
    except repo.ProjectRepoError as exc:
        raise rejection_for(exc) from exc
    except RequestRejectedError as exc:
        if exc.detail.get('error') != 'job_busy':
            raise
        # An active create of this slug means the slug is claimed: the same 409 a later claim gets.
        raise rejection(
            409, 'slug_taken', f"project slug '{slug}' is already taken", project=slug
        ) from exc
    if claimed:
        return started, claimed[0]
    row = await find_row(slug)
    if row is None:
        # The key's create finished and its project was deleted since: there is nothing to replay.
        # The draft "The Idempotency-Key HTTP Header Field" (draft-ietf-httpapi-idempotency-key-header,
        # 2.6) wants a response consistent with the request having completed; a 404 for a create is
        # not, and answering a new project would break the key's meaning, so the key is refused.
        raise rejection(
            409,
            'idempotency_key_spent',
            f"this Idempotency-Key created project '{slug}', which was deleted since; "
            'send a new key to create it again',
            project=slug,
        )
    return started, row


async def finish_building(record: ProjectRecord, *, ok: bool = True) -> ProjectRecord:
    """The ``building`` -> ``active`` (or ``failed``) transition that ends a create, and a
    combine's fill of its target.

    ``from_states=('building',)`` is what stops a slow finish from resurrecting a project a
    concurrent DELETE already removed (the row is gone: 404).
    """
    row = await run_repo(
        'finish building a project',
        repo.set_status,
        record.slug,
        to='active' if ok else 'failed',
        from_states=('building',),
        bump_revision=False,
    )
    await get_project_registry().ensure_fresh()
    return record_from_row(row)


async def patch_project(
    *,
    slug: str,
    display_name: str | None,
    description: str | None,
    expected_revision: int,
) -> ProjectRecord:
    """§4 ``PATCH /projects/{project}``. The slug is immutable; OCC via ``expected_revision``
    against the row's own ``revision``."""
    await _get_mutable_record(slug)
    row = await run_repo(
        'patch a project',
        repo.patch_project,
        slug,
        expected_revision=expected_revision,
        display_name=display_name,
        description=description,
    )
    await get_project_registry().ensure_fresh()
    return record_from_row(row)


async def archive_project(
    *,
    slug: str,
    expected_revision: int,
) -> ProjectRecord:
    """``active`` -> ``archived`` only (409 ``invalid_transition`` otherwise), never the last
    active project."""
    record = await _get_mutable_record(slug)
    _require_transition(record, 'archive', ARCHIVABLE_STATUSES)
    _require_revision(record, expected_revision)
    jobs = await blocking_jobs(record)
    if jobs:
        raise rejection(
            409,
            'project_busy',
            busy_message(slug, jobs),
            project=slug,
            jobs=[j.to_wire() for j in jobs],
        )
    await _last_active_check(record)
    row = await run_repo(
        'archive a project',
        repo.set_status,
        slug,
        to='archived',
        from_states=ARCHIVABLE_STATUSES,
        expected_revision=expected_revision,
        action='archive',
    )
    await get_project_registry().ensure_fresh()
    return record_from_row(row)


async def unarchive_project(
    *,
    slug: str,
    expected_revision: int,
) -> ProjectRecord:
    """``archived`` -> ``active`` only (409 ``invalid_transition`` otherwise)."""
    record = await _get_mutable_record(slug)
    _require_transition(record, 'unarchive', UNARCHIVABLE_STATUSES)
    _require_revision(record, expected_revision)
    row = await run_repo(
        'unarchive a project',
        repo.set_status,
        slug,
        to='active',
        from_states=UNARCHIVABLE_STATUSES,
        expected_revision=expected_revision,
        action='unarchive',
    )
    await get_project_registry().ensure_fresh()
    return record_from_row(row)


# Bottom-of-module import: clone.py imports from this module, so importing it at the top is a cycle.
from src.services.projects.clone import clone_settings  # noqa: E402  # cycle with clone.py
