"""The built-in ``core`` library: the one project the inference API's stored routes live in.

``/ingest``, ``/search/*``, ``/query/*``, ``/persons`` and ``/clusters`` keep their paths and wire
models, but their photos are rows of the library tables like any other library's. ``core`` is a
reserved project: created here at start, never listed, never deleted, never created by a person.
Its frame, item and box spaces follow ``OP_CORE_ENCODER`` (``core_encoder()``), not the curation
PE defaults.

:func:`ensure_core_library` runs in the ``db-migrate`` one-shot, before any server starts: that is
the one service that holds the ``op_vector`` secret the space tables are created with (least
privilege: the API holds ``op_app`` only). Two runners that start together are safe: the slug claim of
the create transaction decides who creates the row (the loser reads the winner's), and one advisory
lock serialises the space check and the vector-table check.

A server process only looks: :func:`core_library_problem` reads as ``op_app``, never creates or
changes, and names what is missing, so the API serves it on ``/ready`` (503) while ``/live`` stays 200.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text

from src.config.projects import CORE_SLUG
from src.core.logging import get_logger
from src.db import vector_ddl
from src.db.repos import (
    core_library as core_repo,
    embedding_spaces as spaces_repo,
    projects as repo,
)
from src.db.session import async_session_factory, deployment_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target, space_key
from src.services.core_encoder import CoreEncoder, core_encoder
from src.services.embedding_spaces import spaces as embedding_spaces
from src.services.embedding_spaces.ddl import create_space_tables
from src.services.models.model_readiness import active_core_models, models_not_ready
from src.services.models.triton_control import TritonControlService
from src.services.projects.records import new_project_for, record_from_row
from src.services.projects.store import create_with_default_spaces
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord

logger = get_logger(__name__)

#: Which encoder use makes the vectors of each space target of ``core``.
_TARGET_USE = {Target.FRAME: 'frame', Target.ITEM: 'crop', Target.BOX: 'crop'}
_CREATED_BY = 'core_library'


class CoreSlugTakenError(RuntimeError):
    """A project that is not the built-in library already holds the slug ``core``."""


async def _versions_of(
    session: AsyncSession, encoder: CoreEncoder
) -> dict[str, spaces_repo.ModelVersionRow]:
    """The stored catalogue version of the frame and of the crop encoder, by use."""
    stored = await session.run_sync(spaces_repo.list_model_versions)
    by_space = {space_key(v.model_key, v.version): v for v in stored}
    found: dict[str, spaces_repo.ModelVersionRow] = {}
    for name, use in (('frame', encoder.frame), ('crop', encoder.crop)):
        version = by_space.get(use.space)
        if version is None:
            msg = (
                f'the embedding catalogue stored in the database has no version {use.space}, '
                f'which OP_CORE_ENCODER={encoder.key} needs for the {name} encoder: run the '
                'catalogue sync (db-migrate) first'
            )
            raise EmbeddingSpaceError('embedding_model_unavailable', msg, status=503)
        found[name] = version
    return found


async def _create_or_read(encoder: CoreEncoder) -> repo.ProjectRow:
    """The ``core`` row: created here, or read when another process made it first."""
    async with async_session_factory()() as session:
        try:
            async with deployment_tx(session, 'create the core library'):
                versions = await _versions_of(session, encoder)
                row = await create_with_default_spaces(
                    session,
                    new_project_for(
                        CORE_SLUG,
                        display_name='Core',
                        description='The built-in library of the inference API routes.',
                        status='active',
                        created_by=_CREATED_BY,
                        kind='library',
                        reserved=True,
                    ),
                    frame=versions['frame'],
                    crop=versions['crop'],
                )
        except repo.SlugTakenError:
            async with deployment_tx(session, 'read the core library'):
                existing = await repo.get_by_slug(session, CORE_SLUG)
            if existing is None:
                raise
            row = existing
    if not row.reserved:
        msg = (
            f"the project '{CORE_SLUG}' was made by a person and is not the built-in library: "
            'the inference API routes need that slug. Delete or rename it (a slug cannot be renamed: '
            'export what you need, delete it) and restart'
        )
        raise CoreSlugTakenError(msg)
    return row


def _mismatch_message(
    encoder: CoreEncoder, target: Target, registered: spaces_repo.SpaceRow, wanted: str
) -> str:
    return (
        f'project {CORE_SLUG}: the {target.value} space {registered.space_key} holds vectors of '
        f'another encoder than OP_CORE_ENCODER={encoder.key}, which makes {wanted}; they are not '
        f"comparable and core already holds photos. Set OP_CORE_ENCODER back, or erase core's "
        f'photos with DELETE /query/image/{{image_id}} and send them again'
    )


async def _swap_space(
    session: AsyncSession,
    record: ProjectRecord,
    target: Target,
    versions: dict[str, spaces_repo.ModelVersionRow],
    old: spaces_repo.SpaceRow | None,
) -> None:
    """Make the encoder's space the primary of ``target`` of an empty ``core`` (an earlier
    primary of the other encoder is retired; an earlier space of this encoder is brought back)."""
    assert record.id is not None  # a stored record
    if old is not None:
        demoted = await spaces_repo.set_role(
            session, old.id, expected_revision=old.revision, role=Role.CANDIDATE
        )
        if demoted is None:
            msg = f'core {target.value} space {old.space_key} changed while it was being replaced'
            raise RuntimeError(msg)
        await spaces_repo.move_status(session, old.id, expected=Status.READY, to=Status.RETIRED)
    use = _TARGET_USE[target]
    wanted = embedding_spaces.default_space_rows(
        record.id, frame=versions['frame'], crop=versions['crop'], created_by=_CREATED_BY
    )
    new = next(row for row in wanted if row.target is target)
    again = await spaces_repo.get_space(session, record.id, target, new.space_key)
    if again is None:
        await spaces_repo.add_space(session, new)
        return
    ready = await spaces_repo.move_status(
        session, again.id, expected=Status.RETIRED, to=Status.READY
    )
    if ready is None or (
        await spaces_repo.set_role(
            session, ready.id, expected_revision=ready.revision, role=Role.PRIMARY
        )
        is None
    ):
        msg = f'core {target.value} space {new.space_key} ({use} encoder) could not be brought back'
        raise RuntimeError(msg)


async def _require_engines_ready(encoder: CoreEncoder) -> None:
    """Refuse a switch to an encoder whose engines Triton cannot serve.

    A default install holds only the ``config.pbtxt`` of the MobileCLIP models until
    ``./openprocessor models install --only mobileclip`` builds them; a switch accepted without
    them leaves every embed and ingest answering 503. Read from Triton's repository index
    (``POST v2/repository/index``), so an engine that is on disk but not loaded is refused too.
    An unreachable Triton refuses as well: the switch cannot be shown safe.
    """
    wanted = active_core_models()
    try:
        index = await TritonControlService().get_repository_index()
    except UpstreamError as exc:
        msg = (
            f'cannot switch core to OP_CORE_ENCODER={encoder.key}: Triton did not answer, so its '
            f'models {", ".join(wanted)} cannot be shown ready ({exc.reason})'
        )
        raise EmbeddingSpaceError('embedding_model_unavailable', msg, status=503) from exc
    bad = models_not_ready(index, wanted)
    if not bad:
        return
    names = ', '.join(f'{b["name"]} ({b["state"]})' for b in bad)
    msg = (
        f'cannot switch core to OP_CORE_ENCODER={encoder.key}: its Triton models are not READY: '
        f'{names}. Nothing was changed. Build and load them first: '
        f'./openprocessor models install --only {encoder.key}'
    )
    raise EmbeddingSpaceError('embedding_model_unavailable', msg, status=503)


async def _align_spaces(
    session: AsyncSession,
    record: ProjectRecord,
    encoder: CoreEncoder,
    versions: dict[str, spaces_repo.ModelVersionRow],
) -> None:
    """``core``'s frame, item and box spaces are the chosen encoder's. An empty ``core`` follows
    the setting; one with photos of the other encoder refuses the start."""
    assert record.id is not None  # a stored record
    uses = {'frame': encoder.frame, 'crop': encoder.crop}
    stale: list[tuple[Target, spaces_repo.SpaceRow | None]] = []
    for target, name in _TARGET_USE.items():
        primary = await spaces_repo.get_primary_space(session, record.id, target)
        if primary is None or primary.space_key != uses[name].space:
            stale.append((target, primary))
    if not stale:
        return
    if await core_repo.project_has_photos(session, record.id):
        target, registered = stale[0]
        if registered is None:
            msg = f'project {CORE_SLUG} has photos but no primary {target.value} space'
            raise EmbeddingSpaceError('embedding_model_unavailable', msg, status=409)
        wanted = uses[_TARGET_USE[target]].space
        raise EmbeddingSpaceError(
            'embedding_model_unavailable',
            _mismatch_message(encoder, target, registered, wanted),
            status=409,
        )
    await _require_engines_ready(encoder)
    for target, old in stale:
        await _swap_space(session, record, target, versions, old)
        logger.info(
            'core_space_replaced',
            target=target.value,
            old=old.space_key if old else None,
            encoder=encoder.key,
        )
    # Every running API and worker caches the primary spaces by this epoch: without the bump a
    # process started before the swap keeps serving the old space (and its retired vector table).
    await spaces_repo.bump_config_epoch(session, record.id)


async def ensure_core_library() -> ProjectRecord:
    """Create ``core`` if it is absent, make its spaces the chosen encoder's and its vector
    tables exist; return the stored record.

    Raises:
        CoreSlugTakenError: a person's project already has the slug.
        EmbeddingSpaceError: ``core`` holds photos of the other encoder, or a switch targets an
            encoder whose Triton engines are not READY (``embedding_model_unavailable``), or the
            catalogue lacks the encoder's version.
    """
    encoder = core_encoder()
    row = await _create_or_read(encoder)
    record = record_from_row(row)
    assert record.id is not None
    assert record.lock_key is not None
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'align the core library'),
    ):
        await core_repo.lock_core_ensure(session)
        versions = await _versions_of(session, encoder)
        await _align_spaces(session, record, encoder, versions)
    # A second transaction, after the swap committed: the swap's ``UPDATE projects`` holds
    # ROW EXCLUSIVE on ``projects`` until then, and the vector table's foreign key needs SHARE ROW
    # EXCLUSIVE on it from another session. The advisory lock is taken again so a second starter
    # never races the DDL; running on every start also repairs a crash between the two.
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'create the core library vector tables'),
    ):
        await core_repo.lock_core_ensure(session)
        live = await spaces_repo.list_spaces(session, record.id, live_only=True)
        await create_space_tables(record.lock_key, live)
    return record


def _unaligned_message(encoder: CoreEncoder, target: Target, found: str | None, wanted: str) -> str:
    return (
        f"the library '{CORE_SLUG}' has {found or 'no primary space'} as its {target.value} space, "
        f'not {wanted}, which OP_CORE_ENCODER={encoder.key} needs: the db-migrate step aligns it '
        'at every start (./openprocessor start)'
    )


async def _vector_table_missing(session: AsyncSession, row: repo.ProjectRow) -> str | None:
    """The qualified name of the first live space of ``row`` that has no vector table."""
    for space in await spaces_repo.list_spaces(session, row.id, live_only=True):
        table = vector_ddl.qualified_of(row.lock_key, space)
        found = await session.execute(
            text('SELECT to_regclass(:name) IS NOT NULL'), {'name': table}
        )
        if not found.scalar_one():
            return table
    return None


async def core_library_problem() -> str | None:
    """Why ``core`` cannot serve yet, or ``None`` when it is made and follows ``OP_CORE_ENCODER``.

    Read only, as the application role: it creates nothing (the ``db-migrate`` step does), so it
    never opens the vector role. The answer names the missing part and the step that makes it.
    """
    encoder = core_encoder()
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'check the core library'),
    ):
        row = await repo.get_by_slug(session, CORE_SLUG)
        if row is None:
            return (
                f"the library '{CORE_SLUG}' does not exist yet: the db-migrate step creates it "
                'at every start (./openprocessor start)'
            )
        if not row.reserved:
            return (
                f"the project '{CORE_SLUG}' was made by a person and is not the built-in library: "
                'delete or rename it (export what you need first) and restart'
            )
        uses = {'frame': encoder.frame, 'crop': encoder.crop}
        for target, name in _TARGET_USE.items():
            primary = await spaces_repo.get_primary_space(session, row.id, target)
            if primary is None or primary.space_key != uses[name].space:
                return _unaligned_message(
                    encoder, target, primary.space_key if primary else None, uses[name].space
                )
        table = await _vector_table_missing(session, row)
        if table is not None:
            return (
                f"the library '{CORE_SLUG}' has no vector table {table}: the db-migrate step "
                'creates it at every start (./openprocessor start)'
            )
    return None
