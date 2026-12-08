"""Run one projects-repository call in its own deployment transaction and speak the wire's errors.

Every lifecycle write goes through :func:`run_repo`: it opens a session, wraps the call in
``deployment_tx`` (committing before it returns), and turns the repository's refusals into the
409 and 404 bodies the routes have always answered.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.clients import pe_encoder
from src.config.crop_encoder import CROP_ENCODERS
from src.config.faces import FACE_SPACE_ENCODER
from src.db.repos import embedding_spaces as spaces_repo, project_members, projects as repo
from src.db.session import async_session_factory, deployment_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, space_key
from src.services.core_encoder import install_encoder
from src.services.embedding_spaces import spaces as embedding_spaces
from src.services.near_duplicates.profiles import seed_default_profile
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.core_encoder import CoreEncoder


def rejection_for(exc: repo.ProjectRepoError, *, action: str | None = None) -> Exception:
    slug = exc.slug
    if isinstance(exc, repo.SlugRetiredError):
        return rejection(409, 'slug_retired', str(exc), project=slug)
    if isinstance(exc, repo.SlugDeletingError):
        return rejection(409, 'slug_deleting', str(exc), project=slug)
    if isinstance(exc, repo.SlugTakenError):
        return rejection(409, 'slug_taken', str(exc), project=slug)
    if isinstance(exc, repo.ProjectNotFoundError):
        return rejection(404, 'project_not_found', str(exc), project=slug)
    if isinstance(exc, repo.InvalidTransitionError):
        detail: dict[str, Any] = {'project': slug, 'project_status': exc.status}
        if action is not None:
            detail['action'] = action
        message = (
            f"cannot {action} '{slug}' while it is {exc.status}"
            if action
            else f"'{slug}' is no longer in a state this call may act on (now '{exc.status}')"
        )
        return rejection(409, 'invalid_transition', message, **detail)
    if isinstance(exc, repo.RevisionConflictError):
        return rejection(
            409,
            'revision_conflict',
            f"'{slug}' was modified by another request; refresh and retry",
            project=slug,
            current_revision=exc.current,
        )
    raise exc


async def run_repo[T](
    reason: str,
    fn: Callable[..., Awaitable[T]],
    /,
    *args: Any,
    action: str | None = None,
    **kwargs: Any,
) -> T:
    """``fn(session, *args, **kwargs)`` in a deployment transaction that commits on return."""
    try:
        async with async_session_factory()() as session, deployment_tx(session, reason):
            return await fn(session, *args, **kwargs)
    except repo.ProjectRepoError as exc:
        raise rejection_for(exc, action=action) from exc


async def find_row(slug: str) -> repo.ProjectRow | None:
    """The stored project, fresh from the database (never the snapshot); ``None`` when none."""

    async def read(session: AsyncSession) -> repo.ProjectRow | None:
        return await repo.get_by_slug(session, slug)

    return await run_repo('read a project', read)


async def get_row(slug: str) -> repo.ProjectRow:
    """The stored project, fresh from the database (never the snapshot); 404 when none."""
    row = await find_row(slug)
    if row is None:
        raise rejection_for(repo.ProjectNotFoundError(slug))
    return row


async def slug_for_key(project_key: int) -> str | None:
    """The slug of the project the Rust front names by its lock key; ``None`` when no project has it.

    A deployment transaction of its own, closed before it returns: the caller binds the project
    only after it knows the slug, so no project scope exists yet."""

    async def read(session: AsyncSession) -> str | None:
        row = await repo.get_by_lock_key(session, project_key)
        return None if row is None else row.slug

    return await run_repo('read a project by its lock key', read)


#: The encoder version of the frame space; item and box spaces take the crop encoder's
#: (:func:`crop_encoder`).
FRAME_ENCODER = ('pe_core_l14_336', 1)


def crop_encoder() -> tuple[str, int]:
    """The catalog version a NEW project's item and box spaces are registered for: the crop
    space of the size this deployment's crop engine is built at (``PE_CROP_SIZE``). A project
    keeps it for life; under a deployment of the other size its writers refuse it
    (:func:`~src.services.embedding_spaces.encoder_guard.require_encoder_for`)."""
    return CROP_ENCODERS[pe_encoder.PE_CROP_SIZE]


class DefaultEncoderMissingError(RuntimeError):
    """The catalog has no default encoder version: a project cannot be created without one."""


async def versions_of_encoder(
    session: AsyncSession, encoder: CoreEncoder
) -> dict[str, spaces_repo.ModelVersionRow]:
    """The stored catalogue version of the frame and of the crop encoder, by use.

    Raises:
        EmbeddingSpaceError: the catalogue stored in the database lacks a version the encoder needs
            (``embedding_model_unavailable``).
    """
    stored = await session.run_sync(spaces_repo.list_model_versions)
    by_space = {space_key(v.model_key, v.version): v for v in stored}
    found: dict[str, spaces_repo.ModelVersionRow] = {}
    for name, use in (('frame', encoder.frame), ('crop', encoder.crop)):
        version = by_space.get(use.space)
        if version is None:
            msg = (
                f'the embedding catalog stored in the database has no version {use.space}, '
                f'which OP_CORE_ENCODER={encoder.key} needs for the {name} encoder: run the '
                'catalog sync (db-migrate) first'
            )
            raise EmbeddingSpaceError('embedding_model_unavailable', msg, status=503)
        found[name] = version
    return found


async def create_with_default_spaces(
    session: AsyncSession,
    new: repo.NewProject,
    *,
    frame: spaces_repo.ModelVersionRow | None = None,
    crop: spaces_repo.ModelVersionRow | None = None,
) -> repo.ProjectRow:
    """The create transaction: every project row, its three primary, ready default spaces (item and
    box from the crop encoder, frame from the frame encoder, and for a library a fourth, the face
    space from the face encoder, and a fifth, the video-frame space from the frame encoder) and the default near-duplicate profile, active.

    A workspace takes the curation PE defaults. A library given neither ``frame`` nor ``crop``
    takes the versions of ``OP_CORE_ENCODER`` (:func:`install_encoder`), the default encoder of a library;
    the built-in ``core`` library passes its own.

    The acting person owns the project (the install owner, when the system makes it), in this same
    transaction. One transaction, so a failure in either leaves nothing behind.
    """
    row = await repo.create_project(session, new)
    await project_members.add_owner(session, row.id)
    if new.kind == 'library' and frame is None and crop is None:
        versions = await versions_of_encoder(session, install_encoder())
        frame, crop = versions['frame'], versions['crop']

    async def version_of(key: tuple[str, int]) -> spaces_repo.ModelVersionRow:
        found = await session.run_sync(lambda s: spaces_repo.get_model_version(s, *key))
        if found is None:
            msg = f'embedding model {key[0]} v{key[1]} is not in embedding_model_versions'
            raise DefaultEncoderMissingError(msg)
        return found

    frame = frame or await version_of(FRAME_ENCODER)
    crop = crop or await version_of(crop_encoder())
    face = await version_of(FACE_SPACE_ENCODER) if new.kind == 'library' else None
    await spaces_repo.add_spaces(
        session,
        embedding_spaces.default_space_rows(
            row.id,
            frame=frame,
            crop=crop,
            created_by=new.created_by,
            face=face,
            video_frames=new.kind == 'library',
        ),
    )
    await seed_default_profile(session, row.id, frame.model_key)
    return row
