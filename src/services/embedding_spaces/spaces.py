"""Embedding spaces of a project: register, build, ready, retire (embeddings plan 5.2, 5.5).

Every function opens its own ``project_tx`` on a session with no transaction in progress and
commits on a clean exit. A refusal is an ``EmbeddingSpaceError`` carrying the stable wire code.
At most three live spaces exist per (project, target); the one-primary rule is the database's
partial unique index, not this module's.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import IntegrityError

from src.config.faces import FACE_SPACE_ENCODER
from src.db.repos import embedding_spaces as repo
from src.db.session import deployment_tx, project_tx
from src.domain.embedding_spaces import (
    ANALYSIS_TARGETS,
    MAX_LIVE_SPACES_PER_TARGET,
    TRANSITIONS,
    EmbeddingSpaceError,
    Role,
    Status,
    Target,
    VectorIndexSpec,
    space_key,
)
from src.services.embedding_spaces.catalog import availability


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

#: ``prepare(space)``: the caller makes the space's vector table (idempotent) before it is filled.
Prepare = Callable[[repo.SpaceRow], Awaitable[None]]
#: ``ensure_loaded(names)``: raise ``EmbeddingSpaceError`` unless every Triton model is READY now.
EnsureLoaded = Callable[[Sequence[str]], Awaitable[None]]

_TEXT_TARGETS = frozenset({Target.ITEM_TEXT})
DEFAULT_TARGETS = (Target.ITEM, Target.BOX, Target.FRAME)


def default_space_rows(
    project_id: uuid.UUID,
    *,
    frame: repo.ModelVersionRow,
    crop: repo.ModelVersionRow,
    created_by: str,
    vector_index: VectorIndexSpec | None = None,
    face: repo.ModelVersionRow | None = None,
    videos: bool = False,
) -> list[repo.NewSpace]:
    """The three ``primary``, ``ready`` default spaces (item, box, frame) of a project: the item
    and box spaces are ``crop``'s (the crop encoder), the frame space is ``frame``'s. A library
    passes ``face``, the face encoder's version, and gets a fourth, the face space; with
    ``videos`` it gets the video-frame space too, made by the frame encoder like the frame space
    (a library's videos are searched with the same text tower as its photos), and the video-track space, made by
    the crop encoder like the box space (a track is comparable with a photo's boxes).

    The project create inserts these through ``add_spaces`` inside its own transaction; the
    repository names each space's table.
    """
    index = vector_index or VectorIndexSpec()
    rows = []
    targets = (*DEFAULT_TARGETS, Target.FACE) if face is not None else DEFAULT_TARGETS
    if videos:
        targets = (*targets, Target.VIDEO_FRAME, Target.VIDEO_TRACK)
    for target in targets:
        version = {Target.FRAME: frame, Target.VIDEO_FRAME: frame, Target.FACE: face}.get(
            target, crop
        )
        assert version is not None  # a face target is listed only when ``face`` is given
        rows.append(
            repo.NewSpace(
                project_id=project_id,
                space_key=space_key(version.model_key, version.version),
                model_version_id=version.id,
                target=target,
                dim=version.native_dim,
                role=Role.PRIMARY,
                status=Status.READY,
                vector_index=index,
                created_by=created_by,
            )
        )
    return rows


async def _version(session: AsyncSession, model_key: str, version: int) -> repo.ModelVersionRow:
    row = await session.run_sync(lambda s: repo.get_model_version(s, model_key, version))
    if row is None:
        raise EmbeddingSpaceError(
            'embedding_model_unknown', f'no catalog version {model_key} v{version}', status=404
        )
    return row


async def register_space(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    model_key: str,
    version: int,
    target: Target,
    dim: int | None = None,
    role: Role = Role.CANDIDATE,
    created_by: str,
    vector_index: VectorIndexSpec | None = None,
    ready_engines: Mapping[str, Mapping[str, Any]] | None = None,
    ensure_loaded: EnsureLoaded | None = None,
    switch: bool = False,
) -> repo.SpaceRow:
    """Create a ``pending`` space. A new space is never primary: the flip makes it so.

    ``switch`` is the library's encoder switch: it makes the video-frame and video-track spaces of the new encoder
    too (no other call registers a video-frame, video-track or face space by hand).

    ``ensure_loaded(names)`` runs outside any transaction, before the registry's answer is read:
    it refuses a model the server is not serving (loading, failed, missing) with its own code.
    """
    if role is Role.PRIMARY:
        raise EmbeddingSpaceError('embedding_space_role_invalid', 'a new space is not primary')
    if target is Target.FACE or (target in ANALYSIS_TARGETS and not switch):
        raise EmbeddingSpaceError(
            'embedding_space_target_fixed',
            f'the {target.value.replace("_", "-")} space is made with a library project and is not '
            'registered by hand',
        )
    if model_key == FACE_SPACE_ENCODER[0]:
        raise EmbeddingSpaceError(
            'embedding_modality_mismatch',
            f'{model_key} is the face encoder: it fills the face space of a library, no {target.value} space',
        )
    # The model catalog and the engine inventory are deployment-wide: the builtin engines belong
    # to no project, so a read inside the project's own transaction sees none of them.
    async with deployment_tx(session, 'the model catalog and engine inventory are deployment-wide'):
        model = await _version(session, model_key, version)
        engines = (
            ready_engines
            if ready_engines is not None
            else await session.run_sync(repo.ready_engine_contracts)
        )
    if ensure_loaded is not None:
        await ensure_loaded([n for n in (model.triton_image_model, model.triton_text_model) if n])
    async with project_tx(session, project_id):
        state = availability(model, engines)
        if not state.available:
            raise EmbeddingSpaceError('embedding_model_unavailable', state.reason or 'unavailable')
        wanted = 'text' if target in _TEXT_TARGETS else 'image'
        if wanted not in model.modalities:
            raise EmbeddingSpaceError(
                'embedding_modality_mismatch', f'{model_key} v{version} has no {wanted} encoder'
            )
        use_dim = dim or model.native_dim
        if use_dim != model.native_dim and use_dim not in model.matryoshka_dims:
            raise EmbeddingSpaceError(
                'embedding_dim_invalid', f'{use_dim} is not a dimension of {model_key} v{version}'
            )
        key = space_key(model_key, version, use_dim, model.native_dim)
        if await repo.count_live_spaces(session, project_id, target) >= MAX_LIVE_SPACES_PER_TARGET:
            raise EmbeddingSpaceError(
                'embedding_space_limit',
                f'at most {MAX_LIVE_SPACES_PER_TARGET} live spaces per target',
            )
        if await repo.get_space(session, project_id, target, key) is not None:
            raise EmbeddingSpaceError(
                'embedding_space_exists', f'{key} already exists for {target.value}'
            )
        try:
            return await repo.add_space(
                session,
                repo.NewSpace(
                    project_id=project_id,
                    space_key=key,
                    model_version_id=model.id,
                    target=target,
                    dim=use_dim,
                    role=role,
                    status=Status.PENDING,
                    vector_index=vector_index or VectorIndexSpec(),
                    created_by=created_by,
                ),
            )
        except IntegrityError as exc:
            raise EmbeddingSpaceError(
                'embedding_space_exists', f'{key} conflicts with an existing space'
            ) from exc


async def _get(
    session: AsyncSession, project_id: uuid.UUID, target: Target, key: str
) -> repo.SpaceRow:
    row = await repo.get_space(session, project_id, target, key)
    if row is None:
        raise EmbeddingSpaceError(
            'embedding_space_not_found', f'no {target.value} space {key}', status=404
        )
    return row


async def _move(
    session: AsyncSession,
    row: repo.SpaceRow,
    to: Status,
    *,
    job_id: uuid.UUID | None = None,
) -> repo.SpaceRow:
    if to not in TRANSITIONS[row.status]:
        raise EmbeddingSpaceError(
            'embedding_space_state',
            f'{row.space_key} is {row.status.value}; cannot become {to.value}',
        )
    moved = await repo.move_status(session, row.id, expected=row.status, to=to, job_id=job_id)
    if moved is None:
        raise EmbeddingSpaceError(
            'embedding_space_state',
            f'{row.space_key} changed while it was being moved to {to.value}',
        )
    return moved


async def begin_build(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    key: str,
    prepare: Prepare,
    job_id: uuid.UUID | None = None,
) -> repo.SpaceRow:
    """``pending -> building`` (or a ``failed`` retry): record the move, then make the table.

    ``prepare`` is idempotent. The status move and the call share one transaction, so a refused
    table leaves the space as it was.
    """
    async with project_tx(session, project_id):
        row = await _get(session, project_id, target, key)
        moved = await _move(session, row, Status.BUILDING, job_id=job_id)
        await prepare(moved)
        return moved


async def mark_ready(
    session: AsyncSession, project_id: uuid.UUID, *, target: Target, key: str
) -> repo.SpaceRow:
    async with project_tx(session, project_id):
        return await _move(session, await _get(session, project_id, target, key), Status.READY)


async def mark_failed(
    session: AsyncSession, project_id: uuid.UUID, *, target: Target, key: str
) -> repo.SpaceRow:
    async with project_tx(session, project_id):
        return await _move(session, await _get(session, project_id, target, key), Status.FAILED)


async def retire_space(
    session: AsyncSession, project_id: uuid.UUID, *, target: Target, key: str
) -> repo.SpaceRow:
    """``-> retiring``; the ``clear`` run then empties the field and ``finish_retire`` ends it.

    The primary can never be retired. A space that never became ready is retired directly.
    """
    async with project_tx(session, project_id):
        row = await _get(session, project_id, target, key)
        if row.role is Role.PRIMARY:
            raise EmbeddingSpaceError(
                'embedding_space_primary', 'the primary space cannot be retired; promote another'
            )
        if row.status in (Status.PENDING, Status.FAILED):
            return await _move(session, row, Status.RETIRED)
        return await _move(session, row, Status.RETIRING)


async def finish_retire(
    session: AsyncSession, project_id: uuid.UUID, *, target: Target, key: str
) -> repo.SpaceRow:
    async with project_tx(session, project_id):
        return await _move(session, await _get(session, project_id, target, key), Status.RETIRED)


async def revive_space(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    target: Target,
    key: str,
) -> repo.SpaceRow:
    """``retired -> pending`` as a candidate: a fresh build of the same row.

    The old vectors are never reused (photos and boxes changed since the space was demoted): the
    build job makes the table and empties it when it starts, in the worker that holds the vector
    role, never here in the API. Two revivers: the status fence lets one win and the other gets 409
    ``embedding_space_state``. Refused with ``embedding_space_limit`` when the target already
    holds the live maximum.
    """
    async with project_tx(session, project_id):
        row = await _get(session, project_id, target, key)
    if row.status is not Status.RETIRED:
        raise EmbeddingSpaceError(
            'embedding_space_state', f'{key} is {row.status.value}; only a retired space is revived'
        )
    async with project_tx(session, project_id):
        if await repo.count_live_spaces(session, project_id, target) >= MAX_LIVE_SPACES_PER_TARGET:
            raise EmbeddingSpaceError(
                'embedding_space_limit',
                f'at most {MAX_LIVE_SPACES_PER_TARGET} live spaces per target',
            )
        moved = await _move(session, row, Status.PENDING)
        candidate = await repo.set_role(
            session, moved.id, expected_revision=moved.revision, role=Role.CANDIDATE
        )
        if candidate is None:
            raise EmbeddingSpaceError('embedding_space_changed', f'{key} changed while it revived')
        return candidate


async def list_project_spaces(
    session: AsyncSession, project_id: uuid.UUID, target: Target | None = None
) -> list[repo.SpaceRow]:
    async with project_tx(session, project_id):
        return await repo.list_spaces(session, project_id, target=target)
