"""Model registry reads and writes outside the bound project's own scope.

A promoted model is owned by one project and may be shared with others, and the model repository
holds every project's models side by side, so the questions asked here ("who owns this frame engine
name", "which models does this project own", "is it shared with me") cross projects. They run in
a deployment transaction of their own and return plain values; callers hold no session.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from src.db.repos import models as repo, projects as projects_repo, training_runs as runs_repo
from src.db.session import async_session_factory, deployment_tx, project_tx
from src.domain.wire_ids import parse_dashed
from src.services.projects import membership
from src.services.training.run_wire import checkpoint_path_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable, Collection

    from sqlalchemy.ext.asyncio import AsyncSession


class SharingRevisionConflictError(Exception):
    """``expected_revision`` does not match the stored sharing revision."""

    def __init__(self, current_revision: int) -> None:
        super().__init__(f'sharing revision is {current_revision}')
        self.current_revision = current_revision


class ModelNotOwnedError(LookupError):
    """The project has no live promotion of this frame engine name."""


class ModelShareOtherOwnerError(ValueError):
    """A share names a project the acting person does not own (``model_share_other_owner``; chapter 15
    opens sharing between people)."""


async def _read[T](reason: str, work: Callable[[AsyncSession], Awaitable[T]]) -> T:
    async with async_session_factory()() as session, deployment_tx(session, reason):
        return await work(session)


async def live_model(served_name: str) -> repo.LiveModel | None:
    """The live promotion of ``served_name`` with its model and owner slug."""
    return await _read('model registry read', lambda s: repo.get_live(s, served_name))


async def owner_slug(served_name: str) -> str | None:
    """The project that promoted ``served_name``; ``None`` for a model no project promoted."""
    live = await live_model(served_name)
    return None if live is None else live.owner_slug


async def owned_live(slug: str) -> list[repo.LiveModel]:
    """Every live promotion ``slug`` owns, private and shared alike."""

    async def work(session: AsyncSession) -> list[repo.LiveModel]:
        owner = await projects_repo.get_by_slug(session, slug)
        if owner is None:
            return []
        return await repo.list_live(session, owner_project_id=owner.id)

    return await _read('models a project owns', work)


async def owned_names(slug: str) -> list[str]:
    return [m.promotion.served_name for m in await owned_live(slug)]


async def owned_shares(slug: str) -> list[tuple[repo.LiveModel, list[str]]]:
    """The live promotions ``slug`` owns that are shared, each with the slugs it is shared with
    (one read, by the frame engine name)."""

    async def work(session: AsyncSession) -> list[tuple[repo.LiveModel, list[str]]]:
        owner = await projects_repo.get_by_slug(session, slug)
        if owner is None:
            return []
        grouped: dict[str, tuple[repo.LiveModel, list[str]]] = {}
        for live, consumer in await repo.list_live_shares(session, owner.id):
            grouped.setdefault(live.promotion.served_name, (live, []))[1].append(consumer)
        return list(grouped.values())

    return await _read('models a project shares', work)


class PromotedSource(NamedTuple):
    """Where a promoted model's training run left its checkpoint, and which version is served."""

    version: int
    checkpoint_path: str | None
    project_slug: str
    run_job_id: str | None


async def promoted_source(served_name: str) -> PromotedSource | None:
    """The live promotion of ``served_name`` with the checkpoint path its run recorded.

    ``None`` when no project holds a live promotion of the name. ``checkpoint_path`` is ``None``
    when the run or its record is gone (the 0.8.0 upgrade then cannot convert the model again).
    """

    async def work(session: AsyncSession) -> PromotedSource | None:
        live = await repo.get_live(session, served_name)
        if live is None:
            return None
        run_id = None if live.run_job_id is None else parse_dashed(live.run_job_id)
        run = (
            None
            if run_id is None
            else await session.run_sync(lambda sync: runs_repo.get(sync, run_id))
        )
        return PromotedSource(
            live.promotion.served_version,
            None if run is None else checkpoint_path_of(run),
            live.owner_slug,
            live.run_job_id,
        )

    return await _read('the run behind a promoted model', work)


async def all_live() -> list[repo.LiveModel]:
    return await _read('every live promotion', repo.list_live)


async def names_being_built() -> set[str]:
    """The served names whose live promotion is still being built: a promote records its row and places the
    folder before it builds the engines, and withdraws both when it is stopped or fails."""
    return await _read('promotions being built', repo.names_being_built)


async def shared_with(slug: str) -> list[repo.LiveModel]:
    """Live promotions of other projects that are shared with ``slug``."""

    async def work(session: AsyncSession) -> list[repo.LiveModel]:
        consumer = await projects_repo.get_by_slug(session, slug)
        if consumer is None:
            return []
        return await repo.list_live_shared_with(session, consumer.id)

    return await _read('models shared with a project', work)


async def consumers(served_name: str) -> list[str]:
    """The slugs of the projects ``served_name`` is shared with (empty when private)."""

    async def work(session: AsyncSession) -> list[str]:
        live = await repo.get_live(session, served_name)
        if live is None:
            return []
        slugs = []
        for project_id in await repo.share_consumers(session, live.model.id):
            row = await projects_repo.get_by_id(session, project_id)
            if row is not None:
                slugs.append(row.slug)
        return sorted(slugs)

    return await _read('who a model is shared with', work)


async def retire(served_name: str) -> bool:
    """The model was unloaded and its directory deleted: end its live promotion."""
    return await _read('retire a deleted model', lambda s: repo.supersede_live(s, served_name))


async def require_consumers_owned(
    served_name: str, consumers: Collection[uuid.UUID], owner_project_id: uuid.UUID
) -> None:
    """Raise :class:`ModelShareOtherOwnerError` when the acting person does not own every consumer. The
    system, which acts for no person, names its consumers itself."""
    owned = await membership.owned_by_actor()
    if owned is not None and any(c not in owned for c in consumers if c != owner_project_id):
        raise ModelShareOtherOwnerError(served_name)


async def stop_shares_among(session: AsyncSession, project_ids: Collection[uuid.UUID]) -> None:
    """Stop sharing the live models of these projects with one another, in the caller's deployment
    transaction. A share with a project outside the set stays, and a second call changes nothing."""
    for owner_id in sorted(project_ids):
        shared = await repo.list_live_shares(session, owner_id)
        for model_id in sorted({live.model.id for live, _consumer in shared}):
            await repo.lock_model(session, model_id)
            held = await repo.share_consumers(session, model_id)
            kept = [consumer for consumer in held if consumer not in project_ids]
            if len(kept) < len(held):
                await repo.replace_shares(session, model_id, kept, 'account deletion')
                await repo.bump_sharing_revision(session, model_id)


async def set_sharing(
    owner_project_id: uuid.UUID,
    served_name: str,
    *,
    shared: bool,
    expected_revision: int,
    consumers: Collection[uuid.UUID],
    requested_by: str,
) -> int:
    """Share the owner's model with ``consumers`` (or with nobody) if ``expected_revision`` is
    current; return the new revision. Runs in the owner's scope, so only the owner's rows are
    reachable, and holds the model row's lock so two writers of one model serialise.

    A person shares only with projects they own: a consumer of another person's raises
    :class:`ModelShareOtherOwnerError` before anything is written. The system, which acts for no person,
    names its consumers itself."""
    if shared:
        await require_consumers_owned(served_name, consumers, owner_project_id)
    async with async_session_factory()() as session, project_tx(session, owner_project_id):
        live = await repo.get_live(session, served_name)
        if live is None or live.promotion.project_id != owner_project_id:
            raise ModelNotOwnedError(served_name)
        current = await repo.lock_model(session, live.model.id)
        if expected_revision != current:
            raise SharingRevisionConflictError(current)
        wanted = [c for c in consumers if c != owner_project_id] if shared else []
        await repo.replace_shares(session, live.model.id, wanted, requested_by)
        return await repo.bump_sharing_revision(session, live.model.id)
