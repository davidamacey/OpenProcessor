"""Models, promotions, shares and engines: the model registry in PostgreSQL.

Every function takes the caller's session inside the caller's ``project_tx`` or ``deployment_tx``
and never commits. A promote is one transaction: the previous live promotion of the served model
name gets ``superseded_at`` and the new one is inserted, so the partial unique index
``uq_promotions_live`` never sees two live rows. Two promotes of one name serialise on a
transaction-scoped advisory lock keyed by the name
(https://www.postgresql.org/docs/current/functions-admin.html#FUNCTIONS-ADVISORY-LOCKS), so the
second finds the first committed and supersedes it instead of failing on the index.

A share is a row per consumer project (``model_shares``). The sharing wire keeps one boolean:
"shared" means a row for every consumer the caller names, and the sharing revision the wire
carries is ``models.sharing_revision``: it grows by one on every share and unshare and is never
reset, so a writer holding an old revision is refused whatever the rows look like now.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased

from src.db.models.jobs import Job
from src.db.models.projects import Project
from src.db.models.training import Model, ModelEngine, ModelShare, Promotion
from src.domain import job_states as js
from src.domain.storage_keys import make_key


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session


@dataclass(frozen=True)
class ModelRow:
    id: uuid.UUID
    project_id: uuid.UUID | None
    name: str
    version: int
    origin: str
    training_run_id: uuid.UUID | None
    family: str
    task: str
    labels: tuple[str, ...]
    artifact_storage_key: str
    created_at: dt.datetime
    created_by: str
    sharing_revision: int


@dataclass(frozen=True)
class NewModel:
    """What a promote decides; the database assigns the id and the version number."""

    project_id: uuid.UUID | None
    name: str
    origin: str
    family: str
    task: str
    labels: Sequence[str]
    artifact_storage_key: str
    created_by: str
    training_run_id: uuid.UUID | None = None


@dataclass(frozen=True)
class PromotionRow:
    id: uuid.UUID
    project_id: uuid.UUID
    model_id: uuid.UUID
    served_name: str
    served_version: int
    class_remap: Any | None
    job_id: uuid.UUID | None
    promoted_at: dt.datetime
    promoted_by: str
    superseded_at: dt.datetime | None


@dataclass(frozen=True)
class LiveModel:
    """A live promotion with its model and the owner project's slug."""

    promotion: PromotionRow
    model: ModelRow
    owner_slug: str
    run_job_id: str | None


class LivePromotionConflictError(RuntimeError):
    """Another project holds the live promotion of this served model name."""

    def __init__(self, served_name: str) -> None:
        super().__init__(f'a live promotion of {served_name!r} already exists')
        self.served_name = served_name


def _model_row(row: Model) -> ModelRow:
    return ModelRow(
        id=row.id,
        project_id=row.project_id,
        name=row.name,
        version=row.version,
        origin=row.origin,
        training_run_id=row.training_run_id,
        family=row.family,
        task=row.task,
        labels=tuple(row.labels),
        artifact_storage_key=make_key(*row.artifact_storage_key.split('/')),
        created_at=row.created_at,
        created_by=row.created_by,
        sharing_revision=row.sharing_revision,
    )


def _promotion_row(row: Promotion) -> PromotionRow:
    return PromotionRow(
        id=row.id,
        project_id=row.project_id,
        model_id=row.model_id,
        served_name=row.served_name,
        served_version=row.served_version,
        class_remap=row.class_remap,
        job_id=row.job_id,
        promoted_at=row.promoted_at,
        promoted_by=row.promoted_by,
        superseded_at=row.superseded_at,
    )


async def _lock_name(session: AsyncSession, served_name: str) -> None:
    await session.execute(
        text('SELECT pg_advisory_xact_lock(hashtextextended(:name, 0))'),
        {'name': f'promote:{served_name}'},
    )


async def next_version(session: AsyncSession, project_id: uuid.UUID | None, name: str) -> int:
    stmt = select(func.coalesce(func.max(Model.version), 0)).where(Model.name == name)
    stmt = stmt.where(
        Model.project_id.is_(None) if project_id is None else Model.project_id == project_id
    )
    return int((await session.execute(stmt)).scalar_one()) + 1


async def insert_model(session: AsyncSession, new: NewModel) -> ModelRow:
    """Insert the model under the next version number of ``(project, name)``."""
    row = Model(
        project_id=new.project_id,
        name=new.name,
        version=await next_version(session, new.project_id, new.name),
        origin=new.origin,
        training_run_id=new.training_run_id,
        family=new.family,
        task=new.task,
        labels=list(new.labels),
        artifact_storage_key=make_key(*new.artifact_storage_key.split('/')),
        created_by=new.created_by,
    )
    session.add(row)
    await session.flush()
    await session.refresh(row)
    return _model_row(row)


async def record_promotion(
    session: AsyncSession,
    *,
    model: NewModel,
    served_name: str,
    served_version: int,
    class_remap: Any | None,
    job_id: uuid.UUID | None,
    promoted_by: str,
) -> tuple[ModelRow, PromotionRow]:
    """Insert the model and its promotion, superseding the name's live promotion.

    ``model.project_id`` is the owner and is required. The previous live row (if any) keeps its
    model; only ``superseded_at`` moves.
    """
    if model.project_id is None:
        raise ValueError('a promotion belongs to a project')
    await _lock_name(session, served_name)
    await session.execute(
        update(Promotion)
        .where(Promotion.served_name == served_name, Promotion.superseded_at.is_(None))
        .values(superseded_at=func.now())
    )
    inserted = await insert_model(session, model)
    row = Promotion(
        project_id=model.project_id,
        model_id=inserted.id,
        served_name=served_name,
        served_version=served_version,
        class_remap=class_remap,
        job_id=job_id,
        promoted_by=promoted_by,
    )
    session.add(row)
    try:
        await session.flush()
    except IntegrityError as exc:
        # Another project's live promotion holds the name (the index spans projects, and this
        # transaction cannot see that row): fail closed rather than serve a name twice.
        raise LivePromotionConflictError(served_name) from exc
    await session.refresh(row)
    return inserted, _promotion_row(row)


async def withdraw_promotion(session: AsyncSession, promotion_id: uuid.UUID) -> None:
    """Undo a promote that did not serve: drop its rows and make the previous one live again."""
    found = (
        await session.execute(select(Promotion).where(Promotion.id == promotion_id))
    ).scalar_one_or_none()
    if found is None:
        return
    await _lock_name(session, found.served_name)
    previous = (
        await session.execute(
            select(Promotion.id)
            .where(
                Promotion.served_name == found.served_name,
                Promotion.id != found.id,
                Promotion.superseded_at.is_not(None),
            )
            .order_by(Promotion.promoted_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    await session.execute(delete(Promotion).where(Promotion.id == found.id))
    await session.execute(delete(Model).where(Model.id == found.model_id))
    if previous is not None:
        await session.execute(
            update(Promotion).where(Promotion.id == previous).values(superseded_at=None)
        )


async def latest_promote_job_id(session: AsyncSession, run_job_id: str) -> uuid.UUID | None:
    """The newest ``promote`` job of the training run, in the caller's project scope."""
    stmt = (
        select(Job.id)
        .where(Job.kind == 'promote', Job.params['run_job_id'].astext == run_job_id)
        .order_by(Job.created_at.desc(), Job.id.desc())
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


def _live_select() -> Select[Any]:
    return (
        select(Promotion, Model, Project.slug, Job.params['run_job_id'].astext)
        .join(Model, Model.id == Promotion.model_id)
        .join(Project, Project.id == Promotion.project_id)
        .outerjoin(Job, Job.id == Promotion.job_id)
        .where(Promotion.superseded_at.is_(None))
    )


def _live(found: Any) -> LiveModel:
    return LiveModel(_promotion_row(found[0]), _model_row(found[1]), found[2], found[3])


async def get_live(session: AsyncSession, served_name: str) -> LiveModel | None:
    """The live promotion of ``served_name`` with its model and owner, or ``None``."""
    found = (
        await session.execute(_live_select().where(Promotion.served_name == served_name))
    ).first()
    return None if found is None else _live(found)


async def list_live(
    session: AsyncSession, *, owner_project_id: uuid.UUID | None = None
) -> list[LiveModel]:
    """Every live promotion (of one owner when given), by the frame engine name."""
    stmt = _live_select().order_by(Promotion.served_name)
    if owner_project_id is not None:
        stmt = stmt.where(Promotion.project_id == owner_project_id)
    return [_live(found) for found in (await session.execute(stmt)).all()]


async def names_being_built(session: AsyncSession) -> set[str]:
    """The served names whose live promotion was recorded by a job that has not ended yet."""
    stmt = (
        select(Promotion.served_name)
        .join(Job, Job.id == Promotion.job_id)
        .where(Promotion.superseded_at.is_(None), Job.status.in_(sorted(js.ACTIVE)))
    )
    return set((await session.execute(stmt)).scalars())


async def list_live_shared_with(
    session: AsyncSession, consumer_project_id: uuid.UUID
) -> list[LiveModel]:
    """Live promotions of other projects that are shared with ``consumer_project_id``."""
    stmt = (
        _live_select()
        .join(ModelShare, ModelShare.model_id == Model.id)
        .where(ModelShare.consumer_project_id == consumer_project_id)
        .order_by(Promotion.served_name)
    )
    return [_live(found) for found in (await session.execute(stmt)).all()]


async def list_live_shares(
    session: AsyncSession, owner_project_id: uuid.UUID
) -> list[tuple[LiveModel, str]]:
    """One row per share of a live promotion the owner holds: the model and the consumer's slug,
    by the frame engine name then slug. Models that are not shared are absent."""
    consumer = aliased(Project)
    stmt = (
        _live_select()
        .join(ModelShare, ModelShare.model_id == Model.id)
        .join(consumer, consumer.id == ModelShare.consumer_project_id)
        .add_columns(consumer.slug)
        .where(Promotion.project_id == owner_project_id)
        .order_by(Promotion.served_name, consumer.slug)
    )
    return [(_live(found), found[4]) for found in (await session.execute(stmt)).all()]


# --- sharing ---------------------------------------------------------------------------------


async def share_consumers(session: AsyncSession, model_id: uuid.UUID) -> list[uuid.UUID]:
    stmt = select(ModelShare.consumer_project_id).where(ModelShare.model_id == model_id)
    return list((await session.execute(stmt.order_by(ModelShare.consumer_project_id))).scalars())


async def lock_model(session: AsyncSession, model_id: uuid.UUID) -> int:
    """Serialise sharing writers of one model (``FOR UPDATE`` on its row); return the sharing
    revision as the lock holder sees it."""
    stmt = select(Model.sharing_revision).where(Model.id == model_id).with_for_update()
    return int((await session.execute(stmt)).scalar_one())


async def bump_sharing_revision(session: AsyncSession, model_id: uuid.UUID) -> int:
    """Move the sharing revision forward by one (the caller holds the model's lock)."""
    stmt = (
        update(Model)
        .where(Model.id == model_id)
        .values(sharing_revision=Model.sharing_revision + 1)
        .returning(Model.sharing_revision)
    )
    return int((await session.execute(stmt)).scalar_one())


async def replace_shares(
    session: AsyncSession,
    model_id: uuid.UUID,
    consumers: Collection[uuid.UUID],
    created_by: str,
) -> None:
    """Make ``consumers`` exactly the model's consumer projects."""
    stale = delete(ModelShare).where(ModelShare.model_id == model_id)
    if consumers:
        stale = stale.where(ModelShare.consumer_project_id.not_in(list(consumers)))
    await session.execute(stale)
    if consumers:
        await session.execute(
            pg_insert(ModelShare)
            .values(
                [
                    {'model_id': model_id, 'consumer_project_id': c, 'created_by': created_by}
                    for c in sorted(consumers)
                ]
            )
            .on_conflict_do_nothing()
        )


async def supersede_live(session: AsyncSession, served_name: str) -> bool:
    """End the name's live promotion (the model was unloaded and deleted); ``True`` if one ended."""
    await _lock_name(session, served_name)
    done = await session.execute(
        update(Promotion)
        .where(Promotion.served_name == served_name, Promotion.superseded_at.is_(None))
        .values(superseded_at=func.now())
        .returning(Promotion.id)
    )
    return done.first() is not None


def find_deployment_model(session: Session, name: str, version: int) -> Model | None:
    """The deployment-wide (no project) model row of ``name`` and ``version``."""
    return session.execute(
        select(Model).where(
            Model.project_id.is_(None), Model.name == name, Model.version == version
        )
    ).scalar_one_or_none()


def has_engine_row(
    session: Session, served_name: str, *, trt_version: str, gpu_arch: str, build_profile: str
) -> bool:
    """Whether an engine row of this name and these build keys exists."""
    return (
        session.execute(
            select(ModelEngine.id).where(
                ModelEngine.served_name == served_name,
                ModelEngine.trt_version == trt_version,
                ModelEngine.gpu_arch == gpu_arch,
                ModelEngine.build_profile == build_profile,
            )
        ).first()
        is not None
    )
