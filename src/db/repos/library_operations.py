"""The library's operations, newest first: the list the Activity screen and the History panel read,
and the photos one operation touched."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import exists, func, select, text, tuple_
from sqlalchemy.orm import aliased

from src.db.models.claims import Claim as ClaimRow
from src.db.models.datasets import LabelOperation
from src.db.models.gallery import PhotoState
from src.db.models.jobs import Job
from src.domain.library_operations import LISTED_OPERATION_KINDS


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class OperationListRow:
    id: uuid.UUID
    kind: str
    params: Any
    created_at: dt.datetime
    undone_at: dt.datetime | None
    status: str
    job_id: uuid.UUID | None
    job_status: str | None


def _listed(
    statement: Select[Any], project: uuid.UUID, kinds: Sequence[str] | None, user_key: int | None
) -> Select[Any]:
    """The listed library kinds of ``project``, narrowed to ``kinds`` and, with ``user_key``, to the
    operations that person wrote a claim for (the claim's ``actor_user_key`` is the database's own
    attribution; an operation that wrote no claim has no author and is not "mine")."""
    statement = statement.where(
        LabelOperation.project_id == project,
        LabelOperation.kind.in_(LISTED_OPERATION_KINDS if kinds is None else kinds),
    )
    if user_key is not None:
        statement = statement.where(
            exists().where(
                ClaimRow.op_id == LabelOperation.id,
                ClaimRow.kind != 'withdraw',
                ClaimRow.actor_user_key == user_key,
            )
        )
    return statement


def page_statement(
    project: uuid.UUID,
    after: tuple[dt.datetime, uuid.UUID] | None,
    limit: int,
    *,
    kinds: Sequence[str] | None = None,
    user_key: int | None = None,
) -> Select[Any]:
    """The page: the listed library kinds by keyset on ``(created_at DESC, id DESC)``
    (``ix_label_operations_recent``); no ``OFFSET``. ``kinds`` narrows the kinds
    (``ix_label_operations_project_kind`` serves the count), ``user_key`` the author."""
    statement = _listed(
        select(
            LabelOperation.id,
            LabelOperation.kind,
            LabelOperation.params,
            LabelOperation.created_at,
            LabelOperation.undone_at,
            LabelOperation.status,
            LabelOperation.job_id,
            # by the jobs primary key, so the page still walks the operations' own index
            select(Job.status).where(Job.id == LabelOperation.job_id).scalar_subquery(),
        ),
        project,
        kinds,
        user_key,
    )
    statement = statement.order_by(
        LabelOperation.created_at.desc(), LabelOperation.id.desc()
    ).limit(limit)
    if after is not None:
        statement = statement.where(
            tuple_(LabelOperation.created_at, LabelOperation.id) < tuple_(*after)
        )
    return statement


def count_statement(
    project: uuid.UUID, *, kinds: Sequence[str] | None = None, user_key: int | None = None
) -> Select[Any]:
    return _listed(select(func.count()).select_from(LabelOperation), project, kinds, user_key)


async def list_library_operations(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    after: tuple[dt.datetime, uuid.UUID] | None,
    limit: int,
    kinds: Sequence[str] | None = None,
    user_key: int | None = None,
) -> list[OperationListRow]:
    """Up to ``limit`` library operations after the row ``after`` (its ``created_at`` and id)."""
    statement = page_statement(project, after, limit, kinds=kinds, user_key=user_key)
    return [OperationListRow(*r) for r in await session.execute(statement)]


async def count_library_operations(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    kinds: Sequence[str] | None = None,
    user_key: int | None = None,
) -> int:
    """How many library operations match: the retention caps bound the project to 6,000."""
    found = await session.execute(count_statement(project, kinds=kinds, user_key=user_key))
    return int(found.scalar_one())


def photo_keys_statement(
    op_id: uuid.UUID, after: int, limit: int, view: Sequence[str]
) -> Select[Any]:
    """The photos an operation touched that the library's view keeps, by ``photo_key``: the subjects of its
    claims (a withdraw names the same photo, so it is left out), read through ``uq_claims_op_subject`` led by
    ``op_id``, each joined to its ``photo_state`` row by ``pk_photo_state`` for the ``view`` conjuncts of
    ``query.build`` (over ``photo_state s``; their values are bound by the caller). Keyset on the photo key; no
    ``OFFSET``."""
    state = aliased(PhotoState, name='s')
    return (
        select(ClaimRow.photo_key)
        .join(state, state.photo_key == ClaimRow.photo_key)
        .where(
            ClaimRow.op_id == op_id,
            ClaimRow.kind != 'withdraw',
            ClaimRow.photo_key.is_not(None),
            ClaimRow.photo_key > after,
            text(f'({" AND ".join(view)})'),  # nosec B608  conjuncts of the list builder; values are bound
        )
        .distinct()
        .order_by(ClaimRow.photo_key)
        .limit(limit)
    )


async def operation_photo_keys(
    session: AsyncSession,
    op_id: uuid.UUID,
    *,
    after: int,
    limit: int,
    view: Sequence[str],
    view_params: Mapping[str, Any],
) -> list[int]:
    """Up to ``limit`` photo keys of the operation past ``after`` that the view keeps, ascending (inside
    ``project_tx``: row security adds the project). ``view`` and ``view_params`` are a built list's
    ``where`` and ``params``: the hide rules, the locked folder and the project apply as on every photo list."""
    rows = await session.execute(photo_keys_statement(op_id, after, limit, view), dict(view_params))
    return [r[0] for r in rows]
