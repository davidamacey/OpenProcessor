"""``model_suppression_settings``: what each detector suppresses with, when it is not the model's own.

Deployment data like ``serving_reports`` (one row per model name, no row-level security): the settings of a
model are the same for every project. A null column is the model's own value (its ``model.json``). The
statements are text so ``tests/db/test_model_suppression_plans.py`` reads their plans; both go through the
unique key on ``model_name``. Every function takes the caller's session inside a transaction and never commits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import text

from src.domain.suppression import SuppressionSettings


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

READ_SQL: Final = (
    'SELECT model_name, conf, iou, agnostic, max_det, updated_at '
    'FROM model_suppression_settings WHERE model_name = ANY(:names)'
)
"""The settings of the models named; at most one row each (the unique key probes them)."""
# upsert kept as written: updated_at moves on every write and the statement returns it
UPSERT_SQL: Final = (
    'INSERT INTO model_suppression_settings (model_name, conf, iou, agnostic, max_det) '
    'VALUES (:name, :conf, :iou, :agnostic, :max_det) '
    'ON CONFLICT (model_name) DO UPDATE SET conf = EXCLUDED.conf, iou = EXCLUDED.iou, '
    'agnostic = EXCLUDED.agnostic, max_det = EXCLUDED.max_det, updated_at = now() '
    'RETURNING updated_at'
)
DELETE_SQL: Final = 'DELETE FROM model_suppression_settings WHERE model_name = :name'
_READ = text(READ_SQL)
_UPSERT = text(UPSERT_SQL)
_DELETE = text(DELETE_SQL)


async def read_many(session: AsyncSession, names: Sequence[str]) -> dict[str, SuppressionSettings]:
    """The stored settings of each of ``names`` that has any; a model with none is absent."""
    if not names:
        return {}
    rows = await session.execute(_READ, {'names': list(names)})
    return {
        row.model_name: SuppressionSettings(
            conf=row.conf, iou=row.iou, agnostic=row.agnostic, max_det=row.max_det
        )
        for row in rows
    }


async def write(session: AsyncSession, name: str, settings: SuppressionSettings) -> None:
    """Store ``settings`` for ``name`` whole; all-null settings remove the row (the model's own again)."""
    if settings.is_empty:
        await session.execute(_DELETE, {'name': name})
        return
    await session.execute(
        _UPSERT,
        {
            'name': name,
            'conf': settings.conf,
            'iou': settings.iou,
            'agnostic': settings.agnostic,
            'max_det': settings.max_det,
        },
    )
