"""``POST /export/yolo/preview`` is declared read-only (``x-op-read-only``); this proves it on a
real database: every table has the same row count after the preview as before it, and the
preview still counts the validated items.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _item_read_support import seed_items

from src.routers.curation._export_models import ExportYoloRequest
from src.routers.curation.export import preview_export_yolo
from src.services.classes.registry import get_class_registry


if TYPE_CHECKING:
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.db

pytest_plugins = ['_records_world']

PHOTOS = 200


def _row_counts(pg: Any) -> dict[str, int]:
    """Exact ``count(*)`` of every table in the public schema, by name."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        names = [
            r[0]
            for r in conn.execute(
                'SELECT table_name FROM information_schema.tables '
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' ORDER BY 1"
            )
        ]
        return {
            name: conn.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]  # type: ignore[index]
            for name in names
        }


@pytest.mark.asyncio
async def test_the_export_preview_counts_items_and_writes_no_row(
    pg_env: Any, world: uuid.UUID, session: AsyncSession
) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        seed_items(conn, world, PHOTOS)
    # the classes the seeded items carry (ids 0..4), in the registry the route reads
    registry = get_class_registry()
    ids = [(await registry.ensure_class(f'class {i}'))[0] for i in range(5)]
    assert ids == [0, 1, 2, 3, 4]
    before = _row_counts(pg_env)
    assert before['item_state'] > 0

    preview = await preview_export_yolo(ExportYoloRequest(), session)

    assert preview.object_count > 0
    assert _row_counts(pg_env) == before
