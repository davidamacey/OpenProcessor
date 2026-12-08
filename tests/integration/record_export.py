"""The real multi-class exporter over a project of the record (a ``RecordWorld`` project)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from src.config.project_context import bind_project
from src.db.session import async_session_factory
from src.services.classes.registry import get_class_registry
from src.services.curation.export import GenericYoloExportService
from src.services.curation.export_source import DbExportSource
from src.services.curation.location_policy_store import get_location_policy


if TYPE_CHECKING:
    from projects.combine.world import RecordWorld

    from src.services.classes.registry import ClassRegistry


async def export_project(
    world: RecordWorld,
    slug: str,
    tag: str,
    *,
    registry: ClassRegistry | None = None,
    copy_images: bool = False,
) -> Path:
    """Export ``slug`` as its record shows it into a store under the world's folder and return the
    export folder. ``registry`` is the class registry to name classes with (the project's own when
    not given)."""
    record = world.records[slug]
    assert record.id is not None
    store = world.tmp / 'store'
    store.mkdir(exist_ok=True)
    world.monkeypatch.setenv('OP_STORAGE_URL', f'file://{store}')
    with bind_project(record):
        async with async_session_factory()() as session:
            service = GenericYoloExportService(
                DbExportSource(session, record.id),
                registry=registry or get_class_registry(),
                location_policy=get_location_policy,
            )
            result = await service.export_dataset(version_tag=tag, copy_images=copy_images)
    return Path(result.export_dir)
