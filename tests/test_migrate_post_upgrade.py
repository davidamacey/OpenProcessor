"""What ``db-migrate`` does after the schema is at head, and in which order.

The ``core`` library is made here and not by the API: this service holds the vector role secret, the
API does not. The core library needs the catalogue rows the sync inserts, so it comes after them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scripts.db import migrate


if TYPE_CHECKING:
    import pytest


def test_the_core_library_is_made_after_the_catalogue_and_the_default_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps: list[str] = []

    async def default_project() -> None:
        steps.append('default_project')

    async def core_library() -> None:
        steps.append('core_library')

    async def run_with_engine(awaitable: Any, name: str, *, one_shot: bool) -> Any:
        assert one_shot
        steps.append(f'engine:{name}')
        return await awaitable

    monkeypatch.setattr(migrate, 'sync_embedding_catalog', lambda: steps.append('catalog'))
    monkeypatch.setattr(migrate, 'seed_builtin_models', lambda: steps.append('engines'))
    monkeypatch.setattr(migrate, 'bootstrap_default_project', default_project)
    monkeypatch.setattr(migrate, 'ensure_core_library', core_library)
    monkeypatch.setattr(migrate, 'run_with_engine', run_with_engine)
    monkeypatch.setattr(migrate, 'repair_renamed_classes', lambda: steps.append('rename_repair'))

    migrate.post_upgrade()

    assert steps == [
        'catalog',
        'engines',
        'engine:op-migrate',
        'default_project',
        'engine:op-migrate-core',
        'core_library',
        'rename_repair',
    ]
