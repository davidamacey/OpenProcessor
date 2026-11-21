"""Combine preview warnings that read the sources' stored state (needs PostgreSQL 18):
``embedding_model_mismatch`` and ``region_profiles_differ``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import sql

from src.config.project_context import bind_project
from src.domain.embedding_spaces import Role, Target
from src.services.config_store.documents import activate, save_config
from src.services.projects.combine import service


if TYPE_CHECKING:
    from .world import RecordWorld

pytestmark = pytest.mark.db

BOX = [0.1, 0.1, 0.5, 0.5]
A, B = 'warn-a', 'warn-b'
MAPPING = {
    A: [{'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'}],
    B: [{'dataset_class': 'car', 'action': 'map', 'new_class_name': 'car'}],
}


async def _warnings(world: RecordWorld, **extra: Any) -> dict[str, Any]:
    result, _ = await service.preview(None, world.request([A, B], MAPPING, **extra))
    assert result.ok, result.errors
    return {w.code + (f':{w.project}' if w.project else ''): w for w in result.warnings}


def _space_keys(world: RecordWorld, slug: str) -> list[str]:
    """The keys of the project's primary spaces: what a new target has."""
    rows = sql(
        world.pg,
        'SELECT DISTINCT space_key FROM embedding_spaces WHERE project_id = %s AND role = %s '
        'ORDER BY 1',
        world.records[slug].id,
        Role.PRIMARY.value,
    )
    return [r[0] for r in rows]


async def _two_projects(world: RecordWorld, *, b_key: str | None = None) -> None:
    for slug in (A, B):
        await world.project(slug, ['car'])
        await world.add_image(slug, items=[{'cls': 'car', 'bbox': BOX}])
        assert world.embedded(slug)
    if b_key is not None:
        sql(
            world.pg,
            'UPDATE embedding_spaces SET space_key = %s WHERE project_id = %s AND target = %s '
            'AND role = %s',
            b_key,
            world.records[B].id,
            Target.ITEM.value,
            Role.PRIMARY.value,
        )


@pytest.mark.asyncio
async def test_a_source_in_another_space_warns_with_its_item_count(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await _two_projects(world, b_key='mobileclip2_s2_v1')
    found = await _warnings(world)
    assert f'embedding_model_mismatch:{A}' not in found
    warning = found[f'embedding_model_mismatch:{B}']
    assert warning.severity == 'warning'
    assert warning.detail == {
        'project': B,
        'items': 1,
        'source_space': 'mobileclip2_s2_v1',
        'target_spaces': _space_keys(world, A),
    }


@pytest.mark.asyncio
async def test_matching_space_keys_do_not_warn(record_world: RecordWorld) -> None:
    world = record_world
    await _two_projects(world)
    assert not [c for c in await _warnings(world) if c.startswith('embedding_model_mismatch')]


async def _activate_profile(world: RecordWorld, slug: str, name: str, body: dict[str, Any]) -> None:
    """Store the profile and activate its revision, as the activate route leaves them."""
    with bind_project(world.records[slug]):
        saved, _ = await save_config(
            kind='region_profile', name=name, body=body, expected_revision=None
        )
        await activate(
            axis='detection_profile', name=name, revision=saved.revision, expected_active=None
        )


@pytest.mark.asyncio
async def test_different_region_profiles_warn_and_name_the_target_profile(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await _two_projects(world)
    await _activate_profile(world, A, 'wheels', {'max_regions_per_item': 3})
    await _activate_profile(world, B, 'wheels', {'max_regions_per_item': 5})
    warning = (await _warnings(world, settings_from=B))['region_profiles_differ']
    names = {p['project']: p['name'] for p in warning.detail['profiles']}
    assert names == {A: 'wheels', B: 'wheels'}
    hashes = {p['hash'] for p in warning.detail['profiles']}
    assert len(hashes) == 2, 'same name, different content must differ'
    assert warning.detail['target_profile']['name'] == 'wheels'


@pytest.mark.asyncio
async def test_identical_region_profiles_do_not_warn(record_world: RecordWorld) -> None:
    world = record_world
    await _two_projects(world)
    for slug in (A, B):
        await _activate_profile(world, slug, 'wheels', {'max_regions_per_item': 3})
    assert 'region_profiles_differ' not in await _warnings(world)
