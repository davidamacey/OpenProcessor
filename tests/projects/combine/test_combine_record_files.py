"""What a combine page does with a source photo's file, position and vectors (needs PostgreSQL 18;
pending the wave run): D-Q1 (a dataset-import file is placed in the target), the target's location
policy over the capture position, and the item vectors in the target's space.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fixtures.job_rows import sql

from src.clients import photo_path_keys

from .record_job import Job
from .record_seed import located


if TYPE_CHECKING:
    from .world import RecordWorld


pytestmark = pytest.mark.db

BOX = [0.1, 0.1, 0.6, 0.6]


def _storage_keys(world: RecordWorld, slug: str) -> list[str]:
    rows = sql(
        world.pg, 'SELECT storage_key FROM photos WHERE project_id = %s', world.records[slug].id
    )
    return [r[0] for r in rows]


@pytest.mark.asyncio
async def test_a_dataset_import_file_is_placed_in_the_targets_upload_folder(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await world.project('file-a', ['car'])
    await world.add_image('file-a', seed=5, uploaded=True, items=[{'bbox': BOX, 'cls': 'car'}])
    (source_key,) = _storage_keys(world, 'file-a')
    assert source_key.startswith('source/project_state/file-a/uploads/')
    source_file = photo_path_keys.key_path(source_key)

    job = Job(world, ['file-a'], 'file-t', ['car'])
    await job.start()
    result = await job.copy(0)

    assert result.counts['files_linked'] + result.counts['files_copied'] == 1  # D-Q1: no refusal
    (target_key,) = _storage_keys(world, 'file-t')
    placed = photo_path_keys.key_path(target_key)
    folder = world.records['file-t'].resources.upload_root / 'combined' / 'file-a'
    assert placed.is_relative_to(folder)
    assert placed.read_bytes() == source_file.read_bytes()
    assert source_file.exists()  # the source's own file is never moved


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('slug', 'policy', 'expected'),
    [
        ('exact', 'store', (48.8584, 2.2945, 'exact')),
        ('coarse', 'store_coarse', (48.86, 2.29, 'coarse')),
        ('none', 'drop', (None, None, None)),
    ],
)
async def test_the_targets_location_policy_decides_the_copied_position(
    record_world: RecordWorld,
    slug: str,
    policy: str,
    expected: tuple[float | None, float | None, str | None],
) -> None:
    world = record_world
    await world.project(f'loc-{slug}-a', ['car'])
    await world.add_image(f'loc-{slug}-a', items=[{'bbox': BOX}], capture=located(48.8584, 2.2945))
    where = (
        'SELECT lat, lon, location_precision, has_location FROM photo_capture WHERE project_id = %s'
    )
    # the source holds the exact fix (its own policy is the default, ``store``)
    assert sql(world.pg, where, world.records[f'loc-{slug}-a'].id) == [
        (48.8584, 2.2945, 'exact', True)
    ]

    job = Job(world, [f'loc-{slug}-a'], f'loc-{slug}-t', ['car'], location_policy=policy)
    await job.start()
    await job.copy(0)

    # the file had a fix either way: ``has_location`` says so, the policy decides the coordinates
    assert sql(world.pg, where, world.records[f'loc-{slug}-t'].id) == [(*expected, True)]


@pytest.mark.asyncio
async def test_item_vectors_are_present_in_the_targets_space(record_world: RecordWorld) -> None:
    world = record_world
    await world.project('vec-a', ['car'])
    # a person's label or freeze pins the box where it is: the crop is the same pixels, so its vector
    # stays the item's own (D10) and is copied
    _, crops = await world.add_image(
        'vec-a',
        items=[
            {'bbox': BOX, 'cls': 'car'},
            {'bbox': [0.5, 0.5, 0.9, 0.9], 'cls': 'car', 'holdout': True},
        ],
    )
    assert world.embedded('vec-a') == set(crops)

    job = Job(world, ['vec-a'], 'vec-t', ['car'], vectors=True)
    await job.start()
    await job.copy(0)

    assert world.embedded('vec-t') == set(crops)
    assert job.counts.get('embeddings_dropped', 0) == 0
