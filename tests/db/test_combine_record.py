"""Combine on the record: the world the combine tests seed sources with (needs PostgreSQL 18; pending
the wave run), and the plans of the reads a combine makes (added with the plan tests)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from projects.combine.record_world import RecordWorld


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.db


@pytest.fixture
def record_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_registry: Any) -> RecordWorld:
    return RecordWorld(tmp_path, monkeypatch, pg_registry)


@pytest.mark.asyncio
async def test_the_world_seeds_sources_through_the_real_paths(record_world: RecordWorld) -> None:
    world = record_world
    await world.project('src-a', ['car', 'truck'])
    await world.project('src-b', ['truck', 'car'])
    assert world.registry_ids('src-a')['car'] != world.registry_ids('src-b')['car']

    image, (labelled, frozen, machine) = await world.add_image(
        'src-a',
        items=[
            {'bbox': [0.1, 0.1, 0.4, 0.4], 'cls': 'truck'},
            {'bbox': [0.5, 0.5, 0.9, 0.9], 'cls': 'car', 'holdout': True},
            {'bbox': [0.2, 0.6, 0.4, 0.9]},
        ],
    )
    drawn = await world.draw('src-a', image, [0.6, 0.1, 0.9, 0.3], 'car')
    items = world.items('src-a')
    assert set(items) == {labelled, frozen, machine, drawn}
    assert items[labelled]['class_name'] == 'truck'
    assert items[labelled]['class_source'] == 'human'
    assert items[frozen]['test_holdout'] is True
    assert items[machine]['class_name'] is None
    assert items[drawn]['class_validated'] is True
    assert {d['image_id'] for d in items.values()} == {image}

    await world.import_dataset(
        'src-b',
        {
            'train': {'one': ['0 0.5 0.5 0.2 0.2'], 'blank': []},
            'test': {'two': ['1 0.4 0.4 0.2 0.2']},
        },
        ['truck', 'car'],
    )
    photos = world.images('src-b')
    assert sorted(p['dataset_split'] for p in photos.values()) == ['test', 'train', 'train']
    assert [p['import_label_state'] for p in photos.values()].count('negative') == 1
    assert {d['class_name'] for d in world.items('src-b').values()} == {'truck', 'car'}

    # a project's reads never show another project's rows
    assert not set(items) & set(world.items('src-b'))
    before = world.snapshot('src-a')
    assert before['photos'] == 1
    assert before['items'] == 4
    assert world.snapshot('src-a') == before
