"""Combine on the record: the world the combine tests seed sources with (needs PostgreSQL 18; pending
the wave run), and the plans of the reads a combine makes (added with the plan tests)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import sql
from projects.combine.record_world import RecordWorld

from src.db.repos.photos import NewPhoto
from src.db.session import async_session_factory, project_tx
from src.services.curation.ingest_index import store_new_photos


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.db


@pytest.fixture
def record_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_registry: Any) -> RecordWorld:
    return RecordWorld(tmp_path, monkeypatch, pg_registry)


def _photo(n: int, *, image: int | None = None, **extra: Any) -> NewPhoto:
    return NewPhoto(
        image_id=f'{image or n:032x}',
        imohash=bytes([n]) * 16,
        content_sha256=bytes([n]) * 32,
        storage_key=f'source/{n}.jpg',
        size_bytes=10,
        width=4,
        height=3,
        frame=1,
        decode_route='gpu',
        source='test',
        **extra,
    )


@pytest.mark.asyncio
async def test_store_new_photos_decides_each_row_and_keeps_the_source_columns(
    record_world: RecordWorld,
) -> None:
    record = await record_world.project('store-a', ['car'])
    assert record.id is not None
    assert record.lock_key is not None
    first = _photo(1, client_metadata={'k': 1}, source_state='missing')
    plain = _photo(2)
    async with async_session_factory()() as session, project_tx(session, record.id):
        answer = await store_new_photos(session, record.id, record.lock_key, [first, plain, plain])
    assert set(answer.stored) == {first.image_id, plain.image_id}
    assert (answer.duplicate, answer.taken, answer.raced) == ({}, set(), set())

    same_bytes = _photo(1, image=9)  # the project holds these bytes under another id
    other_bytes = _photo(3, image=2)  # an id the project holds for other bytes
    async with async_session_factory()() as session, project_tx(session, record.id):
        again = await store_new_photos(
            session, record.id, record.lock_key, [same_bytes, other_bytes, _photo(4)]
        )
    assert again.duplicate == {same_bytes.image_id: first.image_id}
    assert again.taken == {other_bytes.image_id}
    assert set(again.stored) == {_photo(4).image_id}

    rows = sql(
        record_world.pg,
        'SELECT source_state, client_metadata::text, client_metadata IS NULL FROM photos '
        'WHERE project_id = %s ORDER BY photo_key',
        record.id,
    )
    assert rows == [
        ('missing', '{"k": 1}', False),
        ('present', None, True),
        ('present', None, True),
    ]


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
