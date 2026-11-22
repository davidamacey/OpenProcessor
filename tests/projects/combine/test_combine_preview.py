"""Combine preview on the record (projects plan section 6; needs PostgreSQL 18): mapping
validation, suggestions, the pinned ``preview_sha``, the counts a copy will produce and
the guarantee that a preview writes nothing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.services.projects.combine import service
from src.services.projects.combine.models import CombineRequest, CombineStartRequest


if TYPE_CHECKING:
    from .world import RecordWorld

pytestmark = pytest.mark.db

BOX = [0.1, 0.1, 0.5, 0.5]
BOX2 = [0.6, 0.6, 0.9, 0.9]


async def _two_sources(world: RecordWorld) -> None:
    await world.project('cars-a', ['car', 'truck'])
    await world.project('cars-b', ['Car', 'bus'])
    await world.add_image(
        'cars-a', items=[{'cls': 'car', 'bbox': BOX}, {'cls': 'truck', 'bbox': BOX2}]
    )
    await world.add_image(
        'cars-b', items=[{'cls': 'Car', 'bbox': BOX}, {'cls': 'bus', 'bbox': BOX2}]
    )


FULL_MAPPING = {
    'cars-a': [
        {'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'},
        {'dataset_class': 'truck', 'action': 'create', 'new_class_name': 'truck'},
    ],
    'cars-b': [
        {'dataset_class': 'Car', 'action': 'map', 'new_class_name': 'car'},
        {'dataset_class': 'bus', 'action': 'skip'},
    ],
}


async def _preview(world: RecordWorld, request: CombineRequest):
    result, _analysis = await service.preview(request)
    return result


@pytest.mark.asyncio
async def test_unmapped_class_is_an_error_with_its_count(record_world: RecordWorld) -> None:
    world = record_world
    await _two_sources(world)
    mapping = {**FULL_MAPPING, 'cars-b': [FULL_MAPPING['cars-b'][0]]}
    result = await _preview(world, world.request(['cars-a', 'cars-b'], mapping))
    assert not result.ok
    err = next(e for e in result.errors if e.code == 'unmapped_class')
    assert (err.project, err.detail['class'], err.detail['count']) == ('cars-b', 'bus', 1)


@pytest.mark.asyncio
async def test_a_full_mapping_is_ok_and_maps_by_name(record_world: RecordWorld) -> None:
    world = record_world
    await _two_sources(world)
    result = await _preview(world, world.request(['cars-a', 'cars-b'], FULL_MAPPING))
    assert result.ok, result.errors
    classes = {c['name']: c for c in result.target['classes']}
    assert set(classes) == {'car', 'truck'}
    assert classes['car']['count'] == 2  # a's car and b's Car
    assert {(o['project'], o['class']) for o in classes['car']['from']} == {
        ('cars-a', 'car'),
        ('cars-b', 'Car'),
    }
    assert result.target['projected_images'] == 2
    assert result.target['projected_items'] == 3  # a: car + truck, b: Car; the bus is skipped


def test_a_to_or_drop_body_is_not_a_class_mapping_entry() -> None:
    for bad in ({'dataset_class': 'car', 'to': 'vehicle'}, {'dataset_class': 'car', 'drop': True}):
        with pytest.raises(ValidationError):
            CombineRequest.model_validate(
                {
                    'target': {'slug': 't', 'display_name': 't'},
                    'sources': [{'project': 'a'}],
                    'class_mapping': {'a': [bad]},
                }
            )


@pytest.mark.asyncio
async def test_map_to_a_name_no_row_creates_is_invalid(record_world: RecordWorld) -> None:
    world = record_world
    await _two_sources(world)
    mapping = {
        **FULL_MAPPING,
        'cars-b': [
            {'dataset_class': 'Car', 'action': 'map', 'new_class_name': 'vehicle'},
            {'dataset_class': 'bus', 'action': 'skip'},
        ],
    }
    result = await _preview(world, world.request(['cars-a', 'cars-b'], mapping))
    assert [e.code for e in result.errors] == ['mapping_target_invalid']
    assert result.errors[0].detail['new_class_name'] == 'vehicle'


@pytest.mark.asyncio
async def test_suggestions_come_from_w10_name_matching(record_world: RecordWorld) -> None:
    world = record_world
    await _two_sources(world)
    result = await _preview(world, world.request(['cars-a', 'cars-b'], {}))
    suggested = {
        (project, row.dataset_class): (row.action, row.new_class_name)
        for project, rows in result.suggested_mapping.items()
        for row in rows
    }
    assert suggested[('cars-a', 'car')] == ('create', 'car')
    assert suggested[('cars-b', 'Car')] == ('map', 'car')  # case-insensitive match
    assert suggested[('cars-b', 'bus')] == ('create', 'bus')


@pytest.mark.asyncio
async def test_the_preview_has_no_shard_issue(record_world: RecordWorld) -> None:
    world = record_world
    await _two_sources(world)
    request = world.request(['cars-a', 'cars-b'], FULL_MAPPING)

    result = await _preview(world, request)

    assert result.ok
    codes = [i.code for i in (*result.errors, *result.warnings)]
    assert not [c for c in codes if c.startswith('shard')]


@pytest.mark.asyncio
async def test_environment_errors(record_world: RecordWorld) -> None:
    world = record_world
    await _two_sources(world)
    await world.project('taken', ['car'])
    mapping = FULL_MAPPING
    gone = await _preview(world, world.request(['cars-a', 'nope'], mapping))
    assert 'source_not_found' in [e.code for e in gone.errors]
    taken = await _preview(world, world.request(['cars-a', 'cars-b'], mapping, target='taken'))
    assert 'slug_taken' in [e.code for e in taken.errors]
    assert taken.target['slug_available'] is False
    bad = await _preview(world, world.request(['cars-a', 'cars-b'], mapping, target='combine'))
    assert 'slug_invalid' in [e.code for e in bad.errors]
    dup = await _preview(world, world.request(['cars-a', 'cars-a'], mapping))
    assert 'duplicate_source' in [e.code for e in dup.errors]
    self_ = await _preview(world, world.request(['cars-a', 'cars-b'], mapping, target='cars-a'))
    assert 'target_is_source' in [e.code for e in self_.errors]
    many = [f'p{i}' for i in range(9)]
    for slug in many:
        await world.project(slug, ['car'])
    too = await _preview(world, world.request(many, {}))
    assert 'too_many_sources' in [e.code for e in too.errors]
    for result in (gone, taken, bad, dup, self_, too):
        assert result.errors
        assert all(e.message for e in result.errors), [e.code for e in result.errors]


@pytest.mark.asyncio
async def test_a_busy_source_is_refused(
    record_world: RecordWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.projects import busy

    world = record_world
    await _two_sources(world)
    running = busy.JobRef(kind='combine', job_id='cmb_20261001T000000_aaaaaaaa')
    monkeypatch.setattr(
        busy, '_active_job_rows', lambda record: [running] if record.slug == 'cars-a' else []
    )
    result = await _preview(world, world.request(['cars-a', 'cars-b'], FULL_MAPPING))
    err = next(e for e in result.errors if e.code == 'source_busy')
    assert err.project == 'cars-a'
    assert any(j.startswith('combine:') for j in err.detail['jobs'])


@pytest.mark.asyncio
async def test_a_summary_compaction_on_a_source_does_not_block_a_combine(
    record_world: RecordWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The periodic compaction rewrites tallies, not items or classes, and starts on its own."""
    from src.services.projects import busy

    world = record_world
    await _two_sources(world)
    compaction = busy.JobRef(kind='sum_compact', job_id='01a2026f-6ecb-7a65-96bb-954fae26ca79')
    monkeypatch.setattr(busy, '_active_job_rows', lambda record: [compaction])
    result = await _preview(world, world.request(['cars-a', 'cars-b'], FULL_MAPPING))
    assert not [e for e in result.errors if e.code == 'source_busy']


@pytest.mark.asyncio
async def test_preview_sha_changes_when_a_source_changes(record_world: RecordWorld) -> None:
    world = record_world
    await _two_sources(world)
    request = world.request(['cars-a', 'cars-b'], FULL_MAPPING)
    first = (await _preview(world, request)).preview_sha
    assert (await _preview(world, request)).preview_sha == first
    await world.add_image('cars-a', items=[{'cls': 'car', 'bbox': BOX}])
    assert (await _preview(world, request)).preview_sha != first


@pytest.mark.asyncio
async def test_a_stale_sha_is_a_409_on_start(record_world: RecordWorld) -> None:
    world = record_world
    await _two_sources(world)
    request = world.request(['cars-a', 'cars-b'], FULL_MAPPING)
    stale = CombineStartRequest(**request.model_dump(), expected_preview_sha='0' * 64)
    with pytest.raises(RequestRejectedError) as exc:
        await service.start(stale)
    assert exc.value.status_code == 409
    assert exc.value.detail['error'] == 'preview_stale'
    assert 'combined' not in world.records  # no target project was created


@pytest.mark.asyncio
async def test_start_refuses_an_invalid_request_as_422(record_world: RecordWorld) -> None:
    world = record_world
    await _two_sources(world)
    request = world.request(['cars-a', 'cars-b'], {})
    body = CombineStartRequest(**request.model_dump(), expected_preview_sha='x')
    with pytest.raises(RequestRejectedError) as exc:
        await service.start(body)
    assert exc.value.status_code == 422
    assert exc.value.detail['error'] == 'combine_invalid'
    assert exc.value.detail['report']['errors']


@pytest.mark.asyncio
async def test_preview_writes_nothing(record_world: RecordWorld, tmp_path) -> None:
    world = record_world
    await _two_sources(world)
    slugs = ['cars-a', 'cars-b']
    before = {s: world.snapshot(s) for s in slugs}
    projects_before = sorted(world.records)
    files_before = sorted(str(p) for p in tmp_path.rglob('*'))
    result = await _preview(world, world.request(slugs, FULL_MAPPING))
    assert result.ok
    assert {s: world.snapshot(s) for s in slugs} == before
    assert sorted(str(p) for p in tmp_path.rglob('*')) == files_before
    assert sorted(world.records) == projects_before
    assert 'combined' not in world.records


@pytest.mark.asyncio
async def test_projected_items_count_unclassed_items_the_executor_copies(
    record_world: RecordWorld,
) -> None:
    world = record_world
    await _two_sources(world)
    await world.add_image('cars-a', items=[{'bbox': BOX}, {'bbox': BOX2}])
    result = await _preview(world, world.request(['cars-a', 'cars-b'], FULL_MAPPING))
    assert result.target['unclassed_items'] == 2
    assert result.target['projected_items'] == 5  # 3 mapped + 2 unclassed; the bus is skipped
    assert sum(s['items'] for s in result.sources) - 1 == result.target['projected_items']


@pytest.mark.asyncio
async def test_unclassed_items_are_counted_after_dedup(record_world: RecordWorld) -> None:
    world = record_world
    await world.project('cars-a', ['car'])
    await world.project('cars-b', ['car'])
    await world.add_image('cars-a', seed=7, items=[{'bbox': BOX}, {'bbox': BOX2}])
    await world.add_image('cars-b', seed=7, items=[{'bbox': BOX}, {'bbox': BOX2}])
    mapping = {
        'cars-a': [{'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'}],
        'cars-b': [{'dataset_class': 'car', 'action': 'map', 'new_class_name': 'car'}],
    }
    result = await _preview(world, world.request(['cars-a', 'cars-b'], mapping))
    assert result.target['projected_items'] == 2
    assert result.target['unclassed_items'] == 2


@pytest.mark.asyncio
async def test_the_preview_counts_the_bytes_the_copy_will_link_and_copy(
    record_world: RecordWorld,
) -> None:
    """Ruling 8 (a): a dataset-import file on the target's device is linked, the bytes are named."""
    world = record_world
    await world.project('cars-a', ['car'])
    await world.add_image('cars-a', uploaded=True, items=[{'cls': 'car', 'bbox': BOX}])
    await world.add_image('cars-a', items=[{'cls': 'car', 'bbox': BOX2}])  # a file left in place
    mapping = {'cars-a': [{'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'}]}
    result = await _preview(world, world.request(['cars-a'], mapping))
    assert result.ok, result.errors
    assert result.bytes['to_link'] > 0  # the import file: one tmp tree, one device, a hard link
    assert result.bytes['to_copy'] == 0
