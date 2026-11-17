"""The combine job (projects plan section 6): copy, class identity by name,
dedup across sources, provenance, hard links, and sources left untouched."""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.clients.photo_path import KeptFile, PhotoPathError, file_key, key_path, originals_dir
from src.services.detection.geometry import crop_id as make_crop_id
from src.services.projects.combine import image_copy

from .world import DIM, World, run_job, snapshot_indexes, tree_hash


S1 = [0.1, 0.1, 0.5, 0.5]
S2 = [0.6, 0.6, 0.9, 0.9]
SHARED_SEED = 500

MAPPING = {
    'cars-a': [
        {'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'},
        {'dataset_class': 'truck', 'action': 'create', 'new_class_name': 'truck'},
    ],
    'cars-b': [
        {'dataset_class': 'sedan', 'action': 'map', 'new_class_name': 'car'},
        {'dataset_class': 'lorry', 'action': 'map', 'new_class_name': 'truck'},
    ],
}


@dataclass
class Scenario:
    a1: str
    a2: str
    a_shared: str
    b1: str
    b2: str
    b_shared: str
    crops: dict[str, str]


def build(world: World) -> Scenario:
    """Two sources of three images; one image is the same file in both. A
    labels the shared frame's two boxes as detector guesses; B has a human
    label on the first (same target class: a merge the human label wins) and
    a different class on the second (a conflict)."""
    world.project('cars-a', ['car', 'truck'])
    world.project('cars-b', ['sedan', 'lorry'])
    human = {
        'class_source': 'human',
        'label_source': 'human',
        'class_validated': True,
    }
    a1, (a1_car,) = world.add_image(
        'cars-a', items=[{'cls': 'car', 'bbox': S1, **human}], vector=True
    )
    a2, (a2_truck,) = world.add_image('cars-a', items=[{'cls': 'truck', 'bbox': S2}])
    a_shared, (a_s1, a_s2) = world.add_image(
        'cars-a',
        seed=SHARED_SEED,
        items=[{'cls': 'car', 'bbox': S1}, {'cls': 'car', 'bbox': S2}],
    )
    b1, (b1_sedan,) = world.add_image('cars-b', items=[{'cls': 'sedan', 'bbox': S1, **human}])
    b2, _ = world.add_image('cars-b')
    b_shared, (b_s1, b_s2) = world.add_image(
        'cars-b',
        seed=SHARED_SEED,
        items=[{'cls': 'sedan', 'bbox': S1, **human}, {'cls': 'lorry', 'bbox': S2}],
    )
    return Scenario(
        a1, a2, a_shared, b1, b2, b_shared,
        {
            'a1_car': a1_car, 'a2_truck': a2_truck, 'a_s1': a_s1, 'a_s2': a_s2,
            'b1_sedan': b1_sedan, 'b_s1': b_s1, 'b_s2': b_s2,
        },
    )  # fmt: skip


def target_item(world: World, scenario: Scenario, origin_crop: str, project: str) -> dict[str, Any]:
    matches = [
        d
        for d in world.items('combined').values()
        if d.get('origin_project') == project and d.get('origin_item_id') == origin_crop
    ]
    assert len(matches) == 1, (origin_crop, matches)
    return matches[0]


@pytest.mark.asyncio
async def test_two_sources_combine_into_one_project(world: World) -> None:
    sc = build(world)
    request = world.request(['cars-a', 'cars-b'], MAPPING)
    run, _target = await run_job(world, request)

    assert run.status == 'completed', run.error
    # 3 + 3 images, the shared one once.
    assert len(world.images('combined')) == 5
    items = world.items('combined')
    assert len(items) == 5  # a: 1+1+2, b: 1 + (shared: one merged, one conflict)
    report = run.report
    assert report['images_copied'] == 5
    assert report['images_duplicate'] == 1
    assert report['items_merged'] == 1
    assert report['items_conflicts'] == 1

    ids = world.registry_ids('combined')
    assert ids == {'car': 0, 'truck': 1}
    for doc in items.values():
        assert doc['class_id'] == ids[doc['class_name']]
        assert doc['import_ids'] == [run.job_id]
        assert doc['origin_project'] in ('cars-a', 'cars-b')
        assert 'cluster_id' not in doc
        # the source project's partition does not exist in the target
        assert not {k for k in doc if k.startswith('cluster_')}
        assert 'class_id_history' not in doc  # snapshots of source numbering
        assert 'label_op_id' not in doc  # a source project's operation means nothing here
    # Class identity: B's "sedan" and "lorry" arrive as car and truck.
    assert target_item(world, sc, sc.crops['b1_sedan'], 'cars-b')['class_name'] == 'car'
    assert target_item(world, sc, sc.crops['a2_truck'], 'cars-a')['class_name'] == 'truck'


@pytest.mark.asyncio
async def test_provenance_and_label_source_are_preserved(world: World) -> None:
    sc = build(world)
    run, _ = await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    human = target_item(world, sc, sc.crops['a1_car'], 'cars-a')
    assert human['label_source'] == 'human'
    assert human['class_validated'] is True
    assert human['origin_image_id'] == sc.a1
    detector = target_item(world, sc, sc.crops['a2_truck'], 'cars-a')
    assert detector['label_source'] == 'detector'
    assert detector['class_validated'] is False
    # The images doc carries the same provenance.
    image = next(d for d in world.images('combined').values() if d['origin_image_id'] == sc.b1)
    assert (image['origin_project'], image['import_ids']) == ('cars-b', [run.job_id])
    # The crop id is recomputed from the TARGET image id.
    for crop_id, doc in world.items('combined').items():
        assert crop_id == make_crop_id(doc['image_id'], doc['bbox_norm'])
        assert doc['image_id'] in world.images('combined')


@pytest.mark.asyncio
async def test_a_duplicate_merges_keeping_the_more_trusted_label(world: World) -> None:
    sc = build(world)
    await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    merged = target_item(world, sc, sc.crops['b_s1'], 'cars-b')  # B's human label won
    assert merged['label_source'] == 'human'
    assert merged['class_validated'] is True
    assert merged['class_name'] == 'car'
    assert merged['crop_id'] == make_crop_id(merged['image_id'], S1)
    assert merged['combine_merged_origins'] == sorted(
        [f'cars-a:{sc.crops["a_s1"]}', f'cars-b:{sc.crops["b_s1"]}']
    )
    assert not merged.get('combine_conflict')
    # A's detector copy of that box is gone: one item per box.
    assert not [
        d for d in world.items('combined').values() if d.get('origin_item_id') == sc.crops['a_s1']
    ]


@pytest.mark.asyncio
async def test_a_conflicting_box_keeps_the_priority_label_and_is_flagged(world: World) -> None:
    sc = build(world)
    await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    conflict = target_item(world, sc, sc.crops['a_s2'], 'cars-a')
    assert conflict['class_name'] == 'car'  # A is listed first; B said truck
    assert conflict['combine_conflict'] is True
    assert conflict['combine_conflict_origins'] == sorted(
        [f'cars-a:{sc.crops["a_s2"]}', f'cars-b:{sc.crops["b_s2"]}']
    )
    assert conflict['class_validated'] is False  # the combine never validates
    flagged = [d for d in world.items('combined').values() if d.get('combine_conflict')]
    assert len(flagged) == 1


@pytest.mark.asyncio
async def test_priority_follows_list_order(world: World) -> None:
    sc = build(world)
    swapped = {'cars-b': MAPPING['cars-b'], 'cars-a': MAPPING['cars-a']}
    await run_job(world, world.request(['cars-b', 'cars-a'], swapped, target='flipped'))
    items = world.items('flipped')
    conflict = next(d for d in items.values() if d.get('combine_conflict'))
    assert conflict['class_name'] == 'truck'  # B first: its "lorry" wins
    assert {conflict['origin_item_id']} == {sc.crops['b_s2']}


@pytest.mark.asyncio
async def test_target_classes_set_the_registry_order(world: World) -> None:
    build(world)
    await run_job(
        world,
        world.request(['cars-a', 'cars-b'], MAPPING, target_classes=['truck', 'car']),
    )
    assert world.registry_ids('combined') == {'truck': 0, 'car': 1}
    for doc in world.items('combined').values():
        assert doc['class_id'] == {'truck': 0, 'car': 1}[doc['class_name']]


@pytest.mark.asyncio
async def test_uploads_are_hard_linked_into_the_target(world: World) -> None:
    sc = build(world)
    await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    target_root = world.records['combined'].resources.upload_root
    for image in world.images('combined').values():
        path = Path(image['image_path'])
        assert path.is_relative_to(target_root), path
        assert path.exists()
    a1_src = Path(world.images('cars-a')[sc.a1]['image_path'])
    a1_dst = next(
        Path(d['image_path'])
        for d in world.images('combined').values()
        if d['origin_image_id'] == sc.a1
    )
    assert a1_dst.stat().st_ino == a1_src.stat().st_ino
    assert a1_src.stat().st_nlink >= 2


@pytest.mark.asyncio
async def test_the_sources_are_unchanged(world: World) -> None:
    build(world)
    slugs = ['cars-a', 'cars-b']
    before = snapshot_indexes(world, slugs)
    dirs = {s: tree_hash(world.records[s].resources.upload_root) for s in slugs}
    registries = {s: world.registry_json(s) for s in slugs}
    await run_job(world, world.request(slugs, MAPPING))
    assert snapshot_indexes(world, slugs) == before  # docs and per-doc versions
    assert {s: tree_hash(world.records[s].resources.upload_root) for s in slugs} == dirs
    assert {s: world.registry_json(s) for s in slugs} == registries


@pytest.mark.asyncio
async def test_validated_only_copies_validated_items_and_their_frames(world: World) -> None:
    sc = build(world)
    await run_job(
        world,
        world.request(
            ['cars-a', 'cars-b'], MAPPING, include={'cars-a': 'validated_only'}, dedup='none'
        ),
    )
    origins = {d['origin_item_id'] for d in world.items('combined').values()}
    assert sc.crops['a1_car'] in origins  # human
    assert sc.crops['a2_truck'] not in origins  # detector guess, excluded
    assert sc.crops['a_s1'] not in origins
    from_a = {
        d['origin_image_id']
        for d in world.images('combined').values()
        if d['origin_project'] == 'cars-a'
    }
    assert from_a == {sc.a1}


@pytest.mark.asyncio
async def test_dedup_none_keeps_both_copies(world: World) -> None:
    build(world)
    run, _ = await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING, dedup='none'))
    assert len(world.images('combined')) == 6
    assert run.report.get('items_merged', 0) == 0


@pytest.mark.asyncio
async def test_skipped_class_is_dropped_and_embeddings_survive_by_dimension(
    world: World,
) -> None:
    world.project('p', ['car', 'bus'])
    _image, (car, bus) = world.add_image(
        'p', items=[{'cls': 'car', 'bbox': S1}, {'cls': 'bus', 'bbox': S2}], vector=True
    )
    mapping = {
        'p': [
            {'dataset_class': 'car', 'action': 'create', 'new_class_name': 'car'},
            {'dataset_class': 'bus', 'action': 'skip'},
        ]
    }
    run, _ = await run_job(world, world.request(['p'], mapping))
    (doc,) = world.items('combined').values()
    assert doc['origin_item_id'] == car
    assert doc['pe_embedding'] == [0.2] * DIM
    assert run.report['items_skipped'] == 1
    assert world.items_index('combined') != world.items_index('p')
    assert bus  # silence unused


@pytest.mark.asyncio
async def test_the_result_carries_the_report_and_the_next_step(world: World) -> None:
    build(world)
    run, _ = await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    assert run.status == 'completed'
    assert run.result is not None
    assert run.result['next_steps'][0]['action'] == 'recluster'
    assert run.ctx.stages[0] == 'registry'
    assert 'images' in run.ctx.stages


@pytest.mark.asyncio
async def test_every_copied_image_claims_its_exact_key_in_the_target(
    world: World, content_rows: Any
) -> None:
    build(world)
    run, _ = await run_job(world, world.request(['cars-a', 'cars-b'], MAPPING))
    assert run.status == 'completed'
    images = world.images('combined')
    assert images
    assert sorted(content_rows.rows.items()) == sorted(
        (d['imohash'], image_id) for image_id, d in images.items()
    )


def _originals(project_key: int | None) -> Path:
    assert project_key is not None
    folder = originals_dir(project_key)
    assert folder is not None
    return folder


STORE_CLASSES = {'cars-a': MAPPING['cars-a']}


def _keyed_store(world: World, monkeypatch: pytest.MonkeyPatch, store: Path) -> None:
    """A local store, and a ``lock_key`` (3, 4, ...) for every project the world makes."""
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{store}')
    make = world.project
    keys = iter(range(3, 100))

    def project(slug: str, classes: list[str], *, status: str = 'active') -> Any:
        record = dataclasses.replace(make(slug, classes, status=status), lock_key=next(keys))
        world.records[slug] = record
        return record

    world.project = project  # type: ignore[method-assign]


def _into_store(world: World, slug: str, image_id: str) -> Path:
    """Move an image of ``slug`` to its kept-original place and point its docs at it."""
    record = world.records[slug]
    assert record.lock_key is not None
    doc = world.images(slug)[image_id]
    old = Path(doc['image_path'])
    sha = hashlib.sha256(old.read_bytes()).hexdigest()
    new = _originals(record.lock_key) / sha[:2] / sha
    new.parent.mkdir(parents=True)
    old.rename(new)
    for stored in (doc, *(d for d in world.items(slug).values() if d['image_id'] == image_id)):
        stored['image_path'] = str(new)
    return new


def _fake_front(monkeypatch: pytest.MonkeyPatch, answer: Any = None) -> AsyncMock:
    """A front whose ``keep`` hard-links the file into the target's folder, as the real one does."""

    async def keep(project_key: int, keys: list[str]) -> list[Any]:
        if answer is not None:
            return [answer]
        out = []
        for key in keys:
            source = key_path(key)
            target = _originals(project_key) / source.parent.name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            created = not target.exists()
            if created:
                target.hardlink_to(source)
            out.append(
                KeptFile(key=file_key(str(target)), size=target.stat().st_size, created=created)
            )
        return out

    client = MagicMock()
    client.keep = AsyncMock(side_effect=keep)
    monkeypatch.setattr(image_copy, 'get_photo_path_client', lambda: client)

    def no_link(*_a: Any, **_k: Any) -> None:
        raise AssertionError('a kept original must not be linked by Python')

    monkeypatch.setattr(image_copy, 'link_or_copy', no_link)
    return client.keep


@pytest.mark.asyncio
async def test_a_kept_original_is_copied_with_one_keep_and_never_linked(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _keyed_store(world, monkeypatch, tmp_path / 'store')
    world.project('cars-a', ['car', 'truck'])
    image_id, _ = world.add_image('cars-a', items=[{'cls': 'car', 'bbox': S1}])
    source_file = _into_store(world, 'cars-a', image_id)
    keep = _fake_front(monkeypatch)

    run, target = await run_job(world, world.request(['cars-a'], STORE_CLASSES))

    assert run.status == 'completed', run.error
    key = f'store/projects/3/originals/{source_file.parent.name}/{source_file.name}'
    keep.assert_awaited_once_with(target.lock_key, [key])
    (copy,) = world.images('combined').values()
    copied = Path(copy['image_path'])
    assert copied == _originals(target.lock_key) / source_file.parent.name / source_file.name
    assert copied.exists()
    assert run.report['files_kept'] == 1


@pytest.mark.asyncio
async def test_a_refused_keep_fails_the_run_and_copies_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _keyed_store(world, monkeypatch, tmp_path / 'store')
    world.project('cars-a', ['car', 'truck'])
    image_id, _ = world.add_image('cars-a', items=[{'cls': 'car', 'bbox': S1}])
    _into_store(world, 'cars-a', image_id)
    _fake_front(monkeypatch, PhotoPathError(key='k', kind='not_found', detail='gone'))

    run, _ = await run_job(world, world.request(['cars-a'], STORE_CLASSES))

    assert run.status == 'failed'
    assert 'not_found' in str(run.error)
    assert not world.images('combined')
