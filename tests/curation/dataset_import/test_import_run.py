"""The import job end to end: class mapping by name, ledger,
locks, regions, negatives, splits. Ports every assertion of the retired
``test_job_import.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from curation.dataset_import.harness import Harness, activate_region_profile, map_all, write_yolo
from src.domain.region_boxes import read_boxes
from src.services.curation.dataset_import.mapping import ClassMappingEntry


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.db


def _items_of(h: Harness, class_name: str) -> list[dict]:
    return [d for d in h.items.values() if d.get('class_name') == class_name]


@pytest.mark.asyncio
async def test_import_maps_classes_by_name_not_index(tmp_path: Path, monkeypatch) -> None:
    """Dataset ``{0: truck, 1: car}`` against registry ``[car(0), truck(1)]``
    must import trucks as truck: the bug of resolving classes by index."""
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    h.registry.add('truck')
    root = tmp_path / 'ds'
    write_yolo(
        root,
        names=['truck', 'car'],
        images={'a': ['1 0.3 0.3 0.2 0.2', '0 0.7 0.7 0.2 0.2']},
    )
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car', 'truck')))
    assert store.job.read()['status'] == 'completed'
    by_box = {tuple(d['bbox_norm']): d for d in h.items.values()}
    car = next(d for b, d in by_box.items() if b[0] < 0.5)
    truck = next(d for b, d in by_box.items() if b[0] > 0.5)
    assert (car['class_name'], car['class_id']) == ('car', 0)
    assert (truck['class_name'], truck['class_id']) == ('truck', 1)
    for doc in h.items.values():
        assert doc['class_source'] == 'external_label'
        assert doc['class_validated'] is True
        assert doc['label_source'] == 'import'
        assert doc['import_ids'] == [store.import_id]
    # embedded by the shared ingest path: every item has its vector row
    assert h.embedded_items() == set(h.items)


@pytest.mark.asyncio
async def test_create_action_materializes_a_real_class_id(tmp_path: Path, monkeypatch) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(
        root, names=['car', 'truck'], images={'a': ['0 0.3 0.3 0.2 0.2', '1 0.7 0.7 0.2 0.2']}
    )
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car', 'truck')))
    truck = h.registry.get(1)
    assert truck is not None
    assert truck.class_name == 'truck'
    assert _items_of(h, 'truck')[0]['class_id'] == 1
    assert store.read_mapping()['created_classes'] == {'truck': 1}


@pytest.mark.asyncio
async def test_reimport_never_overwrites_a_locked_human_label(tmp_path: Path, monkeypatch) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    h.registry.add('truck')
    bus = h.registry.add('bus')
    root = tmp_path / 'ds'
    write_yolo(
        root, names=['car', 'truck'], images={'a': ['0 0.3 0.3 0.2 0.2', '1 0.7 0.7 0.2 0.2']}
    )
    mapping = map_all(h.registry, 'car', 'truck')
    await h.run(h.request(root, mapping))
    car = _items_of(h, 'car')[0]
    cid = car['crop_id']
    # A human relabels the car as a bus.
    await h.person_label([cid], 'bus')
    # A different dataset version over the same image (a new import key).
    root2 = tmp_path / 'ds2'
    write_yolo(
        root2,
        names=['car', 'truck'],
        images={'a': ['0 0.3 0.3 0.2 0.2', '1 0.7 0.7 0.2 0.2'], 'b': []},
    )
    (root2 / 'images/train/a.jpg').write_bytes((root / 'images/train/a.jpg').read_bytes())
    # same bytes: the image dedups onto the first import's image doc
    store2, _ = await h.run(h.request(root2, mapping, name='v2'))
    after = h.items[cid]
    assert (after['class_id'], after['class_name'], after['class_source']) == (bus, 'bus', 'human')
    assert store2.job.read()['report']['label_conflicts_locked'] == 1


@pytest.mark.asyncio
async def test_first_validated_import_writes_region_boxes(tmp_path: Path, monkeypatch) -> None:
    """R2-M1: the class the import just wrote to the parent must not read as a
    pre-existing lock that drops the region boxes."""
    activate_region_profile(parent_classes=('car',))
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(
        root,
        names=['car', 'wheel'],
        images={'a': ['0 0.3 0.3 0.2 0.2', '1 0.3 0.3 0.05 0.05']},
    )
    mapping = [
        *map_all(h.registry, 'car'),
        ClassMappingEntry(dataset_class='wheel', action='region'),
    ]
    store, _ = await h.run(h.request(root, mapping))
    report = store.job.read()['report']
    assert report['boxes_written'] == 1
    assert report['label_conflicts_locked'] == 0
    parent = next(iter(h.items.values()))
    assert parent['region_status'] == 'detected'
    assert parent['region_validated'] is True
    boxes = read_boxes(parent)
    assert [(b.source, b.state) for b in boxes] == [('import', 'accepted')]
    # the import's operation owns the box claim (the record names it there, not in a detector
    # version); the region profile is the project's activation, not a column of the item
    assert 'box_created' in h.claim_kinds(store.import_id)


@pytest.mark.asyncio
async def test_region_box_outside_every_parent_becomes_a_standalone_item(
    tmp_path: Path, monkeypatch
) -> None:
    activate_region_profile(parent_classes=('car',))
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(
        root,
        names=['car', 'wheel'],
        images={'a': ['0 0.3 0.3 0.2 0.2', '1 0.8 0.8 0.05 0.05']},
    )
    mapping = [
        *map_all(h.registry, 'car'),
        ClassMappingEntry(dataset_class='wheel', action='region'),
    ]
    store, _ = await h.run(h.request(root, mapping))
    standalone = [d for d in h.items.values() if d.get('import_standalone_region')]
    assert len(standalone) == 1
    s = standalone[0]
    assert s.get('class_id') is None
    assert s['class_validated'] is False
    assert [b.state for b in read_boxes(s)] == ['accepted']
    assert store.job.read()['report']['standalone_regions'] == 1


@pytest.mark.asyncio
async def test_negatives_unlabeled_and_splits(tmp_path: Path, monkeypatch) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(
        root,
        names=['car'],
        images={'pos': ['0 0.5 0.5 0.2 0.2'], 'neg': [], 'nofile': None},
        split='val',
    )
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car')))
    report = store.job.read()['report']
    assert (report['negatives'], report['unlabeled'], report['items_created']) == (1, 1, 1)
    states = {d['import_source_stem']: d['import_label_state'] for d in h.images.values()}
    assert states == {'pos': 'labeled', 'neg': 'negative', 'nofile': 'unlabeled'}
    neg = next(d for d in h.images.values() if d['import_source_stem'] == 'neg')
    assert neg['negative_for'] == ['car']
    assert all(d['dataset_split'] == 'val' for d in h.images.values())
    assert all(d['dataset_split'] == 'val' for d in h.items.values())
    assert not [d for d in h.items.values() if d['image_id'] == neg['image_id']]


@pytest.mark.asyncio
async def test_the_item_records_serve_the_imported_split(tmp_path: Path, monkeypatch) -> None:
    from src.config.project_context import current_project_id
    from src.db.repos.item_records import load_item_records
    from src.db.session import async_session_factory, project_tx

    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'pos': ['0 0.5 0.5 0.2 0.2']}, split='val')
    await h.run(h.request(root, map_all(h.registry, 'car')))
    keys = h.item_keys()
    project_id = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        records = await load_item_records(session, keys)
    assert [(r.dataset_split, r.on_negative_frame) for r in records] == [('val', False)]


@pytest.mark.asyncio
async def test_an_imported_test_split_is_the_holdout_by_default(
    tmp_path: Path, monkeypatch
) -> None:
    """A dataset that ships a test split brings its holdout: no option is needed (C11-8)."""
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'t': ['0 0.5 0.5 0.2 0.2']}, split='test')
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car')))
    assert all(d['test_holdout'] is True for d in h.items.values())
    assert store.job.read()['report']['holdout_frozen'] == 1


@pytest.mark.asyncio
async def test_an_explicit_no_freeze_keeps_an_imported_test_split_out_of_the_holdout(
    tmp_path: Path, monkeypatch
) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'t': ['0 0.5 0.5 0.2 0.2']}, split='test')
    await h.run(h.request(root, map_all(h.registry, 'car'), freeze_test_split=False))
    assert not any(d['test_holdout'] for d in h.items.values())


@pytest.mark.asyncio
async def test_an_import_with_no_test_split_freezes_nothing(tmp_path: Path, monkeypatch) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'t': ['0 0.5 0.5 0.2 0.2']}, split='train')
    await h.run(h.request(root, map_all(h.registry, 'car')))
    assert not any(d['test_holdout'] for d in h.items.values())


@pytest.mark.asyncio
async def test_freeze_test_split_marks_holdout_and_leaves_current_untouched(
    tmp_path: Path, monkeypatch
) -> None:
    from src.config.project_context import current_project_id
    from src.db.repos.records import current_holdout_freeze
    from src.db.session import async_session_factory, project_tx
    from tests.records._holdout_rows import list_holdout_freezes

    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'t': ['0 0.5 0.5 0.2 0.2']}, split='test')
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car'), freeze_test_split=True))
    assert all(d['test_holdout'] is True for d in h.items.values())
    project_id = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project_id):
        assert await current_holdout_freeze(session, project_id) is None
        [freeze] = await list_holdout_freezes(session, project_id)
    assert freeze.source.startswith('import:')
    assert store.job.read()['freeze_record'] == str(freeze.id)
    assert store.job.read()['report']['holdout_frozen'] == 1
