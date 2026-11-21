"""Import over existing machine items, ``processing: propose``, suggestion
trust and region undo."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from curation.dataset_import.harness import (
    Harness,
    activate_region_profile,
    map_all,
    write_yolo,
    write_yolo_splits,
)
from src.config.region_fields import get_region_fields
from src.domain.region_boxes import read_boxes
from src.services.curation.dataset_import.mapping import ClassMappingEntry


if TYPE_CHECKING:
    from pathlib import Path

# The fake detector's one box, and a label equal to it (cx, cy, w, h).
DET = (0.1, 0.1, 0.5, 0.5)
SAME = '0 0.3 0.3 0.4 0.4'
FAR = '0 0.8 0.8 0.1 0.1'


pytestmark = pytest.mark.db


async def _ingest_machine_item(h: Harness, image: Path) -> str:
    result = await h.service.ingest_one(h.photo(image), str(image.resolve()))
    assert result.status == 'success', result
    (cid,) = h.items
    return cid


@pytest.mark.asyncio
async def test_import_relabels_a_machine_item_and_its_undo_puts_the_machine_class_back(
    tmp_path: Path, monkeypatch
) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'a': [SAME]})
    cid = await _ingest_machine_item(h, root / 'images/train/a.jpg')
    machine = dict(h.items[cid])
    assert machine['class_validated'] is False

    store, _ = await h.run(h.request(root, map_all(h.registry, 'car')))
    assert list(h.items) == [cid]  # same item, relabeled in place
    item = h.items[cid]
    assert (item['class_name'], item['class_validated']) == ('car', True)
    ledger = [i for r in store.ledger_rows() for i in r['items']]
    assert [i['action'] for i in ledger] == ['updated']

    report = await h.undo(store.import_id)
    assert (report.items_restored, report.items_deleted) == (1, 0)
    restored = h.items[cid]
    for field in ('class_source', 'class_validated', 'label_source'):
        assert restored.get(field) == machine.get(field), field
    assert restored.get('class_id') == machine.get('class_id')
    assert restored['import_ids'] == []


@pytest.mark.asyncio
async def test_undo_keeps_a_relabel_a_human_made_after_the_import(
    tmp_path: Path, monkeypatch
) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    h.registry.add('bus')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'a': [SAME]})
    cid = await _ingest_machine_item(h, root / 'images/train/a.jpg')
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car')))
    await h.person_label([cid], 'bus')
    report = await h.undo(store.import_id)
    assert report.items_restored == 0
    assert (h.items[cid]['class_name'], h.items[cid]['class_source']) == ('bus', 'human')


@pytest.mark.asyncio
async def test_propose_merges_matches_and_creates_the_rest(tmp_path: Path, monkeypatch) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'match': [SAME], 'far': [FAR], 'neg': []})
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car'), processing='propose'))
    report = store.job.read()['report']
    imported = [d for d in h.items.values() if d['class_source'] == 'external_label']
    # a machine item the import proposed: the ledger names it, and it carries no dataset label
    proposed_ids = {
        i['crop_id'] for r in store.ledger_rows() for i in r['items'] if i['action'] == 'proposal'
    }
    proposals = [d for cid, d in h.items.items() if cid in proposed_ids]
    assert len(imported) == 2
    assert all(d['class_validated'] for d in imported)
    # 'match': the detector box equals the label: noted, not duplicated.
    matched = next(d for d in imported if d['import_source_stem'] == 'match')
    assert matched['proposal_chain'] == ['primary:match']
    # 'far' (label elsewhere) and 'neg' (no label): each gets one machine item.
    assert len(proposals) == 2
    assert all(p['class_validated'] is False for p in proposals)
    # ``proposed_by_import`` names the machine items of this import and not its validated labels
    assert {p['proposed_by_import'] for p in proposals} == {store.import_id}
    assert all(d['proposed_by_import'] is None for d in imported)
    on_neg = [p for p in proposals if p['on_negative_frame']]
    assert len(on_neg) == 1
    assert report['proposals_created'] == 2
    assert report['proposals_merged'] == 1
    counts = report['disagreement_counts']
    assert counts['missed_labels'] == 1  # the 'far' label no detection overlapped
    # Imported labels are exactly what the dataset said.
    for d in imported:
        assert d['class_name'] == 'car'


@pytest.mark.asyncio
async def test_undo_removes_the_machine_items_a_propose_import_added(
    tmp_path: Path, monkeypatch
) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'far': [FAR], 'neg': []})
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car'), processing='propose'))
    assert [d['proposed_by_import'] for d in h.items.values() if d['proposed_by_import']]
    await h.undo(store.import_id)
    assert not [d for d in h.items.values() if d['proposed_by_import']]
    assert not [d for d in h.items.values() if d['import_ids']]


@pytest.mark.asyncio
async def test_processing_none_never_calls_the_detector(tmp_path: Path, monkeypatch) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'a': [SAME], 'neg': []})
    await h.run(h.request(root, map_all(h.registry, 'car')))
    assert h.triton.batch_sizes == []
    assert not any(c['plan'].runs('detect') for c in h.engine.calls)


@pytest.mark.asyncio
async def test_suggestion_trust_is_not_locked_and_boxes_are_proposed(
    tmp_path: Path, monkeypatch
) -> None:
    activate_region_profile(parent_classes=('car',))
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car', 'wheel'], images={'a': [SAME, '1 0.3 0.3 0.05 0.05']})
    mapping = [
        *map_all(h.registry, 'car'),
        ClassMappingEntry(dataset_class='wheel', action='region'),
    ]
    await h.run(h.request(root, mapping, label_trust='suggestion'))
    (item,) = h.items.values()
    F = get_region_fields()
    assert item['class_validated'] is False
    assert item[F.validated] is False
    assert [b.state for b in read_boxes(item, F)] == ['proposed']
    # the proposed box is the import's own: it carries no region result, so the region worker's
    # queue never sees it (tests/db/test_import_record.py proves the queue)
    assert item[F.status] is None


@pytest.mark.asyncio
async def test_region_undo_removes_import_boxes_but_keeps_a_human_box(
    tmp_path: Path, monkeypatch
) -> None:
    activate_region_profile(parent_classes=('car',))
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    row = [SAME, '1 0.3 0.3 0.05 0.05']
    write_yolo_splits(root, names=['car', 'wheel'], splits={'train': {'a': row, 'b': row}})
    mapping = [
        *map_all(h.registry, 'car'),
        ClassMappingEntry(dataset_class='wheel', action='region'),
    ]
    store, _ = await h.run(h.request(root, mapping))
    by_stem = {d['import_source_stem']: cid for cid, d in h.items.items()}
    kept, untouched = by_stem['a'], by_stem['b']
    F = get_region_fields()
    # A person adds a box to a's set: saving the set accepts the import's box with it (the set
    # is the person's now); b's set is only the import's.
    await h.person_region_box([kept], [0.2, 0.2, 0.25, 0.25])
    held = [b.box_id for b in read_boxes(h.items[kept], F)]
    assert len(held) == 2

    report = await h.undo(store.import_id)
    assert report.boxes_removed == 1  # b's box, withdrawn with the import
    assert (report.boxes_kept_human_edited, report.items_kept_human_edited) == (1, 1)
    assert untouched not in h.items
    assert [b.box_id for b in read_boxes(h.items[kept], F)] == held
    assert h.items[kept][F.status] == 'detected'
