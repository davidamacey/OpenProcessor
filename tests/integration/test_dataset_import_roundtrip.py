"""An OpenProcessor export re-imports faithfully: into a fresh
project the labels, splits and frozen test set round-trip; into the project
that exported it nothing is written."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from typing import TYPE_CHECKING, Any

import pytest
from curation.dataset_import.harness import write_yolo_splits
from projects.combine.world import RecordWorld

from integration.record_export import export_project
from src.services.curation.dataset_import.mapping import ClassMappingEntry


if TYPE_CHECKING:
    from pathlib import Path

    from curation.dataset_import.harness import Harness


SPLITS = {
    'train': {
        't1': ['0 0.3 0.3 0.2 0.2', '1 0.7 0.7 0.2 0.2'],
        't2': ['0 0.5 0.5 0.3 0.3'],
        't3': ['1 0.4 0.4 0.2 0.2'],
    },
    'val': {'v1': ['0 0.2 0.2 0.1 0.1']},
    'test': {'x1': ['1 0.6 0.6 0.2 0.2'], 'x2': ['0 0.5 0.5 0.4 0.4']},
}


pytestmark = pytest.mark.db


async def _mapping(h: Harness, root: Path) -> list[ClassMappingEntry]:
    out = []
    for name, s in (await h.prepare(h.request(root))).suggestions.items():
        if s.action == 'map':
            out.append(ClassMappingEntry(dataset_class=name, action='map', class_id=s.class_id))
        else:
            out.append(ClassMappingEntry(dataset_class=name, action='create', new_class_name=name))
    return out


async def _import(world: RecordWorld, slug: str, root: Path, **options: Any) -> dict[str, Any]:
    with world.bound(slug) as h:
        store, _ = await h.run(h.request(root, await _mapping(h, root), **options))
        return store.job.read()


async def _export(world: RecordWorld, slug: str, tag: str, src: Path) -> Path:
    """The real export of the project, with each exported photo's file placed beside its labels.
    The exporter's own picture copy resolves a stored ``image_path`` as a path under the source
    root, not as a ``source/...`` key (``export_support._resolve_source_path``), so it copies none
    of a record project's photos: the files are placed here from the fixture folder."""
    export = await export_project(world, slug, tag)
    with world.bound(slug) as h:
        stems = {d['image_id']: d['import_source_stem'] for d in h.images.values()}
    for label in sorted(export.glob('labels/*/*.txt')):
        original = next(src.rglob(f'images/*/{stems[label.stem]}.jpg'))
        target = export / 'images' / label.parent.name / f'{label.stem}.jpg'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
    return export


def _rows_by_stem(export: Path, stem_of_label: dict[str, str]) -> dict[str, tuple[str, Counter]]:
    """``{source stem: (split, multiset of 'name cx cy w h' rows)}``."""
    data = (export / 'data.yaml').read_text()
    names_line = next(line for line in data.splitlines() if line.startswith('names:'))
    names = json.loads(names_line.removeprefix('names:').strip())
    out: dict[str, tuple[str, Counter]] = {}
    for label in sorted(export.glob('labels/*/*.txt')):
        rows: Counter[str] = Counter()
        for line in label.read_text().splitlines():
            if line.strip():
                cls, *rest = line.split()
                rows[' '.join([names[int(cls)], *rest])] += 1
        out[stem_of_label.get(label.stem, label.stem)] = (label.parent.name, rows)
    return out


@pytest.mark.asyncio
async def test_export_reimports_into_a_fresh_project_and_round_trips(
    tmp_path: Path, monkeypatch, pg_registry: Any
) -> None:
    world = RecordWorld(tmp_path, monkeypatch, pg_registry)
    await world.project('proj-a', [])
    await world.project('proj-b', [])
    src = tmp_path / 'src'
    write_yolo_splits(src, names=['car', 'truck'], splits=SPLITS)
    state_a = await _import(world, 'proj-a', src, freeze_test_split=True)
    assert state_a['status'] == 'completed', state_a
    export_a = await _export(world, 'proj-a', 'a', src)
    manifest_a = json.loads((export_a / 'manifest.json').read_text())
    # The imported test split is kept, not recomputed by hash.
    with world.bound('proj-a') as a:
        images_a = a.images
    split_of = {d['import_source_stem']: d['dataset_split'] for d in images_a.values()}
    exported_a = _rows_by_stem(export_a, {})  # keyed by the exporter's stem: A's image id
    by_original = {d['import_source_stem']: exported_a[d['image_id']] for d in images_a.values()}
    assert {stem: split for stem, (split, _r) in by_original.items()} == split_of

    state_b = await _import(world, 'proj-b', export_a)
    assert state_b['status'] == 'completed', state_b
    assert state_b['source_format'] == 'openprocessor_export'
    # The export's frozen test split is kept by default.
    with world.bound('proj-b') as b:
        test_items = [d for d in b.items.values() if d['dataset_split'] == 'test']
        images_b = b.images
    assert test_items
    assert all(d['test_holdout'] is True for d in test_items)
    export_b = await _export(world, 'proj-b', 'b', export_a)
    exported_b = _rows_by_stem(
        export_b, {d['image_id']: d['import_source_stem'] for d in images_b.values()}
    )
    assert exported_b == exported_a
    manifest_b = json.loads((export_b / 'manifest.json').read_text())
    assert manifest_b.get('source_frozen_test_sha') == manifest_a.get('frozen_test_sha')


@pytest.mark.asyncio
async def test_export_reimports_into_its_own_project_writing_no_labels(
    tmp_path: Path, monkeypatch, pg_registry: Any
) -> None:
    world = RecordWorld(tmp_path, monkeypatch, pg_registry)
    await world.project('proj-a', [])
    src = tmp_path / 'src'
    write_yolo_splits(src, names=['car', 'truck'], splits=SPLITS)
    await _import(world, 'proj-a', src)
    export_a = await _export(world, 'proj-a', 'a', src)
    with world.bound('proj-a') as a:
        before = {k: dict(v) for k, v in a.items.items()}
        n_images = len(a.images)
    state = await _import(world, 'proj-a', export_a)
    report = state['report']
    assert report['items_created'] == 0
    assert report['items_updated'] == 0
    assert report['images_created'] == 0
    with world.bound('proj-a') as a:
        assert len(a.images) == n_images  # the exported copies were not ingested
        for cid, doc in before.items():
            for field in ('class_id', 'class_name', 'class_source', 'bbox_norm', 'class_validated'):
                assert a.items[cid][field] == doc[field], field
