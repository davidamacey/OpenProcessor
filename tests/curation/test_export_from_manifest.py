"""The multi-class exporter reads its rows from the manifest of one snapshot.

A fake source writes the manifest file; nothing here reads a database or a search index.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _class_registry_fake import InMemoryRegistry
from _export_source_fake import EXPORT_ID, FakeExportSource, manifest_row, negative_row

from src.config import CurationConfig
from src.domain.item_filter import ItemFilter
from src.services.curation.export import GenericYoloExportService


pytestmark = pytest.mark.usefixtures('export_store')


def _service(tmp_path: Path, source: FakeExportSource) -> GenericYoloExportService:
    reg = InMemoryRegistry()
    reg.add('sedan')
    reg.add('truck')
    service = GenericYoloExportService(
        source, config=CurationConfig(export_root=tmp_path / 'exports'), registry=reg
    )
    service._prune_old_exports = _no_prune  # type: ignore[method-assign]
    return service


async def _no_prune() -> None:
    return None


async def _export(service: GenericYoloExportService, **kw: Any) -> dict[str, Any]:
    result = await service.export_dataset(copy_images=False, export_name='e', **kw)
    return json.loads(Path(result.manifest_path).read_text(encoding='utf-8'))


@pytest.mark.asyncio
async def test_the_export_records_its_id_and_writes_the_labels_of_the_manifest(
    tmp_path: Path,
) -> None:
    rows = [manifest_row(f'c{i}', i % 2) for i in range(10)]
    manifest = await _export(_service(tmp_path, FakeExportSource(rows)))
    assert manifest['dataset_export_id'] == str(EXPORT_ID)
    assert manifest['object_count'] == 10
    assert manifest['image_count'] == 10
    assert manifest['skipped_items'] == {'no_image_id': 0, 'no_usable_box_or_class': 0}


@pytest.mark.asyncio
async def test_objects_on_the_photo_the_export_does_not_write_are_counted_from_the_snapshot(
    tmp_path: Path,
) -> None:
    rows = [
        manifest_row('a', 0, photo_items=3),  # two more items on the photo, not validated
        manifest_row('b', 0),
        manifest_row('c', 1, bbox=[0.5, 0.5, 0.5, 0.5]),  # no area: validated, not written
    ]
    rows[2]['photo_items'] = 2
    manifest = await _export(_service(tmp_path, FakeExportSource(rows)))
    assert manifest['skipped_items']['no_usable_box_or_class'] == 1
    assert manifest['object_count'] == 2
    assert manifest['unlabeled_items_on_exported_images'] == 2
    assert manifest['images_with_unlabeled_items'] == 1


@pytest.mark.asyncio
async def test_a_frozen_holdout_row_puts_its_image_in_the_test_split(tmp_path: Path) -> None:
    rows = [manifest_row(f'c{i}', 0, holdout=i == 3) for i in range(12)]
    manifest = await _export(_service(tmp_path, FakeExportSource(rows)))
    assert manifest['split_counts']['test'] >= 1
    assert manifest['frozen_holdout_sha']


@pytest.mark.asyncio
async def test_the_filter_reaches_the_source_and_the_preview_asks_for_no_negatives(
    tmp_path: Path,
) -> None:
    source = FakeExportSource([manifest_row('a', 0)], [negative_row('n1', ['sedan'])])
    service = _service(tmp_path, source)
    flt = ItemFilter(dataset_split='val')
    preview = await service.preview_dataset(item_filter=flt)
    assert preview.image_count == 1
    assert source.filters == [flt]
    assert not list(tmp_path.glob('**/*.negatives'))


@pytest.mark.asyncio
async def test_a_reviewed_negative_frame_of_the_manifest_is_written_as_an_empty_label(
    tmp_path: Path,
) -> None:
    source = FakeExportSource(
        [manifest_row(f'c{i}', i % 2) for i in range(6)],
        [negative_row('n1', ['sedan']), negative_row('n2', ['sedan', 'truck'])],
    )
    manifest = await _export(_service(tmp_path, source))
    # n1 is negative for one of the two exported classes only: it may hold the other, so it is left out
    assert manifest['negative_images'] == 1
    assert manifest['negative_frames_skipped_partial'] == 1
    assert manifest['image_count'] == 7
