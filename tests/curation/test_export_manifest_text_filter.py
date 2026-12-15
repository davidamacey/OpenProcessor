"""An export made with a filter on text records that the filter was used and never its value.

``manifest.json`` is copied into training sets and experiment artifacts and is not a place for a
reading of plate text: the filter's ``region_text`` (a plate typed into the search) and
``item_text`` stay out of it, a flag says a text filter narrowed the export. Synthetic marker only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _class_registry_fake import InMemoryRegistry
from _export_source_fake import FakeExportSource, manifest_row

from src.config import CurationConfig
from src.domain.item_filter import ItemFilter, manifest_form
from src.services.curation.export import GenericYoloExportService
from tests._fake_args import stub_attr


pytestmark = pytest.mark.usefixtures('export_store')

MARK = 'ZZ99QQ8LEAK'


async def _no_prune() -> None:
    return None


async def _export(tmp_path: Path, item_filter: ItemFilter | None) -> dict[str, Any]:
    registry = InMemoryRegistry()
    registry.add('sedan')
    registry.add('truck')
    source = FakeExportSource([manifest_row(f'c{i}', i % 2) for i in range(4)])
    service = GenericYoloExportService(
        source, config=CurationConfig(export_root=tmp_path / 'exports'), registry=registry
    )
    stub_attr(service, '_prune_old_exports', _no_prune)
    result = await service.export_dataset(
        copy_images=False, export_name='e', item_filter=item_filter
    )
    return json.loads((Path(result.export_dir) / 'manifest.json').read_text(encoding='utf-8'))


def test_the_recorded_form_drops_the_text_and_says_a_text_filter_was_used() -> None:
    flt = ItemFilter(
        region_text=MARK, region_text_match='fuzzy', item_text=f'{MARK}2', dataset_split='val'
    )
    assert manifest_form(flt) == {'dataset_split': 'val', 'text_filter_used': True}


def test_a_filter_without_text_is_recorded_as_it_was() -> None:
    assert manifest_form(ItemFilter(dataset_split='val')) == {'dataset_split': 'val'}
    assert manifest_form(None) is None


@pytest.mark.asyncio
async def test_the_manifest_of_an_export_filtered_by_text_holds_no_reading(tmp_path: Path) -> None:
    manifest = await _export(tmp_path, ItemFilter(region_text=MARK, dataset_split='val'))
    assert MARK not in json.dumps(manifest)
    assert manifest['item_filter'] == {'dataset_split': 'val', 'text_filter_used': True}
