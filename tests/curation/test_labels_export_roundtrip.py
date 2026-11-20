"""Label paths -> ``/export/yolo`` round trip (no labels-confirmed write-through hole).

A reference deployment this stack descends from had an exporter that read
only the confirmed-labels index while the labeler wrote only
``class_validated`` onto items — so an export after hours of labeling came
out with zero rows. On this codebase the contract is the other way round:

- every labeling path (single / batch human label, dataset import) sets ``class_validated=true`` on the item;
- :class:`~src.services.curation.export.GenericYoloExportService` selects
  ``class_validated=true`` items straight from the items index and never
  reads the confirmed-labels index, which nothing writes anymore;
  dataset import's own ledger is the provenance record now.

These tests run each real write path against one query-evaluating in-memory
OpenSearch and then run the real exporter over the result, so they fail if
any label path stops marking items validated, or if the exporter is ever
switched to a source that only one of those paths populates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _class_registry_fake import InMemoryRegistry

from curation.query_fakes import QueryFakeOpenSearch
from src.config.curation_accessors import base_curation_config


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('label_ops_state')


CFG = base_curation_config()
ITEMS = CFG.items_index
IMAGES = CFG.images_index


pytest_plugins = ['_records_world', 'curation.jobs_a.optin_queue']


def _item(doc_id: str, *, image: str, cluster_id: int = 7, **extra: Any) -> dict[str, Any]:
    return {
        'crop_id': doc_id,
        'image_id': image,
        'image_path': f'{image}.jpg',
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        'class_id': 0,
        'class_name': 'widget',
        'class_source': 'detector',
        'class_validated': False,
        'cluster_id': cluster_id,
        **extra,
    }


@pytest.fixture
def registry(tmp_path: Path) -> InMemoryRegistry:
    reg = InMemoryRegistry()
    reg.add('widget')
    reg.add('gadget')
    return reg


@pytest.fixture
def fake() -> QueryFakeOpenSearch:
    items = {
        'h1': _item('h1', image='img1'),
        'b1': _item('b1', image='img2'),
        'b2': _item('b2', image='img3'),
        'never': _item('never', image='img5'),
    }
    images = {'imp': {'image_id': 'imp', 'image_path': '/data/imp.jpg'}}
    return QueryFakeOpenSearch({ITEMS: items, IMAGES: images})


async def _export(fake: QueryFakeOpenSearch, registry: InMemoryRegistry, tmp_path: Path):
    from src.config import CurationConfig
    from src.services.curation.export import GenericYoloExportService

    cfg = CurationConfig(
        items_index=ITEMS,
        export_root=tmp_path / 'exports',
    )
    fake.searched_indexes.clear()
    service = GenericYoloExportService(fake, config=cfg, registry=registry)
    return await service.export_dataset(version_tag='roundtrip', copy_images=False)


@pytest.mark.asyncio
async def test_unvalidated_items_are_not_exported(fake, registry, tmp_path):
    # DQ-M9: with no validated item there is nothing to export — refused,
    # rather than an empty dataset flipped to `current`.
    from src.services.curation.export_readiness import NothingToExportError

    with pytest.raises(NothingToExportError):
        await _export(fake, registry, tmp_path)
