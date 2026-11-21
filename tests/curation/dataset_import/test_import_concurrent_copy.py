"""An import whose image content another writer stored after the import's
lookup (an unrefreshed index, #358) attaches its labels to that stored image:
no second images doc, and no labels dropped with the refused create."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from curation.dataset_import.harness import Harness, map_all, write_yolo
from src.services.curation.ingest_dedup import Resolved


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.content_ref import ContentRef


pytestmark = pytest.mark.db


@pytest.mark.asyncio
async def test_import_lands_on_the_copy_stored_after_its_lookup(
    tmp_path: Path, monkeypatch
) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'a': ['0 0.3 0.3 0.2 0.2']})
    # another writer stored the same bytes under another path before the import's lookup answered
    elsewhere = tmp_path / 'elsewhere/a.jpg'
    elsewhere.parent.mkdir()
    elsewhere.write_bytes((root / 'images/train/a.jpg').read_bytes())
    stored = await h.service.ingest_one(h.photo(elsewhere), str(elsewhere.resolve()))
    assert stored.status == 'success'
    image_id = stored.image_id
    assert set(h.images) == {image_id}

    async def unrefreshed_lookup(content: ContentRef) -> Resolved:
        return Resolved(None, content.imohash)

    monkeypatch.setattr(h.service, '_lookup_image', unrefreshed_lookup)

    store, _ = await h.run(h.request(root, map_all(h.registry, 'car')))

    assert store.job.read()['status'] == 'completed'
    assert set(h.images) == {image_id}
    (item,) = (d for d in h.items.values() if d['class_name'] == 'car')
    assert item['image_id'] == image_id
    assert item['label_source'] == 'import'
    report = store.job.read()['report']
    assert (report['images_created'], report['images_reused']) == (0, 1)
    (row,) = store.ledger_rows()
    assert (row['status'], row['image_created'], row['image_id']) == ('ok', False, image_id)
