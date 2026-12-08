"""The export datasets in the store are what the dashboard's export step and the Export page count."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from src.services.curation import export_datasets
from src.services.curation.export_support import export_path, exports_key


if TYPE_CHECKING:
    from pathlib import Path


def _export(*parts: str) -> None:
    folder = export_path(exports_key(*parts), write=True)
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text(json.dumps({'version_tag': parts[-1]}))


@pytest.mark.usefixtures('export_store')
def test_every_manifest_under_the_export_root_is_one_dataset() -> None:
    _export('20261113T113856Z')
    _export('plates', '20261113T120000Z')
    export_path(exports_key('empty_dir'), write=True).mkdir(parents=True)
    rows = export_datasets.scan_export_datasets()
    assert sorted((r['kind'], r['version_tag']) for r in rows) == [
        ('single_class', '20261113T120000Z'),
        ('yolo', '20261113T113856Z'),
    ]


@pytest.mark.usefixtures('export_store')
def test_no_export_root_is_no_dataset(tmp_path: Path) -> None:
    assert export_datasets.scan_export_datasets() == []
