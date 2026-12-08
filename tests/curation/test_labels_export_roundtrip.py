"""An export of a project with no exportable item is refused, not an empty dataset.

The multi-class exporter takes its items from the manifest of the one export selection
(``export_cohort``: validated, not excluded, not dismissed); the selection itself is tested in
``tests/db/test_export_manifest.py``. Here the manifest is empty.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _class_registry_fake import InMemoryRegistry
from _export_source_fake import FakeExportSource

from src.config import CurationConfig
from src.services.curation.export import GenericYoloExportService
from src.services.curation.export_readiness import NothingToExportError


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_unvalidated_items_are_not_exported(tmp_path: Path) -> None:
    # DQ-M9: with no validated item there is nothing to export — refused,
    # rather than an empty dataset flipped to `current`.
    registry = InMemoryRegistry()
    registry.add('widget')
    cfg = CurationConfig(export_root=tmp_path / 'exports', export_keep_last=0)
    service = GenericYoloExportService(FakeExportSource(), config=cfg, registry=registry)

    with pytest.raises(NothingToExportError):
        await service.export_dataset(version_tag='roundtrip', copy_images=False)
