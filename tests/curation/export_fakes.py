"""Factories shared by the dataset export tests.

The exporters read the manifest their source writes; the factories build the generic and the
single-class export services over a fake source (the rows a test states as items-index style
documents), a tmp export root and a tmp class registry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from _class_registry_fake import make_registry
from _export_source_fake import FakeExportSource, rows_from_docs

from src.config import CurationConfig
from src.config.region_fields import RegionFields
from src.services.curation.export import GenericYoloExportService
from src.services.curation.export_single_class import SingleClassExportService


if TYPE_CHECKING:
    from pathlib import Path

    from src.config.region_state import RegionStatus
    from src.services.curation.export_models import SingleClassExportProfile


FIELDS = RegionFields()


def generic_service(
    tmp_path: Path, docs: list[dict[str, Any]], names: list[str]
) -> GenericYoloExportService:
    # no keep-last prune: it reads the pins (training runs, bake-offs) from PostgreSQL
    cfg = CurationConfig(export_root=tmp_path / 'exports', export_keep_last=0)
    registry = make_registry(tmp_path / 'registry', names)
    return GenericYoloExportService(
        FakeExportSource(rows_from_docs(docs)), config=cfg, registry=registry
    )


def single_class_service(
    tmp_path: Path,
    docs: list[dict[str, Any]],
    profile: SingleClassExportProfile,
    *,
    names: list[str] | None = None,
    source_root: Path | None = None,
) -> SingleClassExportService:
    cfg = CurationConfig(
        export_root=tmp_path / 'exports',
        export_keep_last=0,  # a prune reads its pins from PostgreSQL
        source_root=source_root or (tmp_path / 'images'),
    )
    return SingleClassExportService(
        source=FakeExportSource(rows_from_docs(docs)),
        profile=profile,
        config=cfg,
        registry=make_registry(tmp_path / 'registry', names or ['car', 'truck', 'bus']),
    )


def make_item(
    idx: int,
    class_id: int,
    *,
    bbox: list[float] | None = None,
    test_holdout: bool = False,
) -> dict[str, Any]:
    return {
        'crop_id': f'crop-{idx}',
        'image_id': f'img-{idx}',
        'image_path': f'{idx}.jpg',
        'bbox_norm': bbox or [0.1, 0.1, 0.5, 0.5],
        'class_id': class_id,
        'test_holdout': test_holdout,
    }


def make_region_item(
    idx: int,
    status: RegionStatus,
    *,
    region_bbox: list[float] | None = None,
    class_id: int = 0,
    test_holdout: bool = False,
) -> dict[str, Any]:
    doc = make_item(idx, class_id, test_holdout=test_holdout)
    doc[FIELDS.status] = status.value
    doc[FIELDS.boxes] = (
        [{'box_id': 'b1', 'bbox_norm': list(region_bbox), 'state': 'accepted'}]
        if region_bbox is not None
        else []
    )
    return doc
