"""Single-class export in region mode and item-crop mode."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from curation.export_fakes import make_region_item, single_class_service
from curation.open_vocab_fixtures import install_cutting_engine
from src.config.region_state import RegionStatus
from src.services.curation.export_models import SingleClassExportProfile


# ---------------------------------------------------------------------------
# Region box source (an earlier internal version's export shape)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_region_mode_splits_positives_hard_negatives_and_empties(tmp_path):
    docs = [
        *[
            make_region_item(i, RegionStatus.DETECTED, region_bbox=[0.4, 0.4, 0.5, 0.45])
            for i in range(10)
        ],
        *[make_region_item(100 + i, RegionStatus.FALSE_POSITIVE) for i in range(3)],
        *[make_region_item(200 + i, RegionStatus.NO_REGION_VISIBLE) for i in range(20)],
    ]
    profile = SingleClassExportProfile(box_source='region', region_class_name='region')
    service = single_class_service(tmp_path, docs, profile)

    result = await service.export(empty_bg_ratio=0.2, seed=2, copy_images=False)

    assert result.positive_images == 10
    # Every human false-positive is kept in full; the empty pool is sampled
    # to empty_bg_ratio * positives on top of that.
    assert result.background_images == 3 + 2
    manifest = json.loads(Path(result.manifest_path).read_text())
    assert manifest['false_positive_background_images'] == 3
    assert manifest['class_name'] == 'region'
    assert '  0: region\n' in (Path(result.export_dir) / 'data.yaml').read_text()


@pytest.mark.asyncio
async def test_region_mode_asks_for_the_empty_frame_sample_with_the_export_seed(tmp_path):
    """The empty-frame sample is cut in the database by a hash of the item key and the export's
    seed (``write_region_manifest``), so one seed always gives one sample; the exporter passes
    its own seed and the baseline's region statuses."""
    docs = [
        make_region_item(i, RegionStatus.DETECTED, region_bbox=[0.4, 0.4, 0.5, 0.45])
        for i in range(4)
    ]
    profile = SingleClassExportProfile(box_source='region', region_class_name='region')
    service = single_class_service(tmp_path, docs, profile)

    await service.export(empty_bg_ratio=0.5, seed=11, copy_images=False)

    (call,) = service.source.region_calls
    assert call['sample_seed'] == 11
    assert call['empty_bg_ratio'] == 0.5
    assert call['statuses'] == ['detected', 'false_positive']


@pytest.mark.asyncio
async def test_region_mode_ignores_verify_rejected(tmp_path):
    """A model-rejected region is an unverified non-detection — training on
    it teaches the next detector the current one's mistakes."""
    docs = [
        make_region_item(0, RegionStatus.DETECTED, region_bbox=[0.4, 0.4, 0.5, 0.45]),
        make_region_item(1, RegionStatus.VERIFY_REJECTED),
    ]
    profile = SingleClassExportProfile(box_source='region')
    service = single_class_service(tmp_path, docs, profile)

    result = await service.export(empty_bg_ratio=1.0, copy_images=False)

    assert result.image_count == 1
    assert result.positive_images == 1


@pytest.mark.asyncio
async def test_region_mode_filters_by_parent_class_ids(tmp_path):
    docs = [
        make_region_item(0, RegionStatus.DETECTED, region_bbox=[0.4, 0.4, 0.5, 0.45]),
        make_region_item(1, RegionStatus.DETECTED, region_bbox=[0.4, 0.4, 0.5, 0.45], class_id=1),
    ]
    profile = SingleClassExportProfile(box_source='region', class_ids=(0, 2))
    service = single_class_service(tmp_path, docs, profile)

    result = await service.export(empty_bg_ratio=0.0, copy_images=False)

    # The narrowing is the database's (the manifest holds the parent classes only), not the exporter's.
    assert service.source.region_calls[0]['class_ids'] == [0, 2]
    assert result.positive_images == 1


@pytest.mark.asyncio
async def test_item_crop_mode_reprojects_the_region_into_the_parent_crop(tmp_path):
    parent = [0.25, 0.25, 0.75, 0.75]
    docs = [
        {
            **make_region_item(0, RegionStatus.DETECTED, region_bbox=[0.5, 0.25, 0.75, 0.75]),
            'bbox_norm': parent,
            'image_id': 'ab' * 16,
        }
    ]
    profile = SingleClassExportProfile(box_source='region')
    service = single_class_service(tmp_path, docs, profile)

    result = await service.export(image_mode='item_crop', empty_bg_ratio=0.0, copy_images=False)

    # One row per ITEM in crop mode, keyed on crop_id rather than image_id.
    label = next((Path(result.export_dir) / 'labels').rglob('crop-0.txt'))
    cid, cx, cy, w, h = label.read_text().split()
    assert cid == '0'
    assert (float(cx), float(cy), float(w), float(h)) == pytest.approx((0.75, 0.5, 0.5, 1.0))


@pytest.mark.asyncio
async def test_item_crop_mode_crops_the_written_image(tmp_path, monkeypatch, photo_front):
    source_root = photo_front.root
    install_cutting_engine(tmp_path, monkeypatch)
    buf = io.BytesIO()
    Image.new('RGB', (400, 400), (10, 20, 30)).save(buf, format='JPEG')
    photo_front.put('0.jpg', buf.getvalue())

    parent = [0.0, 0.0, 0.5, 0.25]  # 200x100 px of the 400x400 source
    docs = [
        {
            **make_region_item(0, RegionStatus.DETECTED, region_bbox=[0.1, 0.05, 0.2, 0.1]),
            'bbox_norm': parent,
            'image_id': 'ab' * 16,
        }
    ]
    profile = SingleClassExportProfile(box_source='region')
    service = single_class_service(tmp_path, docs, profile, source_root=source_root)

    result = await service.export(
        image_mode='item_crop', empty_bg_ratio=0.0, img_max_side=640, copy_images=True
    )

    manifest = json.loads(Path(result.manifest_path).read_text())
    assert manifest['image_copy'] == {'attempted': 1, 'copied': 1, 'failed': 0, 'errors': []}
    written = next((Path(result.export_dir) / 'images').rglob('crop-0.jpg'))
    # Cropped to the parent region, and not upscaled past the source size.
    assert Image.open(written).size == (200, 100)


pytestmark = pytest.mark.usefixtures('export_store')
