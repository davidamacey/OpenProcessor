"""Single-class export in region mode and item-crop mode."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from _export_source_fake import FakeExportSource, rows_from_docs
from PIL import Image

from curation.export_fakes import make_region_item, single_class_service
from curation.open_vocab_fixtures import install_cutting_engine
from src.clients.photo_path_keys import file_key
from src.config.region_state import RegionStatus
from src.domain.results import RegistrySnapshot
from src.services.curation.export_models import SingleClassExportProfile
from src.services.curation.export_single_class_rows import ImageMode, RowCollector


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
    manifest = json.loads((Path(result.export_dir) / 'manifest.json').read_text())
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
    install_cutting_engine(tmp_path, monkeypatch)
    buf = io.BytesIO()
    Image.new('RGB', (400, 400), (10, 20, 30)).save(buf, format='JPEG')
    photo = file_key(photo_front.put('0.jpg', buf.getvalue()))

    parent = [0.0, 0.0, 0.5, 0.25]  # 200x100 px of the 400x400 source
    docs = [
        {
            **make_region_item(0, RegionStatus.DETECTED, region_bbox=[0.1, 0.05, 0.2, 0.1]),
            'bbox_norm': parent,
            'image_id': 'ab' * 16,
            'image_path': photo,
        }
    ]
    profile = SingleClassExportProfile(box_source='region')
    service = single_class_service(tmp_path, docs, profile)

    result = await service.export(
        image_mode='item_crop', empty_bg_ratio=0.0, img_max_side=640, copy_images=True
    )

    manifest = json.loads((Path(result.export_dir) / 'manifest.json').read_text())
    assert manifest['image_copy'] == {'attempted': 1, 'copied': 1, 'failed': 0, 'errors': []}
    written = next((Path(result.export_dir) / 'images').rglob('crop-0.jpg'))
    # Cropped to the parent region, and not upscaled past the source size.
    assert Image.open(written).size == (200, 100)


CLUSTER_A = '00000000-0000-4000-8000-00000000000a'
CLUSTER_B = '00000000-0000-4000-8000-00000000000b'
CLUSTER_C = '00000000-0000-4000-8000-00000000000c'


def _box(box_id: str, state: str, cluster: str | None) -> dict[str, Any]:
    return {
        'box_id': box_id,
        'bbox_norm': [0.1, 0.1, 0.4, 0.4],
        'state': state,
        'cluster_uid': cluster,
    }


def _item(idx: int, status: RegionStatus, boxes: list[dict[str, Any]], frame: int | None = None):
    doc = make_region_item(idx, status)
    doc['region_boxes'] = boxes
    doc['image_id'] = f'img-{idx if frame is None else frame}'
    return doc


async def _strata(docs: list[dict[str, Any]], *, image_mode: ImageMode) -> dict[str, str]:
    source = FakeExportSource(rows_from_docs(docs))
    collector = RowCollector(source, profile=SingleClassExportProfile(box_source='region'))
    rows = await collector.collect(
        registry=RegistrySnapshot(()), image_mode=image_mode, empty_bg_ratio=1.0, seed=1
    )
    return {r.item_id: r.stratum for r in rows}


@pytest.mark.asyncio
async def test_region_strata_are_the_serving_cluster_of_the_first_box_in_the_role_state():
    """The baseline's ``pos:{cluster}`` / ``neg:{cluster}``: the cluster of the item's first accepted
    box (first false-positive box for a hard negative), not of a box in another state; a box with
    no cluster (no serving partition, or not a member) is ``none``; an empty frame is a background."""
    docs = [
        _item(
            0,
            RegionStatus.DETECTED,
            [_box('b0', 'rejected', CLUSTER_C), _box('b1', 'accepted', CLUSTER_A)],
        ),
        _item(
            1,
            RegionStatus.DETECTED,
            [_box('b0', 'accepted', CLUSTER_B), _box('b1', 'accepted', CLUSTER_A)],
        ),
        _item(2, RegionStatus.DETECTED, [_box('b0', 'accepted', None)]),
        _item(3, RegionStatus.FALSE_POSITIVE, [_box('b0', 'false_positive', CLUSTER_C)]),
        _item(4, RegionStatus.FALSE_POSITIVE, [_box('b0', 'false_positive', None)]),
        _item(5, RegionStatus.NO_REGION_VISIBLE, []),
    ]
    strata = await _strata(docs, image_mode='whole_frame')
    assert strata == {
        'img-0': f'pos:{CLUSTER_A}',
        'img-1': f'pos:{CLUSTER_B}',
        'img-2': 'pos:none',
        'img-3': f'neg:{CLUSTER_C}',
        'img-4': 'neg:none',
        'img-5': 'bg:none',
    }


@pytest.mark.asyncio
@pytest.mark.parametrize('image_mode', ['whole_frame', 'item_crop'])
async def test_background_strata_are_the_serving_item_cluster_of_the_empty_frame(
    image_mode: ImageMode,
) -> None:
    """The baseline's ``bg:{cluster_uid}``: the item-level cluster of a region-free frame; an item
    with none is ``bg:none``."""
    docs = [
        {
            **_item(0, RegionStatus.NO_REGION_VISIBLE, []),
            'cluster_uid': CLUSTER_A,
            'bbox_norm': [0, 0, 1, 1],
        },
        {**_item(1, RegionStatus.NO_REGION_VISIBLE, []), 'bbox_norm': [0, 0, 1, 1]},
        {
            **_item(2, RegionStatus.DETECTED, [_box('b0', 'accepted', CLUSTER_B)]),
            'bbox_norm': [0, 0, 1, 1],
        },
    ]
    strata = await _strata(docs, image_mode=image_mode)
    prefix = 'img' if image_mode == 'whole_frame' else 'crop'
    assert strata[f'{prefix}-0'] == f'bg:{CLUSTER_A}'
    assert strata[f'{prefix}-1'] == 'bg:none'


@pytest.mark.asyncio
async def test_a_frame_with_several_items_takes_its_dominant_cluster_stratum():
    docs = [
        _item(0, RegionStatus.DETECTED, [_box('b0', 'accepted', CLUSTER_B)], frame=9),
        _item(1, RegionStatus.DETECTED, [_box('b0', 'accepted', CLUSTER_B)], frame=9),
        _item(2, RegionStatus.DETECTED, [_box('b0', 'accepted', CLUSTER_A)], frame=9),
    ]
    assert await _strata(docs, image_mode='whole_frame') == {'img-9': f'pos:{CLUSTER_B}'}


@pytest.mark.asyncio
async def test_item_crop_strata_are_the_cluster_of_the_items_box():
    docs = [
        {
            **_item(0, RegionStatus.DETECTED, [_box('b0', 'accepted', CLUSTER_A)]),
            'bbox_norm': [0, 0, 1, 1],
        },
        {
            **_item(1, RegionStatus.FALSE_POSITIVE, [_box('b0', 'false_positive', CLUSTER_C)]),
            'bbox_norm': [0, 0, 1, 1],
        },
    ]
    assert await _strata(docs, image_mode='item_crop') == {
        'crop-0': f'pos:{CLUSTER_A}',
        'crop-1': f'neg:{CLUSTER_C}',
    }


pytestmark = pytest.mark.usefixtures('export_store')
