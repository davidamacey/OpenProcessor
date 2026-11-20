"""The search-index documents of a stored photo and of its items, for the readers that still read the
search index (re-detect, open-vocabulary runs, the geometry lock) until lanes S4b and S8d move them.

Ingest writes only the record, so a test that drives one of those readers seeds the index with these
documents. The field names are the index mapping's; the module goes with the last such reader.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.services.detection.cascade_detect.sanity import class_provenance


if TYPE_CHECKING:
    from src.services.curation.item_doc import DetectedItem


def search_image_doc(
    *,
    image_id: str,
    image_path: str,
    source: str,
    width: int,
    height: int,
    imohash: str,
    now: str,
) -> dict[str, Any]:
    return {
        'image_id': image_id,
        'image_path': image_path,
        'source': source,
        'width': width,
        'height': height,
        'imohash': imohash,
        'indexed_at': now,
        'original_resolution': f'{width}x{height}',
    }


def search_item_doc(
    *,
    crop_id: str,
    image_id: str,
    image_path: str,
    source: str,
    bbox_norm: list[float],
    item: DetectedItem,
    now: str,
    rank: int,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        'crop_id': crop_id,
        'image_id': image_id,
        'image_path': image_path,
        'source': source,
        'request_id': 'req',
        'bbox_norm': bbox_norm,
        'class_source': item.class_source,
        'confidence': float(item.score),
        'class_validated': False,
        'label_source': item.class_source,
        'test_holdout': False,
        'created_at': now,
        'updated_at': now,
        'crop_area_norm': round((bbox_norm[2] - bbox_norm[0]) * (bbox_norm[3] - bbox_norm[1]), 6),
        'crop_rank_in_image': rank,
    }
    if item.class_id is not None:
        doc['class_id'] = item.class_id
    if item.class_name:
        doc['class_name'] = item.class_name
    if item.proposal_name:
        doc['proposal_name'] = item.proposal_name
    for name in (
        'detector_class_name',
        'detector_class_id',
        'detector_confidence',
        'box_detector',
        'box_detector_version',
    ):
        if getattr(item, name) is not None:
            doc[name] = getattr(item, name)
    if item.class_detector:
        doc.update(
            class_provenance(
                item.class_detector,
                item.class_detector_version or '1',
                labeler='ingest',
                labeled_at=now,
            )
        )
    doc.update(item.extra_fields)
    return doc
