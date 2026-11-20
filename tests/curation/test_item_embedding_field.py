"""Freshly ingested, unlabeled items must reach the review and VLM queues.

Both queues gate on "the item has an embedding". The gate once named a field
(``embedding``) that the items index never carries -- items store their
encoder vector in ``pe_embedding`` -- so every fresh item silently
fell out of ``/review/all`` and the VLM worker's cohort.
"""

from __future__ import annotations

from typing import Any

from curation.query_fakes import matches


def _fresh_unlabeled_doc() -> dict[str, Any]:
    return {
        'crop_id': 'c1',
        'image_id': 'i1',
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        'class_source': 'item_proposal',
        'proposal_name': 'car',
        'class_validated': False,
        'test_holdout': False,
        'pe_embedding': [0.1] * 8,
    }


def _bool(must: list[dict[str, Any]], must_not: list[dict[str, Any]]) -> dict[str, Any]:
    return {'bool': {'must': must, 'must_not': must_not}}


def test_fresh_unlabeled_item_is_in_review_all_tab() -> None:
    from src.services.curation.review_queries import build_tab_query

    must, must_not, _ = build_tab_query(
        'all', vector_field='pe_embedding', include_test=True, text=None, max_rank=None
    )
    assert matches(_fresh_unlabeled_doc(), _bool(must, must_not))


def test_fresh_unlabeled_item_is_in_vlm_worker_cohort() -> None:
    from scripts.curation.vlm_pending import _build_pending_query

    assert matches(_fresh_unlabeled_doc(), _build_pending_query(0.8, vector_field='pe_embedding'))


def test_pipeline_vlm_sweep_fetches_the_item_embedding() -> None:
    from src.services.curation import auto_label_run

    assert 'pe_embedding' in auto_label_run.vlm_sweep_source_fields('pe_embedding')
