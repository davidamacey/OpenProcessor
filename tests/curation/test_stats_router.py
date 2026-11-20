"""Unit tests for the /curation/stats/dataset class_source rollup.

Guards against a crop with no class_source (e.g. freshly unlabel_crop'd)
dropping out of the labeled.* buckets entirely instead of landing in
'other', which would break the "buckets sum to total_crops" invariant
``tests/integration/test_stats_router.py`` checks against a fuller
fixture.
"""

from __future__ import annotations

import pytest

from src.services.curation.stats_dataset import rollup_class_sources


def test_missing_class_source_bucket_key_lands_in_other() -> None:
    """An item with a class and no class_source (the summary's '' key) lands in 'other'."""
    rollup = rollup_class_sources({'human': 5, '': 3})
    assert rollup['by_human'] == 5
    assert rollup['other'] == 3
    assert sum(rollup.values()) == 8


def test_labeled_rows_cover_every_provenance_and_sum_to_total() -> None:
    """Served rows include imports (the dashboard once omitted them) and sum to ``total``."""
    from src.services.curation.stats_dataset import labeled_block

    block = labeled_block(
        {
            'by_human': 100,
            'by_vlm': 0,
            'by_classifier': 5,
            'by_detector': 0,
            'by_import': 185,
            'other': 0,
        }
    )
    assert block['total'] == 290
    assert sum(r['count'] for r in block['rows']) == block['total']
    by_key = {r['key']: r for r in block['rows']}
    assert by_key['by_import']['label'] == 'Imported'
    assert by_key['by_import']['share'] == pytest.approx(185 / 290, abs=1e-4)
    assert block['by_import'] == 185


def test_labeled_rows_empty_when_nothing_is_labeled() -> None:
    from src.services.curation.stats_dataset import labeled_block

    block = labeled_block(
        {
            'by_human': 0,
            'by_vlm': 0,
            'by_classifier': 0,
            'by_detector': 0,
            'by_import': 0,
            'other': 0,
        }
    )
    assert block['total'] == 0
    assert all(r['share'] == 0 for r in block['rows'])
