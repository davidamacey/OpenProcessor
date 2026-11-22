"""DQ-M8: the "VLM low confidence" queue and the confidence served next to
a label use the confidence of the writer that set the label.

Before the fix the tab also required ``confidence < 0.80`` — the
detector/classifier score, not the VLM's — so VLM-low items on a
confidently-detected crop never reached it, and the only number a client
could print beside a VLM label was that detector score.
"""

from __future__ import annotations


MODEL_SOURCE = 'secondary_model'


def test_vlm_low_conf_filter_selects_on_the_vlm_confidence_not_the_detector_score() -> None:
    from src.db.queries.item_filter import FilterScope, item_filter_sql
    from src.domain.item_filter import ItemFilter

    where = item_filter_sql(ItemFilter(review_tab='vlm_low_conf'), FilterScope()).where
    assert "s.vlm_confidence IN ('medium', 'low')" in where, where
    assert 'confidence <' not in where.replace('vlm_confidence', ''), where
