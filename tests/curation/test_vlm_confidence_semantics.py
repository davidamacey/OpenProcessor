"""DQ-M8: the "VLM low confidence" queue and the confidence served next to
a label use the confidence of the writer that set the label.

Before the fix the tab also required ``confidence < 0.80`` — the
detector/classifier score, not the VLM's — so VLM-low items on a
confidently-detected crop never reached it, and the only number a client
could print beside a VLM label was that detector score.
"""

from __future__ import annotations

import pytest
from _embedding_registry_fake import DEFAULT_STATE_FIELDS

from curation.crops_route_fakes import assert_not_moved, refusing_client
from src.domain.ingest_class_sources import classifier_class_sources, is_classifier_class_source
from src.services.curation.class_sources import (
    VLM_CATEGORY_SCORE,
    class_confidence,
    class_source_catalog,
)
from src.services.curation.review_tabs import QUEUE_LABELS
from src.services.curation.wire import serialize_item


MODEL_SOURCE = 'secondary_model'


def test_vlm_low_conf_filter_waits_for_the_review_family(monkeypatch: pytest.MonkeyPatch) -> None:
    # lane S2b moves the tab ids onto the record and restores the rule: select on the VLM's own
    # confidence (a high detector score does not hide it) and ignore a stale VLM category
    assert_not_moved(
        refusing_client(monkeypatch), 'review', 'review_tab', review_tab='vlm_low_conf'
    )


def test_vlm_label_serves_the_vlm_confidence() -> None:
    item = serialize_item(
        {'class_source': 'vlm', 'vlm_confidence': 'low', 'confidence': 0.946},
        'x',
        state_fields=DEFAULT_STATE_FIELDS,
        api_prefix='',
    )
    assert item['class_confidence'] == VLM_CATEGORY_SCORE['low']
    assert item['class_confidence_source'] == 'vlm'
    # The detector/classifier score stays available, under its own meaning.
    assert item['confidence'] == pytest.approx(0.946)


def test_classifier_label_serves_the_classifier_score() -> None:
    item = serialize_item(
        {'class_source': MODEL_SOURCE, 'confidence': 0.61},
        'x',
        state_fields=DEFAULT_STATE_FIELDS,
        api_prefix='',
    )
    assert item['class_confidence'] == pytest.approx(0.61)
    assert item['class_confidence_source'] == 'model'


@pytest.mark.parametrize('source', ['human', 'human_move', 'class_merge', 'unlabeled_proposal'])
def test_labels_without_a_machine_confidence_serve_null(source: str) -> None:
    assert class_confidence({'class_source': source, 'confidence': 0.9}) == (None, None)


def test_unknown_vlm_category_is_null_not_a_guess() -> None:
    assert class_confidence({'class_source': 'vlm', 'confidence': 0.9}) == (None, None)
    assert class_confidence({'class_source': 'vlm', 'vlm_confidence': 'certain'}) == (None, None)


def test_queue_description_names_the_vlm() -> None:
    assert 'VLM' in QUEUE_LABELS['disagreements'][1]


def test_classifier_source_recognition_matches_the_profile_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_INGEST_SECONDARY_DETECTOR_MODEL', 'some_classifier')
    configured = classifier_class_sources()
    assert configured
    assert all(is_classifier_class_source(s) for s in configured)
    # No other writer's value may be mistaken for a classifier.
    others = {e['id'] for e in class_source_catalog()} - configured
    assert not [s for s in others if is_classifier_class_source(s)]
