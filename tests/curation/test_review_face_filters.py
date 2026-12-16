"""The face filters of a labeling project in the review catalog (plan 17 section 3.6, card F7a): served with their
words and options while the deployment allows faces, and not advertised while it does not."""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args

from src.domain.item_filter import FaceEyes, ItemFilter
from src.services.curation import review_tabs
from src.services.curation.review_filter_specs import FILTER_SPECS


if TYPE_CHECKING:
    import pytest


FACE = ('face_eyes', 'face_smiling', 'min_face_sharpness')


def test_the_three_face_filters_are_served_on_every_tab_of_a_project_that_stores_the_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    for tab in review_tabs.QUEUES:
        assert set(FACE) <= set(review_tabs.tab_filters(tab, faces=True))
        assert set(FACE) <= {
            s['param']
            for t in review_tabs.review_tab_catalog(faces=True)
            for s in t['filter_specs']
        }


def test_no_face_filter_is_advertised_while_the_server_has_faces_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    for tab in review_tabs.QUEUES:
        assert not set(FACE) & set(review_tabs.tab_filters(tab, faces=True))


def test_no_face_filter_is_advertised_to_a_project_that_does_not_store_the_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    for tab in review_tabs.QUEUES:
        assert not set(FACE) & set(review_tabs.tab_filters(tab))
    for served in review_tabs.review_tab_catalog():
        assert not set(FACE) & set(served['filters'])


def test_the_eyes_spec_publishes_the_wire_values_with_labels_and_the_unset_choice() -> None:
    spec = FILTER_SPECS['face_eyes']
    values = [o['value'] for o in spec['options']]
    assert [v for v in values if v] == list(get_args(FaceEyes))
    assert all(o['label'] for o in spec['options'])
    assert spec['allows_unset'] is True


def test_the_other_two_specs_say_what_they_take() -> None:
    smiling = FILTER_SPECS['face_smiling']
    assert smiling['kind'] == 'enum'
    assert [o['value'] for o in smiling['options']] == ['', 'true', 'false']
    assert FILTER_SPECS['min_face_sharpness']['kind'] == 'number'
    assert FILTER_SPECS['min_face_sharpness']['min'] == 0.0


def test_every_spec_default_is_the_filter_model_default() -> None:
    blank = ItemFilter()
    for param in FACE:
        assert FILTER_SPECS[param]['default'] == getattr(blank, param)
