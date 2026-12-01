"""The Settings page lists the axes for every project: no axis description speaks of one project."""

from __future__ import annotations

from src.services.curation.axis_copy import axis_copy


def test_the_vlm_row_does_not_say_for_this_project_on_a_page_for_all_projects() -> None:
    vlm = next(a for a in axis_copy() if a['axis'] == 'vlm')
    assert 'for this project' not in vlm['description']
    assert 'Each project uses the endpoint activated for it' in vlm['description']


def test_every_axis_has_a_label_and_a_sentence() -> None:
    for axis in axis_copy():
        assert axis['label'].strip()
        assert axis['description'].strip().endswith('.')
