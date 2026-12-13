"""The region write carries each new box's measures into its ``region_boxes`` row (plan 17 section 11, CQ14)."""

from __future__ import annotations

from src.db.repos.region_results import IdPlan, NewBox, RegionItemResult, _writes


def test_a_box_row_holds_the_measures_and_an_unmeasured_box_holds_none() -> None:
    measured = NewBox(
        bbox=(0.1, 0.1, 0.2, 0.2),
        state='accepted',
        sharpness=2.0,
        exposure_dark=0.3,
        exposure_bright=0.1,
    )
    unmeasured = NewBox(bbox=(0.5, 0.5, 0.6, 0.6), state='accepted')
    item = RegionItemResult(7, 3, [measured, unmeasured])
    plan = IdPlan(ids=('b1', 'b2'), box_seq=2, stale=())
    [write] = [w for w in _writes([item], {7: plan}, {7: 1}) if w.table == 'region_boxes']
    first, second = write.rows
    assert (first['sharpness'], first['exposure_dark'], first['exposure_bright']) == (2.0, 0.3, 0.1)
    assert (second['sharpness'], second['exposure_dark'], second['exposure_bright']) == (
        None,
        None,
        None,
    )
