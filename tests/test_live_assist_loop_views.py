"""The assist-loop live test counts what the loop wrote over the whole project (gate red 3).

A root cluster of the run holds members it took from other cohorts, and the loop writes those
too; a count filtered to the three candidate cohorts then reads one less than the loop record.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tests.live import test_live_assist_loop as live
from tests.live._record import cohort_crop_ids


if TYPE_CHECKING:
    import pytest


def _crop(crop_id: str, source: str | None = None) -> dict[str, Any]:
    return {'crop_id': crop_id, 'class_source': source}


def test_items_include_a_member_a_root_cluster_took_from_another_cohort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = cohort_crop_ids('cnd10000', 1)[0]
    foreign = cohort_crop_ids('noise', 1)[0]
    monkeypatch.setattr(
        live,
        'all_crops',
        lambda *_a, **_k: [
            _crop(candidate, 'assist_propagated'),
            _crop(foreign, 'assist_propagated'),
        ],
    )
    monkeypatch.setattr(live, 'placements', lambda _project: {})

    assert set(live._docs(live.COHORTS, None)) == {candidate}
    assert set(live._items(None)) == {candidate, foreign}
