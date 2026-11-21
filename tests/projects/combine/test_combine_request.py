"""The combine request: a duplicate photo is always merged, so there is no `dedup` choice."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.services.projects.combine.models import CombineRequest


def _body(**extra: object) -> dict[str, object]:
    return {
        'target': {'slug': 'merged', 'display_name': 'Merged'},
        'sources': [{'project': 'a'}, {'project': 'b'}],
        **extra,
    }


def test_a_request_that_sends_dedup_is_refused() -> None:
    for mode in ('content_hash', 'none'):
        with pytest.raises(ValidationError, match='dedup'):
            CombineRequest.model_validate(_body(dedup=mode))


def test_the_box_overlap_option_stays() -> None:
    assert CombineRequest.model_validate(_body(dedup_iou=0.5)).dedup_iou == 0.5
