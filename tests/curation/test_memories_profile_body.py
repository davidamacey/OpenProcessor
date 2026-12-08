"""The body of the config kind ``memories_profile``: the period numbers of the card and strict keys."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.schemas.curation.research_config import RESEARCH_BODY_MODELS


def test_the_kind_is_registered_with_its_body_model() -> None:
    assert RESEARCH_BODY_MODELS['memories_profile'] is MemoriesProfileBody


def test_the_empty_body_holds_the_numbers_of_the_plan() -> None:
    body = MemoriesProfileBody.model_validate({})
    assert (body.period_min_photos_month, body.period_min_photos_year) == (80, 300)
    assert body.period_max_suggested == 12
    assert body.selection.diversity == 0.3
    assert body.surfacing.max_new_per_day == 3
    assert body.minimums.on_this_day == 8


@pytest.mark.parametrize(
    'body',
    [
        {'period_min_photos': 80},
        {'period_min_photos_month': 0},
        {'weights': {'smile': 1}},
        {'selection': {'diversity': 2}},
        {'surfacing': {'max_overlap': -0.1}},
    ],
)
def test_a_wrong_body_is_refused(body: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MemoriesProfileBody.model_validate(body)


def test_the_new_blocks_have_the_interface_defaults() -> None:
    body = MemoriesProfileBody.model_validate({})
    assert (body.lifecycle.quiet_days, body.lifecycle.stale_days) == (7, 14)
    assert body.lifecycle.anniversary_years == [1, 2, 5, 10]
    assert (body.rediscover.min_age_years, body.rediscover.unseen_days) == (2, 365)
    assert (body.rediscover.min_photos, body.rediscover.per_year) == (12, 60)
    assert (body.surfacing.year_in_review_from, body.surfacing.year_in_review_to) == (
        '12-20',
        '01-06',
    )


def test_a_profile_saved_by_chapter_5_still_loads() -> None:
    saved = {
        'period_min_photos_month': 90,
        'minimums': {'trip': 20},
        'surfacing': {'max_new_per_day': 2, 'max_overlap': 0.4, 'shown_days': 30},
    }
    body = MemoriesProfileBody.model_validate(saved)
    assert body.surfacing.max_new_per_day == 2
    assert body.lifecycle.quiet_days == 7
    assert body.surfacing.year_in_review_from == '12-20'


@pytest.mark.parametrize(
    'body',
    [
        {'lifecycle': {'anniversary_years': []}},
        {'lifecycle': {'anniversary_years': [1, 1]}},
        {'lifecycle': {'anniversary_years': [0]}},
        {'lifecycle': {'anniversary_years': [51]}},
        {'lifecycle': {'anniversary_years': list(range(1, 10))}},
        {'lifecycle': {'quiet_days': 0}},
        {'lifecycle': {'stale_days': 0}},
        {'rediscover': {'min_age_years': 0}},
        {'rediscover': {'min_photos': 0}},
        {'rediscover': {'per_year': 0}},
        {'rediscover': {'speed': 1}},
        {'surfacing': {'year_in_review_from': '12-32'}},
        {'surfacing': {'year_in_review_from': '13-01'}},
        {'surfacing': {'year_in_review_to': '1-6'}},
        {'surfacing': {'year_in_review_to': '02-30'}},
    ],
)
def test_a_wrong_new_block_is_refused(body: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MemoriesProfileBody.model_validate(body)
