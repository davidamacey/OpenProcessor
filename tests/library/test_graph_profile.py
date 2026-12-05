"""The ``graph`` section of the memories profile: the numbers the graph build reads, all of them fields so a
tuning run can sweep them (``docs/design/photo_library/knowledge_graph_plan.md`` sections 7 and 8.4)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.schemas.curation.memories_profile import GraphProfile, MemoriesProfileBody


DEFAULTS = {
    'half_life_days': 730,
    'together_bonus': 0.5,
    'frequent_min_days': 3,
    'frequent_min_span_days': 14,
    'home_min_days': 4,
    'home_min_span_days': 30,
    'group_min_person_days': 3,
    'group_min_days': 3,
    'group_min_span_days': 60,
    'group_max_size': 8,
    'person_min_days': 3,
    'interpolate_hours': 36,
    'interpolate_km': 100,
}


def test_the_defaults_are_the_plans() -> None:
    assert GraphProfile().model_dump() == DEFAULTS


def test_the_profile_carries_the_section_and_a_stored_document_without_it_gets_the_defaults() -> (
    None
):
    assert MemoriesProfileBody().graph == GraphProfile()
    assert MemoriesProfileBody.model_validate({}).graph.group_max_size == 8
    assert (
        MemoriesProfileBody.model_validate({'graph': {'group_max_size': 5}}).graph.group_max_size
        == 5
    )


def test_every_field_has_a_description() -> None:
    for name, field in GraphProfile.model_fields.items():
        assert field.description, name


@pytest.mark.parametrize(
    ('field', 'bad'),
    [
        ('half_life_days', 0),
        ('together_bonus', -0.1),
        ('frequent_min_days', 0),
        ('frequent_min_span_days', -1),
        ('home_min_days', 0),
        ('home_min_span_days', -1),
        ('group_min_person_days', 0),
        ('group_min_days', 0),
        ('group_min_span_days', -1),
        ('group_max_size', 1),
        ('person_min_days', 0),
        ('interpolate_hours', 0),
        ('interpolate_km', 0),
    ],
)
def test_a_number_outside_its_bound_is_refused(field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        GraphProfile.model_validate({field: bad})


def test_a_misspelt_key_is_refused_not_ignored() -> None:
    with pytest.raises(ValidationError):
        GraphProfile.model_validate({'half_life': 100})


def test_the_standout_bar_carries_the_graph_terms_and_the_lower_people_weight() -> None:
    bar = MemoriesProfileBody().standout
    assert (bar.weight_first, bar.weight_reunion, bar.weight_group, bar.weight_occasion) == (
        0.5,
        0.5,
        0.3,
        0.3,
    )
    assert bar.reunion_gap_days == 365
    assert bar.weight_people == 0.3


def test_the_minimums_carry_the_group_and_last_seen_numbers() -> None:
    m = MemoriesProfileBody().minimums
    assert (m.group, m.group_days, m.group_span_days, m.last_seen) == (12, 5, 180, 8)


@pytest.mark.parametrize(
    ('section', 'field', 'bad'),
    [
        ('standout', 'reunion_gap_days', 29),
        ('standout', 'weight_first', -0.1),
        ('minimums', 'group', 0),
        ('minimums', 'group_days', 0),
        ('minimums', 'group_span_days', -1),
        ('minimums', 'last_seen', 0),
    ],
)
def test_the_new_numbers_are_bounded(section: str, field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        MemoriesProfileBody.model_validate({section: {field: bad}})
