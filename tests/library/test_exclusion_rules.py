"""The exclusion rules: each rule kind is one predicate built from the families' own conditions, a
person's decision overrides it both ways, and the fail-closed test (offline parts)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import collections, location, objects, place, text, time
from src.db.queries.library_filter.exclusions import ExclusionSql, annual_days, predicate
from src.db.queries.library_filter.objects import LibraryScope, hiding
from src.domain.library_visibility import ActiveRule, view_clauses


PROJECT = uuid.uuid4()
ALBUM = str(uuid.uuid4())
SCOPE = LibraryScope(
    project_id=PROJECT,
    class_families={'car': (3, 4)},
    class_family_names={'car': ('car', 'sedan')},
    location_policy='store',
)


def _rule(kind: str, subject: dict[str, Any], **extra: Any) -> ActiveRule:
    return ActiveRule(rule_key=7, subject_kind=kind, level='hide', subject=subject, **extra)


def _same(kind: str, subject: dict[str, Any], family: Any, **extra: Any) -> None:
    """The rule's predicate is the family's own SQL, with the same bound values."""
    mine, theirs = Binder(), Binder()
    assert predicate(_rule(kind, subject, **extra), SCOPE, mine) == family(theirs)
    assert mine.params == theirs.params


def test_the_kinds_call_the_family_conditions() -> None:
    _same(
        'class',
        {'class_name': 'car'},
        lambda b: objects.condition('class_name', 'contains_any', ['car'], SCOPE, b),
    )
    _same(
        'text',
        {'text': 'invoice'},
        lambda b: text.condition('text', 'matches', 'invoice', SCOPE, b),
    )
    _same(
        'date_range',
        {'from': '2019-06-01', 'to': '2019-06-30'},
        lambda b: time.condition('taken_at', 'between', ['2019-06-01', '2019-06-30'], SCOPE, b),
    )
    _same(
        'place',
        {'country_code': 'PT'},
        lambda b: place.condition('place', 'contains_any', ['country:PT'], hiding(SCOPE), b),
    )
    _same(
        'place',
        {'country_code': 'PT', 'admin1': '14'},
        lambda b: place.condition('place', 'contains_any', ['admin1:PT.14'], hiding(SCOPE), b),
    )
    _same(
        'place',
        {'locality': '2267057'},
        lambda b: place.condition('place', 'contains_any', ['locality:2267057'], hiding(SCOPE), b),
    )
    _same(
        'place',
        {'bbox': [-10.0, 38.0, -9.0, 39.0]},
        lambda b: f'({location.in_bbox((-10.0, 38.0, -9.0, 39.0), hiding(SCOPE), b)})',
    )
    _same(
        'album',
        {'entity_key': 12},
        lambda b: collections.in_album(ALBUM, SCOPE, b),
        album_id=ALBUM,
    )


def test_a_rule_of_a_gone_album_or_person_matches_by_its_decisions_only() -> None:
    assert predicate(_rule('album', {'entity_key': 12}), SCOPE, Binder()) == 'FALSE'
    gone = predicate(_rule('person', {'entity_key': 5}), SCOPE, Binder())
    assert 'exclusion_candidates' in gone
    assert 'face_state' not in gone


def test_a_person_rule_covers_its_faces_in_the_question_band_and_its_candidates() -> None:
    b = Binder()
    found = predicate(_rule('person', {'entity_key': 5}, person_key=9), SCOPE, b)
    assert "person_state IN ('assigned', 'confirmed', 'suggested')" in found
    assert 'exclusion_candidates' in found
    assert sorted(b.params.values()) == [7, 9]


def test_an_unsaved_rule_has_no_decision_and_no_candidate() -> None:
    b = Binder()
    unsaved = ActiveRule(
        rule_key=None, subject_kind='person', level='hide', subject={}, person_key=9
    )
    found = ExclusionSql(SCOPE, b).excluded([unsaved])
    assert 'photo_exclusions' not in found
    assert 'exclusion_candidates' not in found


def test_a_decision_overrides_the_predicate_both_ways() -> None:
    found = ExclusionSql(SCOPE, Binder()).excluded([_rule('class', {'class_name': 'car'})])
    assert found.startswith('(EXISTS (SELECT 1 FROM (SELECT ')
    assert "bool_or(xpe.decision = 'forced')" in found
    assert "FILTER (WHERE xpe.decision = 'released')" in found
    assert 'WHERE xdec.forced OR' in found
    assert '= ANY(xdec.released))' in found


def test_the_decisions_of_a_rule_set_are_one_probe_whatever_its_size() -> None:
    rules = [
        ActiveRule(
            k, 'date_range', 'hide', {'from': f'{2025 - k}-06-01', 'to': f'{2025 - k}-06-02'}
        )
        for k in range(1, 21)
    ]
    (clause,) = view_clauses(rules, ExclusionSql(SCOPE, Binder()))
    assert clause.count('photo_exclusions') == 1


def test_the_unprocessed_test_reads_the_two_ledger_rows() -> None:
    found = ExclusionSql(SCOPE, Binder()).unprocessed()
    assert "xl.kind = 'face_detector' AND xl.state = 'done'" in found
    assert "xl.kind = 'face_grouping' AND xl.state = 'done'" in found


@pytest.mark.parametrize(
    ('kind', 'subject'), [('class', {'class_name': 'car'}), ('text', {'text': 'invoice'})]
)
def test_a_class_or_text_rule_never_asks_for_the_ledger_test(
    kind: str, subject: dict[str, Any]
) -> None:
    """Audit L7, ruled: a photo's objects, whole-photo text and search copy are written in the ingest
    transaction that stores the photo, so only the face rules have a photo "not yet processed"."""
    from src.domain.library_visibility import created_clauses

    rule = ActiveRule(rule_key=7, subject_kind=kind, level='hide', subject=subject)
    for clauses in (view_clauses, created_clauses):
        (clause,) = clauses([rule], ExclusionSql(SCOPE, Binder()))
        assert 'analysis_ledger' not in clause
    person = ActiveRule(rule_key=8, subject_kind='person', level='hide', person_key=5)
    (clause,) = view_clauses([rule, person], ExclusionSql(SCOPE, Binder()))
    assert 'analysis_ledger' in clause


def test_a_yearly_date_covers_its_span_in_leap_and_common_years() -> None:
    assert annual_days(12, 24, 0) == [1224]
    assert annual_days(12, 30, 3) == sorted([1230, 1231, 101, 102])
    assert annual_days(2, 28, 1) == [228, 229, 301]
    assert annual_days(2, 29, 0) == [229]
    with pytest.raises(ValueError, match='not a date of any year'):
        annual_days(4, 31, 0)


def test_a_holiday_and_a_region_without_its_country_are_refused() -> None:
    with pytest.raises(ValueError, match='holiday'):
        predicate(_rule('annual_date', {'holiday': 'christmas'}), SCOPE, Binder())
    with pytest.raises(ValueError, match='needs its country_code'):
        predicate(_rule('place', {'admin1': '14'}), SCOPE, Binder())
