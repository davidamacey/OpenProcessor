"""The pure parts of the memories build: what a title is made from, the chapter titles, the periods a
build makes, the facts a score reads and the rows a memory is stored as. The statements are in
``tests/db/test_memory_plans.py``; the build against a database is in ``test_memories_resume.py`` and
``test_memory_edits_survive.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import datetime as dt
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_reads as reads, library_memory_writes as writes
from src.domain.memory_selection import Pick, Reason, Selection, Shot
from src.domain.memory_titles import fill_title, load_templates
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.event_graph_facts import GraphFacts
from src.services.library.memories import builder, detail, shots, store, title_sources
from src.services.library.memories.candidate_types import on_this_day_window, span_facts
from src.services.library.memories.candidates import Candidate


if TYPE_CHECKING:
    import pytest


NOW = dt.datetime(2026, 11, 24, 3, 0, tzinfo=dt.UTC)
TEMPLATES = load_templates('en')


def shot(
    key: int, day: int, *, month: int = 6, people: frozenset[int] = frozenset(), weight: float = 1.0
) -> Shot:
    taken = dt.datetime(2019, month, day, 12, tzinfo=dt.UTC)
    return Shot(key, taken, 0.8, weight, people=people)


def pick(s: Shot, chapter: int, position: int = 0, role: str = 'member') -> Pick:
    return Pick(s, chapter, position, role, (Reason('Cover', 'a clear photo'),))


def candidate(kind: str = 'trip', **facts: Any) -> Candidate:
    base = {'day': 10, 'month': 6, 'year': 2019, 'days': 5} | facts
    return Candidate(
        kind,
        f'{kind}:7',
        dt.date(2019, 6, 10),
        dt.date(2019, 6, 14),
        40,
        base,
        entity_key=7,
    )


def over_years(*years: int) -> Selection:
    """A selection with one pick in each of ``years``."""
    picks = tuple(
        pick(replace(shot(k, 1), taken=dt.datetime(y, 6, 1, 12, tzinfo=dt.UTC)), 0, k)
        for k, y in enumerate(years, start=1)
    )
    return Selection(picks, 1)


def pool_of(*named: tuple[int, str, int]) -> shots.Pool:
    people = {
        key: reads.PersonInPhoto(0, key, name, count, 0.1, 0.0, 0.0, 0.1, 0.1)
        for key, name, count in named
    }
    return shots.Pool((), people)


def test_one_chapter_takes_the_memory_title_and_many_are_named_by_their_month() -> None:
    one = Selection((pick(shot(1, 1), 0), pick(shot(2, 2), 0, 1)), 1)
    assert builder.chapter_titles(one, 'Summer', TEMPLATES) == ('Summer',)
    two = Selection((pick(shot(1, 1), 0), pick(shot(2, 1, month=7), 1)), 2)
    assert builder.chapter_titles(two, 'Summer', TEMPLATES) == ('June 2019', 'July 2019')


def test_two_chapters_of_one_month_are_told_apart_by_their_date() -> None:
    both = Selection((pick(shot(1, 1), 0), pick(shot(2, 20), 1)), 2)
    assert builder.chapter_titles(both, 'Summer', TEMPLATES) == ('June 1, 2019', 'June 20, 2019')


def test_a_period_memory_is_titled_by_its_unit_and_a_person_memory_by_the_person() -> None:
    chosen = Selection((pick(shot(1, 1), 0),), 1)
    pool = pool_of()
    month = candidate('period', unit='month')
    assert builder.title_facts(month, pool, chosen, None, TEMPLATES, 'en').variant == 'month'
    who = candidate('person', person='Ana')
    spread = over_years(2018, 2020, 2023)
    assert builder.title_facts(who, pool, spread, None, TEMPLATES, 'en').variant == 'person'


def test_a_birthday_with_an_age_and_a_rediscover_across_years_have_their_own_variants() -> None:
    chosen = Selection((pick(shot(1, 1), 0),), 1)
    pool = pool_of()
    aged = candidate('birthday', person='Ana', age=8)
    assert builder.title_facts(aged, pool, chosen, None, TEMPLATES, 'en').variant == 'age'
    unaged = candidate('birthday', person='Ana')
    assert builder.title_facts(unaged, pool, chosen, None, TEMPLATES, 'en').variant == 'plain'
    spread = candidate('rediscover', first_year=2018, last_year=2020)
    assert builder.title_facts(spread, pool, chosen, None, TEMPLATES, 'en').variant == 'year'
    one_year = candidate('rediscover', first_year=2018)
    assert builder.title_facts(one_year, pool, chosen, None, TEMPLATES, 'en').variant == 'plain'


def test_two_named_people_in_a_third_of_the_photos_each_make_a_group_title() -> None:
    chosen = Selection(tuple(pick(shot(k, 1, people=frozenset({1, 2})), 0, k) for k in range(3)), 1)
    pool = shots.Pool(
        tuple(p.shot for p in chosen.picks), pool_of((1, 'Ana', 300), (2, 'Ben', 250)).people
    )
    t = builder.title_facts(candidate('event'), pool, chosen, 'hiking', TEMPLATES, 'en')
    assert t.variant == 'group'
    assert t.facts['people'] == ['Ana', 'Ben']
    assert t.event_kind == 'hiking'


def test_the_table_answers_when_no_other_source_does(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = title_sources.TitleFacts({'month': 6, 'year': 2019}, 'plain', None, TEMPLATES, 'en')
    title, source = asyncio.run(title_sources.title_of(candidate('trip'), facts))
    assert (title, source) == ('Trip, June 2019', 'template')

    async def calendar(_c: Candidate, _t: title_sources.TitleFacts) -> tuple[str, str]:
        return 'Anna’s birthday', 'calendar'

    monkeypatch.setattr(title_sources, 'TITLE_SOURCES', (calendar, title_sources.from_table))
    assert asyncio.run(title_sources.title_of(candidate('trip'), facts)) == (
        'Anna’s birthday',
        'calendar',
    )


def test_a_period_is_made_once_whatever_its_state_and_up_to_the_cap() -> None:
    def month(day: int) -> Candidate:
        start = dt.date(2019, day, 1)
        end = dt.date(2019, day, 28)
        return Candidate('period', f'period:month:{start}', start, end, 90, {'unit': 'month'})

    def stored(c: Candidate, state: str) -> writes.StoredMemory:
        return writes.StoredMemory(
            1, 'period', c.subject, c.period_start, c.period_end, state, None
        )

    fresh = [month(m) for m in (5, 4, 3, 2)]
    known = {c.subject: stored(c, 'suggested') for c in (month(9), month(8))}
    made = builder._periods_to_make(fresh, known, 3)
    assert [c.period_start.month for c in made] == [5]  # three may wait, two already do
    dismissed = {month(5).subject: stored(month(5), 'dismissed')}
    assert [c.period_start.month for c in builder._periods_to_make(fresh, dismissed, 3)] == [
        4,
        3,
        2,
    ]


def test_a_pool_covered_by_a_show_less_rule_lowers_the_score() -> None:
    c = candidate('trip')
    history = writes.KindHistory(0, None)
    pool = shots.Pool((shot(1, 1), shot(2, 2, weight=0.2)), {})
    plain = builder._scoring_facts(c, history, NOW, shots.Pool((shot(1, 1), shot(2, 2)), {}))
    less = builder._scoring_facts(c, history, NOW, pool)
    assert (plain.show_less_penalty, less.show_less_penalty) == (0.0, 0.5)


def test_a_memory_is_stored_with_its_subject_as_the_key_a_rebuild_finds_it_by() -> None:
    chosen = Selection((pick(shot(1, 1), 0, 0, 'cover'),), 1)
    plan = store.MemoryPlan(
        candidate('trip'), 'Trip', 'template', '5 days', 'upbeat', 1.5, chosen, ('Trip',),
        (('Photos', '40'),),
    )  # fmt: skip
    row = store._details(plan, 9, 3, 'memories/1', 7)
    assert row['event_entity_key'] == 7
    assert row['reasons'] == {'subject': 'trip:7', 'items': [{'label': 'Photos', 'value': '40'}]}
    assert (row['entity_key'], row['analyser_id'], row['title_source']) == (9, 3, 'template')
    member = store._member_row(9, chosen.picks[0])
    assert (member['role'], member['photo_key'], member['chapter_idx']) == ('cover', 1, 0)


def test_a_memory_stores_the_terms_of_its_score_with_the_profiles_anniversary_years() -> None:
    profile = MemoriesProfileBody()
    facts = builder._scoring_facts(
        candidate('trip'), writes.KindHistory(0, None), NOW, shots.Pool((shot(1, 1),), {})
    )
    terms = builder._terms(replace(facts, years_ago=2), profile)
    assert terms['anniversary'] == 1.0  # 2 years is in the profile's lifecycle.anniversary_years
    chosen = Selection((pick(shot(1, 1), 0, 0, 'cover'),), 1)
    plan = store.MemoryPlan(
        candidate('trip'), 'Trip', 'template', None, 'upbeat', 1.5, chosen, ('Trip',), (),
        score_terms=terms,
    )  # fmt: skip
    assert store._details(plan, 9, 3, 'memories/1', None)['score_terms'] == terms
    words = replace(plan, score_terms=None)  # a memory of words has no score of the build
    assert 'score_terms' not in store._details(words, 9, 3, 'memories/1', None)


def test_an_on_this_day_memory_dates_the_newest_year_that_has_photos() -> None:
    today = dt.date(2026, 11, 27)
    start, end, ago = on_this_day_window(today, [2020, 2022], 3)
    assert (start, end, ago) == (dt.date(2022, 11, 24), dt.date(2022, 11, 30), 4)
    start, end, ago = on_this_day_window(dt.date(2028, 2, 29), [2023], 3)
    assert (start, end, ago) == (dt.date(2023, 2, 25), dt.date(2023, 3, 3), 5)


def test_a_rebuild_rewrites_a_base_title_a_hosted_model_did_not_write() -> None:
    chosen = Selection((pick(shot(1, 1), 0, 0, 'cover'),), 1)

    def plan(source: str) -> store.MemoryPlan:
        return store.MemoryPlan(
            candidate('on_this_day'), '6 years ago this week', source, None, 'calm', 1.0, chosen, (), ()
        )  # fmt: skip

    assert store.refreshed_title(plan('template')) == '6 years ago this week'
    assert store.refreshed_title(plan('vlm')) is None


def test_a_memory_serves_one_count_of_its_photos_beside_the_reasons_it_was_made() -> None:
    stored = {'items': [{'label': 'Why', 'value': 'Photos of this week'}]}
    served = detail.memory_reasons(stored, 23)
    assert [(r.label, r.value) for r in served] == [
        ('Why', 'Photos of this week'),
        ('Photos in this memory', '23'),
    ]


def test_a_memory_is_made_with_a_sentence_of_why_and_no_count_of_its_own() -> None:
    reasons = builder.made_reasons(candidate('on_this_day'), TEMPLATES)
    assert [label for label, _ in reasons] == ['Why']
    assert reasons[0][1].startswith('Made from photos taken around this date')


def test_the_facts_of_a_span_name_the_day_it_starts_so_two_events_of_a_month_differ() -> None:
    first = span_facts(dt.date(2021, 4, 6), dt.date(2021, 4, 8))
    second = span_facts(dt.date(2021, 4, 21), dt.date(2021, 4, 21))
    assert (first['day'], first['month'], first['year'], first['days']) == (6, 4, 2021, 3)
    assert fill_title('event', None, 'plain', first, TEMPLATES, 'en') == 'April 6, 2021'
    assert fill_title('event', None, 'plain', second, TEMPLATES, 'en') == 'April 21, 2021'


def test_a_group_memory_is_titled_by_its_named_members_and_a_last_seen_one_by_the_person() -> None:
    chosen = Selection((pick(shot(1, 1, people=frozenset({1, 2})), 0),), 1)
    pool = shots.Pool(
        (shot(1, 1, people=frozenset({1, 2, 3})),),
        pool_of((1, 'Ana', 9), (2, 'Ben', 9), (3, 'Kai', 9)).people,
    )
    group = replace(candidate('group'), members=(1, 2), entity_key=None)
    spread = Selection(
        tuple(
            replace(p, shot=replace(p.shot, taken=dt.datetime(y, 6, 1, tzinfo=dt.UTC)))
            for p, y in zip(over_years(2018, 2020, 2023).picks, (2018, 2020, 2023), strict=True)
        ),
        1,
    )
    found = builder.title_facts(group, pool, spread, None, TEMPLATES, 'en')
    assert found.variant == 'group'
    assert sorted(found.facts['people']) == ['Ana', 'Ben'], 'Kai is no member of the group'
    nobody = {1: reads.PersonInPhoto(0, 1, None, 9, 0.1, 0.0, 0.0, 0.1, 0.1)}
    nameless = shots.Pool(pool.shots, nobody)
    unnamed = builder.title_facts(group, nameless, chosen, None, TEMPLATES, 'en')
    assert unnamed.variant == 'plain'
    last = replace(candidate('last_seen', person='Ana'), entity_key=None)
    assert builder.title_facts(last, pool, chosen, None, TEMPLATES, 'en').variant == 'person'


def _event_with(graph: GraphFacts) -> Candidate:
    return replace(candidate('event'), graph=graph)


def test_a_reunion_names_the_persons_who_are_together_again_and_drops_the_meanings_own_row() -> (
    None
):
    chosen = Selection((pick(shot(1, 1, people=frozenset({1})), 0),), 1)
    pool = pool_of((1, 'Ana', 9), (2, 'Ben', 9))
    reunion = _event_with(GraphFacts(reunion=1.0, reunion_persons=(1,)))
    found = builder.title_facts(reunion, pool, chosen, 'hiking', TEMPLATES, 'en')
    assert (found.variant, found.event_kind, found.facts['people']) == (
        'reunion_people',
        None,
        ['Ana'],
    )
    unnamed = _event_with(GraphFacts(reunion=1.0, reunion_persons=(7,)))
    again = builder.title_facts(unnamed, pool, chosen, 'hiking', TEMPLATES, 'en')
    assert (again.variant, again.event_kind) == ('reunion', None)


def test_a_first_visit_needs_its_place_name_and_a_basis_a_photo_or_an_estimate_gave() -> None:
    chosen = Selection((pick(shot(1, 1), 0),), 1)
    pool = pool_of()
    first = _event_with(GraphFacts(first_place=1.0, first_name='France', first_basis='located'))
    found = builder.title_facts(first, pool, chosen, None, TEMPLATES, 'en')
    assert (found.variant, found.facts['place']) == ('first_place', 'France')
    by_clock = _event_with(GraphFacts(first_place=1.0, first_name='France', first_basis='timezone'))
    assert builder.title_facts(by_clock, pool, chosen, None, TEMPLATES, 'en').variant == 'plain'
    nameless = _event_with(GraphFacts(first_place=1.0, first_name=None, first_basis='located'))
    assert builder.title_facts(nameless, pool, chosen, None, TEMPLATES, 'en').variant == 'plain'


def test_a_reunion_is_named_before_a_first_visit_and_a_trip_has_neither() -> None:
    chosen = Selection((pick(shot(1, 1), 0),), 1)
    both = _event_with(
        GraphFacts(reunion=1.0, first_place=1.0, first_name='France', first_basis='located')
    )
    assert builder.title_facts(both, pool_of(), chosen, None, TEMPLATES, 'en').variant == 'reunion'
    trip = replace(candidate('trip'), graph=GraphFacts(reunion=1.0))
    assert builder.title_facts(trip, pool_of(), chosen, None, TEMPLATES, 'en').variant == 'plain'


def test_a_memory_stores_the_graph_terms_that_fired_beside_its_reasons() -> None:
    chosen = Selection((pick(shot(1, 1), 0, 0, 'cover'),), 1)
    plan = store.MemoryPlan(
        candidate('event'), 'T', 'template', None, 'warm', 1.0, chosen, ('T',), (('Why', 'w'),),
        reason_terms={'reunion': 1.0, 'first': 0.6},
    )  # fmt: skip
    assert store._details(plan, 9, 3, 'memories/4', None)['reasons'] == {
        'subject': 'event:7',
        'items': [{'label': 'Why', 'value': 'w'}],
        'terms': {'reunion': 1.0, 'first': 0.6},
    }


def test_the_generator_version_names_the_graph_titles_and_the_about_rows() -> None:
    """memories/7 to 9 since: a memory of older rules that no candidate makes is retired, a paperwork day stands
    out no more, and a long chain of standout days is cut into several memories, so every stored memory is rebuilt
    or retired by the next build."""
    assert builder.GENERATOR_VERSION == 'memories/9'


def test_year_by_year_needs_picks_from_three_distinct_years() -> None:
    pool = pool_of()
    who = candidate('person', person='Ana')
    for years, variant in (
        ((2024,), 'year'),
        ((2023, 2024, 2024), 'span'),
        ((2020, 2022, 2024), 'person'),
    ):
        found = builder.title_facts(who, pool, over_years(*years), None, TEMPLATES, 'en')
        assert found.variant == variant, years
    one = builder.title_facts(who, pool, over_years(2024, 2024), None, TEMPLATES, 'en')
    assert fill_title('person', None, one.variant, one.facts, TEMPLATES, 'en') == 'Ana, 2024'
    two = builder.title_facts(who, pool, over_years(2023, 2024), None, TEMPLATES, 'en')
    assert fill_title('person', None, two.variant, two.facts, TEMPLATES, 'en') == (
        'Ana, 2023 to 2024'
    )


def test_a_group_of_three_months_is_not_over_the_years() -> None:
    pool = shots.Pool(
        (shot(1, 1, people=frozenset({1, 2})),), pool_of((1, 'Ana', 9), (2, 'Ben', 9)).people
    )
    group = replace(candidate('group'), members=(1, 2), entity_key=None)
    found = builder.title_facts(group, pool, over_years(2024, 2024), None, TEMPLATES, 'en')
    assert (
        fill_title('group', None, found.variant, found.facts, TEMPLATES, 'en')
        == 'Ana and Ben, 2024'
    )
    bare = builder.title_facts(group, pool_of(), over_years(2024), None, TEMPLATES, 'en')
    assert fill_title('group', None, bare.variant, bare.facts, TEMPLATES, 'en') == 'Together, 2024'


def test_only_an_event_with_nothing_but_its_photos_behind_it_is_routine() -> None:
    assert builder._routine(candidate('event'))
    assert builder._routine(replace(candidate('event'), graph=GraphFacts()))
    assert not builder._routine(replace(candidate('event'), away_from_home=True))
    assert not builder._routine(replace(candidate('event'), graph=GraphFacts(reunion=1.0)))
    assert not builder._routine(replace(candidate('event'), graph=GraphFacts(occasion=1.0)))
    assert not builder._routine(candidate('trip'))
    assert not builder._routine(candidate('person'))
