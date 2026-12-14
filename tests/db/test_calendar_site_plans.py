"""Plans of the statements of ``calendar_matches`` and ``calendar_birthdays`` (pending the wave run: PostgreSQL 18).

On the matching world of ``test_calendar_matching_plans`` (30,000 events, 30,000 entries and 20,000 matches of a
project beside a neighbour of the same size). Each case runs one function against a recording session, so the
statement planned is the one it sends, and explains it as the application role under row-level security.
"""

from __future__ import annotations

import uuid

import pytest
import test_calendar_matching_plans as match_world
from _site_plan import assert_plan, plan_of_call

from src.db.repos import calendar_birthdays as birthdays, calendar_matches as matches


pytestmark = pytest.mark.db

match_planner = match_world.planner
ID = uuid.uuid4()
BY_ID = 'uq_calendar_events_event_id'


# (case, call(session, params of the matching world), indexes (a|b: either) the plan reads, tables never read in full)
MATCH_CASES = (
    ('entries of', lambda s, p: matches.entries_of(s, p['p'], p['keys']), ('pk_calendar_events|calendar_events_pkey',), ('calendar_events',)),
    ('keys of', lambda s, p: matches.keys_of(s, p['p'], p['source'], ['e-1', 'e-2']), ('uq_calendar_events_source_external',), ('calendar_events',)),
    ('event spans', lambda s, p: matches.event_spans(s, p['p'], p['events']), ('pk_event_details|event_details_pkey',), ('event_details',)),
    ('drop stale by entries', lambda s, p: matches.drop_stale(s, p['p'], entry_keys=p['keys'], kept=[(1, 2)]), ('uq_calendar_matches_pair',), ('calendar_matches',)),
    ('drop stale by events', lambda s, p: matches.drop_stale(s, p['p'], event_keys=p['events'], kept=[]), ('ix_calendar_matches_event_entity_key',), ('calendar_matches',)),
    ('matches page', lambda s, p: matches.matches_page(s, p['p'], 'suggested', p['after'], 21), ('uq_calendar_matches_match_id',), ('calendar_matches',)),
    ('matches total', lambda s, p: matches.matches_total(s, p['p'], 'suggested', 1_000), ('uq_calendar_matches_match_id|ix_calendar_matches_state',), ('calendar_matches',)),
    ('match by id', lambda s, p: matches.match_by_id(s, p['p'], ID), ('uq_calendar_matches_match_id',), ('calendar_matches',)),
    ('set state', lambda s, p: matches.set_state(s, p['p'], ID, 'accepted'), ('uq_calendar_matches_match_id',), ('calendar_matches',)),
    ('event rows', lambda s, p: matches.event_rows(s, p['p'], p['events']), ('pk_event_details|event_details_pkey',), ('event_details',)),
    ('entry of a birthday', lambda s, p: birthdays.target_of(s, p['p'], ID), (BY_ID,), ('calendar_events',)),
    (
        'person of a series',
        lambda s, p: birthdays.set_person(
            s, p['p'], birthdays.LinkTarget(p['keys'][0], p['source'], 'series-1', 'birthday'), 7
        ),
        ('pk_calendar_events|calendar_events_pkey|uq_calendar_events_source_external|ix_calendar_events_source',),
        ('calendar_events',),
    ),
)  # fmt: skip


@pytest.mark.parametrize(
    ('call', 'uses', 'never'), [c[1:] for c in MATCH_CASES], ids=[c[0] for c in MATCH_CASES]
)
def test_a_calendar_matching_statement_reads_its_index(match_planner, call, uses, never) -> None:
    conn, params = match_planner
    plan = plan_of_call(conn, lambda s: call(s, params), project=params['p'])
    assert_plan(plan, uses, never_scanned=never)


def test_the_lock_of_an_event_is_a_row_lock_by_key(match_planner) -> None:
    conn, params = match_planner
    plan = plan_of_call(
        conn, lambda s: matches.lock_event(s, params['events'][0]), project=params['p'], row=(1,)
    )
    assert_plan(plan, ('pk_entities|entities_pkey',), never_scanned=('entities',))
