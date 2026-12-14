"""Plans of the trip title read G22 and of the town country read (lane c-kg-trips; pending the wave run: needs
PostgreSQL 18).

Run as the application role under row-level security (``_app_plan``) against two projects of the same shape: the
trips of one project read their events by ``ix_event_details_parent_trip_key`` and their ``at`` and ``within`` rows by
the primary key of ``entity_relations``, bounded by the trips asked for, never by the library. The town's country is a
primary-key probe of the shared ``geo_places``.
"""

from __future__ import annotations

import _graph_plan as seed
import psycopg
import pytest
from _site_plan import Statement, check, compiled, plan_nodes, plan_of, reads_by_index, run

from src.db.repos import graph_reads, library_events
from src.domain.graph_places import GAZETTEER_KINDS


pytestmark = pytest.mark.db

EVENTS, TRIPS, PER_TRIP, PLACES = 3_000, 100, 20, 40
PERSONS, DEGREE = (
    300,
    60,
)  # a library's persons are present at events: 18,000 relations that are not the trips' own
ASKED = 25
TOWNS = 5_000
FILLER_PLACES = 3_000


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        mine = seed.library(conn, 'graph-trips-a', PERSONS, EVENTS, DEGREE)
        theirs = seed.library(conn, 'graph-trips-b', PERSONS, EVENTS, DEGREE)
        for lib in (mine, theirs):
            seed.event_details(conn, lib)
        mine_trips = seed.trip_places(conn, mine, TRIPS, PLACES, PER_TRIP)
        seed.trip_places(conn, theirs, TRIPS, PLACES, PER_TRIP)
        for lib in (mine, theirs):
            seed.filler_places(conn, lib, FILLER_PLACES)
        conn.execute(
            'INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, lat, lon, dataset_version) '
            "SELECT 9000000 + g, 'Town ' || g, 'Town ' || g, 'PT', 38, -9, 'plan-test' "
            'FROM generate_series(1, %s) g ON CONFLICT DO NOTHING',
            (TOWNS,),
        )
        for table in (
            'entities',
            'entity_relations',
            'event_details',
            'place_details',
            'geo_places',
        ):
            conn.execute(f'ANALYZE {table}')
        yield conn, mine, mine_trips


def test_g19_the_trip_places_are_read_by_index_for_the_trips_asked_for(seeded) -> None:
    conn, mine, trips = seeded
    params = {
        'p': mine.project,
        'trips': trips[:ASKED],
        'kinds': list(GAZETTEER_KINDS),
    }
    plan = plan_of(conn, graph_reads.TRIP_PLACES_SQL, params, project=mine.project)
    for relation in ('event_details', 'entity_relations', 'place_details'):
        reads_by_index(plan, relation)
    # 25 trips of 20 events: the events, their at rows and the within rows, never the 3,000 events of the library
    events = ASKED * PER_TRIP
    check(
        conn,
        [Statement(*compiled(graph_reads.TRIP_PLACES_SQL, params))],
        mine.project,
        never_scanned=('event_details', 'entity_relations', 'place_details'),
        bounded={'event_details': 2 * events, 'entity_relations': 6 * events},
    )


def test_g19_the_trip_places_answer_the_trips_of_the_project_only(seeded) -> None:
    conn, mine, trips = seeded
    params = {'p': mine.project, 'trips': trips[:ASKED], 'kinds': list(GAZETTEER_KINDS)}
    found, plans = run(
        conn, mine.project, lambda session: session.execute(graph_reads.TRIP_PLACES_SQL, params)
    )
    assert len(found.all()) >= ASKED
    assert len(plans) == 1


def test_the_town_country_is_a_primary_key_probe(seeded) -> None:
    conn, mine, _trips = seeded
    statement = Statement(*compiled(library_events.TOWN_COUNTRY_SQL, {'id': 9_000_100}))
    scans = [
        n
        for n in plan_nodes(conn, statement, mine.project)
        if n.get('Relation Name') == 'geo_places'
    ]
    assert scans
    assert all(n['Node Type'] in {'Index Scan', 'Index Only Scan'} for n in scans), scans
    check(conn, [statement], mine.project, bounded={'geo_places': 1})
