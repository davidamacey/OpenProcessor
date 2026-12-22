"""Plans of the places reads of the graph (G5 to G7; pending the wave run: needs PostgreSQL 18 and the
100,000-photo library of ``_library_seed`` with one photo in a hundred located, beside a larger neighbour).

Explained as the application role under row-level security (``_app_plan``) with the planner at its defaults:
G5 reads the partial index of the located photos, never the whole of ``photo_state``; G6 is two bounded probes of
that index per event; G7 reads ``membership_state`` and ``photo_places`` by key for a chunk of events. None may carry
a JIT section.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import _graph_plan as seed
import psycopg
import pytest
from _site_plan import Statement, check, compiled, plan_nodes
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import graph_reads
from src.domain.graph_places import NIGHT_FROM_HOUR, NIGHT_TO_HOUR


pytestmark = pytest.mark.db

LOCATED_ONE_IN = 100
PER_EVENT = 10
CHUNK = 200
WINDOW = dt.timedelta(hours=36)


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project, events = seed.places_library(conn, LOCATED_ONE_IN, PER_EVENT)
    row = conn.execute(
        'SELECT count(*) FROM photo_state WHERE project_id = %s AND lat IS NOT NULL', (project,)
    ).fetchone()
    assert row is not None
    return {'project': str(project), 'events': events, 'located': int(row[0])}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def library(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), handle['events'], handle['located']


def _sent(statement: Any, **params: Any) -> Statement:
    return Statement(*compiled(statement, params))


def _scans(nodes: list[dict[str, Any]], relation: str) -> list[dict[str, Any]]:
    return [n for n in nodes if n.get('Relation Name') == relation]


def test_g5_the_cells_read_the_partial_index_of_located_photos_not_the_table(library) -> None:
    conn, project, _events, located = library
    statement = _sent(
        graph_reads.CELLS_SQL, p=project, night_from=NIGHT_FROM_HOUR, night_to=NIGHT_TO_HOUR
    )
    nodes = plan_nodes(conn, statement, project)
    scans = _scans(nodes, 'photo_state')
    assert scans, nodes
    for node in scans:
        assert node['Node Type'] in {'Index Scan', 'Index Only Scan', 'Bitmap Heap Scan'}, nodes
    check(
        conn,
        [statement],
        project,
        never_scanned=('photo_state',),
        indexes=('ix_photo_state_located_taken',),
        bounded={'photo_state': 2 * located},
    )


def _bare(conn: Any, project: Any, n: int) -> list[tuple[int, dt.datetime, dt.datetime]]:
    """``n`` events of the project holding no located photo, with their span."""
    rows = conn.execute(
        'SELECT d.entity_key, d.start_local, d.end_local FROM event_details d WHERE d.project_id = %s '
        'AND d.centre_lat IS NULL ORDER BY d.entity_key LIMIT %s',
        (project, n),
    ).fetchall()
    assert len(rows) == n
    return [(int(k), s, e) for k, s, e in rows]


def test_g6_the_neighbours_are_two_bounded_probes_of_the_located_index_per_event(library) -> None:
    conn, project, _events, _located = library
    bare = _bare(conn, project, CHUNK)
    statement = _sent(
        graph_reads.NEIGHBOURS_SQL,
        p=project,
        keys=[b[0] for b in bare],
        starts=[b[1] for b in bare],
        ends=[b[2] for b in bare],
        lows=[b[1] - WINDOW for b in bare],
        highs=[b[2] + WINDOW for b in bare],
    )
    nodes = plan_nodes(conn, statement, project)
    scans = _scans(nodes, 'photo_state')
    assert len(scans) == 2, nodes
    for node in scans:
        assert node['Index Name'] == 'ix_photo_state_located_taken', nodes
    # two probes per event; a probe reads the next located entry, a few more where a photo is hidden or trashed
    check(conn, [statement], project, bounded={'photo_state': 4 * CHUNK})


def test_g7_the_event_places_read_membership_and_places_by_key_for_a_chunk(library) -> None:
    conn, project, events, _located = library
    statement = _sent(graph_reads.EVENT_PLACES_SQL, p=project, after=events[0] - 1, n=CHUNK)
    relations = ('membership_state', 'photo_places', 'photo_state')
    photos = CHUNK * PER_EVENT
    check(
        conn,
        [statement],
        project,
        never_scanned=relations,
        bounded=dict.fromkeys(relations, 20 * photos),
    )


def test_g7_a_chunk_after_the_last_event_reads_nothing_of_the_photos(library) -> None:
    conn, project, events, _located = library
    statement = _sent(graph_reads.EVENT_PLACES_SQL, p=project, after=events[-1], n=CHUNK)
    check(conn, [statement], project, bounded={'membership_state': 0})


def test_g7_counts_the_shown_located_photos_of_each_event_per_place(library) -> None:
    """The answer beside a plain count of the same rows: an event with ten located photos (some at no gazetteer
    place), events with one, and events with none (one row, a zero count)."""
    conn, project, events, _located = library
    chunk = events[:CHUNK]
    sent = _sent(graph_reads.EVENT_PLACES_SQL, p=project, after=chunk[0] - 1, n=CHUNK)
    with conn.transaction(force_rollback=True):
        conn.execute(
            'UPDATE photo_state SET lat = 1, lon = 1, hidden = false, archived = false, trashed_at = NULL '
            "WHERE photo_key IN (SELECT subject_key FROM membership_state WHERE entity_key = %s AND subject_kind = 'photo')",
            (chunk[0],),
        )
        rows = conn.execute(sent.text, sent.params).fetchall()
        shown = conn.execute(
            'SELECT m.entity_key, p.geonames_id, p.admin1, p.country_code, count(*) '
            'FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
            'LEFT JOIN photo_places p ON p.photo_key = s.photo_key '
            "WHERE m.entity_key = ANY(%s) AND m.subject_kind = 'photo' AND s.lat IS NOT NULL "
            'AND s.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived GROUP BY 1, 2, 3, 4',
            (chunk,),
        ).fetchall()
    located = {r[0] for r in shown}
    assert sum(r[4] for r in shown if r[0] == chunk[0]) == PER_EVENT
    assert any(r[4] > 1 for r in shown)
    assert 1 < len(located) < CHUNK
    expected = {*shown, *((k, None, None, None, 0) for k in chunk if k not in located)}
    answered = [(r[0], *r[5:]) for r in rows]
    assert len(answered) == len(expected)
    assert set(answered) == expected
