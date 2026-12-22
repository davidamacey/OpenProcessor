"""The seed of the knowledge graph's plan tests: a library's persons, events and ``present_at`` relations.

Written as the superuser (past row-level security) with set statements, so a seed of tens of thousands of
relations is a few statements. Each project gets the same shape, so a plan that reads another project's rows
shows up as rows read. Later lanes add their own seed functions here (pattern: ``_memory_event_plan.py``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from _storage_seed import analyser as storage_analyser


@dataclass(frozen=True)
class Seeded:
    project: uuid.UUID
    analyser: int
    persons: list[int]
    events: list[int]


def analyser(conn: Any) -> int:
    conn.execute(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('graph', 'graph.plan', '1', %s) "
        'ON CONFLICT DO NOTHING',
        ('a' * 64,),
    )
    return int(
        conn.execute("SELECT analyser_id FROM analysers WHERE name = 'graph.plan'").fetchone()[0]
    )


def entities(conn: Any, project: uuid.UUID, kind: str, n: int, analyser_id: int) -> list[int]:
    rows = conn.execute(
        'INSERT INTO entities (project_id, kind, analyser_id, machine_name) '
        "SELECT %s, %s, %s, %s || ' ' || g FROM generate_series(1, %s) g RETURNING entity_key",
        (project, kind, analyser_id, kind, n),
    ).fetchall()
    return sorted(int(r[0]) for r in rows)


def present_at(conn: Any, seeded: Seeded, degree: int, *, relation: str = 'present_at') -> None:
    """Each person present at ``degree`` events (a window of the event list that moves with the person), the
    event as the only supporting event, the newest last."""
    conn.execute(
        'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, n_events, n_days, '
        'n_photos, first_at, last_at, support, analyser_id, built_on) '
        'SELECT %(p)s, p.k, %(r)s, e.k, 0.5, 1, 1, 3, '
        "now()::timestamp - (e.i || ' hours')::interval, now()::timestamp - (e.i || ' hours')::interval, "
        'ARRAY[e.k], %(a)s, current_date '
        'FROM unnest(%(persons)s::bigint[]) WITH ORDINALITY AS p(k, i) '
        'JOIN LATERAL (SELECT ev.k, ev.i FROM unnest(%(events)s::bigint[]) WITH ORDINALITY AS ev(k, i) '
        'WHERE ev.i > ((p.i * %(d)s) %% %(n)s) AND ev.i <= ((p.i * %(d)s) %% %(n)s) + %(d)s) e ON true',
        {
            'p': seeded.project,
            'r': relation,
            'a': seeded.analyser,
            'persons': seeded.persons,
            'events': seeded.events,
            'd': degree,
            'n': len(seeded.events) - degree,
        },
    )


def library(
    conn: Any, slug: str, persons: int = 300, events: int = 3_000, degree: int = 60
) -> Seeded:
    """A project with ``persons`` persons, ``events`` events and ``persons * degree`` ``present_at`` rows."""
    project = uuid.uuid4()
    conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
        "mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, 'test')",
        (project, slug, slug, f'projects/{slug}', f'{slug}__', slug),
    )
    a = analyser(conn)
    seeded = Seeded(
        project,
        a,
        entities(conn, project, 'person', persons, a),
        entities(conn, project, 'event', events, a),
    )
    present_at(conn, seeded, degree)
    return seeded


def event_details(conn: Any, seeded: Seeded) -> None:
    """One ``event_details`` row per event: a one-hour span, the event ``i`` hours before now (the holidays chunk
    reads the spans; the seed of the presence plan reads the events by key)."""
    conn.execute(
        'INSERT INTO event_details (entity_key, project_id, start_local, end_local, photo_count, '
        'away_from_home, segmenter_version, analyser_id) '
        "SELECT k, %(p)s, now()::timestamp - (i || ' hours')::interval, "
        "now()::timestamp - (i || ' hours')::interval + interval '1 hour', 5, false, '3', %(a)s "
        'FROM unnest(%(events)s::bigint[]) WITH ORDINALITY AS e(k, i)',
        {'p': seeded.project, 'a': seeded.analyser, 'events': seeded.events},
    )


def holiday_entities(conn: Any, seeded: Seeded, n: int) -> None:
    """``n`` holiday entities with their ``holiday_details`` rows, keys ``holiday:PT:holiday <i>``."""
    conn.execute(
        'WITH h AS (INSERT INTO entities (project_id, kind, analyser_id, machine_name) '
        "SELECT %(p)s, 'holiday', %(a)s, 'Holiday ' || g FROM generate_series(1, %(n)s) g "
        'RETURNING entity_key, machine_name) '
        'INSERT INTO holiday_details (entity_key, project_id, analyser_id, holiday_key, country_code, '
        "subdivision) SELECT entity_key, %(p)s, %(a)s, 'holiday:PT:' || lower(machine_name), 'PT', NULL FROM h",
        {'p': seeded.project, 'a': seeded.analyser, 'n': n},
    )


def group_entities(
    conn: Any, seeded: Seeded, n_groups: int, size: int, gatherings: int
) -> list[int]:
    """``n_groups`` social groups of ``size`` members each (consecutive persons of the project, wrapping), with their
    ``group_details``, their ``member`` rows and ``gatherings`` ``gathered_at`` rows each (consecutive events,
    wrapping). Returns the group entity keys."""
    keys = entities(conn, seeded.project, 'social_group', n_groups, seeded.analyser)
    conn.execute(
        'INSERT INTO group_details (entity_key, project_id, analyser_id, member_count, n_gatherings, n_days, '
        'first_at, last_at, level) '
        'SELECT k, %(p)s, %(a)s, %(size)s, %(gat)s, %(gat)s, current_date - 400, current_date, 0 '
        'FROM unnest(%(groups)s::bigint[]) AS k',
        {
            'p': seeded.project,
            'a': seeded.analyser,
            'size': size,
            'gat': gatherings,
            'groups': keys,
        },
    )
    conn.execute(
        'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, n_events, n_days, '
        'n_photos, first_at, last_at, support, analyser_id, built_on) '
        "SELECT %(p)s, g.k, 'member', (%(persons)s::bigint[])[1 + ((g.i - 1) * %(size)s + j) %% %(np)s], 1, "
        "%(gat)s, %(gat)s, 0, now()::timestamp - interval '400 days', now()::timestamp, '{}', %(a)s, current_date "
        'FROM unnest(%(groups)s::bigint[]) WITH ORDINALITY AS g(k, i), generate_series(0, %(size)s - 1) AS j',
        {
            'p': seeded.project,
            'a': seeded.analyser,
            'size': size,
            'gat': gatherings,
            'groups': keys,
            'persons': seeded.persons,
            'np': len(seeded.persons),
        },
    )
    conn.execute(
        'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, n_events, n_days, '
        'n_photos, first_at, last_at, support, analyser_id, built_on) '
        "SELECT %(p)s, g.k, 'gathered_at', (%(events)s::bigint[])[1 + ((g.i - 1) * %(gat)s + j) %% %(ne)s], 1, 1, 1, "
        "0, now()::timestamp - (j || ' days')::interval, now()::timestamp - (j || ' days')::interval, '{}', %(a)s, "
        'current_date '
        'FROM unnest(%(groups)s::bigint[]) WITH ORDINALITY AS g(k, i), generate_series(0, %(gat)s - 1) AS j',
        {
            'p': seeded.project,
            'a': seeded.analyser,
            'gat': gatherings,
            'groups': keys,
            'events': seeded.events,
            'ne': len(seeded.events),
        },
    )
    return keys


def places_library(
    conn: Any, located_one_in: int = 100, photos_per_event: int = 10
) -> tuple[uuid.UUID, list[int]]:
    """A library for the places reads (lane c-kg-places): ``seed_library``'s photos, of which one in
    ``located_one_in`` keeps a position (the sparse GPS of a real library), grouped in time order into events of
    ``photos_per_event`` photos with their ``event_details`` and ``membership_state``. Returns the project and the
    event keys in order."""
    from _library_seed import seed_library, vacuum

    project = seed_library(conn)
    conn.execute(
        'UPDATE photo_state SET lat = NULL, lon = NULL, location_source = NULL '
        'WHERE project_id = %s AND mod(photo_key, %s) <> 0',
        (project, located_one_in),
    )
    a = storage_analyser(conn)
    n_events = int(
        conn.execute(
            'SELECT count(*) FROM photo_state WHERE project_id = %s AND taken_local IS NOT NULL',
            (project,),
        ).fetchone()[0]
        // photos_per_event
    )
    events = entities(conn, project, 'event', n_events, a)
    grouped = (
        'WITH ph AS (SELECT photo_key, taken_local, lat, lon, '
        '(row_number() OVER (ORDER BY taken_local, photo_key) - 1) / %(per)s AS g FROM photo_state '
        'WHERE project_id = %(p)s AND taken_local IS NOT NULL), '
        'ev AS (SELECT k, row_number() OVER (ORDER BY k) - 1 AS g FROM unnest(%(events)s::bigint[]) k) '
    )
    params = {'p': project, 'per': photos_per_event, 'events': events, 'a': a}
    conn.execute(
        grouped
        + 'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, weight) '
        "SELECT ev.k, %(p)s, 'photo', ph.photo_key, 'machine', 1 FROM ph JOIN ev ON ev.g = ph.g",
        params,
    )
    conn.execute(
        grouped
        + 'INSERT INTO event_details (entity_key, project_id, start_local, end_local, photo_count, '
        'centre_lat, centre_lon, away_from_home, segmenter_version, analyser_id) '
        'SELECT ev.k, %(p)s, min(ph.taken_local), max(ph.taken_local), count(*), avg(ph.lat), avg(ph.lon), '
        "false, 'v1', %(a)s FROM ph JOIN ev ON ev.g = ph.g GROUP BY ev.k",
        params,
    )
    # entities too: without the events in its statistics the planner expects one event, and the plan under test
    # depends on whether autovacuum has analysed the table yet
    vacuum(conn, 'entities', 'membership_state', 'event_details', 'photo_state', 'photo_places')
    return project, events


def filler_places(conn: Any, seeded: Seeded, n: int) -> None:
    """``n`` more gazetteer towns (no relations): a real library holds thousands of places, and on a table of a
    few dozen rows a sequential scan is the right plan, so a plan test that asks for the index needs the
    table to be worth indexing."""
    towns = entities(conn, seeded.project, 'place', n, seeded.analyser)
    conn.execute(
        'INSERT INTO place_details (entity_key, project_id, analyser_id, place_kind, place_key, source) '
        "SELECT k, %(p)s, %(a)s, 'locality', 'filler:' || i, 'gazetteer' "
        'FROM unnest(%(towns)s::bigint[]) WITH ORDINALITY AS t(k, i)',
        {'p': seeded.project, 'a': seeded.analyser, 'towns': towns},
    )


def trip_places(conn: Any, seeded: Seeded, trips: int, places: int, per_trip: int) -> list[int]:
    """The trip title read (G19): ``trips`` trip entities with ``per_trip`` events each (``parent_trip_key`` of
    their ``event_details``), ``places`` gazetteer places (town ``locality:<i>`` with a ``within`` row to a region)
    and one ``at`` relation from each event to a town. Returns the trip keys."""
    a = seeded.analyser
    trip_keys = entities(conn, seeded.project, 'trip', trips, a)
    town_keys = entities(conn, seeded.project, 'place', places, a)
    region = entities(conn, seeded.project, 'place', 1, a)[0]
    conn.execute(
        'INSERT INTO place_details (entity_key, project_id, analyser_id, place_kind, place_key, source) '
        "SELECT k, %(p)s, %(a)s, 'locality', 'locality:' || i, 'gazetteer' "
        'FROM unnest(%(towns)s::bigint[]) WITH ORDINALITY AS t(k, i)',
        {'p': seeded.project, 'a': a, 'towns': town_keys},
    )
    conn.execute(
        'INSERT INTO place_details (entity_key, project_id, analyser_id, place_kind, place_key, source) '
        "VALUES (%s, %s, %s, 'admin1', 'admin1:PT.02', 'gazetteer')",
        (region, seeded.project, a),
    )
    conn.execute(
        'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, n_events, n_days, '
        'n_photos, support, analyser_id, built_on) '
        "SELECT %(p)s, k, 'within', %(r)s, 1, 0, 0, 0, '{}', %(a)s, current_date "
        'FROM unnest(%(towns)s::bigint[]) AS t(k)',
        {'p': seeded.project, 'a': a, 'r': region, 'towns': town_keys},
    )
    conn.execute(
        'UPDATE event_details d SET parent_trip_key = t.k FROM '
        '(SELECT e.k AS ev, tr.k FROM unnest(%(events)s::bigint[]) WITH ORDINALITY AS e(k, i) '
        'JOIN unnest(%(trips)s::bigint[]) WITH ORDINALITY AS tr(k, j) ON tr.j = (e.i - 1) / %(n)s + 1) t '
        'WHERE d.entity_key = t.ev',
        {'events': seeded.events[: trips * per_trip], 'trips': trip_keys, 'n': per_trip},
    )
    conn.execute(
        'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, n_events, n_days, '
        'n_photos, basis, support, analyser_id, built_on) '
        "SELECT %(p)s, e.k, 'at', (%(towns)s::bigint[])[1 + (e.i %% %(m)s)], 1, 1, 1, 1, 'located', ARRAY[e.k], "
        '%(a)s, current_date FROM unnest(%(events)s::bigint[]) WITH ORDINALITY AS e(k, i)',
        {
            'p': seeded.project,
            'a': a,
            'towns': town_keys,
            'm': places,
            'events': seeded.events[: trips * per_trip],
        },
    )
    return trip_keys


def presence_world(
    conn: Any,
    project: uuid.UUID,
    *,
    photos: int,
    per_event: int,
    first_photo_key: int,
    persons: int,
    assigned: bool,
) -> None:
    """The tables the presence read (G1) joins, for one project: ``photos`` shown photos grouped ``per_event`` to an
    event, one face on each photo and a second on every other, and ``persons`` persons; the faces belong to
    persons (``assigned``) or to none yet (an import just wrote them). The photo keys start at ``first_photo_key``.
    Loaded past the foreign keys, as a plan seed is; no statistics are taken: the caller decides when a table is
    analysed."""
    a = analyser(conn)
    n_events = photos // per_event
    people = entities(conn, project, 'person', persons, a)
    events = entities(conn, project, 'event', n_events, a)
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, member_count, '
        "revision, updated_at) SELECT k, %s, 'person', 'p' || k, 'p' || k, 'active', 0, 1, now() "
        'FROM unnest(%s::bigint[]) AS k',
        (project, people),
    )
    conn.execute(
        'INSERT INTO event_details (entity_key, project_id, start_local, end_local, photo_count, '
        'away_from_home, segmenter_version, analyser_id) '
        "SELECT k, %(p)s, TIMESTAMP '2020-01-01' + i * interval '1 hour', "
        "TIMESTAMP '2020-01-01' + i * interval '1 hour' + interval '30 minutes', %(n)s, false, '3', %(a)s "
        'FROM unnest(%(events)s::bigint[]) WITH ORDINALITY AS e(k, i)',
        {'p': project, 'a': a, 'n': per_event, 'events': events},
    )
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        "SELECT g, %(p)s, TIMESTAMP '2020-01-01' + (g - %(f)s) * interval '10 minutes', 1, now() "
        'FROM generate_series(%(f)s, %(f)s + %(n)s - 1) AS g',
        {'p': project, 'f': first_photo_key, 'n': photos},
    )
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "SELECT (%(events)s::bigint[])[1 + (g - %(f)s) / %(per)s], %(p)s, 'photo', g, 'machine' "
        'FROM generate_series(%(f)s, %(f)s + %(n)s - 1) AS g',
        {'p': project, 'f': first_photo_key, 'n': photos, 'per': per_event, 'events': events},
    )
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox) '
        "SELECT %(p)s, g, gen_random_uuid(), %(a)s, '{0.1,0.1,0.3,0.3}' "
        'FROM generate_series(%(f)s, %(f)s + %(n)s - 1) AS g, generate_series(1, 2) AS j '
        'WHERE j = 1 OR g %% 2 = 0',
        {'p': project, 'a': a, 'f': first_photo_key, 'n': photos},
    )
    conn.execute(
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        'SELECT face_key, project_id, CASE WHEN %(as)s THEN (%(people)s::bigint[])[1 + face_key %% %(np)s] END, '
        "CASE WHEN %(as)s THEN 'assigned' ELSE 'unassigned' END FROM faces WHERE project_id = %(p)s",
        {'p': project, 'as': assigned, 'people': people, 'np': persons},
    )
