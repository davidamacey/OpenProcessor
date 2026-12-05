"""The seed of the knowledge graph's plan tests: a library's persons, events and ``present_at`` relations.

Written as the superuser (past row-level security) with set statements, so a seed of tens of thousands of
relations is a few statements. Each project gets the same shape, so a plan that reads another project's rows
shows up as rows read. Later lanes add their own seed functions here (pattern: ``_memory_event_plan.py``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any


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
