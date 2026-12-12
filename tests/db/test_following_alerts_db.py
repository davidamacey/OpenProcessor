"""The alert repository against PostgreSQL (pending the wave run): the delete takes the alerts no sighting names, in the
project it is bound to and in no other, and a second run finds nothing. The plan of the statement is in
``tests/db/test_privacy_reads_plans.py``."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _item_read_support import new_project

from src.db.repos import following_alerts
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _alert(conn: psycopg.Connection[Any], project: uuid.UUID, photo: int | None) -> int:
    alert = seed.scalar(
        conn,
        'INSERT INTO following_alerts (project_id, identity_kind, first_utc, last_utc, span_s, path_m, '
        "n_sightings, n_episodes, n_places, n_turns, rule_digest) VALUES (%s, 'look', now(), now(), 0, 0, 1, 1, 1, "
        "0, 'd') RETURNING alert_key",
        (project,),
    )
    if photo is not None:
        conn.execute(
            'INSERT INTO following_alert_sightings (alert_key, photo_key, track_no, project_id) VALUES (%s, %s, 1, %s)',
            (alert, photo, project),
        )
    return alert


def test_only_the_alerts_with_no_sighting_of_the_bound_project_are_deleted(pg_env: Any) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        mine, other = new_project(conn), new_project(conn)
        kept = [_alert(conn, mine, _track(conn, mine, f'k{i}')) for i in range(3)]
        gone = [_alert(conn, mine, None) for _ in range(4)]
        foreign = _alert(conn, other, None)

    async def run() -> int:
        async with async_session_factory()() as session, project_tx(session, mine):
            return await following_alerts.delete_memberless_alerts(session, mine)

    assert asyncio.run(run()) == len(gone)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        left = {
            r[0]
            for r in conn.execute(
                'SELECT alert_key FROM following_alerts WHERE project_id = %s', (mine,)
            )
        }
        assert left == set(kept)
        assert conn.execute(
            'SELECT alert_key FROM following_alerts WHERE alert_key = %s', (foreign,)
        ).fetchone() == (foreign,)
    assert asyncio.run(run()) == 0


def _track(conn: psycopg.Connection[Any], project: uuid.UUID, name: str) -> int:
    photo = seed.photo(conn, project, name)
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, best_t_s, '
        "best_box, score, n_frames) VALUES (%s, %s, 1, 'car', 0, 5, 1, '{0.1,0.1,0.5,0.6}', 0.9, 3)",
        (project, photo),
    )
    return photo
