"""A run row says when its job began, not when its rows were written: started_at precedes finished_at."""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid

import psycopg
import pytest

from src.services.near_duplicates.build import full_build

from .engine import make_env, seed_images


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

HOUR = dt.timedelta(hours=1)


def _times(pg, run_id: uuid.UUID) -> tuple[dt.datetime, dt.datetime]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        row = c.execute(
            'SELECT started_at, finished_at FROM near_dup_runs WHERE id = %s', (run_id,)
        ).fetchone()
    assert row is not None
    return row[0], row[1]


async def test_a_run_started_before_it_finished(pg, project) -> None:
    lib = await seed_images(pg, project, {'g': ['a1', 'a2']}, ['s1'])
    env = await make_env(pg, lib)
    run = await full_build(env)
    assert run is not None
    started, finished = _times(pg, run.run_id)
    assert started < finished


async def test_the_run_row_keeps_the_start_of_its_job(pg, project) -> None:
    lib = await seed_images(pg, project, {'g': ['a1', 'a2']}, ['s1'])
    env = await make_env(pg, lib)
    began = dt.datetime.now(dt.UTC) - HOUR
    run = await full_build(dataclasses.replace(env, started_at=began))
    assert run is not None
    started, finished = _times(pg, run.run_id)
    assert started == began
    assert finished - started >= HOUR
