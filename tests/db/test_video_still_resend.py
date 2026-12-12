"""A send of a video's still again keeps what a person decided (plan 13 section 4.10, card VC7; lock rule).

On a real record: a still photo is stored with two detected cars (as the still phase's ``index_items`` stores a
still's boxes), a person gives both a class and the test holdout is frozen, then the same still is sent again with a
moved box and a changed machine class (``Replaces(video_still=...)``, the origin of a send). The items keep their
person's class and their holdout claim; the machine opinion of the re-send is the detector's, never validated.
Pending the wave run (PostgreSQL 18 with the 0077 schema and the ``op_vector`` role); it is written against the
helpers of ``test_rerun_restores_state.py`` and ``test_holdout_freeze.py`` and has not run.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import psycopg
import pytest
import test_ingest_record as ingest
from test_rerun_restores_state import _label, _registry, _rerun_of, _state

from src.db.session import async_session_factory
from src.services.curation import holdout_freeze
from src.services.curation.ingest_index import commit_group
from src.services.curation.ingest_objects import VideoStillOrigin
from src.services.curation.ingest_rerun import Replaces


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

world = ingest.world


def _one(pg_env: Any, sql: str, *params: Any) -> Any:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(sql, params).fetchone()
    assert row is not None
    return row[0]


def _held(pg_env: Any, project: Any) -> int:
    return _one(
        pg_env, 'SELECT count(*) FROM item_state WHERE project_id = %s AND holdout', project
    )


def _freeze_all() -> None:
    async def run() -> None:
        async with async_session_factory()() as session:
            await holdout_freeze.freeze_test_holdout(session, percent=100, force=True)

    asyncio.run(run())


def test_a_resend_keeps_a_persons_class_and_a_frozen_holdout_and_replaces_nothing_a_person_holds(
    world: Any, pg_env: Any
) -> None:
    photo = ingest._prepared('still-resend', world.dims)
    [first] = asyncio.run(commit_group(ingest._service(), [photo]))
    assert first.result.status == 'success', first.result
    _registry(pg_env, world.record.id)
    human, frozen = first.crop_ids
    _label(human)
    _label(frozen)
    _freeze_all()
    before = _state(pg_env, world.record.id)
    held_before = _held(pg_env, world.record.id)
    assert held_before >= 1
    analyser = _one(pg_env, 'SELECT analyser_id FROM analysers WHERE name = %s', ingest.DETECTOR[0])
    origin = VideoStillOrigin({(ingest.DETECTOR[0], ingest.DETECTOR[1]): analyser})
    again = dataclasses.replace(
        _rerun_of(photo), video_still=origin, replaces=Replaces(video_still=(analyser,))
    )

    [second] = asyncio.run(commit_group(ingest._service(), [again]))

    assert second.result.status == 'success', second.result
    after = _state(pg_env, world.record.id)
    for crop in (human, frozen):
        assert crop in after, 'an item a person labelled keeps its wire id'
        assert (after[crop]['class_id'], after[crop]['source']) == (
            before[crop]['class_id'],
            before[crop]['source'],
        )
        assert after[crop]['bbox'] == pytest.approx(before[crop]['bbox'])
    assert _held(pg_env, world.record.id) == held_before, 'the holdout claims stand'
