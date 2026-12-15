"""A video job's checkpoint is strict JSON: PostgreSQL's jsonb refuses the NaN and Infinity tokens Python writes by
default. An empty pick (no still yet) held quality -inf, so the first checkpoint of every video failed with
"invalid input syntax for type json" (found live on w17 once the engine ran)."""

from __future__ import annotations

import json

import pytest

from src.db.repos import jobs as jobs_repo
from src.services.library.video.analyse_job import State
from src.services.library.video.analyse_window import Pick


def test_a_new_state_is_strict_json() -> None:
    wire = State().wire()
    assert json.loads(json.dumps(wire, allow_nan=False)) == wire


def test_an_empty_pick_round_trips_as_empty() -> None:
    again = Pick.load(json.loads(json.dumps(Pick().wire(), allow_nan=False)))
    assert again.t_s is None
    assert again.beats(-1e9)


def test_a_taken_pick_round_trips() -> None:
    pick = Pick()
    pick.take(3.5, 0.8, 'k', face=True, boxed=True)
    again = Pick.load(json.loads(json.dumps(pick.wire(), allow_nan=False)))
    assert (again.t_s, again.quality, again.key, again.face, again.boxed) == (
        3.5,
        0.8,
        'k',
        True,
        True,
    )


def test_the_jobs_repo_refuses_a_non_finite_number_before_the_database_does() -> None:
    with pytest.raises(ValueError, match='JSON'):
        jobs_repo._json({'x': float('inf')})
