"""Releasing the cards a job holds.

Each statement is captured from the function that sends it (``_site_plan.captured_sync``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import uuid

import pytest
from _site_plan import LIBRARY_SEED, app_engine, captured_sync, check, library

from src.db.repos import gpu_reservations


pytestmark = [pytest.mark.db]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'app_engine', 'library']


def test_releasing_a_job_deletes_its_reservations(library, app_engine) -> None:
    conn, _ = library
    st = captured_sync(app_engine, lambda s: gpu_reservations.release(s, uuid.uuid4()), None)
    check(conn, st, None, count=1)
