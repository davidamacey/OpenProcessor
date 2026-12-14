"""The statements of ``src/db/repos/model_suppression.py`` run as the application role (pending the wave run: needs
PostgreSQL 18): the read and the upsert go through the unique key on ``model_name``, a setting persists across
sessions, and the table refuses the values no route accepts."""

from __future__ import annotations

import re
from typing import Any

import psycopg
import pytest
from _app_plan import as_app
from _site_plan import plan_of

from src.db.repos import model_suppression as repo


pytestmark = pytest.mark.db

KEY = 'uq_model_suppression_settings_model_name'


def _bound(statement: str) -> str:
    return re.sub(r':(\w+)', r'%(\1)s', statement)


@pytest.fixture
def conn(pg: Any):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as connection:
        connection.execute('DELETE FROM model_suppression_settings')
        yield connection


def test_the_read_by_name_probes_the_unique_key(conn: Any) -> None:
    assert KEY in plan_of(conn, repo.READ_SQL, {'names': ['a', 'b']}, small=True)


def test_the_upsert_arbiter_is_the_unique_key(conn: Any) -> None:
    plan = plan_of(
        conn,
        repo.UPSERT_SQL,
        {'name': 'a', 'conf': 0.3, 'iou': None, 'agnostic': None, 'max_det': None},
        small=True,
    )
    assert KEY in plan, plan


def test_the_delete_probes_the_unique_key(conn: Any) -> None:
    assert KEY in plan_of(conn, repo.DELETE_SQL, {'name': 'a'}, small=True)


def test_a_setting_persists_a_second_write_replaces_it_and_the_application_role_may_do_both(
    conn: Any,
) -> None:
    params = {'name': 'yolo_a', 'iou': None, 'agnostic': None}
    with as_app(conn) as app:
        app.execute(_bound(repo.UPSERT_SQL), {**params, 'conf': 0.4, 'max_det': 10})
        app.execute(_bound(repo.UPSERT_SQL), {**params, 'conf': 0.6, 'max_det': None})
        rows = app.execute(
            'SELECT conf, max_det FROM model_suppression_settings WHERE model_name = %s',
            ('yolo_a',),
        ).fetchall()
    assert [(round(c, 2), m) for c, m in rows] == [(0.6, None)]


@pytest.mark.parametrize(
    ('column', 'value'),
    [('conf', 1.5), ('conf', -0.1), ('iou', 2), ('max_det', 0), ('max_det', 301)],
)
def test_a_value_no_route_accepts_is_refused_by_the_table(
    conn: Any, column: str, value: float
) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            f'INSERT INTO model_suppression_settings (model_name, {column}) VALUES (%s, %s)',
            ('bad', value),
        )
