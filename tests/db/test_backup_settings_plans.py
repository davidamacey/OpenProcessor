"""Plans of the statements that carry the imported settings across a restore
(``src/db/repos/backup_settings.py``; pending the wave run: needs PostgreSQL 18).

The restore prepare runs them once, as the superuser, over the deployment's settings and config tables. Those grow with
the projects and their configuration changes, never with photos, and hold few rows, so a planner left to itself reads
them with a sequential scan; the keyed cases read the plan with sequential scans off, which shows the key each statement
has to use (the pattern of ``test_server_settings_plan``). The listings that want every row are planned as one read.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _site_plan import assert_plan, plan_of, plan_of_call, record_sync

from src.db.repos import backup_settings as repo


pytestmark = pytest.mark.db

BY = 'settings_import'
DOCUMENT = uuid.UUID(int=1)
PROJECT = uuid.UUID(int=2)
AXIS = 'detection_profile'
KIND = 'region_profile'
EVENTS_INDEX = 'ix_config_activation_events_axis'


@pytest.fixture
def conn(pg: Any):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as connection:
        yield connection


KEYED: dict[str, Any] = {'sync': True, 'small': True}
"""A blocking call, planned with sequential scans off."""


def test_the_importers_server_settings_are_read_by_their_key(conn: Any) -> None:
    plan = plan_of(conn, repo.SERVER_SQL, {'by': BY}, small=True)
    assert_plan(plan, ('pk_deployment_settings',))
    sent = record_sync(lambda s: repo.server_value_by(s, BY)).seen
    assert [statement for statement, _ in sent] == [repo.SERVER_SQL]


def test_the_importers_activations_are_read_in_the_order_of_the_events_index(conn: Any) -> None:
    assert_plan(
        plan_of_call(conn, lambda s: repo.activations_by(s, BY, (AXIS,)), **KEYED), (EVENTS_INDEX,)
    )
    assert_plan(plan_of_call(conn, repo.touched_axes, **KEYED), (EVENTS_INDEX,))


def test_the_listings_that_want_every_row_read_their_table_once(conn: Any) -> None:
    for call, table in (
        (lambda s: repo.features_by(s, BY), 'project_settings'),
        (repo.project_ids, 'projects'),
        (repo.active, 'config_activations'),
    ):
        plan = plan_of_call(conn, call, sync=True)
        assert plan.count(f'on {table}') == 1, plan
    written = plan_of_call(conn, lambda s: repo.revisions_written_by(s, BY, (KIND,)), sync=True)
    assert written.count('on config_revisions') == 1, written


def test_the_documents_and_their_revisions_are_reached_by_key(conn: Any) -> None:
    by_id = plan_of_call(conn, lambda s: repo.documents(s, (DOCUMENT,)), **KEYED)
    assert_plan(by_id, ('pk_config_documents|uq_config_documents_id_kind',))
    by_project = plan_of_call(conn, lambda s: repo.documents_of(s, (PROJECT,), (KIND,)), **KEYED)
    assert_plan(by_project, ('uq_config_documents_project_id_kind_name',))
    revisions = plan_of_call(conn, lambda s: repo.revisions(s, (DOCUMENT,)), **KEYED)
    assert_plan(revisions, ('pk_config_revisions',))
    moved = plan_of_call(conn, lambda s: repo.set_current_revisions(s, {DOCUMENT: 2}), **KEYED)
    assert_plan(moved, ('pk_config_documents|uq_config_documents_id_kind',))


def test_the_copied_rows_are_inserted_as_the_rows_given(conn: Any) -> None:
    document = {
        'id': DOCUMENT,
        'project_id': PROJECT,
        'kind': KIND,
        'name': 'plates',
        'current_revision': 1,
        'updated_by': BY,
    }
    revision = {
        'config_id': DOCUMENT,
        'revision': 1,
        'body': {},
        'body_sha256': 'x',
        'created_by': BY,
    }
    for call, table in (
        (lambda s: repo.insert_documents(s, [document]), 'config_documents'),
        (lambda s: repo.insert_revisions(s, [revision]), 'config_revisions'),
    ):
        assert f'Insert on {table}' in plan_of_call(conn, call, **KEYED)
    activation = {
        'project_id': PROJECT,
        'axis': AXIS,
        'to_config_id': DOCUMENT,
        'to_revision': 1,
        'reason': 'activate',
    }

    def activate(session: Any) -> None:
        repo.put_activations(session, [activation], BY)

    assert_plan(plan_of_call(conn, activate, **KEYED), ('pk_config_activations',))
    upsert = plan_of_call(conn, activate, nth=1, **KEYED)
    assert_plan(upsert, ('pk_config_activations',))
    assert 'Insert on config_activation_events' in plan_of_call(conn, activate, nth=2, **KEYED)
