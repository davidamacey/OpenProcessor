"""Plans of the smart-album statements of ``src/db/queries/library_filter/collections.py`` (pending the wave run:
PostgreSQL 18), on the world of ``test_calendar_album_plans``: 100,000 photos, 2,000 saved and 50 suggested albums
beside a neighbour's 200,000, and ten albums of 10,000 overrides.

The statements are the module's own constants and builders; a case names the index its plan reads and the tables
it never reads in full.
"""

from __future__ import annotations

import uuid

import pytest
import test_calendar_album_plans as world
from _site_plan import plan_of, plan_of_call

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import ORDERS, collections, page_sql
from src.db.repos import library_smart_albums


pytestmark = pytest.mark.db

PG_SEED = world.PG_SEED
planner = world.planner
ID = str(uuid.uuid4())
ROW = {
    'title': 't', 'kind': 'smart_album', 'rule': '{}', 'rule_version': 1, 'pinned': False,
    'smart_album_id': ID,
}  # fmt: skip
PAGES = (
    ('rules', collections.SMART_ALBUM_RULES_SQL, {'ids': [ID]}),
    ('one', collections.SMART_ALBUM_SQL, {'smart_album_id': ID}),
    ('update', collections.SMART_ALBUM_UPDATE_SQL, ROW),
    ('delete', collections.SMART_ALBUM_DELETE_SQL, {'smart_album_id': ID}),
    ('page', collections.smart_albums_page_sql(after=False), {'lim': 51}),
    ('page after', collections.smart_albums_page_sql(after=True), {'lim': 51, 'after': ID}),
)


@pytest.mark.parametrize(('sql', 'params'), [p[1:] for p in PAGES], ids=[p[0] for p in PAGES])
def test_a_smart_album_is_read_and_written_by_its_unique_key(
    planner, sql: str, params: dict
) -> None:
    conn, project, _ = planner
    plan = plan_of(conn, sql, {'project': project, **params}, project=project)
    assert 'uq_smart_albums_smart_album_id' in plan, plan
    assert 'Seq Scan on smart_albums' not in plan, plan


def test_a_new_smart_album_is_an_insert_with_no_read(planner) -> None:
    conn, project, _ = planner
    params = {k: v for k, v in ROW.items() if k != 'smart_album_id'}
    plan = plan_of(
        conn, collections.SMART_ALBUM_INSERT_SQL, {'project': project, **params}, project=project
    )
    assert 'Insert on smart_albums' in plan, plan


def test_the_override_term_probes_the_primary_key_of_the_overrides(planner) -> None:
    conn, project, album = planner
    b = Binder()
    term = collections.album_override_of(str(album), 'added', b)
    keyed = collections.album_override(album, 'removed', b)
    sql = page_sql(
        ['s.project_id = :project', 's.taken_local IS NOT NULL', term, f'NOT {keyed}'],
        ORDERS['taken'].sort,
        limit_param='lim',
    )
    plan = plan_of(conn, sql, {**b.params, 'project': project, 'lim': 101}, project=project)
    assert 'ix_photo_state_taken' in plan, plan
    assert any(i in plan for i in ('pk_smart_album_overrides', 'ix_smart_album_overrides_photo')), (
        plan
    )
    assert 'Seq Scan on photo_state' not in plan, plan


def test_the_rules_of_named_albums_are_read_by_their_unique_key(planner) -> None:
    conn, project, _ = planner
    plan = plan_of_call(
        conn, lambda s: library_smart_albums.stored_rules(s, project, [ID]), project=project
    )
    assert 'uq_smart_albums_smart_album_id' in plan, plan
    assert 'Seq Scan on smart_albums' not in plan, plan
