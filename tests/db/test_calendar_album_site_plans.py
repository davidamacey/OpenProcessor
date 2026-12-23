"""Plans of the statements of ``src/db/repos/calendar_albums.py`` (pending the wave run: needs PostgreSQL 18).

On the world of ``test_calendar_album_plans`` (30,000 entries, 10,000 with an album, 2,000 saved albums, 500 albums of
200 overrides beside a neighbour's). Each case runs one function against a recording session, so the statement planned
is the one it sends, and explains it as the application role under row-level security.
"""

from __future__ import annotations

import uuid

import pytest
import test_calendar_album_plans as album_world
from _site_plan import assert_plan, plan_of, plan_of_call

from src.db.repos import calendar_albums as albums


pytestmark = pytest.mark.db

PG_SEED = album_world.PG_SEED
planner = album_world.planner
calendars = album_world.calendars
ID = uuid.uuid4()
BY_ID = 'uq_calendar_events_event_id'

ALBUM_CASES = (
    ('entry times', lambda s, p, k: albums.entry_times(s, p, [ID]), (BY_ID,), ('calendar_events',)),
    ('entry by id', lambda s, p, k: albums.entry_by_id(s, p, ID), (BY_ID,), ('calendar_events',)),
    ('suggested count', lambda s, p, k: albums.suggested_count(s, p), ('ix_smart_albums_state',), ('smart_albums',)),
    ('album ref', lambda s, p, k: albums.album_ref(s, p, ID), ('uq_smart_albums_smart_album_id',), ('smart_albums',)),
    ('freeze rules', lambda s, p, k: albums.freeze_rules(s, p, {k[0]: ('{}', False)}), ('smart_albums_pkey|pk_smart_albums|uq_smart_albums_calendar_event|uq_smart_albums_smart_album_id',), ('smart_albums',)),
    ('delete albums', lambda s, p, k: albums.delete_albums(s, p, k), ('smart_albums_pkey|pk_smart_albums',), ('smart_albums',)),
    ('candidate marks', lambda s, p, k: albums.candidate_marks(s, p, k[0], [1, 2, 3], meanings_on=False), ('pk_photo_state|ix_photo_state_added', 'pk_smart_album_overrides'), ('photo_state',)),
)  # fmt: skip


@pytest.mark.parametrize(
    ('call', 'uses', 'never'), [c[1:] for c in ALBUM_CASES], ids=[c[0] for c in ALBUM_CASES]
)
def test_a_calendar_album_statement_reads_its_index(calendars, call, uses, never) -> None:
    conn, project, _keys, _source, albums_of_project = calendars
    plan = plan_of_call(
        conn,
        lambda s: call(s, project, albums_of_project),
        project=project,
        row=(1,),
        tolerate=True,
    )
    assert_plan(plan, uses, never_scanned=never)


def test_the_photo_counts_of_the_albums_of_a_page_walk_the_timeline_index(planner) -> None:
    conn, project, album = planner
    where, params = album_world._album_where(project, album)
    plan = plan_of_call(
        conn,
        lambda s: albums.photo_counts(s, [where], [101], params),
        project=project,
        tolerate=True,
    )
    assert_plan(plan, ('ix_photo_state_taken',), never_scanned=('photo_state',))


def test_the_freeze_statement_updates_the_albums_of_a_set_by_key(calendars) -> None:
    conn, project, _, _, album_keys = calendars
    plan = plan_of(
        conn,
        albums.FREEZE_RULES,
        {
            'project': project,
            'private_title': 'p',
            'keys': album_keys,
            'rules': ['{}'] * len(album_keys),
            'privates': [False] * len(album_keys),
        },
        project=project,
    )
    assert_plan(plan, ('smart_albums_pkey|pk_smart_albums',), never_scanned=('smart_albums',))
