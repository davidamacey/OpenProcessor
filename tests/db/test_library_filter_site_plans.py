"""Plans of the terms the library filter's families add to a page (pending the wave run: PostgreSQL 18, the
100,000-photo library of ``test_library_timeline_plans`` beside a neighbour's 200,000).

Each case takes the term from the function of ``src/db/queries/library_filter`` that writes it (``condition``,
``meaning_clause``, the constants of the utility rule), puts it in the page statement the filter's own
``page_sql`` writes (the timeline order, the dated segment) and explains that as the application role under
row-level security. A case names the index its plan must read and the large tables it must not read in full.
The same file plans the page, the counts and the album statements of ``library_filter`` itself.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import _library_query_seed as seed
import pytest
import test_library_timeline_plans as timeline
from _plan_seed import analyse
from _site_plan import capturing, check_captured, explain, explain_sql, plan_of, undone_session

from src.db.queries.cover_ready import COVER_READY
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import (
    ORDERS,
    calendar_page_sql,
    calendar_page_test,
    capped_count_sql,
    capture,
    collections,
    colour,
    events,
    folders,
    meanings,
    media,
    page_sql,
    quality,
    summary_count_sql,
    text,
)
from src.db.queries.library_filter.objects import CalendarAlbumScope, LibraryScope
from src.db.repos.photo_colours import replace_colours
from src.domain.colours import ColourHit


pytestmark = pytest.mark.db

PG_SEED = timeline.PG_SEED
planner = timeline.planner
SORT = ORDERS['taken'].sort
BASE = ['s.project_id = :project', 's.taken_local IS NOT NULL']
LARGE = ('photo_state', 'photo_capture', 'photo_signals', 'photo_colours', 'membership_state')


def _scope(project: uuid.UUID) -> LibraryScope:
    return LibraryScope(project_id=project, location_policy='store', blur_max=seed.BLUR_MAX)


def _check(plan: str, uses: str, never: tuple[str, ...] = LARGE) -> None:
    assert any(i in plan for i in uses.split('|')), f'none of {uses} is read:\n{plan}'
    for table in never:
        assert f'Seq Scan on {table}' not in plan, plan


def _folder(conn: Any, project: uuid.UUID) -> str:
    ((key,),) = conn.execute(
        'SELECT storage_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 1',
        (project,),
    ).fetchall()
    return key.rsplit('/', 1)[0] + '/' if '/' in key else key[:2]


def test_the_capture_term_probes_the_capture_row_of_each_photo(planner) -> None:
    conn, project, _ = planner
    b, scope = Binder(), _scope(project)
    terms = [
        capture.condition('camera_model', 'in', ['Model3', 'Model4'], scope, b),
        capture.condition('lens_model', 'not_in', ['Lens1'], scope, b),
    ]
    _check(
        plan_of(
            conn,
            page_sql([*BASE, *terms], SORT, limit_param='lim'),
            {**b.params, 'project': project, 'lim': 101},
            project=project,
        ),
        'ix_photo_state_taken',
    )


def test_the_media_term_reads_the_serial_index(planner) -> None:
    conn, project, _ = planner
    b = Binder()
    term = media.condition('serial_suffix', 'is', 'SN12', _scope(project), b)
    _check(
        plan_of(
            conn,
            page_sql([*BASE, *[term]], SORT, limit_param='lim'),
            {**b.params, 'project': project, 'lim': 101},
            project=project,
        ),
        'ix_photo_capture_serial|ix_photo_capture_project_key|pk_photo_capture',
    )


def test_the_quality_term_probes_the_sharpness_of_each_photo(planner) -> None:
    conn, project, _ = planner
    b = Binder()
    low = quality.condition('quality', 'is', 'low', _scope(project), b)
    _check(
        plan_of(
            conn,
            page_sql([*BASE, *[low]], SORT, limit_param='lim'),
            {**b.params, 'project': project, 'lim': 101},
            project=project,
        ),
        'ix_photo_signals_blur|pk_photo_signals',
    )


def test_the_event_term_reads_the_membership_of_the_events(planner) -> None:
    conn, project, _ = planner
    b = Binder()
    term = events.condition('event', 'in', [str(seed.EVENT_ID)], _scope(project), b)
    _check(
        plan_of(
            conn,
            page_sql([*BASE, *[term]], SORT, limit_param='lim'),
            {**b.params, 'project': project, 'lim': 101},
            project=project,
        ),
        'pk_membership_state|ix_membership_state',
    )


def test_the_text_term_reads_the_search_copy_through_its_function(planner) -> None:
    conn, project, _ = planner
    b = Binder()
    term = text.matches('word42', b)
    # the index is read inside the definer function: the plan carries the plans of its body
    plan = explain_sql(
        conn,
        page_sql([*BASE, *[term]], SORT, limit_param='lim'),
        {**b.params, 'project': project, 'lim': 101},
        project=project,
        bodies=True,
    )
    _check(plan, 'ix_photo_search_doc', ('photo_state', 'photo_search'))


def test_the_folder_term_reads_the_storage_key_index(planner) -> None:
    conn, project, _ = planner
    b = Binder()
    term = folders.condition('folder', 'is', _folder(conn, project), _scope(project), b)
    _check(
        plan_of(
            conn,
            page_sql([*BASE, *[term]], SORT, limit_param='lim'),
            {**b.params, 'project': project, 'lim': 101},
            project=project,
        ),
        'ix_photos_storage_key_c|ix_photo_state_taken',
        ('photos', 'photo_state'),
    )


def test_the_colour_term_reads_the_colour_index(planner) -> None:
    conn, project, _ = planner
    with conn.transaction(force_rollback=True):
        conn.execute(
            'INSERT INTO photo_colours (project_id, photo_key, colour, strength) '
            'SELECT project_id, photo_key, 1 + photo_key %% 9, 0.5 FROM photo_state '
            'WHERE project_id = %s AND photo_key %% 3 = 0',
            (project,),
        )
        analyse(conn, 'photo_colours')
        b = Binder()
        term = colour.condition('colour', 'in', ['red', 'blue'], _scope(project), b)
        _check(
            plan_of(
                conn,
                page_sql([*BASE, *[term]], SORT, limit_param='lim'),
                {**b.params, 'project': project, 'lim': 101},
                project=project,
            ),
            'ix_photo_colours_strength|pk_photo_colours',
        )


def test_the_album_term_reads_the_membership_of_the_album(planner) -> None:
    conn, project, _ = planner
    ((album,),) = conn.execute(
        "SELECT entity_id FROM entities WHERE project_id = %s AND kind = 'album' "
        'ORDER BY entity_key LIMIT 1',
        (project,),
    ).fetchall()
    b = Binder()
    term = collections.in_album(str(album), _scope(project), b)
    _check(
        plan_of(
            conn,
            page_sql([*BASE, *[term]], SORT, limit_param='lim'),
            {**b.params, 'project': project, 'lim': 101},
            project=project,
        ),
        'pk_membership_state|ix_membership_state',
    )


def test_the_meaning_term_probes_the_membership_primary_key(planner) -> None:
    conn, project, _ = planner
    ((entity,),) = conn.execute(
        'SELECT entity_key FROM entities WHERE project_id = %s ORDER BY entity_key LIMIT 1',
        (project,),
    ).fetchall()
    b = Binder()
    _check(
        plan_of(
            conn,
            page_sql([*BASE, *[meanings.meaning_clause(entity, b)]], SORT, limit_param='lim'),
            {**b.params, 'project': project, 'lim': 101},
            project=project,
        ),
        'ix_photo_state_taken|pk_membership_state',
    )


def test_the_utility_rule_of_a_created_output_reads_the_meaning_tables_by_key(planner) -> None:
    conn, project, _ = planner
    terms = [
        meanings.METADATA_SQL,
        meanings.UTILITY_MEMBER_SQL,
        meanings.UTILITY_SQL,
        meanings.KEEP_OUT_SQL,
    ]
    for term in terms:
        _check(
            plan_of(
                conn,
                page_sql([*BASE, *[term]], SORT, limit_param='lim'),
                {**Binder().params, 'project': project, 'lim': 101},
                project=project,
            ),
            'ix_photo_state_taken|pk_photo_state',
            ('photo_state',),
        )


def test_the_cover_test_probes_the_video_facts_of_a_video_by_its_photo_key(planner) -> None:
    conn, project, _ = planner
    plan = plan_of(
        conn,
        page_sql([*BASE, *[COVER_READY]], SORT, limit_param='lim'),
        {**Binder().params, 'project': project, 'lim': 101},
        project=project,
    )
    # the videos are few beside the photos (2,000 of 100,000 here): the test reads their table once
    _check(plan, 'ix_photo_state_taken', ('photo_state',))


def test_the_page_and_its_capped_count_walk_the_timeline_index(planner) -> None:
    conn, project, _ = planner
    plan = plan_of(
        conn,
        page_sql([*BASE, *[]], SORT, limit_param='lim'),
        {**Binder().params, 'project': project, 'lim': 101},
        project=project,
    )
    _check(plan, 'ix_photo_state_taken', ('photo_state',))
    count = capped_count_sql(BASE, cap_param='cap')
    plan = explain(
        conn,
        re.sub(r'(?<!:):(\w+)', r'%(\1)s', count),
        {'project': project, 'cap': 10_001},
        project=project,
    )
    _check(plan, 'ix_photo_state_taken', ('photo_state',))


def test_the_summary_count_reads_the_month_summary_by_its_key(planner) -> None:
    conn, project, _ = planner
    sql = summary_count_sql('vis', ["bucket >= DATE '2022-01-01'"])
    plan = explain(
        conn,
        re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql),
        {'sum_project': project, 'vis': [0, 1]},
        project=project,
    )
    _check(plan, 'sum_timeline', ('sum_timeline',))


def test_the_page_of_calendar_albums_counts_each_window_through_the_timeline_index(planner) -> None:
    conn, project, _ = planner
    b = Binder()
    test = calendar_page_test(CalendarAlbumScope(None, {}, meanings_on=False), _scope(project), b)
    sql = calendar_page_sql(BASE, test, SORT, cap_param='cap', less=None)
    plan = explain(
        conn,
        re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql),
        {
            **b.params, 'project': project, 'cap': 1_001, 'cal_idx': [0, 1],
            'cal_lo': ['2022-01-01', '2022-03-01'], 'cal_hi': ['2022-02-01', '2022-04-01'],
            'cal_key': [1, 2],
        },
        project=project,
    )  # fmt: skip
    _check(plan, 'ix_photo_state_taken', ('photo_state',))


@pytest.fixture(scope='module')
def coloured(planner):
    """A third of the photos with a colour (the keys the colour term's own test does not write)."""
    conn, project, _ = planner
    conn.execute(
        'INSERT INTO photo_colours (project_id, photo_key, colour, strength) '
        'SELECT project_id, photo_key, 1 + photo_key %% 9, 0.5 FROM photo_state '
        'WHERE project_id = %s AND photo_key %% 3 = 1',
        (project,),
    )
    analyse(conn, 'photo_colours')
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photo_colours WHERE project_id = %s ORDER BY photo_key LIMIT 5',
            (project,),
        )
    ]
    return conn, project, keys


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_colours_of_some_photos_are_replaced_by_the_photo_key(coloured) -> None:
    conn, project, keys = coloured
    with capturing() as capture:
        async with undone_session(project) as session:
            capture.step('colors replaced', 'pk_photo_colours')
            await replace_colours(
                session, project, {k: [ColourHit(2, 0.4), ColourHit(5, 0.3)] for k in keys}
            )
    check_captured(conn, capture, project=project, large={'photo_colours'})
