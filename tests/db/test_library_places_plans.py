"""Plans of lane L-A6's reads (pending the wave run: needs PostgreSQL 18 and 100,000 photos).

Every statement is the one the code sends, never a copy: the repository's own text or builder. The
library is G0a's shared library (``_library_query_seed``: 100,000 photos beside a neighbour's 200,000,
a ``photo_places`` row on every located photo, about 200,000 ``geo_places``, a ``photo_search`` copy
of every photo); the planner keeps its defaults. Each case names the index its plan must use, and no
plan holds a sequential scan of ``photo_state``, ``photo_places``, ``analysis_ledger``,
``photo_search`` or ``geo_places``. The first-level name lookup of the place list is the one
statement that scans ``geo_places`` (a hash join over the shared table, 237,000 rows with the real
data; the pair has no index), so it is planned for its result, not for the index.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import _library_query_seed as seed
import psycopg
import pytest
from _site_plan import (
    assert_plan,
    capturing,
    check_captured,
    explain,
    plan_of,
    plan_of_call,
    undone_session,
)
from fixtures.seed_cache import seed_handle

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import LibraryScope, exclusions, filter_conjuncts
from src.db.repos import (
    library_map_reads,
    library_place_reads,
    library_places,
    library_points,
    library_search_reads,
)
from src.domain.geo_box import GeoBox
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_visibility import ActiveRule
from src.services.library import query
from src.services.source_backfill.location_purge import PURGE_BATCH


if TYPE_CHECKING:
    from src.db.repos.library_place_reads import Level


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
Statement = tuple[str, dict[str, Any]]
LARGE = (
    'photo_state', 'photo_places', 'analysis_ledger', 'photo_search', 'geo_places',
    'geo_country_shapes',
)  # fmt: skip


def _psycopg(sql: str) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


def _bound(statement: Statement) -> tuple[str, dict[str, Any]]:
    """A ``(sql, params)`` statement in the driver's style; ``explain`` carries the body's plan of a call of a
    definer function (the word search, the viewport: ``schema_0024/definer_reads.py``)."""
    sql, params = statement
    return _psycopg(sql), params


def _built(project: Any, **f: Any) -> query.BuiltList:
    scope = LibraryScope(project_id=project, location_policy='store')
    return query.build(scope, query.ListSpec(LibraryFilterSpec(**f)))


def _nearest(_project: Any) -> Statement:
    n = 50
    return str(library_places.NEAREST), {
        'keys': list(range(1, n + 1)),
        'lats': [-80.0 + 3.1 * i for i in range(n)],
        'lons': [-170.0 + 6.5 * i for i in range(n)],
    }


def _country(_project: Any) -> Statement:
    n = 50
    return str(library_places.COUNTRY_OF), {
        'keys': list(range(1, n + 1)),
        'lats': [-80.0 + 3.1 * i for i in range(n)],
        'lons': [-170.0 + 6.5 * i for i in range(n)],
    }


def _pending(project: Any) -> Statement:
    return str(library_places._PENDING), {'p': project, 'after': 0, 'n': 1_000}


def _places(
    level: Level, parent: Literal['country', 'admin1'] | None, **f: Any
) -> Callable[[Any], Statement]:
    def make(project: Any) -> Statement:
        built = _built(project, **f)
        sql = library_place_reads.places_sql(
            level,
            built.where,
            parent=parent,
            after=False,
        )
        values = {'place_country': 'FR', 'place_admin1': 'A3'} if parent else {}
        return sql, {**built.params, **values, 'place_limit': 201}

    return make


def _map(project: Any) -> Statement:
    built = _built(project)
    binder = Binder(prefix='mbx')
    from src.db.queries.item_filter.photos import in_box

    box = in_box(GeoBox(west=5.0, south=40.0, east=12.0, north=48.0), binder, 's', 'photo_state')
    sql = library_map_reads.cells_sql([*built.where, box], coarse=False, with_pin=True)
    return sql, {**built.params, **binder.params, 'project': project, 'z': 12, 'cells': 5_001}


def _words(project: Any) -> Statement:
    built = _built(project)
    sql = library_search_reads.ranked_words_sql(built.where)
    return sql, {
        **built.params,
        'search_words': 'word42',
        'search_limit': 400,
    }


def _filter_where(project: Any) -> Statement:
    binder = Binder()
    scope = LibraryScope(project_id=project, location_policy='store')
    where = filter_conjuncts(LibraryFilterSpec(place=('admin1:FR.A3',)), scope, binder)
    return 'SELECT s.photo_key FROM photo_state s WHERE ' + ' AND '.join(where), binder.params


def _town_rule(policy: str) -> Callable[[Any], Statement]:
    """The photos a town rule may hide: under ``store`` the town's rows and the region's rows that keep no
    town, under ``store_coarse`` the region's rows."""

    def make(project: Any) -> Statement:
        binder = Binder()
        scope = LibraryScope(project_id=project, location_policy=policy)
        rule = ActiveRule(1, 'place', 'hide', {'locality': 1})
        return exclusions.hidden_keys_sql([rule], scope, binder), binder.params

    return make


# (case, index the plan must use (``a|b``: either), statement of the bound project)
CASES: tuple[tuple[str, str, Callable[[Any], Statement]], ...] = (
    ('nearest town of 50 positions', 'ix_geo_places_point', _nearest),
    ('country outline of 50 positions', 'ix_geo_country_shapes_box', _country),
    ('open geocoder rows', 'ix_analysis_ledger_open', _pending),
    ('countries of the favorites', 'ix_photo_state_favourite', _places('country', None, favourite=True)),
    ('regions of a country', 'ix_photo_places_filter|ix_photo_state_favourite', _places('admin1', 'country', favourite=True)),
    ('towns of a region', 'ix_photo_places_filter', _places('locality', 'admin1')),
    ('the place filter', 'ix_photo_places_filter', _filter_where),
    ('a town rule under store', 'ix_photo_places_filter', _town_rule('store')),
    ('a town rule under store_coarse', 'ix_photo_places_filter', _town_rule('store_coarse')),
    ('map cells of a viewport', 'ix_photo_state_location', _map),
    ('word search', 'ix_photo_search_doc', _words),
)  # fmt: skip


PG_SEED = seed.LIBRARY_QUERY_SEED


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            project = row[0]
        else:
            project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
        yield conn, project


@pytest.mark.parametrize(('case', 'index', 'make'), CASES, ids=[c[0] for c in CASES])
def test_each_read_uses_its_index_and_scans_no_large_table(
    planner, case: str, index: str, make: Any
) -> None:
    conn, project = planner
    plan = explain(conn, *_bound(make(project)), project=project)
    assert any(name in plan for name in index.split('|')), f'{case}: {index} is not used:\n{plan}'
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, f'{case}: scans {table}\n{plan}'


def test_the_nearest_town_walks_the_index_per_position_with_no_full_sort_of_the_table(
    planner,
) -> None:
    conn, project = planner
    plan = explain(conn, *_bound(_nearest(project)), project=None)
    assert 'Index Scan using ix_geo_places_point' in plan, plan
    assert 'Order By: (point(' in plan, plan


def test_the_first_level_names_are_one_statement_over_the_page(planner) -> None:
    conn, _project = planner
    plan = explain(
        conn,
        *_bound(
            (
                str(library_place_reads._ADMIN1_NAMES),
                {'countries': ['FR', 'DE'], 'codes': ['A3', 'A4']},
            )
        ),
        project=None,
    )
    assert 'geo_places' in plan, plan


def test_the_loaded_curated_aliases_read_scans_only_the_alias_table(planner) -> None:
    """The curated-alias refresh (``places install``): one read of the small alias table by source, and the
    region check reuses ``_ADMIN1_NAMES`` (planned above) for the pairs the file names, so it adds no scan."""
    conn, project = planner
    plan = explain(conn, *_bound((str(library_places._CURATED_LOADED), {})), project=project)
    assert 'geo_place_aliases' in plan, plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_place_groups_function_sends_the_statement_of_its_level(planner) -> None:
    conn, project = planner
    built = _built(project, favourite=True)
    plan = plan_of_call(
        conn,
        lambda s: library_place_reads.place_groups(
            s, 'country', built.where, built.params, parent=None, after=None, limit=201, values={}
        ),
        project=project,
    )
    assert_plan(plan, ('ix_photo_state_favourite',), never_scanned=('photo_state',))


def test_the_places_of_photos_are_cleared_by_the_photo_key(planner) -> None:
    conn, project = planner
    plan = plan_of_call(conn, lambda s: library_places.clear_places(s, [1, 2, 3]), project=project)
    assert_plan(plan, ('pk_photo_places|ix_photo_places_filter',), never_scanned=('photo_places',))


def test_the_towns_of_a_page_of_photos_are_stripped_by_the_photo_key(planner) -> None:
    """``library_places.strip_towns`` (the location purge) on a whole page of photos."""
    conn, project = planner
    keys = list(range(1, PURGE_BATCH + 1))
    plan = plan_of_call(conn, lambda s: library_places.strip_towns(s, keys), project=project)
    assert_plan(plan, ('pk_photo_places|ix_photo_places_filter',), never_scanned=('photo_places',))


def test_the_point_count_is_read_from_the_catalog_by_oid(planner) -> None:
    conn, _project = planner
    plan = plan_of(conn, library_points.ESTIMATE)
    assert_plan(plan, ('pg_class_oid_index',))


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_word_search_and_the_suggestions_under_a_view_read_their_indexes(planner) -> None:
    conn, project = planner
    built = _built(project)
    view = library_search_reads.SuggestView(where=['NOT s.hidden'])
    with capturing() as capture:
        async with undone_session(project) as session:
            capture.step('ranked words', 'ix_photo_search_doc')
            await library_search_reads.ranked_words(
                session, built.where, built.params, 'word42', limit=400
            )
            capture.step('albums in view', 'ix_entity_state_list')
            await library_search_reads.suggest_albums(session, project, 'name-1', view)
            capture.step('named rows of an album statement', 'ix_entity_state_list')
            await library_search_reads.named_rows(
                session,
                library_search_reads.kept_sql(
                    library_search_reads._ALBUMS, library_search_reads.ALBUM_IN_VIEW, view.where
                ),
                view,
                {'project': project, 'pattern': 'name-1%', 'n': 8},
            )
        capture.statement(
            'keywords in view',
            'ix_entity_state_list',
            library_search_reads.kept_sql(
                library_search_reads._KEYWORDS, library_search_reads.ALBUM_IN_VIEW, view.where
            ),
            {'project': project, 'kind': 'keyword', 'pattern': 'name-1%', 'n': 8},
        )
    check_captured(
        conn,
        capture,
        project=project,
        large={'photo_state', 'photo_search', 'entity_state', 'membership_state'},
    )
