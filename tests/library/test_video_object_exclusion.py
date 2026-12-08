"""A class exclusion rule and the locked folder reach the videos that hold the class (lane L-VOB, chapter 14).

A class rule names a class; a video holds it through its object tracks (stored by name). At ``hide`` the
video leaves every list and search, at ``block`` every created output; a locked video is on neither. The
offline groups run anywhere; the groups marked ``db`` need PostgreSQL and run at the stage 2 wave.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import hidden_keys_sql
from src.db.queries.library_filter.objects import LibraryScope
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_visibility import ActiveRule
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.services.library import exclusions, query
from src.services.library.exclusion_filters import (
    created_photo_keys,
    view_filter,
    visible_photo_keys,
)
from src.services.library.video import objects


PROJECT = uuid.uuid4()
SCOPE = LibraryScope(
    project_id=PROJECT,
    class_families={'dog': (0, 1)},
    class_family_names={'dog': ('dog', 'Canine')},
    location_policy='store',
)


# --- the statements (offline) ------------------------------------------------------------------------


def test_a_class_rule_reads_the_videos_with_a_track_of_the_family_by_its_class_index() -> None:
    rule = ActiveRule(rule_key=1, subject_kind='class', level='hide', subject={'class_name': 'dog'})
    b = Binder()
    sql = hidden_keys_sql([rule], SCOPE, b)
    assert 'SELECT DISTINCT xv.photo_key FROM video_object_tracks xv' in sql
    assert 'xv.class_name = ANY(CAST(' in sql
    assert ['dog', 'Canine'] in b.params.values()


def test_a_class_rule_whose_names_were_not_resolved_is_refused_not_skipped() -> None:
    rule = ActiveRule(rule_key=1, subject_kind='class', level='hide', subject={'class_name': 'dog'})
    bare = LibraryScope(project_id=PROJECT, class_families={'dog': (0,)})
    with pytest.raises(ValueError, match='names of'):
        hidden_keys_sql([rule], bare, Binder())


def test_a_class_with_no_family_reads_no_video() -> None:
    rule = ActiveRule(rule_key=1, subject_kind='class', level='hide', subject={'class_name': 'dog'})
    empty = LibraryScope(
        project_id=PROJECT, class_families={'dog': ()}, class_family_names={'dog': ()}
    )
    assert 'video_object_tracks' not in hidden_keys_sql([rule], empty, Binder())


# --- against a database (pending the wave run) -------------------------------------------------------------

db = pytest.mark.db


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> Any:
    from _video_object_world import object_world

    return object_world(pg, 'vobjx')


async def _rule(world: Any, level: str) -> None:
    request = ExclusionRuleCreate.model_validate(
        {'subject_kind': 'class', 'subject': {'class_name': 'dog'}, 'level': level}
    )
    async with async_session_factory()() as session:
        await exclusions.create_rule(session, world.project, request)


async def _read(world: Any, keys: list[int]) -> dict[str, Any]:
    """What every surface of the lane reads for ``keys`` while the library's rules stand."""
    async with async_session_factory()() as session, project_tx(session, world.project):
        scope = await query.library_scope(session, world.project, class_names=('dog',))
        page = await query.page_keys(
            session, scope, query.ListSpec(LibraryFilterSpec()), cursor=None, limit=100
        )
        by_class = await query.page_keys(
            session,
            scope,
            query.ListSpec(LibraryFilterSpec(class_name=('dog',))),
            cursor=None,
            limit=100,
        )
        moments = await objects.spans_of_classes(session, world.project, keys, ['dog', 'Canine'])
        return {
            'timeline': page.photo_keys,
            'with_dog': by_class.photo_keys,
            'visible': await visible_photo_keys(session, world.project, keys),
            'created': await created_photo_keys(session, scope, keys),
            'fields': [await objects.objects_of_video(session, world.project, k) for k in keys],
            'moments': sorted({m.photo_key for m in moments}),
        }


@db
def test_without_a_rule_the_dog_videos_are_listed_and_have_objects(world: Any) -> None:
    got = asyncio.run(_read(world, world.videos))
    assert set(got['with_dog']) == {world.videos[0], world.videos[1]}
    assert got['moments'] == sorted([world.videos[0], world.videos[1]])
    assert [len(f) for f in got['fields']] == [2, 1, 1]


@db
def test_a_hide_rule_on_dog_takes_the_videos_out_of_every_list_search_and_field(world: Any) -> None:
    asyncio.run(_rule(world, 'hide'))
    got = asyncio.run(_read(world, world.videos))
    dogs = {world.videos[0], world.videos[1]}
    assert not dogs & set(got['timeline'])
    assert got['with_dog'] == []
    assert got['visible'] == [world.videos[2]]
    assert got['created'] == [world.videos[2]]
    assert got['moments'] == []
    assert [len(f) for f in got['fields']] == [0, 0, 1], 'a hidden video serves no objects'


@db
def test_a_block_rule_on_dog_leaves_the_lists_and_takes_the_videos_out_of_created_outputs(
    world: Any,
) -> None:
    asyncio.run(_rule(world, 'block'))
    got = asyncio.run(_read(world, world.videos))
    assert set(got['visible']) == set(world.videos)
    assert got['created'] == [world.videos[2]]


@db
def test_a_locked_video_is_listed_nowhere_and_has_no_objects(world: Any) -> None:
    locked = world.videos[2]
    world.sql('UPDATE photo_state SET hidden = true, locked = true WHERE photo_key = %s', locked)
    got = asyncio.run(_read(world, world.videos))
    assert locked not in got['timeline']
    assert locked not in got['visible']
    assert locked not in got['created']
    assert got['fields'][2] == []
    other = asyncio.run(_read(world, [locked]))
    assert other['moments'] == []


@db
def test_the_keys_a_hide_rule_leaves_out_hold_the_dog_videos_once_each(world: Any) -> None:
    """What the counts beside a list subtract: the statement names each video once, however many tracks it has."""
    from sqlalchemy import text

    asyncio.run(_rule(world, 'hide'))

    async def left_out() -> list[int]:
        async with async_session_factory()() as session, project_tx(session, world.project):
            view = await view_filter(session, world.project)
            rows = await session.execute(text(view.left_out), view.params)
            return sorted(r[0] for r in rows)

    assert asyncio.run(left_out()) == sorted([world.videos[0], world.videos[1]])
