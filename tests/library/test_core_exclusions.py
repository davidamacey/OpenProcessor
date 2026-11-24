"""The inference API's searches over the built-in ``core`` library honour its exclusion rules: the
statement each search ran before the rules (the face space with no filter, the word search with
no view) still finds a photo a hide rule covers, and the filter each search runs now does not.

Pending the wave run (``-m db``): they need the test database.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.db.queries.item_filter.registry import FilterSql
from src.db.repos import core_reads as reads
from src.db.session import async_session_factory
from src.domain.embedding_spaces import Target
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.services import core_search
from src.services.embedding_spaces.resolve import embedding_space
from src.services.library import exclusions
from src.services.library.exclusion_filters import view_filter
from src.services.vector_index.search import search_space


pytestmark = pytest.mark.db


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> PeopleWorld:
    return new_people_world(pg)


def _shown(world: PeopleWorld, photo_key: int, words: str) -> None:
    world.sql(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
        'VALUES (%s, %s, 1, now()) ON CONFLICT DO NOTHING',
        photo_key,
        world.project,
    )
    world.sql(
        'INSERT INTO photo_search (photo_key, project_id, doc) '
        "VALUES (%s, %s, to_tsvector('simple', %s)) "
        'ON CONFLICT (photo_key) DO UPDATE SET doc = EXCLUDED.doc',
        photo_key,
        world.project,
        words,
    )


async def _hide_june_first(world: PeopleWorld) -> None:
    request = ExclusionRuleCreate.model_validate(
        {
            'subject_kind': 'date_range',
            'subject': {'from': '2019-06-01', 'to': '2019-06-01'},
            'level': 'hide',
        }
    )
    async with async_session_factory()() as session:
        await exclusions.create_rule(session, world.project, request)


def test_the_core_face_and_word_searches_leave_out_a_hidden_photo(world: PeopleWorld) -> None:
    hidden, kept = world.photo(1), world.photo(2)
    same = look(0)
    faces = put_faces(world, [(same, 1), (same, 2)])
    for key in (hidden, kept):
        _shown(world, key, 'stop sign')
    world.sql(
        "UPDATE photo_state SET taken_local = '2019-06-01 12:00' WHERE photo_key = %s", hidden
    )
    asyncio.run(_hide_june_first(world))

    async def search(session: Any) -> dict[str, Any]:
        view = await view_filter(session, world.project)
        space = await embedding_space(Target.FACE)
        literal = '[' + ','.join(repr(float(x)) for x in same) + ']'

        async def faces_found(flt: FilterSql) -> list[int]:
            found = await search_space(
                session, world.project, space, literal, flt, depth=5, count_missing=False
            )
            return [h.item_key for h in found.hits]

        def words(**view_args: Any) -> Any:
            return reads.ocr_hits(
                session, world.project, 'stop:*', exact=False, min_score=0.0, limit=10, **view_args
            )

        return {
            'faces_before': await faces_found(FilterSql('', {})),
            'faces_now': await faces_found(core_search.face_filter(view)),
            'words_before': [k for k, _s in await words()],
            'words_now': [k for k, _s in await words(view=view.where, view_params=view.params)],
            'total_now': await reads.ocr_total(
                session,
                world.project,
                'stop:*',
                exact=False,
                min_score=0.0,
                cap=100,
                view=view.where,
                view_params=view.params,
            ),
        }

    with world.bound():
        got = world.run(search)
    assert set(got['faces_before']) == set(faces)
    assert got['faces_now'] == [faces[1]]
    assert set(got['words_before']) == {hidden, kept}
    assert (got['words_now'], got['total_now']) == ([kept], 1)
