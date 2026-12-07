"""The inference API's searches over the built-in ``core`` library honour its exclusion rules: the
statement each search ran before the rules (the face space with no filter, the word search with
no view) still finds a photo a hide rule covers, and the filter each search runs now does not.

Pending the wave run (``-m db``): they need the test database.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest
from _exclusion_worlds import _hide_june_first, _shown
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.registry import FilterSql
from src.db.repos import core_reads as reads
from src.db.session import async_session_factory
from src.domain.embedding_spaces import Target
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.services import core_people, core_search
from src.services.embedding_spaces.resolve import embedding_space
from src.services.library import exclusions
from src.services.library.exclusion_filters import view_filter
from src.services.vector_index.search import search_space


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.db


@pytest.fixture
def world(
    pg: Any, bound_async_engine: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> PeopleWorld:
    # The core person routes read the stored face crops: an empty store holds none.
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path}')
    return new_people_world(pg)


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
                session,
                world.project,
                'stop:*',
                exact=False,
                min_score=0.0,
                limit=10,
                plates=True,
                **view_args,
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
                plates=True,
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


def _person_on_two_photos(world: PeopleWorld) -> tuple[int, list[int]]:
    """A person (photo count 2) owning a face on photo 1 (the cover, taken on the first of June
    2019) and one on photo 2 (undated)."""
    person = world.person()
    faces = put_faces(world, [(look(0), 1), (look(0), 2)])
    for face in faces:
        world.assign(face, person)
    for n in (1, 2):
        _shown(world, world.photo(n), 'a face')
    world.sql(
        "UPDATE photo_state SET taken_local = '2019-06-01 12:00' WHERE photo_key = %s",
        world.photo(1),
    )
    world.sql(
        'UPDATE entity_state SET member_count = 2, cover_photo_key = %s WHERE entity_key = %s',
        world.photo(1),
        person,
    )
    return person, faces


def _wire(world: PeopleWorld, person: int) -> str:
    return str(world.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0][0])


def test_the_core_persons_routes_count_and_serve_only_the_faces_in_view(
    world: PeopleWorld,
) -> None:
    person, faces = _person_on_two_photos(world)
    asyncio.run(_hide_june_first(world))
    person_id = _wire(world, person)
    with world.bound():
        detail = world.run(lambda s: core_people.person_detail(s, person_id))
        listed = world.run(lambda s: core_people.list_persons(s, 10))
    kept_face = world.sql('SELECT face_id FROM faces WHERE face_key = %s', faces[1])[0][0]
    assert detail.face_count == 1
    assert [f.face_id for f in detail.faces] == [kept_face.hex]
    [row] = [r for r in listed if r.person_id == person_id]
    assert row.face_count == 1
    assert (row.reference_face_id, row.reference_thumbnail) == (None, None)  # its photo is hidden


def test_a_person_a_hide_rule_names_is_not_found_on_the_core_route(world: PeopleWorld) -> None:
    person, _faces = _person_on_two_photos(world)
    person_id = _wire(world, person)
    request = ExclusionRuleCreate.model_validate(
        {'subject_kind': 'person', 'subject': {'person_id': person_id}, 'level': 'hide'}
    )

    async def hide() -> None:
        async with async_session_factory()() as session:
            await exclusions.create_rule(session, world.project, request)

    asyncio.run(hide())
    with world.bound(), pytest.raises(RequestRejectedError) as raised:
        world.run(lambda s: core_people.person_detail(s, person_id))
    assert raised.value.status_code == 404
    with world.bound():
        assert person_id not in [
            r.person_id for r in world.run(lambda s: core_people.list_persons(s, 10))
        ]
