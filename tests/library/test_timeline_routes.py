"""The slideshow timeline of a memory against a real PostgreSQL (pending the wave run).

A person's edit is one ``memory_timeline_edit`` operation holding one ``memory_timeline_set`` claim: it
survives a rebuild of the generator's rows, is refused on a stale revision (its own, not the entity's)
and when a photo is not eligible, and is undone to the previous timeline. What is served applies the
exclusion rules as they are when it is read, without touching the stored edit, and keeps the motion a
person set on the shots that stay.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any

import pytest
from _timeline_world import hide_words, make_memory, wire_id
from db._library_people_seed import PeopleWorld, new_people_world

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.schemas.curation.library_timeline import MemoryTimeline, MemoryTimelineWrite
from src.services.library import operations, timelines
from src.services.record.human import RevisionConflictError


pytestmark = pytest.mark.db

PHOTOS = [1, 2, 3, 4]


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


@pytest.fixture
def memory(w: PeopleWorld) -> str:
    return make_memory(w, [w.photo(n) for n in PHOTOS])


def _get(w: PeopleWorld, memory: str) -> MemoryTimeline:
    async def go() -> MemoryTimeline:
        async with async_session_factory()() as session:
            return await timelines.get_timeline(session, w.project, memory)

    with w.bound():
        return asyncio.run(go())


def _put(w: PeopleWorld, memory: str, document: dict[str, Any], revision: int) -> MemoryTimeline:
    body = MemoryTimelineWrite.model_validate({'timeline': document, 'expected_revision': revision})
    with w.bound():
        return asyncio.run(timelines.put_timeline(w.project, memory, body))


def _document(served: MemoryTimeline) -> dict[str, Any]:
    return served.timeline.model_dump(mode='json', by_alias=True)


def _edit(document: dict[str, Any], **first_shot: Any) -> dict[str, Any]:
    items = [dict(i) for i in document['items']]
    items[0] |= first_shot
    return {**document, 'items': items}


def _stored(w: PeopleWorld, memory: str) -> tuple[Any, int] | None:
    rows = w.sql(
        'SELECT t.timeline, t.revision FROM memory_timelines t JOIN entities e '
        'ON e.entity_key = t.entity_key WHERE e.entity_id = %s',
        uuid.UUID(memory),
    )
    return (rows[0][0], rows[0][1]) if rows else None


def test_a_memory_with_no_edit_answers_a_built_timeline_at_revision_zero(
    w: PeopleWorld, memory: str
) -> None:
    served = _get(w, memory)
    assert served.revision == 0
    assert served.beats == []
    ids = [wire_id(w, w.photo(n)) for n in PHOTOS]
    assert [i.image_id for i in served.timeline.items] == ids
    assert [i.chapter_title for i in served.timeline.items] == ['Arrival', None, 'Beach', None]
    assert served.timeline.title_card is not None
    assert served.timeline.title_card.title == 'Summer in June'
    assert set(served.preview_urls) == set(ids)
    assert all(
        re.fullmatch(rf'.*/library/photos/{i}/preview\?c=[0-9a-f]{{12}}', u)
        for i, u in served.preview_urls.items()
    )
    assert _stored(w, memory) is None


def test_an_edit_is_stored_at_revision_one_and_survives_a_rebuild_of_the_generators_rows(
    w: PeopleWorld, memory: str
) -> None:
    built = _get(w, memory)
    saved = _put(w, memory, _edit(_document(built), caption='By the sea'), 0)
    assert saved.revision == 1
    assert saved.timeline.items[0].caption == 'By the sea'
    w.sql(
        'UPDATE memory_member_details SET position = -position WHERE entity_key = '
        '(SELECT entity_key FROM entities WHERE entity_id = %s)',
        uuid.UUID(memory),
    )
    again = _get(w, memory)
    assert again.revision == 1
    assert again.timeline == saved.timeline


def test_a_stale_revision_is_refused_against_the_timelines_own_revision(
    w: PeopleWorld, memory: str
) -> None:
    built = _get(w, memory)
    _put(w, memory, _document(built), 0)
    with pytest.raises(RevisionConflictError) as lost:
        _put(w, memory, _document(built), 0)
    assert (lost.value.expected, lost.value.actual) == (0, 1)
    w.sql('UPDATE entity_state SET revision = revision + 7 WHERE name = %s', 'Summer in June')
    assert _put(w, memory, _document(built), 1).revision == 2


def test_a_shot_excluded_after_the_save_is_not_served_and_the_edit_stays_stored(
    w: PeopleWorld, memory: str
) -> None:
    built = _get(w, memory)
    saved = _put(w, memory, _document(built), 0)
    stored = _stored(w, memory)
    hide_words(w, f'photo{w.photo(2)}')
    served = _get(w, memory)
    gone = wire_id(w, w.photo(2))
    assert [i.image_id for i in served.timeline.items] == [
        i.image_id for i in saved.timeline.items if i.image_id != gone
    ]
    assert gone not in served.preview_urls
    assert served.revision == 1
    assert _stored(w, memory) == stored
    assert served.timeline.items[1].start_s == pytest.approx(
        saved.timeline.items[2].start_s - saved.timeline.items[1].duration_s
    )


def test_a_trashed_hidden_or_archived_member_is_not_served(w: PeopleWorld, memory: str) -> None:
    built = _get(w, memory)
    saved = _put(w, memory, _document(built), 0)
    stored = _stored(w, memory)
    w.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', w.photo(2))
    w.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', w.photo(3))
    w.sql('UPDATE photo_state SET archived = true WHERE photo_key = %s', w.photo(4))
    served = _get(w, memory)
    assert [i.image_id for i in served.timeline.items] == [wire_id(w, w.photo(1))]
    assert served.revision == saved.revision == 1
    assert _stored(w, memory) == stored


def test_a_timeline_built_on_read_leaves_out_a_trashed_hidden_or_archived_member(
    w: PeopleWorld, memory: str
) -> None:
    w.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', w.photo(1))
    w.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', w.photo(4))
    w.sql('UPDATE photo_state SET archived = true WHERE photo_key = %s', w.photo(3))
    served = _get(w, memory)
    assert served.revision == 0
    assert [i.image_id for i in served.timeline.items] == [wire_id(w, w.photo(2))]


def test_a_photo_not_processed_yet_is_not_served(w: PeopleWorld, memory: str) -> None:
    w.sql(
        "UPDATE analysis_ledger SET state = 'pending' WHERE photo_key = %s "
        "AND kind = 'face_detector'",
        w.photo(2),
    )
    served = _get(w, memory)
    assert wire_id(w, w.photo(2)) not in [i.image_id for i in served.timeline.items]
    assert len(served.timeline.items) == len(PHOTOS) - 1


@pytest.mark.parametrize('column', ['trashed_at = now()', 'hidden = true', 'archived = true'])
def test_a_put_naming_a_trashed_hidden_or_archived_photo_is_refused_with_422(
    w: PeopleWorld, memory: str, column: str
) -> None:
    built = _get(w, memory)
    w.sql(f'UPDATE photo_state SET {column} WHERE photo_key = %s', w.photo(2))
    with pytest.raises(RequestRejectedError) as refused:
        _put(w, memory, _document(built), 0)
    assert refused.value.status_code == 422
    assert wire_id(w, w.photo(2)) in str(refused.value.detail)
    assert _stored(w, memory) is None


def test_a_put_that_names_an_ineligible_photo_is_refused_with_422(
    w: PeopleWorld, memory: str
) -> None:
    built = _get(w, memory)
    hide_words(w, f'photo{w.photo(3)}')
    with pytest.raises(RequestRejectedError) as refused:
        _put(w, memory, _document(built), 0)
    assert refused.value.status_code == 422
    assert wire_id(w, w.photo(3)) in str(refused.value.detail)
    assert _stored(w, memory) is None


def test_the_timeline_of_a_render_is_the_served_one_for_the_requested_preset(
    w: PeopleWorld, memory: str
) -> None:
    w.sql('UPDATE photo_state SET archived = true WHERE photo_key = %s', w.photo(2))

    async def go() -> tuple[Any, int]:
        async with async_session_factory()() as session:
            return await timelines.timeline_for_render(session, w.project, memory, 'portrait_1080p')

    with w.bound():
        timeline, entity_key = asyncio.run(go())
    assert timeline.preset == 'portrait_1080p'
    assert [s.image_id for s in timeline.items] == [wire_id(w, w.photo(n)) for n in (1, 3, 4)]
    assert (
        entity_key
        == w.sql('SELECT entity_key FROM entities WHERE entity_id = %s', uuid.UUID(memory))[0][0]
    )


def test_a_motion_the_person_set_wins_when_other_shots_are_dropped(
    w: PeopleWorld, memory: str
) -> None:
    built = _get(w, memory)
    document = _document(built)
    mine = {'from': [0.0, 0.0, 0.9, 0.9], 'to': [0.05, 0.05, 0.95, 0.95]}
    items = [dict(i) for i in document['items']]
    items[3]['motion'] = mine
    _put(w, memory, {**document, 'items': items}, 0)
    hide_words(w, f'photo{w.photo(2)}')
    served = _get(w, memory)
    assert served.timeline.items[-1].image_id == wire_id(w, w.photo(4))
    # the rectangles are the person's; the served move is read from them (same-size window: a pan)
    assert served.timeline.items[-1].motion.model_dump(by_alias=True) == {**mine, 'kind': 'pan'}


def test_the_operation_is_listed_and_its_undo_brings_the_previous_timeline_back(
    w: PeopleWorld, memory: str
) -> None:
    built = _get(w, memory)
    first = _put(w, memory, _edit(_document(built), caption='one'), 0)
    _put(w, memory, _edit(_document(built), caption='two'), 1)
    (op_id, kind) = w.sql(
        "SELECT id, kind FROM label_operations WHERE kind = 'memory_timeline_edit' "
        'ORDER BY created_at DESC LIMIT 1'
    )[0]
    assert kind == 'memory_timeline_edit'
    with w.bound():
        undone = asyncio.run(operations.undo_operation(w.project, str(op_id)))
    assert undone.n_media == 1
    back = _get(w, memory)
    assert back.timeline == first.timeline
    assert back.revision == 3


def test_an_unknown_memory_and_an_entity_of_another_kind_are_404(w: PeopleWorld) -> None:
    person = w.person()
    (person_id,) = w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0]
    for wanted in (str(uuid.uuid4()), str(person_id), 'not-an-id'):
        with pytest.raises(RequestRejectedError) as missing:
            _get(w, wanted)
        assert missing.value.status_code == 404
