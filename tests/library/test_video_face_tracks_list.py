"""``GET {L}/videos/{image_id}/face_tracks`` (lane c-facetracks, chapter 14): every face track of one video, a
person or not. The service runs over fakes of its reads (no database); the SQL and the exclusion of a person
run in the database tier (``test_video_exclusion.py``, ``tests/db/test_video_plans.py``), pending the wave run.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.config.project_context import bind_project
from src.core.db_session import get_db
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.db.repos import video_people_reads as people_reads
from src.domain.wire_ids import to_wire
from src.routers.curation import library_video_analysis as routes
from src.schemas.curation.library_video_analysis import MAX_FACE_TRACKS_PER_PAGE
from src.services.curation.list_cursor import CursorError, encode_cursor
from src.services.library.video import face_track_list as service
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
IMAGE_ID = uuid.UUID('8c1d2f4e-6a3b-4e57-9b0c-2d7e5f1a4c33')
PERSON = uuid.UUID('5d0b8a0e-1c0e-4f7e-8d3a-0a4c9a2b7e11')


def _row(
    no: int,
    start: float = 0.0,
    end: float = 1.0,
    *,
    state: str | None = 'assigned',
    person: uuid.UUID | None = PERSON,
) -> people_reads.FaceTrackRow:
    return people_reads.FaceTrackRow(no, start, end, uuid.UUID(int=1000 + no), state, person)


class World:
    """What the service reads; ``asked`` records what it asked the page read for."""

    def __init__(self) -> None:
        self.rows: list[people_reads.FaceTrackRow] = []
        self.video: dict[str, Any] | None = {'photo_key': 501}
        self.kept = [501]
        self.hidden_persons: frozenset[int] = frozenset()
        self.asked: dict[str, Any] = {}
        self.noted = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def video_by_image_id(*_a: Any) -> dict[str, Any] | None:
            return self.video

        async def view_filter(*_a: Any) -> Any:
            return SimpleNamespace(hidden_persons=self.hidden_persons)

        async def keys_kept_by(_s: Any, _v: Any, keys: list[int]) -> list[int]:
            return [k for k in keys if k in self.kept]

        async def page(
            _s: Any, photo_key: int, *, after: int | None, hidden: list[int], limit: int
        ) -> list[people_reads.FaceTrackRow]:
            self.asked = {'photo_key': photo_key, 'after': after, 'hidden': hidden, 'limit': limit}
            return [r for r in self.rows if after is None or r.track_no > after][:limit]

        async def analysis_note(*_a: Any) -> str:
            self.noted += 1
            return 'Waiting for its analysis.'

        monkeypatch.setattr(service.reads, 'video_by_image_id', video_by_image_id)
        monkeypatch.setattr(service.exclusion_filters, 'view_filter', view_filter)
        monkeypatch.setattr(service.exclusion_filters, 'keys_kept_by', keys_kept_by)
        monkeypatch.setattr(service.people_reads, 'face_track_page', page)
        monkeypatch.setattr(service, 'analysis_note', analysis_note)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()
    w.install(monkeypatch)
    return w


def _read(cursor: str | None = None, limit: int = 50) -> Any:
    return asyncio.run(
        service.read_video_face_tracks(
            fake_session(), PROJECT, IMAGE_ID, cursor=cursor, limit=limit
        )
    )


def test_a_track_no_person_holds_is_listed_with_its_exemplar_and_its_state(world: World) -> None:
    world.rows = [
        _row(1, 0.0, 2.0, state='suggested', person=None),
        _row(2, 5.0, 5.0, state=None, person=None),
    ]
    answer = _read()
    assert [(t.track_no, t.start_s, t.end_s, t.person_id, t.state) for t in answer.tracks] == [
        (1, 0.0, 2.0, None, 'suggested'),
        (2, 5.0, 5.0, None, None),
    ]
    assert answer.tracks[0].exemplar_face_id == to_wire(uuid.UUID(int=1001))
    assert answer.image_id == to_wire(IMAGE_ID)
    assert answer.next_cursor is None


def test_a_track_a_person_holds_names_the_person_by_its_public_id(world: World) -> None:
    world.rows = [_row(3, state='confirmed')]
    (track,) = _read().tracks
    assert track.person_id == str(PERSON)
    assert track.state == 'confirmed'


def test_a_person_only_suggested_for_a_track_is_not_named(world: World) -> None:
    world.rows = [_row(3, state='suggested', person=PERSON)]
    (track,) = _read().tracks
    assert track.person_id is None
    assert track.state == 'suggested'


def test_the_persons_a_rule_hides_are_handed_to_the_read_so_their_tracks_are_left_out(
    world: World,
) -> None:
    world.hidden_persons = frozenset({9, 4})
    _read()
    assert world.asked['hidden'] == [4, 9]


def test_a_video_the_view_leaves_out_is_not_found_whatever_its_tracks(world: World) -> None:
    world.rows = [_row(1)]
    world.kept = []
    assert _read() is None


def test_a_video_this_library_does_not_show_is_not_found(world: World) -> None:
    world.video = None
    assert _read() is None


def test_a_page_is_one_more_than_asked_to_know_whether_another_follows(world: World) -> None:
    world.rows = [_row(n) for n in (1, 2, 3, 4, 5)]
    first = _read(limit=2)
    assert [t.track_no for t in first.tracks] == [1, 2]
    assert world.asked['limit'] == 3
    assert first.next_cursor is not None
    second = _read(first.next_cursor, limit=2)
    assert world.asked['after'] == 2
    assert [t.track_no for t in second.tracks] == [3, 4]
    last = _read(second.next_cursor, limit=2)
    assert [t.track_no for t in last.tracks] == [5]
    assert last.next_cursor is None


def test_a_cursor_another_list_served_is_refused(world: World) -> None:
    with pytest.raises(CursorError):
        _read(encode_cursor('people', [3]))
    with pytest.raises(CursorError):
        _read('not a cursor')
    with pytest.raises(CursorError):
        _read(encode_cursor(service.SORT_ID, ['x']))
    with pytest.raises(CursorError):
        _read(encode_cursor(service.SORT_ID, [True]))


def test_a_page_is_never_longer_than_the_bound(world: World) -> None:
    world.rows = [_row(n) for n in range(MAX_FACE_TRACKS_PER_PAGE + 5)]
    answer = _read(limit=MAX_FACE_TRACKS_PER_PAGE)
    assert len(answer.tracks) == MAX_FACE_TRACKS_PER_PAGE
    assert answer.next_cursor is not None


def test_no_track_on_the_first_page_says_where_the_analysis_stands(world: World) -> None:
    assert _read().note == 'Waiting for its analysis.'
    world.rows = [_row(1)]
    assert _read().note == ''


def test_a_later_page_with_no_track_left_asks_for_no_note(world: World) -> None:
    world.rows = [_row(1)]
    assert _read(encode_cursor(service.SORT_ID, [1])).note == ''
    assert world.noted == 0


# --- the route ---------------------------------------------------------------------------------------


@pytest.fixture
def client(world: World, monkeypatch: pytest.MonkeyPatch, library_record: Any) -> TestClient:
    @asynccontextmanager
    async def tx(*_a: Any) -> AsyncIterator[None]:
        yield

    async def bind() -> AsyncIterator[None]:
        with bind_project(library_record):
            yield

    monkeypatch.setattr(routes, 'project_tx', tx)
    monkeypatch.setattr(routes, 'current_project_id', lambda: PROJECT)
    app = FastAPI()
    app.add_exception_handler(RequestRejectedError, request_rejected_response)  # type: ignore[arg-type]
    app.dependency_overrides[get_db] = lambda: None
    app.add_api_route(
        '/videos/{image_id}/face_tracks',
        routes.get_video_face_tracks_route,
        dependencies=[Depends(bind)],
    )
    return TestClient(app)


def test_the_route_serves_a_page_and_the_cursor_that_resumes_it(
    client: TestClient, world: World
) -> None:
    world.rows = [_row(n) for n in (1, 2, 3)]
    first = client.get(f'/videos/{to_wire(IMAGE_ID)}/face_tracks', params={'limit': 2}).json()
    assert [t['track_no'] for t in first['tracks']] == [1, 2]
    second = client.get(
        f'/videos/{to_wire(IMAGE_ID)}/face_tracks',
        params={'limit': 2, 'cursor': first['next_cursor']},
    ).json()
    assert [t['track_no'] for t in second['tracks']] == [3]
    assert second['next_cursor'] is None
    assert set(first['tracks'][0]) == {
        'track_no',
        'start_s',
        'end_s',
        'exemplar_face_id',
        'person_id',
        'state',
    }


def test_the_route_refuses_a_foreign_cursor_an_unknown_video_and_a_page_over_the_bound(
    client: TestClient, world: World
) -> None:
    url = f'/videos/{to_wire(IMAGE_ID)}/face_tracks'
    bad = client.get(url, params={'cursor': 'x'})
    assert (bad.status_code, bad.json()['detail']['error']) == (400, 'cursor_invalid')
    assert client.get(url, params={'limit': MAX_FACE_TRACKS_PER_PAGE + 1}).status_code == 422
    assert client.get(url, params={'limit': 0}).status_code == 422
    world.video = None
    assert client.get(url).status_code == 404
    assert client.get('/videos/not-a-uuid/face_tracks').status_code == 404
