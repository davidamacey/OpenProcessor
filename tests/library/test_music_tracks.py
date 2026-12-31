"""The music of a library: the starter set on first use, an upload with its licence, a delete, the default
track of a memory. The database, the job queue and the store are faked here (the plans of the statements
are in ``tests/db/test_library_advanced_plans.py``); the routes are mounted with their wire models."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any

import pytest
from _route_helpers import api_routes
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.testclient import TestClient

from src.core.disk_space import DISK_GUARD
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.db.repos import music_tracks as tracks
from src.main import app
from src.schemas.curation.library_create import (
    MusicSuggested,
    MusicTrack,
    MusicTracks,
    MusicTrackUpload,
)
from src.services.library import music_tracks as service
from src.services.library.render import music
from src.services.library.scope import require_library
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

PROJECT = uuid.UUID(int=4)
NOW = dt.datetime(2026, 11, 25, tzinfo=dt.UTC)
BASE = '/curation/projects/{project}/library'


class Store:
    """The rooted store on a temporary folder: reserve, commit, delete."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.deleted: list[str] = []

    def reserve_path(self, key: str) -> Path:
        path = self.folder / key
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def local_path_for(self, key: str) -> Path:
        return self.folder / key

    def commit(self, part: str, final: str) -> None:
        (self.folder / part).replace(self.folder / final)

    def delete_prefix(self, key: str) -> int:
        self.deleted.append(key)
        (self.folder / key).unlink(missing_ok=True)
        return 1


class World:
    """What the faked database and queue hold, and what the service did to them."""

    def __init__(self, folder: Path) -> None:
        self.store = Store(folder)
        self.rows: list[tracks.TrackRow] = []
        self.added: list[tracks.NewTrack] = []
        self.jobs: list[dict[str, Any]] = []
        self.deleted_keys: list[int] = []
        self.room = True
        self.broker_up = True
        #: tracks whose analysis job is queued or running (the kind's exclusive scope)
        self.active: set[str] = set()

    def row(self, key: int, **fields: Any) -> tracks.TrackRow:
        values: dict[str, Any] = {
            'music_track_key': key,
            'track_id': uuid.UUID(int=key),
            'title': f'Track {key}',
            'artist': 'A',
            'mood': None,
            'licence': 'own',
            'licence_url': 'https://example.org',
            'attribution': None,
            'storage_key': f'projects/home/library/music/{key}.mp3',
            'duration_s': 100.0,
            'bpm': 100.0,
            'beats_key': f'projects/home/library/music/{key}.beats.json',
            'analysed_at': NOW,
            'analysis_attempted_at': None,
        }
        return tracks.TrackRow(**{**values, **fields})


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    state = World(tmp_path)

    async def list_all(_s: Any, _p: Any) -> list[tracks.TrackRow]:
        return state.rows

    async def add_missing(_s: Any, _p: Any, wanted: list[tracks.NewTrack]) -> None:
        have = {r.storage_key for r in state.rows}
        for new in wanted:
            if new.storage_key not in have:
                state.added.append(new)
                state.rows.append(
                    state.row(
                        100 + len(state.rows),
                        track_id=new.track_id,
                        mood=new.mood,
                        storage_key=new.storage_key,
                        duration_s=new.duration_s,
                        analysed_at=None,
                        beats_key=None,
                        bpm=None,
                    )
                )

    async def get(_s: Any, _p: Any, track_id: uuid.UUID) -> tracks.TrackRow | None:
        return next((r for r in state.rows if r.track_id == track_id), None)

    async def delete(_s: Any, key: int) -> None:
        state.deleted_keys.append(key)

    async def add_if_room(rows: Any, _p: Any, new: tracks.NewTrack) -> bool:
        if state.room:
            state.added.append(new)
            state.rows.append(
                state.row(
                    100 + len(state.rows),
                    track_id=new.track_id,
                    storage_key=new.storage_key,
                    analysed_at=None,
                    beats_key=None,
                    bpm=None,
                )
            )
        return state.room

    async def mark_analysis_attempted(_s: Any, _p: Any, track_id: uuid.UUID) -> None:
        state.rows = [
            dataclasses.replace(r, analysis_attempted_at=NOW) if r.track_id == track_id else r
            for r in state.rows
        ]

    async def start_job(
        _session: Any,
        kind: str,
        _project: Any,
        *,
        params: dict[str, Any],
        with_rows: Any = None,
        **_k: Any,
    ) -> None:
        track = params['track_id']
        if track in state.active:
            raise RequestRejectedError(409, {'error': 'job_busy'})
        if with_rows is not None:
            await with_rows(None, SimpleNamespace(id=uuid.uuid4()))
        if not state.broker_up:
            raise RequestRejectedError(503, {'error': 'queue_unavailable'})
        state.active.add(track)
        state.jobs.append({'kind': kind, **params})

    monkeypatch.setattr(tracks, 'list_all', list_all)
    monkeypatch.setattr(tracks, 'add_missing', add_missing)
    monkeypatch.setattr(tracks, 'get', get)
    monkeypatch.setattr(tracks, 'delete', delete)
    monkeypatch.setattr(tracks, 'add_if_room', add_if_room)
    monkeypatch.setattr(tracks, 'mark_analysis_attempted', mark_analysis_attempted)
    monkeypatch.setattr(service, 'start_job', start_job)
    monkeypatch.setattr(service, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(
        service, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(slug='home'))
    )
    monkeypatch.setattr(service, '_store', lambda: state.store)
    return state


def _fields(**changed: Any) -> MusicTrackUpload:
    values: dict[str, Any] = {
        'title': 'Dawn',
        'artist': 'A. Artist',
        'licence': 'own',
        'licence_url': 'https://example.org/own',
    }
    return MusicTrackUpload.model_validate({**values, **changed})


async def _chunks(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


def _upload(state: World, fields: MusicTrackUpload, name: str | None, *parts: bytes) -> MusicTrack:
    return asyncio.run(
        service.upload(fake_session(), PROJECT, fields, filename=name, stream=_chunks(*parts))
    )


def _refused(call: Any) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as caught:
        call()
    return caught.value


# --- the starter set ------------------------------------------------------------------------------


def test_the_first_list_adds_the_starter_set_with_its_licence_and_mood_and_starts_nothing(
    world: World,
) -> None:
    listed = asyncio.run(service.list_tracks(fake_session(), PROJECT))
    assert len(world.added) == len(music.starter_tracks()) >= 6
    assert {t.mood for t in world.added} == {'calm', 'warm', 'upbeat'}
    assert all(
        t.licence == 'cc0' and t.storage_key.startswith('projects/home/library/music/starter-')
        for t in world.added
    )
    assert all(t.duration_s > 0 for t in world.added)
    assert [t.analysed for t in listed.tracks] == [False] * len(world.added)
    assert world.jobs == []


def test_a_second_list_adds_nothing(world: World) -> None:
    asyncio.run(service.list_tracks(fake_session(), PROJECT))
    count = len(world.added)
    asyncio.run(service.list_tracks(fake_session(), PROJECT))
    assert len(world.added) == count


# --- the default track ----------------------------------------------------------------------------


def test_the_default_track_is_an_analysed_one_of_the_memorys_mood_closest_in_length(
    world: World,
) -> None:
    world.rows = [
        world.row(1, mood='calm', duration_s=300.0),
        world.row(2, mood='calm', duration_s=70.0),
        world.row(3, mood='upbeat', duration_s=60.0),
        world.row(4, mood='calm', duration_s=60.0, analysed_at=None, beats_key=None),
    ]
    picked = asyncio.run(service.pick_for(fake_session(), PROJECT, 'calm', 60.0))
    assert picked is not None
    assert picked.music_track_key == 2
    assert {j['kind'] for j in world.jobs} == {service.ANALYSE_KIND}


def test_a_library_with_no_analysed_track_has_no_default_and_queues_the_starter_analysis(
    world: World,
) -> None:
    assert asyncio.run(service.pick_for(fake_session(), PROJECT, 'warm', 30.0)) is None
    assert len(world.jobs) == len(music.starter_tracks())
    assert len({j['track_id'] for j in world.jobs}) == len(world.jobs)


def test_a_track_of_another_mood_is_never_the_default(world: World) -> None:
    world.rows = [world.row(1, mood='upbeat')]
    assert asyncio.run(service.pick_for(fake_session(), PROJECT, 'calm', 60.0)) is None


# --- an upload ------------------------------------------------------------------------------------


def test_an_upload_stores_the_file_inserts_the_row_and_queues_its_analysis(world: World) -> None:
    served = _upload(world, _fields(mood='calm'), 'My Song.MP3', b'abc', b'def')
    [added] = world.added
    assert served.track_id == str(added.track_id)
    assert (served.analysed, served.bpm, served.mood) == (False, None, 'calm')
    assert added.storage_key == f'projects/home/library/music/{added.track_id}.mp3'
    assert (world.store.folder / added.storage_key).read_bytes() == b'abcdef'
    assert world.jobs == [{'kind': service.ANALYSE_KIND, 'track_id': str(added.track_id)}]
    assert not (world.store.folder / f'{added.storage_key}.part').exists()


@pytest.mark.parametrize(
    ('fields', 'name', 'why'),
    [
        ({'licence': 'gpl'}, 'a.mp3', 'licence'),
        ({'licence': 'cc_by'}, 'a.mp3', 'attribution'),
        ({'licence': 'cc_by', 'attribution': '  '}, 'a.mp3', 'attribution'),
        ({}, 'a.exe', 'audio'),
        ({}, None, 'audio'),
    ],
)
def test_an_upload_the_library_refuses_is_422_and_leaves_no_file(
    world: World, fields: dict[str, Any], name: str | None, why: str
) -> None:
    refused = _refused(lambda: _upload(world, _fields(**fields), name, b'abc'))
    assert refused.status_code == 422
    assert why in str(refused.detail)
    assert world.added == []
    assert world.jobs == []
    assert list(world.store.folder.rglob('*.*')) == []


def test_a_cc_by_track_with_its_attribution_is_accepted(world: World) -> None:
    _upload(
        world, _fields(licence='cc_by', attribution='Dawn by A. Artist, CC BY 4.0'), 'a.flac', b'x'
    )
    assert world.added[0].attribution == 'Dawn by A. Artist, CC BY 4.0'


def test_a_file_past_the_bound_is_413_and_removed(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, 'MUSIC_MAX_BYTES', 5)
    refused = _refused(lambda: _upload(world, _fields(), 'a.mp3', b'abc', b'def'))
    assert refused.status_code == 413
    assert list(world.store.folder.rglob('*.*')) == []
    assert world.added == []
    assert world.jobs == []


def test_an_empty_file_is_422(world: World) -> None:
    refused = _refused(lambda: _upload(world, _fields(), 'a.mp3'))
    assert refused.status_code == 422


def test_a_full_library_is_409_and_the_file_is_removed(world: World) -> None:
    world.room = False
    refused = _refused(lambda: _upload(world, _fields(), 'a.mp3', b'abc'))
    assert refused.status_code == 409
    assert list(world.store.folder.rglob('*.*')) == []


# --- slideshow videos off: nothing consumes the analysis ------------------------------------------

OFF_WORDS = 'run the installer again with --tiers core,cropwright,render'


@pytest.fixture
def render_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TIERS', 'core,cropwright')


@pytest.mark.usefixtures('render_off')
def test_an_upload_with_slideshows_off_is_stored_queues_no_analysis_and_says_why(
    world: World,
) -> None:
    served = _upload(world, _fields(), 'a.mp3', b'abc')
    [added] = world.added
    assert (world.store.folder / added.storage_key).read_bytes() == b'abc'
    assert served.analysed is False
    assert served.analysis_off is not None
    assert OFF_WORDS in served.analysis_off
    assert world.jobs == []


@pytest.mark.usefixtures('render_off')
def test_a_full_library_with_slideshows_off_is_still_409_and_keeps_no_file(world: World) -> None:
    world.room = False
    refused = _refused(lambda: _upload(world, _fields(), 'a.mp3', b'abc'))
    assert refused.status_code == 409
    assert list(world.store.folder.rglob('*.*')) == []


@pytest.mark.usefixtures('render_off')
def test_with_slideshows_off_the_starter_tracks_are_listed_with_why_and_never_queued(
    world: World,
) -> None:
    assert asyncio.run(service.pick_for(fake_session(), PROJECT, 'warm', 30.0)) is None
    listed = asyncio.run(service.list_tracks(fake_session(), PROJECT))
    assert listed.tracks
    assert all(t.analysis_off and OFF_WORDS in t.analysis_off for t in listed.tracks)
    assert world.jobs == []


@pytest.mark.usefixtures('render_off')
def test_an_analysed_track_says_nothing_about_slideshows_being_off(world: World) -> None:
    world.rows = [world.row(1)]
    listed = asyncio.run(service.list_tracks(fake_session(), PROJECT)).tracks[0]
    assert (listed.analysed, listed.analysis_off) == (True, None)


@pytest.mark.usefixtures('render_off')
def test_an_unfetched_starter_track_is_not_promised_when_nothing_would_fetch_it(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = music.music_key('home', music.starter_tracks()[0].file_name)
    row = world.row(8, storage_key=key, analysed_at=None, beats_key=None)
    world.rows = [row]
    got = _audio_client(world, monkeypatch).get(f'/audio/{row.track_id}')
    assert got.status_code == 409
    assert got.json()['detail']['error'] == 'feature_off'
    assert OFF_WORDS in got.json()['detail']['message']
    assert world.jobs == []


def _queued_for(world: World, track_id: str) -> int:
    return sum(1 for j in world.jobs if j['track_id'] == track_id)


def test_a_track_uploaded_while_slideshows_were_off_is_analysed_once_they_are_on(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_TIERS', 'core,cropwright')
    served = _upload(world, _fields(), 'a.mp3', b'abc')
    monkeypatch.setenv('OP_TIERS', 'core,cropwright,render')
    asyncio.run(service.list_tracks(fake_session(), PROJECT))
    assert _queued_for(world, served.track_id) == 1
    asyncio.run(service.list_tracks(fake_session(), PROJECT))
    asyncio.run(service.pick_for(fake_session(), PROJECT, 'calm', 60.0))
    assert _queued_for(world, served.track_id) == 1


def _listed(world: World) -> MusicTracks:
    return asyncio.run(service.list_tracks(fake_session(), PROJECT))


def _uploaded_while_off(world: World, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv('OP_TIERS', 'core,cropwright')
    served = _upload(world, _fields(), 'a.mp3', b'abc')
    monkeypatch.setenv('OP_TIERS', 'core,cropwright,render')
    return served.track_id


def test_with_the_broker_down_the_list_still_serves_and_the_next_one_queues_the_upload(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = _uploaded_while_off(world, monkeypatch)
    world.broker_up = False
    assert [t.track_id for t in _listed(world).tracks].count(track) == 1
    world.broker_up = True
    _listed(world)
    assert _queued_for(world, track) == 1


def test_an_upload_with_the_broker_down_keeps_the_track_and_its_file_and_is_queued_later(
    world: World,
) -> None:
    world.broker_up = False
    served = _upload(world, _fields(), 'a.mp3', b'abc')
    [added] = world.added
    assert (world.store.folder / added.storage_key).read_bytes() == b'abc'
    world.broker_up = True
    _listed(world)
    assert _queued_for(world, served.track_id) == 1


def test_a_track_whose_analysis_never_ran_is_queued_again(world: World) -> None:
    served = _upload(world, _fields(), 'a.mp3', b'abc')
    _listed(world)
    assert _queued_for(world, served.track_id) == 1  # still queued: job_busy
    world.active.clear()  # it waited too long and failed without running
    _listed(world)
    assert _queued_for(world, served.track_id) == 2


def test_an_upload_whose_analysis_ran_and_failed_is_not_queued_again(world: World) -> None:
    served = _upload(world, _fields(), 'a.mp3', b'abc')
    world.active.clear()
    world.rows = [dataclasses.replace(r, analysis_attempted_at=NOW) for r in world.rows]
    _listed(world)
    asyncio.run(service.pick_for(fake_session(), PROJECT, 'calm', 60.0))
    assert _queued_for(world, served.track_id) == 1


def test_a_list_queues_the_waiting_uploads_in_bounded_batches(world: World) -> None:
    world.rows = [world.row(n, analysed_at=None, beats_key=None, bpm=None) for n in range(1, 51)]
    _listed(world)
    waiting = {str(r.track_id) for r in world.rows[:50]}
    assert len([j for j in world.jobs if j['track_id'] in waiting]) == 20


# --- a delete -------------------------------------------------------------------------------------


def test_a_delete_removes_the_row_the_file_and_the_beats_file(world: World) -> None:
    world.rows = [world.row(7)]
    asyncio.run(service.delete_track(fake_session(), PROJECT, str(uuid.UUID(int=7))))
    assert world.deleted_keys == [7]
    assert world.store.deleted == [
        'projects/home/library/music/7.mp3',
        'projects/home/library/music/7.beats.json',
    ]


def test_a_starter_track_is_not_deleted(world: World) -> None:
    starter = music.starter_tracks()[0]
    world.rows = [world.row(8, storage_key=music.music_key('home', starter.file_name))]
    refused = _refused(
        lambda: asyncio.run(service.delete_track(fake_session(), PROJECT, str(uuid.UUID(int=8))))
    )
    assert refused.status_code == 409
    assert world.deleted_keys == []


@pytest.mark.parametrize('track_id', ['nope', str(uuid.UUID(int=99))])
def test_a_track_the_library_does_not_hold_is_404(world: World, track_id: str) -> None:
    refused = _refused(lambda: asyncio.run(service.delete_track(fake_session(), PROJECT, track_id)))
    assert refused.status_code == 404


# --- the audio -----------------------------------------------------------------------------------

AUDIO = bytes(range(256)) * 4


def _audio_client(world: World, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The handler of ``GET {L}/music/{track_id}/audio`` on a bare app, over the faked store."""
    from src.routers.curation import library_create

    monkeypatch.setattr(library_create, 'current_project_id', lambda: PROJECT)
    probe = FastAPI()
    probe.exception_handler(RequestRejectedError)(request_rejected_response)

    @probe.get('/audio/{track_id}')
    async def audio(track_id: str) -> Any:
        return await library_create.get_music_audio(fake_session(), track_id)

    return TestClient(probe)


def _stored(world: World, key: int, **fields: Any) -> uuid.UUID:
    row = world.row(key, **fields)
    world.rows.append(row)
    path = world.store.folder / row.storage_key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(AUDIO)
    return row.track_id


def test_the_audio_is_served_whole_with_its_type_and_says_it_takes_ranges(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = _stored(world, 7)
    got = _audio_client(world, monkeypatch).get(f'/audio/{track}')
    assert got.status_code == 200
    assert got.content == AUDIO
    assert got.headers['content-type'] == 'audio/mpeg'
    assert got.headers['accept-ranges'] == 'bytes'


def test_a_range_request_is_206_with_the_right_content_range(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = _stored(world, 7)
    got = _audio_client(world, monkeypatch).get(f'/audio/{track}', headers={'Range': 'bytes=10-19'})
    assert got.status_code == 206
    assert got.content == AUDIO[10:20]
    assert got.headers['content-range'] == f'bytes 10-19/{len(AUDIO)}'


def test_a_range_past_the_end_is_416(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    track = _stored(world, 7)
    got = _audio_client(world, monkeypatch).get(
        f'/audio/{track}', headers={'Range': f'bytes={len(AUDIO) + 5}-'}
    )
    assert got.status_code == 416


def test_a_track_the_library_does_not_hold_has_no_audio(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _audio_client(world, monkeypatch)
    assert client.get(f'/audio/{uuid.UUID(int=99)}').status_code == 404
    assert client.get('/audio/nope').status_code == 404


def test_a_track_of_another_library_has_no_audio(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row lookup is by the bound library, so another library's track id finds nothing."""
    track = _stored(world, 7)
    world.rows = []
    assert _audio_client(world, monkeypatch).get(f'/audio/{track}').status_code == 404


def test_a_starter_track_is_served_once_fetched_and_queues_its_fetch_before(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    starter = music.starter_tracks()[0]
    key = music.music_key('home', starter.file_name)
    row = world.row(8, storage_key=key, analysed_at=None, beats_key=None)
    world.rows = [row]
    client = _audio_client(world, monkeypatch)
    waiting = client.get(f'/audio/{row.track_id}')
    assert waiting.status_code == 409
    assert waiting.json()['detail']['error'] == 'playable_not_ready'
    assert {(j['kind'], j['track_id']) for j in world.jobs} >= {
        (service.ANALYSE_KIND, str(row.track_id))
    }
    (world.store.folder / key).parent.mkdir(parents=True, exist_ok=True)
    (world.store.folder / key).write_bytes(AUDIO)
    assert client.get(f'/audio/{row.track_id}').status_code == 200


def test_a_missing_file_of_an_uploaded_track_is_404(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = world.row(9)
    world.rows = [row]
    assert _audio_client(world, monkeypatch).get(f'/audio/{row.track_id}').status_code == 404


# --- the routes -----------------------------------------------------------------------------------


def _route(path: str, method: str) -> Any:
    found = [
        ctx.original_route
        for ctx in api_routes(app)
        if ctx.path == f'{BASE}{path}' and method in ctx.original_route.methods
    ]
    assert len(found) == 1, (path, method)
    return found[0]


@pytest.mark.parametrize(
    ('path', 'method', 'model', 'status'),
    [
        ('/music', 'GET', MusicTracks, 200),
        ('/music', 'POST', MusicTrack, 201),
        ('/music/{track_id}/audio', 'GET', None, 200),
        ('/music/{track_id}', 'DELETE', None, 204),
        ('/memories/{memory_id}/music/suggested', 'GET', MusicSuggested, 200),
    ],
)
def test_the_music_routes_are_mounted_with_their_wire_models_and_need_a_library(
    path: str, method: str, model: Any, status: int
) -> None:
    route = _route(path, method)
    assert route.response_model is model
    assert route.status_code in (None, status)
    assert [d.call for d in route.dependant.dependencies if d.call is require_library]


def test_the_upload_route_is_guarded_by_free_disk_space_and_takes_a_form() -> None:
    route = _route('/music', 'POST')
    assert [d.call for d in route.dependant.dependencies if d.call is DISK_GUARD.dependency]
    assert {p.name for p in route.dependant.body_params} >= {'file', 'fields'}


def test_a_multipart_upload_with_a_file_and_the_form_fields_is_accepted_and_an_unknown_field_is_not() -> (
    None
):
    """The route's own signature (a file part and a form model) on a bare app: FastAPI hands the form
    model every part, so the model itself must let the file part pass."""
    probe = FastAPI()

    @probe.post('/music')
    async def upload(
        file: Annotated[UploadFile, File()], fields: Annotated[MusicTrackUpload, Form()]
    ) -> dict[str, str | None]:
        return {'filename': file.filename, 'title': fields.title}

    form = {
        'title': 'Dawn',
        'artist': 'A. Artist',
        'licence': 'cc0',
        'licence_url': 'https://example.org/cc0',
    }
    part = {'file': ('dawn.mp3', b'ID3', 'audio/mpeg')}
    client = TestClient(probe)

    ok = client.post('/music', files=part, data=form)
    assert (ok.status_code, ok.json()) == (200, {'filename': 'dawn.mp3', 'title': 'Dawn'})
    extra = client.post('/music', files=part, data={**form, 'loudness': '11'})
    assert extra.status_code == 422
    assert [e['loc'] for e in extra.json()['detail']] == [['body', 'loudness']]
