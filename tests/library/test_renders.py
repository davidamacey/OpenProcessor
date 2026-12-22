"""The render routes' service: start a render with its default music and credit, read it as the rules stand
now, and serve its file only while no photo of it is ineligible. The database, the job queue and the store
are faked (the plans are in ``tests/db/test_library_advanced_plans.py``)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _route_helpers import api_routes

from src.core.exceptions import RequestRejectedError
from src.db.repos import music_tracks, renders as repo
from src.domain.memory_timeline import EndCard, Motion, Music, Shot, Timeline
from src.main import app
from src.schemas.curation.library_create import MemoryRenders, Render, RenderRequest, RenderStarted
from src.services.library import renders as service
from src.services.library.scope import require_library
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=8)
MEMORY = str(uuid.UUID(int=77))
RENDER = uuid.UUID(int=55)
NOW = dt.datetime(2026, 11, 25, 9, 0, tzinfo=dt.UTC)
BASE = '/curation/projects/{project}/library'


def _shot(image_id: str, start: float) -> Shot:
    whole = (0.0, 0.0, 1.0, 1.0)
    return Shot(image_id, start, 2.4, 'cut', 0.0, Motion(whole, whole), None, None)


def _timeline(music: Music | None = None, end: EndCard | None = None) -> Timeline:
    return Timeline(
        preset='landscape_1080p',
        fps=30,
        music=music,
        title_card=None,
        items=(_shot('a', 0.0), _shot('b', 2.4)),
        end_card=end,
    )


def _track(
    key: int, licence: str = 'cc_by', attribution: str | None = None
) -> music_tracks.TrackRow:
    return music_tracks.TrackRow(
        key, uuid.UUID(int=key), 'Dawn', 'A. Artist', 'calm', licence, 'https://x', attribution,
        f'projects/home/library/music/{key}.mp3', 60.0, 100.0, None, NOW, NOW,
    )  # fmt: skip


class World:
    def __init__(self) -> None:
        self.timeline = _timeline()
        self.picked: tuple[str | None, float] | None = None
        self.asked_length: str | None = None
        self.default_track: music_tracks.TrackRow | None = None
        self.known: dict[uuid.UUID, music_tracks.TrackRow] = {}
        self.inserted: dict[str, Any] = {}
        self.jobs: list[tuple[str, dict[str, Any]]] = []
        self.view: repo.RenderView | None = None
        self.memory_known = True
        self.made: list[repo.MemoryRender] = []
        self.stale_keys: set[int] = set()
        self.sweep_busy = False


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> World:
    state = World()

    async def timeline_for_render(
        _s: Any, _p: Any, _memory: str, preset: str, length: str | None
    ) -> tuple[Timeline, int]:
        assert preset == 'portrait_1080p'
        state.asked_length = length
        return state.timeline, 11

    async def memory_row(*_a: Any) -> Any:
        return SimpleNamespace(mood='calm', entity_key=11) if state.memory_known else None

    async def pick_for(_s: Any, _p: Any, mood: str | None, length_s: float) -> Any:
        state.picked = (mood, length_s)
        return state.default_track

    async def get(_s: Any, _p: Any, track: uuid.UUID) -> Any:
        return state.known.get(track)

    async def insert_queued(_s: Any, _p: Any, **fields: Any) -> None:
        state.inserted = fields

    async def held(_s: Any, keys: list[int]) -> list[int]:
        return list(keys)  # the memory is still there (the race is tests/db/test_memory_cleanup.py)

    async def start_job(
        _s: Any,
        kind: str,
        _p: Any,
        *,
        params: dict[str, Any] | None = None,
        with_rows: Any = None,
        **_k: Any,
    ) -> Any:
        if kind == service.SWEEP_KIND and state.sweep_busy:
            raise RequestRejectedError(409, {'error': 'job_busy', 'message': 'busy'})
        state.jobs.append((kind, params or {}))
        job = SimpleNamespace(id=uuid.UUID(int=900))
        if with_rows is not None:
            await with_rows(None, job)
        return SimpleNamespace(job=job, created=True)

    async def view(*_a: Any) -> repo.RenderView | None:
        return state.view

    async def of_memory(_s: Any, _p: Any, memory: int, limit: int) -> list[repo.MemoryRender]:
        assert memory == 11
        return state.made[:limit]

    async def eligibility(*_a: Any) -> Any:
        return 'rules'

    async def stale_render_keys(_s: Any, _p: Any, e: Any, found: Any) -> set[int]:
        assert e == 'rules'
        return {f.render_key for f in found if f.render_key in state.stale_keys}

    monkeypatch.setattr(service.timelines, 'timeline_for_render', timeline_for_render)
    monkeypatch.setattr(service, 'served_row', memory_row)
    monkeypatch.setattr(service.music_service, 'pick_for', pick_for)
    monkeypatch.setattr(service.music_tracks, 'get', get)
    monkeypatch.setattr(service.renders, 'insert_queued', insert_queued)
    monkeypatch.setattr(service, 'lock_entities', held)
    monkeypatch.setattr(service.renders, 'view', view)
    monkeypatch.setattr(service.renders, 'of_memory', of_memory)
    monkeypatch.setattr(service, 'start_job', start_job)
    monkeypatch.setattr(service, 'eligibility', eligibility)
    monkeypatch.setattr(service.stale, 'stale_render_keys', stale_render_keys)
    monkeypatch.setattr(service, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(service, 'async_session_factory', lambda: lambda: contextlib.nullcontext())
    monkeypatch.setattr(service, 'project_api_base', lambda: '/api')
    monkeypatch.setattr(service, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(
        service,
        'build_rooted_store',
        lambda _paths: SimpleNamespace(local_path_for=lambda key: tmp_path / key),
    )
    return state


def _start(length: str | None = None) -> RenderStarted:
    body = RenderRequest.model_validate({'preset': 'portrait_1080p', 'length': length})
    return asyncio.run(service.start(fake_session(), PROJECT, MEMORY, body))


def _frozen(world: World) -> dict[str, Any]:
    return json.loads(world.inserted['timeline'])


# --- start ----------------------------------------------------------------------------------------


def test_a_render_with_no_track_gets_the_default_track_and_its_credit_on_the_end_card(
    world: World,
) -> None:
    world.default_track = _track(5)
    started = _start()
    document = _frozen(world)
    assert document['music']['track_id'] == str(uuid.UUID(int=5))
    assert document['end_card']['lines'] == ['Music: Dawn by A. Artist, cc_by']
    assert world.picked is not None
    assert world.picked[0] == 'calm'
    assert world.picked[1] == pytest.approx(4.8)
    assert world.inserted['music_track_key'] == 5
    assert world.inserted['n_photos'] == 2
    assert world.inserted['preset'] == 'portrait_1080p'
    assert world.inserted['memory_entity_key'] == 11
    assert world.inserted['job_id'] == uuid.UUID(int=900)
    assert world.jobs == [(service.RENDER_KIND, {'render_id': started.render_id})]
    assert started.job_id == str(uuid.UUID(int=900))
    assert world.inserted['render_id'] == uuid.UUID(started.render_id)


def test_the_requested_length_stands_in_for_the_timelines_when_the_track_is_picked(
    world: World,
) -> None:
    world.default_track = _track(5)
    _start('long')
    assert world.picked == ('calm', 120.0)


def test_the_requested_length_reaches_the_timeline_the_track_is_picked_for(world: World) -> None:
    _start('short')
    assert world.asked_length == 'short'


def test_a_public_domain_track_puts_no_credit_on_the_end_card(world: World) -> None:
    world.default_track = _track(5, licence='public_domain')
    _start()
    assert _frozen(world)['end_card'] is None


def test_an_attribution_the_uploader_wrote_is_the_credit(world: World) -> None:
    world.default_track = _track(5, attribution='Dawn by A. Artist (CC BY 4.0)')
    _start()
    assert _frozen(world)['end_card']['lines'] == ['Dawn by A. Artist (CC BY 4.0)']


def test_a_library_with_no_analysed_track_renders_silently(world: World) -> None:
    _start()
    assert _frozen(world)['music'] is None
    assert world.inserted['music_track_key'] is None


def test_the_track_a_person_chose_is_kept_and_not_picked_again(world: World) -> None:
    chosen = _track(7, licence='cc_by')
    world.known[chosen.track_id] = chosen
    world.timeline = _timeline(Music(str(chosen.track_id), 4.0, -6.0, 0.5, 1.0))
    _start()
    assert world.picked is None
    assert _frozen(world)['music']['start_s'] == 4.0
    assert _frozen(world)['music']['gain_db'] == -6.0
    assert world.inserted['music_track_key'] == 7
    assert _frozen(world)['end_card']['lines'] == ['Music: Dawn by A. Artist, cc_by']


def test_a_memory_with_no_photo_left_is_422_and_queues_nothing(world: World) -> None:
    world.timeline = Timeline('landscape_1080p', 30, None, None, (), None)
    with pytest.raises(RequestRejectedError) as refused:
        _start()
    assert refused.value.status_code == 422
    assert world.jobs == []
    assert world.inserted == {}


@pytest.mark.parametrize(
    ('env', 'value', 'words'),
    [
        (
            'OP_TIERS',
            'core,cropwright',
            'run the installer again with --tiers core,cropwright,render',
        ),
        ('OP_FOOTPRINT', 'tiny', 'Slideshow videos are off on the tiny footprint'),
    ],
)
def test_a_render_no_worker_would_run_is_refused_and_queues_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch, env: str, value: str, words: str
) -> None:
    monkeypatch.setenv(env, value)
    with pytest.raises(RequestRejectedError) as refused:
        _start()
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'feature_off'
    assert words in refused.value.detail['message']
    assert world.jobs == []
    assert world.inserted == {}


# --- read -----------------------------------------------------------------------------------------


def _view(**changed: Any) -> repo.RenderView:
    values: dict[str, Any] = {
        'render_key': 3,
        'status': 'done',
        'n_photos': 4,
        'output_key': 'projects/home/library/renders/x.mp4',
        'file_deleted_at': None,
        'duration_s': 62.0,
        'size_bytes': 1000,
        'created_at': NOW,
        'encoder': 'cpu',
    }
    return repo.RenderView(**{**values, **changed})


def _get() -> Render:
    return asyncio.run(service.get(fake_session(), PROJECT, str(RENDER)))


def test_a_done_render_serves_its_file_and_the_encoder_that_ran(world: World) -> None:
    world.view = _view()
    served = _get()
    assert served.status == 'done'
    assert served.file_url == f'/api/library/renders/{RENDER}/file'
    assert (served.encoder, served.duration_s, served.size_bytes) == ('cpu', 62.0, 1000)
    assert served.created_at == '2026-11-25T09:00:00Z'


def test_a_render_that_holds_an_ineligible_photo_reads_stale_with_no_file_url(
    world: World,
) -> None:
    world.view = _view()
    world.stale_keys = {3}
    served = _get()
    assert (served.status, served.file_url) == ('stale', None)


def test_a_render_whose_file_was_swept_reads_stale(world: World) -> None:
    world.view = _view(status='stale', file_deleted_at=NOW)
    assert _get().status == 'stale'


def test_a_render_that_has_not_started_has_no_encoder_and_no_file(world: World) -> None:
    world.view = _view(
        status='queued', encoder=None, output_key=None, duration_s=None, size_bytes=None
    )
    served = _get()
    assert (served.status, served.encoder, served.file_url) == ('queued', None, None)


@pytest.mark.parametrize('render_id', ['nope', str(uuid.UUID(int=1))])
def test_a_render_the_library_does_not_hold_is_404(world: World, render_id: str) -> None:
    world.view = None
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(service.get(fake_session(), PROJECT, render_id))
    assert refused.value.status_code == 404


# --- the renders of a memory ----------------------------------------------------------------------


def _made(n: int, **changed: Any) -> repo.MemoryRender:
    return repo.MemoryRender(
        uuid.UUID(int=n), 'square_1080p', uuid.UUID(int=900 + n), _view(render_key=n, **changed)
    )


def _of_memory() -> MemoryRenders:
    return asyncio.run(service.of_memory(fake_session(), PROJECT, MEMORY))


def test_the_renders_of_a_memory_are_found_by_the_memory_alone(world: World) -> None:
    world.made = [_made(4, status='running', output_key=None), _made(3), _made(2)]
    world.stale_keys = {2}
    served = _of_memory().renders
    assert [r.status for r in served] == ['running', 'done', 'stale']
    assert [r.render_id for r in served] == [str(uuid.UUID(int=n)) for n in (4, 3, 2)]
    assert [r.file_url for r in served] == [
        None,
        f'/api/library/renders/{uuid.UUID(int=3)}/file',
        None,
    ]
    assert (served[1].preset, served[1].job_id) == ('square_1080p', str(uuid.UUID(int=903)))


def test_a_memory_with_no_render_lists_none(world: World) -> None:
    assert _of_memory().renders == []


def test_the_renders_of_a_memory_the_library_does_not_serve_are_404(world: World) -> None:
    world.memory_known = False
    world.made = [_made(3)]
    with pytest.raises(RequestRejectedError) as refused:
        _of_memory()
    assert refused.value.status_code == 404


# --- the file -------------------------------------------------------------------------------------


def _file() -> Any:
    return asyncio.run(service.file_of(fake_session(), PROJECT, str(RENDER)))


def test_the_file_of_a_render_with_all_its_photos_allowed_is_served(
    world: World, tmp_path: Any
) -> None:
    world.view = _view()
    assert _file() == tmp_path / 'projects/home/library/renders/x.mp4'
    assert world.jobs == []


def test_a_rule_added_after_the_render_makes_the_file_route_answer_410_and_queues_the_sweep(
    world: World,
) -> None:
    world.view = _view()
    world.stale_keys = {3}
    with pytest.raises(RequestRejectedError) as refused:
        _file()
    assert refused.value.status_code == 410
    assert refused.value.detail['error'] == 'render_stale'
    assert world.jobs == [(service.SWEEP_KIND, {})]


def test_a_sweep_already_running_is_enough(world: World) -> None:
    world.view = _view()
    world.stale_keys = {3}
    world.sweep_busy = True
    with pytest.raises(RequestRejectedError) as refused:
        _file()
    assert refused.value.status_code == 410


@pytest.mark.parametrize(
    'view', [_view(status='stale'), _view(file_deleted_at=NOW), _view(output_key=None)]
)
def test_a_swept_render_is_410_without_asking_the_rules(
    world: World, view: repo.RenderView
) -> None:
    world.view = view
    world.stale_keys = set()
    with pytest.raises(RequestRejectedError) as refused:
        _file()
    assert refused.value.status_code == 410


@pytest.mark.parametrize('status', ['queued', 'running', 'failed'])
def test_a_render_that_has_no_file_yet_is_409(world: World, status: str) -> None:
    world.view = _view(status=status)
    with pytest.raises(RequestRejectedError) as refused:
        _file()
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'render_not_ready'


# --- the routes -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('path', 'method', 'model', 'status'),
    [
        ('/memories/{memory_id}/renders', 'POST', RenderStarted, 202),
        ('/memories/{memory_id}/renders', 'GET', MemoryRenders, 200),
        ('/renders/{render_id}', 'GET', Render, 200),
        ('/renders/{render_id}/file', 'GET', None, 200),
    ],
)
def test_the_render_routes_are_mounted_with_their_wire_models_and_need_a_library(
    path: str, method: str, model: Any, status: int
) -> None:
    found = [
        ctx.original_route
        for ctx in api_routes(app)
        if ctx.path == f'{BASE}{path}' and method in ctx.original_route.methods
    ]
    assert len(found) == 1
    route = found[0]
    assert route.response_model is model
    assert route.status_code in (None, status)
    assert [d.call for d in route.dependant.dependencies if d.call is require_library]
