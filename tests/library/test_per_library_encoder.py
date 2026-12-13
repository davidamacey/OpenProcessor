"""Each library picks its encoder (``pe`` or ``mobileclip``); the install's ``OP_CORE_ENCODER`` is the default.

One install, two libraries: ``cars`` chose MobileCLIP, ``trips`` never chose (the install's PE). Every writer
resolves the encoder of the bound library, never the install setting; ``PUT {L}/encoder`` refuses an encoder
the install has not built, loads the models once, saves the choice and starts the switch
(``docs/design/per_library_encoder_plan.md``).
"""

from __future__ import annotations

import dataclasses
import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest
from _switch_sets import faces_switch
from fastapi import Response
from fastapi.routing import APIRoute

from src.config.project_context import bind_project
from src.config.settings import TritonModelConfig
from src.domain import frame_engine_wire as wire
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Target
from src.domain.processing_choice import stored_choice
from src.routers.curation import library_encoder as routes
from src.routers.curation._common import router
from src.routers.curation._project_deps import require_project_owner
from src.schemas.curation.library_encoder import LibraryEncoderChoice
from src.services import core_encoder as ce
from src.services.curation import ingest_library_settings, semantic_search_image
from src.services.curation.ingest_gpu_decode import crop_embed_spec, embed_spec
from src.services.curation.ingest_recipe import curation_recipe
from src.services.curation.processing_store import StoredProcessing
from src.services.embedding_spaces import encoder_guard
from src.services.embedding_spaces.text_towers import text_tower_for
from src.services.library import encoder, encoder_choice
from src.services.library.settings import LibraryValues
from src.utils.upstream_errors import UpstreamError
from tests.embedding_spaces._switch_world import KEY_CLIP, TARGETS, pe_primaries, snapshot, space


CARS, TRIPS = uuid.uuid4(), uuid.uuid4()
CHOICES = {CARS: LibraryValues(encoder='mobileclip'), TRIPS: LibraryValues()}


def _record(project_id: uuid.UUID, *, kind: str = 'library', reserved: bool = False) -> Any:
    return SimpleNamespace(
        id=project_id, slug=str(project_id)[:8], kind=kind, reserved=reserved, lock_key=1
    )


class _NoSession:
    """A session context that opens nothing: the stand-in of ``processing_store.read`` ignores it."""

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.fixture(autouse=True)
def _pe_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe')

    async def library_values(project_id: uuid.UUID) -> LibraryValues:
        return CHOICES[project_id]

    async def read(_session: Any, project_id: uuid.UUID, kind: Any) -> Any:
        encoder = CHOICES[project_id].encoder
        row = SimpleNamespace(library={'encoder': encoder} if encoder else {}, processing=None)
        faces = None if kind == 'workspace' else True
        return StoredProcessing(
            stored_choice(kind, None, allowed=faces_switch(True), on=faces_switch(faces)),
            1,
            row,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(encoder_choice, 'library_values', library_values)
    monkeypatch.setattr(ingest_library_settings.processing_store, 'read', read)
    monkeypatch.setattr(ingest_library_settings, 'async_session_factory', lambda: _NoSession)


def _index(*missing: str) -> list[dict[str, str]]:
    names = {
        *ce.encoder_models(ce.encoder_of('pe')),
        *ce.encoder_models(ce.encoder_of('mobileclip')),
    }
    return [
        {'name': n, 'version': '1', 'state': 'UNAVAILABLE', 'reason': 'unloaded'}
        for n in sorted(names - set(missing))
    ]


# --- the resolver ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('stored', 'install', 'chosen'),
    [
        (None, 'pe', 'pe'),
        (None, 'mobileclip', 'mobileclip'),
        ('mobileclip', 'pe', 'mobileclip'),
        ('pe', 'mobileclip', 'pe'),
    ],
)
def test_a_library_takes_its_own_choice_else_the_install_encoder(
    monkeypatch: pytest.MonkeyPatch, stored: str | None, install: str, chosen: str
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', install)
    assert encoder_choice.chosen_key(LibraryValues(encoder=stored)) == chosen


@pytest.mark.asyncio
async def test_two_libraries_of_one_install_each_resolve_their_own_encoder() -> None:
    with bind_project(_record(CARS)):
        cars = await encoder_choice.project_encoder()
    with bind_project(_record(TRIPS)):
        trips = await encoder_choice.project_encoder()
    assert cars is not None
    assert trips is not None
    assert (cars.key, cars.frame.model) == ('mobileclip', TritonModelConfig.CLIP_IMAGE_MODEL)
    assert (trips.key, trips.frame.model) == ('pe', TritonModelConfig.PE_IMAGE_MODEL)


@pytest.mark.asyncio
async def test_a_workspace_has_no_library_encoder_and_core_follows_the_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with bind_project(_record(CARS, kind='workspace')):
        assert await encoder_choice.project_encoder() is None
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    with bind_project(_record(uuid.uuid4(), reserved=True)):
        core = await encoder_choice.project_encoder()
    assert core is not None
    assert core.key == 'mobileclip'


def test_built_encoders_needs_every_model_of_a_family() -> None:
    every = frozenset(n['name'] for n in _index())
    assert ce.built_encoders(every) == ['pe', 'mobileclip']
    assert ce.built_encoders(every - {TritonModelConfig.CLIP_TEXT_MODEL}) == ['pe']


# --- the writers -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_ingest_recipe_carries_the_bound_library_encoder() -> None:
    with bind_project(_record(CARS)):
        recipe = await ingest_library_settings.project_recipe()
    assert recipe is not None
    assert recipe.embed.model == TritonModelConfig.CLIP_IMAGE_MODEL
    assert recipe.crop_embed.model == TritonModelConfig.CLIP_IMAGE_MODEL
    with bind_project(_record(TRIPS)):
        recipe = await ingest_library_settings.project_recipe()
    assert recipe is not None
    assert recipe.embed.model == TritonModelConfig.PE_IMAGE_MODEL


def test_a_library_spec_without_its_encoder_is_refused_never_the_workspace_pe() -> None:
    with bind_project(_record(CARS)), pytest.raises(ValueError, match='needs its encoder'):
        curation_recipe(
            None, stored_choice('library', None, allowed=faces_switch(True), on=faces_switch(True))
        )
    with bind_project(_record(CARS)):
        mobile = ce.encoder_of('mobileclip')
        assert embed_spec(mobile) == wire.EmbedSpec(
            model=mobile.frame.model, size=mobile.frame.size, frame_recipe=mobile.frame.recipe
        )
        assert crop_embed_spec(mobile).model == TritonModelConfig.CLIP_IMAGE_MODEL


@pytest.mark.asyncio
@pytest.mark.parametrize(('project_id', 'ok_key'), [(CARS, 'mobileclip'), (TRIPS, 'pe')])
async def test_the_writer_guard_serves_the_library_choice_not_the_install(
    monkeypatch: pytest.MonkeyPatch, project_id: uuid.UUID, ok_key: str
) -> None:
    from tests.embedding_spaces.test_encoder_guard import _core_space

    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', ok_key)
    good = _core_space(Target.ITEM)  # the crop space of ``ok_key``
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe')

    async def embedding_space(_target: Target) -> Any:
        return good

    monkeypatch.setattr(encoder_guard, 'embedding_space', embedding_space)
    with bind_project(_record(project_id)):
        await encoder_guard.require_encoder_for(Target.ITEM)
    other = CARS if project_id == TRIPS else TRIPS
    with bind_project(_record(other)), pytest.raises(EmbeddingSpaceError) as err:
        await encoder_guard.require_encoder_for(Target.ITEM)
    assert 'library/encoder/re_embed' in err.value.detail


def test_search_by_picture_checks_the_library_choice() -> None:
    from tests.test_library_encoder_plan import _mobile_space

    mobile = ce.encoder_of('mobileclip')
    with bind_project(_record(CARS)):
        semantic_search_image.require_crop_encoder([_mobile_space(Target.ITEM)], mobile)
        with pytest.raises(EmbeddingSpaceError):
            semantic_search_image.require_crop_encoder(
                [_mobile_space(Target.ITEM)], ce.encoder_of('pe')
            )


def test_a_text_query_of_a_mobileclip_library_uses_the_mobileclip_tower_on_a_pe_install() -> None:
    from tests.test_library_encoder_plan import _mobile_space

    frame = dataclasses.replace(
        _mobile_space(Target.FRAME), triton_text_model=TritonModelConfig.CLIP_TEXT_MODEL
    )
    tower = text_tower_for(frame, None)
    assert tower.text_model == TritonModelConfig.CLIP_TEXT_MODEL


# --- the status and the choice ---------------------------------------------------------------


def test_a_mobileclip_library_on_a_pe_install_is_ready() -> None:
    primaries = [space(t, KEY_CLIP, role=Role.PRIMARY) for t in TARGETS]
    answer = encoder.describe(snapshot(primaries), ['pe', 'mobileclip'])
    assert answer.state == 'ready'
    assert (answer.chosen_encoder, answer.install_encoder) == ('mobileclip', 'pe')
    assert [(o.encoder, o.label, o.built) for o in answer.options] == [
        ('pe', 'PE-Core L/14-336', True),
        ('mobileclip', 'MobileCLIP2-S2', True),
    ]


def test_a_pe_library_set_to_mobileclip_needs_the_re_embed() -> None:
    answer = encoder.describe(snapshot(pe_primaries()), None)
    assert answer.state == 'switch_needed'
    assert 'it is set to MobileCLIP2-S2' in answer.reason
    assert [o.built for o in answer.options] == [None, None]  # unknown, not "none built"


class _Calls:
    def __init__(self) -> None:
        self.loaded: list[list[str]] = []
        self.saved: list[tuple[uuid.UUID, str, int]] = []
        self.switched: list[tuple[uuid.UUID, str | None]] = []


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    seen = _Calls()

    async def require_loaded(names: list[str]) -> None:
        seen.loaded.append(list(names))

    async def set_encoder(_s: Any, project_id: uuid.UUID, key: str, revision: int) -> Any:
        seen.saved.append((project_id, key, revision))

    async def re_embed(_s: Any, project_id: uuid.UUID, key: str | None) -> tuple[Any, bool]:
        seen.switched.append((project_id, key))
        return 'answer', True

    monkeypatch.setattr(encoder.engine_state, 'require_loaded', require_loaded)
    monkeypatch.setattr(encoder.settings, 'set_encoder', set_encoder)
    monkeypatch.setattr(encoder, 're_embed', re_embed)
    return seen


def _triton(monkeypatch: pytest.MonkeyPatch, index: list[dict[str, str]] | None) -> None:
    class Control:
        async def get_repository_index(self) -> list[dict[str, str]]:
            if index is None:
                raise UpstreamError('triton', 'unreachable')
            return index

    monkeypatch.setattr(encoder, 'ModelControlService', Control)


@pytest.mark.asyncio
async def test_choosing_a_built_encoder_loads_it_once_saves_it_and_starts_the_switch(
    monkeypatch: pytest.MonkeyPatch, calls: _Calls
) -> None:
    _triton(monkeypatch, _index())
    choice = LibraryEncoderChoice(encoder='mobileclip', expected_revision=4)
    with bind_project(_record(TRIPS)):
        answer, queued = await encoder.choose(object(), TRIPS, choice, 'key-12345')  # type: ignore[arg-type]
    assert cast('object', answer) == 'answer'
    assert queued is True
    assert calls.loaded == [list(ce.encoder_models(ce.encoder_of('mobileclip')))]
    assert calls.saved == [(TRIPS, 'mobileclip', 4)]
    assert calls.switched == [(TRIPS, 'key-12345')]


@pytest.mark.asyncio
async def test_an_encoder_this_install_has_not_built_is_refused_and_nothing_is_saved(
    monkeypatch: pytest.MonkeyPatch, calls: _Calls
) -> None:
    _triton(monkeypatch, _index(TritonModelConfig.CLIP_TEXT_MODEL))
    choice = LibraryEncoderChoice(encoder='mobileclip', expected_revision=4)
    with bind_project(_record(TRIPS)), pytest.raises(EmbeddingSpaceError) as err:
        await encoder.choose(object(), TRIPS, choice, None)  # type: ignore[arg-type]
    assert (err.value.code, err.value.status) == ('encoder_not_built', 409)
    assert TritonModelConfig.CLIP_TEXT_MODEL in err.value.detail
    assert './openprocessor models install --only mobileclip' in err.value.detail
    assert calls.loaded == calls.saved == calls.switched == []  # type: ignore[comparison-overlap]


@pytest.mark.asyncio
async def test_a_model_server_that_cannot_be_asked_refuses_the_choice(
    monkeypatch: pytest.MonkeyPatch, calls: _Calls
) -> None:
    _triton(monkeypatch, None)
    choice = LibraryEncoderChoice(encoder='pe', expected_revision=0)
    with bind_project(_record(CARS)), pytest.raises(EmbeddingSpaceError) as err:
        await encoder.choose(object(), CARS, choice, None)  # type: ignore[arg-type]
    assert (err.value.code, err.value.status) == ('embedding_model_unavailable', 503)
    assert calls.saved == []


@pytest.mark.asyncio
async def test_the_built_in_library_keeps_the_install_encoder(
    monkeypatch: pytest.MonkeyPatch, calls: _Calls
) -> None:
    _triton(monkeypatch, _index())
    choice = LibraryEncoderChoice(encoder='mobileclip', expected_revision=0)
    with bind_project(_record(TRIPS, reserved=True)), pytest.raises(EmbeddingSpaceError) as err:
        await encoder.choose(object(), TRIPS, choice, None)  # type: ignore[arg-type]
    assert (err.value.code, err.value.status) == ('encoder_fixed', 409)
    assert calls.saved == []


@pytest.mark.asyncio
async def test_the_put_is_the_owner_only_and_answers_202_then_200(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    put = next(
        r
        for r in router.routes
        if isinstance(r, APIRoute)
        and r.path.endswith('/library/encoder')
        and 'PUT' in (r.methods or ())
    )
    assert put.status_code == 202
    assert any(d.call is require_project_owner for d in put.dependant.dependencies)
    queued = [True, False]

    async def choose(*_a: Any) -> tuple[Any, bool]:
        return 'answer', queued.pop(0)

    monkeypatch.setattr(routes, 'current_project_id', lambda: TRIPS)
    monkeypatch.setattr(routes.encoder, 'choose', choose)
    body = LibraryEncoderChoice(encoder='mobileclip', expected_revision=1)
    first, second = Response(), Response()
    first.status_code = second.status_code = None  # type: ignore[assignment]  # FastAPI's sub-response
    await routes.choose_library_encoder(object(), body, first, None)  # type: ignore[arg-type]
    await routes.choose_library_encoder(object(), body, second, None)  # type: ignore[arg-type]
    assert first.status_code is None  # the route's own 202
    assert second.status_code == 200
