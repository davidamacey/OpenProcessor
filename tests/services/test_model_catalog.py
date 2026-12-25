"""``GET /models/catalog`` and the switch behind it, over a real gRPC engine front and model folders on disk; the
database reads are replaced (that they are right on PostgreSQL is ``tests/db/test_models_site_plans.py``)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from clients._engine_server import Engine, Running

from src.clients import engine_needs
from src.config import DetectionProfile
from src.config.settings import DEFAULT_DETECTOR_MODEL, ServedModels
from src.db.repos.model_uploads import UploadedModel
from src.db.repos.model_usage import ModelUser
from src.domain import model_sets
from src.services.models import model_catalog, model_switch, model_unload_guard
from src.services.models.server_status import EngineCard, EngineMemory, parse_engine_memory
from src.services.server_settings import store
from src.services.server_settings.model import ServerSettings


if TYPE_CHECKING:
    from collections.abc import Iterator

    from src.schemas.model_catalog import CatalogModel, ModelCatalogResponse


UPLOADED = 'my_parts_detector'
FACE_DETECTOR = 'scrfd_10g_bnkps_uint8'
REPO = Path(__file__).resolve().parents[2]
#: Request lines as the engine prints them: the Rust writer is held to the same file, byte for byte
#: (``engine/crates/frame_engine/src/models/trt/needed/tests.rs``).
NEEDED_LINES = {
    c['name']: c['line']
    for c in json.loads(
        (REPO / 'engine/crates/frame_engine/tests/golden/engines_needed_cases.json').read_text()
    )['cases']
}
PREFERRED, REQUIRED = NEEDED_LINES['accepted'], NEEDED_LINES['accepted_required']
CARD = EngineCard('GPU-0', 'Test card', '8.6', 12288)


class World:
    def __init__(self, repo: Path, engine: Engine) -> None:
        self.repo = repo
        self.engine = engine
        self.settings: dict[str, Any] = {}
        self.ingest: dict[str, frozenset[str]] = {}
        self.regions: dict[str, DetectionProfile] = {}
        self.users: dict[str, tuple[list[ModelUser], int]] = {}
        self.memory: EngineMemory | None = EngineMemory(0, {}, CARD)
        #: what the engine answers at ``/engines/needed`` by model; none for every other one
        self.needed: dict[str, httpx.Response] = {}

    def needs(self, request: httpx.Request) -> httpx.Response:
        return self.needed.get(request.url.params['model'], httpx.Response(200, text=''))

    def add_model(self, name: str, *, record_bytes: tuple[int, int] | None = None) -> None:
        version = self.repo / name / '1'
        version.mkdir(parents=True)
        (version / 'model.json').write_text('{}')
        (version / 'model.safetensors').write_bytes(b'w' * 10)
        if record_bytes is not None:
            weights, working = record_bytes
            key = version / 'trt' / 'k'
            key.mkdir(parents=True)
            (key / 'engine.plan').write_bytes(b'p')
            record = {
                'card': {'name': CARD.name, 'compute_capability': CARD.compute_capability},
                'profiles': [{'device_memory_bytes': working}],
                'weights_bytes': weights,
            }
            (key / 'engine.json').write_text(json.dumps(record))


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    engine = Engine({DEFAULT_DETECTOR_MODEL: 'READY', UPLOADED: '', FACE_DETECTOR: ''})
    running = Running(engine)
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', running.url)
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', DEFAULT_DETECTOR_MODEL)
    made = World(tmp_path, engine)

    async def records() -> Any:
        uploaded = [UploadedModel(UPLOADED, 'detect', ['bolt', 'nut'], 'finds parts')]
        return model_catalog._Records(uploaded, made.users)

    async def loaded() -> Any:
        return store.Loaded(ServerSettings.from_document(made.settings), 4)

    async def current() -> ServerSettings:
        return ServerSettings.from_document(made.settings)

    async def facts() -> model_unload_guard.ProfileFacts:
        return model_unload_guard.ProfileFacts(made.regions, made.ingest)

    async def nothing() -> list[Any]:
        return []

    async def memory() -> EngineMemory | None:
        return made.memory

    real_client = httpx.AsyncClient

    def client(**kw: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(lambda r: made.needs(r)), **kw)

    monkeypatch.setattr(engine_needs.httpx, 'AsyncClient', client)
    monkeypatch.setattr(model_catalog, '_read_records', records)
    monkeypatch.setattr(store, 'current_loaded', loaded)
    monkeypatch.setattr(store, 'current', current)
    monkeypatch.setattr(model_unload_guard, 'read_profile_facts', facts)
    monkeypatch.setattr(model_catalog.model_registry, 'all_live', nothing)
    monkeypatch.setattr(model_catalog.model_export_jobs, 'list_export_tasks', nothing)
    monkeypatch.setattr(model_catalog, 'read_engine_memory', memory)
    yield made
    running.stop()


def _by_name(answer: ModelCatalogResponse) -> dict[str, CatalogModel]:
    return {m.name: m for m in answer.models}


@pytest.mark.asyncio
async def test_every_model_has_one_row_in_the_order_of_the_groups(world: World) -> None:
    world.add_model(UPLOADED)

    answer = await model_catalog.catalog()

    names = [m.name for m in answer.models]
    table = [e.name for e in model_sets.catalogue(ServedModels.CORE_ENCODER)]
    assert sorted(names) == sorted([*table, UPLOADED])
    order = [g.key for g in answer.groups]
    assert order == ['library', 'on_demand', 'add_ons', 'yours']
    assert [order.index(m.group) for m in answer.models] == sorted(
        order.index(m.group) for m in answer.models
    )
    mine = _by_name(answer)[UPLOADED]
    assert (mine.kind, mine.group, mine.task, mine.purpose) == (
        'uploaded',
        'yours',
        'detect',
        'finds parts',
    )
    assert mine.class_names == ['bolt', 'nut']
    assert (mine.built, mine.on, mine.can_turn_off, mine.state) == (True, True, True, 'UNAVAILABLE')
    assert [s.stage for s in mine.stages] == ['detect']
    plate = _by_name(answer)['plate_detector']
    assert (plate.kind, plate.on, plate.built, plate.can_turn_off) == ('add_on', False, False, True)
    assert plate.state_words == 'Not installed'
    default = _by_name(answer)[DEFAULT_DETECTOR_MODEL]
    assert (default.state, default.task, default.group) == ('READY', 'detect', 'library')
    assert answer.settings_revision == 4
    assert answer.engine_reachable


@pytest.mark.asyncio
async def test_memory_that_is_not_known_is_never_zero(world: World) -> None:
    mib = 1024 * 1024
    world.add_model(DEFAULT_DETECTOR_MODEL, record_bytes=(20 * mib, 80 * mib))
    world.add_model(UPLOADED)
    world.memory = EngineMemory(300 * mib, {UPLOADED: 30 * mib}, CARD)

    rows = _by_name(await model_catalog.catalog())

    default, mine, face = rows[DEFAULT_DETECTOR_MODEL], rows[UPLOADED], rows[FACE_DETECTOR]
    assert (default.vram_mib, default.vram_source) == (100, 'engine_record')
    assert (mine.vram_mib, mine.vram_source, mine.vram_words) == (30, 'measured', 'about 30 MiB')
    assert (face.vram_mib, face.vram_source, face.vram_words) == (
        None,
        'unknown',
        'not measured yet',
    )


@pytest.mark.asyncio
async def test_the_card_says_what_is_free_for_models(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_TIERS', 'core,segmenter')
    world.memory = EngineMemory(2048 * 1024 * 1024, {}, CARD)

    card = (await model_catalog.catalog()).card

    assert (card.total_mib, card.engine_mib, card.reserve_mib, card.free_for_models_mib) == (
        12288,
        2048,
        1024,
        9216,
    )
    assert [s.name for s in card.services] == ['segmenter']


@pytest.mark.asyncio
async def test_an_engine_that_does_not_answer_leaves_its_figures_unknown(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', '127.0.0.1:1')

    answer = await model_catalog.catalog()

    row = _by_name(answer)[DEFAULT_DETECTOR_MODEL]
    assert (answer.engine_reachable, row.state, row.vram_mib) == (False, None, None)
    assert answer.card.free_for_models_mib is None
    assert answer.card.words == (
        'The engine is not answering, so its card and what it holds are not known.'
    )


@pytest.mark.asyncio
async def test_a_model_something_in_force_runs_cannot_be_turned_off(world: World) -> None:
    world.ingest = {'parts': frozenset({UPLOADED})}
    world.users = {UPLOADED: ([ModelUser('ingest_profile', 'parts', 'mine')], 3)}

    rows = _by_name(await model_catalog.catalog())

    mine = rows[UPLOADED]
    assert not mine.can_turn_off
    assert mine.locked_reason == 'The active ingest profile of the project parts runs it.'
    assert [(u.project, u.profile) for u in mine.used_by] == [('parts', 'mine')]
    assert mine.used_by_more == 3
    assert not rows[DEFAULT_DETECTOR_MODEL].can_turn_off
    # no profile in force reads text, so the text models may be turned off
    assert rows[ServedModels.OCR_DET_MODEL].can_turn_off


@pytest.mark.asyncio
async def test_a_region_profile_that_reads_text_keeps_the_text_models_on(world: World) -> None:
    world.regions = {'signs': DetectionProfile(name='signs', detector_model=UPLOADED)}

    rows = _by_name(await model_catalog.catalog())

    for name in (UPLOADED, ServedModels.OCR_DET_MODEL, ServedModels.OCR_REC_MODEL):
        assert rows[name].locked_reason == 'An active region profile of the project signs runs it.'


@pytest.mark.asyncio
async def test_a_region_profile_that_reads_with_a_pair_keeps_the_line_reader_on(
    world: World,
) -> None:
    world.regions = {
        'signs': DetectionProfile(
            name='signs',
            detector_model=UPLOADED,
            text_recognizer='pair',
            text_line_reader_model='plate_reader',
        )
    }
    world.settings = {'models': {'turned_off': []}}

    rows = _by_name(await model_catalog.catalog())

    reader = world.regions['signs'].text_line_reader_model
    assert rows[reader].locked_reason == 'An active region profile of the project signs runs it.'


@pytest.mark.asyncio
async def test_an_unknown_card_is_not_called_not_installed(world: World) -> None:
    world.add_model(UPLOADED)
    world.needed[UPLOADED] = httpx.Response(200, text=REQUIRED + '\n')
    world.memory = EngineMemory(0, {})

    answer = await model_catalog.catalog()

    row = _by_name(answer)[UPLOADED]
    assert (answer.card.total_mib, answer.card.words) == (
        None,
        'The card is not known yet; the engine reports it after it starts.',
    )
    assert (row.built, row.state_words) == (True, 'Not known: the card is not known yet')


@pytest.mark.parametrize('executor', ['auto', 'tensorrt'])
@pytest.mark.asyncio
async def test_a_model_is_built_unless_the_engine_requires_an_engine_it_has_not(
    world: World, monkeypatch: pytest.MonkeyPatch, executor: str
) -> None:
    """Every model of the table and an uploaded one, installed: only the ones the engine names need an engine.

    Found in the release round: with ``tensorrt`` a model the engine names no engine for read as not built. The
    pose model has a TensorRT form, so the engine names its engines as it does a detector's.
    """
    monkeypatch.setenv('OP_FRAME_ENGINE_EXECUTOR', executor)
    line = REQUIRED if executor == 'tensorrt' else PREFERRED
    names = {e.name for e in model_sets.catalogue(ServedModels.CORE_ENCODER)} | {UPLOADED}
    with_form = {DEFAULT_DETECTOR_MODEL, FACE_DETECTOR, UPLOADED, ServedModels.POSE_MODEL}
    for name in names:
        world.add_model(name, record_bytes=(1, 1) if name == DEFAULT_DETECTOR_MODEL else None)
    for name in with_form:
        world.needed[name] = httpx.Response(200, text=f'{line}\n{line}\n')

    rows = _by_name(await model_catalog.catalog())

    not_built = {name for name, row in rows.items() if not row.built}
    missing = {FACE_DETECTOR, UPLOADED, ServedModels.POSE_MODEL}
    assert not_built == (missing if executor == 'tensorrt' else set())


@pytest.mark.asyncio
async def test_an_engine_that_refuses_to_say_what_a_model_needs_leaves_it_not_known(
    world: World,
) -> None:
    world.add_model(UPLOADED)
    world.add_model(FACE_DETECTOR)
    world.needed[UPLOADED] = httpx.Response(500, text='model.json: unreadable')

    rows = _by_name(await model_catalog.catalog())

    assert rows[UPLOADED].state_words == 'Not known: the engine is not answering'
    assert rows[FACE_DETECTOR].state_words == 'Not loaded'


def test_no_python_code_decides_which_models_need_an_engine() -> None:
    """The engine's answer is the one rule: the server code never reads the executor settings itself."""
    readers = [
        str(path.relative_to(REPO))
        for path in (REPO / 'src').rglob('*.py')
        if 'OP_FRAME_ENGINE_EXECUTOR' in path.read_text(encoding='utf-8')
    ]
    assert readers == []


@pytest.mark.asyncio
async def test_faces_off_holds_the_face_models_off(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')

    row = _by_name(await model_catalog.catalog())[FACE_DETECTOR]

    assert (row.on, row.can_turn_off, row.locked_reason) == (
        False,
        False,
        'Off by OP_FACES_ENABLED.',
    )


@pytest.mark.asyncio
async def test_a_change_may_add_only_listed_models_nothing_runs(world: World) -> None:
    world.ingest = {'parts': frozenset({UPLOADED})}
    stored = ['gone_model']

    with pytest.raises(model_switch.UnknownModelError) as unknown:
        await model_switch.check_turn_off(['gone_model', 'no_such_model'], stored=stored)
    assert unknown.value.names == ['no_such_model']
    with pytest.raises(model_switch.ModelKeptOnError) as kept:
        await model_switch.check_turn_off(['gone_model', UPLOADED], stored=stored)
    assert kept.value.model == UPLOADED
    await model_switch.check_turn_off(['gone_model', ServedModels.OCR_DET_MODEL], stored=stored)


@pytest.mark.asyncio
async def test_turning_a_loaded_model_off_unloads_it(world: World) -> None:
    detector = f'other_{uuid.uuid4().hex[:6]}'
    world.engine.states.update({detector: 'READY', ServedModels.OCR_DET_MODEL: 'READY'})

    await model_switch.unload([detector, ServedModels.OCR_DET_MODEL, UPLOADED])

    unloaded = [name for call, name in world.engine.calls if call == 'unload']
    assert unloaded == [detector, ServedModels.OCR_DET_MODEL]


def test_the_engine_memory_is_read_from_its_series() -> None:
    text = (
        '# TYPE op_frame_engine_ledger_bytes gauge\n'
        'op_frame_engine_ledger_bytes{kind="weights"} 17\n'
        'op_frame_engine_ledger_bytes{kind="workspace"} 19\n'
        '# TYPE op_frame_engine_model_device_bytes gauge\n'
        'op_frame_engine_model_device_bytes{model="det"} 11\n'
        'op_frame_engine_model_device_bytes{model="unloaded"} 0\n'
    )
    assert parse_engine_memory(text) == EngineMemory(36, {'det': 11})


@pytest.mark.asyncio
async def test_the_detector_videos_default_to_cannot_be_turned_off(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_VIDEO_OBJECT_MODEL', UPLOADED)
    world.add_model(UPLOADED)

    row = _by_name(await model_catalog.catalog())[UPLOADED]

    assert (row.can_turn_off, row.locked_reason) == (
        False,
        'Videos use it unless a video choice names another detector.',
    )
    assert model_sets.stages_off([UPLOADED], encoder=ServedModels.CORE_ENCODER) == frozenset()
