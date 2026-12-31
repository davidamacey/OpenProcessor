"""The library settings: the keys of ``project_settings.library`` with their defaults, the language
list, the patch rules (offline), and the stored behaviour: a stale revision answers 409 and
``home_place`` round-trips as a ``PlaceRef`` (``db`` tier, pending the wave run). An AST scan keeps
every other module from reading the ``library`` field of the settings row."""

from __future__ import annotations

import ast
import asyncio
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _scan import parsed, spelling
from db._library_people_seed import PeopleWorld, new_people_world
from pydantic import ValidationError

from src.clients import task_queue
from src.core.exceptions import RequestRejectedError
from src.domain.query_sentence_text import WORDS_DIR
from src.schemas.curation.library_create import (
    LibrarySettingsPatch,
    QuestionsSetting,
    SearchTranslation,
)
from src.services.jobs import service as jobs_service
from src.services.library import settings
from src.services.library.settings import TITLE_LANGUAGES
from src.services.periodic import runner
from src.services.system_capabilities import PlateTextStatus
from tests._fake_args import fake_session


ROOT = Path(__file__).resolve().parents[2]


def _patch(**fields: object) -> LibrarySettingsPatch:
    return LibrarySettingsPatch.model_validate({'expected_revision': 0, **fields})


def test_a_library_with_no_stored_keys_reads_the_defaults() -> None:
    values = settings.values_of({})
    assert values.language == 'en'
    assert values.home_place is None
    assert values.holiday_country is None
    assert values.holiday_subdivision is None
    assert values.memories_enabled is True
    assert values.vlm_titles == 'off'
    assert values.calendar_store_descriptions is False
    assert values.hide_low_quality is False
    assert values.body_link is False


def test_stored_keys_override_the_defaults_and_unknown_keys_are_ignored() -> None:
    values = settings.values_of({'memories_enabled': False, 'home_place': 'country:PT', 'x': 1})
    assert values.memories_enabled is False
    assert values.home_place == 'country:PT'


def test_the_language_list_is_the_constant_the_build_ships() -> None:
    assert TITLE_LANGUAGES == ('en',)
    assert settings.language_options() == list(TITLE_LANGUAGES)


def test_a_language_outside_the_list_is_refused_422_with_the_list() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        settings.patched({}, _patch(language='xx'))
    assert raised.value.status_code == 422
    assert raised.value.detail['error'] == 'invalid_request'
    assert raised.value.detail['valid_ids'] == list(TITLE_LANGUAGES)


def test_a_patch_changes_only_the_fields_it_names_and_keeps_machine_keys() -> None:
    stored = {'memories_enabled': True, 'home_model_cut': 'abc123'}
    changed = settings.patched(stored, _patch(body_link=True, holiday_country='PT'))
    assert changed == {
        'memories_enabled': True,
        'home_model_cut': 'abc123',
        'body_link': True,
        'holiday_country': 'PT',
    }


def test_home_place_is_kept_as_the_place_filter_value_and_null_clears_it() -> None:
    kept = settings.patched({}, _patch(home_place='admin1:PT.14'))
    assert kept['home_place'] == 'admin1:PT.14'
    cleared = settings.patched(kept, _patch(home_place=None))
    assert cleared['home_place'] is None


def test_a_home_place_that_is_not_a_place_key_is_refused_422() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        settings.patched({}, _patch(home_place='Lisbon'))
    assert raised.value.status_code == 422


def test_a_setting_that_is_not_nullable_refuses_null() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        settings.patched({}, _patch(memories_enabled=None))
    assert raised.value.status_code == 422


def test_the_search_language_settings_have_their_defaults() -> None:
    values = settings.values_of({})
    assert values.search_languages == ('es', 'fr', 'de', 'pt', 'zh')
    assert values.search_translation == 'local'
    assert settings.values_of({'search_languages': ['fr']}).search_languages == ('fr',)


def test_the_search_language_options_are_the_words_files_but_english() -> None:
    options = settings.search_language_options()
    assert options == ['de', 'es', 'fr', 'pt', 'zh']
    assert set(options) | {'en'} == {p.stem for p in WORDS_DIR.glob('*.json')}
    assert TITLE_LANGUAGES == ('en',)


def test_a_patch_stores_the_chosen_languages_and_the_translation_choice() -> None:
    out = settings.patched({}, _patch(search_languages=['es', 'zh'], search_translation='off'))
    assert out == {'search_languages': ['es', 'zh'], 'search_translation': 'off'}
    assert settings.patched({}, _patch(search_languages=[]))['search_languages'] == []


@pytest.mark.parametrize('languages', [['xx'], ['es', 'es'], ['en']])
def test_an_unknown_or_repeated_language_is_refused_422_with_the_options(
    languages: list[str],
) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        settings.patched({}, _patch(search_languages=languages))
    assert raised.value.status_code == 422
    assert raised.value.detail['valid_ids'] == settings.search_language_options()


def test_a_translation_choice_outside_the_three_is_refused() -> None:
    with pytest.raises(ValidationError):
        _patch(search_translation='everywhere')


def test_the_translation_choice_is_the_questions_type_not_a_second_literal() -> None:
    assert SearchTranslation is QuestionsSetting


def _reaches_settings_row(tree: ast.Module) -> bool:
    """Whether a module imports the settings repository or the ``ProjectSettings`` model: the only
    ways to hold a row whose ``library`` field is the column."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = {a.name for a in node.names}
            if node.module == 'src.db.repos.settings' or 'ProjectSettings' in names:
                return True
            if node.module == 'src.db.repos' and 'settings' in names:
                return True
    return False


def test_only_the_reader_reads_the_library_field_of_the_settings_row() -> None:
    allowed = {ROOT / 'src/services/library/settings.py', ROOT / 'src/db/repos/settings.py'}
    offenders = []
    for path in spelling('library', ROOT / 'src'):  # the field is read as ``.library``
        tree = parsed(path)
        if path in allowed or not _reaches_settings_row(tree):
            continue
        offenders += [
            f'{path.relative_to(ROOT)}:{n.lineno}'
            for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and n.attr == 'library'
        ]
    assert offenders == []


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch):
    """``patch_settings`` over a one-row store: the order of the settings write and of the clearing of
    stored calendar descriptions is recorded, and the clearing is told which project."""
    log: list[object] = []
    row = SimpleNamespace(library={}, revision=1)

    @asynccontextmanager
    async def project_tx(session: object, project: object):
        yield session

    async def get_settings(session: object, project: object, *, for_update: bool = False):
        return row

    async def put_settings(session: object, project: object, *, changes: dict, **_: object):
        log.append('settings')
        return SimpleNamespace(library=changes['library'], revision=2)

    async def clear_descriptions(session: object, project: object) -> None:
        log.append(('clear', project))

    async def wire(session: object, _project: object, values: object, **_served: object) -> object:
        return values

    monkeypatch.setattr(settings, 'project_tx', project_tx)
    monkeypatch.setattr(
        settings, 'repo', SimpleNamespace(get_settings=get_settings, put_settings=put_settings)
    )
    monkeypatch.setattr(
        settings, 'calendar_repo', SimpleNamespace(clear_descriptions=clear_descriptions)
    )

    async def plates() -> PlateTextStatus:
        return PlateTextStatus(True, None, '', 'pair')

    monkeypatch.setattr(settings, '_wire', wire)
    monkeypatch.setattr(settings, 'plate_text_status', plates)
    return SimpleNamespace(log=log, row=row)


def _run_patch(**fields: object) -> None:
    project = uuid.uuid4()
    asyncio.run(
        settings.patch_settings(fake_session(), project, _patch(expected_revision=1, **fields))
    )


def test_turning_store_descriptions_off_clears_the_stored_descriptions_in_the_same_write(
    writes: SimpleNamespace,
) -> None:
    writes.row.library = {'calendar_store_descriptions': True, 'body_link': True}
    _run_patch(calendar_store_descriptions=False)
    assert [e if e == 'settings' else e[0] for e in writes.log] == ['settings', 'clear']


@pytest.mark.parametrize(
    ('before', 'fields'),
    [
        ({}, {'calendar_store_descriptions': False}),
        ({}, {'calendar_store_descriptions': True}),
        ({'calendar_store_descriptions': True}, {'calendar_store_descriptions': True}),
        ({'calendar_store_descriptions': True}, {'body_link': True}),
    ],
)
def test_nothing_is_cleared_unless_the_setting_goes_from_on_to_off(
    writes: SimpleNamespace, before: dict, fields: dict
) -> None:
    writes.row.library = before
    _run_patch(**fields)
    assert writes.log == ['settings']


@pytest.fixture
def caption_jobs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """The caption jobs ``patch_settings`` asks for, each with its kind, project and idempotency key."""
    asked: list[dict[str, object]] = []

    async def start(project: object, kind: str, key: str, **options: object) -> bool:
        asked.append({'kind': kind, 'project': project, 'idempotency_key': key, **options})
        return True

    monkeypatch.setattr(settings, 'start_job_or_busy', start)
    return asked


def test_switching_machine_captions_off_queues_the_caption_job_that_makes_the_documents_follow(
    writes: SimpleNamespace, caption_jobs: list[dict[str, object]]
) -> None:
    _run_patch(machine_captions=False)
    assert len(caption_jobs) == 1
    job = caption_jobs[0]
    assert job['kind'] == 'library_captions'
    assert job['requested_by'] == 'api'
    key = str(job['idempotency_key'])
    assert key.startswith('library_captions:switch:')
    assert key.endswith(':2')


@pytest.mark.parametrize(
    ('before', 'fields'),
    [
        ({}, {'machine_captions': True}),
        ({'machine_captions': False}, {'machine_captions': False}),
        ({}, {'body_link': True}),
    ],
)
def test_no_caption_job_is_queued_unless_the_switch_changes(
    writes: SimpleNamespace,
    caption_jobs: list[dict[str, object]],
    before: dict[str, object],
    fields: dict[str, object],
) -> None:
    writes.row.library = before
    _run_patch(**fields)
    assert caption_jobs == []


def test_a_caption_job_already_running_does_not_fail_the_patch(
    writes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def busy(*_a: object, **_k: object) -> bool:
        return False

    monkeypatch.setattr(settings, 'start_job_or_busy', busy)
    _run_patch(machine_captions=False)
    assert writes.log == ['settings']


def test_any_other_refusal_of_the_caption_job_is_not_swallowed(
    writes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refused(*_a: object, **_k: object) -> None:
        raise RequestRejectedError(status_code=409, detail={'error': 'project_paused'})

    monkeypatch.setattr(settings, 'start_job_or_busy', refused)
    with pytest.raises(RequestRejectedError):
        _run_patch(machine_captions=False)


def test_a_broker_that_is_away_does_not_fail_a_saved_switch(
    writes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setting is saved before the job is sent: the save must not answer 503 for it."""
    inserted: list[str] = []
    failed: list[object] = []

    @asynccontextmanager
    async def session() -> Any:
        async def run_sync(fn: Any) -> Any:
            return fn(None)

        yield SimpleNamespace(run_sync=run_sync)

    @asynccontextmanager
    async def tx(_session: object, _project: object) -> Any:
        yield

    async def insert(_session: object, kind: str, _project: object, **_fields: object) -> Any:
        inserted.append(kind)
        job: Any = SimpleNamespace(id=uuid.uuid4(), kind=kind)
        return jobs_service.StartResult(job, True)

    def dispatch(_kind: str, _job_id: uuid.UUID) -> None:
        raise task_queue.QueueUnavailableError('the broker does not answer')

    monkeypatch.setattr(runner, 'async_session_factory', lambda: session)
    for module in (runner, jobs_service):
        monkeypatch.setattr(module, 'project_tx', tx)
    monkeypatch.setattr(jobs_service, '_insert', insert)
    monkeypatch.setattr(jobs_service, 'wake', lambda _project: None)
    monkeypatch.setattr(jobs_service.dispatching, 'dispatch', dispatch)
    monkeypatch.setattr(jobs_service, '_fail_after_commit', lambda _s, i, _m: failed.append(i))

    _run_patch(machine_captions=False)

    assert inserted == ['library_captions']
    assert failed == []


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


@pytest.mark.db
def test_a_stale_revision_answers_409_and_a_fresh_one_advances_by_one(world: PeopleWorld) -> None:
    w = world
    with w.bound():
        start = w.run(lambda s: settings.get_settings_wire(s, w.project)).revision
        mine = _patch(body_link=True, expected_revision=start)
        first = w.run(lambda s: settings.patch_settings(s, w.project, mine))
        assert first.revision == start + 1
        again = _patch(body_link=False, expected_revision=start)
        with pytest.raises(RequestRejectedError) as raised:
            w.run(lambda s: settings.patch_settings(s, w.project, again))
        assert raised.value.status_code == 409
        assert raised.value.detail['error'] == 'revision_conflict'
        assert raised.value.detail['current_revision'] == first.revision
        assert first.body_link is True
        ok = LibrarySettingsPatch(body_link=False, expected_revision=first.revision)
        second = w.run(lambda s: settings.patch_settings(s, w.project, ok))
        assert second.revision == first.revision + 1
        assert second.body_link is False


@pytest.mark.db
def test_home_place_round_trips_as_a_place_ref(world: PeopleWorld) -> None:
    w = world
    with w.bound():
        got = w.run(lambda s: settings.get_settings_wire(s, w.project))
        assert got.home_place is None
        assert got.language == 'en'
        assert got.language_options == list(TITLE_LANGUAGES)
        made = w.run(
            lambda s: settings.patch_settings(
                s, w.project, _patch(home_place='country:PT', expected_revision=got.revision)
            )
        )
        assert made.home_place is not None
        assert (made.home_place.key, made.home_place.name) == ('country:PT', 'Portugal')
        read = w.run(lambda s: settings.read_values(s, w.project))
        assert read.home_place == 'country:PT'


def _plates(
    monkeypatch: pytest.MonkeyPatch, row: str | None, status: PlateTextStatus
) -> dict[str, object]:
    from _plate_text_library import bound_library

    project = uuid.uuid4()
    with bound_library(monkeypatch, project) as state:
        state['row'] = row
        return asyncio.run(settings._plate_reading(fake_session(), project, status))


_AVAILABLE = PlateTextStatus(True, None, 'ok', 'pair')
_NO_DETECTOR = PlateTextStatus(False, 'model_not_built', 'install it', 'ocr_only')


def test_a_library_with_no_policy_row_reads_plates_when_the_detector_is_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _plates(monkeypatch, None, _AVAILABLE) == {
        'plate_text_mode': 'raw',
        'plate_text_available': True,
        'plate_text_unavailable_reason': None,
        'plate_text_reader': 'pair',
    }


def test_a_missing_detector_is_served_as_unavailable_with_its_reason_and_the_reader_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    got = _plates(monkeypatch, 'raw', _NO_DETECTOR)
    assert got['plate_text_available'] is False
    assert got['plate_text_unavailable_reason'] == 'model_not_built'
    assert got['plate_text_reader'] == 'ocr_only'


def test_the_ceiling_off_wins_over_the_row_and_names_itself_as_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from _plate_text_library import bound_library

    project = uuid.uuid4()
    with bound_library(monkeypatch, project) as state:
        state['row'] = 'raw'
        monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
        got = asyncio.run(settings._plate_reading(fake_session(), project, _AVAILABLE))
    assert got['plate_text_mode'] == 'off'
    assert got['plate_text_available'] is False
    assert got['plate_text_unavailable_reason'] == 'ceiling_off'


def test_a_library_that_chose_off_is_served_off_but_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    got = _plates(monkeypatch, 'off', _AVAILABLE)
    assert (got['plate_text_mode'], got['plate_text_available']) == ('off', True)
