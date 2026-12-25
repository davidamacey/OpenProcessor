"""`GET/PUT /processing` and `POST /processing/preview` over a fake settings repository (no database).

The fake keeps the one behaviour the routes lean on: a single settings revision that every write must
present, and one `put_settings` call per write. The real row, the lock and the plan are the `db` tier's
(`tests/db/test_processing_store.py`, pending the wave run).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from _switch_sets import faces_switch
from fastapi.testclient import TestClient

from curation._processing_fakes import PROJECT, FakeSettings, _no_tx
from src.domain import people_words
from src.domain.processing_choice import PRESET_STAGES, STAGES, ChoiceKind, PresetName, stored_form
from tests._server_settings_fake import serve_models_off


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.config.projects import ProjectRecord
    from src.domain.processing_choice import ChoiceKind

URL = '/curation/projects/default/processing'
ALL_OFF = dict.fromkeys(STAGES, False)


def _stages(*on: str) -> dict[str, bool]:
    return {s: s in on for s in STAGES}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeSettings:
    from src.services.curation import processing_store, processing_view, stage_switches

    repo = FakeSettings()
    monkeypatch.setattr(processing_store.settings_repo, 'get_settings', repo.get_settings)
    monkeypatch.setattr(processing_store.settings_repo, 'put_settings', repo.put_settings)
    monkeypatch.setattr(
        processing_store.erasure_purges, 'faces_purge_running', repo.faces_purge_running
    )
    monkeypatch.setattr(processing_store, 'project_tx', _no_tx)
    monkeypatch.setattr(processing_view, 'project_tx', _no_tx)

    async def mode(_session: Any, _project: Any) -> str:
        return 'raw'

    async def no_profile(_session: Any, _project: Any) -> None:
        return None

    monkeypatch.setattr(processing_view, 'project_mode', mode)
    monkeypatch.setattr(stage_switches, 'project_mode', mode)
    monkeypatch.setattr(processing_view, 'active_region_profile', no_profile)
    serve_models_off(monkeypatch)
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    monkeypatch.setenv('OP_STAGED_INGEST', 'false')
    return repo


def _client(monkeypatch: pytest.MonkeyPatch, kind: str) -> TestClient:
    from _curation_app import shared_curation_app

    from src.core.db_session import get_db
    from src.routers.curation import processing as router_module, router as curation_router

    monkeypatch.setattr(router_module, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(
        router_module, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(kind=kind))
    )

    async def no_database() -> Any:
        yield None

    app = shared_curation_app(curation_router)
    app.dependency_overrides[get_db] = no_database
    return TestClient(app)


@pytest.fixture
def workspace(fake: FakeSettings, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return _client(monkeypatch, 'workspace')


@pytest.fixture
def library(fake: FakeSettings, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return _client(monkeypatch, 'library')


def _detail(response: Any) -> dict[str, Any]:
    return response.json()['detail']


class TestGet:
    def test_a_project_with_no_choice_reads_as_full(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        body = workspace.get(URL).json()
        assert (body['kind'], body['preset'], body['revision']) == ('workspace', 'full', 0)
        on = {s for s, v in body['stages'].items() if v}
        assert on == set(PRESET_STAGES['full']['workspace'] or ())
        assert fake.writes == []

    def test_a_row_with_no_choice_reads_as_full_at_its_revision(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(revision=4)
        body = library.get(URL).json()
        assert (body['preset'], body['revision']) == ('full', 4)

    def test_the_view_serves_every_decision(self, library: TestClient, fake: FakeSettings) -> None:
        body = library.get(URL).json()
        rows = {r['stage']: r for r in body['stage_rows']}
        assert list(rows) == list(STAGES)
        assert rows['clustering']['needs'] == ['embed_crops']
        assert rows['clustering']['needs_any'] == []
        assert (rows['embed_crops']['needs'], rows['embed_crops']['needs_any']) == (
            [],
            ['detect', 'pose', 'obb'],
        )
        assert rows['obb']['needed_by'] == ['classify', 'embed_crops']
        assert rows['detect']['needed_by'] == ['classify', 'region', 'embed_crops', 'plates']
        assert rows['pose']['needed_by'] == ['classify', 'embed_crops']
        assert rows['clustering']['label']
        assert {p['name'] for p in body['presets']} == {
            'detect_and_label',
            'detect_cluster_label',
            'full',
            'photo_library',
            'custom',
        }
        assert [a['key'] for a in body['always']] == ['decode', 'thumbnails', 'metadata']
        assert [x['key'] for x in body['linked']] == ['plate_text', 'vlm', 'video']
        # no preset turns on classification, poses, rotated boxes or prompts, so the default choice has them off
        off = {e['feature'] for e in body['effects'] if not e['available']}
        assert off == {'classification', 'poses', 'prompt_objects', 'rotated_boxes'}
        assert all(e['sentence'] for e in body['effects'] if not e['available'])
        assert all(e['sentence'] is None for e in body['effects'] if e['available'])
        assert body['staged'] is False

    def test_a_workspace_is_offered_no_faces_text_or_video(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        body = workspace.get(URL).json()
        rows = {r['stage']: r for r in body['stage_rows']}
        for stage in ('faces', 'ocr', 'signals', 'previews'):
            assert rows[stage]['available'] is False
            assert rows[stage]['unavailable_reason']
        assert [x['key'] for x in body['linked']] == ['plate_text', 'vlm']
        presets = {p['name']: p for p in body['presets']}
        assert presets['photo_library']['available'] is False
        assert presets['photo_library']['unavailable_reason']
        assert {e['feature'] for e in body['effects']}.isdisjoint({'people', 'text_search'})

    def test_a_library_with_faces_off_reads_the_library_setting(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(library={'faces_enabled': False})
        body = library.get(URL).json()
        assert body['stages']['faces'] is False
        assert body['preset'] == 'full'  # a switched stage is ignored in the name
        people = next(e for e in body['effects'] if e['feature'] == 'people')
        assert people['available'] is False
        assert people['sentence'] == 'Faces are not found in new photos, so People does not grow.'

    def test_the_deployment_switch_makes_faces_unavailable_and_presets_leave_it_out(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        body = library.get(URL).json()
        assert body['preset'] == 'full'
        rows = {r['stage']: r for r in body['stage_rows']}
        assert rows['faces']['available'] is False
        assert rows['faces']['unavailable_reason'] == 'Face recognition is off for this server.'
        presets = {p['name']: p for p in body['presets']}
        for name in ('full', 'photo_library', 'detect_and_label'):
            assert presets[name]['available'], name
            assert presets[name]['stages']['faces'] is False, name

    def test_faces_never_reads_on_while_the_deployment_has_them_off(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # the library's own setting wants faces (its default), the server runs none
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        fake.seed(library={'faces_enabled': True})
        body = library.get(URL).json()
        assert body['stages']['faces'] is False
        rows = {r['stage']: r for r in body['stage_rows']}
        assert rows['faces']['on'] is False
        people = next(e for e in body['effects'] if e['feature'] == 'people')
        assert people['available'] is False

    def test_the_staged_note_and_the_region_note(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('OP_STAGED_INGEST', 'true')
        body = library.get(URL).json()
        assert body['staged'] is True
        region = next(r for r in body['stage_rows'] if r['stage'] == 'region')
        assert region['note'] == 'No region profile is active, so no region boxes are proposed.'

    def test_a_stored_choice_that_breaks_the_rules_is_a_409_with_the_revision_to_repair(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        stages = _stages('embed_crops')
        del stages['faces'], stages['plates']
        bad = {'preset': 'custom', 'stages': stages}
        fake.seed(processing=bad, revision=3)
        response = workspace.get(URL)
        assert response.status_code == 409
        detail = _detail(response)
        assert detail['error'] == 'processing_invalid'
        assert (detail['reason'], detail['stage'], detail['current_revision']) == (
            'missing_dependency',
            'detect',
            3,
        )
        assert detail['message'] == 'Find objects must be on first.'

    def test_a_stored_document_that_is_not_an_object_is_a_409(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(processing=['detect'])
        response = workspace.get(URL)
        assert response.status_code == 409
        assert _detail(response)['reason'] == 'stored_malformed'

    def test_a_garbled_stored_document_is_a_409_and_not_read(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(processing={'preset': 'full'})
        detail = _detail(workspace.get(URL))
        assert detail['reason'] == 'stored_malformed'
        assert 'stage' not in detail


@asynccontextmanager
async def _no_session() -> AsyncIterator[None]:
    yield None


class TestModelsOff:
    def test_the_view_says_a_model_is_off_and_presets_leave_its_stage_out(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        serve_models_off(monkeypatch, 'paddleocr_det_trt_uint8')
        body = library.get(URL).json()
        assert (body['preset'], body['stages']['ocr']) == ('full', False)
        rows = {r['stage']: r for r in body['stage_rows']}
        assert (rows['ocr']['available'], rows['ocr']['unavailable_reason']) == (
            False,
            'Text in photos cannot run here now: a model it needs is turned off.',
        )
        presets = {p['name']: p for p in body['presets']}
        assert presets['full']['available']
        assert presets['full']['stages']['ocr'] is False

    def test_a_write_that_names_a_stage_of_a_model_that_is_off_is_a_422(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        serve_models_off(monkeypatch, 'paddleocr_det_trt_uint8')
        response = library.put(URL, json={'stages': _stages('ocr'), 'expected_revision': 0})
        assert response.status_code == 422, response.text
        assert (_detail(response)['reason'], _detail(response)['stage']) == (
            'stage_not_built',
            'ocr',
        )
        assert fake.writes == []

    @pytest.mark.asyncio
    async def test_a_clone_takes_the_stage_of_a_model_that_is_off_with_it(
        self, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.services.projects import clone_settings

        serve_models_off(monkeypatch, 'paddleocr_det_trt_uint8')
        fake.seed(processing=stored_form_of('library', 'full'), revision=1)
        monkeypatch.setattr(clone_settings, 'current_project_id', lambda: PROJECT)
        monkeypatch.setattr(clone_settings, 'async_session_factory', lambda: _no_session)

        choice = await clone_settings._source_choice(
            cast('ProjectRecord', SimpleNamespace(kind='library'))
        )

        assert choice is not None
        assert 'ocr' in choice.stages

    def test_a_write_while_the_face_models_are_off_leaves_the_library_setting(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        serve_models_off(monkeypatch, 'arcface_w600k_r50_uint8')
        fake.seed(library={'faces_enabled': True}, revision=2)
        response = library.put(URL, json={'preset': 'full', 'expected_revision': 2})
        assert response.status_code == 200, response.text
        assert list(fake.writes[-1]) == ['processing']


class TestPut:
    def test_a_preset_is_stored_under_its_name(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        response = workspace.put(URL, json={'preset': 'detect_and_label', 'expected_revision': 0})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body['preset'], body['revision']) == ('detect_and_label', 1)
        assert fake.writes == [{'processing': stored_form_of('workspace', 'detect_and_label')}]
        assert workspace.get(URL).json()['stages'] == body['stages']

    def test_a_stage_set_equal_to_a_preset_stores_that_preset_else_custom(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        same = workspace.put(
            URL, json={'stages': _stages('detect', 'region'), 'expected_revision': 0}
        )
        assert same.json()['preset'] == 'detect_and_label'
        other = workspace.put(URL, json={'stages': _stages('detect'), 'expected_revision': 1})
        assert other.json()['preset'] == 'custom'
        assert fake.writes[-1]['processing']['preset'] == 'custom'

    def test_a_write_returns_the_effects_of_what_it_stored(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        body = workspace.put(
            URL, json={'preset': 'detect_and_label', 'expected_revision': 0}
        ).json()
        off = {e['feature']: e['sentence'] for e in body['effects'] if not e['available']}
        assert off['clusters'] == 'New objects are not placed in clusters.'

    def test_a_write_offers_one_backfill_step_for_each_stage_it_turned_on(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        workspace.put(URL, json={'preset': 'detect_and_label', 'expected_revision': 0})
        body = workspace.put(URL, json={'preset': 'full', 'expected_revision': 1}).json()
        steps = {s['stage']: s for s in body['backfill']}
        assert list(steps) == ['embed_crops', 'embed_frame', 'near_duplicates', 'clustering']
        crops = steps['embed_crops']['suggested_reprocess']
        assert crops['scopes'] == ['embed']
        assert crops['embed'] == {'only_missing': True, 'parts': ['crop']}
        assert steps['embed_frame']['suggested_reprocess']['embed']['parts'] == ['frame']
        assert steps['near_duplicates']['action'] == 'near_duplicates_run'
        assert steps['near_duplicates']['suggested_reprocess'] is None
        assert steps['clustering']['action'] == 'cluster_run'

    def test_a_write_that_turns_nothing_on_and_a_read_offer_no_backfill(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        assert workspace.get(URL).json()['backfill'] == []
        written = workspace.put(URL, json={'preset': 'detect_and_label', 'expected_revision': 0})
        assert written.json()['backfill'] == []
        assert workspace.get(URL).json()['backfill'] == []

    def test_a_library_that_turns_ocr_and_signals_on_offers_the_skipped_photos_only(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(library={'faces_enabled': True}, revision=1)
        library.put(URL, json={'preset': 'photo_library', 'expected_revision': 1})
        body = library.put(URL, json={'preset': 'full', 'expected_revision': 2}).json()
        steps = {s['stage']: s for s in body['backfill']}
        # the focus map of the photos measured before it existed rides the signals request
        assert steps['signals']['suggested_reprocess']['scopes'] == ['signals', 'focus']
        flt = steps['signals']['suggested_reprocess']['targets']['filter']
        assert flt == {
            'all_images': False,
            'missing_status': False,
            'analysis_pending': [],
            'analysis_skipped': ['signals'],
            'analysis_absent': ['focus'],
            'open_vocab_status': [],
        }
        # the blink and smile scores of the photos stored while the stage was off, and of every photo before it
        assert steps['expressions']['suggested_reprocess']['scopes'] == ['expressions']
        flt = steps['expressions']['suggested_reprocess']['targets']['filter']
        assert (flt['analysis_skipped'], flt['analysis_absent']) == (
            ['expressions'],
            ['expressions'],
        )
        assert steps['detect']['suggested_reprocess']['targets']['filter']['all_images'] is True

    def test_a_library_faces_write_moves_both_columns_in_one_call_and_one_revision(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(library={'language': 'en', 'faces_enabled': False}, revision=5)
        response = library.put(
            URL,
            json={'stages': _stages('detect', 'region', 'faces'), 'expected_revision': 5},
        )
        assert response.status_code == 200, response.text
        assert response.json()['revision'] == 6
        assert len(fake.writes) == 1
        change = fake.writes[0]
        assert set(change) == {'processing', 'library'}
        assert change['library'] == {'language': 'en', 'faces_enabled': True}
        assert 'faces' not in change['processing']['stages']

    def test_a_library_write_that_leaves_faces_alone_does_not_touch_the_library_column(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        response = library.put(
            URL, json={'stages': _stages('detect', 'faces'), 'expected_revision': 0}
        )
        assert response.status_code == 200, response.text
        assert set(fake.writes[0]) == {'processing'}

    def test_a_pose_only_choice_may_embed_its_crops_and_cluster(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        response = workspace.put(
            URL,
            json={
                'stages': _stages('pose', 'embed_crops', 'clustering'),
                'expected_revision': 0,
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()['preset'] == 'custom'

    def test_turning_faces_off_writes_the_library_setting_off(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        library.put(URL, json={'preset': 'detect_and_label', 'expected_revision': 0})
        assert fake.writes[0]['library'] == {'faces_enabled': False}

    @pytest.mark.parametrize('preset', ['detect_and_label', 'full'])
    def test_a_write_never_moves_the_library_faces_setting_while_the_server_has_faces_off(
        self,
        library: TestClient,
        fake: FakeSettings,
        monkeypatch: pytest.MonkeyPatch,
        preset: str,
    ) -> None:
        # the library's own wish stays for the day the server turns faces on
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        fake.seed(library={'faces_enabled': True}, revision=1)
        response = library.put(URL, json={'preset': preset, 'expected_revision': 1})
        assert response.status_code == 200, response.text
        assert set(fake.writes[0]) == {'processing'}

    def test_faces_cannot_turn_on_while_a_purge_runs(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(library={'faces_enabled': False}, revision=2)
        fake.purge_running = True
        response = library.put(URL, json={'preset': 'full', 'expected_revision': 2})
        assert response.status_code == 409
        assert _detail(response)['error'] == 'in_use'
        assert _detail(response)['message'] == people_words.PURGE_RUNNING
        assert fake.writes == []

    def test_a_purge_does_not_block_a_write_that_keeps_faces_off(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(library={'faces_enabled': False}, revision=2)
        fake.purge_running = True
        response = library.put(URL, json={'preset': 'detect_and_label', 'expected_revision': 2})
        assert response.status_code == 200, response.text

    def test_a_stale_revision_is_409_and_writes_nothing(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(revision=3)
        response = workspace.put(URL, json={'preset': 'full', 'expected_revision': 2})
        assert response.status_code == 409
        assert (_detail(response)['error'], _detail(response)['current_revision']) == (
            'revision_conflict',
            3,
        )
        assert fake.writes == []

    def test_a_write_repairs_a_stored_choice_that_breaks_the_rules(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(processing={'preset': 'full'}, revision=3)
        assert workspace.get(URL).status_code == 409
        response = workspace.put(URL, json={'preset': 'full', 'expected_revision': 3})
        assert response.status_code == 200, response.text
        assert workspace.get(URL).status_code == 200


class TestRefusals:
    """Every impossible combination is a 422 `processing_invalid` with the reason, the stage and a sentence."""

    @pytest.mark.parametrize(
        ('body', 'reason', 'stage', 'sentence'),
        [
            (
                {'stages': _stages('embed_crops')},
                'missing_dependency',
                'detect',
                'Find objects must be on first.',
            ),
            (
                {'stages': _stages('detect', 'clustering')},
                'missing_dependency',
                'embed_crops',
                'Object vectors must be on first.',
            ),
            (
                {'stages': _stages('near_duplicates')},
                'missing_dependency',
                'embed_frame',
                'Whole-photo vectors must be on first.',
            ),
            (
                {'stages': _stages('region')},
                'missing_dependency',
                'detect',
                'Find objects must be on first.',
            ),
            (
                {'stages': _stages('ocr')},
                'stage_not_supported',
                'ocr',
                'Text in photos is not available for this kind of project.',
            ),
            (
                {'preset': 'photo_library'},
                'preset_not_supported',
                'photo_library',
                'This kind of project cannot use this preset.',
            ),
            (
                {'preset': 'custom'},
                'preset_not_supported',
                'custom',
                'This kind of project cannot use this preset.',
            ),
        ],
    )
    def test_a_workspace(
        self,
        workspace: TestClient,
        fake: FakeSettings,
        body: dict,
        reason: str,
        stage: str,
        sentence: str,
    ) -> None:
        response = workspace.put(URL, json={**body, 'expected_revision': 0})
        assert response.status_code == 422, response.text
        detail = _detail(response)
        assert detail['error'] == 'processing_invalid'
        assert (detail['reason'], detail['stage'], detail['message']) == (reason, stage, sentence)
        assert fake.writes == []

    def test_faces_while_the_deployment_has_them_off(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        response = library.put(
            URL, json={'stages': _stages('embed_frame', 'faces'), 'expected_revision': 0}
        )
        assert response.status_code == 422
        assert (_detail(response)['reason'], _detail(response)['stage']) == (
            'faces_disabled',
            'faces',
        )
        assert fake.writes == []

    def test_a_preset_with_faces_is_stored_without_them_while_the_deployment_has_them_off(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        response = library.put(URL, json={'preset': 'photo_library', 'expected_revision': 0})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body['preset'], body['stages']['faces']) == ('photo_library', False)

    def test_a_library_refuses_a_missing_need_too(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        response = library.put(
            URL, json={'stages': _stages('detect', 'clustering'), 'expected_revision': 0}
        )
        assert _detail(response)['reason'] == 'missing_dependency'

    @pytest.mark.parametrize(
        'body',
        [
            {'expected_revision': 0},
            {'preset': 'full', 'stages': _stages('detect'), 'expected_revision': 0},
            {'preset': 'nonsense', 'expected_revision': 0},
            {'preset': 'full'},
            {'stages': {'detect': True}, 'expected_revision': 0},
            {'stages': {**_stages(), 'teleport': True}, 'expected_revision': 0},
            {'preset': 'full', 'expected_revision': -1},
            {'preset': 'full', 'expected_revision': 0, 'extra': 1},
        ],
    )
    def test_a_body_of_the_wrong_shape_is_refused_by_the_wire_model(
        self, workspace: TestClient, fake: FakeSettings, body: dict
    ) -> None:
        assert workspace.put(URL, json=body).status_code == 422
        assert fake.writes == []


class TestPreview:
    def test_it_answers_the_proposed_choice_and_writes_nothing(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(revision=4)
        response = workspace.post(f'{URL}/preview', json={'preset': 'detect_and_label'})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body['preset'], body['revision']) == ('detect_and_label', 4)
        assert not next(e for e in body['effects'] if e['feature'] == 'clusters')['available']
        assert fake.writes == []
        assert workspace.get(URL).json()['preset'] == 'full'

    def test_it_shows_plates_as_a_read_after_the_write_would_and_never_writes_them(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.services.curation import stage_switches

        body = library.post(f'{URL}/preview', json={'preset': 'detect_and_label'}).json()
        assert (body['preset'], body['stages']['plates']) == ('detect_and_label', True)
        row = next(r for r in body['stage_rows'] if r['stage'] == 'plates')
        assert row['note'] == 'Plate reading is switched in the privacy settings, not here.'

        async def off(_session: Any, _project: Any) -> str:
            return 'off'

        monkeypatch.setattr(stage_switches, 'project_mode', off)
        again = library.post(f'{URL}/preview', json={'preset': 'detect_and_label'}).json()
        assert again['stages']['plates'] is False
        stages = {**_stages('detect', 'plates'), 'faces': False}
        put = library.put(URL, json={'stages': stages, 'expected_revision': 0})
        assert put.status_code == 200, put.text
        assert 'plates' not in fake.writes[-1]['processing']['stages']
        assert put.json()['stages']['plates'] is False

    def test_it_shows_why_a_set_is_refused(self, workspace: TestClient, fake: FakeSettings) -> None:
        response = workspace.post(f'{URL}/preview', json={'stages': _stages('clustering')})
        assert response.status_code == 422
        assert _detail(response)['reason'] == 'missing_dependency'
        assert fake.writes == []

    def test_it_needs_no_revision_and_refuses_one(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        body = {'preset': 'full', 'expected_revision': 0}
        assert workspace.post(f'{URL}/preview', json=body).status_code == 422

    def test_it_is_declared_read_only(self) -> None:
        from _full_app import full_openapi

        spec = full_openapi()
        op = spec['paths']['/curation/projects/{project}/processing/preview']['post']
        assert op.get('x-read-only') is not None or 'x-op-read-only' in op or op.get('x-readonly')


def stored_form_of(kind: ChoiceKind, preset: PresetName) -> dict:
    from src.domain.processing_choice import resolve_choice

    return stored_form(resolve_choice(kind, preset=preset, allowed=faces_switch(True)))


class TestClone:
    """A settings clone carries the stages but `faces` and refuses, before any write, a set the target cannot run."""

    @staticmethod
    def _source(kind: ChoiceKind, preset: PresetName):
        from src.domain.processing_choice import resolve_choice

        return resolve_choice(kind, preset=preset, allowed=faces_switch(True))

    def test_faces_is_not_carried(self) -> None:
        from src.services.curation.processing_store import carried_stages

        assert 'faces' not in carried_stages(self._source('library', 'full'))
        assert 'embed_frame' in carried_stages(self._source('library', 'full'))

    def test_a_library_choice_with_text_cannot_be_cloned_into_a_workspace(self) -> None:
        from src.domain.stage_choice import ChoiceError
        from src.services.curation.processing_store import check_clone

        with pytest.raises(ChoiceError) as err:
            check_clone(self._source('library', 'full'), 'workspace')
        assert (err.value.reason, err.value.stage) == ('stage_not_supported', 'expressions')

    def test_a_choice_both_kinds_can_run_clones_across_kinds(
        self,
    ) -> None:  # smoke: a choice both kinds can run clones across kinds
        from src.services.curation.processing_store import check_clone

        check_clone(self._source('library', 'detect_cluster_label'), 'workspace')
        check_clone(self._source('workspace', 'full'), 'library')

    @pytest.mark.asyncio
    async def test_a_clone_into_a_library_never_moves_its_faces_switch(
        self, fake: FakeSettings
    ) -> None:
        from src.services.curation import processing_store

        fake.seed(library={'faces_enabled': False}, revision=3)
        session: Any = None  # the fake repository takes no session
        await processing_store.clone_choice(
            session, PROJECT, 'library', self._source('workspace', 'detect_cluster_label')
        )
        assert set(fake.writes[0]) == {'processing'}
        doc = fake.writes[0]['processing']
        assert 'faces' not in doc['stages']
        assert doc['preset'] == 'detect_cluster_label'

    @pytest.mark.asyncio
    async def test_a_refused_clone_writes_nothing_at_all(
        self, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.core.exceptions import RequestRejectedError
        from src.services.curation import processing_store, settings_store
        from src.services.projects import clone_settings

        written: list[str] = []

        async def refuse_read(*_a: Any, **_k: Any) -> Any:
            return SimpleNamespace(
                choice=self._source('library', 'full'),
                row=SimpleNamespace(processing={'x': 1}),
            )

        async def settings(**_k: Any) -> dict[str, Any]:
            return {'defaults': {}, 'revision': 1}

        async def policy() -> Any:
            return SimpleNamespace(revision=0)

        async def update(*_a: Any, **_k: Any) -> None:
            written.append('defaults')

        @asynccontextmanager
        async def session_factory_cm() -> AsyncIterator[None]:
            yield None

        monkeypatch.setattr(processing_store, 'read', refuse_read)
        monkeypatch.setattr(clone_settings, 'async_session_factory', lambda: session_factory_cm)
        monkeypatch.setattr(clone_settings, 'current_project_id', lambda: PROJECT)
        monkeypatch.setattr(clone_settings, 'get_ingest_policy', policy)
        monkeypatch.setattr(clone_settings, 'get_vlm_policy', policy)
        monkeypatch.setattr(settings_store, 'get_curation_settings', settings)
        monkeypatch.setattr(settings_store, 'update_curation_settings', update)

        def record(kind: str) -> Any:
            return SimpleNamespace(kind=kind)

        with pytest.raises(RequestRejectedError) as err:
            await clone_settings.clone_settings_document(
                source=record('library'), target_record=record('workspace')
            )
        assert err.value.status_code == 422
        assert err.value.detail['error'] == 'processing_invalid'
        assert (err.value.detail['reason'], err.value.detail['stage']) == (
            'stage_not_supported',
            'expressions',
        )
        assert written == []
        assert fake.writes == []


def test_the_pose_backfill_reads_the_stage_off_rows_and_the_pending_ones_an_import_left() -> None:
    from src.services.curation.processing_backfill import backfill_steps

    [step] = backfill_steps(['pose'], 'workspace')
    assert step.suggested_reprocess is not None
    flt = step.suggested_reprocess.targets.filter
    assert (flt.analysis_pending, flt.analysis_skipped) == (['pose'], ['pose'])


def test_every_backfill_request_is_one_the_reprocess_route_takes() -> None:
    from src.domain.processing_choice import STAGES as ALL
    from src.services.curation.processing_backfill import backfill_steps
    from src.services.curation.reprocess_models import ReprocessRequest

    steps = backfill_steps(ALL, 'library')
    # previews render on first view, plates are found by the plate job's own work list, and the faces of a workspace's
    # photos stored before `face_traits` was on have no backfill yet (card F7a built the write at ingest only)
    # ``obb`` gets its backfill with the reprocess scope, a later commit of this lane
    assert [s.stage for s in steps] == [
        s for s in ALL if s not in {'previews', 'plates', 'face_traits', 'obb'}
    ]
    for step in steps:
        assert (step.suggested_reprocess is None) != (step.action is None)
        if step.suggested_reprocess is not None:
            request = ReprocessRequest.model_validate(step.suggested_reprocess.model_dump())
            assert request.targets.filter is not None
            assert not request.targets.filter.is_empty()


@pytest.mark.parametrize(('kind', 'level'), [('library', 'image'), ('workspace', 'item')])
def test_a_run_step_carries_the_request_its_route_takes(kind: ChoiceKind, level: str) -> None:
    """The client posts what the step carries: the level of a near-duplicate run follows the kind of
    project, the cluster run is of the boxes, and a reprocess step carries neither."""
    from src.domain.processing_choice import STAGES as ALL
    from src.schemas.curation.cluster_partitions import ClusterRunRequest
    from src.schemas.curation.near_duplicates import NearDupRunRequest
    from src.services.curation.processing_backfill import backfill_steps

    by_action = {s.action: s for s in backfill_steps(ALL, kind) if s.action}
    near, cluster = by_action['near_duplicates_run'], by_action['cluster_run']
    assert near.near_duplicates_request == NearDupRunRequest(level=level, mode='full')
    assert near.cluster_request is None
    assert cluster.cluster_request == ClusterRunRequest(target='region_box')
    assert cluster.near_duplicates_request is None
    for step in backfill_steps(ALL, kind):
        if step.action is None:
            assert step.near_duplicates_request is None
            assert step.cluster_request is None


class TestWorkspaceFaceTraits:
    """The stage `face_traits` of a workspace over the routes (plan 17 section 3.6, card F7a)."""

    ON = {
        'preset': 'custom',
        'stages': {**_stages('detect', 'face_traits'), 'faces': False, 'plates': False},
    }

    def _put(self, client: TestClient, revision: int, **stages: bool) -> Any:
        body = {'stages': {**_stages('detect'), **stages, 'faces': False, 'plates': False}}
        return client.put(URL, json={**body, 'expected_revision': revision})

    def test_it_is_served_off_and_available_while_the_server_allows_faces(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        body = workspace.get(URL).json()
        row = next(r for r in body['stage_rows'] if r['stage'] == 'face_traits')
        assert (row['on'], row['available'], row['needs']) == (False, True, ['detect'])
        assert row['needed_by'] == []
        assert body['stages']['face_traits'] is False

    def test_it_is_unavailable_while_the_server_has_faces_off(
        self, workspace: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        row = next(
            r for r in workspace.get(URL).json()['stage_rows'] if r['stage'] == 'face_traits'
        )
        assert row['available'] is False
        assert row['unavailable_reason'] == 'Face recognition is off for this server.'

    def test_a_library_does_not_offer_it(self, library: TestClient, fake: FakeSettings) -> None:
        row = next(r for r in library.get(URL).json()['stage_rows'] if r['stage'] == 'face_traits')
        assert row['available'] is False
        assert (
            row['unavailable_reason']
            == 'Eyes and smiles for filters is not available for this kind of project.'
        )

    def test_it_is_stored_and_read_back_on(self, workspace: TestClient, fake: FakeSettings) -> None:
        response = self._put(workspace, 0, face_traits=True)
        assert response.status_code == 200, response.text
        assert response.json()['stages']['face_traits'] is True
        assert fake.writes[0]['processing']['stages']['face_traits'] is True
        assert workspace.get(URL).json()['stages']['face_traits'] is True

    def test_a_write_naming_it_is_refused_while_the_server_has_faces_off(
        self, workspace: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        response = self._put(workspace, 0, face_traits=True)
        assert response.status_code == 422
        assert _detail(response)['reason'] == 'faces_disabled'
        assert fake.writes == []

    def test_a_stored_one_stores_nothing_while_the_server_has_faces_off(
        self, workspace: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self._put(workspace, 0, face_traits=True).status_code == 200
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        assert workspace.get(URL).json()['stages']['face_traits'] is False

    def test_it_cannot_turn_on_while_a_faces_purge_runs(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        fake.purge_running = True
        response = self._put(workspace, 0, face_traits=True)
        assert response.status_code == 409
        assert _detail(response)['error'] == 'in_use'
        assert fake.writes == []

    def test_a_purge_does_not_block_a_write_that_leaves_it_off(
        self, workspace: TestClient, fake: FakeSettings
    ) -> None:
        fake.purge_running = True
        assert self._put(workspace, 0).status_code == 200
