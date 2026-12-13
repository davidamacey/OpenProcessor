"""`GET/PUT /processing/video` and `POST /processing/video/preview` over a fake settings repository (no database).

The fake keeps the behaviour the routes lean on: one settings revision that every write must present. The row, the
lock and the plan are the `db` tier's (pending the wave run). The facts the choice is checked against (which detectors
are installed and their classes) are a fixed set here; reading them from the model repository is
``test_video_processing_facts.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _switch_sets import faces_switch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation._processing_fakes import PROJECT, FakeSettings, _no_tx
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.clients.video_engine import ReplicaStatus
from src.domain.video_choice import VideoFacts, stored_video_form


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

URL = '/curation/projects/default/processing/video'
DEFAULT = 'yolo26_small_trt'
FACTS = VideoFacts(
    default_detector=DEFAULT,
    detectors={DEFAULT: ('person', 'car', 'traffic light'), 'plate_det': ('plate',)},
    not_detect=frozenset({'pose_model'}),
    pose_installed=False,
    segmenter_configured=False,
)
FULL = {'detect', 'faces', 'embed_frame', 'ocr'}
CUSTOM_DOC: dict[str, Any] = {
    'preset': 'custom',
    'stages': {
        'detect': False,
        'embed_frame': True,
        'ocr': True,
        'pose': False,
        'open_vocab': False,
    },
    'detector': None,
    'classes': [],
    'sample_every_s': 2.0,
    'keep_stills': False,
}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeSettings:
    from src.services.curation import (
        processing_store,
        processing_video,
        processing_view,
        stage_switches,
    )

    repo = FakeSettings()
    monkeypatch.setattr(processing_store.settings_repo, 'get_settings', repo.get_settings)
    monkeypatch.setattr(processing_store.settings_repo, 'put_settings', repo.put_settings)
    monkeypatch.setattr(processing_store, 'project_tx', _no_tx)
    monkeypatch.setattr(processing_video, 'project_tx', _no_tx)
    monkeypatch.setattr(processing_view, 'project_tx', _no_tx)

    async def mode(_session: Any, _project: Any) -> str:
        return 'raw'

    async def no_profile(_session: Any, _project: Any) -> None:
        return None

    monkeypatch.setattr(processing_view, 'project_mode', mode)
    monkeypatch.setattr(stage_switches, 'project_mode', mode)
    monkeypatch.setattr(processing_view, 'active_region_profile', no_profile)

    async def facts() -> VideoFacts:
        return FACTS

    monkeypatch.setattr(processing_video.video_processing_facts, 'gather', facts)

    async def answering_engine() -> list[ReplicaStatus]:
        return [ReplicaStatus('video-engine-0:50051', pb.EngineStatus(ready=True, tasks_version=2))]

    async def nobody_waits(_session: Any, _project: Any) -> dict[str, int]:
        return {}

    monkeypatch.setattr(processing_video, 'engine_statuses', answering_engine)
    monkeypatch.setattr(processing_video, 'waiting_by_reason', nobody_waits)
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    return repo


def _client(monkeypatch: pytest.MonkeyPatch, kind: str) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import processing as router_module, router as curation_router
    from src.services.library import scope

    record = SimpleNamespace(kind=kind, slug='default')
    monkeypatch.setattr(router_module, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(scope, 'current_project', lambda: SimpleNamespace(record=record))
    # the photo route of the same router reads the kind from its own binding
    monkeypatch.setattr(router_module, 'current_project', lambda: SimpleNamespace(record=record))

    async def no_database() -> AsyncIterator[None]:
        yield None

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = no_database
    return TestClient(app)


@pytest.fixture
def library(fake: FakeSettings, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return _client(monkeypatch, 'library')


@pytest.fixture
def workspace(fake: FakeSettings, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return _client(monkeypatch, 'workspace')


def _detail(response: Any) -> dict[str, Any]:
    return response.json()['detail']


def _on(body: dict[str, Any]) -> set[str]:
    return {s for s, v in body['stages'].items() if v}


class TestGet:
    def test_a_library_with_no_choice_reads_as_full_with_today_s_settings(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        body = library.get(URL).json()
        assert (body['preset'], body['revision'], _on(body)) == ('full', 0, FULL)
        assert (body['detector'], body['classes'], body['sample_every_s'], body['keep_stills']) == (
            None,
            [],
            2.0,
            False,
        )
        assert body['intervals'] == [1.0, 2.0, 5.0, 10.0]
        assert body['backfill'] == []
        assert fake.writes == []

    def test_the_view_serves_every_decision(self, library: TestClient) -> None:
        body = library.get(URL).json()
        rows = {r['stage']: r for r in body['stage_rows']}
        assert list(rows) == ['detect', 'faces', 'embed_frame', 'ocr', 'pose', 'open_vocab']
        for stage in ('detect', 'faces', 'embed_frame', 'ocr'):
            assert rows[stage]['available'] is True
            assert rows[stage]['unavailable_reason'] is None
            assert rows[stage]['label']
            assert rows[stage]['description']
        for stage in ('pose', 'open_vocab'):
            assert rows[stage]['available'] is False
            assert rows[stage]['unavailable_reason']
        assert {p['name']: p['available'] for p in body['presets']} == {
            'full': True,
            'find_in_videos': True,
            'label_objects': True,
            'custom': True,
        }
        presets = {p['name']: p for p in body['presets']}
        assert presets['custom']['stages'] is None
        assert {s for s, v in presets['find_in_videos']['stages'].items() if v} == {
            'faces',
            'embed_frame',
            'ocr',
        }
        effects = {e['feature']: e for e in body['effects']}
        assert set(effects) == {
            'video_objects',
            'video_people',
            'video_meaning',
            'video_text',
            'video_poses',
            'video_prompts',
        }
        assert effects['video_objects']['available'] is True
        assert effects['video_objects']['sentence'] is None
        assert effects['video_poses']['available'] is False
        assert effects['video_poses']['sentence']
        assert body['detectors'] == [
            {
                'model': DEFAULT,
                'label': body['detectors'][0]['label'],
                'classes': ['person', 'car', 'traffic light'],
                'default': True,
            },
            {
                'model': 'plate_det',
                'label': body['detectors'][1]['label'],
                'classes': ['plate'],
                'default': False,
            },
        ]

    def test_the_photo_view_links_to_the_video_section_and_says_whether_a_task_is_on(
        self, library: TestClient
    ) -> None:
        # the photo route is the same router; its `video` row now reads the video choice
        linked = {x['key']: x for x in library.get(URL.removesuffix('/video')).json()['linked']}
        assert (linked['video']['on'], linked['video']['section']) == (True, 'video')
        assert 'video section' in linked['video']['sentence']

    def test_a_stored_choice_reads_back(self, library: TestClient, fake: FakeSettings) -> None:
        fake.seed(
            revision=3,
            video_processing={
                **CUSTOM_DOC,
                'stages': {**CUSTOM_DOC['stages'], 'detect': True},
                'detector': 'plate_det',
                'classes': ['plate'],
                'sample_every_s': 5.0,
                'keep_stills': True,
            },
        )
        body = library.get(URL).json()
        # the preset name comes from the set: detect, text, vectors and the library's faces are `full`
        assert (body['preset'], body['revision'], body['detector'], body['classes']) == (
            'full',
            3,
            'plate_det',
            ['plate'],
        )
        assert (body['sample_every_s'], body['keep_stills']) == (5.0, True)
        assert _on(body) == {'detect', 'embed_frame', 'ocr'} | {'faces'}

    def test_a_workspace_is_refused_because_it_holds_no_videos(self, workspace: TestClient) -> None:
        response = workspace.get(URL)
        assert response.status_code == 409
        assert _detail(response)['error'] == 'project_not_library'

    def test_faces_are_off_while_the_library_or_the_server_says_so_and_the_row_says_which(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake.seed(library={'faces_enabled': False})
        body = library.get(URL).json()
        faces = next(r for r in body['stage_rows'] if r['stage'] == 'faces')
        assert (body['preset'], _on(body)) == ('full', FULL - {'faces'})
        assert faces['available'] is False
        assert 'library' in faces['unavailable_reason']
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        fake.seed(library={'faces_enabled': True})
        faces = next(r for r in library.get(URL).json()['stage_rows'] if r['stage'] == 'faces')
        assert 'server' in faces['unavailable_reason']

    def test_a_stored_detector_that_lost_its_model_still_reads_and_the_row_says_so(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(
            video_processing={
                **CUSTOM_DOC,
                'stages': {**CUSTOM_DOC['stages'], 'detect': True},
                'detector': 'removed_model',
            }
        )
        response = library.get(URL)
        assert response.status_code == 200
        detect = next(r for r in response.json()['stage_rows'] if r['stage'] == 'detect')
        assert detect['available'] is False
        assert 'not installed' in detect['unavailable_reason']

    def test_a_video_task_that_runs_although_the_photo_task_is_off_is_said(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        from src.domain.processing_choice import resolve_choice, stored_form

        no_text = resolve_choice(
            'library',
            stages=['detect', 'region', 'embed_crops', 'embed_frame', 'clustering'],
            allowed=faces_switch(True),
        )
        fake.seed(processing=stored_form(no_text))
        assert library.get(URL).json()['not_followed'] == [
            'Videos read text although new photos do not.'
        ]
        fake.seed()
        assert library.get(URL).json()['not_followed'] == []

    @pytest.mark.parametrize(
        'document',
        [
            [],
            {'preset': 'full'},
            {**CUSTOM_DOC, 'sample_every_s': 3.0},
            {**CUSTOM_DOC, 'extra': 1},
        ],
    )
    def test_a_stored_document_that_breaks_the_rules_is_refused_with_the_revision_to_repair_it(
        self, library: TestClient, fake: FakeSettings, document: Any
    ) -> None:
        fake.seed(revision=6, video_processing=document)
        response = library.get(URL)
        assert response.status_code == 409
        detail = _detail(response)
        assert (detail['error'], detail['current_revision']) == ('processing_invalid', 6)
        assert detail['reason'] in {'stored_malformed', 'bad_interval'}
        assert detail['reason'] in {'stored_malformed', 'bad_interval'}


class TestPut:
    def test_a_preset_is_stored_under_its_name_and_the_revision_moves(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        response = library.put(URL, json={'preset': 'find_in_videos', 'expected_revision': 0})
        assert response.status_code == 200
        body = response.json()
        assert (body['preset'], body['revision'], _on(body)) == (
            'find_in_videos',
            1,
            {'faces', 'embed_frame', 'ocr'},
        )
        assert len(fake.writes) == 1
        assert set(fake.writes[0]) == {'video_processing'}
        assert fake.writes[0]['video_processing']['preset'] == 'find_in_videos'
        assert 'faces' not in fake.writes[0]['video_processing']['stages']

    def test_a_custom_set_with_a_detector_classes_and_interval(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        stages = dict.fromkeys(
            ['detect', 'faces', 'embed_frame', 'ocr', 'pose', 'open_vocab'], False
        )
        stages['detect'] = True
        response = library.put(
            URL,
            json={
                'stages': stages,
                'detector': 'plate_det',
                'classes': ['Plate'],
                'sample_every_s': 10.0,
                'keep_stills': True,
                'expected_revision': 0,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        # detect alone with the stills kept is the preset label_objects; the library's faces are on, but a switched
        # stage is ignored in the name
        assert (body['preset'], body['detector'], body['classes'], body['sample_every_s']) == (
            'label_objects',
            'plate_det',
            ['plate'],
            10.0,
        )
        written = fake.writes[0]['video_processing']
        assert written == {
            'preset': 'label_objects',
            'stages': {
                'detect': True,
                'embed_frame': False,
                'ocr': False,
                'pose': False,
                'open_vocab': False,
            },
            'detector': 'plate_det',
            'classes': ['plate'],
            'sample_every_s': 10.0,
            'keep_stills': True,
        }
        assert library.get(URL).json()['classes'] == ['plate']

    def test_detect_alone_with_the_stills_off_is_custom_and_the_preset_sets_the_stills(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        only = {
            **dict.fromkeys(['detect', 'faces', 'embed_frame', 'ocr', 'pose', 'open_vocab'], False),
            'detect': True,
        }
        off = library.put(URL, json={'stages': only, 'expected_revision': 0})
        assert off.status_code == 200, off.text
        assert (off.json()['preset'], off.json()['keep_stills']) == ('custom', False)
        picked = library.put(URL, json={'preset': 'label_objects', 'expected_revision': 1})
        assert picked.status_code == 200, picked.text
        assert picked.json()['keep_stills'] is True
        stored = fake.writes[-1]['video_processing']
        assert (stored['preset'], stored['keep_stills']) == ('label_objects', True)

    def test_turning_stages_on_serves_a_step_for_each_stage_the_write_turned_on(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        # CUSTOM_DOC has embed_frame and ocr on and detect off; `full` turns detect on
        fake.seed(video_processing=CUSTOM_DOC, revision=2)
        body = library.put(URL, json={'preset': 'full', 'expected_revision': 2}).json()
        assert _on(body) >= {'detect', 'embed_frame', 'ocr'}
        assert [(s['stage'], s['action'], s['request']) for s in body['backfill']] == [
            ('detect', 'videos_reanalyse', {'missing_stage': 'detect'})
        ]

    def test_every_served_backfill_request_is_a_body_the_analyze_route_takes(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        from src.schemas.curation.library_video import VideoAnalyseRequest

        fake.seed(
            video_processing={
                **CUSTOM_DOC,
                'stages': {**CUSTOM_DOC['stages'], 'embed_frame': False, 'ocr': False},
            },
            revision=2,
        )
        body = library.put(URL, json={'preset': 'full', 'expected_revision': 2}).json()
        assert {s['stage'] for s in body['backfill']} >= {'detect', 'embed_frame', 'ocr'}
        for step in body['backfill']:
            parsed = VideoAnalyseRequest.model_validate(step['request'])
            assert parsed.missing_stage == step['stage']
            assert parsed.selection is None

    def test_a_write_that_turns_nothing_on_serves_no_step(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(video_processing=CUSTOM_DOC, revision=2)
        body = library.put(URL, json={'preset': 'find_in_videos', 'expected_revision': 2}).json()
        assert body['backfill'] == []

    def test_a_stage_turned_on_while_no_engine_runs_the_set_says_videos_will_wait(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.services.curation import processing_video

        async def none_answer() -> list[Any]:
            return []

        monkeypatch.setattr(processing_video, 'engine_statuses', none_answer)
        rows = {r['stage']: r for r in library.get(URL).json()['stage_rows']}
        assert (
            rows['detect']['engine_note'] == 'No video engine here can run this; videos will wait.'
        )
        assert rows['pose']['engine_note'] is None, 'a stage that is off carries no note'

    def test_with_no_engine_client_the_page_says_nothing_about_engines(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Analysis off (or a wrong engine setting): there is no engine to wait for, so no stage carries a note."""
        from src.services.curation import processing_video

        async def no_client() -> None:
            return None

        monkeypatch.setattr(processing_video, 'engine_statuses', no_client)
        assert all(r['engine_note'] is None for r in library.get(URL).json()['stage_rows'])

    def test_the_videos_refused_are_counted_by_reason(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.services.curation import processing_video

        async def counts(_s: Any, _p: Any) -> dict[str, int]:
            return {'would_drop_outputs': 1, 'model_missing': 3}

        monkeypatch.setattr(processing_video, 'waiting_by_reason', counts)
        waiting = library.get(URL).json()['waiting']
        assert [(w['reason'], w['videos']) for w in waiting] == [
            ('model_missing', 3),
            ('would_drop_outputs', 1),
        ]
        assert waiting[0]['sentence'].startswith('3 videos wait.')

    def test_the_photo_backfill_step_knows_no_video_action(self) -> None:
        from src.schemas.curation.processing import BackfillStep, VideoBackfillStep

        photo = BackfillStep.model_json_schema()
        assert 'request' not in photo['properties']
        assert 'videos_reanalyse' not in str(photo['properties']['action'])
        video = VideoBackfillStep.model_json_schema()
        assert 'request' in video['properties']
        assert 'videos_reanalyse' in str(video['properties']['action'])

    @pytest.mark.parametrize(
        'body',
        [
            {'preset': 'full', 'detector': ''},
            {'preset': 'full', 'detector': 'x' * 65},
            {'preset': 'full', 'classes': ['']},
            {'preset': 'full', 'classes': ['c' * 129]},
            {'preset': 'full', 'classes': [f'c{i}' for i in range(5001)]},
        ],
    )
    def test_a_detector_name_a_class_name_and_the_class_list_are_bounded(
        self, library: TestClient, fake: FakeSettings, body: dict[str, Any]
    ) -> None:
        for url, payload in (
            (URL, {**body, 'expected_revision': 0}),
            (f'{URL}/preview', body),
        ):
            response = (library.put if url == URL else library.post)(url, json=payload)
            assert response.status_code == 422, (url, body)
        assert fake.writes == []

    def test_a_model_manifest_that_cannot_be_read_is_a_named_refusal_not_a_500(
        self, library: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.services.curation import processing_video
        from src.services.curation.video_processing_facts import ModelUnreadableError

        async def broken() -> VideoFacts:
            raise ModelUnreadableError('plate_det')

        monkeypatch.setattr(processing_video.video_processing_facts, 'gather', broken)
        for response in (
            library.get(URL),
            library.put(URL, json={'preset': 'full', 'expected_revision': 0}),
            library.post(f'{URL}/preview', json={'preset': 'full'}),
        ):
            assert response.status_code == 409
            detail = _detail(response)
            assert (detail['error'], detail['model']) == ('model_manifest_unreadable', 'plate_det')
            assert 'plate_det' in detail['message']

    def test_a_stale_revision_is_409_and_writes_nothing(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(revision=5)
        response = library.put(URL, json={'preset': 'full', 'expected_revision': 4})
        assert response.status_code == 409
        detail = _detail(response)
        assert (detail['error'], detail['current_revision']) == ('revision_conflict', 5)
        assert fake.writes == []

    @pytest.mark.parametrize(
        ('body', 'reason', 'stage'),
        [
            ({'stages': {'pose': True}}, 'missing_dependency', 'keep_stills'),
            (
                {'preset': 'label_objects', 'keep_stills': False},
                'missing_dependency',
                'keep_stills',
            ),
            ({'stages': {'pose': True}, 'keep_stills': True}, 'model_missing', 'pose'),
            ({'stages': {'open_vocab': True}}, 'missing_dependency', 'keep_stills'),
            ({'stages': {'open_vocab': True}, 'keep_stills': True}, 'model_missing', 'open_vocab'),
            ({'preset': 'custom'}, 'preset_not_supported', 'custom'),
            ({'preset': 'full', 'sample_every_s': 3.0}, 'bad_interval', '3.0'),
            ({'preset': 'full', 'detector': 'nothing_here'}, 'model_missing', 'detect'),
            ({'preset': 'full', 'detector': 'pose_model'}, 'detector_not_detect', 'pose_model'),
            ({'preset': 'full', 'classes': ['dog']}, 'unknown_class', 'dog'),
            (
                {'preset': 'full', 'detector': 'plate_det', 'classes': ['car']},
                'unknown_class',
                'car',
            ),
        ],
    )
    def test_a_choice_that_cannot_run_as_written_is_refused_with_the_reason_and_nothing_stored(
        self, library: TestClient, fake: FakeSettings, body: dict[str, Any], reason: str, stage: str
    ) -> None:
        if 'stages' in body:
            body = {
                **body,
                'stages': {
                    **dict.fromkeys(
                        ['detect', 'faces', 'embed_frame', 'ocr', 'pose', 'open_vocab'], False
                    ),
                    **body['stages'],
                },
            }
        response = library.put(URL, json={**body, 'expected_revision': 0})
        assert response.status_code == 422, response.text
        detail = _detail(response)
        assert (detail['error'], detail['reason'], detail['stage']) == (
            'processing_invalid',
            reason,
            stage,
        )
        assert fake.writes == []

    def test_faces_cannot_be_chosen_past_either_switch_and_the_library_setting_is_never_written(
        self, library: TestClient, fake: FakeSettings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stages = dict.fromkeys(
            ['detect', 'faces', 'embed_frame', 'ocr', 'pose', 'open_vocab'], False
        )
        stages['faces'] = True
        fake.seed(library={'faces_enabled': False})
        response = library.put(URL, json={'stages': stages, 'expected_revision': 1})
        assert (response.status_code, _detail(response)['reason']) == (422, 'faces_disabled')
        monkeypatch.setenv('OP_FACES_ENABLED', 'false')
        fake.seed(library={'faces_enabled': True})
        response = library.put(URL, json={'stages': stages, 'expected_revision': 1})
        assert (response.status_code, _detail(response)['reason']) == (422, 'faces_disabled')
        # a preset leaves faces out instead, and the library's own setting stays as it is
        response = library.put(URL, json={'preset': 'full', 'expected_revision': 1})
        assert response.status_code == 200
        assert _on(response.json()) == {'detect', 'embed_frame', 'ocr'}
        assert set(fake.writes[-1]) == {'video_processing'}
        assert fake.row is not None
        assert fake.row.library == {'faces_enabled': True}

    def test_exactly_one_of_a_preset_and_a_stage_set(self, library: TestClient) -> None:
        assert library.put(URL, json={'expected_revision': 0}).status_code == 422
        both = {
            'preset': 'full',
            'stages': dict.fromkeys(
                ['detect', 'faces', 'embed_frame', 'ocr', 'pose', 'open_vocab'], False
            ),
        }
        assert library.put(URL, json={**both, 'expected_revision': 0}).status_code == 422
        assert library.put(URL, json={'preset': 'full'}).status_code == 422  # no revision
        assert (
            library.put(URL, json={'preset': 'full', 'expected_revision': 0, 'x': 1}).status_code
            == 422
        )

    def test_a_write_repairs_a_broken_stored_choice(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(revision=4, video_processing={'nonsense': True})
        assert library.get(URL).status_code == 409
        response = library.put(URL, json={'preset': 'full', 'expected_revision': 4})
        assert response.status_code == 200
        assert response.json()['backfill'] == []  # no "before" to compare with
        assert library.get(URL).status_code == 200

    def test_a_workspace_is_refused(self, workspace: TestClient, fake: FakeSettings) -> None:
        response = workspace.put(URL, json={'preset': 'full', 'expected_revision': 0})
        assert (response.status_code, _detail(response)['error']) == (409, 'project_not_library')
        assert fake.writes == []


class TestPreview:
    def test_a_proposal_is_viewed_and_written_nowhere(
        self, library: TestClient, fake: FakeSettings
    ) -> None:
        fake.seed(revision=3)
        response = library.post(f'{URL}/preview', json={'preset': 'find_in_videos'})
        assert response.status_code == 200
        body = response.json()
        assert (body['preset'], body['revision'], body['backfill']) == ('find_in_videos', 3, [])
        no_detect = next(e for e in body['effects'] if e['feature'] == 'video_objects')
        assert no_detect['available'] is False
        assert 'not found' in no_detect['sentence']
        assert fake.writes == []

    def test_a_refused_proposal_says_why(self, library: TestClient, fake: FakeSettings) -> None:
        response = library.post(f'{URL}/preview', json={'preset': 'full', 'classes': ['dog']})
        assert response.status_code == 422
        assert _detail(response)['reason'] == 'unknown_class'
        assert fake.writes == []

    def test_a_workspace_is_refused(self, workspace: TestClient) -> None:
        response = workspace.post(f'{URL}/preview', json={'preset': 'full'})
        assert (response.status_code, _detail(response)['error']) == (409, 'project_not_library')


def test_a_stored_form_is_what_the_routes_write() -> None:
    from src.domain.video_choice import resolve_video_choice

    choice = resolve_video_choice(preset='full', allowed=faces_switch(True), facts=FACTS)
    assert stored_video_form(choice)['stages'] == {
        'detect': True,
        'embed_frame': True,
        'ocr': True,
        'pose': False,
        'open_vocab': False,
    }


def test_the_isolation_sweep_calls_the_video_routes_as_library_routes() -> None:
    """The three routes are a library's, outside `/library/`: the sweep must refuse them as a workspace and call them
    against the library world (a request, and either a refusal or "writes nothing" for each write), not skip them."""
    from fastapi.routing import APIRoute

    from curation.cross_project_leak import _route_tables as tables
    from src.routers.curation import router as curation_router

    keys = {
        (method, route.path)
        for route in curation_router.routes
        if isinstance(route, APIRoute)
        for method in route.methods or ()
        if route.path.startswith('/processing/video')
    }
    assert keys == {
        ('GET', '/processing/video'),
        ('PUT', '/processing/video'),
        ('POST', '/processing/video/preview'),
    }
    assert not any(path.startswith(tables.POSTGRES_BACKED_PREFIXES) for _m, path in keys)
    for method, path in keys:
        assert tables.is_library_route(path), path
        if method == 'GET':
            continue
        assert (method, path) in tables.LIBRARY_REQUESTS, (method, path)
        assert (method, path) in {*tables.LIBRARY_NO_WRITE, *tables.LIBRARY_REFUSED}, (method, path)
    # a stale write is a revision conflict (the library's settings row exists by then), which writes nothing
    assert tables.LIBRARY_REFUSED[('PUT', '/processing/video')][:2] == (409, 'revision_conflict')
