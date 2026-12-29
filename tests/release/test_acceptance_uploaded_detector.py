"""acceptance_run.sh ``uploaded_detector`` against the fake HTTP server: an uploaded detector is listed, runs in a
workspace's ingest beside the default detector, is refused while turned off, and is deleted."""

from __future__ import annotations

import json
import time
from typing import Any, cast

import pytest

from tests.release.test_acceptance_run import SLUG, _happy_routes, by_name, run


NAME = 'acc_up_acc_test'
BUILTIN = 'yolo26_small_trt'
LIB = f'{SLUG}-models'
L = f'/curation/projects/{LIB}'
CLASSES = ['person', 'traffic light']
BOTH = (NAME, BUILTIN)


@pytest.fixture
def images(tmp_path):
    d = tmp_path / 'images'
    d.mkdir()
    (d / 'a.jpg').write_bytes(b'x')
    return d


@pytest.fixture
def owner(tmp_path) -> dict[str, str]:
    password = tmp_path / 'owner.password'
    password.write_text('a password of the fake owner\n')
    return {
        'OP_LIVE_OWNER_EMAIL': 'owner@example.test',
        'OP_LIVE_OWNER_PASSWORD_FILE': str(password),
    }


class Server:
    """The fake deployment: the routes, and what the phase has changed on them."""

    def __init__(
        self,
        *,
        box_detectors: tuple[str, ...] = BOTH,
        export: dict[str, Any] | None = None,
        off_is_refused: bool = True,
    ) -> None:
        self.turned_off = ['plate_detector']
        self.patches: list[list[str]] = []
        self.ingested = 0
        self.library = 'absent'
        self.box_detectors = box_detectors
        self.export = export or {'status': 'completed', 'task': 'detect', 'class_names': CLASSES}
        self.off_is_refused = off_is_refused

    def routes(self) -> dict[tuple[str, str], tuple[int, object]]:
        routes = _happy_routes()
        base_create = cast('Any', routes[('POST', '/curation/projects')][1])

        def create(payload: str):
            if json.loads(payload)['slug'] != LIB:
                return base_create(payload)
            assert json.loads(payload)['kind'] == 'workspace', (
                payload
            )  # it reads the photo on the image routes
            self.library = 'active'
            return 202, {'project': {'slug': LIB, 'status': 'building'}}

        def get_library(_payload: str):
            if self.library != 'active':
                return 404, {'detail': 'nf'}
            return 200, {'slug': LIB, 'status': 'active'}

        def delete_library(_payload: str):
            self.library = 'deleted'
            return 200, {'deleted': True}

        def detect(_payload: str, query: dict):
            model = query.get('model_name', [BUILTIN])[0]
            if model == NAME and NAME in self.turned_off and self.off_is_refused:
                return 409, {'detail': {'error': 'model_disabled'}}
            return 200, {'detections': [{'class_name': 'person'}], 'model': {'name': model}}

        def upload(_payload: str):
            self.ingested += 1
            return 200, {'accepted': 1}

        def patch(payload: str, _query: dict, headers):
            # as the API: confirming the password ends the sign-in's token
            if 'st3pp3d' not in headers.get('Cookie', ''):
                return 401, {'detail': {'error': 'session_expired'}}
            body = json.loads(payload)
            assert body['expected_revision'] == 3 + len(self.patches), body
            self.turned_off = body['models']['turned_off']
            self.patches.append(self.turned_off)
            return 200, {}

        def settings(_payload: str):
            return 200, {
                'revision': 3 + len(self.patches),
                'models': {'turned_off': self.turned_off},
            }

        def index(_payload: str):
            status = 'UNAVAILABLE' if NAME in self.turned_off else 'READY'
            return 200, {'models': [{'name': NAME, 'status': status}]}

        def deactivate(payload: str):
            # as the API: turning off names the active profile, or it conflicts
            expected = json.loads(payload or '{}').get('expected_active')
            if expected != {'name': 'acc-uploaded', 'revision': 1}:
                return 409, {'detail': {'error': 'active_conflict'}}
            return 200, {}

        def login(_payload: str):
            return 200, {}, {'Set-Cookie': '__Host-op_session=s3ss10n; Path=/; Secure; HttpOnly'}

        def reauth(_payload: str):
            return 200, {}, {'Set-Cookie': '__Host-op_session=st3pp3d; Path=/; Secure; HttpOnly'}

        boxes = [
            {'kind': 'item', 'detector': d, 'class_name': None, 'label': 'Traffic Light'}
            for d in self.box_detectors
        ]
        routes.update(
            {
                ('POST', '/curation/auth/login'): (200, login),
                ('POST', '/curation/auth/reauth'): (200, reauth),
                ('POST', '/models/upload'): (200, {'task_id': 't1', 'served_name': NAME}),
                ('GET', '/models/export/t1'): (200, self.export),
                ('GET', '/models/catalog'): (
                    200,
                    {
                        'models': [
                            {
                                'name': NAME,
                                'kind': 'uploaded',
                                'on': True,
                                'task': 'detect',
                                'class_names': CLASSES,
                            }
                        ]
                    },
                ),
                ('POST', '/detect'): (200, detect),
                ('POST', '/curation/projects'): (200, create),
                ('GET', L): (200, get_library),
                ('DELETE', L): (200, delete_library),
                ('POST', f'{L}/ingest_profiles'): (201, {'name': 'acc-uploaded'}),
                ('POST', f'{L}/ingest_profiles/acc-uploaded/activate'): (200, {}),
                ('GET', f'{L}/ingest_profiles/active'): (
                    200,
                    {'active': {'name': 'acc-uploaded', 'revision': 1}},
                ),
                ('POST', f'{L}/ingest_profiles/deactivate'): (200, deactivate),
                ('GET', f'{L}/ingest/status'): (
                    200,
                    lambda _p: (200, {'total': self.ingested}),
                ),
                ('POST', f'{L}/ingest/upload'): (200, upload),
                ('GET', f'{L}/images'): (200, {'items': [{'image_id': 'i1'}]}),
                ('GET', f'{L}/images/i1'): (200, {'boxes': boxes}),
                ('GET', '/curation/admin/settings'): (200, settings),
                ('PATCH', '/curation/admin/settings'): (200, patch),
                ('GET', '/models/'): (200, index),
                ('DELETE', f'/models/{NAME}'): (200, {'message': 'deleted'}),
            }
        )
        return routes


def _walk(fake, tmp_path, images, env: dict[str, str], server: Server, *args: str):
    f = fake(server.routes())
    workdir = tmp_path / 'work'
    workdir.mkdir()
    (workdir / 'uploaded_checkpoint.pt').write_bytes(b'checkpoint')  # fetched already
    proc, data = run(
        f,
        tmp_path,
        '--only',
        'uploaded_detector',
        '--images-dir',
        str(images),
        *args,
        extra_env=dict(env),
        workdir=workdir,
    )
    return f, proc, by_name(data)['uploaded_detector']


def test_an_uploaded_detector_runs_beside_the_default_one_and_is_turned_off_and_deleted(
    fake, tmp_path, images, owner
) -> None:
    server = Server()
    f, proc, phase = _walk(fake, tmp_path, images, owner, server)

    assert phase['status'] == 'pass', proc.stdout + proc.stderr
    assert server.patches == [['plate_detector', NAME], ['plate_detector']]
    assert f.count('DELETE', f'/models/{NAME}') == 1
    [upload] = [
        body for method, path, body in f.raw if (method, path) == ('POST', '/models/upload')
    ]
    assert 'name="purpose"' in upload
    assert 'name="task"' not in upload
    # the step-up is the owner's session: no API key travels with the sign-in or the setting change
    signed = {('POST', '/curation/auth/login'), ('PATCH', '/curation/admin/settings')}
    assert [a for r, a in zip(f.requests, f.auth, strict=True) if r in signed] == [None, None, None]
    assert not (tmp_path / 'work' / 'login.json').exists()
    assert not (tmp_path / 'work' / 'session.headers').exists()
    assert server.library == 'deleted'


def test_boxes_from_the_default_detector_alone_fail_the_phase(
    fake, tmp_path, images, owner
) -> None:
    server = Server(box_detectors=(BUILTIN,))
    f, _proc, phase = _walk(fake, tmp_path, images, owner, server)

    assert phase['status'] == 'fail'
    assert f'no box of the photo comes from {NAME}' in '\n'.join(phase['evidence'])
    assert f.count('DELETE', f'/models/{NAME}') == 1, 'the failed walk still removes its model'


BUILDING = {'status': 'exporting', 'progress': 40.0, 'current_step': 'Building the engines'}


def test_an_engine_build_may_outlast_the_other_polls(fake, tmp_path, images, owner) -> None:
    polls: list[float] = []

    class Slow(Server):
        def routes(self):
            routes = super().routes()

            def export(_payload: str):
                polls.append(time.monotonic())
                done = polls[-1] - polls[0] > 3
                return 200, self.export if done else BUILDING

            routes[('GET', '/models/export/t1')] = (200, export)
            return routes

    server = Slow()
    _f, proc, phase = _walk(fake, tmp_path, images, owner, server, '--phase-timeout', '1')
    assert phase['status'] == 'pass', proc.stdout + proc.stderr
    assert any('completed after' in e for e in phase['evidence'])


def test_an_export_that_never_ends_fails_with_its_last_step(fake, tmp_path, images, owner) -> None:
    server = Server(export=BUILDING)
    f, _proc, phase = _walk(fake, tmp_path, images, owner, server, '--export-timeout', '1')
    assert phase['status'] == 'fail'
    assert "did not end within 1s, last step 'Building the engines'" in phase['message']
    assert f.count('DELETE', f'/models/{NAME}') == 1


def test_a_refused_export_fails_the_phase_with_its_code(fake, tmp_path, images, owner) -> None:
    server = Server(
        export={'status': 'failed', 'error_code': 'task_not_served', 'error': "it is 'segment'"}
    )
    _f, _proc, phase = _walk(fake, tmp_path, images, owner, server)

    assert phase['status'] == 'fail'
    assert 'task_not_served' in '\n'.join(phase['evidence'])


def test_a_turned_off_model_that_still_answers_fails_and_the_setting_is_put_back(
    fake, tmp_path, images, owner
) -> None:
    server = Server(off_is_refused=False)
    f, _proc, phase = _walk(fake, tmp_path, images, owner, server)

    assert phase['status'] == 'fail'
    assert 'wanted 409 model_disabled' in '\n'.join(phase['evidence'])
    assert server.turned_off == ['plate_detector']
    assert f.count('DELETE', f'/models/{NAME}') == 1


def test_without_the_owners_login_the_phase_fails_before_it_uploads(fake, tmp_path, images) -> None:
    server = Server()
    f, _proc, phase = _walk(fake, tmp_path, images, {}, server)

    assert phase['status'] == 'fail'
    assert 'OP_LIVE_OWNER_EMAIL' in '\n'.join(phase['evidence'])
    assert f.count('POST', '/models/upload') == 0


class Loading(Server):
    """While the models load the upload is answered 503 ``engine_unavailable``, ``refusals`` times."""

    def __init__(self, refusals: int, **more: Any) -> None:
        super().__init__()
        self.refusals = refusals
        self.more = more
        self.sent: list[float] = []

    def routes(self):
        routes = super().routes()
        key = ('POST', f'{L}/ingest/upload')
        accept = cast('Any', routes[key][1])

        def upload(payload: str):
            self.sent.append(time.monotonic())
            if len(self.sent) > self.refusals:
                return accept(payload)
            body = {'code': 'engine_unavailable', 'detail': 'models still loading (4 of 5 READY)'}
            body |= self.more
            return 503, body, {'Retry-After': '1'}

        routes[key] = (200, upload)
        return routes


def test_an_upload_waits_out_loading_models_and_records_how_long(
    fake, tmp_path, images, owner
) -> None:
    server = Loading(refusals=2)
    _f, proc, phase = _walk(fake, tmp_path, images, owner, server)
    assert phase['status'] == 'pass', proc.stdout + proc.stderr
    assert len(server.sent) == 3
    assert server.sent[1] - server.sent[0] >= 1, 'the served Retry-After was not waited'
    waited = [e for e in phase['evidence'] if 'more as the server asked, then HTTP 200' in e]
    assert len(waited) == 1, phase['evidence']


def test_models_that_never_load_still_fail_the_phase(fake, tmp_path, images, owner) -> None:
    server = Loading(refusals=10_000)
    env = {**owner, 'ACC_MODELS_WAIT_S': '3'}
    _f, _proc, phase = _walk(fake, tmp_path, images, env, server)
    assert phase['status'] == 'fail'
    assert 'HTTP 503' in phase['message']
    assert any('still asked to wait after' in e for e in phase['evidence'])
    assert 2 <= len(server.sent) <= 4


def test_a_model_that_does_not_load_fails_the_phase_at_once(fake, tmp_path, images, owner) -> None:
    server = Loading(refusals=10_000, load_failed={'model': 'my_det', 'card_full': False})
    _f, _proc, phase = _walk(fake, tmp_path, images, owner, server)
    assert phase['status'] == 'fail'
    assert len(server.sent) == 1
