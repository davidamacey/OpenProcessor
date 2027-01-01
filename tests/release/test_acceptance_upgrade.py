"""acceptance_run.sh --upgrade-from: what a 0.7.0 install carries over, against a fake API, a fake `docker` and a fake
install CLI that plays the upgrade (the ledger is docs/releases/upgrade_0.7.0_to_0.8.0.md).

The fake CLI renames the .env lines, converts the models that have a source and prints the install summary the way
the installer does; the fake API answers the same before and after unless a test says otherwise, so a check that
fails here fails because the upgrade (the fake) lost something, and each failing test names the sentence the check
says."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from typing import TYPE_CHECKING, Any

import pytest

from src.core import csrf
from src.routers.curation._library_routes import library_may_use
from src.services.models.model_unload_guard import start_list_refusal
from src.services.settings_import import importer
from src.services.settings_import.registry import ServerField, handlers as registered
from tests.release.test_acceptance_layout_phases import (
    HOME_SERVICES,
    N,
    _exe,
    _fake_docker,
    _lib_routes,
)
from tests.release.test_acceptance_run import KEY, REPO_ROOT, SCRIPT, SLUG, by_name, run
from tests.server_settings.test_import import SESSION, Row


if TYPE_CHECKING:
    from pathlib import Path

NAME = 'op-acc-test'
LIB = f'{SLUG}-sd'
L = f'/curation/projects/{LIB}'
LEGACY = ('acc_legacy_up', 'acc_legacy_pr', 'acc_legacy_gone')
UPGRADE_PHASES = REPO_ROOT / 'scripts' / 'release' / 'acceptance_phases_upgrade.sh'
LABELS = REPO_ROOT / 'models' / 'yolov11_small_trt_end2end' / 'labels.txt'
_HASH = hashlib.md5(f'{SLUG}-acceptance-phone'.encode(), usedforsecurity=False).hexdigest()
DEVICE = f'{_HASH[:8]}-{_HASH[8:12]}-{_HASH[12:16]}-{_HASH[16:20]}-{_HASH[20:32]}'
NOTE = '0.8.0 upgrade: "output": "raw" removed from detector 2; the detector now answers fused rows'
OLD_ENV = (
    'OP_FOOTPRINT=tiny\nOP_TRITON_PRELOAD=yolov11_small_trt_end2end,acc_legacy_up,acc_legacy_pr,acc_legacy_gone\n'
    'OP_INGEST_SECONDARY_DETECTOR_OUTPUT=fused\nOP_TRT_WORKSPACE_GB=8\nOP_REGION_DETECTION_IDENTITY_TEXT=true\n'
    'OP_SMTP_HOST=smtp.acceptance.test\nOP_SMTP_FROM=photos@acceptance.test\nOP_PASSWORD_MIN_LENGTH=12\n'
    'OP_SCORES_ENABLED=true\nOP_VLM_API_KEY=acceptance-secret-value-never-printed\nOP_STOP_GRACE_JOBS=75\n'
)


def _upgrade_script(inst: Path) -> str:
    """The fake CLI: `upgrade` does what the ledger says the installer does; `repair` converts what has a source."""
    return f"""cd {inst}
echo "$*" >> cli.log
convert() {{ touch models/$1/1/model.json models/$1/1/model.safetensors; }}
has_source() {{ [[ -f cache/pytorch_models/$1.pt ]]; }}
case "$1" in
  upgrade)
    [[ -n "$FAKE_UPGRADE_LOSES" && "$FAKE_UPGRADE_LOSES" == env ]] || {{ cp -p .env .env.pre-0.8.0; chmod 600 .env.pre-0.8.0; }}
    [[ "$FAKE_UPGRADE_LOSES" == env ]] || sed -i -e 's/^OP_TRITON_PRELOAD=/OP_MODEL_PRELOAD=/' \\
      -e '/^OP_INGEST_SECONDARY_DETECTOR_OUTPUT=/d' -e '/^OP_TRT_WORKSPACE_GB=/d' \\
      -e '/^OP_REGION_DETECTION_IDENTITY_TEXT=/d' .env
    # plan 25: the moved settings are imported into the app (the routes answer for it) and leave .env; the secret
    # becomes a file under secrets/ and leaves .env; a setting of the B kind stays
    [[ "$FAKE_UPGRADE_LOSES" == env ]] || sed -i -e '/^OP_SMTP_HOST=/d' -e '/^OP_SMTP_FROM=/d' \\
      -e '/^OP_PASSWORD_MIN_LENGTH=/d' -e '/^OP_SCORES_ENABLED=/d' -e '/^OP_VLM_API_KEY=/d' .env
    mkdir -p secrets/vlm
    [[ "$FAKE_UPGRADE_LOSES" == secret ]] || (umask 077; printf %s acceptance-secret-value-never-printed > secrets/vlm/env_endpoint)
    echo OP_LAYOUT=home >> .env
    mkdir -p cache && mv pytorch_models cache/pytorch_models
    mkdir -p cache/pytorch_models/plate_detector
    cp cache/pytorch_models/identity_text_detector/identity_text_detector.onnx cache/pytorch_models/plate_detector/plate_detector.onnx
    for m in acc_legacy_up acc_legacy_pr; do convert $m; done
    sed -i -E 's/,acc_legacy_gone//' .env
    [[ "$FAKE_UPGRADE_LOSES" == preload ]] && sed -i -E 's/,acc_legacy_pr//' .env
    echo "  Detectors from 0.7.0 that are not converted (this release cannot load a 0.7.0 engine):"
    echo "    acc_legacy_gone: no stored weights and no live promotion; upload it again: POST /models/upload"
    ;;
  repair)
    if has_source acc_legacy_gone && [[ ! -f models/acc_legacy_gone/1/model.json ]]; then
      convert acc_legacy_gone; sed -i -E 's/^(OP_MODEL_PRELOAD=.*)$/\\1,acc_legacy_gone/' .env
    fi
    ;;
  start) cp .env started.env ;;
  models)
    printf '  \\033[0;32m[INSTALLED]\\033[0m yolov11_small_trt_end2end (group yolo)\\n'
    [[ "$FAKE_UPGRADE_LOSES" == plate ]] || printf '  \\033[0;32m[INSTALLED]\\033[0m plate_detector (group plate_detector)\\n'
    ;;
esac
exit 0
"""


RN = f'{SLUG}-rn'
RN_API = f'/curation/projects/{RN}'


def _renamed_class_routes(routes: dict, upgraded, *, create_status, drop, flaws: dict) -> None:
    """The workspace where a person labels a crop and renames its class. Only the upgraded API records a former
    name (its repair), and only then is the project rebuilt."""
    life: dict[str, Any] = {'images': 0, 'class': None, 'labeled': None}

    def upload(payload: str):
        life['images'] += payload.count('name="images"')
        return 200, {}

    def add_class(payload: str):
        life['class'] = json.loads(payload)['name']
        return 201, {'class_id': 7, 'class_name': life['class'], 'group': 'unknown'}

    def label(payload: str):
        life['labeled'] = json.loads(payload)['class_id']
        return 200, {}

    def entry() -> dict:
        repaired = upgraded() and not flaws.get('rename')
        return {
            'class_id': 7,
            'class_name': life['class'],
            'group': 'unknown',
            'former_names': ['acc_before_rename'] if repaired else [],
        }

    def update(payload: str):
        life['class'] = json.loads(payload).get('name') or life['class']
        return 200, entry()

    def crops(_payload: str, query: dict):
        lost = upgraded() and flaws.get('label')
        crop = {
            'crop_id': 'c1',
            'class_id': None if lost else life['labeled'],
            'class_name': None if lost else life['class'],
            'class_unresolved': bool(lost),
        }
        return 200, {'crops': [] if flaws.get('no_crops') else [crop]}

    def jobs(_payload: str):
        ran = upgraded() and not flaws.get('rebuild')
        return 200, {'items': [{'kind': 'fold_rebuild', 'status': 'completed'}] if ran else []}

    routes[('GET', RN_API)] = (200, create_status(RN))
    routes[('DELETE', RN_API)] = (200, drop(RN))
    routes[('POST', f'{RN_API}/ingest/upload')] = (200, upload)
    routes[('GET', f'{RN_API}/ingest/status')] = (200, lambda _p: (200, {'total': life['images']}))
    routes[('GET', f'{RN_API}/crops')] = (200, crops)
    routes[('POST', f'{RN_API}/classes')] = (201, add_class)
    routes[('PUT', f'{RN_API}/crops/c1/label')] = (200, label)
    routes[('GET', f'{RN_API}/classes/7')] = (200, lambda _p: (200, entry()))
    routes[('PUT', f'{RN_API}/classes/7')] = (200, update)
    routes[('GET', f'{RN_API}/jobs')] = (200, jobs)


def _routes(inst: Path, **flaws: Any) -> dict:
    """The old-then-new API of one library. `upgraded` is read from the install's files, so a route answers the way the
    stack would on either side of the upgrade; `flaws` names what the upgraded API loses."""
    routes = _lib_routes(LIB)
    life: dict[str, Any] = {'total': 0, 'paused': False, 'held': False, 'zip': None}
    projects: set[str] = set()
    up = f'{SLUG}-up'
    # where the old library's photos sit on the timeline: a month, the undated bucket, or nowhere
    held = {'dated': '2024-05', 'undated': 'undated'}.get(flaws.get('timeline', 'dated'))

    def create(payload: str):
        projects.add(json.loads(payload)['slug'])
        return 202, {
            'project': {'slug': json.loads(payload)['slug'], 'status': 'building'},
            'job_id': 'j',
        }

    def project_of(slug: str):
        return lambda _p: (
            (200, {'slug': slug, 'status': 'active'})
            if slug in projects
            else (404, {'detail': 'nf'})
        )

    up_total = {'n': 0}

    def start_list_of(stack: str) -> str:
        found = re.findall(r'^OP_MODEL_PRELOAD=(.*)$', (inst / stack).read_text(), re.MULTILINE)
        return found[-1] if found else ''

    def delete_of(slug: str):
        def delete(_payload: str):
            # the API knows the list its container was started with, not the edited .env
            started = start_list_of('started.env' if (inst / 'started.env').exists() else '.env')
            if slug == LIB and 'acc_legacy_pr' in started.split(','):
                with pytest.MonkeyPatch.context() as patch:
                    patch.setenv('OP_MODEL_PRELOAD', started)
                    said = start_list_refusal(['acc_legacy_pr'])
                return 409, {'detail': {'error': 'model_in_start_list', 'message': said}}
            projects.discard(slug)
            return 200, {}

        return delete

    def up_upload(payload: str):
        up_total['n'] += payload.count('name="images"')
        return 200, {}

    routes[('POST', '/curation/projects')] = (202, create)
    for slug in (LIB, up):
        routes[('GET', f'/curation/projects/{slug}')] = (200, project_of(slug))
        routes[('DELETE', f'/curation/projects/{slug}')] = (200, delete_of(slug))
    routes[('POST', f'/curation/projects/{up}/ingest/upload')] = (200, up_upload)
    routes[('GET', f'/curation/projects/{up}/ingest/status')] = (
        200,
        lambda _p: (200, {'total': up_total['n']}),
    )

    def upgraded() -> bool:
        return (inst / '.env.pre-0.8.0').exists()

    def upload(payload: str):
        life['total'] += payload.count('name="images"')
        return 200, {}

    def search(_payload: str, query: dict):
        # as in 0.7.0 and now: neither words, nor an example, nor a filter lists no photo
        top: list[str] = []
        if 'q' in query:
            top = ['t1', 't2', 't3', 't4', 't5']
        elif 'example_image_id' in query:
            top = ['i1', 'i2', 'i3', 'i4', 'i5']
        if upgraded() and flaws.get('search') and 'q' in query:
            top = ['x1', *top[1:]]
        if upgraded() and flaws.get('near_tie') and top:
            # the new engine's query vector swaps two near ties and pushes the fifth one place down
            top = [top[1], top[0], top[2], top[3], 'y6', top[4]]
        if upgraded() and flaws.get('lost_photo') and 'example_image_id' in query:
            top = [i for i in top if i != 'i3'] + ['y6', 'y7', 'y8']
        return 200, {'photos': [{'image_id': i} for i in top[: int(query['limit'][0])]]}

    def models(_payload: str):
        served = [
            {'name': m, 'has_labels': True, 'num_classes': 80}
            for m in LEGACY
            if (inst / 'models' / m / '1' / 'model.json').exists()
        ]
        return 200, {'models': served}

    def revisions(_payload: str):
        note = NOTE if upgraded() and not flaws.get('note') else ''
        return 200, {'revisions': [{'revision': 1, 'description': f'first save {note}'}]}

    def pause(_payload: str):
        life['paused'] = True
        return 200, {'paused': True}

    def paused(_payload: str):
        return 200, {'paused': life['paused'] and not (upgraded() and flaws.get('pause'))}

    def resume(_payload: str):
        life['paused'] = False
        return 200, {'paused': False}

    def queues(_payload: str = ''):
        held = life['held'] and not (upgraded() and flaws.get('hold'))
        waiting = life['total'] if flaws.get('plates') and upgraded() else 2
        return 200, {
            'queues': [
                {'queue': 'media_remux', 'paused': False},
                {'queue': 'library', 'paused': held},
            ],
            'stages': [
                {'stage': 'places', 'n_missing': 9},
                {'stage': 'plates', 'n_missing': waiting},
            ],
        }

    def hold(value: bool):
        def change(_payload: str):
            life['held'] = value
            return queues()

        return change

    def zip_start(payload: str):
        life['zip'] = json.loads(payload)
        return 202, {'id': 'jz', 'kind': 'library_zip'}

    def zip_job(_payload: str):
        # a paused project does not hold a job of the queue: only the queue's own hold does (0.7.0 and now)
        if life['zip'] is None or (upgraded() and flaws.get('job')):
            return 404, {'detail': 'nf'}
        if life['held']:
            return 200, {'status': 'queued'}
        return 200, {'status': flaws.get('job_ends', 'completed'), 'error_message': 'why'}

    def zip_export(_payload: str):
        ids = life['zip']['parts'][0]['image_ids']
        return 200, {'n_photos': len(ids), 'file_url': None if flaws.get('zip') else '/f'}

    def jobs(_payload: str):
        plate = 'library_plates' if upgraded() else 'library_identity_text'
        extra = [{'kind': 'ingest_bulk'}] if flaws.get('ingest') and upgraded() else []
        return 200, {'items': [{'kind': 'ingest_bulk'}, {'kind': plate}, *extra]}

    cookie = '__Host-op_link_link-1=gate-token'

    def share_create(payload: str):
        # 0.7.0 and now: a custom address is public, so it needs a password
        made = json.loads(payload)
        if made.get('slug') and not made.get('password'):
            return 422, {'detail': {'code': 'share_slug_needs_password'}}
        life['share_password'] = made.get('password')
        return 201, {'link': {'link_id': 'link-1'}}

    def cross_site(headers) -> bool:
        """The product's own rule on a link visitor's two posts (public, so judged with no cookie too)."""
        return not csrf.request_allowed(
            'POST', headers, set(), has_cookie=False, public_auth_post=True
        )

    def share_open(_payload: str, _query: dict, headers):
        if cross_site(headers):
            return 403, {'detail': {'code': 'csrf_origin_mismatch'}}
        if upgraded() and flaws.get('share'):
            return 404, {'detail': 'nf'}
        gate = {'link_id': 'link-1', 'needs_password': True, 'title': None}
        return 200, gate, {'Set-Cookie': f'{cookie}; Path=/; Secure; HttpOnly; SameSite=Strict'}

    def share_password(payload: str, _query: dict, headers):
        if cross_site(headers):
            return 403, {'detail': {'code': 'csrf_origin_mismatch'}}
        if cookie not in (headers.get('Cookie') or ''):
            return 404, {'detail': 'no_cookie'}
        wrong = json.loads(payload)['password'] != life.get('share_password')
        if wrong or (upgraded() and flaws.get('share_password')):
            return 403, {'detail': {'code': 'share_password_wrong'}}
        return 200, {'link_id': 'link-1', 'needs_password': False, 'title': 'acceptance upgrade'}

    def device_report(_payload: str):
        if upgraded() and flaws.get('device'):
            return 422, {'detail': 'pass fields required'}
        return 200, {'device_id': DEVICE}

    def devices(_payload: str):
        gone = upgraded() and flaws.get('device')
        return 200, {'devices': [] if gone else [{'device_id': DEVICE}]}

    def region_profile(_payload: str):
        if not upgraded():
            return 404, {'detail': 'nf'}
        plate_text = not flaws.get('region')
        return 200, {'name': 'region', 'body': {'plate_text': plate_text}}

    def active_region_profile(_payload: str):
        name = 'region' if upgraded() and not flaws.get('region') else None
        return 200, {'active': {'name': name} if name else None}

    routes[('GET', f'{L}/region_profiles/region')] = (200, region_profile)
    routes[('GET', f'{L}/region_profiles/active')] = (200, active_region_profile)

    def server_settings(_payload: str):
        done = upgraded() and not flaws.get('settings')
        return 200, {
            'email': {
                'host': 'smtp.acceptance.test' if done else '',
                'sender': 'photos@acceptance.test' if done else '',
            },
            'sign_in': {'password_min_length': 12 if done else 8},
        }

    def features(_payload: str):
        return 200, {'scores': 'on' if upgraded() and not flaws.get('settings') else 'off'}

    routes[('GET', '/curation/admin/settings')] = (200, server_settings)
    routes[('GET', f'{L}/settings/features')] = (200, features)
    routes[('POST', f'{L}/ingest/upload')] = (200, upload)
    routes[('GET', f'{L}/ingest/status')] = (200, lambda _p: (200, {'total': life['total']}))
    routes[('GET', f'{L}/library/search')] = (200, search)
    routes[('GET', f'{L}/library/timeline/buckets')] = (
        200,
        lambda _p: (
            200,
            {
                'buckets': [{'key': '2023-01'}] + ([{'key': held}] if held == '2024-05' else []),
                'undated_count': 5 if held == 'undated' else 0,
            },
        ),
    )

    def timeline_photos(_payload: str, query: dict):
        assert int(query['limit'][0]) == 5
        ids = [f'p{i}' for i in range(1, 6)] if query['bucket'] == [held] else []
        return 200, {'photos': [{'image_id': i} for i in ids]}

    routes[('GET', f'{L}/library/timeline/photos')] = (200, timeline_photos)
    routes[('POST', f'{L}/ingest_profiles')] = (201, {})
    routes[('GET', f'{L}/ingest_profiles')] = (
        200,
        lambda _p: (
            200,
            {
                'profiles': [
                    {'name': 'acc-raw-up', 'valid': not (upgraded() and flaws.get('profile'))}
                ]
            },
        ),
    )
    routes[('GET', f'{L}/ingest_profiles/acc-raw-up/revisions')] = (200, revisions)
    routes[('POST', f'{L}/ingest_profiles/acc-raw-up/activate')] = (200, {})
    active = {'name': 'acc-raw-up', 'revision': 2}

    def deactivate(payload: str):
        # as the API: turning off names the active profile, or it conflicts
        if json.loads(payload or '{}').get('expected_active') != active:
            return 409, {'detail': {'error': 'active_conflict'}}
        return 200, {}

    routes[('GET', f'{L}/ingest_profiles/active')] = (200, {'active': active})
    routes[('POST', f'{L}/ingest_profiles/deactivate')] = (200, deactivate)
    routes[('POST', f'{L}/library/shares/links')] = (201, share_create)
    routes[('POST', '/curation/s/open')] = (200, share_open)
    routes[('POST', '/curation/s/link-1/password')] = (200, share_password)
    routes[('GET', f'{L}/library/shares/links')] = (
        200,
        {'links': [{'link_id': 'link-1', 'state': 'active'}]},
    )
    routes[('PUT', f'{L}/library/phone/devices/{DEVICE}')] = (200, device_report)
    routes[('GET', f'{L}/library/phone/devices')] = (200, devices)
    routes[('GET', f'{L}/jobs')] = (200, jobs)
    routes[('POST', f'{L}/pause')] = (200, pause)
    routes[('GET', f'{L}/pause')] = (200, paused)
    routes[('POST', f'{L}/resume')] = (200, resume)
    routes[('GET', f'{L}/library/queues')] = (200, queues)
    routes[('POST', f'{L}/library/queues/library/pause')] = (200, hold(True))
    routes[('POST', f'{L}/library/queues/library/resume')] = (200, hold(False))
    routes[('POST', f'{L}/library/exports/zip')] = (202, zip_start)
    routes[('GET', f'{L}/jobs/jz')] = (200, zip_job)
    routes[('GET', f'{L}/library/exports/jz')] = (200, zip_export)
    routes[('GET', '/models/')] = (200, models)
    _renamed_class_routes(routes, upgraded, create_status=project_of, drop=delete_of, flaws=flaws)
    # the seeded project is a library: a workspace route refuses it, by the product's own table
    refused = (409, {'detail': {'error': 'project_is_library'}})
    for method, path in (
        ('GET', '/identity_text/groups'),
        ('GET', '/plate_text/groups'),
        ('POST', '/reprocess'),
    ):
        routes[(method, f'{L}{path}')] = refused
    for method, path in list(routes):
        if path.startswith(f'{L}/') and not library_may_use(path.removeprefix(L)):
            routes[(method, path)] = refused
    return routes


@pytest.fixture
def world(tmp_path):
    """An old install seeded the way --prepare-only leaves it, with a fake docker and a fake CLI."""
    bindir, state, inst = tmp_path / 'bin', tmp_path / 'state', tmp_path / 'inst'
    for d in (bindir, state, inst / '.install', inst / 'pytorch_models' / 'identity_text_detector'):
        d.mkdir(parents=True)
    (state / 'cid').write_text('cid-first\n')
    (state / 'started').write_text('t0\n')
    (state / 'services').write_text('\n'.join(HOME_SERVICES) + '\n')
    (inst / '.env').write_text(OLD_ENV)
    (inst / '.install' / 'state.json').write_text('{\n  "version": "v0.7.0"\n}\n')
    (inst / 'pytorch_models' / 'acc_legacy_up.pt').write_bytes(b'weights')
    (
        inst / 'pytorch_models' / 'identity_text_detector' / 'identity_text_detector.onnx'
    ).write_bytes(b'plate')
    for m in LEGACY:
        (inst / 'models' / m / '1').mkdir(parents=True)
        (inst / 'models' / m / '1' / 'model.plan').write_bytes(b'plan')
        (inst / 'models' / m / 'labels.txt').write_text(LABELS.read_text())
    log = _fake_docker(bindir, state)
    docker = bindir / 'docker'
    docker.write_text(
        docker.read_text().replace(
            'case "$1" in\n  ps)',
            f'case "$*" in *" psql "*) cat > {state}/psql.stdin; echo "$*" > {state}/psql.args; exit 0;; esac\n'
            'case "$1" in\n  ps)',
            1,
        )
    )
    _exe(inst / 'openprocessor', _upgrade_script(inst))
    images = tmp_path / 'images'
    images.mkdir()
    for i in range(N * 2):
        (images / f'p{i}.jpg').write_bytes(b'x')
    return {
        'bin': bindir,
        'state': state,
        'inst': inst,
        'log': log,
        'tmp': tmp_path,
        'images': images,
    }


def _run(world, fake, *phases, loses: str = '', args: tuple[str, ...] = ()):
    only = ','.join(phases)
    return run(
        fake, world['tmp'], '--only', only, '--upgrade-from', 'v0.7.0', '--project-name', NAME,
        '--install-dir', str(world['inst']), '--images-dir', str(world['images']),
        '--installer-args', '--image-tag wave', '--phase-timeout', '5', *args,
        path_prefix=f'{world["bin"]}:', extra_env={'FAKE_UPGRADE_LOSES': loses},
    )  # fmt: skip


def _whole(world, fake, loses: str = ''):
    return _run(world, fake, 'upgrade_seed', 'upgrade_layout', 'upgrade_carry', loses=loses)


def _carry_failure(data: dict) -> str:
    ph = by_name(data)['upgrade_carry']
    assert ph['status'] == 'fail', ph
    return ph['message']


# --- registration ------------------------------------------------------------------------------------------


def test_the_upgrade_phases_run_in_order_and_are_required_with_upgrade_from(fake, tmp_path) -> None:
    out = subprocess.run(
        ['bash', str(SCRIPT), '--list'], capture_output=True, text=True, check=True
    ).stdout.split()
    assert out.index('upgrade_seed') < out.index('upgrade_layout') < out.index('upgrade_carry')
    proc, data = run(fake(), tmp_path, '--only', 'health')
    assert proc.returncode == 0
    for name in ('upgrade_seed', 'upgrade_carry'):
        assert by_name(data)[name]['status'] == 'skip'
        assert by_name(data)[name]['required'] is False


def test_the_checkpoint_pin_is_the_one_of_the_model_sources() -> None:
    sources = (REPO_ROOT / 'export' / 'model_sources.py').read_text()
    block = re.search(
        r"YOLO11S = SourceFile\(\s*'yolo11s.pt',\s*\(f'\{_ULTRALYTICS_ASSETS\}/(.*?)',\),\s*'(\w+)'",
        sources,
    )
    assert block, 'YOLO11S is no longer in export/model_sources.py'
    script = UPGRADE_PHASES.read_text()
    assert (
        f'UP_CHECKPOINT_URL=https://github.com/ultralytics/assets/releases/download/{block[1]}'
        in script
    )
    assert f'UP_CHECKPOINT_SHA256={block[2]}' in script


def _seeded_moved_env() -> dict[str, str]:
    """UP_MOVED_ENV of the upgrade phases, read by bash from the script itself."""
    out = subprocess.run(
        ['bash', '-c', 'source "$1" && printf "%s\\n" "${UP_MOVED_ENV[@]}"', '_', str(UPGRADE_PHASES)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return dict(line.split('=', 1) for line in out.splitlines())


def test_the_seeded_server_settings_are_a_set_the_real_import_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The seed plays a person of 0.7.0, so its mail account must be one 0.7.0 started with (a host needs its sender,
    v0.7.0 src/config/smtp.py) and the 0.8.0 import takes it without a refusal (RR12: a host alone stopped it)."""
    row = Row()
    monkeypatch.setattr(importer.repo, 'read_sync', row.read_sync)
    monkeypatch.setattr(importer.repo, 'write_sync', row.write_sync)
    seeded = _seeded_moved_env()
    server = {n: v for n, v in seeded.items() if isinstance(registered().get(n), ServerField)}
    assert {'OP_SMTP_HOST', 'OP_PASSWORD_MIN_LENGTH'} <= set(server), seeded
    report = importer.import_values(SESSION, server)
    assert sorted(report.imported) == sorted(server)
    (written,) = row.writes
    assert written['email']['host'] == seeded['OP_SMTP_HOST']
    assert written['email']['sender'] == seeded['OP_SMTP_FROM']


# --- prepare: the files 0.7.0 had no API for -----------------------------------------------------------------


def _prepare(
    tmp_path: Path, fake, *, env: str, checkpoint: bool, curl_body: str = '', managed: str = ''
):
    bindir, rel, inst = tmp_path / 'bin', tmp_path / 'rel', tmp_path / 'newinst'
    bindir.mkdir()
    rel.mkdir()
    installer = rel / 'setup-openprocessor.sh'
    # the old installer: a model repository with one config, the .env it wrote, and the cached checkpoint
    installer.write_text(
        '#!/bin/bash\nwhile (( $# )); do [[ "$1" == --dir ]] && d="$2"; shift; done\n'
        'mkdir -p "$d/models/yolo26_small_trt" "$d/pytorch_models"\n'
        'printf \'name: "yolo26_small_trt"\\nplatform: "tensorrt_plan"\\n\' > "$d/models/yolo26_small_trt/config.pbtxt"\n'
        f'printf \'{env}\' > "$d/.env"\n'
        'printf \'      - OP_TRITON_PRELOAD=${OP_TRITON_PRELOAD:-det,face_a,face_b}\\n\' > "$d/docker-compose.yml"\n'
        + (
            f'mkdir -p "$d/.install"\nprintf \'{managed}\' > "$d/.install/managed.env"\n'
            if managed
            else ''
        )
        + ('echo cached > "$d/pytorch_models/acc_legacy_up.pt"\n' if checkpoint else '')
    )
    digest = hashlib.sha256(installer.read_bytes()).hexdigest()
    (rel / 'SHA256SUMS').write_text(f'{digest}  setup-openprocessor.sh\n')
    _exe(
        bindir / 'gh',
        f'while (( $# )); do [[ "$1" == --dir ]] && d="$2"; shift; done\ncp {rel}/* "$d"/\n',
    )
    if curl_body:
        _exe(bindir / 'curl', curl_body)
    proc, _ = run(
        fake(), tmp_path, '--upgrade-from', 'v0.7.0', '--prepare-only', '--install-dir', str(inst),
        '--project-name', NAME, path_prefix=f'{bindir}:',
    )  # fmt: skip
    return proc, inst


@pytest.mark.parametrize('with_key', [True, False], ids=['key-set', 'no-key'])
def test_prepare_only_installs_the_old_release_from_its_published_installer(
    fake, tmp_path, with_key
) -> None:
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    rel = tmp_path / 'rel'
    rel.mkdir()
    installer = rel / 'setup-openprocessor.sh'
    # the old installer leaves a model repository, an .env, a compose file with the default model list and the
    # cached checkpoint, which --prepare-only seeds
    installer.write_text(
        f'#!/bin/bash\necho "$@" > {tmp_path}/installer.args\n'
        'while (( $# )); do [[ "$1" == --dir ]] && d="$2"; shift; done\n'
        'mkdir -p "$d/models/yolo26_small_trt" "$d/pytorch_models"\n'
        'echo \'name: "yolo26_small_trt"\' > "$d/models/yolo26_small_trt/config.pbtxt"\n'
        'echo OP_FOOTPRINT=tiny > "$d/.env"\n'
        'echo "      - OP_TRITON_PRELOAD=\\${OP_TRITON_PRELOAD:-det,face_a}" > "$d/docker-compose.yml"\n'
        'echo cached > "$d/pytorch_models/acc_legacy_up.pt"\n'
    )
    digest = subprocess.run(
        ['sha256sum', str(installer)], capture_output=True, text=True, check=True
    ).stdout.split()[0]
    (rel / 'SHA256SUMS').write_text(f'{digest}  setup-openprocessor.sh\n')
    _exe(
        bindir / 'gh',
        f'echo "$@" > {tmp_path}/gh.args\n'
        'while (( $# )); do [[ "$1" == --dir ]] && d="$2"; shift; done\n'
        f'cp {rel}/* "$d"/\n',
    )
    inst = tmp_path / 'newinst'
    proc, _ = run(
        fake(), tmp_path, '--upgrade-from', 'v0.7.0', '--prepare-only', '--install-dir', str(inst),
        '--project-name', NAME, '--old-install-args', '--footprint tiny --port-base 4700',
        path_prefix=f'{bindir}:', extra_env=None if with_key else {'OP_API_KEY': None},
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'release download v0.7.0' in (tmp_path / 'gh.args').read_text()
    args = (tmp_path / 'installer.args').read_text()
    for part in (
        '--unattended',
        '--version v0.7.0',
        f'--dir {inst}',
        f'--project {NAME}',
        '--footprint tiny',
    ):
        assert part in args
    assert KEY not in proc.stdout + proc.stderr
    assert (
        'OP_TRITON_PRELOAD=det,face_a,acc_legacy_up,acc_legacy_pr,acc_legacy_gone'
        in (inst / '.env').read_text().splitlines()
    )


def test_prepare_only_refuses_a_tampered_installer(fake, tmp_path) -> None:
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    rel = tmp_path / 'rel'
    rel.mkdir()
    (rel / 'setup-openprocessor.sh').write_text('#!/bin/bash\n')
    (rel / 'SHA256SUMS').write_text(f'{"0" * 64}  setup-openprocessor.sh\n')
    _exe(
        bindir / 'gh',
        f'while (( $# )); do [[ "$1" == --dir ]] && d="$2"; shift; done\ncp {rel}/* "$d"/\n',
    )
    proc, _ = run(
        fake(), tmp_path, '--upgrade-from', 'v0.7.0', '--prepare-only',
        '--install-dir', str(tmp_path / 'i'), '--project-name', NAME, path_prefix=f'{bindir}:',
    )  # fmt: skip
    assert proc.returncode == 2
    assert 'SHA256SUMS' in proc.stderr


def test_prepare_seeds_the_legacy_models_and_the_old_env_lines(fake, tmp_path) -> None:
    proc, inst = _prepare(tmp_path, fake, env='OP_TRITON_PRELOAD=a,b\\n', checkpoint=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for model in LEGACY:
        folder = inst / 'models' / model
        assert (folder / '1' / 'model.plan').is_file()
        assert not (folder / '1' / 'model.json').exists(), 'a 0.7.0 folder holds the engine only'
        assert f'name: "{model}"' in (folder / 'config.pbtxt').read_text()
        assert len((folder / 'labels.txt').read_text().splitlines()) == 80
    assert (inst / 'pytorch_models' / 'acc_legacy_up.pt').is_file()
    lines = (inst / '.env').read_text().splitlines()
    assert 'OP_TRITON_PRELOAD=a,b,acc_legacy_up,acc_legacy_pr,acc_legacy_gone' in lines
    for line in (
        'OP_INGEST_SECONDARY_DETECTOR_OUTPUT=fused',
        'OP_TRT_WORKSPACE_GB=8',
        'OP_REGION_DETECTION_IDENTITY_TEXT=true',
        'OP_SMTP_HOST=smtp.acceptance.test',
        'OP_SMTP_FROM=photos@acceptance.test',
        'OP_PASSWORD_MIN_LENGTH=12',
        'OP_SCORES_ENABLED=true',
        'OP_VLM_API_KEY=acceptance-secret-value-never-printed',
        'OP_STOP_GRACE_JOBS=75',
    ):
        assert line in lines
    assert not (inst / 'pytorch_models' / 'acc_legacy_gone.pt').exists(), (
        'the source of the third stays gone'
    )


def test_prepare_writes_the_preload_line_when_the_old_env_has_none(fake, tmp_path) -> None:
    proc, inst = _prepare(tmp_path, fake, env='OP_FOOTPRINT=tiny\\n', checkpoint=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    preload = [
        x for x in (inst / '.env').read_text().splitlines() if x.startswith('OP_TRITON_PRELOAD=')
    ]
    assert preload == [
        'OP_TRITON_PRELOAD=det,face_a,face_b,acc_legacy_up,acc_legacy_pr,acc_legacy_gone'
    ]


def test_prepare_starts_from_the_list_the_old_install_computed(fake, tmp_path) -> None:
    proc, inst = _prepare(
        tmp_path, fake, env='OP_FOOTPRINT=tiny\\n', checkpoint=True,
        managed='OP_TRITON_PRELOAD=det,face_a\\n',
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (
        'OP_TRITON_PRELOAD=det,face_a,acc_legacy_up,acc_legacy_pr,acc_legacy_gone'
        in (inst / '.env').read_text().splitlines()
    )


def test_prepare_refuses_a_checkpoint_that_does_not_match_its_pin(fake, tmp_path) -> None:
    proc, inst = _prepare(
        tmp_path, fake, env='OP_FOOTPRINT=tiny\\n', checkpoint=False,
        curl_body='while (( $# )); do [[ "$1" == -o ]] && o="$2"; shift; done\necho tampered > "$o"\n',
    )  # fmt: skip
    assert proc.returncode != 0
    assert 'pinned SHA-256' in proc.stderr
    assert not (inst / 'pytorch_models' / 'acc_legacy_up.pt').exists()


# --- seed and carry --------------------------------------------------------------------------------------------


def test_every_check_passes_when_the_upgrade_carries_everything(fake, world) -> None:
    f = fake(_routes(world['inst']))
    proc, data = _whole(world, f)
    ph = by_name(data)
    assert ph['upgrade_seed']['status'] == 'pass', (ph['upgrade_seed'], proc.stderr)
    assert ph['upgrade_layout']['status'] == 'pass', ph['upgrade_layout']
    assert ph['upgrade_carry']['status'] == 'pass', (ph['upgrade_carry'], proc.stderr)
    assert ph['upgrade_carry']['required'] is True
    evidence = '\n'.join(ph['upgrade_carry']['evidence'])
    assert evidence.count('CHECK PASS') == 10
    assert 'CHECK FAIL' not in evidence
    assert KEY not in proc.stdout + proc.stderr
    # the promoted model's rows and the checkpoint went into the old stack, through the product's database user
    args = (world['state'] / 'psql.args').read_text()
    for part in ('-U op_owner', 'name=acc_legacy_pr', f'slug={LIB}'):
        assert part in args
    stdin = (world['state'] / 'psql.stdin').read_text()
    assert "set_config('op.scope', 'deployment', true)" in stdin
    assert 'INSERT INTO promotions' in stdin
    assert 'compose -p op-acc-test cp ' in world['log'].read_text()
    # the three photos held back are ingested by the profile check, after the upgrade
    uploads = [r for r in f.raw if r[0] == 'POST' and r[1] == f'{L}/ingest/upload']
    assert [r[2].count('name="images"') for r in uploads] == [N, N]


def test_the_teardown_takes_the_promoted_model_out_of_the_start_list_as_the_refusal_says(
    fake, world
) -> None:
    f = fake(_routes(world['inst']))
    proc, data = _run(
        world, f, 'upgrade_seed', 'upgrade_layout', 'upgrade_carry', 'teardown'
    )  # fmt: skip
    ph = by_name(data)['teardown']
    assert ph['status'] == 'pass', (ph, proc.stderr)
    assert any('409 model_in_start_list' in e for e in ph['evidence'])
    assert (
        'OP_MODEL_PRELOAD=yolov11_small_trt_end2end,acc_legacy_up,acc_legacy_gone\n'
        in (world['inst'] / '.env').read_text()
    )
    deletes = [
        r for r in f.raw if r[0] == 'DELETE' and r[1].startswith(f'/curation/projects/{LIB}')
    ]
    assert len(deletes) == 2  # the refused one, then the one that goes through


def test_the_old_install_is_seeded_before_the_upgrade_and_only_the_given_project_is_addressed(
    fake, world
) -> None:
    f = fake(_routes(world['inst']))
    _whole(world, f)
    seq = [(m, p.split('?')[0]) for m, p, _ in f.raw]
    assert (world['inst'] / 'cli.log').exists()
    seed_calls = [
        ('POST', f'{L}/ingest_profiles'),
        ('POST', f'{L}/library/shares/links'),
        ('PUT', f'{L}/library/phone/devices/{DEVICE}'),
        ('POST', f'{L}/library/exports/zip'),
    ]
    for call in seed_calls:
        assert call in seq, call
    # the queue is held before the job starts, and the hold ends in the checks after the upgrade
    held, zipped, released = (
        seq.index(('POST', f'{L}/library/{x}'))
        for x in ('queues/library/pause', 'exports/zip', 'queues/library/resume')
    )
    assert held < zipped < seq.index(('GET', '/curation/admin/settings')) < released
    for c in world['log'].read_text().splitlines():
        assert c.startswith((f'compose -p {NAME} ', 'ps ', 'inspect ')), c


def test_a_class_is_labelled_and_then_renamed_on_the_old_install(fake, world) -> None:
    """The 0.7.0 way, by its own routes: without both, the repair of migration 0112 has nothing to prove."""
    f = fake(_routes(world['inst']))
    _whole(world, f)
    seq = [(m, p.split('?')[0]) for m, p, _ in f.raw]
    steps = [
        ('POST', f'{RN_API}/classes'),
        ('PUT', f'{RN_API}/crops/c1/label'),
        ('PUT', f'{RN_API}/classes/7'),
        ('POST', f'{L}/library/exports/zip'),
    ]
    assert [seq.index(s) for s in steps] == sorted(seq.index(s) for s in steps), seq
    renamed = next(body for m, p, body in f.raw if (m, p) == ('PUT', f'{RN_API}/classes/7'))
    assert json.loads(renamed) == {'name': 'acc_after_rename'}


def test_the_seed_says_when_the_old_workspace_holds_no_object(fake, world) -> None:
    _proc, data = _run(world, fake(_routes(world['inst'], no_crops=True)), 'upgrade_seed')
    assert 'no object to label' in by_name(data)['upgrade_seed']['message']


def test_a_near_tie_between_the_two_engines_does_not_fail_the_search(fake, world) -> None:
    proc, data = _whole(world, fake(_routes(world['inst'], near_tie=True)))
    ph = by_name(data)['upgrade_carry']
    assert ph['status'] == 'pass', (ph, proc.stderr)


def test_the_promoted_models_run_is_copied_into_the_service_that_holds_the_0_7_0_state(
    fake, world
) -> None:
    """C2: in 0.7.0 `api` is the read-only Rust front with no state volume; the volume mounted at
    /var/lib/openprocessor is api-py's (v0.7.0 docker-compose.yml), so the seed writes there."""
    _whole(world, fake(_routes(world['inst'])))
    calls = world['log'].read_text().splitlines()
    run_dir = '/var/lib/openprocessor/training_runs/acc-legacy'
    assert f'compose -p {NAME} exec -T api-py mkdir -p {run_dir}' in calls
    cps = [c for c in calls if c.startswith(f'compose -p {NAME} cp ')]
    assert cps
    assert all(c.endswith(f' api-py:{run_dir}/best.pt') for c in cps), cps


@pytest.mark.parametrize(
    ('flaw', 'fragment'),
    [
        ({'profile': True}, 'is not listed as valid after the upgrade'),
        ({'note': True}, 'no 0094_raw_detector_output note'),
        ({'search': True}, 'text search top five'),
        ({'lost_photo': True}, 'i3 is not among the first ten'),
        ({'ingest': True}, 'photos were ingested again'),
        ({'plates': True}, 'plate reads were redone'),
        ({'pause': True}, 'the project paused in 0.7.0 is not paused'),
        ({'hold': True}, 'the queue library held in 0.7.0 is not held'),
        ({'job': True}, 'is not queued after the upgrade: HTTP 404'),
        ({'job_ends': 'failed'}, 'ended failed after the upgrade: why'),
        ({'zip': True}, 'is not ready with its 3 photos'),
        ({'share': True}, 'share link'),
        ({'share_password': True}, 'does not take its 0.7.0 password'),
        ({'device': True}, 'is not listed after the upgrade'),
        ({'region': True}, 'was not carried into the region profile region'),
        ({'settings': True}, 'OP_SMTP_HOST was not imported'),
        ({'rename': True}, 'did not record the former name acc_before_rename'),
        ({'rebuild': True}, 'no fold_rebuild of the repaired project'),
        ({'label': True}, 'lost its class over the rename'),
    ],
)
def test_each_lost_thing_fails_its_own_check_with_a_sentence(fake, world, flaw, fragment) -> None:
    proc, data = _whole(world, fake(_routes(world['inst'], **flaw)))
    assert fragment in _carry_failure(data), (proc.stderr, by_name(data)['upgrade_carry'])
    evidence = '\n'.join(by_name(data)['upgrade_carry']['evidence'])
    assert evidence.count('CHECK FAIL') == 1, evidence
    assert evidence.count('CHECK PASS') == 9, 'a failing check does not hide the others'


@pytest.mark.parametrize(
    ('loses', 'fragment'),
    [
        ('env', '.env.pre-0.8.0 does not exist'),
        ('plate', 'plate_detector as installed'),
        ('preload', 'acc_legacy_pr: not back in OP_MODEL_PRELOAD'),
        ('secret', 'OP_VLM_API_KEY did not become the file'),
    ],
)
def test_a_file_the_upgrade_does_not_carry_fails_its_check(fake, world, loses, fragment) -> None:
    _proc, data = _whole(world, fake(_routes(world['inst'])), loses=loses)
    assert fragment in _carry_failure(data)


def test_the_phone_report_of_0_7_0_is_refused_by_a_server_that_wants_pass_fields(
    fake, world
) -> None:
    routes = _routes(world['inst'])
    life = {'listed': True}
    routes[('GET', f'{L}/library/phone/devices')] = (200, {'devices': [{'device_id': DEVICE}]})
    routes[('PUT', f'{L}/library/phone/devices/{DEVICE}')] = (
        200,
        lambda _p: (
            (200, {'device_id': DEVICE})
            if not (world['inst'] / '.env.pre-0.8.0').exists() or not life['listed']
            else (422, {'detail': 'x'})
        ),
    )
    _proc, data = _whole(world, fake(routes))
    assert 'a 0.7.0 device report (no pass fields) is refused' in _carry_failure(data)


def test_the_paused_job_must_finish_after_the_resume(fake, world) -> None:
    _proc, data = _whole(world, fake(_routes(world['inst'], job_ends='running')))
    assert 'did not finish' in _carry_failure(data)


@pytest.mark.parametrize('flaw', ['pause', 'hold', 'job'])
def test_a_failed_check_still_releases_the_queue_hold(fake, world, flaw) -> None:
    """The hold is for every library of the server: left on, it stops the library jobs of every later phase."""
    f = fake(_routes(world['inst'], **{flaw: True}))
    _whole(world, f)
    assert ('POST', f'{L}/library/queues/library/resume') in [r[:2] for r in f.raw]


def test_repair_converts_the_third_model_once_and_a_second_repair_changes_nothing(
    fake, world
) -> None:
    f = fake(_routes(world['inst']))
    _proc, data = _whole(world, f)
    assert by_name(data)['upgrade_carry']['status'] == 'pass'
    gone = world['inst'] / 'models' / 'acc_legacy_gone' / '1'
    assert (gone / 'model.json').exists()
    assert (gone / 'model.safetensors').exists()
    log = (world['inst'] / 'cli.log').read_text().splitlines()
    assert [x.split()[0] for x in log].count('repair') == 2
    assert log.index(
        next(x for x in log if x.startswith('upgrade --yes --image-tag wave'))
    ) < log.index(next(x for x in log if x.startswith('repair --yes --image-tag wave')))


def test_a_model_whose_source_is_gone_is_not_converted_by_the_upgrade(fake, world) -> None:
    f = fake(_routes(world['inst']))
    _whole(world, f)
    summary = (world['tmp'] / 'work' / 'installer.log').read_text()
    assert 'acc_legacy_gone: no stored weights' in summary
    assert 'upload it again' in summary


def test_the_carry_phase_says_when_the_seed_did_not_run(fake, world) -> None:
    _proc, data = _run(world, fake(_routes(world['inst'])), 'upgrade_carry')
    assert 'upgrade_seed did not run' in _carry_failure(data)


def test_the_seed_refuses_an_install_that_was_not_prepared(fake, world) -> None:
    (world['inst'] / 'models' / 'acc_legacy_pr' / '1' / 'model.plan').unlink()
    _proc, data = _run(world, fake(_routes(world['inst'])), 'upgrade_seed')
    ph = by_name(data)['upgrade_seed']
    assert ph['status'] == 'fail'
    assert 'run --prepare-only first' in ph['message']


@pytest.mark.parametrize('timeline', ['dated', 'undated'])
def test_the_seed_takes_its_example_photo_from_the_timeline_not_an_empty_search(
    fake, world, timeline
) -> None:
    """RR12: 0.7.0's search with no words, example or filter lists no photo, by design; the example and the shared
    photos come from the first timeline bucket that holds photos, the undated one included."""
    f = fake(_routes(world['inst'], timeline=timeline))
    _proc, data = _run(world, f, 'upgrade_seed')
    ph = by_name(data)['upgrade_seed']
    assert ph['status'] == 'pass', ph
    assert any('image search (like p1)' in e for e in ph['evidence']), ph['evidence']
    searches = [r[1] for r in f.raw if r[0] == 'GET' and r[1].startswith(f'{L}/library/search')]
    assert searches, 'the seed ran no search'
    assert all('q=' in r or 'example_image_id=' in r for r in searches), searches
    share = next(r for r in f.raw if r[0] == 'POST' and r[1] == f'{L}/library/shares/links')
    assert json.loads(share[2])['image_ids'] == ['p1', 'p2', 'p3']


def test_the_seed_says_when_the_old_timeline_holds_no_photo(fake, world) -> None:
    _proc, data = _run(world, fake(_routes(world['inst'], timeline='empty')), 'upgrade_seed')
    ph = by_name(data)['upgrade_seed']
    assert ph['status'] == 'fail'
    assert 'library timeline lists no photo' in ph['message']


def test_the_seed_needs_four_images(fake, world) -> None:
    for extra in list(world['images'].glob('*.jpg'))[3:]:
        extra.unlink()
    _proc, data = _run(world, fake(_routes(world['inst'])), 'upgrade_seed')
    assert 'at least 4 images' in by_name(data)['upgrade_seed']['message']


def test_the_seed_json_check_script_is_valid_bash() -> None:
    for name in ('acceptance_phases_upgrade.sh', 'acceptance_run.sh'):
        subprocess.run(['bash', '-n', str(REPO_ROOT / 'scripts' / 'release' / name)], check=True)
    json.dumps({})  # keeps the json import honest for the helpers above
