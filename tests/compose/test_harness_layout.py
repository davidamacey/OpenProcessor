"""The live harness base runs the front and the native engine; the overlays keep the one layout
(lane C1, INTERFACE.md section 11)."""

from __future__ import annotations

from _scan import scanned

from compose._helpers import REPO_ROOT, _load_yaml
from compose.test_store_volume import env


HARNESS_DIR = REPO_ROOT / 'docker' / 'test'
BASE = _load_yaml(HARNESS_DIR / 'compose.yml')
SERVICES = BASE['services']
OVERLAY = 'fr' + 'ont'  # the deleted overlay of the front


def test_the_base_has_the_front_and_one_native_engine() -> None:
    assert 'front' in SERVICES
    assert 'frame-engine' in SERVICES
    assert 'fake-frame-engine' not in SERVICES
    engine = SERVICES['frame-engine']
    assert engine['build']['dockerfile'] == 'docker/frame-engine/Dockerfile'
    assert engine['command'] == [
        '--pipeline',
        'stub',
        '--stub-decode',
        '--stub-mode-file',
        '/verify-data/fake_engine_mode',
    ]


def test_the_front_owns_the_api_port_and_python_publishes_none() -> None:
    assert SERVICES['front']['ports'] == ['${VERIFY_API_PORT:-14701}:8000']
    assert not SERVICES['api'].get('ports')


def test_python_calls_the_front_by_its_harness_name() -> None:
    assert BASE['x-process-env']['OP_PHOTO_PATH_URL'] == 'http://front:8001'
    assert env(SERVICES['front'])['OP_PY_API_URL'] == 'http://api:8000'
    assert BASE['x-process-env']['OP_FRAME_ENGINE_URL'] == 'frame-engine:8001'


def test_the_data_init_makes_the_store_and_its_landing_folder() -> None:
    script = '\n'.join(SERVICES['verify-data-init']['entrypoint'])
    assert '/verify-data/store/landing' in script
    assert '/verify-data/state/projects' in script


def test_no_file_names_the_front_overlay() -> None:
    assert not (HARNESS_DIR / f'compose.{OVERLAY}.yml').exists()
    files = [*scanned(HARNESS_DIR, 'compose*.yml'), HARNESS_DIR / 'README.md']
    for path in files:
        assert f'compose.{OVERLAY}' not in path.read_text(), path.name


def test_the_overlays_name_only_services_of_the_base() -> None:
    for name in ('compose.built.yml', 'compose.scale.yml'):
        overlay = _load_yaml(HARNESS_DIR / name)['services']
        extra = set(overlay) - set(SERVICES) - {'proxy'}
        # the built overlay also names workers the base builds from the same anchors
        assert 'fake-frame-engine' not in overlay, name
        assert {'front', 'frame-engine'} <= set(overlay) or name == 'compose.scale.yml', extra
    assert _load_yaml(HARNESS_DIR / 'compose.scale.yml')['services']['front']['ports'] == []


def test_the_data_init_writes_every_password_file_db_migrate_reads() -> None:
    script = '\n'.join(SERVICES['verify-data-init']['entrypoint'])
    loop = next(
        part.split(';', 1)[0]
        for part in script.split('for n in ')[1:]
        if '/secrets/postgres/' in part.split('done', 1)[0]
    )
    written = set(loop.split())
    wanted = {
        value.rsplit('/', 1)[1].removesuffix('_password')
        for key, value in env(SERVICES['db-migrate']).items()
        if key.startswith('OP_DB_') and key.endswith('_PASSWORD_FILE')
    }
    assert wanted == {'super', 'owner', 'app', 'vector'}
    assert wanted <= written
