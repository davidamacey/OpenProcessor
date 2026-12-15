"""`openprocessor config image` and `config workers`: write one key of the install's .env, check first, never print a secret."""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

CLI_CORE = REPO_ROOT / 'scripts' / 'lib' / 'cli_core.sh'
COMPOSE = {
    'services': {
        'api-py': {
            'image': '${OP_API_IMAGE:-${OP_IMAGE_REPO:-davidamacey}/openprocessor:${OP_IMAGE_TAG:-0.7.0}}'
        },
        'jobs-worker': {'image': '${OP_API_IMAGE:-x}'},
        'frame-engine': {'image': '${OP_FRAME_ENGINE_IMAGE:-x}'},
        'valkey': {'image': 'valkey/valkey:9.2.1'},
    }
}
STUBS = (
    '_env_value() { awk -F= -v k="$1" \'$1 == k { print substr($0, length(k) + 2) }\' "$PROJECT_DIR/.env"; }; '
    'log_error() { echo "ERR $*" >&2; }; log_warn() { echo "WARN $*" >&2; }; log_success() { echo "OK $*"; }; '
    'dc() { cat "$PROJECT_DIR/compose.json"; }; '
    # `have=local` or `have=registry` in the environment of the call says where the image is
    '_config_image_local() { [[ "${have:-}" == local ]]; }; '
    '_config_image_remote() { [[ "${have:-}" == registry ]]; }; '
)
ENV = 'OP_IMAGE_REPO=myrepo\nOP_FOOTPRINT=standard\nOP_LAYOUT=scale\nOP_DB_PASSWORD_TOKEN=hunter2\n'


def _cli(
    tmp_path: Path, env_text: str, call: str, have: str = ''
) -> subprocess.CompletedProcess[str]:
    (tmp_path / '.env').write_text(env_text)
    (tmp_path / 'compose.json').write_text(json.dumps(COMPOSE))
    return subprocess.run(
        [
            'bash',
            '-c',
            f'PROJECT_DIR="{tmp_path}"; have={have}; source "{CLI_CORE}"; {STUBS} {call}',
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_a_tag_sets_the_key_of_the_service_with_the_install_repository(tmp_path: Path) -> None:
    done = _cli(tmp_path, ENV, 'cmd_config image frame-engine 0.8.0-rc1', 'local')
    assert done.returncode == 0, done.stderr
    assert (
        'OP_FRAME_ENGINE_IMAGE=myrepo/openprocessor-frame-engine:0.8.0-rc1'
        in (tmp_path / '.env').read_text()
    )
    assert 'restart frame-engine' in done.stdout
    assert 'hunter2' not in done.stdout + done.stderr


def test_a_whole_reference_is_taken_as_given_when_the_registry_has_it(tmp_path: Path) -> None:
    done = _cli(tmp_path, ENV, 'cmd_config image frame-engine other/fe:dev', 'registry')
    assert done.returncode == 0, done.stderr
    assert 'OP_FRAME_ENGINE_IMAGE=other/fe:dev' in (tmp_path / '.env').read_text()


def test_a_service_that_shares_its_key_says_which_move_with_it(tmp_path: Path) -> None:
    done = _cli(tmp_path, ENV, 'cmd_config image api-py 0.8.0', 'local')
    assert done.returncode == 0, done.stderr
    assert 'OP_API_IMAGE=myrepo/openprocessor:0.8.0' in (tmp_path / '.env').read_text()
    assert 'api-py' in done.stderr
    assert 'jobs-worker' in done.stderr


def test_an_unknown_service_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    done = _cli(tmp_path, ENV, 'cmd_config image nope 1.0', 'local')
    assert done.returncode == 2
    assert 'not a service' in done.stderr
    assert (tmp_path / '.env').read_text() == ENV


def test_a_service_with_a_fixed_image_is_refused(tmp_path: Path) -> None:
    done = _cli(tmp_path, ENV, 'cmd_config image valkey 1.0', 'local')
    assert done.returncode == 2
    assert 'fixed reference' in done.stderr


def test_an_image_that_exists_nowhere_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    done = _cli(tmp_path, ENV, 'cmd_config image frame-engine 9.9.9', '')
    assert done.returncode == 1
    assert 'neither in the local image store nor in its registry' in done.stderr
    assert (tmp_path / '.env').read_text() == ENV


def test_a_tag_or_reference_that_could_carry_more_than_an_image_is_refused(tmp_path: Path) -> None:
    for bad in ('"1.0;rm"', "'a$b/c:1'", '"x y/z:1"'):
        done = _cli(tmp_path, ENV, f'cmd_config image frame-engine {bad}', 'local')
        assert done.returncode == 2, bad
    assert (tmp_path / '.env').read_text() == ENV


def test_the_arguments_are_checked(tmp_path: Path) -> None:
    assert _cli(tmp_path, ENV, 'cmd_config image frame-engine').returncode == 2


def test_a_digest_pinned_key_set_by_tag_warns_it_is_no_longer_verified(tmp_path: Path) -> None:
    pinned = (
        ENV + 'OP_FRAME_ENGINE_IMAGE=myrepo/openprocessor-frame-engine@sha256:' + 'a' * 64 + '\n'
    )
    done = _cli(tmp_path, pinned, 'cmd_config image frame-engine 0.8.0', 'local')
    assert done.returncode == 0, done.stderr
    assert 'images.lock' in done.stderr


def test_workers_show_and_set(tmp_path: Path) -> None:
    shown = _cli(tmp_path, ENV + 'API_WORKERS=12\n', 'cmd_config workers')
    assert 'API_WORKERS=12' in shown.stdout
    done = _cli(tmp_path, ENV + 'API_WORKERS=12\nWEB_CONCURRENCY=99\n', 'cmd_config workers 4')
    assert done.returncode == 0, done.stderr
    text = (tmp_path / '.env').read_text()
    assert 'API_WORKERS=4' in text.splitlines()
    assert 'WEB_CONCURRENCY in .env is ignored' in done.stderr
    assert 'restart api-py' in done.stdout


def test_workers_on_home_restart_the_combined_container(tmp_path: Path) -> None:
    home = 'OP_FOOTPRINT=tiny\nOP_LAYOUT=home\n'
    (tmp_path / 'deploy' / 'compose').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'deploy/compose/docker-compose.home.yml').write_text('services: {}\n')
    done = _cli(tmp_path, home, 'cmd_config workers 3')
    assert done.returncode == 0, done.stderr
    assert 'restart api' in done.stdout
    assert 'api-py' not in done.stdout


def test_workers_are_refused_when_they_outnumber_the_database_connections(tmp_path: Path) -> None:
    done = _cli(
        tmp_path, ENV + 'OP_DB_API_CONNECTIONS_TOTAL=8\nOP_API_REPLICAS=2\n', 'cmd_config workers 5'
    )
    assert done.returncode == 2
    assert 'API_WORKERS' not in (tmp_path / '.env').read_text()


def test_workers_must_be_a_positive_number(tmp_path: Path) -> None:
    for bad in ('0', 'x', '-2', '1.5'):
        assert _cli(tmp_path, ENV, f'cmd_config workers {bad}').returncode == 2, bad
