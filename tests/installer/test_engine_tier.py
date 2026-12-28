"""`setup-openprocessor.sh --tiers engine`: the image engine alone, with nothing of the product.

The installer runs under the docker shim; the config it wrote is then resolved by the real `docker compose config`,
which reads files only (https://docs.docker.com/reference/cli/docker/compose/config/), so no daemon is touched.
"""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING, Any

import pytest
from _setup_dry_run_helpers import configure, dry, env_file
from installer_harness import PROJECT, RELEASE, REPO_ROOT, SCRIPT, run_bash


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

# every file under secrets/ an engine install has: the clients file, the operator client's secret, and the empty
# token of the model download
ENGINE_SECRETS = ['engine/clients.toml', 'engine/clients/openprocessor', 'huggingface/token']
PRODUCT_PORT_KEYS = ('API_PORT', 'PHONE_UPLOAD_PORT')


def _secrets(inst: Path) -> list[str]:
    root = inst / 'secrets'
    return sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())


def _resolved(inst: Path) -> dict[str, Any]:
    """`docker compose config` of the install, with the file list its CLI uses."""
    listed = run_bash(
        f'source "{inst}/scripts/lib/compose_files.sh" && compose_file_args "{inst}" '
        '&& printf "%s\\n" "${COMPOSE_FILE_ARGS[@]}"'
    )
    assert listed.returncode == 0, listed.stderr
    env_files = [p for p in (inst / '.install' / 'managed.env', inst / '.env') if p.is_file()]
    done = subprocess.run(
        [
            'docker',
            'compose',
            '-p',
            PROJECT,
            *[arg for path in env_files for arg in ('--env-file', str(path))],
            '--project-directory',
            str(inst),
            *listed.stdout.split(),
            'config',
            '--format',
            'json',
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': '/tmp'},
    )
    return json.loads(done.stdout)


def _engine_install(shimmed: Shimmed, *extra: str) -> Path:
    done = configure(shimmed, *extra, tiers='engine')
    assert done.returncode == 0, done.stdout + done.stderr
    return (shimmed.root / 'inst').resolve()


def test_the_engine_install_makes_no_secret_or_folder_of_the_product(shimmed: Shimmed) -> None:
    inst = _engine_install(shimmed)
    assert _secrets(inst) == ENGINE_SECRETS
    assert (inst / 'secrets' / 'huggingface' / 'token').read_text() == ''
    assert not (inst / 'library-backup').exists()
    assert not (inst / 'data' / 'samples').exists()
    values = env_file(shimmed)
    assert values['OP_TIERS'] == 'engine'
    assert values['COMPOSE_PROFILES'] == ''


def test_the_resolved_config_needs_only_what_the_engine_install_made(shimmed: Shimmed) -> None:
    inst = _engine_install(shimmed)
    config = _resolved(inst)
    assert sorted(config['services']) == ['frame-engine', 'volumes-init']
    binds = [
        v['source']
        for service in config['services'].values()
        for v in service.get('volumes', [])
        if v['type'] == 'bind'
    ]
    assert binds
    assert [source for source in binds if not (inst / source).exists()] == []


def test_the_published_engine_port_needs_only_what_the_engine_install_made(
    shimmed: Shimmed,
) -> None:
    done = configure(shimmed, tiers='engine', OP_ENGINE_BIND_ADDRESS='127.0.0.1')
    assert done.returncode == 0, done.stdout + done.stderr
    inst = (shimmed.root / 'inst').resolve()
    with (inst / '.env').open('a') as env:
        env.write('OP_ENGINE_BIND_ADDRESS=127.0.0.1\n')
    engine = _resolved(inst)['services']['frame-engine']
    assert sorted(p['target'] for p in engine['ports']) == [8002, 8003]
    missing = [
        v['source']
        for v in engine['volumes']
        if v['type'] == 'bind' and not (inst / v['source']).exists()
    ]
    assert missing == []


def test_the_engine_install_writes_no_port_and_no_address_of_the_product(shimmed: Shimmed) -> None:
    done = dry(shimmed, tiers='engine')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'http://127.0.0.1:4603' not in done.stdout
    assert 'service keys' not in done.stdout.lower()
    assert 'backup place' not in done.stdout.lower()
    inst = _engine_install(shimmed)
    managed = (inst / '.install' / 'managed.env').read_text()
    assert 'FRAME_ENGINE_METRICS_PORT=' in managed
    assert not [
        key for key in (*PRODUCT_PORT_KEYS, 'OP_PUBLIC_URL') if f'\n{key}=' in f'\n{managed}'
    ]


@pytest.mark.parametrize(('encoder', 'group'), [('pe', 'pe'), ('mobileclip', 'mobileclip')])
def test_the_engine_model_groups_leave_the_plate_models_out(encoder: str, group: str) -> None:
    """One encoder, the chosen one: MobileCLIP's weights are downloaded only when asked for (ATTRIBUTION.md)."""
    done = run_bash(
        f'source "{REPO_ROOT}/scripts/lib/model_groups.sh" '
        f'&& OP_CORE_ENCODER={encoder} model_setup_groups_for_tiers engine'
    )
    assert done.returncode == 0, done.stderr
    groups = done.stdout.split()
    assert not {'plate_detector', 'plate_reader', 'video'} & set(groups)
    assert sorted(groups) == sorted(['preflight', 'yolo', group, 'faces', 'ocr', 'pose', 'engines'])


@pytest.mark.parametrize('tiers', ['engine,core', 'cropwright,engine', 'engine,vlm'])
def test_engine_beside_another_tier_is_refused_with_the_reason(
    shimmed: Shimmed, tiers: str
) -> None:
    done = dry(shimmed, tiers=tiers)
    assert done.returncode == 2, done.stdout + done.stderr
    assert 'the engine tier is the image engine alone and takes no other tier' in done.stderr
    assert not (shimmed.root / 'inst').exists()


@pytest.mark.parametrize(
    ('option', 'name'),
    [
        (('--with-monitoring',), '--with-monitoring'),
        (('--sample-data',), '--sample-data'),
        (('--layout', 'home'), '--layout home'),
    ],
)
def test_an_option_of_the_product_is_refused(
    shimmed: Shimmed, option: tuple[str, ...], name: str
) -> None:
    done = dry(shimmed, *option, tiers='engine')
    assert done.returncode == 2, done.stdout + done.stderr
    assert f'{name} belongs to the product' in done.stderr


def test_a_product_install_is_not_narrowed_to_the_engine(shimmed: Shimmed) -> None:
    assert configure(shimmed, tiers='core').returncode == 0
    inst = shimmed.root / 'inst'
    before = (inst / '.env').read_text()
    done = configure(shimmed, tiers='engine')
    assert done.returncode == 2, done.stdout + done.stderr
    assert '--tiers engine is for a new install' in done.stderr
    assert (inst / '.env').read_text() == before


def test_a_product_rerun_resolves_to_the_same_services(shimmed: Shimmed) -> None:
    assert configure(shimmed, tiers='core,cropwright').returncode == 0
    inst = (shimmed.root / 'inst').resolve()
    first = sorted(_resolved(inst)['services'])
    done = configure(shimmed, tiers=None)
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_TIERS'] == 'core,cropwright'
    services = sorted(_resolved(inst)['services'])
    assert services == first
    assert {'api', 'postgres', 'valkey', 'db-migrate', 'frame-engine', 'cropwright'} <= set(
        services
    )


def test_an_engine_rerun_stays_the_engine_alone(shimmed: Shimmed) -> None:
    inst = _engine_install(shimmed)
    done = configure(shimmed, tiers=None)
    assert done.returncode == 0, done.stdout + done.stderr
    assert env_file(shimmed)['OP_TIERS'] == 'engine'
    assert _secrets(inst) == ENGINE_SECRETS
    assert sorted(_resolved(inst)['services']) == ['frame-engine', 'volumes-init']


def test_an_engine_install_starts_and_checks_the_engine_only(shimmed: Shimmed) -> None:
    shimmed.flag('allow_mutations')
    done = shimmed.run(
        [
            '--unattended',
            '--dir',
            'inst',
            '--project',
            PROJECT,
            '--version',
            RELEASE,
            '--tiers',
            'engine',
        ],
        OP_HEALTH_TIMEOUT='1',
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'the engine is ready' in done.stdout + done.stderr
    calls = shimmed.mutating_docker_calls()
    assert [c for c in calls if ' --wait-timeout 1 --no-deps frame-engine' in c], calls
    text = '\n'.join(shimmed.log_lines('docker compose') + shimmed.log_lines('curl'))
    for product in ('api-py', 'db-migrate', 'postgres', '4603', 'backup'):
        assert product not in text, f'the install asked for {product}'
    assert _secrets((shimmed.root / 'inst').resolve()) == ENGINE_SECRETS


def test_an_engine_install_can_add_the_product(shimmed: Shimmed) -> None:
    inst = _engine_install(shimmed)
    done = configure(shimmed, tiers='core')
    assert done.returncode == 0, done.stdout + done.stderr
    assert {'api', 'postgres', 'frame-engine'} <= set(_resolved(inst)['services'])
    assert [s for s in _secrets(inst) if s.startswith('postgres/')]


# --- the CLI of an engine install ------------------------------------------------


def _cli(shimmed: Shimmed, inst: Path, *args: str) -> subprocess.CompletedProcess:
    return shimmed.run(list(args), script=inst / 'openprocessor', timeout=60, OP_HEALTH_TIMEOUT='1')


@pytest.mark.parametrize('command', ['start', 'status', 'health'])
def test_the_engine_cli_asks_the_engine_only(shimmed: Shimmed, command: str) -> None:
    inst = _engine_install(shimmed)
    shimmed.log.write_text('')
    done = _cli(shimmed, inst, command)
    calls = '\n'.join(shimmed.log_lines('docker compose') + shimmed.log_lines('curl'))
    assert 'frame-engine' in calls, done.stdout + done.stderr
    for product in ('api-py', 'db-migrate', 'postgres', 'valkey', '4603', 'jobs-worker'):
        assert product not in calls, f'{command} asked for {product}'
    assert _secrets(inst) == ENGINE_SECRETS


@pytest.mark.parametrize(
    'command', [('curation', 'up'), ('backup', 'init'), ('user', 'list'), ('restart', 'api-py')]
)
def test_the_engine_cli_refuses_a_command_of_the_product(
    shimmed: Shimmed, command: tuple[str, ...]
) -> None:
    inst = _engine_install(shimmed)
    done = _cli(shimmed, inst, *command)
    assert done.returncode == 1, done.stdout + done.stderr
    assert 'the image engine alone' in done.stderr + done.stdout
    assert _secrets(inst) == ENGINE_SECRETS


@pytest.mark.parametrize(
    'command', [('restart',), ('restart', 'frame-engine'), ('logs',), ('stop',)]
)
def test_the_engine_cli_runs_its_own_commands(shimmed: Shimmed, command: tuple[str, ...]) -> None:
    inst = _engine_install(shimmed)
    done = _cli(shimmed, inst, *command)
    assert done.returncode == 0, done.stdout + done.stderr
    assert _secrets(inst) == ENGINE_SECRETS


def test_the_engine_models_command_installs_the_engine_groups(shimmed: Shimmed) -> None:
    inst = _engine_install(shimmed)
    listed = run_bash(
        f'export PROJECT_DIR="{inst}" SCRIPT_DIR="{inst}/scripts"; '
        'source "$SCRIPT_DIR/lib/compose_files.sh"; source "$SCRIPT_DIR/lib/cli_core.sh"; '
        '_models_load_env && echo "$_MODELS_TIERS"'
    )
    assert listed.stdout.split() == ['engine'], listed.stderr


def test_help_names_the_engine_tier() -> None:
    done = run_bash(f'bash "{SCRIPT}" --help')
    assert 'engine, alone' in done.stdout, done.stderr
