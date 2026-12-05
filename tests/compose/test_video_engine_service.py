"""The video engine's services (profiles `video`, `video-second-gpu`): shape, mounts, cards, ports.

Docs: https://docs.docker.com/reference/compose-file/services/ (profiles, pull_policy, init, healthcheck,
depends_on, volumes long syntax `bind.create_host_path`), https://docs.docker.com/reference/compose-file/
build/#additional_contexts (the engine source is a named build context).
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _load_yaml, _services
from compose.test_image_policy import final_user, is_root


ENGINES = ('video-engine-0', 'video-engine-1')
PROFILES = {'video-engine-0': 'video', 'video-engine-1': 'video-second-gpu'}
DOCKERFILE = REPO_ROOT / 'docker' / 'video-engine' / 'Dockerfile'
IMAGE = '${OP_VIDEO_ENGINE_IMAGE:-openprocessor-video-engine:local}'


def _engine(name: str) -> dict[str, Any]:
    return _services()[name]


def _mounts(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """target -> {'source', 'read_only'} of every mount, short or long syntax."""
    out: dict[str, dict[str, Any]] = {}
    for entry in spec['volumes']:
        if isinstance(entry, dict):
            out[entry['target']] = {
                'source': entry['source'],
                'read_only': bool(entry.get('read_only')),
            }
        else:
            # the source may hold `${VAR:-default}`, so the target is read from the right
            match = re.fullmatch(r'(.*):(/[^:]*)(?::(ro|rw))?', str(entry))
            assert match, entry
            out[match.group(2)] = {'source': match.group(1), 'read_only': match.group(3) == 'ro'}
    return out


def _dockerfile_env() -> dict[str, str]:
    runtime = DOCKERFILE.read_text().split('AS runtime', maxsplit=1)[1]
    block = re.search(r'^ENV (.*?)(?=^\S)', runtime, re.MULTILINE | re.DOTALL)
    assert block, 'the runtime stage has no ENV block'
    pairs = re.findall(r'(\w+)=(\S+)', block.group(1).replace('\\\n', ' '))
    return dict(pairs)


@pytest.mark.parametrize('name', ENGINES)
def test_each_engine_is_opt_in_by_its_own_profile(name: str) -> None:
    assert _engine(name)['profiles'] == [PROFILES[name]]


@pytest.mark.parametrize('name', ENGINES)
def test_the_image_is_local_and_never_pulled(name: str) -> None:
    engine = _engine(name)
    assert engine['image'] == IMAGE
    assert engine['pull_policy'] == 'never'
    assert 'build' not in engine, (
        'docker-compose.yml is deploy-safe: the build lives in the dev overlay'
    )


def test_the_dev_overlay_builds_one_image_for_both_engines() -> None:
    dev = _load_yaml(REPO_ROOT / 'docker-compose.dev.yml')['services']
    assert dev['video-engine-0']['build'] == {
        'context': 'docker/video-engine',
        'dockerfile': 'Dockerfile',
        'target': 'runtime',
        'additional_contexts': {'engine_src': './native/video_engine'},
    }
    assert 'build' not in dev.get('video-engine-1', {})


@pytest.mark.parametrize('name', ENGINES)
def test_the_engine_comes_back_by_itself_under_an_init(name: str) -> None:
    engine = _engine(name)
    assert engine['restart'] == 'always'
    assert engine['init'] is True
    assert 'no-new-privileges:true' in engine['security_opt']
    assert engine['user'] == '10001:10001'
    assert not is_root(str(engine['user']))


@pytest.mark.parametrize('name', ENGINES)
def test_nvdec_is_reachable_through_the_video_driver_capability(name: str) -> None:
    env = [e for e in _engine(name)['environment'] if e.startswith('NVIDIA_DRIVER_CAPABILITIES=')]
    assert env == ['NVIDIA_DRIVER_CAPABILITIES=compute,video,utility']


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('video-engine-0', '${VIDEO_ENGINE_0_GPU_ID:-0}'),
        ('video-engine-1', '${VIDEO_ENGINE_1_GPU_ID:-2}'),
    ],
)
def test_each_engine_reserves_one_card_by_its_own_setting(name: str, expected: str) -> None:
    devices = _engine(name)['deploy']['resources']['reservations']['devices']
    assert len(devices) == 1
    assert devices[0]['device_ids'] == [expected]
    assert devices[0]['capabilities'] == ['gpu']


def test_no_default_or_documented_value_is_gpu_1() -> None:
    """GPU 1 of the development host is another session's card."""
    defaults = re.findall(
        r'\$\{VIDEO_ENGINE_\d_GPU_ID:-([^}]*)\}', (REPO_ROOT / 'docker-compose.yml').read_text()
    )
    harness = (REPO_ROOT / 'docker' / 'test' / 'compose.yml').read_text()
    defaults += re.findall(r'\$\{VIDEO_ENGINE_\d_GPU_ID:-([^}]*)\}', harness)
    assert defaults
    assert '1' not in defaults
    documented = re.findall(
        r'^#?\s*VIDEO_ENGINE_\d_GPU_ID=(\S*)', (REPO_ROOT / 'env.template').read_text(), re.M
    )
    assert documented
    assert '1' not in documented


@pytest.mark.parametrize('name', ENGINES)
def test_the_media_mounts_are_the_workers_paths_and_read_only(name: str) -> None:
    mounts = _mounts(_engine(name))
    services = _services()
    worker = services.get('media-analyse-worker') or services['library-worker']
    worker_mounts = _mounts(worker)
    for target in ('/data/store', '/data/source', '/var/lib/openprocessor'):
        assert mounts[target]['read_only'], f'{target} must be read-only in the engine'
        assert mounts[target]['source'] == worker_mounts[target]['source'], target


@pytest.mark.parametrize('name', ENGINES)
def test_the_models_folder_is_read_only_and_never_created_by_docker(name: str) -> None:
    models = next(
        e
        for e in _engine(name)['volumes']
        if isinstance(e, dict) and e['target'] == '/models/video'
    )
    assert models['type'] == 'bind'
    assert models['source'] == '${OP_MODEL_CACHE_DIR:-.}/pytorch_models/video'
    assert models['read_only'] is True
    assert models['bind'] == {'create_host_path': False}


@pytest.mark.parametrize('name', ENGINES)
def test_the_engines_volume_is_where_the_image_looks_for_it(name: str) -> None:
    env = _dockerfile_env()
    mounts = _mounts(_engine(name))
    assert mounts[env['VE_ENGINES_ROOT']] == {
        'source': 'openprocessor-video-engines',
        'read_only': False,
    }
    assert 'openprocessor-video-engines' in _load_yaml(REPO_ROOT / 'docker-compose.yml')['volumes']


def test_the_media_roots_the_image_allows_are_the_mounted_paths() -> None:
    roots = set(_dockerfile_env()['VE_MEDIA_ROOTS'].split(':'))
    assert roots == {'/data/store', '/data/source', '/var/lib/openprocessor'}
    assert roots <= set(_mounts(_engine('video-engine-0')))


@pytest.mark.parametrize(('name', 'port'), [('video-engine-0', '4618'), ('video-engine-1', '4619')])
def test_only_the_metrics_port_is_published_and_on_loopback(name: str, port: str) -> None:
    var = f'VIDEO_ENGINE_{name[-1]}_METRICS_PORT'
    assert _engine(name)['ports'] == [f'${{OP_BIND_ADDRESS:-127.0.0.1}}:${{{var}:-{port}}}:8002']
    assert _dockerfile_env()['VE_METRICS_PORT'] == '8002'


@pytest.mark.parametrize('name', ENGINES)
def test_ready_means_every_engine_is_built(name: str) -> None:
    health = _engine(name)['healthcheck']
    assert health['test'] == ['CMD', '/opt/openprocessor/video-engine/bin/video_engine', '--probe']
    # the first start builds TensorRT engines: minutes, not seconds
    assert int(str(health['start_period']).rstrip('s')) >= 600


@pytest.mark.parametrize('name', ENGINES)
def test_the_engine_waits_for_the_volumes_it_mounts(name: str) -> None:
    assert (
        _engine(name)['depends_on']['volumes-init']['condition'] == 'service_completed_successfully'
    )


def test_the_drain_fits_in_the_stop_grace() -> None:
    drain = int(_dockerfile_env()['VE_DRAIN_SECONDS'])
    for name in ENGINES:
        grace = int(str(_engine(name)['stop_grace_period']).rstrip('s'))
        assert grace > drain


@pytest.mark.parametrize('name', ENGINES)
def test_every_setting_the_entrypoint_reads_is_passed_and_documented(name: str) -> None:
    env = {e.split('=', 1)[0]: e.split('=', 1)[1] for e in _engine(name)['environment']}
    assert env['OP_VIDEO_ENGINE_SLOTS'] == '${OP_VIDEO_ENGINE_SLOTS:-16}'
    assert env['OP_VIDEO_ENGINE_FRESH_SLOTS'] == '${OP_VIDEO_ENGINE_FRESH_SLOTS:-2}'
    assert env['OP_VIDEO_DETECTOR_PRECISION'] == '${OP_VIDEO_DETECTOR_PRECISION:-fp16}'
    template = (REPO_ROOT / 'env.template').read_text()
    entrypoint = (REPO_ROOT / 'docker' / 'video-engine' / 'entrypoint.sh').read_text()
    for var in sorted(set(re.findall(r'\bOP_VIDEO_[A-Z_]+', entrypoint))):
        assert re.search(rf'^#?\s*{var}=', template, re.M), f'{var} is not in env.template'
        assert var in env, f'{var} is read by the entrypoint but not passed by compose'


def test_the_image_runs_as_a_numeric_non_root_user() -> None:
    user = final_user(DOCKERFILE.read_text(), 'runtime')
    assert user is not None
    assert not is_root(user)
    assert user.split(':')[0].isdigit(), 'a numeric user lets an orchestrator verify non-root'


def test_the_base_image_is_pinned_by_digest() -> None:
    assert re.search(r'^ARG DS_BASE=\S+@sha256:[0-9a-f]{64}$', DOCKERFILE.read_text(), re.M)


def test_the_harness_runs_the_engine_only_on_request_and_never_pulls_it() -> None:
    harness = _load_yaml(REPO_ROOT / 'docker' / 'test' / 'compose.yml')
    engine = harness['services']['video-engine-0']
    assert engine['profiles'] == ['video']
    assert engine['pull_policy'] == 'never'
    assert 'video-engines' in harness['volumes']
    assert {'/data/store', '/data/source', '/var/lib/openprocessor'} <= set(_mounts(engine))
    assert not any(
        isinstance(e, str) and ('4618' in e or '4619' in e) for e in engine.get('ports', [])
    ), 'the harness publishes no host port'


def test_prometheus_scrapes_both_engines_on_the_metrics_port() -> None:
    import yaml

    config = yaml.safe_load((REPO_ROOT / 'monitoring' / 'prometheus.yml').read_text())
    job = next(j for j in config['scrape_configs'] if j['job_name'] == 'video-engine')
    assert job['dns_sd_configs'] == [{'names': list(ENGINES), 'type': 'A', 'port': 8002}]


def test_the_installer_plans_both_metrics_ports() -> None:
    text = (REPO_ROOT / 'setup-openprocessor.sh').read_text()
    assert '"VIDEO_ENGINE_0_METRICS_PORT 4618 video"' in text
    assert '"VIDEO_ENGINE_1_METRICS_PORT 4619 video"' in text


def test_the_make_target_builds_and_never_pushes() -> None:
    makefile = (REPO_ROOT / 'Makefile').read_text()
    target = re.search(r'^video-engine-image:.*\n((?:\t.*\n)+)', makefile, re.M)
    assert target
    assert '--profile video build video-engine-0' in target.group(1)
    assert 'push' not in target.group(1)
