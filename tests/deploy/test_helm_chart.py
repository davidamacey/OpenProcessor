"""The scale-out chart (`deploy/helm/openprocessor`), rendered with `helm template`.

What these prove that no other step proves: the chart stays equal to the compose stack it scales out
(queues, concurrency, grace periods, commands), every pod is non-root with probes on routes that
exist, the scaler reads the lists the workers consume, and the long-task rules of the plan hold
(deployment profiles plan, section 12, lane 15). Schema validity of each object is the job of
`scripts/deploy/validate_helm_chart.sh` (kubeconform), run as a hook.

Docs: https://helm.sh/docs/helm/helm_template/, https://keda.sh/docs/2.21/scalers/redis-lists/,
https://keda.sh/docs/2.21/reference/scaledobject-spec/,
https://kubernetes.io/docs/tasks/configure-pod-container/security-context/,
https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/.
"""

from __future__ import annotations

import base64
import re
import tomllib
from typing import Any

import pytest
import yaml
from compose._helpers import REPO_ROOT as COMPOSE_ROOT, _services
from fastapi.routing import APIRoute

from deploy._helm import CHART, HELM, named, of_kind, pod_spec, render
from src.config.queue import QUEUE_PROFILE, TaskQueues


pytestmark = pytest.mark.skipif(
    HELM is None, reason='helm is not installed (the hook fails without it)'
)

# A queue the chart deliberately has no worker for, with the reason.
NOT_IN_CHART = {
    TaskQueues.BACKUP: 'needs the restic repository secrets and a backup target; not templated yet',
    TaskQueues.ARBITER: 'overlay-only queue (the GPU arbiter mounts the Docker socket)',
}
FULLNAME = 'op-openprocessor'
CLIENTS_SECRET = f'{FULLNAME}-engine-clients'
# The optional workers that run another image, switched on so no pod goes unchecked.
EVERY_POD = ('workers.gpu_probe.enabled=true', 'workers.media_render.enabled=true')
# Who holds the engine's clients: the chart, also beside the user's passwords, or a Secret the user names.
CLIENTS_CASES = [
    ((), CLIENTS_SECRET),
    (('secrets.existingSecret=mine',), CLIENTS_SECRET),
    (('secrets.engineClientsSecret=own',), 'own'),
]


def _values() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((CHART / 'values.yaml').read_text())
    return loaded


def _compose_workers() -> dict[str, dict[str, Any]]:
    """Queue -> the compose service that consumes it, for the Celery workers."""
    found: dict[str, dict[str, Any]] = {}
    for service in _services().values():
        command = service.get('command')
        text = command if isinstance(command, str) else ' '.join(str(c) for c in command or [])
        match = re.search(r'\bcelery -A src\.tasks\.app worker -Q (\w+)', text)
        if match:
            found[match.group(1)] = {'service': service, 'command': text}
    return found


def _default(text: str, flag: str) -> int | None:
    """The default of `flag N`, `flag=N` or `flag=${VAR:-N}` in a compose command line."""
    match = re.search(rf'{re.escape(flag)}[ =](?:\$\{{\w+:-(\d+)\}}|(\d+))', text)
    return int(match.group(1) or match.group(2)) if match else None


def _containers(docs: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    pods = [d for d in docs if d['kind'] in ('Deployment', 'StatefulSet', 'Job')]
    return [
        (f'{d["metadata"]["name"]}/{c["name"]}', c) for d in pods for c in pod_spec(d)['containers']
    ]


def test_chart_version_matches_the_release() -> None:
    chart = yaml.safe_load((CHART / 'Chart.yaml').read_text())
    assert chart['appVersion'] == (COMPOSE_ROOT / 'VERSION').read_text().strip()


def test_every_core_queue_has_one_consumer_or_a_reason() -> None:
    docs = render()
    consumed = {'periodic'}  # the singleton periodic worker
    for deploy in of_kind(docs, 'Deployment'):
        command = pod_spec(deploy)['containers'][0].get('command', [])
        if '-Q' in command:
            consumed.add(command[command.index('-Q') + 1])
    core = {q for q, profile in QUEUE_PROFILE.items() if profile == 'core'}
    missing = {q for q in core if q not in consumed and q not in NOT_IN_CHART}
    assert not missing, f'queues with no consumer in the chart: {sorted(missing)}'
    assert all(q in TaskQueues.ALL for q in consumed), (
        'the chart names a queue the code does not declare'
    )


def test_worker_commands_follow_compose() -> None:
    """Concurrency and recycle limits are the compose defaults; the grace period is at least compose's."""
    compose = _compose_workers()
    docs = render(
        'workers.cluster.enabled=true',
        'workers.autolabel.enabled=true',
        'workers.assist_loop.enabled=true',
    )
    for kind, w in _values()['workers'].items():
        if w.get('image') or w['queue'] not in compose:
            continue
        text = compose[w['queue']]['command']
        deploy = named(docs, 'Deployment', f'{FULLNAME}-worker-{kind.replace("_", "-")}')
        command = ' '.join(pod_spec(deploy)['containers'][0]['command'])
        assert f'-Q {w["queue"]} ' in command + ' '
        assert w['concurrency'] == _default(text, '--concurrency') or w['concurrency'] == _default(
            text, '-c'
        ), kind
        assert w['maxTasksPerChild'] == _default(text, '--max-tasks-per-child'), kind
        grace = str(compose[w['queue']]['service'].get('stop_grace_period', ''))
        grace_match = re.search(r':-(\d+)\}?s', grace)
        assert grace_match is not None, kind
        compose_grace = int(grace_match.group(1))
        assert w['graceSeconds'] >= compose_grace, (
            f'{kind}: grace {w["graceSeconds"]} < compose {compose_grace}'
        )
        assert pod_spec(deploy)['terminationGracePeriodSeconds'] == w['graceSeconds']


def test_scale_down_never_kills_a_running_long_task() -> None:
    """Plan lane 15: soft shutdown, a grace period, a cooldown, and one replica for the long kinds."""
    values = _values()
    docs = render()
    for kind in ('jobs', 'library', 'library_scan'):
        assert values['workers'][kind]['minReplicas'] >= 1, f'{kind} outlives any grace period'
    for scaled in of_kind(docs, 'ScaledObject'):
        spec = scaled['spec']
        assert spec['cooldownPeriod'] >= 300
        down = spec['advanced']['horizontalPodAutoscalerConfig']['behavior']['scaleDown']
        assert down['stabilizationWindowSeconds'] >= 300
        assert down['policies'][0] == {
            'type': 'Pods',
            'value': 1,
            'periodSeconds': down['policies'][0]['periodSeconds'],
        }
    for deploy in of_kind(docs, 'Deployment'):
        if '-worker-' in deploy['metadata']['name']:
            env = {e['name']: e.get('value') for e in pod_spec(deploy)['containers'][0]['env']}
            assert env['REMAP_SIGTERM'] == 'SIGQUIT', deploy['metadata']['name']


def test_scalers_read_the_list_their_worker_consumes_with_a_secret() -> None:
    docs = render()
    auth = named(docs, 'TriggerAuthentication', f'{FULLNAME}-valkey')
    ref = auth['spec']['secretTargetRef'][0]
    assert ref['parameter'] == 'password'
    assert ref['key'] in named(docs, 'Secret', f'{FULLNAME}-secrets')['data']
    for scaled in of_kind(docs, 'ScaledObject'):
        (trigger,) = scaled['spec']['triggers']
        assert trigger['type'] == 'redis'
        meta = trigger['metadata']
        assert meta['address'] == f'{FULLNAME}-valkey:6379'
        assert meta['activationListLength'] == '0'
        assert 'password' not in meta, 'the password comes from the TriggerAuthentication'
        assert trigger['authenticationRef']['name'] == auth['metadata']['name']
        target = named(docs, 'Deployment', scaled['spec']['scaleTargetRef']['name'])
        worker = pod_spec(target)['containers'][0]['command']
        assert worker[worker.index('-Q') + 1] == meta['listName']


def test_external_tls_valkey_turns_on_enable_tls() -> None:
    docs = render(
        'valkey.mode=external', 'valkey.external.host=cache.internal', 'valkey.external.tls=true'
    )
    for scaled in of_kind(docs, 'ScaledObject'):
        assert scaled['spec']['triggers'][0]['metadata']['enableTLS'] == 'true'
    assert not of_kind(
        [d for d in docs if d['metadata']['name'].endswith('-valkey')], 'StatefulSet'
    )


def test_every_pod_is_non_root_and_drops_capabilities() -> None:
    docs = render('workers.gpu_probe.enabled=true')
    for deploy in [d for d in docs if d['kind'] in ('Deployment', 'StatefulSet', 'Job')]:
        name = deploy['metadata']['name']
        spec = pod_spec(deploy)
        assert spec['securityContext']['runAsNonRoot'] is True, name
        assert spec['securityContext']['seccompProfile']['type'] == 'RuntimeDefault', name
        assert spec['automountServiceAccountToken'] is False, name
        for container in spec['containers'] + spec.get('initContainers', []):
            sc = container['securityContext']
            assert sc['allowPrivilegeEscalation'] is False, f'{name}/{container["name"]}'
            assert sc['capabilities']['drop'] == ['ALL'], f'{name}/{container["name"]}'
            assert not sc.get('privileged'), f'{name}/{container["name"]}'


def test_long_running_containers_have_probes_on_routes_that_exist() -> None:
    from src.routers import health  # the routes the probes name

    routes = {route.path for route in health.router.routes if isinstance(route, APIRoute)}
    docs = render()
    for name, container in _containers(docs):
        if name.endswith(('/db-migrate', '/volumes-init')):
            continue
        assert 'livenessProbe' in container, f'{name} has no liveness probe'
        for key in ('livenessProbe', 'readinessProbe', 'startupProbe'):
            http = container.get(key, {}).get('httpGet')
            if http and name.startswith(f'{FULLNAME}-api-py'):
                assert http['path'] in routes, f'{name} {key} names {http["path"]}'
    api = pod_spec(named(docs, 'Deployment', f'{FULLNAME}-api-py'))['containers'][0]
    assert api['readinessProbe']['httpGet']['path'] == '/ready'
    assert api['livenessProbe']['httpGet']['path'] == '/live'


def test_api_pool_shares_use_the_autoscaler_ceiling() -> None:
    docs = render('apiPy.autoscaling.maxReplicas=9')
    api = pod_spec(named(docs, 'Deployment', f'{FULLNAME}-api-py'))['containers'][0]
    env = {e['name']: e.get('value') for e in api['env']}
    assert env['OP_API_REPLICAS'] == '9'
    assert env['WEB_CONCURRENCY'] == '1'
    assert named(docs, 'HorizontalPodAutoscaler', f'{FULLNAME}-api-py')['spec']['maxReplicas'] == 9
    assert 'replicas' not in named(docs, 'Deployment', f'{FULLNAME}-api-py')['spec']


def test_gpu_pods_request_the_device_plugin_resource() -> None:
    docs = render('workers.gpu_probe.enabled=true')
    engine = pod_spec(named(docs, 'Deployment', f'{FULLNAME}-frame-engine'))
    assert {c['name'] for c in engine['containers']} == {'frame-engine'}
    for container in engine['containers']:
        assert container['resources']['limits']['nvidia.com/gpu'] == 1
    assert engine['tolerations'][0]['key'] == 'nvidia.com/gpu'
    assert (
        named(docs, 'Deployment', f'{FULLNAME}-frame-engine')['spec']['strategy']['type']
        == 'Recreate'
    )
    for kind in ('media-remux', 'media-transcode', 'gpu-probe'):
        worker = pod_spec(named(docs, 'Deployment', f'{FULLNAME}-worker-{kind}'))['containers'][0]
        assert worker['resources']['limits']['nvidia.com/gpu'] == 1, kind
    cpu_only = pod_spec(named(docs, 'Deployment', f'{FULLNAME}-worker-jobs'))['containers'][0]
    assert 'nvidia.com/gpu' not in cpu_only['resources']['limits']


def test_the_frame_engine_keeps_no_volume_at_tmp() -> None:
    """The engine's restart record is `/tmp/op-frame-engine-restart.json` (`restart.rs`, `RECORD_PATH`). Under
    Kubernetes a restarted container gets a fresh writable layer, so the record is gone and the kubelet's
    CrashLoopBackOff is the only back-off (decided 12 Dec 2026: no stacked back-off). A volume at `/tmp` would
    keep the record across restarts and stack the engine's own delay on the kubelet's.

    Docs: https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/#restart-policy ("Container restarts").
    """
    spec = pod_spec(named(render(), 'Deployment', f'{FULLNAME}-frame-engine'))
    (engine,) = spec['containers']
    mounts = [m['mountPath'] for m in engine.get('volumeMounts', [])]
    assert not [m for m in mounts if m in ('/', '/tmp') or m.startswith('/tmp/')], mounts


def test_gpu_resource_name_is_one_setting() -> None:
    docs = render('gpu.resource=amd.com/gpu')
    text = yaml.safe_dump(docs)
    assert 'nvidia.com/gpu' not in text.replace('key: nvidia.com/gpu', '')
    assert 'amd.com/gpu' in text


def test_singletons_are_never_scaled() -> None:
    docs = render()
    for name in ('worker-periodic', 'beat'):
        deploy = named(docs, 'Deployment', f'{FULLNAME}-{name}')
        assert deploy['spec']['replicas'] == 1
        assert deploy['spec']['strategy']['type'] == 'Recreate'
    scaled = {s['spec']['scaleTargetRef']['name'] for s in of_kind(docs, 'ScaledObject')}
    assert f'{FULLNAME}-beat' not in scaled
    assert f'{FULLNAME}-worker-periodic' not in scaled


def test_migration_is_a_hook_that_waits_for_the_release() -> None:
    job = named(render(), 'Job', f'{FULLNAME}-db-migrate')
    assert job['metadata']['annotations']['helm.sh/hook'] == 'post-install,pre-upgrade'
    assert 'before-hook-creation' in job['metadata']['annotations']['helm.sh/hook-delete-policy']
    command = pod_spec(job)['containers'][0]['command']
    assert command == ['python', '-m', 'scripts.db.migrate', 'upgrade']


def test_only_cropwright_is_exposed() -> None:
    docs = render('ingress.enabled=true', 'ingress.host=photos.example.test')
    ingress = of_kind(docs, 'Ingress')[0]
    backends = {
        p['backend']['service']['name']
        for r in ingress['spec']['rules']
        for p in r['http']['paths']
    }
    assert backends == {f'{FULLNAME}-cropwright'}
    for service in of_kind(docs, 'Service'):
        assert service['spec'].get('type', 'ClusterIP') == 'ClusterIP', service['metadata']['name']
    policy = of_kind(docs, 'NetworkPolicy')[0]
    outside = [rule for rule in policy['spec']['ingress'] if 'namespaceSelector' in rule['from'][0]]
    assert [p['port'] for rule in outside for p in rule['ports']] == [8080]


def test_passwords_come_from_one_secret_and_existing_secret_wins() -> None:
    docs = render()
    keys = set(named(docs, 'Secret', f'{FULLNAME}-secrets')['data'])
    assert {
        'super_password',
        'owner_password',
        'app_password',
        'vector_password',
        'valkey_password',
        'valkey.conf',
        'library_token_key',
    } <= keys
    others = yaml.safe_dump([d for d in docs if d['kind'] != 'Secret'])
    for key, value in named(docs, 'Secret', f'{FULLNAME}-secrets')['data'].items():
        assert base64.b64decode(value).decode().strip() not in others, f'{key} sits in a manifest'
    external = render('secrets.existingSecret=mine')
    # The engine's clients are a Secret of their own: the user's has no such keys (tests below).
    assert [s['metadata']['name'] for s in of_kind(external, 'Secret')] == [CLIENTS_SECRET]
    pg = pod_spec(named(external, 'StatefulSet', f'{FULLNAME}-postgres'))
    assert pg['volumes'][0]['secret']['secretName'] == 'mine'


def test_postgres_loads_vchord_and_external_mode_has_no_statefulset() -> None:
    pg = named(render(), 'StatefulSet', f'{FULLNAME}-postgres')
    args = pod_spec(pg)['containers'][0]['args']
    assert 'shared_preload_libraries=vchord,pg_stat_statements,auto_explain' in args
    assert pod_spec(pg)['securityContext']['runAsUser'] == 999
    external = render('postgresql.mode=external', 'postgresql.external.host=pg.internal')
    assert [d['metadata']['name'] for d in of_kind(external, 'StatefulSet')] == [
        f'{FULLNAME}-valkey'
    ]
    migrate = pod_spec(named(external, 'Job', f'{FULLNAME}-db-migrate'))['containers'][0]
    env = {e['name']: e.get('value') for e in migrate['env']}
    assert env['OP_DB_HOST'] == 'pg.internal'


def test_a_disabled_kind_renders_nothing() -> None:
    docs = render('workers.media_analyse.enabled=false')
    names = {d['metadata']['name'] for d in docs}
    assert f'{FULLNAME}-worker-media-analyse' not in names


def _env(spec: dict[str, Any]) -> dict[str, str]:
    env: list[dict[str, str]] = spec['containers'][0].get('env', [])
    names = [e['name'] for e in env]
    assert len(names) == len(set(names)), 'a variable is set twice'
    return {e['name']: e.get('value', '') for e in env}


def test_the_engine_and_the_api_name_the_same_models() -> None:
    """The engine answers other apps with the models its own settings name, the API with those of its settings."""
    docs = render('config.coreEncoder=mobileclip', 'extraEnv.YOLO_MODEL=my_detector')
    pods = _workloads(docs)
    for pod in ('api-py', 'frame-engine'):
        env = _env(pods[pod])
        assert (env['OP_CORE_ENCODER'], env['YOLO_MODEL']) == ('mobileclip', 'my_detector'), pod


def test_the_engine_takes_clips_only_where_the_chart_says_so() -> None:
    for sets, wanted in (((), 'false'), (('frameEngine.clips=true',), 'true')):
        env = _env(_workloads(render(*sets))['frame-engine'])
        assert env['OP_FRAME_ENGINE_CLIPS'] == wanted
        # libnvcuvid is mounted into the container for this capability alone
        assert 'video' in env['NVIDIA_DRIVER_CAPABILITIES'].split(',')


def _workloads(docs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    pods = [d for d in docs if d['kind'] in ('Deployment', 'StatefulSet', 'Job')]
    return {d['metadata']['name'].removeprefix(f'{FULLNAME}-'): pod_spec(d) for d in pods}


def _mounts_of(spec: dict[str, Any], secret: str) -> list[tuple[str, dict[str, Any]]]:
    """(mount path, volume source) for every mount of the Secret `secret` in the pod."""
    volumes = {
        v['name']: v['secret']
        for v in spec['volumes']
        if v.get('secret', {}).get('secretName') == secret
    }
    containers = spec['containers'] + spec.get('initContainers', [])
    return [
        (m['mountPath'], volumes[m['name']])
        for c in containers
        for m in c.get('volumeMounts', [])
        if m['name'] in volumes
    ]


@pytest.mark.parametrize(('sets', 'secret'), CLIENTS_CASES)
def test_every_caller_of_the_engine_signs_in_with_the_products_secret(
    sets: tuple[str, ...], secret: str
) -> None:
    workloads = _workloads(render(*EVERY_POD, *sets))
    callers = {name for name, spec in workloads.items() if 'OP_FRAME_ENGINE_URL' in _env(spec)}
    assert callers == {n for n in workloads if n.startswith('worker-')} | {'api-py', 'beat'}
    for name in callers:
        env = _env(workloads[name])
        ((path, volume),) = _mounts_of(workloads[name], secret)
        # One key only: a caller never sees the clients file or another client's secret.
        assert volume['items'] == [{'key': 'openprocessor', 'path': 'openprocessor'}], name
        assert 'optional' not in volume, name
        assert env['OP_FRAME_ENGINE_CLIENT_SECRET_FILE'] == f'{path}/openprocessor', name
        assert env['OP_FRAME_ENGINE_CLIENT'] == 'openprocessor', name
        wanted = 'interactive' if name in {'api-py', 'worker-interactive'} else 'bulk'
        assert env['OP_FRAME_ENGINE_QUEUE_CLASS'] == wanted, name


@pytest.mark.parametrize(('sets', 'secret'), CLIENTS_CASES)
def test_the_engine_reads_the_clients_file_and_no_other_pod_does(
    sets: tuple[str, ...], secret: str
) -> None:
    workloads = _workloads(render(*EVERY_POD, *sets))
    engine = workloads.pop('frame-engine')
    ((path, volume),) = _mounts_of(engine, secret)
    # The whole Secret, so a client the owner adds needs no new template.
    assert 'items' not in volume
    assert 'optional' not in volume
    assert _env(engine)['OP_FRAME_ENGINE_CLIENTS_FILE'] == f'{path}/clients.toml'
    for name, spec in workloads.items():
        for _, other in _mounts_of(spec, secret):
            keys = [i['key'] for i in other.get('items', [])]
            assert keys, name
            assert 'clients.toml' not in keys, name


def test_the_migration_hook_needs_nothing_the_upgrade_has_not_made_yet() -> None:
    """A `pre-upgrade` hook runs before the release's new objects exist: mounting the clients Secret
    would hold the Job, and the upgrade of an older release, until it times out.

    Docs: https://helm.sh/docs/topics/charts_hooks/ ("The available hooks").
    """
    spec = _workloads(render())['db-migrate']
    assert not _mounts_of(spec, CLIENTS_SECRET)
    assert not [n for n in _env(spec) if n.startswith('OP_FRAME_ENGINE_')]


@pytest.mark.parametrize('sets', [(), ('secrets.existingSecret=mine',)])
def test_a_release_gets_a_clients_file_and_a_secret_of_its_own(sets: tuple[str, ...]) -> None:
    docs = render(*sets)
    made = named(docs, 'Secret', CLIENTS_SECRET)
    assert made['metadata']['annotations']['helm.sh/resource-policy'] == 'keep'
    data = {k: base64.b64decode(v).decode() for k, v in made['data'].items()}
    assert set(data) == {'clients.toml', 'openprocessor'}
    assert len(data['openprocessor']) >= 32
    ((path, _),) = _mounts_of(_workloads(docs)['frame-engine'], CLIENTS_SECRET)
    assert tomllib.loads(data['clients.toml']) == {
        'client': [
            {
                'name': 'openprocessor',
                'secret_file': f'{path}/openprocessor',
                'max_class': 'live',
                'max_in_flight': 512,
                'mounts': ['landing', 'source', 'projects'],
                'operator': True,
            }
        ]
    }
    others = yaml.safe_dump([d for d in docs if d['kind'] != 'Secret'])
    assert data['openprocessor'] not in others


def test_an_upgrade_keeps_what_the_cluster_holds() -> None:
    """`helm template` answers `lookup` with nothing, so this reads the template: each key must take the
    stored value first (`op.keep`). The upgrade itself needs a cluster and is not proven here.

    Docs: https://helm.sh/docs/chart_template_guide/functions_and_pipelines/#using-the-lookup-function
    """
    text = (CHART / 'templates' / 'engine-clients.yaml').read_text(encoding='utf-8')
    assert 'lookup "v1" "Secret" .Release.Namespace $name' in text
    data = text.split('\ndata:\n', 1)[1]
    kept = re.findall(
        r'^  (\S+): \{\{ include "op\.keep" \(dict "old" \$old "key" "([^"]+)"', data, re.M
    )
    assert kept == [('openprocessor', 'openprocessor'), ('clients.toml', 'clients.toml')]


def test_a_named_clients_secret_is_the_owners_and_none_is_made() -> None:
    docs = render('secrets.engineClientsSecret=own')
    # Not under the default name, and above all not under theirs: that would overwrite it.
    assert [s['metadata']['name'] for s in of_kind(docs, 'Secret')] == [f'{FULLNAME}-secrets']


# --- the segmenter (SAM 3) --------------------------------------------------------


def _env_of(docs: list[dict[str, Any]], component: str) -> dict[str, str]:
    return _env(pod_spec(named(docs, 'Deployment', f'{FULLNAME}-{component}')))


def _admits(policy: dict[str, Any], labels: dict[str, str]) -> set[int | None]:
    """The ports of ``policy`` a pod with ``labels`` may reach (``None``: every port)."""
    ports: set[int | None] = set()
    for rule in policy['spec']['ingress']:
        for source in rule['from']:
            wanted = source.get('podSelector', {}).get('matchLabels')
            if wanted is not None and wanted.items() <= labels.items():
                ports |= {p['port'] for p in rule.get('ports', [])} or {None}
    return ports


def test_the_segmenter_is_off_unless_asked_for() -> None:
    docs = render()
    assert not [d for d in docs if d['metadata']['name'].endswith('-segmenter')]
    assert 'OP_FRAME_ENGINE_SEGMENTER' not in _env_of(docs, 'frame-engine')
    assert 'OP_SEGMENTER_URL' not in _env_of(docs, 'worker-jobs')


def test_the_segmenter_is_one_gpu_pod_with_a_claim_for_its_weights() -> None:
    docs = render('segmenter.enabled=true')
    deploy = named(docs, 'Deployment', f'{FULLNAME}-segmenter')
    assert deploy['spec']['replicas'] == 1
    assert deploy['spec']['strategy']['type'] == 'Recreate'
    spec = pod_spec(deploy)
    assert spec['securityContext']['runAsNonRoot'] is True
    assert spec['automountServiceAccountToken'] is False
    (container,) = spec['containers']
    assert container['securityContext']['capabilities']['drop'] == ['ALL']
    assert container['resources']['limits']['nvidia.com/gpu'] == 1
    assert container['livenessProbe']['exec']['command'] == ['op-segmenter', 'health']
    claim = named(docs, 'PersistentVolumeClaim', f'{FULLNAME}-segmenter')
    assert claim['metadata']['annotations']['helm.sh/resource-policy'] == 'keep'
    weights = {v['name']: v for v in spec['volumes']}['weights']
    assert weights['persistentVolumeClaim']['claimName'] == f'{FULLNAME}-segmenter'
    assert (
        _env_of(docs, 'frame-engine')['OP_FRAME_ENGINE_SEGMENTER'] == f'{FULLNAME}-segmenter:8001'
    )
    for caller in ('api-py', 'worker-jobs', 'worker-open-vocab'):
        assert _env_of(docs, caller)['OP_SEGMENTER_URL'] == f'http://{FULLNAME}-segmenter:8000'


def test_only_the_engine_the_api_and_the_curation_workers_reach_the_segmenter() -> None:
    """Its ports have no sign-in. Policies only add, so the release's own policy must not select it."""
    docs = render('segmenter.enabled=true')
    release, own = of_kind(docs, 'NetworkPolicy')
    assert release['spec']['podSelector']['matchExpressions'] == [
        {'key': 'app.kubernetes.io/component', 'operator': 'NotIn', 'values': ['segmenter']}
    ]
    pods = {
        d['spec']['template']['metadata']['labels']['app.kubernetes.io/component']: d['spec'][
            'template'
        ]['metadata']['labels']
        for d in docs
        if d['kind'] in ('Deployment', 'StatefulSet', 'Job')
    }
    assert own['spec']['podSelector']['matchLabels'].items() <= pods['segmenter'].items()
    reached = {name: _admits(own, labels) for name, labels in pods.items()}
    assert {name: ports for name, ports in reached.items() if ports} == {
        'frame-engine': {8001},
        'api-py': {8000},
        'worker-jobs': {8000},
        'worker-open-vocab': {8000},
    }


def test_cropwright_is_told_where_a_direct_upload_goes() -> None:
    """Its content security policy must name the bucket's address, so it reads the same settings."""
    docs = render(
        'storage.url=s3://my-photos',
        'storage.s3.region=eu-west-2',
        'extraEnv.OP_UPLOAD_DIRECT=true',
        'extraEnv.OP_STORAGE_S3_PUBLIC_ENDPOINT=https://files.example.org',
        'extraEnv.YOLO_MODEL=my_detector',
    )
    spec = pod_spec(named(docs, 'Deployment', f'{FULLNAME}-cropwright'))
    env = {e['name']: e['value'] for e in spec['containers'][0]['env']}
    assert env['OP_STORAGE_URL'] == 's3://my-photos'
    assert env['OP_STORAGE_S3_REGION'] == 'eu-west-2'
    assert env['OP_STORAGE_S3_ENDPOINT'] == ''
    assert env['OP_UPLOAD_DIRECT'] == 'true'
    assert env['OP_STORAGE_S3_PUBLIC_ENDPOINT'] == 'https://files.example.org'
    assert 'YOLO_MODEL' not in env  # the web server takes no other setting of the API
