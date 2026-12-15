"""The environment and mounts of the services the combined ``api`` replaces, merged into one container.

The services of the scale layout each have their own environment, and one container has one. This test
renders the base file with every profile on, computes what the replaced services disagree on, and
requires each disagreement to be resolved: either the key is container-wide with one value, or it is
set by the run script of the member that needs it and absent from the container (plan section 3.4).
Docs: https://docs.docker.com/reference/compose-file/services/#environment (an `environment` mapping
and the interpolation defaults), https://skarnet.org/software/s6/servicedir.html (a member's run script
sets its own environment under `with-contenv`).

The keys each run script sets are read from the run scripts themselves (``compose/_members.py``,
docker/app/s6-rc.d), not listed here.
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from typing import Any

import pytest

from compose._helpers import render
from compose._members import longruns, run_environment


pytestmark = pytest.mark.skipif(shutil.which('docker') is None, reason='docker CLI not installed')

BASE = 'docker-compose.yml'
HOME = 'deploy/compose/docker-compose.home.yml'

# Every service of the scale layout whose process is a member of the combined `api`. `backup-worker`
# is not one: it keeps its own container and its own secrets (decision D7).
REPLACED = (
    'api',
    'api-py',
    'jobs-beat',
    'curation-detection-worker',
    'curation-vlm-worker',
    'jobs-worker',
    'interactive-worker',
    'periodic-worker',
    'open-vocab-worker',
    'library-worker',
    'library-scan-worker',
    'media-remux-worker',
    'media-transcode-worker',
    'media-analyse-worker',
    'cluster-worker',
    'curation-auto-label-worker',
    'curation-assist-loop-worker',
)

# The keys the front's run script sets again for itself, from what the container holds: the sources
# parent, its own listeners and the Python API on loopback (plan section 3.4).
FRONT_OVERRIDE_KEYS = {
    'OP_SOURCE_ROOT',
    'OP_API_LISTEN',
    'OP_API_INTERNAL_LISTEN',
    'OP_PY_API_URL',
}
# Keys only the combined container sets: the s6-overlay settings, the tier signal, and the uvicorn
# process count the api-py run script turns into WEB_CONCURRENCY (compose interpolates it, a script
# cannot).
ADDED = {
    'S6_READ_ONLY_ROOT',
    'S6_BEHAVIOUR_IF_STAGE2_FAILS',
    'S6_KILL_GRACETIME',
    'S6_LOGGING',
    'OP_HOME_CURATION',
    'API_WORKERS',
}
# Keys one replaced service set and that are container-wide, each safe because only the code of the
# member that had it reads the name; an unset name is never read by another member.
SINGLE_SETTER_SAFE = {
    'the front reads them and no Python code does': {
        'OP_EXIFTOOL_TRACKS_POOL_SIZE',
        'OP_LANDING_ROOT',
        'OP_PHONE_UPLOAD_ROOT',
        'OP_STORAGE_CACHE_ROOT',
    },
    'Python code of the member that had it, read through the settings helpers': {
        'CUDA_CACHE_MAXSIZE',
        'CUDA_CACHE_PATH',
        'HF_HOME',
        'HF_HUB_CACHE',
        'HF_HUB_OFFLINE',
        'MLFLOW_TRACKING_URI',
        'NVIDIA_DRIVER_CAPABILITIES',
        'OP_API',
        'OP_API_LOOPBACK_URL',
        'OP_API_PREFIX',
        'OP_CROPWRIGHT_PORT',
        'OP_DB_VECTOR_PASSWORD_FILE',
        'OP_EVENT_API_URL',
        'OP_GATEWAY_SUBPATHS',
        'OP_GPU_ARBITER_CONTAINERS',
        'OP_MEDIA_CACHE_MAX_GB',
        'OP_MEDIA_TRANSCODE',
        'OP_MODEL_REPO',
        'OP_SEGMENTER_URL',
        'OP_SEGMENTER_URLS',
        'OP_SMTP_PASSWORD_FILE',
        'OP_STORAGE_S3_PUBLIC_ENDPOINT',
        'OP_TIERS',
        'OP_TRAIN_GPU_ORDER',
        'OP_TRANSCRIBE_PASSWORD',
        'OP_VLM_API_KEY',
        'OP_VLM_MODEL',
        'OP_VLM_URL',
    },
}
# The one target two replaced services mount from two sources: the two stream workers' API keys
# (src/services/accounts/service_keys.py, SERVICE_KEY_FILE). The combined container mounts them on
# two targets and each run script names its own (OP_SERVICE_KEY_FILE).
CONFLICTING_MOUNT_TARGETS = {'/run/secrets/op_service_key'}


def _script_scopes(scale_services: dict[str, Any]) -> tuple[set[str], set[str]]:
    """``(member-scoped, front-overridden)``: the keys a replaced service sets that some run script sets
    for itself. Member-scoped ones are set by a Python or Celery member's script and are not in the
    container's environment (a value that differs between members, or one that would change the other
    members if it were container-wide: the thread counts of the embedding libraries, uvicorn's process
    count and malloc settings, which add about 128 MiB per process to a Celery child). Front-overridden
    ones are in the container with the Python value and set again by the front's script."""
    known = set(_envs(scale_services))
    front = set(run_environment('front')) & known
    scoped = {
        key for member in longruns() if member != 'front' for key in run_environment(member)
    } & known
    return scoped, front


def _envs(services: dict[str, Any]) -> dict[str, dict[str, str]]:
    """``{key: {service: value}}`` over the replaced services."""
    keys: dict[str, dict[str, str]] = defaultdict(dict)
    for name in REPLACED:
        for key, value in (services[name].get('environment') or {}).items():
            keys[key][name] = value
    return keys


@pytest.fixture(scope='module')
def scale_services() -> dict[str, Any]:
    return render({}, BASE, profiles=None)


@pytest.fixture(scope='module')
def combined_env() -> dict[str, str]:
    return render({}, BASE, HOME, profiles=())['api']['environment']


def test_the_front_run_script_overrides_exactly_what_the_plan_names(
    scale_services: dict[str, Any],
) -> None:
    assert _script_scopes(scale_services)[1] == FRONT_OVERRIDE_KEYS


def test_every_key_the_replaced_services_disagree_on_is_resolved(
    scale_services: dict[str, Any],
) -> None:
    scoped, front = _script_scopes(scale_services)
    disagree = {k for k, by in _envs(scale_services).items() if len(set(by.values())) > 1}
    assert disagree <= scoped | front, sorted(disagree - scoped - front)


def test_every_key_only_some_services_set_is_member_scoped_or_safe_container_wide(
    scale_services: dict[str, Any],
) -> None:
    safe = {key for keys in SINGLE_SETTER_SAFE.values() for key in keys}
    partial = {
        k for k, by in _envs(scale_services).items() if len(by) == 1 and len(set(by.values())) == 1
    }
    scoped, front = _script_scopes(scale_services)
    unlisted = partial - scoped - front - safe
    assert not unlisted, f'name a run script or a reason for: {sorted(unlisted)}'
    stale = safe - set(_envs(scale_services))
    assert not stale, f'listed, but no replaced service sets: {sorted(stale)}'


def test_the_container_environment_is_the_agreed_union_and_nothing_else(
    scale_services: dict[str, Any], combined_env: dict[str, str]
) -> None:
    keys = _envs(scale_services)
    scoped, front = _script_scopes(scale_services)
    expected_keys = (set(keys) - scoped) | ADDED
    assert set(combined_env) == expected_keys, (
        sorted(set(combined_env) - expected_keys),
        sorted(expected_keys - set(combined_env)),
    )
    for key, by in keys.items():
        if key in scoped:
            assert key not in combined_env, f'{key} belongs to a run script, not to the container'
        elif key in front:
            # the container holds the Python value where Python sets one, else the front's own
            assert combined_env[key] == by.get('api-py', by['api']), key
        else:
            assert {combined_env[key]} == set(by.values()), key


def test_the_container_holds_no_variable_of_the_backup_runner(
    scale_services: dict[str, Any], combined_env: dict[str, str]
) -> None:
    backup_only = set(scale_services['backup-worker']['environment']) - set(_envs(scale_services))
    assert backup_only, 'the backup runner sets keys of its own'
    assert not backup_only & set(combined_env), sorted(backup_only & set(combined_env))


def test_the_only_target_with_two_sources_is_the_service_key_file(
    scale_services: dict[str, Any],
) -> None:
    sources: dict[str, set[str]] = defaultdict(set)
    for name in REPLACED:
        for mount in scale_services[name].get('volumes') or []:
            sources[mount['target']].add(
                f'{mount.get("source")}#{mount.get("volume", {}).get("subpath", "")}'
            )
    assert {t for t, s in sources.items() if len(s) > 1} == CONFLICTING_MOUNT_TARGETS


def test_the_combined_container_has_none_of_the_conflicting_targets() -> None:
    mounts = render({}, BASE, HOME, profiles=())['api']['volumes']
    assert not {m['target'] for m in mounts} & CONFLICTING_MOUNT_TARGETS
