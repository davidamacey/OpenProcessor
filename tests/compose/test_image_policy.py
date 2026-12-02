"""Image policy D2: every image the release builds runs as a non-root user.

The last `USER` of the final stage decides (a Dockerfile may switch to root to install and
back to a user at the end, as frontend/Dockerfile does). Docs: Docker build best practices,
"USER": https://docs.docker.com/build/building/best-practices/#user
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest

from compose._helpers import REPO_ROOT, _services


if TYPE_CHECKING:
    from pathlib import Path


IMAGE_KEYS = REPO_ROOT / 'scripts' / 'lib' / 'image_keys.sh'
_ROOT_USERS = {'root', '0'}
_TABLE_ROW = re.compile(r'^\s*"([a-z_0-9]+)\|(\w+)\|build\|([^|]+)\|([^|]+)\|([^"]*)"\s*$')
_FROM = re.compile(r'^FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?\s*$', re.IGNORECASE)
_USER = re.compile(r'^USER\s+(\S+)', re.IGNORECASE)

# Third-party services that carry no non-root `user:` in docker-compose.yml. The test cannot
# read an upstream image's user, so each entry says what is known; a service that gets a
# non-root `user:` must leave this list.
_THIRD_PARTY_WITHOUT_USER = {
    'postgres': 'official image: the entrypoint starts as root to fix the data folder, then runs the server as postgres',
    'curation-mlflow': 'upstream MLflow image default; training profile only; not audited here',
    'vlm': 'vLLM runs as root and mounts /root/.cache/huggingface (lane P4 moves that cache folder)',
    'triton-sdk': 'NVIDIA SDK client image for the benchmark profile; dev tooling, never part of a deployment',
    'node-exporter': 'upstream image default (nobody); monitoring profile; not audited here',
    'dcgm-exporter': 'needs the GPU devices; upstream image default; monitoring profile',
    'valkey-exporter': 'upstream image default; monitoring profile; not audited here',
    'prometheus': 'upstream image default (nobody); monitoring profile; not audited here',
    'grafana': 'upstream image default (uid 472); monitoring profile; not audited here',
    'loki': 'upstream image default (uid 10001); monitoring profile; not audited here',
    'alloy': 'upstream image default; monitoring profile; reads host logs; not audited here',
    's3-local-init': 'one-shot, s3local profile: hands the root-owned data volume of the Silo image '
    'to OP_UID:OP_GID with the CHOWN capability only, then exits; the server itself runs as that user',
}


@dataclass
class Stage:
    name: str
    base: str
    users: list[str] = field(default_factory=list)


def parse_stages(dockerfile_text: str) -> list[Stage]:
    stages: list[Stage] = []
    for raw in dockerfile_text.splitlines():
        line = raw.strip()
        if m := _FROM.match(line):
            stages.append(Stage(name=(m.group(2) or '').lower(), base=m.group(1).lower()))
        elif (m := _USER.match(line)) and stages:
            stages[-1].users.append(m.group(1))
    return stages


def final_user(dockerfile_text: str, target: str = '') -> str | None:
    """The user the image runs as: the last `USER` of the final stage, inherited from a parent
    stage when the final stage sets none. None when no stage in the chain sets one."""
    stages = parse_stages(dockerfile_text)
    if target:
        stage = next((s for s in stages if s.name == target.lower()), None)
    else:
        stage = stages[-1] if stages else None
    while stage is not None:
        if stage.users:
            return stage.users[-1]
        stage = next((s for s in stages if s.name and s.name == stage.base), None)
    return None


def is_root(user: str | None) -> bool:
    return user is None or user.split(':', 1)[0].lower() in _ROOT_USERS


def image_table() -> list[tuple[str, str, Path, str]]:
    """(key, image env var, Dockerfile, target stage) of every image the release builds."""
    matches = (_TABLE_ROW.match(line) for line in IMAGE_KEYS.read_text().splitlines())
    return [(m.group(1), m.group(2), REPO_ROOT / m.group(3), m.group(5)) for m in matches if m]


def test_the_image_table_is_read() -> None:
    keys = {key for key, *_ in image_table()}
    assert {'api', 'server', 'triton', 'frame_engine', 'cropwright'} <= keys


@pytest.mark.parametrize(
    ('key', 'dockerfile', 'target'),
    [(k, d, t) for k, _, d, t in image_table()],
    ids=[k for k, *_ in image_table()],
)
def test_every_image_runs_as_a_non_root_user(key: str, dockerfile: Path, target: str) -> None:
    user = final_user(dockerfile.read_text(encoding='utf-8'), target)
    assert not is_root(user), (
        f'{key}: the last USER of the final stage of {dockerfile.relative_to(REPO_ROOT)}'
        f'{f" (target {target})" if target else ""} is {user!r}; the image would run as root'
    )


def test_the_policy_reads_the_last_user_of_the_final_stage() -> None:
    last_wins = 'FROM a AS b\nUSER root\nRUN x\nUSER 101\n'
    assert final_user(last_wins) == '101'
    assert is_root(final_user('FROM a\nUSER app\nUSER root\n'))
    assert is_root(final_user('FROM a\nRUN x\n'))
    assert is_root(final_user('FROM a\nUSER 0:0\n'))
    assert is_root(final_user('FROM a\nUSER root:root\n'))


def test_the_policy_follows_the_target_and_the_parent_stage() -> None:
    text = 'FROM a AS base\nUSER app\nFROM base AS api\nFROM base AS tool\nUSER root\n'
    assert final_user(text, 'api') == 'app'
    assert is_root(final_user(text, 'tool'))
    assert is_root(final_user(text))
    assert final_user('FROM --platform=$BUILDPLATFORM a AS x\nUSER u\n') == 'u'


def _is_ours(service: dict[str, Any], image_vars: set[str]) -> bool:
    return any(f'${{{var}' in str(service.get('image', '')) for var in image_vars)


def test_no_service_overrides_a_built_image_to_run_as_root() -> None:
    image_vars = {var for _, var, _, _ in image_table()}
    bad = [
        f'{name}: user {spec["user"]!r}'
        for name, spec in _services().items()
        if _is_ours(spec, image_vars) and 'user' in spec and is_root(str(spec['user']))
    ]
    assert not bad, f'docker-compose.yml runs built images as root: {bad}'


def test_third_party_services_run_as_non_root_or_are_listed_with_a_reason() -> None:
    image_vars = {var for _, var, _, _ in image_table()}
    services = _services()
    unlisted = [
        name
        for name, spec in services.items()
        if not _is_ours(spec, image_vars)
        and (is_root(str(spec['user'])) if 'user' in spec else True)
        and name not in _THIRD_PARTY_WITHOUT_USER
    ]
    assert not unlisted, (
        f'third-party services with no non-root user and no listed reason: {unlisted}'
    )
    stale = [
        name
        for name in _THIRD_PARTY_WITHOUT_USER
        if name not in services
        or ('user' in services[name] and not is_root(str(services[name]['user'])))
        or _is_ours(services[name], image_vars)
    ]
    assert not stale, f'the third-party list names services that no longer need an entry: {stale}'


def test_the_phone_upload_image_is_third_party_pinned_by_digest_and_not_root() -> None:
    """tusd is not built here: its digest pin and its explicit non-root ``user`` are the policy."""
    spec = _services()['phone-upload']
    assert not _is_ours(spec, {var for _, var, _, _ in image_table()})
    assert re.fullmatch(r'tusproject/tusd:v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}', spec['image'])
    assert 'phone-upload' not in _THIRD_PARTY_WITHOUT_USER
    assert str(spec['user']).startswith('${OP_UID:-1000}')
    assert not is_root(str(spec['user']))
