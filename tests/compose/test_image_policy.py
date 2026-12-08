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


# Built images whose final stage keeps the base image's user on purpose, each with the reason. The
# PostgreSQL image's entrypoint (docker-library/postgres, inherited through pgvector/pgvector) starts as
# root only to own the data folder and read the mode-600 password file, then runs the server as the
# postgres user through gosu; a USER line would break the secret files the compose files mount.
_BUILT_ON_A_PRIVILEGE_DROPPING_ENTRYPOINT = {
    'postgres': (
        'pgvector/pgvector:',
        'the postgres entrypoint drops to the postgres user before the server starts',
    ),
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
    text = dockerfile.read_text(encoding='utf-8')
    user = final_user(text, target)
    if key in _BUILT_ON_A_PRIVILEGE_DROPPING_ENTRYPOINT:
        base, _reason = _BUILT_ON_A_PRIVILEGE_DROPPING_ENTRYPOINT[key]
        assert re.search(rf'^ARG BASE={re.escape(base)}', text, re.M), (
            f'{key}: the exception holds only for an image on {base}'
        )
        assert 'ENTRYPOINT' not in text, f'{key}: the base entrypoint must stay the one that drops'
        return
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


# --- the print program (op-print) in the api image ------------------------------------------
_OP_PRINT_STAGE = 'op-print-build'


def _dockerfile_stage(text: str, name: str) -> str:
    """The text of the stage called ``name``, joined across line continuations."""
    joined = text.replace('\\\n', ' ')
    parts = re.split(r'(?im)^(?=FROM\s)', joined)
    found = [
        p
        for p in parts
        if re.match(rf'(?i)FROM\s+\S+\s+AS\s+{re.escape(name)}\s*$', p.splitlines()[0])
    ]
    assert len(found) == 1, f'stage {name} is not in the Dockerfile exactly once'
    return found[0]


def test_op_print_builds_in_its_own_stage_like_op_server() -> None:
    """The pinned Rust image and the locked cargo registry cache of ``docker/op-server/Dockerfile`` (O1)."""
    stage = _dockerfile_stage(
        (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8'), _OP_PRINT_STAGE
    )
    server = _dockerfile_stage(
        (REPO_ROOT / 'docker/op-server/Dockerfile').read_text(encoding='utf-8'), 'build'
    )
    assert stage.splitlines()[0].split()[1] == server.splitlines()[0].split()[1], (
        'the same Rust image'
    )
    # The registry cache, locked (crates are content-addressed), and a target cache whose id carries
    # CARGO_CACHE_SCOPE: an unscoped one shared by checkouts is keyed by file mtime and let an older
    # checkout reuse newer artifacts.
    registry = '--mount=type=cache,target=/usr/local/cargo/registry,sharing=locked'
    assert registry in stage
    assert registry in server
    for text, name in ((stage, 'op-print'), (server, 'op-server')):
        scoped = (
            f'--mount=type=cache,id=cargo-target-${{CARGO_CACHE_SCOPE}}-{name},'
            'target=/repo/engine/target,sharing=locked'
        )
        assert scoped in text
        assert text.count('target=/repo/engine/target') == 1, (
            'an unscoped target cache is forbidden'
        )
    assert 'cargo build --release --locked --manifest-path engine/Cargo.toml -p op_print' in stage


def test_the_api_stage_copies_the_print_program_as_root() -> None:
    """One COPY of the tree built under /out, with no ``--chown``: root owns the binary and the assets,
    so the app user can run them and cannot replace them."""
    text = (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8')
    api = _dockerfile_stage(text, 'api')
    copies = [line for line in api.splitlines() if f'--from={_OP_PRINT_STAGE}' in line]
    assert len(copies) == 1, copies
    assert '--chown' not in copies[0]
    assert copies[0].split()[-2:] == ['/out/', '/']


def test_the_print_program_and_its_assets_are_installed_where_the_client_looks() -> None:
    """The binary is mode 0755, the fonts, profiles and licence files 0644, under the constants of
    ``src/clients/print_engine.py``; every file ``install`` names exists in the tree."""
    from src.clients.print_engine import FONTS_DIR, PRINT_BIN, PROFILES_DIR

    text = (REPO_ROOT / 'Dockerfile').read_text(encoding='utf-8')
    stage = _dockerfile_stage(text, _OP_PRINT_STAGE)
    assert f'install -D -m 0755 engine/target/release/op-print /out{PRINT_BIN}' in stage
    assert (
        f'install -D -m 0644 -t /out{FONTS_DIR} engine/crates/op_print/assets/fonts/*.ttf' in stage
    )
    assert (
        f'install -D -m 0644 -t /out{PROFILES_DIR} engine/crates/op_print/assets/profiles/*.icc'
        in stage
    )
    assets = REPO_ROOT / 'engine/crates/op_print/assets'
    assert len(list((assets / 'fonts').glob('*.ttf'))) == 3
    assert {p.name for p in (assets / 'profiles').glob('*.icc')} == {
        'FOGRA39L_coated.icc',
        'sRGB-v2-magic.icc',
    }
    ignored = (REPO_ROOT / '.dockerignore').read_text(encoding='utf-8')
    assert 'engine/crates/op_print' not in ignored


# -- the video engine image is built locally and never pushed ------------------------------------
# It is built on NVIDIA's DeepStream container, whose licence governs redistribution
# (docs/research/video_engine.md, Licence). The release builds, tags and pushes the images of
# `image_keys.sh`; the engine must be in neither that table nor any publishing script or workflow.

_VIDEO_ENGINE = re.compile(r'video[-_]engine|VIDEO_ENGINE_IMAGE', re.IGNORECASE)
_PUBLISHING = (
    'scripts/lib/image_keys.sh',
    'scripts/docker-build-push.sh',
    'scripts/release/build_and_publish.sh',
    'scripts/release/build_deploy_bundle.sh',
)


def names_the_video_engine(text: str) -> bool:
    return _VIDEO_ENGINE.search(text) is not None


def publishing_files() -> list[Path]:
    workflows = sorted((REPO_ROOT / '.github' / 'workflows').glob('*.yml'))
    return [*(REPO_ROOT / name for name in _PUBLISHING), *workflows]


def test_the_policy_spots_the_video_engine_in_a_push_step() -> None:
    assert names_the_video_engine('docker push davidamacey/openprocessor-video-engine:0.7.0')
    assert names_the_video_engine(
        '    "video_engine|OP_VIDEO_ENGINE_IMAGE|build|docker/video-engine/Dockerfile|x|"'
    )
    assert names_the_video_engine('tags: ${{ env.OP_VIDEO_ENGINE_IMAGE }}')
    assert not names_the_video_engine('docker push davidamacey/openprocessor-frame-engine:0.7.0')


def test_the_video_engine_is_not_in_the_release_image_table() -> None:
    table = image_table()
    assert table
    for key, var, dockerfile, _target in table:
        assert not names_the_video_engine(f'{key} {var} {dockerfile}'), key


def test_no_publishing_script_or_workflow_names_the_video_engine() -> None:
    files = publishing_files()
    assert len(files) > 4
    named = [
        str(path.relative_to(REPO_ROOT))
        for path in files
        if names_the_video_engine(path.read_text(encoding='utf-8'))
    ]
    assert not named, f'the video engine image would be built or pushed by: {named}'


def test_the_video_engine_services_never_pull() -> None:
    video = {n: s for n, s in _services().items() if n.startswith('video-engine-')}
    assert video
    assert all(spec['pull_policy'] == 'never' for spec in video.values())


def test_the_phone_upload_image_is_third_party_pinned_by_digest_and_not_root() -> None:
    """tusd is not built here: its digest pin and its explicit non-root ``user`` are the policy."""
    spec = _services()['phone-upload']
    assert not _is_ours(spec, {var for _, var, _, _ in image_table()})
    assert re.fullmatch(r'tusproject/tusd:v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}', spec['image'])
    assert 'phone-upload' not in _THIRD_PARTY_WITHOUT_USER
    assert str(spec['user']).startswith('${OP_UID:-1000}')
    assert not is_root(str(spec['user']))
