"""An install from a local release bundle builds nothing and mounts no source (chapter 6, D1).

The bundle comes from scripts/release/build_deploy_bundle.sh (the harness builds it) and the
images from local-only tags, so the installer has nothing to build and nothing to fetch.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from compose._helpers import _load_yaml
from compose.test_images_build_and_overlays import _FORBIDDEN_BASE_MOUNT_PREFIXES
from installer_harness import PROJECT, RELEASE


if TYPE_CHECKING:
    from installer_harness import Shimmed


LOCAL_IMAGES = (
    'openprocessor',
    'openprocessor-server',
    'openprocessor-export',
    'openprocessor-triton',
    'openprocessor-frame-engine',
    'openprocessor-media',
)

# `docker build ...`, `docker buildx build`, `docker compose build`, `docker compose up --build`
_BUILD_CALL = re.compile(r'(?:^|\s)(?:build|buildx|--build)(?:\s|$)')


def build_calls(docker_lines: list[str]) -> list[str]:
    return [ln for ln in docker_lines if _BUILD_CALL.search(ln)]


def compose_offenders(compose: dict[str, Any]) -> list[str]:
    """Services with a `build:` block or a bind mount of source code."""
    bad: list[str] = []
    for name, spec in (compose.get('services') or {}).items():
        if 'build' in spec:
            bad.append(f'{name}: build')
        for vol in spec.get('volumes') or []:
            source = vol.get('source', '') if isinstance(vol, dict) else str(vol).split(':', 1)[0]
            if str(source).startswith(_FORBIDDEN_BASE_MOUNT_PREFIXES):
                bad.append(f'{name}: {vol!r}')
    return bad


def seed_local_images(shimmed: Shimmed) -> None:
    images = shimmed.state / 'images'
    images.mkdir()
    for name in LOCAL_IMAGES:
        (images / f'opinst_{name}_localtest').write_text(f'opinst/{name}@sha256:{"0" * 64}\n')


def bundle_install(shimmed: Shimmed, *mode: str):
    """The installer with --release-dir and a local-only --image-tag; `mode` is e.g. --dry-run."""
    seed_local_images(shimmed)
    if not mode:
        shimmed.flag('allow_mutations')
    return shimmed.run(
        [
            *mode,
            '--unattended',
            '--dir',
            'inst',
            '--project',
            PROJECT,
            '--version',
            RELEASE,
            '--tiers',
            'core',
            '--release-dir',
            str(shimmed.release / 'assets' / RELEASE),
            '--image-tag',
            'localtest',
        ],
        OP_HEALTH_TIMEOUT='1',
        OP_IMAGE_REPO='opinst',
        OP_ARTIFACT_BASE_URL='https://unreachable.invalid/x',
    )


def test_the_build_detector_sees_every_form_of_a_build() -> None:
    lines = [
        'docker build -t x .',
        'docker buildx build .',
        'docker compose -p p build',
        'docker compose up -d --build',
    ]
    assert build_calls(lines) == lines
    assert build_calls(['docker compose up -d api', 'docker pull a/b:1']) == []


def test_the_compose_check_sees_a_build_block_and_a_source_mount() -> None:
    compose = {
        'services': {
            'a': {'build': {'context': '.'}},
            'b': {'volumes': ['./src:/app/src:ro']},
            'c': {'volumes': [{'type': 'bind', 'source': './scripts', 'target': '/s'}]},
            'd': {'volumes': ['./models:/models', 'named:/data']},
        }
    }
    assert [o.split(':')[0] for o in compose_offenders(compose)] == ['a', 'b', 'c']


def test_a_bundle_install_runs_no_build_and_ships_a_pull_only_compose_file(
    shimmed: Shimmed,
) -> None:
    result = bundle_install(shimmed)
    assert result.returncode == 0, result.stderr[-2000:]
    assert build_calls(shimmed.log_lines('docker')) == []
    assert not [ln for ln in shimmed.mutating_docker_calls() if ln.startswith('docker pull')]

    inst = shimmed.root / 'inst'
    assert compose_offenders(_load_yaml(inst / 'docker-compose.yml')) == []
    assert not (inst / 'docker-compose.dev.yml').exists()
    compose_file = [
        ln for ln in (inst / '.env').read_text().splitlines() if ln.startswith('COMPOSE_FILE=')
    ]
    assert not [ln for ln in compose_file if 'docker-compose.dev.yml' in ln]


def test_a_bundle_dry_run_plans_no_build_and_writes_no_folder(shimmed: Shimmed) -> None:
    result = bundle_install(shimmed, '--dry-run')
    assert result.returncode == 0, result.stderr[-2000:]
    assert build_calls(shimmed.log_lines('docker')) == []
    assert not re.search(r'docker (compose )?build', result.stdout + result.stderr)
    assert shimmed.mutating_docker_calls() == []
    assert not (shimmed.root / 'inst' / 'docker-compose.yml').exists()
