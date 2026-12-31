"""The images a round starts from are on this host before its first build: missing ones are fetched, a passing failure is
tried again, and a registry that refuses stops the round (31 Dec 2026: the pull limit of Docker Hub was used up)."""

from __future__ import annotations

import re
import subprocess

import pytest

from tests.scripts.test_round_real import REPO, Round, make_executable, rnd


__all__ = ['rnd']  # the fixture, used by name
pytestmark = pytest.mark.timeout(600)

HERE = 'debian:trixie-slim@sha256:' + 'a' * 64
AWAY = 'node:26-alpine@sha256:' + 'b' * 64
DOCKER = """#!/bin/bash
echo "docker $*" >> "$FAKE_LOG"
case "$1 $2" in
    "compose version") echo "Docker Compose version v5.0.0" ;;
    "image inspect") [[ $3 != node:* ]] ;;
    "pull -q")
        (( $(grep -c "^docker pull" "$FAKE_LOG") < ${FAKE_PULL_WORKS_AT:-1} )) || exit 0
        echo "Error response from daemon: $FAKE_PULL_SAYS" >&2; exit 1 ;;
esac
"""


@pytest.fixture
def images(rnd: Round) -> Round:
    make_executable(rnd.bin / 'docker', DOCKER)
    (rnd.out / '.built' / 'images').unlink()
    (rnd.root / 'Dockerfile').write_text(f'FROM {HERE} AS a\nFROM {AWAY} AS b\nFROM a\n')
    git = ['git', '-C', str(rnd.root), '-c', 'user.name=t', '-c', 'user.email=t@t']
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run([*git, '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', 'image'], check=True)
    return rnd


def _pulls(rnd: Round) -> list[str]:
    return [line for line in rnd.calls().splitlines() if line.startswith('docker pull')]


def test_the_missing_image_is_fetched_and_a_broken_transfer_is_tried_again(images: Round) -> None:
    done = images.run(
        '--only', 'py-image', '--phase', '0',
        ROUND_PULL_WAIT='0', FAKE_PULL_WORKS_AT='3', FAKE_PULL_SAYS='unexpected EOF',
    )  # fmt: skip
    assert 'preflight: ok' in done.stdout, done.stdout + done.stderr
    assert _pulls(images) == [f'docker pull -q {AWAY}'] * 3


@pytest.mark.parametrize(
    ('says', 'tries'),
    [('toomanyrequests: You have reached your pull rate limit', 1), ('unexpected EOF', 3)],
)
def test_a_refusal_stops_the_round_before_it_builds(images: Round, says: str, tries: int) -> None:
    done = images.run(
        '--only', 'py-image', ROUND_PULL_WAIT='0', FAKE_PULL_WORKS_AT='99', FAKE_PULL_SAYS=says
    )
    assert done.returncode == 3, done.stdout + done.stderr
    assert 'node:26-alpine is not on this host' in done.stderr
    assert says in done.stderr
    assert len(_pulls(images)) == tries
    assert not re.search(r'^docker build', images.calls(), re.MULTILINE)


def test_the_preflight_alone_names_the_image_and_fetches_nothing(images: Round) -> None:
    done = images.run('--preflight', '--only', 'py-image')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'fetches 1 image(s) first: node:26-alpine' in done.stdout
    assert _pulls(images) == []


NOT_BUILT_BY_A_ROUND = {
    'docker/bench/yolocu/Dockerfile': 'a benchmark',
    'docker/kernel-builder/Dockerfile': 'built when the kernels change',
    'docker/test/Dockerfile.export-test': 'starts from the export image of the round',
    'docker/video-engine/Dockerfile': 'asked for by its own tier, transcript-real',
    'docs-site/Dockerfile': 'the docs site',
    'tests/install/outside_app/Dockerfile': 'a sample app; its base image is the one Dockerfile pins',
}


def test_every_dockerfile_is_listed_or_named_as_not_built() -> None:
    text = (REPO / 'scripts' / 'test' / 'lib' / 'round_images.sh').read_text()
    listed = re.search(r'ROUND_DOCKERFILES=\(([^)]*)\)', text)
    assert listed
    tracked = subprocess.run(
        ['git', '-C', str(REPO), 'ls-files', '*Dockerfile*'],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    assert sorted([*listed.group(1).split(), *NOT_BUILT_BY_A_ROUND]) == sorted(tracked)
