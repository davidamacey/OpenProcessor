"""The video tier: a bundle install builds the engine image on the machine, turns video analysis on,
and places the engine; the source roots it reads come from the one list of scripts/lib/source_roots.sh.

The image is built from NVIDIA's DeepStream container, whose licence governs redistribution, so the
bundle ships the sources and the installer builds locally after the person accepts the licence.
Docs: https://docs.docker.com/reference/cli/docker/buildx/build/#build-context (named build contexts).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, env_file
from installer_harness import GPU_HOST, PROJECT, RELEASE
from test_lifecycle import install
from test_tty_prompts import run_with_tty


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LICENCE = '--accept-deepstream-licence'


def _builds(shimmed: Shimmed) -> list[str]:
    return shimmed.log_lines('docker build')


# ---- the bundle ships what builds the engine -----------------------------------------------------


@pytest.mark.parametrize(
    'path',
    [
        'docker/video-engine/Dockerfile',
        'docker/video-engine/entrypoint.sh',
        'engine/video_engine/CMakeLists.txt',
        'scripts/lib/source_roots.sh',
    ],
)
def test_the_release_bundle_carries_the_engine_sources(fake_release: Path, path: str) -> None:
    assert (fake_release / 'raw' / RELEASE / path).is_file()


# ---- a bundle install with the tier --------------------------------------------------------------


def test_a_bundle_install_builds_the_engine_and_turns_analysis_on(shimmed: Shimmed) -> None:
    done = install(shimmed, '--skip-models', LICENCE, tiers='core,video')
    assert done.returncode == 0, done.stderr[-2000:]
    builds = _builds(shimmed)
    assert len(builds) == 1, builds
    assert '-f docker/video-engine/Dockerfile' in builds[0]
    assert '--build-context engine_src=engine/video_engine' in builds[0]
    assert '--target runtime' in builds[0]
    assert '-t openprocessor-video-engine:local' in builds[0]
    # a local image is neither pulled nor held to images.lock
    assert not [ln for ln in shimmed.log_lines('docker pull') if 'video-engine' in ln]
    env = env_file(shimmed)
    assert env['OP_VIDEO_ANALYSE'] == 'on'
    assert env['OP_VIDEO_ENGINE_URLS'] == 'video-engine-0:50051'
    assert 'video' in env['COMPOSE_PROFILES'].split(',')
    assert env['OP_TIERS'] == 'core,video'
    assert env['VIDEO_ENGINE_0_GPU_ID'] == '0'


def test_the_engine_gets_the_extra_source_roots_of_the_install(shimmed: Shimmed) -> None:
    done = install(
        shimmed,
        '--skip-models',
        LICENCE,
        '--extra-source-root',
        'archive=/srv/archive/photos',
        tiers='core,video',
    )
    assert done.returncode == 0, done.stderr[-2000:]
    overlay = (shimmed.root / 'inst' / 'docker-compose.source-roots.yml').read_text()
    block = overlay.split('  video-engine-0:\n')[1].split('\n  api:')[0]
    assert 'VE_MEDIA_ROOTS=/data/store:/var/lib/openprocessor:/data/source:/data/archive' in block
    assert 'source: "/srv/archive/photos"\n        target: "/data/archive"' in block


def test_the_engine_waits_for_its_models_and_a_rerun_starts_it(shimmed: Shimmed) -> None:
    first = install(shimmed, '--skip-models', LICENCE, tiers='core,video')
    assert first.returncode == 0, first.stderr[-2000:]
    assert 'detector models are missing' in first.stdout + first.stderr
    ups = (shimmed.state / 'up_env.log').read_text()
    assert '--scale video-engine-0=0' in ups
    manifest = shimmed.root / 'inst' / 'cache' / 'pytorch_models' / 'video' / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"schema": "op-video-models-1"}')
    (shimmed.state / 'up_env.log').unlink()
    again = install(shimmed, '--skip-models', tiers='core,video')
    assert again.returncode == 0, again.stderr[-2000:]
    assert '--scale video-engine-0=0' not in (shimmed.state / 'up_env.log').read_text()


def test_the_model_install_exports_the_video_detectors(shimmed: Shimmed) -> None:
    done = install(shimmed, LICENCE, tiers='core,video')
    assert done.returncode == 0, done.stderr[-2000:]
    runs = [ln for ln in shimmed.log_lines('docker compose') if 'video_models.py' in ln]
    assert len(runs) == 1, runs
    assert '--models yolo26_small,scrfd_10g --precision fp16' in runs[0]


def test_a_tier_less_install_builds_nothing_and_writes_no_overlay(shimmed: Shimmed) -> None:
    done = install(shimmed, '--skip-models', tiers='core')
    assert done.returncode == 0, done.stderr[-2000:]
    assert not _builds(shimmed)
    assert 'OP_VIDEO_ENGINE_URLS' not in env_file(shimmed)


# ---- the licence ----------------------------------------------------------------------------------


def test_an_unattended_run_without_the_flag_leaves_video_off_and_says_so(
    shimmed: Shimmed,
) -> None:
    done = configure(shimmed, tiers='core,video')
    assert done.returncode == 0, done.stderr[-2000:]
    assert 'video tier left off' in done.stderr
    assert '--accept-deepstream-licence' in done.stderr
    assert env_file(shimmed)['OP_TIERS'] == 'core'
    assert 'video' not in env_file(shimmed)['COMPOSE_PROFILES'].split(',')
    assert not _builds(shimmed)


def test_refusing_the_prompt_leaves_video_off_and_installs_the_rest(shimmed: Shimmed) -> None:
    shimmed.flag('allow_mutations')
    args = [
        '--no-start',
        '--dir',
        'inst',
        '--project',
        PROJECT,
        '--version',
        RELEASE,
        '--tiers',
        'core,video',
    ]
    prompt = b"Type 'accept' to build the video engine here"
    rc, tty_out, err = run_with_tty(shimmed, ['--yes', *args], 'no', prompt)
    assert prompt in tty_out
    assert rc == 0, err[-2000:]
    assert 'the DeepStream license was not accepted' in err
    assert env_file(shimmed)['OP_TIERS'] == 'core'
    assert not _builds(shimmed)
    assert not (shimmed.root / 'inst' / '.install' / 'deepstream_licence_accepted').exists()


def test_typing_accept_builds_and_a_rerun_does_not_ask_again(shimmed: Shimmed) -> None:
    shimmed.flag('allow_mutations')
    args = ['--no-start', '--dir', 'inst', '--project', PROJECT, '--version', RELEASE]
    prompt = b"Type 'accept' to build the video engine here"
    rc, _, err = run_with_tty(shimmed, [*args, '--tiers', 'core,video'], 'accept', prompt)
    assert rc == 0, err[-2000:]
    assert env_file(shimmed)['OP_TIERS'] == 'core,video'
    assert len(_builds(shimmed)) == 1
    assert (shimmed.root / 'inst' / '.install' / 'deepstream_licence_accepted').is_file()
    again = shimmed.run(['--unattended', *args, '--tiers', 'core,video'], OP_HEALTH_TIMEOUT='1')
    assert again.returncode == 0, again.stderr[-2000:]
    assert env_file(shimmed)['OP_TIERS'] == 'core,video'


def test_the_gpu_plan_places_the_engine_where_it_is_told(shimmed: Shimmed) -> None:
    shimmed.gpus(GPU_HOST)
    done = configure(shimmed, LICENCE, '--gpu-plan', 'video=2', tiers='core,video')
    assert done.returncode == 0, done.stderr[-2000:]
    assert env_file(shimmed)['VIDEO_ENGINE_0_GPU_ID'] == '2'
