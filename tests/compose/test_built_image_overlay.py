"""Pin the built-image live-harness overlay: no source mounts, no builds."""

from __future__ import annotations

import subprocess

from compose._helpers import REPO_ROOT, render


def test_built_overlay_has_no_source_mounts_or_builds() -> None:
    files = ('docker/test/compose.yml', 'docker/test/compose.built.yml')
    cfg = render({'OP_TEST_IMAGE_TAG': 'x1'}, *files)
    for name, svc in cfg.items():
        if name == 'valkey':
            continue
        assert 'build' not in svc, name
        assert svc['image'].endswith(':x1'), name
        for vol in svc.get('volumes') or []:
            src = vol.get('source', '')
            assert not src.startswith(str(REPO_ROOT / 'src')), (name, src)
            assert not src.startswith(str(REPO_ROOT / 'scripts')), (name, src)
            assert not src.endswith('/VERSION'), (name, src)


def test_live_harness_adds_the_built_overlay_to_every_compose_call() -> None:
    from live.conftest import compose_file_args

    base = ['-f', str(REPO_ROOT / 'docker/test/compose.yml')]
    assert compose_file_args({}) == base
    assert compose_file_args({'OP_TEST_IMAGE_TAG': 'x1'}) == [
        *base,
        '-f',
        str(REPO_ROOT / 'docker/test/compose.built.yml'),
    ]


def test_live_harness_carries_the_overlays_the_stack_was_started_with() -> None:
    """A recreate (the API restart check, a scale change) must keep the S3 settings the stack was
    started with: every compose call takes the overlays the harness names in one variable."""
    from live.conftest import compose_file_args

    base = ['-f', str(REPO_ROOT / 'docker/test/compose.yml')]
    s3 = ['-f', str(REPO_ROOT / 'docker/test/compose.s3.yml')]
    built = ['-f', str(REPO_ROOT / 'docker/test/compose.built.yml')]
    assert compose_file_args({'VERIFY_COMPOSE_OVERLAYS': 'compose.s3.yml'}) == [*base, *s3]
    assert compose_file_args(
        {'OP_TEST_IMAGE_TAG': 'x1', 'VERIFY_COMPOSE_OVERLAYS': 'compose.s3.yml'}
    ) == [*base, *built, *s3]
    assert compose_file_args({'VERIFY_COMPOSE_OVERLAYS': ''}) == base


def test_an_overlay_that_is_not_a_file_of_the_harness_is_refused() -> None:
    import pytest
    from live.conftest import compose_file_args

    for bad in ('nope.yml', '../../docker-compose.yml', '/etc/hosts'):
        with pytest.raises(ValueError, match='VERIFY_COMPOSE_OVERLAYS'):
            compose_file_args({'VERIFY_COMPOSE_OVERLAYS': bad})


def test_every_harness_call_names_the_profiles_of_its_overlays() -> None:
    """The S3 overlays' own services carry the profile ``s3test``, and ``store-bucket-setup`` is a
    dependency of every store reader: a call without that profile is an invalid project, so a
    test's ``ps``/``up``/``exec`` on a stack started with the overlays would fail before it ran.
    Docs: https://docs.docker.com/compose/how-tos/profiles/ (a service is only enabled when one
    of its profiles is active; ``--profile`` names one per flag)."""
    import json
    import subprocess

    from live.conftest import compose_file_args, compose_profile_args

    assert compose_profile_args({}) == []
    both = {'VERIFY_COMPOSE_OVERLAYS': 'compose.s3.yml,compose.store-s3.yml'}
    assert compose_profile_args(both) == ['--profile', 's3test']
    assert compose_profile_args({'VERIFY_COMPOSE_OVERLAYS': 'compose.s3.yml'}) == [
        '--profile',
        's3test',
    ]
    env = {**both, 'OP_TEST_IMAGE_TAG': 'x1'}
    done = subprocess.run(  # nosec B603 B607 - fixed argv, a static render, no container runs
        [
            'docker', 'compose', '-p', 'op-profile-check',
            *compose_file_args(env), *compose_profile_args(env), 'config', '--format', 'json',
        ],
        check=False, capture_output=True, text=True, timeout=60, cwd=REPO_ROOT,
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': '/tmp', 'OP_TEST_IMAGE_TAG': 'x1'},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    services = json.loads(done.stdout)['services']
    assert {'minio', 'store-bucket-setup', 'jobs-worker'} <= services.keys()
    assert 'detection-worker' not in services, 'a base-file profile must stay opt-in'


def test_the_built_overlay_runs_the_media_workers_from_the_api_image() -> None:
    """A prepared video version needs FFmpeg, which the api image carries (``/opt/ffmpeg``), as
    the production compose runs it (``docker-compose.yml`` ``x-media-worker``); the bucket media
    walk (``tests/live/test_live_bucket_media.py``) prepares one on the built images."""
    cfg = render(
        {'OP_TEST_IMAGE_TAG': 'x1'}, 'docker/test/compose.yml', 'docker/test/compose.built.yml'
    )
    for name in ('media-remux-worker', 'media-transcode-worker'):
        assert cfg[name]['image'] == 'op-local/openprocessor:x1', name
    assert cfg['media-analyse-worker']['image'] == 'op-local/openprocessor:x1'


def _release_image_names() -> set[str]:
    """The image names of the release images: the one table `scripts/lib/image_keys.sh` that the release
    script, the installer and the test round all read."""
    script = (
        'source scripts/lib/image_keys.sh; for key in $(image_keys build); do '
        'image_key_field "$key" image; done'
    )
    done = subprocess.run(
        ['bash', '-c', script], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return set(done.stdout.split())


# Images the harness builds or builds locally, which the release script does not publish.
_NOT_RELEASE_IMAGES = {
    'openprocessor-fake-vlm',
    'openprocessor-fake-segmenter',
    'openprocessor-video-engine',
}


def test_the_built_overlay_names_release_images_as_the_image_table_does() -> None:
    cfg = render(
        {'OP_TEST_IMAGE_TAG': 'x1'}, 'docker/test/compose.yml', 'docker/test/compose.built.yml'
    )
    named = {
        svc['image'].split(':')[0].removeprefix('op-local/')
        for svc in cfg.values()
        if svc['image'].startswith('op-local/')
    }
    release = _release_image_names()
    assert named - release - _NOT_RELEASE_IMAGES == set()
    assert 'openprocessor' in named, 'the api image is the one the table calls `openprocessor`'


def test_the_built_overlay_gives_every_built_harness_service_its_built_image() -> None:
    """A service of the harness file that has a `build:` block must get an `image:` in the built
    overlay: without one a built-image stack looks for the harness's own local tag
    (`<prefix>-postgres:latest`), which the round never builds."""
    from compose._helpers import _load_yaml as load_compose_file

    base = load_compose_file(REPO_ROOT / 'docker/test/compose.yml')['services']
    built = load_compose_file(REPO_ROOT / 'docker/test/compose.built.yml')['services']
    missing = sorted(
        n for n, svc in base.items() if 'build' in svc and 'image' not in built.get(n, {})
    )
    assert missing == []


def test_the_built_overlay_runs_postgres_from_the_round_image() -> None:
    cfg = render(
        {'OP_TEST_IMAGE_TAG': 'x1'}, 'docker/test/compose.yml', 'docker/test/compose.built.yml'
    )
    assert cfg['postgres']['image'] == 'op-local/openprocessor-postgres:x1'
    assert 'build' not in cfg['postgres']


def test_the_built_overlay_runs_the_restore_target_from_the_round_postgres_image() -> None:
    """The restore target shares the harness postgres image by anchor but has no `build:`, so the
    every-built-service rule does not reach it; without its own override a built-image stack pulls
    a harness tag the round never builds and the live restore test cannot start."""
    cfg = render(
        {'OP_TEST_IMAGE_TAG': 'x1'}, 'docker/test/compose.yml', 'docker/test/compose.built.yml'
    )
    assert cfg['backup-verify-db']['image'] == cfg['postgres']['image']
