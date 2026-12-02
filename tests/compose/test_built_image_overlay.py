"""Pin the built-image live-harness overlay: no source mounts, no builds."""

from __future__ import annotations

from compose._helpers import REPO_ROOT, render


def test_built_overlay_has_no_source_mounts_or_builds() -> None:
    files = ('docker/test/compose.yml', 'docker/test/compose.built.yml')
    cfg = render({'OP_TEST_IMAGE_TAG': 'x1'}, *files)
    for name, svc in cfg.items():
        if name in {'postgres', 'valkey', 'backup-verify-db'}:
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


def test_the_built_overlay_runs_the_media_workers_from_the_media_image() -> None:
    """A prepared video version needs FFmpeg, which only the media image has (``/opt/ffmpeg``), as
    the production compose runs it (``docker-compose.yml`` ``x-media-worker``); the bucket media
    walk (``tests/live/test_live_bucket_media.py``) prepares one on the built images."""
    cfg = render(
        {'OP_TEST_IMAGE_TAG': 'x1'}, 'docker/test/compose.yml', 'docker/test/compose.built.yml'
    )
    for name in ('media-remux-worker', 'media-transcode-worker'):
        assert cfg[name]['image'] == 'op-local/openprocessor-media:x1', name
    assert cfg['media-analyse-worker']['image'] == 'op-local/openprocessor-api:x1'
