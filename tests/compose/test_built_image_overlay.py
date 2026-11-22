"""Pin the built-image live-harness overlay: no source mounts, no builds."""

from __future__ import annotations

from compose._helpers import REPO_ROOT, render


def test_built_overlay_has_no_source_mounts_or_builds() -> None:
    files = ('docker/test/compose.yml', 'docker/test/compose.built.yml')
    cfg = render({'OP_TEST_IMAGE_TAG': 'x1'}, *files)
    for name, svc in cfg.items():
        if name in {'opensearch', 'postgres', 'valkey'}:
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
