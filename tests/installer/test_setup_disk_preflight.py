"""The installer's disk check: images against Docker's data root, models, data and caches against the
install's filesystem, and an upgrade that is refused leaves the install as it was.

The df shim answers one filesystem for every path; ``docker_root_free_kib`` makes Docker's data root
(the shim's state dir, which `docker info` names) a second one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from _setup_dry_run_helpers import configure, dry


if TYPE_CHECKING:
    from installer_harness import Shimmed

GIB_KIB = 1024 * 1024


def _free(shimmed: Shimmed, *, install_gb: int, docker_root_gb: int | None = None) -> None:
    shimmed.flag('free_kib', str(install_gb * GIB_KIB))
    if docker_root_gb is not None:
        shimmed.flag('docker_root_free_kib', str(docker_root_gb * GIB_KIB))


def test_images_are_checked_against_dockers_root_and_not_the_install_filesystem(
    shimmed: Shimmed,
) -> None:
    # 30 GB is enough for the models, data and caches (20 GB) but not for 47 GB of images
    _free(shimmed, install_gb=30, docker_root_gb=10)
    result = dry(shimmed)
    assert result.returncode != 0
    assert "need ~47 GB free for the images in Docker's data root" in result.stderr
    assert 'have 10 GB' in result.stderr
    assert 'filesystem for models, data and caches' not in result.stderr


def test_two_filesystems_each_hold_only_their_own_share(shimmed: Shimmed) -> None:
    # on one filesystem the same 30 GB would be refused (67 GB needed): see the single-disk tests
    _free(shimmed, install_gb=30, docker_root_gb=60)
    result = dry(shimmed)
    assert result.returncode == 0, result.stderr


def test_models_data_and_caches_are_checked_on_the_install_filesystem(shimmed: Shimmed) -> None:
    _free(shimmed, install_gb=10, docker_root_gb=100)
    result = dry(shimmed)
    assert result.returncode != 0
    assert 'need ~20 GB free on' in result.stderr
    assert 'for models, data and caches, have 10 GB' in result.stderr
    assert "Docker's data root" not in result.stderr


def test_both_refusals_are_named_in_one_message(shimmed: Shimmed) -> None:
    _free(shimmed, install_gb=10, docker_root_gb=10)
    result = dry(shimmed)
    assert result.returncode != 0
    assert "the images in Docker's data root" in result.stderr
    assert 'for models, data and caches' in result.stderr


def test_force_goes_on_with_a_warning(shimmed: Shimmed) -> None:
    _free(shimmed, install_gb=10, docker_root_gb=10)
    result = dry(shimmed, '--force')
    assert result.returncode == 0, result.stderr
    assert 'continuing: --force' in result.stderr


def test_a_refused_upgrade_changes_nothing(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    assert (
        configure(shimmed).returncode == 0
    )  # the first re-run backs up: there is a backup to count
    inst = shimmed.root / 'inst'
    state = inst / '.install' / 'state.json'

    def snapshot() -> tuple[object, ...]:
        return (
            (inst / '.env').read_text(),
            state.read_text(),
            sorted(p.name for p in (inst / 'backups').iterdir()),
            shimmed.mutating_docker_calls(),
        )

    before = snapshot()
    shimmed.flag('low_disk')
    result = configure(shimmed)
    assert result.returncode != 0
    assert 'have 4 GB' in result.stderr
    assert 'backed up the current install' not in result.stdout
    assert snapshot() == before, 'a refused re-run changed the install'
