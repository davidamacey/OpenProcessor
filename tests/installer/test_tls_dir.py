"""Every host folder compose bind-mounts is made by the installer as the installing user (never by Docker).

Found upgrading a real install that had run the web app before secrets/tls existed: Docker created the missing
bind source as root, the LAN step's `chmod 700` then failed, the upgrade rolled back and left the old services
stopped. Docker documents that a bind mount of a missing host path creates it as root
(https://docs.docker.com/engine/storage/bind-mounts/). A root-owned folder is simulated by an unwritable one
(mode 555): the installer never uses sudo, and a test cannot make a root-owned folder either.
"""

from __future__ import annotations

import os
import stat
from typing import TYPE_CHECKING

from installer_harness import PROJECT
from test_lifecycle import _add_release, install


if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from installer_harness import Shimmed

NEXT = 'v9.9.10'
BIND_SOURCES = (
    'tls',
    'vlm',
    'postgres',
    'valkey',
    'flower',
    'library',
    'smtp',
    'storage_s3',
    'storage_s3_local',
    'service_keys',
    'backup',
)


def _installed(shimmed: Shimmed, tmp_path: Path) -> Path:
    first = install(shimmed, tiers='cropwright')
    assert first.returncode == 0, first.stderr[-1500:]
    _add_release(shimmed, tmp_path, NEXT)
    return shimmed.root / 'inst'


def _lan_upgrade(shimmed: Shimmed):
    shimmed.containers([(PROJECT, str((shimmed.root / 'inst').resolve()), f'{PROJECT}-api', '')])
    return install(shimmed, '--version', NEXT, '--yes', '--lan', tiers='cropwright')


def test_a_fresh_install_makes_every_bind_source_as_the_user(shimmed: Shimmed) -> None:
    done = install(shimmed)
    assert done.returncode == 0, done.stderr[-1500:]
    for name in BIND_SOURCES:
        folder = shimmed.root / 'inst' / 'secrets' / name
        assert folder.is_dir(), name
        assert folder.stat().st_uid == os.getuid(), name
    # The containers read secrets/tls as their own users (nginx is uid 101): at 700 nginx saw no
    # certificate and served plain http while the API expected https, so sign-in failed.
    assert stat.S_IMODE((shimmed.root / 'inst' / 'secrets' / 'tls').stat().st_mode) == 0o755
    assert stat.S_IMODE((shimmed.root / 'inst' / 'secrets').stat().st_mode) == 0o700


def test_an_unwritable_empty_tls_folder_is_replaced(
    shimmed: Shimmed, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    inst = _installed(shimmed, tmp_path)
    tls = inst / 'secrets' / 'tls'
    tls.mkdir(exist_ok=True)
    for made in tls.iterdir():
        made.unlink()
    (inst / '.install' / 'self_signed_tls').unlink(missing_ok=True)
    tls.chmod(0o555)
    request.addfinalizer(lambda: tls.chmod(0o755))
    done = _lan_upgrade(shimmed)
    assert done.returncode == 0, (done.stderr + done.stdout)[-2000:]
    assert os.access(tls, os.W_OK)
    assert stat.S_IMODE(tls.stat().st_mode) == 0o755
    assert (tls / 'fullchain.pem').is_file()


def test_an_unwritable_tls_folder_with_files_stops_before_anything_is_stopped(
    shimmed: Shimmed, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    inst = _installed(shimmed, tmp_path)
    tls = inst / 'secrets' / 'tls'
    tls.mkdir(exist_ok=True)
    (tls / 'fullchain.pem').write_text('x\n')
    tls.chmod(0o555)
    request.addfinalizer(lambda: tls.chmod(0o755))
    before = len(shimmed.mutating_docker_calls())
    done = _lan_upgrade(shimmed)
    text = done.stderr + done.stdout
    assert done.returncode != 0, text[-2000:]
    assert f'sudo chown -R "$(id -u):$(id -g)" {tls}' in text
    assert not [c for c in shimmed.mutating_docker_calls()[before:] if ' stop' in c], text[-2000:]
    assert 'stay stopped' not in text


def test_a_failure_after_the_stop_starts_the_old_services_again(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    inst = _installed(shimmed, tmp_path)
    # a certificate that cannot be read fails the LAN step, which runs after the services were stopped
    before = len(shimmed.mutating_docker_calls())
    shimmed.containers([(PROJECT, str(inst.resolve()), f'{PROJECT}-api', '')])
    done = install(
        shimmed,
        '--version',
        NEXT,
        '--yes',
        '--lan',
        tiers='cropwright',
        OP_TLS_CERT_FILE='/nonexistent/cert.pem',
        OP_TLS_KEY_FILE='/nonexistent/key.pem',
    )
    text = done.stderr + done.stdout
    assert done.returncode == 7, text[-2000:]
    calls = shimmed.mutating_docker_calls()[before:]
    stop = next(i for i, c in enumerate(calls) if ' stop' in c)
    assert any(' up -d' in c for c in calls[stop + 1 :]), calls
    assert 'stay stopped' not in text
    assert 'started again' in text
