"""deploy/cloud/first-boot.sh and the login banner, run against fake commands (no network, Docker or root).

What these prove that nothing else does: the installer gets the flags the plan names (`--footprint`,
the tiers), the owner's setup link reaches one root-only file and the banner but never a log, a box
without a GPU installs nothing and says why, and the installer's refusal and failure codes map to
the states the banner reports.

Docs: https://cloudinit.readthedocs.io/en/latest/reference/modules.html#runcmd (runs once per instance).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from deploy._cloud_box import CLOUD, TOKEN, Box, is_private, make_box


if TYPE_CHECKING:
    from pathlib import Path


FIRST_BOOT = CLOUD / 'first-boot.sh'
MOTD = CLOUD / 'motd.sh'


def _installer_args(box: Box) -> list[str]:
    (line,) = [entry for entry in box.log if entry.startswith('installer ')]
    return line.split()[1:]


def _boot(
    tmp_path: Path, conf: str = 'OP_VERSION=v0.6.0\nOP_FOOTPRINT=auto\n', **extra: str
) -> Box:
    box = make_box(tmp_path, conf)
    box.result = box.run(FIRST_BOOT, **{'OP_PUBLIC_HOST': '203.0.113.9', **extra})
    return box


def _code(box: Box) -> int:
    assert box.result is not None
    return box.result.returncode


def test_installs_with_the_footprint_and_the_two_tiers(tmp_path: Path) -> None:
    box = _boot(tmp_path)
    assert _code(box) == 0, box.result.stderr if box.result else ''
    args = _installer_args(box)
    assert args[args.index('--footprint') + 1] == 'auto'
    assert args[args.index('--tiers') + 1] == 'core,cropwright'
    assert args[args.index('--version') + 1] == 'v0.6.0'
    assert '--unattended' in args
    assert (box.state / 'status').read_text().strip() == 'ready'
    assert (
        'curl installer https://raw.githubusercontent.com/davidamacey/OpenProcessor/v0.6.0/setup-openprocessor.sh'
        in box.log
    )


def test_a_chosen_footprint_encoder_and_bucket_reach_the_installer(tmp_path: Path) -> None:
    conf = (
        'OP_VERSION=v0.6.0\nOP_FOOTPRINT=small\nOP_ENCODER=pe\nOP_STORAGE_URL=s3://photos-bucket\n'
    )
    args = _installer_args(_boot(tmp_path, conf))
    assert args[args.index('--footprint') + 1] == 'small'
    assert args[args.index('--encoder') + 1] == 'pe'
    assert args[args.index('--storage') + 1] == 'bucket'
    assert args[args.index('--storage-url') + 1] == 's3://photos-bucket'


def test_the_setup_link_is_in_one_private_file_and_never_in_a_log(tmp_path: Path) -> None:
    box = _boot(tmp_path)
    link = (box.state / 'owner-link').read_text().strip()
    assert link == f'https://10.0.0.7:5184/setup/{TOKEN}'
    assert is_private(box.state / 'owner-link')
    log = box.state / 'installer.log'
    assert is_private(log)
    assert TOKEN not in log.read_text()
    assert '/setup/[hidden' in log.read_text()
    assert box.result is not None
    assert TOKEN not in box.result.stdout + box.result.stderr


def test_the_web_app_is_published_at_the_boxs_address(tmp_path: Path) -> None:
    box = _boot(tmp_path)
    assert 'openprocessor network lan --url https://203.0.113.9:5184' in box.log
    assert (box.state / 'address').read_text().strip() == 'https://203.0.113.9:5184'


def test_the_address_comes_from_the_provider_metadata(tmp_path: Path) -> None:
    box = _boot(tmp_path, OP_PUBLIC_HOST='', FAKE_IMDS_IP='198.51.100.4')
    assert (box.state / 'address').read_text().strip() == 'https://198.51.100.4:5184'
    box = _boot(tmp_path / 'do', OP_PUBLIC_HOST='', FAKE_DO_IP='192.0.2.55')
    assert (box.state / 'address').read_text().strip() == 'https://192.0.2.55:5184'


def test_the_address_falls_back_to_the_routing_interface(tmp_path: Path) -> None:
    box = _boot(tmp_path, OP_PUBLIC_HOST='')
    assert (box.state / 'address').read_text().strip() == 'https://10.0.0.7:5184'


def test_a_box_without_a_gpu_installs_nothing_and_says_so(tmp_path: Path) -> None:
    box = _boot(tmp_path, FAKE_GPU='0')
    assert _code(box) == 0
    assert (box.state / 'status').read_text().strip() == 'no-gpu'
    assert not any(entry.startswith(('installer', 'apt-get')) for entry in box.log)
    banner = box.run(MOTD, OP_CLOUD_STATE_DIR=str(box.state)).stdout
    assert 'needs an NVIDIA GPU with at least 4 GB' in banner


def test_the_installers_refusal_is_a_state_not_a_failure(tmp_path: Path) -> None:
    box = _boot(tmp_path, FAKE_INSTALLER_RC='4')
    assert _code(box) == 0
    assert (box.state / 'status').read_text().strip() == 'refused: gpu'
    assert not (box.state / 'owner-link').exists()


def test_an_installer_failure_fails_the_boot(tmp_path: Path) -> None:
    box = _boot(tmp_path, FAKE_INSTALLER_RC='1')
    assert _code(box) == 1
    assert (box.state / 'status').read_text().strip() == 'failed: installer'


def test_a_bad_version_stops_before_anything_is_installed(tmp_path: Path) -> None:
    box = _boot(tmp_path, 'OP_VERSION=latest\n')
    assert _code(box) == 1
    assert (box.state / 'status').read_text().strip() == 'failed: configuration'
    assert not any(entry.startswith(('installer', 'apt-get')) for entry in box.log)


def test_docker_and_the_nvidia_toolkit_are_installed_only_when_missing(tmp_path: Path) -> None:
    present = _boot(tmp_path)
    assert not any(entry.startswith('apt-get') for entry in present.log)
    missing = _boot(tmp_path / 'm', FAKE_DOCKER='0', FAKE_NVIDIA_RUNTIME='0')
    apt = [entry for entry in missing.log if entry.startswith('apt-get install')]
    assert any('docker-ce' in entry for entry in apt)
    assert any('nvidia-container-toolkit' in entry for entry in apt)
    assert 'nvidia-ctk runtime configure --runtime=docker' in missing.log
    assert (
        'download.docker.com'
        in (tmp_path / 'm' / 'apt' / 'sources.list.d' / 'docker.sources').read_text()
    )


def test_the_licence_screen_lists_every_model_with_its_link(tmp_path: Path) -> None:
    box = _boot(tmp_path)
    text = (tmp_path / 'doc' / 'model-licences.txt').read_text()
    for name in ('PE-Core', 'Ultralytics YOLO', 'PP-OCRv6', 'InsightFace', 'MobileCLIP2-S2'):
        assert name in text
    assert 'Non-commercial research use only' in text
    assert 'https://github.com/deepinsight/insightface' in text
    assert 'v0.6.0' in (tmp_path / 'doc' / 'SOURCE-OFFER.txt').read_text()
    banner = box.run(
        MOTD, OP_CLOUD_STATE_DIR=str(box.state), OP_CLOUD_DOC_DIR=str(tmp_path / 'doc')
    ).stdout
    assert 'model-licences.txt' in banner


def test_the_banner_shows_the_link_only_while_the_owner_has_not_set_up(tmp_path: Path) -> None:
    box = _boot(tmp_path)
    env = {
        'OP_CLOUD_STATE_DIR': str(box.state),
        'OP_CLOUD_CONF': str(tmp_path / 'etc' / 'cloud.env'),
    }
    waiting = box.run(MOTD, FAKE_SETUP_REQUIRED='true', **env).stdout
    assert f'/setup/{TOKEN}' in waiting
    assert 'https://203.0.113.9:5184' in waiting
    done = box.run(MOTD, FAKE_SETUP_REQUIRED='false', **env).stdout
    assert TOKEN not in done


def test_the_banner_reports_progress_while_installing(tmp_path: Path) -> None:
    box = make_box(tmp_path)
    box.state.mkdir()
    (box.state / 'status').write_text('installing\n')
    banner = box.run(MOTD, OP_CLOUD_STATE_DIR=str(box.state)).stdout
    assert 'Setting up' in banner
