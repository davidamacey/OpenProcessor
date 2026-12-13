"""One ExifTool for the product and its tests.

ExifTool's output changes between releases (13.33 prints each fix of a multi-fix GoPro sample as its
own sub-document), and the Rust track reader is held to the real binary by `engine/crates/op_media` tests.
A distro package drifts by image and runner (the 0.7.0 api image had Debian's 13.25, the Ubuntu 26.04
CI runner 13.50, and the reader test failed there), so `docker/buildlib/exiftool.pin` names one
upstream release by sha256 and `docker/buildlib/install_exiftool.sh` is the only installer.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tarfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDLIB = REPO_ROOT / 'docker' / 'buildlib'
PIN = BUILDLIB / 'exiftool.pin'
INSTALLER = BUILDLIB / 'install_exiftool.sh'

# Every file that may install or name an ExifTool package: Dockerfiles, workflows, shell scripts.
_INSTALL_FILES = (
    'Dockerfile',
    'docker/op-server/Dockerfile',
    '.github/workflows/ci.yml',
)
_DISTRO_PACKAGE = re.compile(r'libimage-exiftool-perl|apt(-get)?\s+install[^\n]*\bexiftool\b')


def _pin() -> dict[str, str]:
    pairs = (
        line.split('=', 1)
        for line in PIN.read_text(encoding='utf-8').splitlines()
        if line and not line.startswith('#')
    )
    return dict(pairs)


def test_the_pin_is_one_release_with_its_tarball_sha256() -> None:
    pin = _pin()
    assert set(pin) == {'EXIFTOOL_VERSION', 'EXIFTOOL_SHA256'}
    assert re.fullmatch(r'\d+\.\d+', pin['EXIFTOOL_VERSION'])
    assert re.fullmatch(r'[0-9a-f]{64}', pin['EXIFTOOL_SHA256'])


@pytest.mark.parametrize('path', ['Dockerfile', 'docker/op-server/Dockerfile'])
def test_each_image_installs_exiftool_through_the_pinned_installer(path: str) -> None:
    text = (REPO_ROOT / path).read_text(encoding='utf-8')
    assert 'docker/buildlib/exiftool.pin' in text, path
    assert 'install_exiftool.sh' in text, path
    assert not _DISTRO_PACKAGE.search(text), f'{path} installs a distro ExifTool'


def test_every_ci_job_that_runs_exiftool_installs_the_pinned_release() -> None:
    """The pytest job and the native job both start the real binary; none may use the runner's."""
    text = (REPO_ROOT / '.github' / 'workflows' / 'ci.yml').read_text(encoding='utf-8')
    assert len(re.findall(r'run: sudo docker/buildlib/install_exiftool\.sh', text)) == 2
    assert not _DISTRO_PACKAGE.search(text)


def test_no_other_file_installs_a_distro_exiftool() -> None:
    tracked = subprocess.run(  # nosec B603 B607 - fixed git invocation
        ['git', 'ls-files', '*Dockerfile*', '.github/workflows/*', 'scripts/*.sh', 'Makefile'],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    covered = set(_INSTALL_FILES)
    offenders = [
        f
        for f in tracked
        if f not in covered and _DISTRO_PACKAGE.search((REPO_ROOT / f).read_text(encoding='utf-8'))
    ]
    assert offenders == []


def _install(
    tmp_path: Path, tarball: Path, pin_sha: str, version: str
) -> subprocess.CompletedProcess[str]:
    """Run the real installer with a `curl` that serves `tarball` and a copy of the pin."""
    lib = tmp_path / 'lib'
    lib.mkdir()
    (lib / 'install_exiftool.sh').write_bytes(INSTALLER.read_bytes())
    (lib / 'install_exiftool.sh').chmod(0o755)
    (lib / 'exiftool.pin').write_text(
        f'EXIFTOOL_VERSION={version}\nEXIFTOOL_SHA256={pin_sha}\n', encoding='utf-8'
    )
    fake_bin = tmp_path / 'fakebin'
    fake_bin.mkdir()
    curl = fake_bin / 'curl'
    curl.write_text(
        '#!/bin/bash\n'
        'while [[ $# -gt 0 ]]; do\n'
        '  if [[ "$1" == -o ]]; then out="$2"; fi\n'
        '  shift\n'
        'done\n'
        'cp "$FAKE_TARBALL" "$out"\n',
        encoding='utf-8',
    )
    curl.chmod(0o755)
    link_dir = tmp_path / 'bin'
    link_dir.mkdir()
    env = {
        **os.environ,
        'PATH': f'{fake_bin}:{os.environ["PATH"]}',
        'FAKE_TARBALL': str(tarball),
        'EXIFTOOL_BIN_DIR': str(link_dir),
    }
    return subprocess.run(  # nosec B603 - the repo's own script
        [str(lib / 'install_exiftool.sh'), str(tmp_path / 'prefix')],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _release_tarball(tmp_path: Path, reported_version: str) -> Path:
    """A tarball shaped like Image-ExifTool-<v>.tar.gz whose `exiftool` prints a version."""
    tree = tmp_path / 'Image-ExifTool-x'
    tree.mkdir()
    script = tree / 'exiftool'
    script.write_text(f'#!/bin/bash\necho {reported_version}\n', encoding='utf-8')
    script.chmod(0o755)
    for junk in ('html', 't', 'fmt_files'):
        (tree / junk).mkdir()
        (tree / junk / 'x').write_text('x', encoding='utf-8')
    (tree / 'lib' / 'Image' / 'ExifTool').mkdir(parents=True)
    (tree / 'lib' / 'Image' / 'ExifTool.pm').write_text('1;', encoding='utf-8')
    (tree / 'Changes').write_text('x', encoding='utf-8')
    out = tmp_path / 'release.tar.gz'
    with tarfile.open(out, 'w:gz') as tar:
        tar.add(tree, arcname='Image-ExifTool-x')
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_installer_installs_a_release_whose_sha256_and_version_match(tmp_path: Path) -> None:
    tarball = _release_tarball(tmp_path, '13.25')
    done = _install(tmp_path, tarball, _sha(tarball), '13.25')
    assert done.returncode == 0, done.stderr
    assert (tmp_path / 'bin' / 'exiftool').is_symlink()
    assert 'ExifTool 13.25 installed' in done.stdout
    installed = {p.name for p in (tmp_path / 'prefix').iterdir()}
    assert installed == {'exiftool', 'lib'}


def test_the_installer_refuses_a_tarball_that_is_not_the_pinned_bytes(tmp_path: Path) -> None:
    tarball = _release_tarball(tmp_path, '13.25')
    done = _install(tmp_path, tarball, '0' * 64, '13.25')
    assert done.returncode != 0
    assert not (tmp_path / 'prefix').exists()
    assert not (tmp_path / 'bin' / 'exiftool').exists()


def test_the_installer_refuses_a_release_that_reports_another_version(tmp_path: Path) -> None:
    tarball = _release_tarball(tmp_path, '13.50')
    done = _install(tmp_path, tarball, _sha(tarball), '13.25')
    assert done.returncode != 0
    assert 'pinned 13.25' in done.stderr
