"""The render image: FFmpeg is never a nonfree build, the packages are exact pins, and the Dockerfile
fetches the Beat This! checkpoint against a hash.

The first group reads the files (no Docker). The second runs ``ffmpeg -buildconf`` inside the built
image; it is skipped until ``OP_LIBRARY_RENDER_IMAGE`` names a built image (the gate's image step sets it).
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / 'docker' / 'library-render' / 'Dockerfile'
REQUIREMENTS = REPO_ROOT / 'docker' / 'library-render' / 'requirements.txt'
IMAGE = os.environ.get('OP_LIBRARY_RENDER_IMAGE')
needs_image = pytest.mark.skipif(not IMAGE, reason='set OP_LIBRARY_RENDER_IMAGE=<built image tag>')
DOCKER_TIMEOUT_S = 120


class BuildFacts(NamedTuple):
    nonfree: bool
    gpl: bool
    libraries: tuple[str, ...]


def licence_facts(buildconf: str) -> BuildFacts:
    """What ``ffmpeg -buildconf`` says about the licence: ``--enable-nonfree``, ``--enable-gpl`` and
    the external libraries (``--enable-lib*``) the build links."""
    flags = re.findall(r'--[\w-]+', buildconf)
    return BuildFacts(
        nonfree='--enable-nonfree' in flags,
        gpl='--enable-gpl' in flags,
        libraries=tuple(
            sorted(f.removeprefix('--enable-') for f in flags if f.startswith('--enable-lib'))
        ),
    )


def test_a_nonfree_build_is_reported_as_nonfree() -> None:
    conf = 'configuration:\n  --enable-gpl\n  --enable-nonfree\n  --enable-libfdk-aac\n  --enable-libx264'
    facts = licence_facts(conf)
    assert facts.nonfree
    assert facts.gpl
    assert facts.libraries == ('libfdk-aac', 'libx264')


def test_a_gpl_build_without_the_nonfree_flag_is_free() -> None:
    facts = licence_facts('--enable-gpl --enable-libx264 --disable-nonfree')
    assert not facts.nonfree
    assert facts.gpl


def test_the_requirements_are_exact_pins_and_name_the_cpu_torch_set() -> None:
    lines = [
        ln.split('#')[0].strip()
        for ln in REQUIREMENTS.read_text(encoding='utf-8').splitlines()
        if ln.split('#')[0].strip()
    ]
    assert lines == sorted(lines)
    for line in lines:
        assert re.fullmatch(r'[\w.-]+==[\w.+]+', line), line
    pins = dict(line.split('==') for line in lines)
    assert pins['beat-this'] == '1.1.0'
    versions = {pins['torch'].split('+')[0], pins['torchaudio'].split('+')[0]}
    assert len(versions) == 1, 'torch and torchaudio must be the same release'
    assert all(pins[name].endswith('+cpu') for name in ('torch', 'torchaudio', 'torchvision'))


def test_the_api_requirements_lose_only_the_two_cuda_torch_pins() -> None:
    text = DOCKERFILE.read_text(encoding='utf-8')
    (pattern,) = re.findall(r"grep -v -E '([^']+)' api-requirements\.txt", text)
    api = (REPO_ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines()
    dropped = sorted(re.split(r'[=\s]', ln)[0] for ln in api if re.search(pattern, ln))
    assert dropped == ['torch', 'torchvision']


def test_the_dockerfile_checks_the_checkpoint_against_a_hash_and_takes_ffmpeg_from_the_distribution() -> (
    None
):
    text = DOCKERFILE.read_text(encoding='utf-8')
    assert 'sha256sum -c -' in text
    assert re.search(r'^ARG BEAT_THIS_CHECKPOINT_SHA256=', text, re.M)
    assert 'test -n "${BEAT_THIS_CHECKPOINT_SHA256}"' in text, 'an empty hash must fail the build'
    assert re.search(r'^\s+ffmpeg \\$', text, re.M), 'FFmpeg comes from the distribution package'
    assert 'ln -s /usr/bin/ffmpeg /opt/ffmpeg/ffmpeg' in text


def test_the_checkpoint_hash_is_pinned_in_the_dockerfile_so_the_release_build_needs_no_argument() -> (
    None
):
    """build_and_publish.sh passes no checkpoint argument; the pinned default is what it builds with."""
    text = DOCKERFILE.read_text(encoding='utf-8')
    (pin,) = re.findall(r'^ARG BEAT_THIS_CHECKPOINT_SHA256=(\S*)$', text, re.M)
    assert re.fullmatch(r'[0-9a-f]{64}', pin), 'the default is a full lower-case sha256'
    assert 'https://github.com/CPJKU/beat_this' in text, 'the pin cites the project page'
    assert re.search(r'read\s+20\d\d-\d\d-\d\d', text), 'the pin records the date it was read'
    assert 'https://cloud.cp.jku.at/public.php/dav/files/' in text
    build = (REPO_ROOT / 'scripts' / 'release' / 'build_and_publish.sh').read_text(encoding='utf-8')
    assert 'BEAT_THIS' not in build, 'one pinned value: the script must not carry a second copy'


def test_a_checkpoint_that_does_not_match_the_hash_stops_the_build() -> None:
    """The weights stage is one RUN under ``bash -o pipefail``: a failing ``sha256sum -c`` ends it."""
    text = DOCKERFILE.read_text(encoding='utf-8')
    weights = text.split('AS weights', 1)[1].split('\nFROM ', 1)[0]
    assert 'SHELL ["/bin/bash", "-o", "pipefail", "-c"]' in weights
    lines = [ln for ln in weights.split('RUN test -n', 1)[1].splitlines() if not ln.startswith('#')]
    run = '\n'.join(lines)
    assert '| sha256sum -c -' in run
    assert run.rstrip().endswith('sha256sum -c -'), 'the check is the last command of the RUN'
    assert '|| true' not in run


def _in_image(*argv: str) -> str:
    done = subprocess.run(  # nosec B603 B607 - fixed docker argv
        ['docker', 'run', '--rm', '--entrypoint', '/opt/ffmpeg/ffmpeg', str(IMAGE), *argv],
        capture_output=True,
        text=True,
        timeout=DOCKER_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-500:]
    return done.stdout


@needs_image
def test_the_images_ffmpeg_is_not_a_nonfree_build() -> None:
    facts = licence_facts(_in_image('-hide_banner', '-buildconf'))
    assert not facts.nonfree
    assert facts.gpl, 'libx264 is GPL: the image is documented as a GPL build'
    assert 'libx264' in facts.libraries


@needs_image
def test_the_images_ffmpeg_has_the_encoders_and_filters_the_graph_uses() -> None:
    encoders = _in_image('-hide_banner', '-encoders')
    assert 'libx264' in encoders
    assert 'libfdk_aac' not in encoders
    filters = _in_image('-hide_banner', '-filters')
    for name in ('zoompan', 'xfade', 'overlay', 'gblur', 'concat'):
        assert re.search(rf'\b{name}\b', filters), name
    assert re.search(r'ffmpeg version (7|8)\.', _in_image('-hide_banner', '-version')), (
        '-/filter_complex needs FFmpeg 7.0 or later'
    )
