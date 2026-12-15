"""The render image: FFmpeg is the one pinned GPL build of the ffmpeg-base stage and never a nonfree build, the
extra packages are exact pins that repeat nothing the parent pins, and the Dockerfile fetches the
Beat This! checkpoint against a hash.

The first group reads the files (no Docker). The second runs ``ffmpeg -buildconf`` inside the built
image; those tests carry the ``image`` marker (``pytest -m image tests/docker``), which the image tier
selects with ``OP_LIBRARY_RENDER_IMAGE`` (the render image) and ``OP_API_IMAGE`` (the api image, which
carries the same binary) naming built images; with the variable unset an image test fails.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / 'Dockerfile'
REQUIREMENTS = REPO_ROOT / 'docker' / 'library-render' / 'requirements.txt'
PARENT_REQUIREMENTS = (
    REPO_ROOT / 'requirements' / 'requirements.txt',
    REPO_ROOT / 'requirements' / 'requirements-ml.txt',
)
RENDER_IMAGE_VARIABLE = 'OP_LIBRARY_RENDER_IMAGE'
needs_image = pytest.mark.image
# The FFmpeg of the api and render images is one binary: both are checked for what it links.
BUILT_IMAGES = pytest.mark.parametrize(
    'variable',
    [
        pytest.param(RENDER_IMAGE_VARIABLE, id='render', marks=pytest.mark.image),
        pytest.param('OP_API_IMAGE', id='api', marks=pytest.mark.image),
    ],
)
# External libraries whose licence cannot ship in an AGPL image beside a GPL FFmpeg: the Fraunhofer
# AAC library is "incompatible with the GPL" and needs --enable-nonfree to use with a GPL build
# (https://ffmpeg.org/general.html, "Fraunhofer AAC library"). The native `aac` encoder replaces it.
AGPL_INCOMPATIBLE = frozenset({'libfdk-aac'})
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


def test_the_fraunhofer_aac_library_is_named_even_without_the_nonfree_flag() -> None:
    """A jellyfin-ffmpeg 8.1.3-2 build configures --enable-gpl and --enable-libfdk-aac and no
    --enable-nonfree, so the nonfree flag alone does not show it."""
    conf = '--enable-gpl --enable-version3 --enable-libfdk-aac --enable-libx264'
    facts = licence_facts(conf)
    assert not facts.nonfree
    assert AGPL_INCOMPATIBLE & set(facts.libraries) == {'libfdk-aac'}
    assert not AGPL_INCOMPATIBLE & set(licence_facts('--enable-gpl --disable-libfdk-aac').libraries)


def test_a_gpl_build_without_the_nonfree_flag_is_free() -> None:
    facts = licence_facts('--enable-gpl --enable-libx264 --disable-nonfree')
    assert not facts.nonfree
    assert facts.gpl


def _stage(name: str) -> str:
    """The text of one stage of the root Dockerfile, from its FROM line to the next FROM."""
    text = DOCKERFILE.read_text(encoding='utf-8')
    (block,) = re.findall(rf'^FROM .* AS {re.escape(name)}$(.*?)(?=^FROM |\Z)', text, re.M | re.S)
    return block


def _pins(path: Path) -> dict[str, str]:
    lines = [
        ln.split('#')[0].strip()
        for ln in path.read_text(encoding='utf-8').splitlines()
        if ln.split('#')[0].strip()
    ]
    return {name.lower(): version for name, version in (ln.split('==') for ln in lines)}


def test_the_requirements_are_exact_pins_of_the_extras_only() -> None:
    lines = [
        ln.split('#')[0].strip()
        for ln in REQUIREMENTS.read_text(encoding='utf-8').splitlines()
        if ln.split('#')[0].strip()
    ]
    assert lines == sorted(lines)
    for line in lines:
        assert re.fullmatch(r'[\w.-]+==[\w.+]+', line), line
    pins = _pins(REQUIREMENTS)
    assert pins['beat-this'] == '1.1.0'
    assert pins['torchaudio'] == '2.11.1', 'the newest torchaudio; it works with every later torch'
    assert 'torch' not in pins, 'torch comes from the ML layer the render target is built on'


def test_no_extras_line_repeats_a_pin_the_parent_already_holds() -> None:
    extras = set(_pins(REQUIREMENTS))
    for parent in PARENT_REQUIREMENTS:
        assert not extras & set(_pins(parent)), parent.name


def test_the_render_target_descends_from_the_ml_layer_and_installs_only_the_extras_under_its_freeze() -> (
    None
):
    text = DOCKERFILE.read_text(encoding='utf-8')
    assert re.search(r'^FROM ml-base AS render$', text, re.M)
    builder = _stage('builder-render')
    assert re.search(r'^FROM builder-ml AS builder-render$', text, re.M)
    assert '-c /tmp/ml.freeze' in builder
    assert '-r render-requirements.txt' in builder
    assert 'api-requirements' not in builder, 'the API set is not installed a second time'
    assert 'grep -v' not in builder


def test_the_render_target_takes_the_one_pinned_jellyfin_ffmpeg_and_ships_its_gpl_text() -> None:
    render = _stage('render')
    assert 'COPY --from=ffmpeg-base /ffmpeg /opt/ffmpeg/ffmpeg' in render
    assert 'COPY --from=ffmpeg-base /COPYING.GPLv3 /usr/share/doc/media/COPYING.GPLv3' in render
    assert not re.search(r'^\s+ffmpeg \\$', render, re.M), 'no second, distribution ffmpeg'
    assert '/usr/bin/ffmpeg' not in render
    assert re.search(r'^FROM \$\{FFMPEG_BASE_IMAGE\} AS ffmpeg-base$', DOCKERFILE.read_text(), re.M)
    assert re.search(r'^ARG FFMPEG_BASE_IMAGE=\S*nofdk\S*$', DOCKERFILE.read_text(), re.M), (
        'the default ffmpeg image is the one built without libfdk-aac'
    )
    code = [
        ln
        for ln in DOCKERFILE.read_text(encoding='utf-8').splitlines()
        if not ln.lstrip().startswith('#')
    ]
    assert not any('enable-nonfree' in ln for ln in code)


def test_the_dockerfile_checks_the_checkpoint_against_a_hash() -> None:
    text = DOCKERFILE.read_text(encoding='utf-8')
    assert 'sha256sum -c -' in text
    assert re.search(r'^ARG BEAT_THIS_CHECKPOINT_SHA256=', text, re.M)
    assert 'test -n "${BEAT_THIS_CHECKPOINT_SHA256}"' in text, 'an empty hash must fail the build'
    assert 'COPY --from=weights' in _stage('render')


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
    weights = _stage('weights')
    assert 'SHELL ["/bin/bash", "-o", "pipefail", "-c"]' in weights
    lines = [ln for ln in weights.split('RUN test -n', 1)[1].splitlines() if not ln.startswith('#')]
    run = '\n'.join(lines)
    assert '| sha256sum -c -' in run
    assert run.rstrip().endswith('sha256sum -c -'), 'the check is the last command of the RUN'
    assert '|| true' not in run


def _built_image(variable: str) -> str:
    tag = os.environ.get(variable)
    if not tag:
        pytest.fail(f'the image tier needs {variable}=<built image tag>')
    return tag


def _in_image(*argv: str, variable: str = RENDER_IMAGE_VARIABLE) -> str:
    done = subprocess.run(  # nosec B603 B607 - fixed docker argv
        [
            'docker',
            'run',
            '--rm',
            '--entrypoint',
            '/opt/ffmpeg/ffmpeg',
            _built_image(variable),
            *argv,
        ],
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


@BUILT_IMAGES
def test_the_images_ffmpeg_links_no_library_the_agpl_cannot_ship(variable: str) -> None:
    facts = licence_facts(_in_image('-hide_banner', '-buildconf', variable=variable))
    assert not AGPL_INCOMPATIBLE & set(facts.libraries), sorted(
        AGPL_INCOMPATIBLE & set(facts.libraries)
    )
    assert 'libfdk_aac' not in _in_image('-hide_banner', '-encoders', variable=variable)
    assert re.search(r'\baac\b', _in_image('-hide_banner', '-encoders', variable=variable)), (
        'the native AAC encoder is the one the remux and the render use'
    )


@needs_image
def test_the_images_ffmpeg_has_the_encoders_and_filters_the_graph_uses() -> None:
    encoders = _in_image('-hide_banner', '-encoders')
    assert 'libx264' in encoders
    assert 'libfdk_aac' not in encoders
    filters = _in_image('-hide_banner', '-filters')
    for name in ('zoompan', 'xfade', 'overlay', 'gblur', 'concat', 'tonemapx', 'tonemap_cuda'):
        assert re.search(rf'\b{name}\b', filters), name
    assert re.search(r'ffmpeg version (7|8)\.', _in_image('-hide_banner', '-version')), (
        '-/filter_complex needs FFmpeg 7.0 or later'
    )
