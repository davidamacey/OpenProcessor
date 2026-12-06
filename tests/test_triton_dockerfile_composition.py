"""Dockerfile.triton is NVIDIA's composition of the server core and the TensorRT backend only.

Source: NVIDIA "Customize Triton Container" (compose.py: the min image plus the full image's server
core and the requested backends). The product loads TensorRT plans only and builds none in this
container, so nothing else may enter the image. These tests read the Dockerfile text; the size, the
ldd and the model-load checks are the coordinator's build-wave steps.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
_SOURCE = (ROOT / 'Dockerfile.triton').read_text(encoding='utf-8')
# Docker drops comment lines before joining continuations; so does this reading.
_TEXT = ''.join(
    ln for ln in _SOURCE.splitlines(keepends=True) if not ln.lstrip().startswith('#')
).replace('\\\n', ' ')
_STAGES = re.split(r'^FROM ', _TEXT, flags=re.M)[1:]


def _copies_from_full() -> list[str]:
    return [m.group(1) for m in re.finditer(r'^COPY --from=full (\S+) ', _TEXT, re.M)]


def test_the_image_is_composed_of_a_full_stage_and_a_min_image() -> None:
    assert len(_STAGES) == 2, 'one full stage and the min image'
    full, minimal = _STAGES
    assert re.match(
        r'nvcr\.io/nvidia/tritonserver:\d{2}\.\d{2}-py3@sha256:[0-9a-f]{64} AS full', full
    )
    assert re.match(
        r'nvcr\.io/nvidia/cuda-dl-base:\d{2}\.\d{2}-cuda[\d.]+-inference-runtime-ubuntu\d{2}\.\d{2}'
        r'@sha256:[0-9a-f]{64}\s',
        minimal,
    )


def test_the_min_image_cuda_matches_the_full_image_release() -> None:
    full_release = re.search(r'tritonserver:(\d{2}\.\d{2})-py3@', _TEXT)
    base_release = re.search(r'cuda-dl-base:(\d{2}\.\d{2})-', _TEXT)
    container = re.search(r'^ARG TRITON_CONTAINER_VERSION=(\S+)', _TEXT, re.M)
    assert full_release
    assert base_release
    assert container
    assert full_release[1] == base_release[1] == container[1]


def test_only_the_tensorrt_backend_directory_is_copied() -> None:
    backends = [p for p in _copies_from_full() if '/backends' in p]
    assert backends == ['/opt/tritonserver/backends/tensorrt']


@pytest.mark.parametrize(
    'name', ['python', 'onnxruntime', 'pytorch', 'openvino', 'repoagents', 'cache']
)
def test_no_other_backend_repoagent_or_cache_is_copied(name: str) -> None:
    assert not any(name in p for p in _copies_from_full()), name


def test_the_core_and_the_licence_files_are_copied() -> None:
    copied = set(_copies_from_full())
    for path in ('bin', 'lib', 'include', 'LICENSE', 'THIRD-PARTY-NOTICES.txt', 'TRITON_VERSION'):
        assert f'/opt/tritonserver/{path}' in copied, path
    assert '/opt/nvidia/entrypoint.d/' in copied


@pytest.mark.parametrize(
    'forbidden',
    [
        'trtexec',
        'libnvinfer-bin',
        'backends/python',
        'tritonfrontend',
        'pip install',
        'python3-pip',
    ],
)
def test_the_image_carries_no_engine_builder_python_backend_or_pip(forbidden: str) -> None:
    assert forbidden not in _TEXT


def test_the_image_installs_no_compiler_or_source_tool() -> None:
    install = ' '.join(re.findall(r'apt-get install[^&;|]*', _TEXT))
    for package in ('clang', 'git', 'wget', 'gperf', 'dirmngr', 'build-essential', 'gcc'):
        assert not re.search(rf'\b{package}\b', install), package
    assert not re.search(r'-dev\b', install)


def test_the_server_runtime_libraries_the_min_image_lacks_are_installed() -> None:
    # The server and the TensorRT backend link libb64 and libxml2; the min image has
    # neither, and the dropped compose.py apt block was what brought libxml2 in (`ldd` showed it as
    # "not found"; `tritonserver --version` failed to load).
    (install,) = [i for i in re.findall(r'apt-get install[^&;|]*', _TEXT) if 'libb64-0d' in i]
    assert re.search(r'\blibxml2\b', install)


def test_the_held_list_is_chosen_by_an_nvidia_maintainer_not_named_by_hand() -> None:
    (upgrade_run,) = [r for r in re.findall(r'^RUN (.*)$', _TEXT, re.M) if 'apt-get upgrade' in r]
    # Only packages whose Maintainer field names NVIDIA are held, and held before the upgrade.
    assert 'tolower($2) ~ /nvidia/' in upgrade_run
    assert upgrade_run.index('apt-mark hold') < upgrade_run.index('apt-get upgrade')
    held = re.findall(r'apt-mark hold (\S+)', _TEXT)
    assert held == ['$pkgs', '$nv'], held


def test_tensorrt_is_installed_exactly_and_held_before_the_upgrade() -> None:
    install = _TEXT.find('apt-get install -y --no-install-recommends --allow-downgrades $spec')
    hold = _TEXT.find('apt-mark hold $pkgs')
    upgrade = _TEXT.find('apt-get upgrade')
    assert 0 <= install < hold < upgrade


def test_the_builder_resource_is_purged_and_not_unpacked_again() -> None:
    purge = _TEXT.find('apt-get remove -y --purge')
    exclude = _TEXT.find('path-exclude=/usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource*')
    install = _TEXT.find('apt-get install -y --no-install-recommends --allow-downgrades $spec')
    assert 0 <= purge < install
    assert 0 <= exclude < install
    removed = _TEXT[purge:exclude]
    for package in (
        'libnvinfer-win-builder-resource11',
        'libnvinfer-lean11',
        'libnvinfer-dispatch11',
        'libnvinfer-vc-plugin11',
        'libnvonnxparsers11',
    ):
        assert package in removed, package
    # the runtime the TensorRT backend loads stays
    assert 'libnvinfer11 ' not in removed + ' '
    assert 'libnvinfer-plugin11' not in removed


def test_the_lockstep_check_reads_a_package_the_image_has() -> None:
    check = next(
        r for r in re.findall(r'^RUN (.*)$', _TEXT, re.M) if "dpkg-query -W -f='${Version}'" in r
    )
    assert 'libnvinfer11' in check
    assert 'libnvinfer-bin' not in check
    assert 'libnvinfer_builder_resource' in check


def test_the_lockstep_pin_equals_the_export_requirements() -> None:
    (version,) = re.findall(r'^ARG TRT_VERSION=(\S+)', _TEXT, re.M)
    pinned = re.search(
        r'^tensorrt-cu13==(\S+)', (ROOT / 'requirements-export.txt').read_text(), re.M
    )
    assert pinned
    assert pinned[1] == version


def test_the_user_is_uid_1000_and_the_final_user_is_not_root() -> None:
    assert re.search(r'-u \$TRITON_SERVER_USER\)" -eq 1000', _TEXT)
    users = re.findall(r'^USER (\S+)', _TEXT, re.M)
    assert users == ['triton-server']


# One Triton Dockerfile: the second, unpublished build under docker/hardened and the Python
# security floors it and this file once shared are gone, and nothing points at them. docker/triton
# holds the start script only (tests/compose/test_triton_preload.py).
_GONE = (
    'docker/hardened',
    'docker/triton/requirements.txt',
    'docker/triton/requirements-security.txt',
)
_MENTIONERS = (
    '.dockerignore',
    '.github/dependabot.yml',
    '.github/workflows/security-scan.yml',
    'CLAUDE.md',
    'docs/releases/RELEASE_CHECKLIST.md',
    'docs/security/triton_cve_hardening.md',
    'tests/test_base_image_pins.py',
    'tests/test_dockerfile_hygiene.py',
)


@pytest.mark.parametrize('path', _GONE)
def test_the_removed_triton_side_folders_are_gone(path: str) -> None:
    assert not (ROOT / path).exists()


@pytest.mark.parametrize('rel', _MENTIONERS)
def test_nothing_names_the_removed_triton_side_folders(rel: str) -> None:
    text = (ROOT / rel).read_text(encoding='utf-8')
    for path in _GONE:
        assert path not in text, f'{rel} still names {path}'


@pytest.mark.parametrize(
    'rel',
    [
        'export/export_mobileclip_image_encoder.py',
        'export/export_mobileclip_text_encoder.py',
        'export/export_paddleocr_det.py',
    ],
)
def test_no_export_script_sends_a_person_to_trtexec_in_the_triton_container(rel: str) -> None:
    # The composed image has no trtexec; engines are built in the export image.
    assert 'triton-server trtexec' not in (ROOT / rel).read_text(encoding='utf-8')
