"""The segmenter image (``docker/segmenter/Dockerfile``, v0.8.0 card S5a): the Rust ``op-segmenter``
on a pinned base, non-root, with cuBLAS from a hash-pinned wheel and the licence texts. Static
checks of the file: the build itself is the release's."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / 'docker' / 'segmenter' / 'Dockerfile').read_text(encoding='utf-8')
INSTRUCTIONS = DOCKERFILE.replace('\\\n', ' ')


def _from_lines() -> list[tuple[str, str]]:
    return re.findall(r'^FROM (\S+)(?: AS (\S+))?$', INSTRUCTIONS, re.MULTILINE)


def test_three_stages_each_on_a_base_pinned_by_digest() -> None:
    stages = _from_lines()
    assert [name for _, name in stages] == ['wheels', 'build', '']
    for image, _name in stages:
        assert re.fullmatch(r'\S+@sha256:[0-9a-f]{64}', image), image
    assert stages[0][0].startswith('python:3.13-slim-trixie@')
    assert stages[2][0].startswith('debian:trixie-slim@')


def test_the_build_stage_uses_the_workspace_toolchain() -> None:
    channel = tomllib.loads((ROOT / 'engine' / 'rust-toolchain.toml').read_text())['toolchain'][
        'channel'
    ]
    assert f'FROM rust:{channel}-slim-trixie@' in INSTRUCTIONS
    assert f'RUSTUP_TOOLCHAIN={channel}' in INSTRUCTIONS
    assert '--locked' in INSTRUCTIONS
    assert '-p op_segmenter' in INSTRUCTIONS


def test_the_licence_copied_from_the_crate_is_the_pinned_version() -> None:
    cargo = (ROOT / 'engine' / 'Cargo.toml').read_text()
    pinned = re.search(r'^sam3rs = \{ version = "=([\d.]+)"', cargo, re.MULTILINE)
    assert pinned is not None
    assert f'sam3rs-{pinned.group(1)}' in INSTRUCTIONS


def test_cublas_comes_from_one_hash_pinned_wheel() -> None:
    pins = [
        ln
        for ln in (ROOT / 'docker' / 'segmenter' / 'cuda-pins.txt').read_text().splitlines()
        if ln.strip() and not ln.startswith('#')
    ]
    assert len(pins) == 1
    assert re.fullmatch(r'nvidia-cublas==\d+(\.\d+)+ --hash=sha256:[0-9a-f]{64}', pins[0]), pins
    assert '--require-hashes' in INSTRUCTIONS
    assert 'libcublas.so.13' in INSTRUCTIONS
    assert 'libcublasLt.so.13' in INSTRUCTIONS


def test_the_service_runs_as_a_non_root_user_and_is_probed_by_its_own_health_command() -> None:
    users = re.findall(r'^USER (\S+)$', INSTRUCTIONS, re.MULTILINE)
    assert users
    assert users[-1] not in {'root', '0'}
    assert re.search(r'^HEALTHCHECK .*CMD \["op-segmenter", "health"\]', INSTRUCTIONS, re.MULTILINE)
    assert 'ENTRYPOINT ["op-segmenter"]' in INSTRUCTIONS


@pytest.mark.parametrize('name', ['CUDA_CACHE_PATH', 'CUDA_CACHE_MAXSIZE', 'LD_LIBRARY_PATH'])
def test_the_driver_cache_and_the_library_path_are_set(name: str) -> None:
    assert re.search(rf'\b{name}=\S+', INSTRUCTIONS)


def test_the_cache_folder_is_owned_by_the_service_user() -> None:
    path = re.search(r'CUDA_CACHE_PATH=(\S+)', INSTRUCTIONS)
    assert path is not None
    assert re.search(rf'mkdir -p [^&]*{re.escape(path.group(1))}', INSTRUCTIONS)
    assert 'chown -R segmenter:segmenter /var/cache/op-segmenter' in INSTRUCTIONS


def test_the_sam_licence_and_the_sam3rs_notices_travel_with_the_image() -> None:
    assert 'COPY docker/segmenter/LICENSE.SAM /usr/share/licenses/sam3/LICENSE' in INSTRUCTIONS
    assert '/usr/share/licenses/sam3rs' in INSTRUCTIONS
    text = (ROOT / 'docker' / 'segmenter' / 'LICENSE.SAM').read_text(encoding='utf-8')
    assert text.startswith('SAM License')


def test_the_image_holds_no_weights_and_asks_for_no_token() -> None:
    assert 'HF_TOKEN' not in DOCKERFILE
    assert 'safetensors' not in DOCKERFILE.replace('docs/', '')


def test_the_python_segmenter_is_gone() -> None:
    for name in ('main.py', 'sam3_backend.py', 'requirements.txt'):
        assert not (ROOT / 'docker' / 'segmenter' / name).exists(), name
    assert not (ROOT / 'tests' / 'curation' / 'segmenter_service').exists()
    root = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
    assert 'AS segmenter' not in root
    assert 'builder-segmenter' not in root
