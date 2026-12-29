"""The segmenter image (``docker/segmenter/Dockerfile``, v0.8.0 card S5a): the Rust ``op-segmenter``
on a pinned base, non-root, with cuBLAS from a hash-pinned wheel and the licence texts. Static
checks of the file: the build itself is the release's."""

from __future__ import annotations

import json
import os
import re
import subprocess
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


def test_the_licences_are_copied_from_the_source_that_was_built() -> None:
    assert 'sam3rs_src="$(docker/segmenter/crate_source.sh sam3rs engine/Cargo.toml)"' in (
        INSTRUCTIONS
    )
    assert 'COPY docker/segmenter/crate_source.sh /repo/docker/segmenter/' in INSTRUCTIONS
    assert 'target=/usr/local/cargo/git,' in INSTRUCTIONS
    for text in ('LICENSE', 'NOTICE'):
        assert f'install -D -m 0644 "$sam3rs_src/{text}" /out/licenses/sam3rs/{text}' in (
            INSTRUCTIONS
        )


_REGISTRY = '/usr/local/cargo/registry/src/index.crates.io-1949cf8c/sam3rs-0.4.0'
_GIT = '/usr/local/cargo/git/checkouts/sam3rs-0c2a9d4e/1f2e3d4'


def _crate_source(tmp_path: Path, *sources: str) -> subprocess.CompletedProcess[str]:
    """``crate_source.sh sam3rs`` with a ``cargo`` that answers the metadata of a build holding
    the workspace's own package, another crate that depends on sam3rs, and ``sources``."""
    others = [
        '/repo/engine/crates/op_segment',
        '/usr/local/cargo/registry/src/index.crates.io-1949cf8c/sam3rs-sys-0.1.0',
    ]
    packages = [
        {
            'name': Path(folder).name,
            'dependencies': [{'name': 'sam3rs', 'req': '=0.4.0'}],
            'manifest_path': f'{folder}/Cargo.toml',
        }
        for folder in (*others, *sources)
    ]
    metadata = json.dumps({'packages': packages}, separators=(',', ':'))
    (tmp_path / 'metadata.json').write_text(metadata, encoding='utf-8')
    cargo = tmp_path / 'cargo'
    cargo.write_text(
        '#!/bin/bash\n'
        '[[ "$*" == "metadata --locked --format-version 1 --manifest-path engine/Cargo.toml" ]]'
        ' || exit 9\n'
        'cat "$(dirname "$0")/metadata.json"\n',
        encoding='utf-8',
    )
    cargo.chmod(0o755)
    script = ROOT / 'docker' / 'segmenter' / 'crate_source.sh'
    return subprocess.run(
        [str(script), 'sam3rs', 'engine/Cargo.toml'],
        env={'PATH': f'{tmp_path}{os.pathsep}{os.environ["PATH"]}'},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize('source', [_REGISTRY, _GIT], ids=['registry', 'git'])
def test_the_source_of_a_crate_is_found_where_it_came_from(tmp_path: Path, source: str) -> None:
    done = _crate_source(tmp_path, source)
    assert (done.returncode, done.stdout) == (0, f'{source}\n'), done.stderr


@pytest.mark.parametrize(('sources', 'count'), [((), 0), ((_REGISTRY, _GIT), 2)])
def test_not_exactly_one_source_stops_the_build(
    tmp_path: Path, sources: tuple[str, ...], count: int
) -> None:
    done = _crate_source(tmp_path, *sources)
    assert done.returncode != 0
    assert done.stdout == ''
    assert f'{count} sources of sam3rs' in done.stderr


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


def test_both_ports_of_the_service_are_the_ones_compose_sets() -> None:
    compose = (ROOT / 'docker-compose.yml').read_text(encoding='utf-8')
    for name, port in (('SEGMENTER_LISTEN_PORT', '8000'), ('SEGMENTER_GRPC_PORT', '8001')):
        assert re.search(rf'\b{name}={port}\b', INSTRUCTIONS), name
        assert f'- {name}={port}\n' in compose, name
    assert re.search(r'^EXPOSE 8000 8001$', INSTRUCTIONS, re.MULTILINE)
