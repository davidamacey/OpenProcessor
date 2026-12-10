"""The release publishes no model weights: every default model is the publisher's file, downloaded and converted
on the install machine (``export/install_weights.py``). The release bundle carries none, nothing builds a weight
set, and the variable that pointed an install at one is retired.
"""

from __future__ import annotations

import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from src.config.retired_env import RETIRED_ENV, reject_retired_env


ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / 'scripts' / 'release' / 'build_deploy_bundle.sh'
REF = 'v9.9.9'
NAME = 'OP_ONNX_ASSET_SOURCE'


@pytest.fixture
def src(tmp_path: Path) -> Path:
    root = tmp_path / 'src'
    root.mkdir()
    (root / 'setup-openprocessor.sh').write_text('#!/bin/bash\n')
    (root / 'release-manifest.txt').write_text(
        'release-manifest.txt\nsetup-openprocessor.sh\texec\n'
    )
    return root


def _build(src: Path, tmp_path: Path) -> tuple[subprocess.CompletedProcess[str], Path]:
    out = tmp_path / 'out'
    done = subprocess.run(
        ['bash', str(BUNDLE), REF, str(src), str(out)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env={**os.environ, 'ALLOW_UNPINNED_LOCK': '1'},
    )
    return done, out


def test_the_bundle_builds_quietly_and_carries_no_weight_files(src: Path, tmp_path: Path) -> None:
    stray = src / 'artifacts_local' / 'onnx_assets' / '9.9.9'
    stray.mkdir(parents=True)
    (stray / 'manifest.json').write_text('{}')
    done, out = _build(src, tmp_path)
    assert done.returncode == 0, done.stderr
    assert 'ONNX' not in done.stderr
    with tarfile.open(out / f'openprocessor-deploy-{REF}.tar.gz') as tar:
        assert not [m.name for m in tar.getmembers() if 'onnx_assets' in m.name]
    assert 'onnx_assets' not in (out / 'SHA256SUMS').read_text()


def test_nothing_that_builds_or_mounts_a_weight_set_is_left() -> None:
    gone = (
        'scripts/release/publish_onnx_assets.py',
        'scripts/release/onnx_asset_licenses',
        'scripts/release/onnx_asset_cards',
        'export/onnx_assets.py',
    )
    for rel in gone:
        assert not (ROOT / rel).exists(), rel
    for rel in (
        'docker-compose.yml',
        'scripts/lib/bind_dirs.sh',
        'Makefile',
        'release-manifest.txt',
        'scripts/release/build_deploy_bundle.sh',
        'env.template',
    ):
        assert 'onnx_assets' not in (ROOT / rel).read_text(), rel


def test_the_variable_is_retired_in_every_place_that_lists_retired_variables() -> None:
    assert NAME in RETIRED_ENV
    assert 'plate detector' in RETIRED_ENV[NAME]
    listed = {
        e['name']: e['was']
        for e in json.loads((ROOT / 'contracts/json/retired_env.json').read_text())['retired']
    }
    assert NAME in listed
    shell = (ROOT / 'scripts/lib/retired_env.sh').read_text()
    assert f'"{NAME}|' in shell


def test_a_leftover_value_stops_the_process_and_names_what_to_do(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(NAME, '/some/folder')
    with pytest.raises(RuntimeError, match=NAME) as raised:
        reject_retired_env()
    assert 'identity_text_detector.pt' in str(raised.value)
