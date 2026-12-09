"""``build_deploy_bundle.sh`` puts a verified, locally built ONNX asset set into the bundle.

The set goes under ``onnx_assets/`` in the deploy tarball and in ``SHA256SUMS``, so the installer's own
verification covers it. A bundle built without a set says so loudly and carries none; a set that fails
``publish_onnx_assets.py --verify`` (a missing model, a changed file) stops the build.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / 'scripts' / 'release' / 'build_deploy_bundle.sh'
REF = 'v9.9.9'


def _publisher():
    spec = importlib.util.spec_from_file_location(
        'publish_onnx_assets', ROOT / 'scripts' / 'release' / 'publish_onnx_assets.py'
    )
    assert spec
    assert spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules['publish_onnx_assets'] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def src(tmp_path: Path) -> Path:
    root = tmp_path / 'src'
    root.mkdir()
    (root / 'setup-openprocessor.sh').write_text('#!/bin/bash\n')
    (root / 'release-manifest.txt').write_text(
        'release-manifest.txt\nsetup-openprocessor.sh\texec\nonnx_assets/**\toptional\n'
    )
    return root


def asset_set(tmp_path: Path, *, only: list[str] | None = None) -> Path:
    pub = _publisher()
    source = tmp_path / 'onnx_src'
    for asset in pub.ASSETS:
        for rel in (asset.onnx, *(e.source for e in asset.extras if e.source)):
            target = source / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f'fake {rel}'.encode())
    return pub.publish(source, tmp_path / 'assets', release='9.9.9', only=only)


def build(src: Path, tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess[str], Path]:
    out = tmp_path / 'out'
    done = subprocess.run(
        ['bash', str(BUNDLE), REF, str(src), str(out)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env={**os.environ, 'ALLOW_UNPINNED_LOCK': '1', 'PYTHON': sys.executable, **env},
    )
    return done, out


def members(out: Path) -> set[str]:
    with tarfile.open(out / f'openprocessor-deploy-{REF}.tar.gz') as tar:
        return {m.name for m in tar.getmembers() if m.isfile()}


def test_a_verified_set_is_in_the_tarball_and_in_sha256sums(src: Path, tmp_path: Path) -> None:
    assets = asset_set(tmp_path)
    done, out = build(src, tmp_path, ONNX_ASSETS_DIR=str(assets))
    assert done.returncode == 0, done.stderr
    names = {f'onnx_assets/{p.name}' for p in assets.iterdir()}
    assert names <= members(out)
    sums = {
        line.split('  ', 1)[1]: line.split('  ', 1)[0]
        for line in (out / 'SHA256SUMS').read_text().splitlines()
    }
    assert names <= set(sums)
    onnx = assets / 'identity_text_detector.onnx'
    assert (
        sums['onnx_assets/identity_text_detector.onnx']
        == hashlib.sha256(onnx.read_bytes()).hexdigest()
    )
    assert 'NO ONNX ASSET SET' not in done.stderr


def test_the_default_source_is_artifacts_local_onnx_assets_of_the_version(
    src: Path, tmp_path: Path
) -> None:
    default = src / 'artifacts_local' / 'onnx_assets' / '9.9.9'
    default.parent.mkdir(parents=True)
    asset_set(tmp_path).rename(default)
    done, out = build(src, tmp_path)
    assert done.returncode == 0, done.stderr
    assert 'onnx_assets/manifest.json' in members(out)


def test_a_bundle_without_a_set_says_so_loudly_and_carries_none(src: Path, tmp_path: Path) -> None:
    done, out = build(src, tmp_path)
    assert done.returncode == 0
    assert 'NO ONNX ASSET SET' in done.stderr
    assert 'OP_ONNX_ASSET_SOURCE' in done.stderr
    assert not [m for m in members(out) if m.startswith('onnx_assets/')]


def test_a_set_that_misses_a_model_stops_the_build(src: Path, tmp_path: Path) -> None:
    assets = asset_set(tmp_path, only=['identity_text_detector'])
    done, out = build(src, tmp_path, ONNX_ASSETS_DIR=str(assets))
    assert done.returncode != 0
    assert 'pe_image_encoder' in done.stderr
    assert not out.exists() or not (out / 'SHA256SUMS').exists()


def test_a_partial_set_is_accepted_when_the_build_names_what_it_carries(
    src: Path, tmp_path: Path
) -> None:
    assets = asset_set(tmp_path, only=['identity_text_detector'])
    done, out = build(
        src, tmp_path, ONNX_ASSETS_DIR=str(assets), ONNX_ASSETS_ONLY='identity_text_detector'
    )
    assert done.returncode == 0, done.stderr
    assert 'onnx_assets/identity_text_detector.onnx' in members(out)


def test_a_changed_file_stops_the_build(src: Path, tmp_path: Path) -> None:
    assets = asset_set(tmp_path)
    (assets / 'pe_image_encoder.onnx').write_bytes(b'tampered')
    done, _ = build(src, tmp_path, ONNX_ASSETS_DIR=str(assets))
    assert done.returncode != 0
    assert 'pe_image_encoder.onnx' in done.stderr


def _stub_interpreter(path: Path, log: Path, tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/bash\necho {tag} >> "{log}"\n')
    path.chmod(0o755)


def _fake_checkout(tmp_path: Path, src: Path, *, venv: bool) -> tuple[Path, Path]:
    """A copy of the builder in its own repo tree, so the script resolves its interpreter from there."""
    repo = tmp_path / 'repo'
    (repo / 'scripts' / 'release').mkdir(parents=True)
    script = repo / 'scripts' / 'release' / 'build_deploy_bundle.sh'
    script.write_text(BUNDLE.read_text())
    (repo / 'scripts' / 'release' / 'publish_onnx_assets.py').write_text('')
    log = tmp_path / 'interpreter.log'
    if venv:
        _stub_interpreter(repo / '.venv' / 'bin' / 'python', log, 'venv')
    assets = tmp_path / 'assets'
    assets.mkdir()
    (assets / 'manifest.json').write_text('{}')
    (assets / 'a.onnx').write_bytes(b'x')
    return script, log


def _run_default(script: Path, src: Path, tmp_path: Path, assets: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != 'PYTHON'}
    subprocess.run(
        ['bash', str(script), REF, str(src), str(tmp_path / 'out')],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env={**env, 'ALLOW_UNPINNED_LOCK': '1', 'ONNX_ASSETS_DIR': str(assets)},
    )


def test_the_verifier_defaults_to_the_checkouts_venv_python(src: Path, tmp_path: Path) -> None:
    script, log = _fake_checkout(tmp_path, src, venv=True)
    _run_default(script, src, tmp_path, tmp_path / 'assets')
    assert log.read_text().split() == ['venv']


def test_an_explicit_python_beats_the_venv(src: Path, tmp_path: Path) -> None:
    script, log = _fake_checkout(tmp_path, src, venv=True)
    other = tmp_path / 'other' / 'python'
    _stub_interpreter(other, log, 'explicit')
    env = {**os.environ, 'ALLOW_UNPINNED_LOCK': '1', 'PYTHON': str(other)}
    env['ONNX_ASSETS_DIR'] = str(tmp_path / 'assets')
    subprocess.run(
        ['bash', str(script), REF, str(src), str(tmp_path / 'out')],
        capture_output=True,
        check=False,
        timeout=120,
        env=env,
    )
    assert log.read_text().split() == ['explicit']
