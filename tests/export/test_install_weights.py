"""``export/install_weights.py``: the installer puts a verified weights pair in the model repository.

No network and no GPU: the asset set is a folder with a ``manifest.json`` and tiny real safetensors,
shaped as ``scripts/release/publish_onnx_assets.py`` writes them.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))

iw = importlib.import_module('install_weights')
common = importlib.import_module('weights.common')
reference = importlib.import_module('weights.reference')


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _converted(folder: Path, *, verified: bool = True) -> None:
    tensors = {'w': np.arange(6, dtype=np.float32).reshape(2, 3)}
    spec = common.ModelSpec(
        name='tiny',
        version=1,
        architecture='mlp',
        scale='n',
        input_shape=(1, 3),
        class_names=('a', 'b'),
        num_classes=2,
        tensor_shapes={'w': (2, 3)},
    )
    common.write_model(
        folder,
        tensors,
        spec,
        common.SourceEntry(name='x.pt', url='https://example.test/x.pt', sha256='b' * 64),
        common.ConverterEntry(name='tiny', version='1'),
    )
    if verified:
        errors = reference.compare_modules({'m': tensors['w']}, {'m': tensors['w']})
        outputs = reference.compare_final_outputs(
            {'i1': tensors['w'], 'i2': tensors['w']}, {'i1': tensors['w'], 'i2': tensors['w']}
        )
        common.verify_model(folder, spec, module_errors=errors, output_errors=outputs)


def _asset_set(tmp_path: Path, asset: str = 'scrfd_10g_bnkps', *, verified: bool = True) -> Path:
    built = tmp_path / 'built'
    _converted(built, verified=verified)
    out = tmp_path / 'assets'
    out.mkdir()
    (out / f'{asset}.safetensors').write_bytes((built / 'model.safetensors').read_bytes())
    (out / f'{asset}.model.json').write_bytes((built / 'model.json').read_bytes())
    row = {
        'name': asset,
        'weights': {
            'file': f'{asset}.safetensors',
            'sha256': _sha(out / f'{asset}.safetensors'),
            'manifest_file': f'{asset}.model.json',
            'manifest_sha256': _sha(out / f'{asset}.model.json'),
        },
    }
    (out / 'manifest.json').write_text(json.dumps({'models': [row]}))
    return out


def _run(models: list[str], models_dir: Path, source: Path) -> int:
    return iw.main([*models, '--models-dir', str(models_dir), '--source', str(source)])


def test_a_pair_is_installed_under_the_repository_model_name(tmp_path: Path) -> None:
    source = _asset_set(tmp_path)
    repo = tmp_path / 'models'
    assert _run(['scrfd_10g_bnkps_uint8'], repo, source) == 0
    folder = repo / 'scrfd_10g_bnkps_uint8' / '1'
    assert sorted(p.name for p in folder.iterdir()) == ['model.json', 'model.safetensors']
    common.require_loadable(folder)


def test_two_models_may_share_one_asset(tmp_path: Path) -> None:
    source = _asset_set(tmp_path)
    repo = tmp_path / 'models'
    assert _run(['scrfd_10g_bnkps', 'scrfd_10g_bnkps_uint8'], repo, source) == 0
    assert (repo / 'scrfd_10g_bnkps' / '1' / 'model.safetensors').is_file()
    assert (repo / 'scrfd_10g_bnkps_uint8' / '1' / 'model.safetensors').is_file()


def test_a_loadable_pair_is_kept(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _asset_set(tmp_path)
    repo = tmp_path / 'models'
    assert _run(['scrfd_10g_bnkps'], repo, source) == 0
    capsys.readouterr()
    assert _run(['scrfd_10g_bnkps'], repo, source) == 0
    assert 'scrfd_10g_bnkps: kept' in capsys.readouterr().out


def test_weights_that_differ_from_the_manifest_are_not_kept(tmp_path: Path) -> None:
    source = _asset_set(tmp_path)
    (source / 'scrfd_10g_bnkps.safetensors').write_bytes(b'tampered')
    repo = tmp_path / 'models'
    assert _run(['scrfd_10g_bnkps'], repo, source) == 1
    assert not (repo / 'scrfd_10g_bnkps' / '1').exists()
    assert [p.name for p in repo.iterdir()] == []


def test_a_model_json_that_did_not_pass_verification_is_refused(tmp_path: Path) -> None:
    source = _asset_set(tmp_path, verified=False)
    repo = tmp_path / 'models'
    assert _run(['scrfd_10g_bnkps'], repo, source) == 1
    assert not (repo / 'scrfd_10g_bnkps' / '1').exists()


def test_a_model_the_set_does_not_carry_is_unavailable_not_a_fault(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _asset_set(tmp_path)
    assert _run(['pe_image_encoder'], tmp_path / 'models', source) == 3
    assert 'ONNX assets unavailable' in capsys.readouterr().err


def test_a_model_with_no_published_pair_at_all_is_unavailable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _asset_set(tmp_path)
    assert _run(['mobileclip2_s2_image_encoder'], tmp_path / 'models', source) == 3
    assert 'ONNX assets unavailable' in capsys.readouterr().err


def test_every_model_the_installer_groups_name_has_an_asset_or_is_known_unpublished() -> None:
    unpublished = {
        'mobileclip2_s2_image_encoder',
        'mobileclip2_s2_text_encoder',
        'identity_text_reader',
    }
    script = f'source {ROOT}/scripts/lib/model_groups.sh; for g in "${{MODEL_SETUP_ALL_GROUPS[@]}}"; do model_setup_group_models "$g"; done'
    import subprocess

    done = subprocess.run(
        ['bash', '-c', script], capture_output=True, text=True, check=True, timeout=30
    )
    for model in done.stdout.split():
        assert model in iw.ASSET_OF or model in unpublished, model
